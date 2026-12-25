# Phase 0 module map

**Approved in Phase 0 at `b6d2ec4`.** The map defines target ownership for the C11-first migration. Existing files still mix roles. [Architecture diagrams](PHASE_0.html) · [Behavior audit](UNIVERSAL_ARCHITECTURE.md) · [Owner gate](ENGINEERING_PLAN.md#phase-0--architecture-review)

## Who owns what

An arrow means “may directly include the public interface of”. Every module may use core. Unlisted edges require redesign or explicit owner review. The [machine-readable map](../tools/architecture.json) assigns legacy filenames without bulk renaming them.

| Module | Owns | May depend on |
|---|---|---|
| core | Status, checked sizes, platform types, common value types | Standard library and platform services |
| memory | Allocator, mapped buffers, reservations and lifetime handles | core |
| formats | Package validation and borrowed tensor descriptions | core |
| operations | Math semantics, layouts, validation, reference contracts | memory |
| models | Family graphs, tokenizer protocols and state schemas | formats, operations, memory |
| backends | Backend-neutral device and submission interface, plus opt-in Apple Silicon Metal (`GPU=metal`) behind `apple_compute.h` | operations, memory |
| backends/cpu, backends/vulkan | Actual resource handles, kernels and execution | backends, operations, memory |
| sampling, speculative | Token selection and proposal/verification rules respectively | operations |
| reasoning | Per-request budgets, counters and transition decisions | core |
| auto | Eligibility, measured ranking and placement plan | operations, formats, backends, memory |
| diagnostics | Read-only snapshots and counters | backends |
| runtime | Model lifecycle, scheduling, execution, rollback and committed outputs | models, formats, operations, auto, memory, backends, sampling, reasoning, speculative, diagnostics |
| server | Authentication, bounded requests and response delivery | runtime |
| cli | Options, setup, program startup and service wiring | runtime, server, formats, auto, diagnostics |

New directories use `src/<module>/public/` for exported headers. Concrete CPU and Vulkan implementations register through the backend interface. The build selects implementations. The runtime receives function tables or opaque handles. Backend code gets operation descriptors instead of family objects. Data flows back through results and callbacks without reverse imports.

## Interfaces to preserve

- **Storage.** The loader owns mapping lifetime. A tensor view borrows validated bytes with explicit shape, stride, format, alignment and range. The runtime retains backing storage through the last completed use. Device uploads and host mappings are charged separately and shared physical pools counted once.
- **Dispatch.** A graph requests math with an explicit precision and state contract. A backend declares shape limits, storage support, scratch, mutability and completion behavior. Auto ranks eligible plans under pins and budget. The executor can recheck a stale plan before mutation. A family name cannot establish kernel eligibility.
- **State.** The runtime owns each session and request. The adapter describes safe state transitions. On cancellation commit only confirmed work, restore a verified checkpoint or invalidate the state. Unknown completion blocks reuse. See [session rules](SESSION_LIFECYCLE.md) and [reasoning](UNIVERSAL_ARCHITECTURE.md#shared-reasoning-controller).
- **Language boundary.** Keep the portable engine and public interfaces in C11. Use opaque handles, sized structures, explicit status codes and documented create/destroy pairs. Allocate and free on the same side. No vendor types, C++ exceptions or Rust unwinding across C calls. Optional toolchains must justify their benefit and preserve the portable build. Python may support development. [Native end-user conversion is deferred](ENGINEERING_PLAN.md#later--python-free-end-user-workflows).

## Migration order

| Step | Implementation | Evidence and limits |
|---|---|---|
| 1. Completion status | [Auto ranking](../src/auto_rank.c), [tuning](../src/auto_tune.c) and [server.h](../src/server.h) now use [the core enum](../src/core/public/chat_end.h). | Two imports removed. Existing numeric order and outward status strings retained. Owner comparison of ranking eligibility for EOS, truncation, cancellation and failure remains open. |
| 2. Tensor views | [Dense projections](../src/tensor_projection.h) borrow validated weights. [Metadata](../src/model_meta.h) reads the format without loading a session. | Four dense consumers share the contract. [Owner comparisons](PROJECTION_CONTRACT.md#owner-comparison) use `b6d2ec4`. |
| 3. Backend isolation | [Runtime binding](../src/runtime/dispatch.c) supplies a [borrowed graph](../src/backends/public/graph.h). Vulkan reads layer descriptors and returns placement and validated replay IDs. | Preserve the [eligibility rules](UNIVERSAL_ARCHITECTURE.md#liquid-dispatch-review). Confirm dispatch, state and outputs for each accelerated operation before broadening support. |
| 4. Runtime extraction | [Session services](../src/runtime/public/request.h) own history, scratch and draft cleanup. [Text](../src/runtime/public/text_runtime.h), [speech](../src/runtime/public/speech.h) and [video](../src/runtime/public/video.h) expose request APIs. | Verify cache scope, error handling, cancellation, streaming, worker protocol and CLI output against the prior build. |
| 5. Retire old imports | Removed the old dependencies and their inventory entries together. The [comparison launcher](../scripts/phase0-compare.ps1) runs prior builds alongside a candidate. | See [measured coverage](PHASE_0_RESULTS.md). Keep the earlier builds and CPU fallbacks available while other consumers await evidence. |

## Dependency audit

The [live map](../tools/architecture.json) has **zero legacy edges** across 206 native files (including the isolated Apple Silicon Metal files and shared projection/attention headers added on `codex/macos-support`). No permission was added. The original 73 exceptions fell to 58 after tensor views at `f0f35ed`. The remaining 58 were accounted for as follows.

| Before | Current owner |
|---|---|
| CLI 20, server 12 | Request adapters own input, output and HTTP. The runtime owns session access, the probe child, speech device setup and video admission. HTTP reports delivery before publishing eligible [history](../src/runtime/latency.c). |
| Models 15 | Ten imports were removed by separating speech, video and Lightning adapters. Five imports belonged to the live decoder executor and now fall under runtime ownership. |
| Auto 8 | The planner receives [workload data](../src/auto/public/workload.h) and [text cost inputs](../src/auto/public/text_plan_inputs.h). Family readers price the graph without giving Auto a loaded session. |
| Vulkan 3 | The private model and loop headers were replaced by operation data and callbacks. Evidence formatting uses a passive snapshot. |

**Why three flat files moved to runtime ownership.** `model.c`, `model_internal.h` and `model_inkling2.inc` own execution, placement, scratch, rollback and live session state. Family tensor binding now lives in [decoder layers](../src/models/decoder_layers.c) and [loop weights](../src/models/loop_weights.c). New family rules belong in models. The executor still contains CPU execution loops and orchestration. An empty exception list does not mean that all math or sampling code has moved to separate files.

**Ownership example.** A backend can borrow cache buffers and write an operation's output. It cannot advance the conversation. For chained decoding it returns checked IDs, then the runtime records the input rows and trims any unused suffix. If upload fails, the runtime can discard placement without exposing partially resident experts. Host callbacks run synchronously and must not re-enter the same session.

<details>
<summary>Approved baseline at b6d2ec4 · 73 imports across 34 files</summary>


| Importing module | Existing imports by destination | First replacement and what must survive |
|---|---|---|
| Operations · 2 | Formats 1, CPU 1 | Steps 2–3. Replace the package tensor type with a checked view. Supply CPU work through an operation implementation. Preserve row layout, cancellation and error codes. |
| Formats · 2 | Models 2 | Step 2. Move serialized fields into a format description that can be inspected before constructing a model. Preserve bounds and version checks. |
| Backend interface and Vulkan · 4 | Models 3, diagnostics 1 | Step 3. Pass operation and state descriptions instead of private model headers. Return device facts through a snapshot. Preserve synchronization and failure reporting. |
| Models · 24 | CPU 11, backend interface 4, diagnostics 4, server 2, CLI 1, Auto 1, speculation 1 | Steps 3–4. Request math through operations. Have the runtime supply settings, cancellation, verification and counters. Keep tokenizer, graph and state semantics with the family. |
| Auto · 8 | Models 6, CPU 1, CLI 1 | Steps 2–4. Supply validated workload costs, CPU capabilities and isolated probe results. Preserve explicit settings and unknown capacity. |
| Diagnostics · 1 | Models 1 | Step 4. Read an immutable expert summary after execution. Preserve counter units and collection boundaries. |
| CLI · 20 | Models 13, backend interface 3, CPU 2, memory 1, speculation 1 | Step 4. Use runtime calls for load, generate and cancel. Preserve exit codes, flags and streaming. |
| Server · 12 | Models 7, Auto 2, CLI 1, diagnostics 1, CPU 1 | Step 4. Submit typed requests and observe runtime events. Keep authentication, HTTP limits and client disconnects in the server. |

</details>

**First concrete split.** [FastConformer](../src/asr_model.c#L158) supplies a plain F32 matrix. [FlashHead](../src/fh_model.c#L185) supplies F16 or F32 weights. Both use the [projection contract](PROJECTION_CONTRACT.md), as do speech graphs and LoopRes. Each caller retains its storage and owns the output and bias. No extra full matrix is allocated. CPU-specific intrinsics remain private to the backend. Portable math consumers use [vector operations](../src/operations/public/vector_math.h).

Keep FastConformer's callback cancellation and failure on device disagreement. FlashHead retains signal cancellation and can retry only after confirmed completion with valid inputs and permitted placement. Keep the old entry points until both paths agree with their references. Preserve packed NVFP4 and GGUF block layouts through separate storage descriptions. Never reinterpret either as plain F16.

**Retirement rule.** Remove an import and its inventory entry in the same change. Before retiring the previous implementation, record the owner comparison, affected consumers and the last known working revision. If evidence fails, keep the reference path and discard partial state. An uncertain device completion still requires quarantine.

## What the check can establish

The scan of `4bfddd6` assigned 135 first-party native files and identified 75 direct imports outside the map. Sharing completion status removed two. Removing a direct import does not prove all runtime interactions are isolated.

The [static checker](../tools/architecture.py) reports new prohibited direct imports, unassigned native files and stale baseline entries. The [workflow](../.github/workflows/architecture.yml) runs on main pushes and pull requests. Python 3.10+ is a developer dependency here. This lint does not run inference or owner benchmarks.

It scans literal include directives, including conditional ones. It does not resolve macros, all compiler paths, shader semantics, Rust imports, indirect calls, or family checks inside functions. Vendor code is excluded. Flat headers are treated as public except internal headers. Use manual review for semantic boundaries and verification on affected consumers.

**Integration.** Use [the hybrid workflow](GITHUB_FLOW.md). The architecture status covers selected paths. Human reviewers must still evaluate semantics. The owner has deferred separate agent credentials.
