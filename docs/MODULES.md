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
| backends | Backend-neutral device and submission interface | operations, memory |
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

| Step | Current coupling | First change and evidence required |
|---|---|---|
| 1. Completion status | [Auto ranking](../src/auto_rank.c), [tuning](../src/auto_tune.c) and [server.h](../src/server.h) now use [the core enum](../src/core/public/chat_end.h). | Two imports removed. Existing numeric order and outward status strings retained. Owner comparison of ranking eligibility for EOS, truncation, cancellation and failure remains open. |
| 2. Tensor views | [Dense projections](../src/tensor_projection.h) use borrowed weights. [Metadata](../src/model_meta.h) uses public format contracts. [GPU](../src/gpu.h) uses an opaque model handle. | Implemented across all four dense callers. Check [owner comparisons](PROJECTION_CONTRACT.md#owner-comparison) against `b6d2ec4`. |
| 3. Backend isolation | [Vulkan](../src/gpu_vk.c) reads private model state and Inkling layouts. Packed prefill and fast GQA mix Liquid checks with geometry. | Introduce operation descriptors alongside the old route. Inventory scaling, gates, KV, windows, alignment, state and replay before replacing any guard. Require matching dispatch and output evidence. |
| 4. Runtime extraction | [CLI](../src/main.c) reads model internals. Speech and video mix service, device and graph decisions. | Migrate request lifecycle and model adapters one consumer at a time. Keep user-facing flags, cache scopes, stop reasons and HTTP semantics stable. |
| 5. Retire old paths | Remaining direct imports and special cases in the source inventory. | Keep the prior route recoverable until owner evidence passes. Remove obsolete imports and their baseline entries together. Record the accepted exception or remove the duplicate. |

## Dependency audit

**Current inventory** covers 143 native files and **58 remaining direct imports from 20 files**. The tensor-view change removed 15 dependencies without adding exceptions. Nine came from model code, two from operations, two from formats, one from the GPU header and one from diagnostics. See the [live inventory](../tools/architecture.json#L38).

| Ownership | What remains |
|---|---|
| CLI · 20 and server · 12 | Lifecycle, memory, model-specific calls, setup and device access |
| Models · 15 and Auto · 8 | CPU-specific setup, backend calls, host policy and request services |
| Vulkan · 3 | Private model state, Inkling layouts and direct diagnostics |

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
