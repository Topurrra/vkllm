# Phase 0 module map

**C11-first hybrid approved.** The dependency map below is a migration proposal under review. Each row describes ownership, not a claim that the source has moved. [Architecture diagrams](PHASE_0.html) · [Behavior audit](UNIVERSAL_ARCHITECTURE.md) · [Owner gate](ENGINEERING_PLAN.md#phase-0--architecture-review)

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
| 2. Tensor views | [Projection](../src/tensor_projection.h) exposes the v5 directory's tensor type. [GPU interface](../src/gpu.h) includes the family model header. | Separate storage views from serialization. Start with two existing dense consumers. Preserve the packed matrix path, borrowed lifetime, cancellation and [numerical reference](PROJECTION_CONTRACT.md). |
| 3. Backend isolation | [Vulkan](../src/gpu_vk.c) reads private model state and Inkling layouts. Packed prefill and fast GQA mix Liquid checks with geometry. | Introduce operation descriptors alongside the old route. Inventory scaling, gates, KV, windows, alignment, state and replay before replacing any guard. Require matching dispatch and output evidence. |
| 4. Runtime extraction | [CLI](../src/main.c) reads model internals. Speech and video mix service, device and graph decisions. | Migrate request lifecycle and model adapters one consumer at a time. Keep user-facing flags, cache scopes, stop reasons and HTTP semantics stable. |
| 5. Retire old paths | Remaining direct imports and special cases in the source inventory. | Keep the prior route recoverable until owner evidence passes. Remove obsolete imports and their baseline entries together. Record the accepted exception or remove the duplicate. |

## What the check can establish

The initial scan of `4bfddd6` assigned **135 first-party native files** and recorded **75 distinct existing direct includes** outside the proposed map. After extracting the first shared header the static inventory covers **136 files and 73 remaining edges**. These are migration candidates. Most files are still flat. A legacy assignment names the destination for review, even when a file currently serves multiple roles.

The [static checker](../tools/architecture.py) reports new prohibited direct imports, unassigned native files and stale baseline entries. The [workflow](../.github/workflows/architecture.yml) runs on main pushes and pull requests. Python 3.10+ is a developer dependency here. This lint does not run inference or owner benchmarks.

It scans literal include directives, including conditional ones. It does not resolve macros, all compiler paths, shader semantics, Rust imports, indirect calls, or family checks inside functions. Vendor code is excluded. Flat headers are treated as public except internal headers. Use manual review for semantic boundaries and verification on affected consumers.

**Still open.** Protect the policy, baseline, workflow and agent rules with independent owner review. Require the check before integration and restrict bypass credentials. Existing direct pushes can still land before CI runs. No repository permissions changed in this step.
