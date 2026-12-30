# vkllm knowledge base

Start with your task. The support matrix distinguishes implemented features from owner-verified results.

| I want to… | Start here | Details |
|---|---|---|
| Use an Apple Silicon Mac | [CPU, Metal and Vulkan](MACOS_WORKFLOWS.md) | [Memory](MEMORY_REPORT.md#apple-silicon-memory-readings) · [Packaging](MACOS_DISTRIBUTION.md) |
| Run a model | [Quick start](../README.md) | [Supported models](../SUPPORTED_MODELS.md) · [Settings](SETTINGS.md) · [Full guide](FULL_GUIDE.md) |
| Track v1.12.0 & roadmap | [v1.12.0 release notes](releases/v1.12.0.md) | [M0–M8 inference roadmap](INFERENCE_ROADMAP_M0_M6.md) · [Reference repos](reference-repos.md) · [v1.11.0 notes](releases/v1.11.0.md) · [Decisions and priorities](ENGINEERING_PLAN.md) |
| Review the architecture | [Phase 0 diagrams](PHASE_0.html) · [Migration results](PHASE_0_RESULTS.md) | [Decisions and priorities](ENGINEERING_PLAN.md) · [Source audit](UNIVERSAL_ARCHITECTURE.md) |
| Change the code | [Agent rules](../AGENTS.md) · [Module map](MODULES.md) | [Projections](PROJECTION_CONTRACT.md) · [Sessions](SESSION_LIFECYCLE.md) · [Recovery](SERVICE_RECOVERY.md) |
| Merge a change | [Hybrid GitHub workflow](GITHUB_FLOW.md) | [Required checks](../.github/workflows/architecture.yml) · [Owner review](../.github/workflows/owner-review.yml) |
| Check speed or memory | [Owner scripts](../scripts/README.md) | [Evidence matrix](PHASE_1_VALIDATION.md) · [Memory](MEMORY_REPORT.md) · [Vulkan](VULKAN_ACCOUNTING.md) |
| Understand a model | [Model inventory](../SUPPORTED_MODELS.md) | [Liquid](LFM2.md) · [Lightning](NEMOTRON_LIGHTNING.md) · [SoloSpec](SOLOSPEC_RECOVERY.md) · [LoopRes](LOOPRES.md) |
| Use audio or video | [Native services](NATIVE_SERVICES.md) | [TinyASR (75 langs)](TINYASR.md) · [FastConformer](ASR.md) · [Synthesis](OMNIVOICE.md) · [FlashHead](FLASHHEAD.md) |
| Integrate an application | [Harness design](HARNESS_ARCHITECTURE.md) | [Knowledge packs](CARTRIDGES.md) · [Video deployment](VIDEO_DEPLOYMENT.md) |
| Explore planned coding improvements | [Syntax-aware speculative decoding](ENGINEERING_PLAN.md#phase-2--syntax-aware-speculative-decoding) | [Patches, templates and formatting](HARNESS_ARCHITECTURE.md#coding-edits-and-formatting) |
| Design LUT acceleration | [Hardware-adaptive LUT execution layer](LUT_EXECUTION_LAYER.md) | [Roadmap](ENGINEERING_PLAN.md#phase-2--hardware-adaptive-lut-execution-layer-planned-opt-in) · [Validation gates](PHASE_1_VALIDATION.md#planned-lut-execution-layer-validation-gates) |

**For contributors.** Update the page that owns the decision. Lead with status, the next action and the main limitation. Link to detailed evidence instead of duplicating it. Keep private reports, model paths and credentials out of shared pages.
