# Owner benchmarks

For local Apple Silicon CLI archives see [package-macos.sh](package-macos.sh) and the [distribution guide](../docs/MACOS_DISTRIBUTION.md).

Keep benchmark launchers here. Agents prepare the command and the owner runs it. No benchmark is required for the Phase 0 design review.

| Entry | Purpose |
|---|---|
| [omlx-compare.py](omlx-compare.py) | Isolated same-session oMLX measurements invoked by the macOS launcher. [Local setup](../docs/MACOS_WORKFLOWS.md#v18-owner-comparison). |
| [macos-q8.sh](macos-q8.sh) | Owner-run Apple Silicon Q8 comparison and operation isolation. [Setup and output](../docs/MACOS_WORKFLOWS.md#q8-owner-comparison). |
| [phase0-compare.ps1](phase0-compare.ps1) | Rotating reference and candidate builds. [Instructions and results](../docs/PHASE_0_RESULTS.md). The optional Vulkan-only run checks layer placement. |
| [phase1-windows.ps1](phase1-windows.ps1) | Shared Windows launcher. See the [commands, modes and results](../docs/PHASE_1_VALIDATION.md#automated-windows-evidence-collection). |
| `vkllm-phase1-laptop.ps1` and `vkllm-phase1-pc.ps1` | Private presets on their respective machines. They select historical build paths and revisions. |
| Other `vkllm-*.ps1` and `liquid-chat.ps1` | Private historical launchers. Verify their model paths and binary revisions before reuse. |

The old `tools/phase1-windows.ps1` path only forwards existing calls. New shared launchers use descriptive names without the private `vkllm-` prefix. Keep them portable and tracked. Use ignored `*.local.*` files for new machine settings. Private files are not restored by Git. Keep private reports under `bench/reports/` where supported. Existing launchers retain their own output conventions.

For each new optimization list supported consumers, actual dispatch evidence and explicit exclusions. Prepare an unchanged reference, isolated variant and combined run for representative eligible models. Record output quality and agreement, placement, memory and timing with the [shared evidence requirements](../AGENTS.md#definition-of-done). Provide one copyable command and one report per machine where practical.
