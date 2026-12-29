# Reference repositories

External projects checked while closing M7.3b. None of them is the vkllm engine. The production compiler stays Clang. These links are notes, not dependencies.

| Repository | What it is | What it is not |
|---|---|---|
| [xxq](https://github.com/xxq-dev/xxq) | CUDA/EXL3 inference for one Qwen4-35B checkpoint on a low-VRAM NVIDIA laptop. The published 1,600 tok/s figure is long-prompt prefill on an RTX 4050. | Not a Vulkan or Q4 `.vklm` path. Not a matched comparison for this RTX 4060 build. |
| [swage](https://github.com/codepawl/swage) | CUDA engine for train and inference, including Qwen 3.5 MoE with a hot-expert cache and CPU experts. Closest published peer: about 511 tok/s prefill for 512 tokens on an RTX 3060. | Not Vulkan. Its fast prefill is Tensor Core MMQ. |
| [LocalMaxxer](https://github.com/LocalMaxxer/LocalMaxxer) | Rust + Vulkan app aimed at 8 GB GPUs. Hot experts stay on the GPU, the rest run on the CPU, and a drafter raises decode. | Its own RTX 4060 table is 270 tok/s prefill, not 1,000. The 1,000+ column is a larger-GPU bandwidth table. |
| [llama.blood](https://github.com/Heman10x-NGU/llama.blood) | Small Metal/CUDA engine for shared-prefix multi-agent decode. The 3.92x figure is 16 agents on an H100. | No MoE, no Vulkan, no Windows build. Faster prompt reading is listed as future work. |
| [weightsmith](https://github.com/matt-quant-heads-io/weightsmith) | A lab where a model edits another network's weights and the result is replayed. | Not an inference engine. |
| [nanoclimb](https://github.com/paradigmxyz/nanoclimb) | A runner that resets a coding agent and keeps only the best verified artifact. | Not an inference engine. |
| [OpenStriker](https://github.com/Toolbloxindex/OpenStriker) | A verification harness for research claims, with exact-arithmetic and Lean gates. | Not an inference engine. |
| [FTLC](https://github.com/rysana-os/ftlc) | An experimental C23 compiler. Checked against Clang on the production Q4 expert kernel. Same bits, slower. | Not used. vkllm stays on Clang. |

Checked 2026-12-28. Do not treat a number from one of these repos as a vkllm result unless the model, quant, device, prompt length and backend match.
