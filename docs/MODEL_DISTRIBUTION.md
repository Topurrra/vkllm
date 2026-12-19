# Sharing vkllm model packages

GitHub releases contain the runtime and usage information. A separate model repository can host a converted checkpoint when the contributor has permission to redistribute every included component. Keep local configuration, caches, prompts, reference audio, images and generated output out of both distributions.

## Before sharing a model

1. Record the exact upstream repository and revision for each checkpoint, tokenizer, adapter and codec. Identify any fine-tune separately from its base. A filename or a compatible tensor shape cannot establish provenance.
2. Retain applicable license texts, attribution, notices and restrictions. Explain the conversion and precision changes. A new extension or quantization does not give a new license. Review the [Hub terms](https://huggingface.co/terms-of-service#-your-content) for the planned use.
3. Run the package on the intended vkllm version. Record the exact command, supported hardware, output limits and verification status. Separate conversion and compilation from runtime results. Keep unrelated models in separate repositories when automatic file selection would be ambiguous.
4. Compute SHA-256 for each payload and publish the list with the model card. Use a new private repository for staging when permitted. Review its actual file list before changing visibility. Upload the individual files or a dedicated staging folder, never the project root.

## Selected upstream terms

| Source | Publication considerations |
| --- | --- |
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) and [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | The original releases use [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). Include the license, state changes prominently, and retain relevant attribution and any applicable NOTICE material. Verify derived checkpoints separately. |
| [NVIDIA Nemotron 3.5 Lightning NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/blob/bee7596271d1495f6992ae224aefde4410e816b8/LICENSE) | OpenMDW 1.1 permits redistribution subject to its terms. Include the agreement and preserve applicable copyright and origin notices. Identify the conversion as independent. |
| [FlashHead Lite](VIDEO_DEPLOYMENT.md) | The LTX Video 0.9 VAE carries [research restrictions](https://huggingface.co/Lightricks/LTX-Video/blob/main/ltx-video-2b-v0.9.license.txt#L168). Section 4 requires enforceable downstream conditions, notice, the full license, prominent modification notices, retained rights notices and permitted use by recipients. Include section 5 and Attachment A. Check the other components separately. |

An academic purpose for the initial run does not settle the rights for downstream users. [Manual access approval on the Hub](https://huggingface.co/docs/hub/models-gated) can help manage access. A gate alone does not establish that a recipient agreement is enforceable. If the distribution terms remain unresolved, share the conversion instructions and let each researcher obtain the original files under the applicable licenses.
