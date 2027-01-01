"""Assemble the bundled third-party notices for standalone release binaries."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
THIRD = ROOT / "src" / "third_party"


def component_licenses():
    stb = (THIRD / "stb_image.h").read_text(encoding="utf-8")
    mit = stb[stb.index("ALTERNATIVE A - MIT License"):].split("-----", 1)[0].strip()
    if "Copyright" not in mit or "SOFTWARE." not in mit:
        raise ValueError("stb_image notice not found")
    return {
        "licenses/Apache-2.0.txt": (THIRD / "Apache-2.0.txt").read_bytes(),
        "licenses/cJSON.txt": (THIRD / "cJSON_LICENSE").read_bytes(),
        "licenses/stb_image.txt": (mit + "\n").encode(),
        "licenses/preact.txt": (ROOT / "ui" / "preact_LICENSE").read_bytes(),
    }


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print("""vkllm third-party notices

These notices concern third-party components. They do not set the license
for vkllm itself or for separately obtained models, drivers or media.

Vulkan declarations, Copyright 2015-2024 The Khronos Group Inc. (Apache-2.0).
Native multilingual ASR, spoken language ID, and paragraphing follow the tinyasr
architecture (https://github.com/dkaraush/tinyasr, Apache-2.0) and Silero VAD (MIT);
no external ASR runtime or model weights are bundled.
The portrait renderer follows the SoulX-FlashHead design
https://github.com/Soul-AILab/SoulX-FlashHead/tree/95eb6daa3fef29601cd72ac57b5dbc25dbc59f8b
The hardware-adaptive LUT execution layer and .vklut cache follow ideas from
Neuron.ttf (https://github.com/M4cs/Neuron.ttf), T-MAC, FLUTE, LUT-GEMM and bitnet.cpp.
No model weights, FFmpeg, CUDA or Python interpreter are distributed here.
The embedded Web Studio UI bundles Preact (MIT); see the cJSON, stb_image, and Preact notices below for their MIT terms.""")
    for name, data in component_licenses().items():
        print("\n---", name, "---\n")
        print(data.decode("utf-8").rstrip())
