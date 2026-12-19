"""Download pinned FlashHead Lite or Pro weights, convert once and render locally."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import wave

from flashhead import (FILES_BY_VARIANT, HEADER, pack, package_size_estimate,
                       package_source_url, package_spec)
from flashhead_server import add_compute_options, planning_flags

ROOT = Path(__file__).resolve().parents[1]
KIOSK = Path.home() / "Desktop/AI-Guide/Ai/kiosk"
PRESETS = {
    "kiosk": {
        "portrait": KIOSK / "kiosk-flashhead/static/guide.png",
        "audio": KIOSK / "public/samples/guide-0-amber.wav",
    },
}


def prepare(model, half, clear, variant="lite"):
    if model.is_file():
        _files, tag, count, schema = package_spec(variant)
        with model.open("rb") as src:
            header = src.read(HEADER.size)
        if len(header) != HEADER.size:
            raise ValueError(f"Existing model has a short package header: {model}")
        magic, version, actual_tag, actual_count, actual_half, total, actual_schema = HEADER.unpack(header)
        if (magic != b"VKLLM001" or version != 5 or actual_tag != tag or actual_count != count
                or actual_half != int(bool(half)) or total != model.stat().st_size or actual_schema != schema):
            raise ValueError(f"Existing package does not match requested FlashHead {variant} precision: {model}")
        print(f"Using {model.name}", flush=True)
        return
    cache = ROOT / f"hf_download_tmp/flashhead-{variant}"
    files = FILES_BY_VARIANT[variant]
    needed = package_size_estimate(variant, half)
    downloads = []
    for name, (relative, length, _, _kind) in files.items():
        path = cache / relative
        if path.exists():
            if path.stat().st_size != length:
                raise ValueError(f"Unexpected file size, inspect {path}")
            continue
        partial = path.with_suffix(path.suffix + ".part")
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > length:
            raise ValueError(f"Oversized partial download, inspect {partial}")
        needed += length - offset
        url = package_source_url(variant, name, relative)
        downloads.append((path, partial, url, length))
    if shutil.disk_usage(ROOT).free < needed + (256 << 20):
        raise ValueError(f"Need about {needed / 1e9:.2f} GB plus 256 MiB free on the project drive")
    for path, partial, url, length in downloads:
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Fetching {path.relative_to(cache)} ({length / 1e9:.2f} GB)", flush=True)
        if not partial.exists() or partial.stat().st_size < length:
            subprocess.run([
                "curl.exe" if os.name == "nt" else "curl", "-q", "--fail", "--location",
                "--proto", "=https", "--proto-redir", "=https", "--retry", "4",
                "--continue-at", "-", "--progress-bar", "--output", str(partial), url,
            ], check=True)
        if partial.stat().st_size != length:
            raise ValueError(f"Short download at {partial}. Rerun to resume.")
        partial.rename(path)
    print("Checking the three SHA-256 hashes and converting to .vklm ...", flush=True)
    pack(cache, model, half, variant)
    if clear:
        # Remove only files downloaded by this invocation after verified conversion.
        for path, _, _, _ in downloads:
            path.unlink()


def default_executable():
    name = "vkllm.exe" if os.name == "nt" else "vkllm"
    # Use only a checkout-local build. Explicit --exe always wins.
    candidates = [ROOT / "build/fh-commercial" / name, ROOT / "build/fh-opt" / name,
                  ROOT / "build/fh-native" / name, ROOT / name]
    return next((path for path in candidates if path.is_file()), ROOT / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("kiosk", "portable"), default="kiosk",
                        help="kiosk uses the named local sample paths; portable requires explicit assets and executable")
    parser.add_argument("--portrait", type=Path, help="portrait image (required by portable preset)")
    parser.add_argument("--audio", type=Path, help="PCM16 WAV input (required by portable preset)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--exe", type=Path, help="vkllm executable (required by portable preset)")
    parser.add_argument("--variant", choices=("lite", "pro"), default="lite",
                        help="FlashHead checkpoint family; default: lite")
    parser.add_argument("--f16", action="store_true", help="use the smaller mixed-precision package")
    parser.add_argument("--clean", action="store_true", help="remove new source downloads after conversion")
    parser.add_argument("--short", action="store_true", help="render only the first 0.96 seconds")
    parser.add_argument("--gpu", choices=["auto", "0", "-1"], default="auto")
    parser.add_argument("--gpu-device", type=int, help="require this Vulkan device index")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--seed", type=int, default=42)
    add_compute_options(parser)
    args = parser.parse_args()
    if args.preset == "portable":
        missing = [flag for flag, value in (("--portrait", args.portrait), ("--audio", args.audio),
                                            ("--exe", args.exe)) if value is None]
        if missing:
            parser.error(f"--preset portable requires explicit {' '.join(missing)}")
    else:
        preset = PRESETS[args.preset]
        args.portrait = args.portrait or preset["portrait"]
        args.audio = args.audio or preset["audio"]
        args.exe = args.exe or default_executable()
    short = args.short
    if args.gpu_device is not None and (args.gpu_device < 0 or args.gpu == "0"):
        parser.error("--gpu-device requires a nonnegative index and Vulkan")
    if not 0 <= args.seed <= 2147483647 or (args.threads is not None and args.threads < 1):
        parser.error("expected seed 0..2147483647 and a positive thread count")
    options = [*args.compute_options, "--seed", str(args.seed)]
    options.extend(planning_flags(args.auto, args.ram_limit_mib))
    if args.gpu_device is not None:
        options.extend(("--gpu-device", str(args.gpu_device)))
    if args.threads is not None:
        options.extend(("-t", str(args.threads)))
    for path in (args.exe, args.portrait, args.audio):
        if not path.is_file():
            parser.error(f"Missing file {path}")
    output = args.output or ROOT / time.strftime("flashhead-%Y%m%d-%H%M%S.avi")
    if output.exists() or output.suffix.lower() != ".avi" or not output.parent.is_dir():
        parser.error("Choose a new .avi file in an existing folder")
    suffix = "-f16" if args.f16 else ""
    model = ROOT / f"flashhead-{args.variant}{suffix}.vklm"
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".vkfh-") as temp:
        audio = args.audio
        with wave.open(str(audio), "rb") as source:
            rate = source.getframerate()
            if (source.getnchannels() not in (1, 2) or source.getsampwidth() != 2
                    or not 8000 <= rate <= 48000 or source.getnframes() <= 0
                    or (not short and source.getnframes() > 35 * rate)):
                parser.error("Select a PCM16 mono/stereo WAV, 8-48 kHz, up to 35 seconds")
            if short:
                audio = Path(temp) / "clip.wav"
                with wave.open(str(audio), "wb") as clip:
                    clip.setparams(source.getparams())
                    clip.writeframes(source.readframes(rate * 24 // 25))
        prepare(model, args.f16, args.clean, args.variant)
        subprocess.run([str(args.exe.resolve()), "--animate", "-m", str(model), "--gpu", args.gpu,
                        "--portrait", str(args.portrait), "--audio", str(audio),
                        "--video", str(output), *options], check=True)
    print(f"Video saved to {output.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, FloatingPointError, EOFError, wave.Error, subprocess.CalledProcessError) as exc:
        sys.exit(f"FlashHead stopped: {exc}")
