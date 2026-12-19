"""Make a model-free runtime kit or install a trusted kit side-by-side.

No dependency installation, network access, service restart or automatic execution.
The deployer obtains the archive digest over a separately trusted channel.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
VERSION = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,62}")
EXES = {"vkllm.exe", "vkllm"}
COMMON = {
    "tools/flashhead_server.py", "tools/video_service.py", "tools/video_supervisor.py",
    "docs/FLASHHEAD.md", "docs/VIDEO_DEPLOYMENT.md", "NOTICES.txt",
    "licenses/Apache-2.0.txt", "licenses/cJSON.txt", "licenses/stb_image.txt",
}
LEGAL = {"licenses/vkllm-terms.txt", "licenses/build-notices.txt"}
SERVICE_DOCS = {"docs/NATIVE_SERVICES.md", "docs/ASR.md", "docs/SHERPA.md",
                "docs/OMNIVOICE.md", "docs/GIGAAM.md", "docs/AI_GUIDE_HANDOFF.md",
                "docs/GIGAAM_GRAPH.md", "docs/OMNIVOICE_GRAPH.md", "docs/OMNI_CODEC.md"}
MAX_TOTAL = 256 << 20
MANIFEST = "manifest.json"


def build(args):
    if not VERSION.fullmatch(args.version):
        raise ValueError("invalid version")
    if bool(args.terms) != bool(args.build_notices):
        raise ValueError("supply both owner-approved terms and build notices, or neither for an internal kit")
    if args.exe.is_symlink() or not args.exe.is_file() or args.exe.stat().st_size > MAX_TOTAL:
        raise ValueError("expected a standalone native executable")
    with args.exe.open("rb") as src:
        magic = src.read(4)
    if magic.startswith(b"MZ"):
        exe = "vkllm.exe"
    elif magic in (b"\x7fELF", b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe"):
        exe = "vkllm"
    else:
        raise ValueError("unsupported executable format")
    files = {exe: args.exe.read_bytes()}
    for path in sorted(COMMON | SERVICE_DOCS):
        if path.startswith(("docs/", "tools/")):
            files[path] = (ROOT / path).read_bytes()
    from release_notices import component_licenses
    files.update(component_licenses())
    for name, path in (("vkllm-terms", args.terms), ("build-notices", args.build_notices)):
        if path:
            if not 0 < path.stat().st_size <= 2 << 20:
                raise ValueError("invalid license text size")
            data = path.read_text(encoding="utf-8-sig")
            if not data.strip() or "\0" in data:
                raise ValueError("license text cannot be empty or binary")
            files[f"licenses/{name}.txt"] = data.encode()
    scope = "terms-supplied" if args.terms else "internal-only"
    files["NOTICES.txt"] = (
        f"vkllm runtime {args.version} ({scope})\n"
        "No model, portrait, recording, FFmpeg or Python interpreter is included.\n"
        "Review model, compiler/runtime, asset and codec terms separately.\n"
        "cJSON and stb_image use the included MIT notices.\n"
        "Vulkan headers copyright 2015-2024 The Khronos Group Inc. Apache-2.0.\n"
        "Sherpa-ONNX C API declarations, k2-fsa/sherpa-onnx v2.0.3, Apache-2.0.\n"
        "The Sherpa and ONNX Runtime libraries are not bundled.\n"
        "Native portrait renderer adapted for vkllm from the SoulX-FlashHead design.\n"
        "https://github.com/Soul-AILab/SoulX-FlashHead/tree/95eb6daa3fef29601cd72ac57b5dbc25dbc59f8b\n"
        "See licenses/ and docs/VIDEO_DEPLOYMENT.md. No grant is inferred from packaging.\n"
    ).encode()
    files[MANIFEST] = json.dumps({
        "format": 1, "version": args.version, "scope": scope,
        "sha256": {p: hashlib.sha256(x).hexdigest() for p, x in files.items()}
    }, indent=2, sort_keys=True).encode()
    if sum(map(len, files.values())) > MAX_TOTAL:
        raise ValueError("runtime kit exceeds size limit")
    with args.output.open("xb") as out:
        try:
            with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for name, data in sorted(files.items()):
                    archive.writestr(name, data)
        except BaseException:
            out.close()
            args.output.unlink(missing_ok=True)
            raise
    print(scope, args.output, hashlib.sha256(args.output.read_bytes()).hexdigest())


def install(args):
    if args.kit.stat().st_size > MAX_TOTAL + (2 << 20):
        raise ValueError("archive too large")
    with args.kit.open("rb") as src:
        digest = hashlib.sha256()
        while block := src.read(1 << 20):
            digest.update(block)
        if digest.hexdigest() != args.sha256.lower():
            raise ValueError("archive digest mismatch")
        src.seek(0)
        with zipfile.ZipFile(src) as archive:
            names = set(archive.namelist())
            if (len(names) != len(archive.infolist()) or len(names & EXES) != 1 or
                    not names <= COMMON | SERVICE_DOCS | LEGAL | EXES | {MANIFEST} or
                    not COMMON | {MANIFEST} <= names or
                    sum(i.file_size for i in archive.infolist()) > MAX_TOTAL or
                    archive.getinfo(MANIFEST).file_size > 16384):
                raise ValueError("unexpected kit layout")
            manifest = json.loads(archive.read(MANIFEST))
            scope = manifest["scope"]
            version = manifest["version"]
            if (manifest["format"] != 1 or not VERSION.fullmatch(version) or
                    scope not in ("internal-only", "terms-supplied") or
                    names & LEGAL != (LEGAL if scope == "terms-supplied" else set()) or
                    set(manifest["sha256"]) != names - {MANIFEST}):
                raise ValueError("invalid runtime manifest")
            if scope == "internal-only" and not args.internal:
                raise ValueError("internal kit requires --internal on a development machine")
            args.root.mkdir(parents=True, exist_ok=True)
            final = args.root / ("runtime-" + version)
            if final.exists() or final.is_symlink():
                raise ValueError("version already installed, choose a fresh version")
            stage = Path(tempfile.mkdtemp(dir=args.root, prefix=".staging-"))
            try:
                for name in sorted(names):
                    data = archive.read(name)
                    if name != MANIFEST and hashlib.sha256(data).hexdigest() != manifest["sha256"][name]:
                        raise ValueError(f"corrupt kit entry {name}")
                    path = stage / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                    if name in EXES:
                        path.chmod(0o755)
                stage.rename(final)
            except BaseException:
                shutil.rmtree(stage, ignore_errors=True)
                raise
    print("Installed", final, "Previous versions and service selection unchanged.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    make = modes.add_parser("build")
    make.add_argument("--exe", type=Path, required=True)
    make.add_argument("--version", required=True)
    make.add_argument("--output", type=Path, required=True)
    make.add_argument("--terms", type=Path)
    make.add_argument("--build-notices", type=Path)
    make.set_defaults(func=build)
    add = modes.add_parser("install")
    add.add_argument("--kit", type=Path, required=True)
    add.add_argument("--sha256", required=True)
    add.add_argument("--root", type=Path, required=True)
    add.add_argument("--internal", action="store_true")
    add.set_defaults(func=install)
    args = parser.parse_args()
    try:
        args.func(args)
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
