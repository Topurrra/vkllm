"""Streaming writers for the manual CPU text format. No implicit online lookups."""
from pathlib import Path
import json
import os
import struct
import sys
import tempfile
import zlib

# family, pinned source revision, exact physical tensor count, payload bytes
LIGHTNING = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4"
CASCADE = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"
DIFFUSION = "google/diffusiongemma-26B-A4B-it"
MODELS = {
    DIFFUSION: (2, "cd40195554d3cfcb56f34b9adfb66efc790ed5b6", 691, 50501973624),
    LIGHTNING: (1, "bee7596271d1495f6992ae224aefde4410e816b8", 18217, 18888937436),
    # Same physical layout and the same 52-layer Vulkan path. Different revision.
    CASCADE: (1, "382ac0c782af4bf77e1648df08cbfd219b99dcf1", 18217, 18888937436),
}
TYPES = {"U8": (1, 1), "F8_E4M3": (2, 1), "BF16": (3, 2), "F32": (4, 4)}
HEADER = struct.Struct("<8s6I4Q40s24x")
ENTRY = struct.Struct("<192s6I2QI20x")


class TextWriter:
    def __init__(self, stream, spec, native=False):
        self.out = stream
        self.spec = spec
        self.native = native
        self.tok = None
        self.names = set()
        self.entries = bytearray()
        self.weight_bytes = 0
        self.out.write(bytes(HEADER.size))

    def align(self):
        self.out.write(bytes((-self.out.tell()) % 64))

    def tokenizer(self, blob):
        if self.tok is not None or type(blob) is not bytes or not 0 < len(blob) <= 128 << 20:
            raise ValueError("invalid or duplicate text tokenizer")
        self.tok = (len(blob), zlib.crc32(blob))
        self.out.write(blob)

    def tensor(self, name, dtype, shape, file, offset):
        if self.tok is None or dtype not in TYPES or not 0 < len(name) < 192:
            raise ValueError("invalid tokenizer order, tensor type or name")
        if (not name.isascii() or not all(c.isalnum() or c in "._" for c in name)
                or name in self.names or len(self.names) >= self.spec[2]):
            raise ValueError(f"duplicate or invalid text tensor {name!r}")
        self.names.add(name)
        shape = tuple(shape)
        if len(shape) > 4 or any(type(x) is not int or not 0 < x < 2**32 for x in shape):
            raise ValueError(f"bad dimensions for {name}")
        kind, size = TYPES[dtype]
        for d in shape:
            size *= d
        self.weight_bytes += size
        if self.weight_bytes > self.spec[3]:
            raise ValueError("oversized text payload")
        self.align()
        start = self.out.tell()
        file.seek(offset)
        remaining, crc = size, 0
        while remaining:
            chunk = file.read(min(remaining, 4 << 20))
            if not chunk or len(chunk) > remaining:
                raise ValueError(f"short or inconsistent source for {name}")
            crc = zlib.crc32(chunk, crc)
            self.out.write(chunk)
            remaining -= len(chunk)
        self.entries.extend(ENTRY.pack(name.encode("ascii"), kind, len(shape),
                                      *(shape + (0,) * (4 - len(shape))), start, size, crc))

    def finish(self):
        family, revision, count, expected = self.spec
        if self.tok is None or len(self.names) != count or self.weight_bytes != expected:
            raise ValueError(f"incomplete text payload ({len(self.names)} tensors, {self.weight_bytes} bytes)")
        self.align()
        directory = self.out.tell()
        self.out.write(self.entries)
        length = self.out.tell()
        size, crc = self.tok
        self.out.seek(0)
        self.out.write(HEADER.pack(b"VKLLM001" if self.native else b"VKTXT001",
                                   4 if self.native else 1, family, count, ENTRY.size, crc,
                                   zlib.crc32(self.entries), size, directory, length,
                                   expected, revision.encode("ascii")))
        self.out.flush()
        os.fsync(self.out.fileno())
        if os.fstat(self.out.fileno()).st_size != length:
            raise OSError("incomplete staged text package")


def _target(args):
    if args.download in MODELS:
        return args.download
    if not args.hf_dir:
        return None
    path = Path(args.hf_dir) / "config.json"
    if not path.is_file() or path.stat().st_size > 8 << 20:
        return None
    with path.open("rb") as src:
        cfg = json.load(src)
    if not isinstance(cfg, dict):
        raise ValueError("expected a JSON object in config.json")
    if cfg.get("model_type") == "diffusion_gemma":
        return DIFFUSION
    if cfg.get("model_type") == "nemotron_h":
        if (Path(args.hf_dir) / "hf_quant_config.json").is_file():
            return LIGHTNING
        return CASCADE
    return None


def maybe_convert(args, parser):
    target = _target(args)
    if target is None:
        if Path(args.out).suffix.lower() == ".vktxt":
            parser.error("unrecognized CPU text source, use a supported repo ID or pinned snapshot")
        return False
    if args.gguf or bool(args.download) == bool(args.hf_dir):
        parser.error("select exactly one of --download or --hf-dir")
    allowed = {"--download", "--hf-dir", "--tmp-dir", "--keep", "--no-vision", "--no-mtp"}
    for arg in sys.argv[1:]:
        if arg.startswith("--") and arg.split("=", 1)[0] not in allowed:
            parser.error(f"unsupported option for a fixed-format CPU text package: {arg}")
    out = Path(args.out).absolute()
    if out.suffix.lower() not in (".vktxt", ".vklm"):
        parser.error("give a new output filename ending in .vktxt or .vklm")
    if os.path.lexists(out):
        parser.error(f"output exists, choose a new name: {out}")
    if args.download:
        source = Path(args.tmp_dir) / ("text-" + MODELS[target][1])
    else:
        source = Path(args.hf_dir)
    kind = "Vulkan text package" if target in (LIGHTNING, CASCADE) else "text package"
    print(f"{kind} for {target}. Input files retained in {source}.", file=sys.stderr)
    if target == LIGHTNING:
        if __package__:
            from .nemotron_lightning import export_model
        else:
            from nemotron_lightning import export_model
    elif target == CASCADE:
        if __package__:
            from .nemotron_cascade import export_model
        else:
            from nemotron_cascade import export_model
    elif target == DIFFUSION:
        if __package__:
            from .diffusiongemma import export_model
        else:
            from diffusiongemma import export_model
    else:
        raise ValueError("unknown text architecture")
    # Same-directory staging. Publish without ever replacing another file,
    # even when a second converter selected the same output name.
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=out.parent, prefix=".vktext-", delete=False) as f:
            temp = Path(f.name)
            writer = TextWriter(f, MODELS[target], native=out.suffix.lower() == ".vklm")
            export_model(source, writer, download=bool(args.download))
            writer.finish()
        os.link(temp, out)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    print(f"Created {out}. Use vkllm -m {out} -p TEXT.", file=sys.stderr)
    return True
