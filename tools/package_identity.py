"""A prefix selects a candidate reader. Every reader must still validate its own layout."""
from dataclasses import dataclass
from typing import Optional
import struct


@dataclass(frozen=True)
class PackageIdentity:
    kind: str
    state: str
    version: Optional[int] = None
    tag: Optional[str] = None
    route: str = ""
    reason: str = ""


_MEDIA = {"FH01": "--animate", "FH02": "--animate", "AS01": "--transcribe",
          "AS02": "--transcribe", "GA01": "--transcribe", "OV01": "--synthesize"}
_TEXT = {1: "Lightning", 2: "DiffusionGemma"}


def header_identity(head):
    if head.startswith(b"GGUF"):
        if len(head) < 8:
            return PackageIdentity("gguf", "invalid", reason="truncated GGUF version")
        version = struct.unpack_from("<I", head, 4)[0]
        if version == 3:
            return PackageIdentity("gguf", "recognized", version, route="gguf-reader")
        return PackageIdentity("gguf", "unsupported", version, reason="native GGUF requires v3")
    if len(head) < 8:
        return PackageIdentity("unknown", "invalid", reason="truncated model signature")
    kind = {b"VKLLM001": "native", b"QWEN4PC1": "legacy-qwen4pc1",
            b"VKTXT001": "legacy-vktxt001"}.get(head[:8])
    if not kind:
        return PackageIdentity("unknown", "unsupported", reason="unrecognized model signature")
    version = struct.unpack_from("<I", head, 8)[0] if len(head) >= 12 else None
    if len(head) < 16:
        return PackageIdentity(kind, "invalid", version, reason="truncated model identity")
    field = struct.unpack_from("<I", head, 12)[0]
    if (kind == "legacy-vktxt001" and version == 1) or (kind == "native" and version == 4):
        if field not in _TEXT:
            return PackageIdentity(kind, "unsupported", version, reason="unsupported text package family")
        return PackageIdentity(kind, "recognized", version, _TEXT[field], "-m FILE")
    pilot = kind == "native" and version == 3
    if (kind != "legacy-vktxt001" and version in (1, 2)) or pilot:
        if not field:
            return PackageIdentity(kind, "invalid", version, reason="empty tensor directory")
        if pilot:
            return PackageIdentity(kind, "recognized", version, "dense-pilot", "--dense-layout")
        return PackageIdentity(kind, "recognized", version, "classic", "classic-reader")
    if kind == "native":
        tag = head[12:16].decode("ascii", "replace")
        if version == 5 and tag in _MEDIA:
            return PackageIdentity(kind, "recognized", version, tag, _MEDIA[tag])
        if version == 6 and tag == "LR01":
            return PackageIdentity(kind, "recognized", version, tag,
                                   "--loopres -m FILE --raw -p TEXT --gpu 0",
                                   "manual raw CPU route; header recognition does not validate the graph or authorize execution")
        if version in (5, 6):
            return PackageIdentity(kind, "unsupported", version, reason="unsupported graph tag")
    return PackageIdentity(kind, "unsupported", version, reason="unsupported model version")


def identify(path):
    try:
        with open(path, "rb", buffering=0) as f:
            return header_identity(f.read(16))
    except FileNotFoundError as e:
        return PackageIdentity("unknown", "absent", reason=str(e))
    except OSError as e:
        return PackageIdentity("unknown", "io-error", reason=str(e))


def require_operation(ident, operation):
    """Gate offline readers by layout, independently of engine execution support."""
    if operation == "xray" and ident.kind == "gguf" and ident.version in (2, 3):
        return  # The offline decoder also understands older GGUF v2.
    if ident.state == "recognized":
        if operation == "dense-layout" and ident.route == "--dense-layout":
            return
        if ident.route == "classic-reader" and (operation in ("xray", "ceiling") or
                                                (operation == "requant" and ident.version == 2)):
            return
    detail = ident.reason or ident.route
    raise ValueError(f"{operation} cannot read {ident.kind} v{ident.version} ({detail})")
