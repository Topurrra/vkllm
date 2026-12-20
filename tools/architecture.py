"""Static module inventory for first-party native code. No builds or model execution."""
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1] / "src"
POLICY = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))
ALLOWED = POLICY["allowed"]
LEGACY = {(src, dst) for src, targets in POLICY["legacy_includes"].items() for dst in targets}
NATIVE = {".h", ".hpp", ".hh", ".hxx", ".c", ".cc", ".cxx", ".cpp", ".inc", ".inl", ".cu", ".cuh", ".mm", ".hip", ".rs"}
DIRECTIVE = re.compile(r'^\s*#\s*(?:include|import)\s*([<"])([^>"]+)[>"]')


def module(path):
    if "/" not in path:
        matches = [key for key, names in POLICY["flat_sources"].items() if Path(path).stem in names]
        return matches[0] if len(matches) == 1 else None
    parts = path.split("/")
    depth = 2 if parts[0] == "backends" and len(parts) > 2 and parts[1] != "public" else 1
    key = "/".join(parts[:depth])
    return key if key in ALLOWED else None


def main():
    files = {p.relative_to(ROOT).as_posix(): p for p in ROOT.rglob("*")
             if p.suffix.lower() in NATIVE and p.is_file()
             and p.relative_to(ROOT).parts[0] != "third_party"}
    issues, debt = [], set()
    for src, path in sorted(files.items()):
        owner = module(src)
        if owner is None:
            issues.append(f"{src}: unassigned module")
            continue
        for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            match = DIRECTIVE.match(line)
            if not match:
                continue
            name = match[2].replace("\\", "/")
            bases = (path.parent, ROOT) if match[1] == '"' else (ROOT,)
            for base in bases:
                candidate = (base / name).resolve()
                if not candidate.is_relative_to(ROOT):
                    continue
                dst = candidate.relative_to(ROOT).as_posix()
                if dst in files:
                    break
            else:
                continue  # System, vendor or unresolved headers are outside this inventory.
            other = module(dst)
            if owner == other:
                continue
            if (src, dst) in LEGACY:
                debt.add((src, dst))
                continue
            public = ("/" not in dst and dst.endswith(".h") and not dst.endswith("_internal.h")) or (
                dst.startswith(f"{other}/public/") and Path(dst).suffix in {".h", ".hpp", ".hh", ".hxx"})
            if other is None or not public or other not in ["core", *ALLOWED[owner]]:
                issues.append(f"{src}:{line_no}: {owner} cannot import {other} via {dst}")
    for src, dst in sorted(LEGACY - debt):
        issues.append(f"Remove stale migration entry {src} -> {dst}")
    print(f"{len(files)} native files | {len(debt)} legacy include edges | {len(issues)} findings")
    for item in issues:
        print(item, file=sys.stderr)
    return int(bool(issues))


if __name__ == "__main__":
    sys.exit(main())
