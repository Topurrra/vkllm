"""Resolve local benchmark files for old and new versions of vkllm."""
import os
from pathlib import Path
import re
import stat


def library_root(exe):
    """Read only the shared locator, never personal inference settings."""
    directory = os.environ.get("VKLLM_MODELS_DIR")
    if directory is None:
        locator = Path(exe).resolve().with_name("vkllm-models.ini")
        if locator.is_file():
            for line in locator.read_text(encoding="utf-8-sig").splitlines():
                line = line.strip()
                if not line or line.startswith(("#", ";", "[")):
                    continue
                name, sep, value = line.partition("=")
                if not sep or name.strip().lower().replace("-", "_") != "models_dir":
                    raise ValueError(f"Invalid model library setting in {locator}")
                value = value.strip()
                quoted = re.fullmatch(r'"(.*)"\s*(?:[#;].*)?', value)
                directory = quoted[1] if quoted else re.split(r" [#;]", value, 1)[0].strip()
            if directory:
                return locator.parent / directory
    return Path(directory) if directory else None


def _regular_entry(path):
    meta = path.lstat()
    if getattr(meta, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        return False
    return not stat.S_ISLNK(meta.st_mode)


def resolve_model(original_path, exe):
    """Keep existing fixture paths, then try the library by unique filename.

    Return the original path when absent so optional workloads can stay absent.
    """
    original = Path(original_path)
    if original.is_file():
        return original
    root = library_root(exe)
    if root is None:
        return original
    if not root.is_dir():
        raise ValueError(f"Cannot open model library {root}")
    found = None

    def failed(error):
        raise error

    for folder, dirs, files in os.walk(root, onerror=failed):
        parent = Path(folder)
        if len(parent.relative_to(root).parts) > 64:
            raise ValueError(f"Model library too deep at {parent}")
        dirs[:] = [d for d in dirs if _regular_entry(parent / d)]
        for name in files:
            if os.path.normcase(name) != os.path.normcase(original.name):
                continue
            path = parent / name
            if not path.is_file() or not _regular_entry(path):
                continue
            if found is not None:
                raise ValueError(f"Ambiguous model {original.name}: {found} and {path}")
            found = path.resolve()
    return found or original
