#!/bin/sh
# No signing, network, private settings or model files. Refuse existing outputs.
set -eu
if [ "$#" -ne 3 ]; then
    echo "Usage: $0 /absolute/path/to/vkllm OUTPUT.zip REVIEWED_LICENSES_DIR" >&2
    exit 2
fi
[ "$(uname -s)" = Darwin ] || { echo "Requires macOS" >&2; exit 1; }
exec python3 - "$@" <<'PY'
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

binary, archive, notices = map(Path, sys.argv[1:])
if not binary.is_absolute() or not binary.is_file() or not os.access(binary, os.X_OK):
    sys.exit("Select an executable by absolute path")
if archive.suffix != ".zip" or not archive.parent.is_dir() or any(c in archive.name for c in "\n\r\\"):
    sys.exit("Select a new .zip file in an existing directory")
checksum = archive.with_name(archive.name + ".sha256")
if any(os.path.lexists(x) for x in (archive, checksum)):
    sys.exit("Archive or checksum already exists")
if not notices.is_dir() or notices.is_symlink():
    sys.exit("Select a directory of reviewed license and notice texts")
files = sorted(notices.iterdir())
if not files or any(f.is_symlink() or not f.is_file() or f.name.startswith(".") or
                    f.suffix.lower() not in ("", ".txt", ".md") or
                    any(c in f.name for c in "\n\r\\") for f in files):
    sys.exit("Use a nonempty flat directory containing only reviewed text files")
def tool(*args):
    return subprocess.check_output(args, text=True)
if "arm64" not in tool("/usr/bin/lipo", "-archs", binary).split():
    sys.exit("Missing arm64 slice")
deps = tool("/usr/bin/otool", "-arch", "arm64", "-L", binary).splitlines()[1:]
entries = {"bin/vkllm": binary.read_bytes(),
           "dependencies.txt": ("\n".join(deps)+"\n").encode()}
for f in files:
    entries["licenses/"+f.name] = f.read_text(encoding="utf-8").encode()
entries["SHA256SUMS"] = "".join(hashlib.sha256(data).hexdigest()+"  "+name+"\n"
                                for name, data in entries.items()).encode()
# Keep timestamps and modes independent of the machine packaging the inputs.
with tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
    payload = Path(tmp)/"payload"
    with zipfile.ZipFile(payload,"x") as z:
        for name, data in entries.items():
            info = zipfile.ZipInfo("vkllm-macos-arm64/"+name)
            info.create_system = 3
            info.external_attr = (0o100755 if name=="bin/vkllm" else 0o100644) << 16
            z.writestr(info,data)
    digest = Path(tmp)/"checksum"
    digest.write_text(hashlib.sha256(payload.read_bytes()).hexdigest()+"  "+archive.name+"\n")
    os.link(payload,archive)
    os.link(digest,checksum)
print("Created",archive,"and",checksum)
PY
