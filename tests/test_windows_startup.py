"""Exercise Win64 stack alignment across fresh processes with a local model.

    py -3 tests/test_windows_startup.py PATH_TO_EXE PATH_TO_MODEL
"""
import subprocess
import sys
import tempfile
from pathlib import Path


def main(exe, model):
    # A single successful launch can miss the MinGW aligned YMM store fault.
    with tempfile.TemporaryDirectory() as work:
        config = Path(work) / "startup.ini"
        config.write_text(f"model = {Path(model).resolve()}\n", encoding="utf-8")
        cmd = [str(Path(exe).resolve()), "--config", str(config),
               "--gpu", "0", "--preload", "off"]
        for attempt in range(1, 13):
            result = subprocess.run(cmd, input=b"/exit\n", cwd=work,
                                    capture_output=True, timeout=90)
            output = result.stdout + result.stderr
            if result.returncode or b"/exit" not in output:
                raise SystemExit(f"Launch {attempt} failed "
                                 f"(0x{result.returncode & 0xffffffff:08X}) {output[-500:]!r}")
    print("12/12 launches reached chat and exited cleanly")


if __name__ == "__main__":
    main(*sys.argv[1:])
