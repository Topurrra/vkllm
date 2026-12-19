"""Offline Smart Auto checks with local models. Usage: py -3 tests/test_auto.py [EXE]."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from model_library import resolve_model


def check_auto(exe, work, skip_missing):
    empty = work / "empty.ini"
    empty.touch()
    saved = work / "saved.ini"

    def locate(name):
        return resolve_model(ROOT / name, exe)

    dense = locate("qwen3.5-4b-heretic.q4pc")
    moe = locate("qwen4-35b-heretic-fable5-q4.vklm")
    missing = [m.name for m in (dense, moe) if not m.is_file()]
    if missing:
        message = "Set VKLLM_MODELS_DIR or provide a library file for " + ", ".join(missing)
        if skip_missing:
            print("skipped:", message)
            return
        raise SystemExit(message)

    def invoke(hw, *args, fail=False):
        env = dict(os.environ, VKLLM_AUTO_HW=hw, VKLLM_AUTO_SELFTEST="2",
                   HF_HUB_OFFLINE="1")
        env.pop("VKLLM_AUTO_FAKE", None)
        proc = subprocess.run([exe, "--config", empty, *args], cwd=work,
                              capture_output=True, encoding="utf-8", env=env,
                              stdin=subprocess.DEVNULL, timeout=30)
        out = proc.stdout + proc.stderr
        assert (proc.returncode != 0) == fail, (hw, args, out)
        assert "self-test: GPU" not in out, out
        return out

    def plan(hw, model, *extra):
        out = invoke(hw, "-m", model, "--auto", "--dry-run", *extra)
        assert str(model) in out and "simulated host profile" in out, out
        assert "GPU not inspected" in out, out
        # Simulated cards and dry runs never authorize an actual GPU.
        assert "Allowed decode=0, prompt-only=0, draft=0" in out, out
        rows = re.findall(r"^  (\w+)\s+= (.*?)  \[([^\]]+)\] (.+)$", out, re.M)
        assert all(origin.strip() and reason.strip() for _, _, origin, reason in rows)
        items = {key: value.strip('"') for key, value, _, _ in rows}
        for key in ("gpu_layers", "draft_gpu_layers"):
            assert items[key] == "0", (hw, key, items)
        assert items["gpu_prefill_only"] == "off" and int(items["context"]) > 0
        mem = re.search(r"Host peak estimate ([\d.]+) GiB; simulated available ([\d.]+) GiB", out)
        assert mem and float(mem[1]) > 0 and float(mem[2]) > 0, out
        assert "Mapped target" in out and "Retained scratch" in out
        if "Fit: fits" in out:
            assert float(mem[1]) <= float(mem[2]) + 0.01, out
        assert not saved.exists() and not empty.read_bytes()
        return items

    laptop = "ram=40,free=16,gpu=integrated,cores=4,coop=1"
    desktop = "ram=64,gpu=discrete,vram=8,cores=24"
    scenarios = ["ram=16,gpu=none,cores=8", laptop, desktop]
    scenarios += [f"ram={ram},gpu=integrated,coop={coop},cores=8"
                  for ram in (16, 32, 40, 48, 64) for coop in (0, 1)]
    scenarios += [f"ram=64,gpu=discrete,vram={v}" for v in (4, 5, 6, 12, 16, 24, 32)]
    for hw in scenarios:
        for model in (dense, moe):
            items = plan(hw, model)
            assert items["preload"] == items["engram_cache"] == "off", (hw, items)
            assert items["draft_model"] == ""
            assert int(items["threads"]) > 0 and int(items["batch"]) > 0

    pinned = plan(desktop, dense, "--threads", "2", "--context", "2048",
                  "--mtp", "off", "--gpu", "0", "--auto-write", saved)
    assert (pinned["threads"], pinned["context"], pinned["mtp"]) == ("2", "2048", "off")
    for name in ("bench/q4b-q8.vklm", "bench/minicpm5-1b-q8.vklm"):
        model = locate(name)
        if model.is_file():
            plan(laptop, model)
    draft = locate("qwen3.5-4b.dflash")
    if draft.is_file():
        assert plan(desktop, dense, "--draft-model", draft)["draft_model"] == str(draft)
    refused = invoke(desktop, "-m", dense, "--gpu", "1", "--dry-run", fail=True)
    assert "GPU" in refused and "dry run" in refused, refused
    assert "Models for this PC" in invoke(laptop, "--auto")
    invoke(desktop, "-m", dense, "--gpu", "0", "--auto-write", saved)
    assert re.search(r"^gpu_layers\s*=\s*0$", saved.read_text(encoding="utf-8"), re.M)
    print(f"Smart Auto passed for {len(scenarios)} simulated hosts, pins and offline admission")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", nargs="?", type=Path, default=Path(os.getenv("VKLLM_EXE", ROOT / "vkllm.exe")))
    parser.add_argument("--skip-missing", action="store_true")
    args = parser.parse_args()
    exe = args.exe.resolve()
    if not exe.exists() and exe.with_suffix(".exe").exists():
        exe = exe.with_suffix(".exe")
    with tempfile.TemporaryDirectory() as scratch:
        check_auto(exe, Path(scratch), args.skip_missing)
