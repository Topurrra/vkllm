"""Tests for --auto: the settings it picks for pretend PCs (VKLLM_AUTO_HW), for a small dense model and a big MoE model.

Only the header of each model file is read and nothing is run: --auto --dry-run prints the plan and exits, so no GPU
is needed and nothing is written. The expected values are the rules in src/auto.c (see the comment above need_gb).

    py -3 tests/test_auto.py [path\\to\\vkllm.exe]        (default: VKLLM_EXE, else vkllm.exe in the repo folder)
"""
import os, re, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("VKLLM_EXE", os.path.join(ROOT, "vkllm.exe"))
M4B = os.path.join(ROOT, "qwen3.5-4b-heretic.q4pc")
M35 = os.path.join(ROOT, "qwen4-35b-heretic-fable5-q4.vklm")
M4B_Q8 = os.path.join(ROOT, "bench", "q4b-q8.vklm")   # Qwen3.5-4B with 8-bit weights (only the header is read)
DFLASH = os.path.join(ROOT, "qwen3.5-4b.dflash")       # a DFlash draft (magic DFLASH1)
EMPTY = os.path.join(tempfile.gettempdir(), "vkllm_auto_test_empty.ini")
open(EMPTY, "w").close()

fails = 0
checks = 0


def plan(hw, model, extra=()):
    env = dict(os.environ, VKLLM_AUTO_HW=hw)
    t0 = time.time()
    r = subprocess.run([EXE, "--config", EMPTY, "-m", model, *extra, "--auto", "--dry-run"], env=env, capture_output=True, text=True, timeout=30)
    dt = time.time() - t0
    assert r.returncode == 0, (hw, r.returncode, r.stderr)
    out = r.stderr + r.stdout
    items = {}
    for m in re.finditer(r"^  ([a-z_]+)\s+= (\S+)\s+# (.*)$", out, re.M):
        items[m.group(1)] = (m.group(2), m.group(3))
    # an item must always give a reason
    for k, (v, why) in items.items():
        assert why.strip(), (hw, k)
    mem = re.search(r"RAM plan: (.*?) = ([0-9.]+) of ([0-9.]+) GB usable", out)
    assert mem, (hw, out)
    return items, out, (mem.group(1), float(mem.group(2)), float(mem.group(3))), dt


def check(label, cond, detail=""):
    global fails, checks
    checks += 1
    if not cond:
        fails += 1
        print("FAIL", label, detail)


def row(name, hw, model, want, absent=()):
    items, out, (parts, need, usable), dt = plan(hw, model)
    for k, v in want.items():
        got = items.get(k, (None,))[0]
        check(f"{name} {os.path.basename(model)}: {k} == {v}", got == str(v), f"got {got}")
    for k in absent:
        check(f"{name} {os.path.basename(model)}: no {k}", k not in items, f"got {items.get(k)}")
    # the memory rule: unless the weights are read on demand, everything planned fits in the usable RAM
    if "on demand" not in parts:
        check(f"{name} {os.path.basename(model)}: plan {need} fits {usable}", need <= usable + 0.05)
    check(f"{name}: dry run is quick", dt < 3.0, f"{dt:.1f}s")
    return items


if not os.path.exists(EXE) and os.path.exists(EXE + ".exe"):   # run_tests.sh passes ./vkllm; on Windows the file is vkllm.exe
    EXE += ".exe"
assert os.path.exists(EXE), EXE
assert os.path.exists(M4B) and os.path.exists(M35)

# ---- 4B dense (3.1 GB)
row("no GPU 16 GB", "ram=16,gpu=none,cores=8", M4B, dict(gpu_layers=0, preload="on"), ["gpu_experts", "kv_type", "context"])
row("no GPU 8 GB", "ram=8,gpu=none,cores=4", M4B, dict(gpu_layers=0, preload="on"))
for ram in (16, 32, 40, 64):
    row(f"built-in GPU {ram} GB, no matrix units", f"ram={ram},gpu=integrated,cores=8", M4B, dict(gpu_layers=0, preload="on"), ["gpu_experts", "gpu_expert_cache"])
    row(f"built-in GPU {ram} GB, matrix units", f"ram={ram},gpu=integrated,coop=1,cores=8", M4B, dict(gpu_layers=-1, preload="on"), ["draft_gpu_layers"])
row("4 GB card", "ram=16,gpu=discrete,vram=4", M4B, dict(gpu_layers=-1, preload="on"), ["gpu_experts"])
row("6 GB card", "ram=32,gpu=discrete,vram=6", M4B, dict(gpu_layers=-1, preload="on"))
row("8 GB card", "ram=64,gpu=discrete,vram=8", M4B, dict(gpu_layers=-1, preload="on"), ["draft_tokens"])
row("16 GB card", "ram=32,gpu=discrete,vram=16", M4B, dict(gpu_layers=-1, preload="on"))
row("24 GB card", "ram=64,gpu=discrete,vram=24", M4B, dict(gpu_layers=-1, preload="on"))

# ---- 35B MoE (32.7 GB file: 18.6 experts, 11.5 Engram table, 1.7 dense)
row("no GPU 64 GB", "ram=64,gpu=none,cores=16", M35, dict(gpu_layers=0, preload="on", engram_cache="on"))
row("no GPU 32 GB", "ram=32,gpu=none,cores=8", M35, dict(gpu_layers=0, preload="on", engram_cache="off"))
row("no GPU 16 GB", "ram=16,gpu=none,cores=8", M35, dict(gpu_layers=0, preload="off", engram_cache="off"))
row("built-in GPU 16 GB (matrix units)", "ram=16,gpu=integrated,coop=1", M35, dict(gpu_layers=0, preload="off", engram_cache="off"), ["gpu_experts", "gpu_expert_cache"])
row("built-in GPU 32 GB, no matrix units", "ram=32,gpu=integrated", M35, dict(gpu_layers=0, preload="on", engram_cache="off"), ["gpu_experts", "gpu_expert_cache"])
row("built-in GPU 32 GB, matrix units", "ram=32,gpu=integrated,coop=1", M35,
    dict(gpu_layers=-1, gpu_experts=0, gpu_expert_cache=0, preload="on", engram_cache="off"))
row("built-in GPU 40 GB, no matrix units", "ram=40,gpu=integrated", M35, dict(gpu_layers=0, preload="on", engram_cache="on"))
row("built-in GPU 48 GB, matrix units", "ram=48,gpu=integrated,coop=1", M35,
    dict(gpu_layers=-1, gpu_experts=0, gpu_expert_cache=0, preload="on", engram_cache="on"))
# the free RAM, not only the total, counts: 40 GB with 20 GB used by other programs
row("built-in GPU 40 GB, 20 GB free", "ram=40,free=16,gpu=integrated,coop=1", M35, dict(gpu_layers=0, preload="off", engram_cache="off"))
row("4 GB card", "ram=32,gpu=discrete,vram=4", M35, dict(gpu_layers=-1, gpu_experts=0, gpu_expert_cache=-1, preload="on", engram_cache="off"))
row("5 GB card", "ram=64,gpu=discrete,vram=5", M35, dict(gpu_layers=-1, gpu_experts=0, gpu_expert_cache=-1, preload="on", engram_cache="on"))
# this PC (RTX 4060 8 GB, 64 GB RAM): what vkllm.ini has by hand
row("8 GB card, 64 GB (this PC)", "ram=64,gpu=discrete,vram=7.8,cores=24", M35,
    dict(gpu_layers=-1, gpu_experts=-1, gpu_expert_cache=-1, mtp="on", draft_tokens=4, preload="on", engram_cache="on", draft_model="(none)"))
row("12 GB card", "ram=32,gpu=discrete,vram=12", M35, dict(gpu_layers=-1, gpu_experts=-1, preload="on", engram_cache="off"))
row("16 GB card", "ram=64,gpu=discrete,vram=16", M35, dict(gpu_layers=-1, gpu_experts=-1, gpu_expert_cache=-1, preload="on", engram_cache="on"))
row("24 GB card (the experts just fit)", "ram=64,gpu=discrete,vram=24", M35, dict(gpu_layers=-1, gpu_experts=99, preload="on"))
row("32 GB card", "ram=64,gpu=discrete,vram=32", M35, dict(gpu_layers=-1, gpu_experts=99, preload="on"))

# ---- a line that turns something off says why; shed order: Engram first, then the built-in GPU copy, then preload
items, out, _, _ = plan("ram=16,gpu=integrated,coop=1", M35)
check("short RAM: reasons name the shortage", "RAM is short" in items["engram_cache"][1] and "would not fit" in items["gpu_layers"][1], str(items))
check("short RAM: shed order is printed", re.search(r"Engram cache, built-in GPU copy, preload", out) is not None, out)
items, out, _, _ = plan("ram=32,gpu=integrated,coop=1", M35)
check("32 GB: only the Engram cache goes", re.search(r"in this order: Engram cache\s*$", out, re.M) is not None, out)

# ---- the plan is dry: no file is made, and a real run of the same flags on the real PC works too
scratch = os.path.join(tempfile.gettempdir(), "vkllm_auto_test_written.ini")
if os.path.exists(scratch):
    os.remove(scratch)
r = subprocess.run([EXE, "--config", EMPTY, "-m", M4B, "--auto", "--dry-run"], capture_output=True, text=True, timeout=30)
check("real PC dry run", r.returncode == 0 and "Settings for" in r.stderr, r.stderr[-300:])
check("dry run writes no file", not os.path.exists(scratch))
r = subprocess.run([EXE, "--config", EMPTY, "-m", M4B, "--auto-write", scratch], env=dict(os.environ, VKLLM_AUTO_HW="ram=40,gpu=integrated"), capture_output=True, text=True, timeout=30)
txt = open(scratch).read() if os.path.exists(scratch) else ""
check("--auto-write keeps working", r.returncode == 0 and re.search(r"^gpu_layers = 0$", txt, re.M) is not None, txt)
if os.path.exists(scratch):
    os.remove(scratch)

# ---- notes for a PC that runs everything on the CPU: a DFlash draft, and 8-bit weights
LAPTOP = "ram=40,free=36,gpu=integrated,vram=0,cores=4,threads=8,coop=0"
DF_NOTE, Q8_NOTE = "A DFlash draft is set", "This file has 8-bit weights"
for name, hw in (("no GPU", "ram=16,gpu=none,cores=4"), ("built-in GPU without matrix units", LAPTOP)):
    _, out, _, _ = plan(hw, M4B, ["--draft-model", DFLASH])
    check(f"{name}: DFlash note", DF_NOTE in out and "comment out draft_model" in out, out)
    check(f"{name}: DFlash draft kept as set", "draft_model" not in re.findall(r"^  ([a-z_]+)\s+=", out, re.M), out)
    _, out, _, _ = plan(hw, M4B)
    check(f"{name}: no draft set -> no DFlash note", DF_NOTE not in out, out)
    _, out, _, _ = plan(hw, M4B, ["--draft-model", M4B_Q8])
    check(f"{name}: a .vklm draft model is not a DFlash draft", DF_NOTE not in out, out)
    _, out, _, _ = plan(hw, M4B_Q8)
    check(f"{name}: 8-bit note, with the 4-bit 4B repo", Q8_NOTE in out and "Topurrra/Qwen3.5-4B-VKLM" in out and "both were changed together" in out, out)
    _, out, _, _ = plan(hw, M4B)
    check(f"{name}: 4-bit file -> no 8-bit note", Q8_NOTE not in out, out)
_, out, _, _ = plan("ram=40,free=36,gpu=integrated,vram=0,cores=4,coop=1", M4B_Q8, ["--draft-model", DFLASH])
check("built-in GPU with matrix units (GPU used): no CPU notes", DF_NOTE not in out and Q8_NOTE not in out, out)
_, out, _, _ = plan("ram=64,gpu=discrete,vram=8", M4B_Q8, ["--draft-model", DFLASH])
check("8 GB card: no DFlash note, no 8-bit note", DF_NOTE not in out and Q8_NOTE not in out, out)
_, out, _, _ = plan(LAPTOP, os.path.join(ROOT, "bench", "minicpm5-1b-q8.vklm"))
check("another 8-bit model: note, but not the 4B repo", Q8_NOTE in out and "Topurrra" not in out, out)
# the short banner a real run prints before it starts (--auto without --dry-run) shows the same notes. The 1B 8-bit file does not
# match the 4B DFlash draft, so the run stops with an error right after the banner (it prints first).
r = subprocess.run([EXE, "--config", EMPTY, "-m", os.path.join(ROOT, "bench", "minicpm5-1b-q8.vklm"), "--draft-model", DFLASH, "--auto", "-p", "x", "-n", "1"],
                   env=dict(os.environ, VKLLM_AUTO_HW=LAPTOP), capture_output=True, text=True, timeout=120, input="")
check("banner of a real run has both notes", r.stderr.count("autopilot:") == 1 and DF_NOTE in r.stderr and Q8_NOTE in r.stderr, r.stderr[:600])

# ---- no model: advice only, for each tier
for hw in ("ram=16,gpu=none", "ram=32,gpu=integrated", "ram=64,gpu=discrete,vram=8", "ram=64,gpu=discrete,vram=24"):
    r = subprocess.run([EXE, "--config", EMPTY, "--auto"], env=dict(os.environ, VKLLM_AUTO_HW=hw), capture_output=True, text=True, timeout=30)
    check(f"no model {hw}", r.returncode == 0 and "Models for this PC" in r.stderr, r.stderr[-300:])

# ---- the GPU self-test (VKLLM_AUTO_SELFTEST: 0 = never, 2 = always, a debug way to see it on any GPU)
def real_pc(extra=(), **env):
    e = {k: v for k, v in os.environ.items() if k not in ("VKLLM_AUTO_HW", "VKLLM_AUTO_FAKE", "VKLLM_AUTO_SELFTEST")}
    e.update(env)
    r = subprocess.run([EXE, "--config", EMPTY, "-m", M4B, *extra, "--auto", "--dry-run"], env=e, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return r.stderr + r.stdout

ST = re.compile(r"self-test: GPU [0-9.]+ GB/s, CPU [0-9.]+ GB/s -> (GPU|CPU)")
fake = dict(os.environ, VKLLM_AUTO_HW="ram=40,gpu=integrated", VKLLM_AUTO_SELFTEST="2")
r = subprocess.run([EXE, "--config", EMPTY, "-m", M4B, "--auto", "--dry-run"], env=fake, capture_output=True, text=True, timeout=30)
check("pretend PC (VKLLM_AUTO_HW) never runs the self-test", r.returncode == 0 and "self-test" not in r.stderr and "guessed no faster" in r.stderr, r.stderr[-400:])
out = real_pc()
check("not run by default on a card with tensor cores", "tensor cores" not in out or "self-test" not in out, out[-300:])
out = real_pc(VKLLM_AUTO_SELFTEST="0")
check("VKLLM_AUTO_SELFTEST=0 skips it", "self-test" not in out, out[-300:])
if "none found" not in real_pc(VKLLM_AUTO_SELFTEST="0"):   # this PC has a Vulkan GPU: the forced self-test must run and print its numbers
    out = real_pc(VKLLM_AUTO_SELFTEST="2")
    check("VKLLM_AUTO_SELFTEST=2 runs it and prints both speeds", ST.search(out) is not None, out[-400:])
    out = real_pc(("--gpu", "0"), VKLLM_AUTO_SELFTEST="2")
    check("gpu_layers set by the user: no self-test", "self-test" not in out, out[-400:])

print(f"{checks - fails}/{checks} checks passed")
sys.exit(1 if fails else 0)
