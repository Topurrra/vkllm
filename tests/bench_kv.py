"""Memory and speed of the KV cache formats at long contexts (what --kv-type buys).

  python tests/bench_kv.py bin\vkllm.exe MODEL.vklm TEXT.txt CTX [CTX ...] [--kv f16,q8,q4,auto] [--gpu N]

For each context size and KV type: the startup lines (KV size, layers on the GPU, hot-expert cache slots), the peak GPU memory in use
(nvidia-smi) and the speed of a ~4,400-token prompt and of the first 64 answer tokens.
"""
import re, subprocess, sys, threading, time
args = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--") and sys.argv[i - 1] not in ("--kv", "--gpu")]
exe, model, text = args[:3]; ctxs = args[3:]
opt = lambda n, d: sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
kvs, gpu = opt("--kv", "f16,q8,q4,auto").split(","), opt("--gpu", "-1")
prompt = open(text, encoding="utf-8").read(); prompt = (prompt + "\n") * 4

def vram():
    try:
        return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()[0])
    except Exception:
        return 0
base = vram()
print("idle GPU memory in use: %d MB" % base)
print("%-5s %-6s %-26s %-7s %-34s %9s %9s %10s %10s" % ("ctx", "kv", "kv cache", "layers", "hot-expert cache", "VRAM MB", "(+ idle)", "prefill", "decode"))
for ctx in ctxs:
    for kv in kvs:
        peak = [base]; stop = []
        def poll():
            while not stop:
                peak[0] = max(peak[0], vram()); time.sleep(0.4)
        th = threading.Thread(target=poll); th.start()
        r = subprocess.run([exe, "-m", model, "--gpu", gpu, "--kv-type", kv, "-c", ctx, "--temp", "0", "-n", "64", "--effort", "off", "-p", prompt], capture_output=True, text=True, encoding="utf-8", errors="replace")
        stop.append(1); th.join()
        e = r.stderr
        m = re.search(r"kv: (\w+) ([\d.]+) GB", e); kvs_ = (m.group(1) + " " + m.group(2) + " GB") if m else "?"
        if "auto: f16 would take" in e: kvs_ += " (auto)"
        g = re.search(r"gpu: [^,\n]+, (\d+) layers \(([\d.]+) GB\)", e); lay = g.group(1) if g else "?"
        c = re.search(r"hot-expert cache: (\d+) slots \(([\d.]+) GB\)", e); cache = ("%s slots (%s GB)" % c.groups()) if c else "-"
        sp = re.search(r"\[prompt: (\d+) tokens, ([\d.]+) tok/s \| answer: (\d+) tokens, ([\d.]+) tok/s", e)
        pre, dec = (sp.group(2), sp.group(4)) if sp else ("fail", "")
        print("%-5s %-6s %-26s %-7s %-34s %9d %9d %7s t/s %7s t/s" % (ctx, kv, kvs_, lay, cache, peak[0], peak[0] - base, pre, dec), flush=True)
        if not sp: print("      " + e[-300:].replace("\n", " | "))
