#!/usr/bin/env python3
"""Owner-run, isolated local oMLX request comparison."""
import argparse
import json
import os
import socket
import statistics
import subprocess
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path

PROMPTS = [
    "Explain why the sky looks blue.",
    "Read the following list of colors." + " blue" * 320 +
    "\nExplain in detail why the sky looks blue, discussing scattering and wavelength.",
    "Read the following list of colors." + " blue" * 1024 +
    "\nExplain in detail why the sky looks blue, discussing scattering and wavelength.",
]
LENGTHS = [20, 355, 1059]


def api(url, route, payload=None, timeout=300):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url + route, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    python = root / ".venv/bin/python"
    if not python.is_file():
        parser.error(f"oMLX Python not found: {python}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = Path(tempfile.mkdtemp(prefix="omlx-compare-"))
    env = os.environ.copy()
    env.update(OMLX_BASE_PATH=str(base), HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", HF_HOME=str(base / "hf"))
    env.pop("HTTP_PROXY", None)
    env.pop("HTTPS_PROXY", None)
    command = [str(root / ".venv/bin/omlx"), "serve", "--base-path", str(base), "--host", "127.0.0.1",
               "--port", str(port), "--model-dir", str(root / "models"),
               "--max-concurrent-requests", "1", "--no-cache"]
    log = args.output.with_suffix(".server.log")
    with log.open("w") as server:
        proc = subprocess.Popen(command, cwd=root, env=env, stdout=server,
                                stderr=subprocess.STDOUT, text=True)
    url = f"http://127.0.0.1:{port}/v1/"
    try:
        deadline = time.monotonic() + 300
        while True:
            if proc.poll() is not None:
                raise RuntimeError("oMLX exited during startup: " + log.read_text(errors="replace")[-2000:])
            try:
                models = api(url, "models", timeout=2)["data"]
                break
            except Exception:
                if time.monotonic() >= deadline:
                    raise TimeoutError("oMLX server did not become ready")
                time.sleep(.5)
        found = [m["id"] for m in models if m["id"] == args.model]
        if not found:
            raise ValueError(f"model {args.model!r} absent; server reports {[m['id'] for m in models]}")
        rows = []
        for i in range(18):
            round_num, offset = divmod(i, 3)
            j = (round_num + offset) % 3
            req = dict(model=args.model, messages=[dict(role="user", content=PROMPTS[j])],
                       temperature=0, max_tokens=48, stream=False,
                       chat_template_kwargs=dict(enable_thinking=False))
            wall, load = time.time(), os.getloadavg()
            started = time.perf_counter()
            response = api(url, "chat/completions", req)
            elapsed = time.perf_counter() - started
            usage = response.get("usage", {})
            rows.append(dict(round=round_num, warmup=round_num == 0, prompt_length=LENGTHS[j],
                             timestamp=wall, load=load, elapsed_seconds=elapsed, request=req, response=response))
            args.output.write_text(json.dumps(dict(model=args.model, concurrency=1, ssd_cache=False,
                                                    offline=True, runs=rows), indent=2) + "\n")
            if (response.get("model") != args.model or usage.get("prompt_tokens") != LENGTHS[j]
                    or usage.get("completion_tokens") != 48
                    or usage.get("prompt_tokens_details", {}).get("cached_tokens") != 0):
                raise ValueError(f"Unmatched response for {LENGTHS[j]} tokens: {usage}")
            print(f"OMLX round={round_num} tokens={LENGTHS[j]} elapsed={elapsed:.3f}s load={load[0]}", flush=True)
        for length in LENGTHS:
            group = [r for r in rows if not r["warmup"] and r["prompt_length"] == length]
            def median(field):
                return statistics.median(r["response"]["usage"][field] for r in group)
            print(f"OMLX_MEDIAN tokens={length} prompt={median('prompt_tokens_per_second'):.2f} "
                  f"decode={median('generation_tokens_per_second'):.2f} "
                  f"elapsed_ms={1000*statistics.median(r['elapsed_seconds'] for r in group):.1f}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    main()
