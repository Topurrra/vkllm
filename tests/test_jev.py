"""Regression test for vkllm --decide (JEV): runs tests/jev_all.json through a JEV .vklm file and compares it with
tests/jev_ref_9b.json, made by tests/jev_reference.py (the model card's transformers + peft pipeline, bf16). No torch needed.

  python tests/test_jev.py bin\\vkllm.exe jev-9b-q4.vklm [--gpu N]

Limits are for q4 weights (measured: top-1 19/19, max |dp| 0.086, mean KL 0.005); with a q8 file they are ~10x tighter.
"""
import json, os, subprocess, sys, tempfile

exe, model = sys.argv[1:3]
gpu = sys.argv[sys.argv.index("--gpu") + 1] if "--gpu" in sys.argv else "-1"
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(tempfile.gettempdir(), "jev_test_out.json")
with open(out, "wb") as f:
    r = subprocess.run([exe, "-m", model, "--gpu", gpu, "--quiet", "--decide-debug", "--decide", os.path.join(here, "jev_all.json")],
                       stdout=f, stderr=subprocess.PIPE)
if r.returncode:
    sys.exit("vkllm failed: " + r.stderr.decode(errors="replace")[-500:])
sys.exit(subprocess.call([sys.executable, os.path.join(here, "jev_compare.py"), os.path.join(here, "jev_ref_9b.json"), out, "0.12"]))
