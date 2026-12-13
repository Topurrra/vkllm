"""Per-token parity of the final hidden state (after the output norm) for Inkling-2: llama.cpp (llama-server --embeddings
--pooling none) against vkllm (VKLLM_INK_HIDDEN dump), to find at which token a discrepancy starts.

  llama-server -m MODEL.gguf --embeddings --pooling none -c 4096 --port 8672
  python tests/inkling_compare_hidden.py bin\vkllm.exe inkling-2-mini-q4.vklm "<text with special tokens>" [http://127.0.0.1:8672]"""
import json, os, subprocess, sys, tempfile, urllib.request
import numpy as np
exe, model, text = sys.argv[1:4]
srv = sys.argv[4] if len(sys.argv) > 4 else "http://127.0.0.1:8672"
def post(path, obj):
    req = urllib.request.Request(srv + path, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))
if text.startswith("@"):   # @file.json:index = one text of a JSON list
    fn, ix = text[1:].rsplit(":", 1); text = json.load(open(fn, encoding="utf-8"))[int(ix)]
ids = post("/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]
ref = post("/embedding", {"content": ids, "embd_normalize": -1})
emb = np.array(ref[0]["embedding"], np.float64)   # (tokens, D)
d = tempfile.mkdtemp(); p = os.path.join(d, "ids.txt"); dump = os.path.join(d, "h.bin")
open(p, "w").write(" ".join(map(str, ids)))
env = dict(os.environ, VKLLM_INK_HIDDEN=dump)
r = subprocess.run([exe, "-m", model, "--gpu", os.environ.get("INK_GPU", "0"), "--logits-test", p, os.path.join(d, "lg.bin")], capture_output=True, env=env)
if r.returncode: sys.exit(r.stderr.decode(errors="replace")[-500:])
mine = np.fromfile(dump, np.float32).reshape(len(ids), -1).astype(np.float64)
print("tokens", len(ids), "dims", mine.shape[1], "ref dims", emb.shape)
rels = []
for t in range(len(ids)):
    a, b = emb[t], mine[t]
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    rel = float(np.linalg.norm(a - b) / np.linalg.norm(a))
    rels.append(rel)
    if len(ids) <= 64:
        print("%3d id %6d  cos %.5f  rel err %.4f  norm ref %.2f mine %.2f" % (t, ids[t], cos, rel, np.linalg.norm(a), np.linalg.norm(b)))
if len(ids) > 64:   # long prompts: error by position (a window or distance-bias bug would make it jump after 1024)
    r = np.array(rels)
    for a0 in range(0, len(ids), 128):
        seg = r[a0:a0 + 128]
        print("tokens %4d-%4d: mean rel err %.4f  median %.4f  max %.4f" % (a0, a0 + len(seg) - 1, seg.mean(), np.median(seg), seg.max()))
