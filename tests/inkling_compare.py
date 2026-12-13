"""Logit parity for Inkling-2: llama.cpp (llama-server, top log-probs of the next token) against vkllm (--logits-test, full
log-softmax) on identical token ids.

  python tests/inkling_compare.py bin\vkllm.exe inkling-2-mini-q4.vklm [prompts.json] [http://127.0.0.1:8671]

prompts.json: a list of texts (special tokens like <|message_user|> are parsed); the default set is built in. Reports, per prompt,
the largest log-prob difference over the reference's top-64 tokens, whether the top-1 token agrees and the KL over that top set."""
import json, math, os, subprocess, sys, tempfile, urllib.request
import numpy as np

exe, model = sys.argv[1:3]
args = [a for a in sys.argv[3:]]
srv = next((a for a in args if a.startswith("http")), "http://127.0.0.1:8671")
pf = next((a for a in args if a.endswith(".json")), None)
U, M, T, E = "<|message_user|><|content_text|>", "<|message_model|><|content_text|>", "<|content_text|>", "<|end_message|>"
PROMPTS = json.load(open(pf, encoding="utf-8")) if pf else [
    U + "What is the capital of France?" + E + M,
    U + "Write a Python function that checks whether a number is prime." + E + M,
    U + "Explain in two sentences why the sky is blue." + E + M,
    U + "Translate to German: The weather is nice today, let's go for a walk." + E + M,
    U + "List three uses of the number 17, then say hello in Japanese." + E + M + "Sure! Here are",
    "The Treaty of Westphalia in 1648 ended the Thirty Years' War and is often described as the origin of the modern system of sovereign states.",
]
def post(path, obj):
    req = urllib.request.Request(srv + path, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))
d = tempfile.mkdtemp()
bad = 0
for i, text in enumerate(PROMPTS):
    ids = post("/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]
    r = post("/completion", {"prompt": ids, "n_predict": 1, "n_probs": 64, "temperature": 0, "cache_prompt": False})
    top = r["completion_probabilities"][0]["top_logprobs"]
    p = os.path.join(d, "ids%d.txt" % i); out = os.path.join(d, "lg%d.bin" % i)
    open(p, "w").write(" ".join(map(str, ids)))
    rr = subprocess.run([exe, "-m", model, "--gpu", os.environ.get("INK_GPU", "0"), "--logits-test", p, out], capture_output=True)
    if rr.returncode:
        sys.exit("vkllm failed: " + rr.stderr.decode(errors="replace")[-600:])
    lg = np.fromfile(out, np.float32).reshape(len(ids), -1)[-1].astype(np.float64)
    lp = lg - lg.max(); lp -= np.log(np.exp(lp).sum())
    ref = {t["id"]: t["logprob"] for t in top}
    diffs = [abs(lp[k] - v) for k, v in ref.items()]
    rp = np.exp(np.array(list(ref.values()))); rp /= rp.sum()
    mp = np.exp(np.array([lp[k] for k in ref])); mp /= mp.sum()
    kl = float((rp * (np.log(rp) - np.log(np.maximum(mp, 1e-30)))).sum())
    same = int(np.argmax(lg)) == max(ref, key=ref.get)
    bad += (not same)
    print("prompt %d (%3d tokens): top-1 %s, max |dlogprob| %.3f, mean %.3f, KL(top-64) %.5f   ref top: %r" % (
        i, len(ids), "same" if same else "DIFFERENT", max(diffs), sum(diffs) / len(diffs), kl, top[0]["token"]))
print("FAIL" if bad else "OK")
sys.exit(1 if bad else 0)
