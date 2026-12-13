"""A real Llama-style model against the official transformers code: next-word scores of the C engine (CPU and GPU) vs PyTorch on a short
chat prompt, a multi-turn chat and a plain text, with the model's own chat template.

  python tests/test_llama_real.py VKLLM_EXE MODEL.vklm MODEL_DIR [--gpu N]

MODEL_DIR is the Hugging Face folder the .vklm was converted from. A model converted with --dense f32 matches to ~1e-3 of the score spread;
the 8-bit / 4-bit files differ by their quantization error (the KL column). Needs torch + transformers + numpy.
"""
import os, subprocess, sys, tempfile
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

exe, model, mdir = sys.argv[1:4]
gpu = sys.argv[sys.argv.index("--gpu") + 1] if "--gpu" in sys.argv else "-1"
tok = AutoTokenizer.from_pretrained(mdir)
hf = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=torch.float32).eval()
work = tempfile.mkdtemp(prefix="vkllm_real_")
empty = os.path.join(work, "empty.ini"); open(empty, "w").close()
has_think = "enable_thinking" in (tok.chat_template or "")


def chat(msgs, think=None):
    kw = {} if think is None else {"enable_thinking": think}
    return tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw), add_special_tokens=False)["input_ids"]


prompts = {
    "short chat": chat([{"role": "user", "content": "What is the capital of France? Answer in one word."}]),
    "multi-turn chat": chat([{"role": "system", "content": "You are a concise assistant."},
                             {"role": "user", "content": "My name is Mara and I like astronomy."},
                             {"role": "assistant", "content": "Nice to meet you, Mara! Astronomy is a great hobby."},
                             {"role": "user", "content": "Which planet has the most moons?"},
                             {"role": "assistant", "content": "Saturn currently has the most confirmed moons."},
                             {"role": "user", "content": "And what is my name?"}], False if has_think else None),
    "plain text": tok("The Treaty of Westphalia in 1648 ended the Thirty Years' War and is often described as the origin of the modern system of "
                      "sovereign states. In mathematics, a prime number is a natural number greater than one that has no positive divisors other than "
                      "one and itself. def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
                      add_special_tokens=False)["input_ids"],
}


def lsm(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


bad = 0
for name, ids in prompts.items():
    with torch.no_grad():
        ref = hf(torch.tensor([ids])).logits[0].float().numpy()
    f = os.path.join(work, "ids.txt"); open(f, "w").write(" ".join(map(str, ids)))
    for dev, g in (("CPU", "0"), ("GPU", gpu)):
        out = os.path.join(work, "out.bin")
        r = subprocess.run([exe, "--config", empty, "-m", model, "--gpu", g, "--logits-test", f, out], capture_output=True, text=True)
        if r.returncode:
            print("   engine failed:", r.stderr[-300:]); bad += 1; continue
        o = np.fromfile(out, np.float32)[: ref.size].reshape(ref.shape)
        err = np.abs(o - ref).max() / ref.std()
        la, lb = lsm(ref.astype(np.float64)), lsm(o.astype(np.float64))
        kl = (np.exp(la) * (la - lb)).sum(1).mean()
        top = (o.argmax(1) == ref.argmax(1)).mean()
        last = ref[-1].argmax() == o[-1].argmax()
        print("   %-16s %-3s %3d tokens: max error %.1e x std, mean KL %.5f, same top word %.1f%%, last word %s (%r)" %
              (name, dev, len(ids), err, kl, 100 * top, "same" if last else "DIFFERENT", tok.decode([int(o[-1].argmax())])))
        bad += kl > 0.05 or top < 0.85
print("FAIL" if bad else "ALL OK")
sys.exit(1 if bad else 0)
