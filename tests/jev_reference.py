"""Reference for vkllm --decide: the JEV-9B model card's own Hugging Face + peft pipeline (backbone + merged System 1 LoRA,
fp32 decision head, per-kind temperature), run on the same JSON file vkllm reads. Needs torch, transformers, peft.

  python tests/jev_reference.py ../hf_jev9b tests/jev_examples.json ref.json
  python tests/jev_compare.py ref.json vkllm_out.json
"""
import json, sys, time
import torch
from huggingface_hub.utils import logging as hl  # noqa (quiet)
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

repo, inp, out = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(repo)
base = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16)
model = PeftModel.from_pretrained(base, repo, subfolder="adapter").merge_and_unload().eval()
head = load_file(repo + "/head.safetensors")
cfg = json.load(open(repo + "/judge_config.json"))
temp = json.load(open(repo + "/calibration.json"))["per_kind"]
W, b = head["proj.weight"].float(), head["proj.bias"].float()


def decide(kind, state, question, options):
    letters = "ABCDEFGHIJKLMNOP"
    lines = options if kind != "choice" else [f"{letters[i]}) {o}" for i, o in enumerate(options)]
    text = f"[kind] {kind}\n[state] {state}\n[question] {question}\n[options]\n" + "\n".join(lines) + "\n[decision]:"
    ids = tok(text, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        h = model.model(**ids).last_hidden_state[0, -1].float()
    z = W @ h + b
    s, _ = cfg["slots"]["ranges"][kind]
    p = torch.softmax(z[s:s + len(options)] / temp[kind], 0)
    return p.tolist(), z.tolist(), ids["input_ids"].shape[1]


data = json.load(open(inp, encoding="utf-8"))
groups = data if isinstance(data, list) else [data]
res, idx = [], 0
for g in groups:
    for q in g["questions"]:
        kind = q.get("kind") or q.get("type") or ("choice" if q.get("options") else "noul")
        kind = {"boolean": "noul", "bool": "noul"}.get(kind, kind)
        opts = {"noul": ["false", "true"], "score": [str(i) for i in range(6)]}.get(kind) or q["options"]
        t0 = time.time()
        p, z, n = decide(kind, g["state"], q["question"], opts)
        res.append({"index": idx, "id": q.get("id"), "kind": kind, "options": opts, "probabilities": p, "slot_logits": z, "tokens": n})
        print(idx, q.get("id"), kind, [round(x, 3) for x in p], n, "tokens %.1fs" % (time.time() - t0), flush=True)
        idx += 1
json.dump({"results": res}, open(out, "w"), indent=1)
