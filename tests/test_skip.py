"""Input skipping vs the official transformers code: the same inputs of each projection are
zeroed in the reference (the `frac` smallest |x| per token, like the engine), and the logits
are compared.  An input right at the cut-off can land on the other side in the engine (its
attention cache is 16-bit), which changes that token a little, so the check is: the engine's
logits must be much closer to the reference with skipping than skipping itself moves them.
usage: test_skip.py VKLLM MODEL.vklm HF_DIR IDS_FILE LEVEL WORKDIR"""
import subprocess, sys
import numpy as np, torch
from transformers import AutoModelForCausalLM

exe, model, hf, ids_file, level, work = sys.argv[1:7]
level = float(level)
FRAC = {"down_proj": level, "o_proj": level, "out_proj": level,
        "gate_proj": level / 2, "up_proj": level / 2, "q_proj": level / 2, "k_proj": level / 2, "v_proj": level / 2,
        "in_proj_qkv": level / 2, "in_proj_z": level / 2, "in_proj_a": level / 2, "in_proj_b": level / 2}

m = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.float32).eval()


def hook(frac):
    def pre(mod, args):
        x = args[0]
        k = int(frac * x.shape[-1])
        if k < 1:
            return None
        thr = x.abs().kthvalue(k, dim=-1, keepdim=True).values
        return (torch.where(x.abs() > thr, x, torch.zeros_like(x)),)
    return pre


# only the projections the model file has column copies for are skipped by the engine
have = subprocess.run([exe, "--config", work + "/empty.ini", "-m", model, "--list-columns"], capture_output=True, text=True).stdout.split()
n, hooks = 0, []
for name, mod in m.named_modules():
    if isinstance(mod, torch.nn.Linear) and ".layers." in name and "mtp" not in name and "visual" not in name:
        parts = name.split(".")
        layer, leaf = int(parts[parts.index("layers") + 1]), parts[-1]
        group = {"down_proj": "down", "o_proj": "attn_out", "out_proj": "attn_out", "gate_proj": "gate_up",
                 "up_proj": "gate_up"}.get(leaf, "attn_in")
        # (the engine skips a projection only when at least 20% of its inputs are left out)
        if "layers.%d.cols.%s" % (layer, group) in have and leaf in FRAC and FRAC[leaf] >= 0.2:
            hooks.append(mod.register_forward_pre_hook(hook(FRAC[leaf]))); n += 1
ids = [int(t) for t in open(ids_file).read().split()]
with torch.no_grad():
    ref = m(torch.tensor([ids])).logits[0].float().numpy()
    for h in hooks:
        h.remove()
    plain = m(torch.tensor([ids])).logits[0].float().numpy()
subprocess.run([exe, "--config", work + "/empty.ini", "-m", model, "-t", "2", "-b", "1", "--skip-inputs", str(level),
                "--logits-test", ids_file, work + "/skip.bin"], check=True, capture_output=True)
out = np.fromfile(work + "/skip.bin", np.float32).reshape(ref.shape)
eff = np.abs(plain - ref).mean() / ref.std()     # how much skipping changes the logits
err = np.abs(out - ref).mean() / ref.std()       # engine vs reference, both skipping
same = (out.argmax(1) == ref.argmax(1)).mean()
print("   input skipping %.2f (%d projections): skipping moves logits %.3f x std, engine is off by %.4f; same top token %.3f"
      % (level, n, eff, err, same))
sys.exit(0 if n > 0 and err < 0.1 * eff and same >= 0.95 else 1)
