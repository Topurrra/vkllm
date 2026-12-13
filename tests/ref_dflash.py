"""Reference logits of one DFlash draft block, computed with torch.

  python ref_dflash.py VARIANT TINY_TARGET_DIR DRAFT_DIR IDS_FILE OUT_JSON

Runs the official transformers target over the ids and captures the features the draft
reads (v1: the residual stream after layers [1,3,5,7]; v2: the mixed attention input of
layers [2,4,6] and the final mix). Then runs the draft over the noise block
[ids[0], MASK x block-1] exactly as z-lab/dflash does, and saves the logits of the MASK
rows. The engine's --dflash-test output must match token for token in its scores.
"""
import json, sys
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

variant, target_dir, draft_dir, ids_file, out_json = sys.argv[1:6]
ids = torch.tensor([int(x) for x in open(ids_file).read().split()])
if variant == "v1":
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    model = Qwen3_5ForCausalLM.from_pretrained(target_dir).float().eval()
else:
    import transformers.models.qwen4_moe.modeling_qwen4_moe as qm
    _topk = qm.select_topk_indices
    qm.select_topk_indices = lambda scores, budget, deterministic=False: _topk(scores, budget, deterministic=True)
    model = qm.Qwen4MoeForCausalLM.from_pretrained(target_dir).float().eval()

feat = {}
hooks = []
if variant == "v1":
    for i, lid in enumerate([1, 3, 5, 7]):
        hooks.append(model.model.layers[lid].register_forward_hook(
            lambda m, a, o, i=i: feat.__setitem__(i, o[0] if isinstance(o, tuple) else o)))
else:
    for i, lid in enumerate([2, 4, 6]):
        hooks.append(model.model.layers[lid].attn_hyper_connection.register_forward_hook(
            lambda m, a, o, i=i: feat.__setitem__(i, o[0])))
    hooks.append(model.model.hyper_connection_mixer.register_forward_hook(
        lambda m, a, o: feat.__setitem__(3, o[0] if isinstance(o, tuple) else o)))
with torch.no_grad():
    model(ids[None])
for h in hooks:
    h.remove()
features = torch.cat([feat[i] for i in range(4)], dim=-1)[0]   # [n, 4*H]

w = load_file(draft_dir + "/model.safetensors")
cfg = json.load(open(draft_dir + "/config.json"))
H = cfg["hidden_size"]; nh = cfg["num_attention_heads"]; nkv = cfg["num_key_value_heads"]
hd = cfg["head_dim"]; NL = cfg["num_hidden_layers"]; eps = cfg["rms_norm_eps"]
theta = cfg["rope_parameters"]["rope_theta"]; window = cfg["sliding_window"]
block = cfg["dflash_config"]["block_size"]; mask = cfg["dflash_config"]["mask_token_id"]
v2 = variant == "v2"
embed_w = model.get_input_embeddings().weight
head_w = model.lm_head.weight if getattr(model, "lm_head", None) is not None else embed_w
n = features.shape[0]
k = block - 1
R = k + 1


def rmsnorm(x, wt):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * wt


def rope(x, pos):   # x [rows, heads, hd]
    inv = theta ** (-torch.arange(0, hd, 2).float() / hd)
    f = pos[:, None].float() * inv[None, :]
    c, s = f.cos()[:, None, :], f.sin()[:, None, :]
    x1, x2 = x[..., : hd // 2], x[..., hd // 2 :]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


def conv_prepare(x, proj, base):
    groups = H // cfg["dflash_config"]["conv_group_size"]
    K = cfg["dflash_config"]["conv_kernel_size"]
    dyn = (x @ proj.T).view(x.shape[0], 2, K, groups)
    y = torch.zeros_like(x)
    for o in range(K):
        xs = x if o == 0 else F.pad(x[:-o], (0, 0, o, 0))
        wt = base[0, o].view(1, H) + dyn[:, 0, o].repeat_interleave(cfg["dflash_config"]["conv_group_size"], dim=-1)
        y = y + wt * xs
    return y, dyn[:, 1]


def conv_finish(x, base, dyn1):
    K = cfg["dflash_config"]["conv_kernel_size"]
    y = torch.zeros_like(x)
    for o in range(K):
        xs = x if o == 0 else F.pad(x[:-o], (0, 0, o, 0))
        wt = base[1, o].view(1, H) + dyn1[:, o].repeat_interleave(cfg["dflash_config"]["conv_group_size"], dim=-1)
        y = y + wt * xs
    return y


with torch.no_grad():
    ctx = rmsnorm(features @ w["fc.weight"].T, w["hidden_norm.weight"])
    noise = torch.tensor([ids[0].item()] + [mask] * k)
    x = F.embedding(noise, embed_w)
    pos_ctx = torch.arange(n)
    pos_noise = torch.arange(n, n + R)
    for l in range(NL):
        p = "layers.%d." % l
        full = cfg["layer_types"][l] == "full_attention"
        xn = rmsnorm(x, w[p + "input_layernorm.weight"])
        dyn = None
        if v2:
            xn, dyn = conv_prepare(xn, w[p + "attention_conv.kernel_projection.weight"], w[p + "attention_conv.base_kernel"])
        q = rmsnorm((xn @ w[p + "self_attn.q_proj.weight"].T).view(R, nh, hd), w[p + "self_attn.q_norm.weight"])
        kk = rmsnorm((xn @ w[p + "self_attn.k_proj.weight"].T).view(R, nkv, hd), w[p + "self_attn.k_norm.weight"])
        vv = (xn @ w[p + "self_attn.v_proj.weight"].T).view(R, nkv, hd)
        kc = rmsnorm((ctx @ w[p + "self_attn.k_proj.weight"].T).view(n, nkv, hd), w[p + "self_attn.k_norm.weight"])
        vc = (ctx @ w[p + "self_attn.v_proj.weight"].T).view(n, nkv, hd)
        q = rope(q, pos_noise); kk = rope(kk, pos_noise); kc = rope(kc, pos_ctx)
        Kall = torch.cat([kc, kk], 0); Vall = torch.cat([vc, vv], 0)
        out = torch.zeros(R, nh, hd)
        for t in range(R):
            pos = n + t
            lo = 0 if full else max(0, pos - window + 1)
            keys = Kall[lo : n + t + 1]; vals = Vall[lo : n + t + 1]
            for h in range(nh):
                kvh = h // (nh // nkv)
                sc = (keys[:, kvh] @ q[t, h]) / hd ** 0.5
                out[t, h] = sc.softmax(0) @ vals[:, kvh]
        attn = out.reshape(R, nh * hd) @ w[p + "self_attn.o_proj.weight"].T
        if v2:
            attn = conv_finish(attn, w[p + "attention_conv.base_kernel"], dyn)
        x = x + attn
        xn2 = rmsnorm(x, w[p + "post_attention_layernorm.weight"])
        if v2:
            xn2, dyn2 = conv_prepare(xn2, w[p + "mlp_conv.kernel_projection.weight"], w[p + "mlp_conv.base_kernel"])
        mid = F.silu(xn2 @ w[p + "mlp.gate_proj.weight"].T) * (xn2 @ w[p + "mlp.up_proj.weight"].T)
        mlp = mid @ w[p + "mlp.down_proj.weight"].T
        if v2:
            mlp = conv_finish(mlp, w[p + "mlp_conv.base_kernel"], dyn2)
        x = x + mlp
    logits = rmsnorm(x, w["norm.weight"])[1:] @ head_w.T
json.dump({"logits": logits.tolist()}, open(out_json, "w"))
print("reference draft logits", tuple(logits.shape))