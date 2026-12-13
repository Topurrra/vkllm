"""Build a tiny random DFlash draft with the same architecture as the real drafts, only
smaller: v1 fits the tiny Qwen3.5 target (8 layers, hidden 128), v2 fits the tiny Qwen4
target (hyper-connections). Weights are random; norms are Qwen3-style (direct weight, ~1).

usage: python make_tiny_draft.py VARIANT OUT_DIR   (v1 | v2)
"""
import json, os, sys
import torch
from safetensors.torch import save_file

variant, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
torch.manual_seed(3)
H, NL, nh, nkv, hd, I = 128, 2, 4, 2, 32, 256
block, mask, window = 8, 511, 16
ids = [1, 3, 5, 7]
v2 = variant == "v2"
cfg = {
    "architectures": ["DFlash2DraftModel" if v2 else "DFlashDraftModel"],
    "model_type": "qwen3",
    "hidden_size": H, "num_hidden_layers": NL, "num_attention_heads": nh,
    "num_key_value_heads": nkv, "head_dim": hd, "intermediate_size": I,
    "vocab_size": 512, "rms_norm_eps": 1e-6, "sliding_window": window,
    "layer_types": (["sliding_attention"] * NL if v2 else ["sliding_attention", "full_attention"]),
    "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default", "partial_rotary_factor": 1.0},
    "tie_word_embeddings": True,
    "dflash_config": {"block_size": block, "mask_token_id": mask, "target_layer_ids": ids,
                      **({"selector_rank": 16, "selector_top_k": 4, "conv_kernel_size": 2,
                         "conv_group_size": 16} if v2 else {})},
}
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)


def rnd(*shape):
    return torch.randn(*shape) / shape[-1] ** 0.5


t = {}
t["fc.weight"] = rnd(H, len(ids) * H)
t["hidden_norm.weight"] = 1 + 0.2 * torch.randn(H)
t["norm.weight"] = 1 + 0.2 * torch.randn(H)
for l in range(NL):
    p = "layers.%d." % l
    t[p + "input_layernorm.weight"] = 1 + 0.2 * torch.randn(H)
    t[p + "post_attention_layernorm.weight"] = 1 + 0.2 * torch.randn(H)
    t[p + "self_attn.q_proj.weight"] = rnd(nh * hd, H)
    t[p + "self_attn.k_proj.weight"] = rnd(nkv * hd, H)
    t[p + "self_attn.v_proj.weight"] = rnd(nkv * hd, H)
    t[p + "self_attn.o_proj.weight"] = rnd(H, nh * hd)
    t[p + "self_attn.q_norm.weight"] = 1 + 0.2 * torch.randn(hd)
    t[p + "self_attn.k_norm.weight"] = 1 + 0.2 * torch.randn(hd)
    t[p + "mlp.gate_proj.weight"] = rnd(I, H)
    t[p + "mlp.up_proj.weight"] = rnd(I, H)
    t[p + "mlp.down_proj.weight"] = rnd(H, I)
    if v2:
        groups = H // 16
        for nm in ("attention_conv", "mlp_conv"):
            t[p + nm + ".base_kernel"] = 0.1 * torch.randn(2, 2, H)
            t[p + nm + ".kernel_projection.weight"] = rnd(2 * 2 * groups, H)
if v2:
    t["candidate_selector.hidden_projection.weight"] = rnd(16, H)
    t["candidate_selector.predecessor_codebook.weight"] = torch.randn(512, 16)
    t["candidate_selector.successor_codebook.weight"] = torch.randn(512, 16)
save_file({k: v.contiguous() for k, v in t.items()}, os.path.join(out, "model.safetensors"))
print("saved", out)