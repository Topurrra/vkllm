"""Build a tiny, randomly initialised model with the official Hugging Face `transformers`
code and save it, plus reference logits (main model and multi-token-prediction layer).

Variants (same architecture as the real models, only the sizes are smaller):
  qwen4      Qwen4-35B-A3B: Gated DeltaNet, gated attention with the QSA indexer,
             hyper-connections, MoE with a shared expert, the n-gram "Engram" PLE layer
  qwen35     Qwen3.5 dense (0.8B ... 27B): DeltaNet + gated attention, dense MLP, tied embeddings
  qwen35moe  Qwen3.5-35B-A3B: DeltaNet + gated attention, MoE with a shared expert
  minicpm5   MiniCPM5-15B-A2.5B: plain gated attention (no q/k norm), a dense first layer, then MoE with
             sigmoid expert scores chosen with a bias and an ungated shared expert (no MTP layer)

usage: python make_tiny_model.py VARIANT OUT_DIR
"""
import json, os, sys
import torch
from safetensors.torch import save_file
from transformers.modeling_layers import MtpModel

variant, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
torch.manual_seed(0)

lt = ["linear_attention"] * 3 + ["full_attention"]
rope = {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
        "mrope_section": [3, 3, 2], "mrope_interleaved": True}
common = dict(vocab_size=512, hidden_size=128, num_hidden_layers=8, layer_types=lt * 2, full_attention_interval=4,
              num_attention_heads=4, num_key_value_heads=2, head_dim=64, linear_num_key_heads=2,
              linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=32, linear_conv_kernel_dim=4,
              hidden_act="silu", rms_norm_eps=1e-6, eos_token_id=1, bos_token_id=1, max_position_embeddings=4096,
              rope_parameters=rope, mtp_num_hidden_layers=1)

if variant == "qwen4":
    import transformers.models.qwen4_moe.modeling_qwen4_moe as qm
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    # The QSA indexer keeps the top-scoring blocks. When two blocks have exactly the same
    # score (e.g. both 0 after the ReLU), torch.topk may pick either one. Use the reference
    # code's own deterministic mode (lowest index wins), which is what the C engine does.
    _topk = qm.select_topk_indices
    qm.select_topk_indices = lambda scores, budget, deterministic=False: _topk(scores, budget, deterministic=True)
    cfg = Qwen4MoeTextConfig(
        **common, num_experts=8, num_experts_per_tok=2, moe_intermediate_size=64,
        shared_expert_intermediate_size=64, hc_count=4, hc_lowrank=32, ple_layer_ids=[2], ple_embed_dim=512,
        ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=1000,
        make_ngram_vocab_size_divisible_by=128, split_ngram_parts=4,
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=32, indexer_budget=8, indexer_compress_ratio=4,
        output_gate_type="sigmoid", tie_word_embeddings=False)
    model_cls = qm.Qwen4MoeForCausalLM
elif variant == "qwen35":
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM as model_cls
    cfg = Qwen3_5TextConfig(**common, intermediate_size=256, tie_word_embeddings=True)
    cfg.num_mtp_layers, cfg.mtp_layer_types = 1, ["full_attention"]
elif variant == "qwen35moe":
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM as model_cls
    cfg = Qwen3_5MoeTextConfig(**common, num_experts=8, num_experts_per_tok=2, moe_intermediate_size=64,
                               shared_expert_intermediate_size=64, tie_word_embeddings=False)
    cfg.num_mtp_layers, cfg.mtp_layer_types = 1, ["full_attention"]
elif variant == "minicpm5":
    from transformers.models.minicpm5_moe.configuration_minicpm5_moe import MiniCPM5MoeConfig
    from transformers.models.minicpm5_moe.modeling_minicpm5_moe import MiniCPM5MoeForCausalLM as model_cls
    cfg = MiniCPM5MoeConfig(vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=4,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=64, max_position_embeddings=4096,
                            n_routed_experts=8, num_experts_per_tok=3, moe_intermediate_size=64, n_shared_experts=1,
                            routed_scaling_factor=3.66, rope_parameters={"rope_type": "default", "rope_theta": 5000000.0},
                            eos_token_id=1, bos_token_id=0, pad_token_id=1, tie_word_embeddings=False,
                            first_k_dense_replace=1)
else:
    sys.exit("unknown variant " + variant)

cfg._attn_implementation = "eager"
model = model_cls(cfg).float().eval()
mtp = MtpModel(model, 1).float().eval() if variant != "minicpm5" else None


def randomize(module):
    """Random weights everywhere (the default init leaves many norms at zero, which would hide bugs)."""
    with torch.no_grad():
        for name, p in module.named_parameters():
            if not p.dtype.is_floating_point:
                continue
            if "A_log" in name:
                p.copy_(torch.empty_like(p).uniform_(0.01, 4).log())
            elif "norm" in name:
                p.copy_(torch.randn_like(p) * 0.2 + (1.0 if "linear_attn.norm" in name else 0.0))
            elif "ngram_embedding" in name or "embed_tokens" in name:
                p.copy_(torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) / p.shape[-1] ** 0.5)


randomize(model)
if mtp is not None:
    randomize(mtp.layers)
    mtp.tie_with_main_model(model)
else:
    with torch.no_grad():   # the expert-choice bias is a buffer: make it matter
        for name, b in model.named_buffers():
            if "e_score_correction_bias" in name:
                b.copy_(torch.randn_like(b) * 0.3)

model.save_pretrained(out, safe_serialization=True)
cfgd = json.load(open(os.path.join(out, "config.json")))
cfgd.setdefault("seed", getattr(cfg, "seed", 0))
json.dump(cfgd, open(os.path.join(out, "config.json"), "w"), indent=1)

# MTP weights under the names the official checkpoints use
ren = {"enorm": "pre_fc_norm_embedding", "hnorm": "pre_fc_norm_hidden", "eh_proj": "fc", "e_proj": "fc_embedding",
       "h_proj": "fc_hidden", "post_norm": "norm"}
tensors = {}
for k, v in (mtp.layers.state_dict().items() if mtp is not None else []):
    k = k[len("0."):]
    head, rest = k.split(".", 1)
    if head == "mtp_block":
        name = "mtp.layers.0." + rest
    elif head in ren:
        name = "mtp." + ren[head] + "." + rest
    else:
        name = "mtp." + k
    tensors[name] = v.contiguous()
if tensors:
    save_file(tensors, os.path.join(out, "mtp.safetensors"))

# A prompt with an end-of-text token in the middle (exercises the n-gram segment logic)
# and long enough (45 tokens) that the sparse QSA indexer really drops tokens (budget = 8).
g = torch.Generator().manual_seed(1)
ids = torch.randint(2, 512, (45,), generator=g)
ids[17] = 1
last_layer_out = {}
model.model.layers[-1].register_forward_hook(lambda mod, inp, o: last_layer_out.__setitem__("h", o[0] if isinstance(o, tuple) else o))
with torch.no_grad():
    res = model(input_ids=ids[None], output_hidden_states=True)
    logits = res.logits[0]
    # the hidden state the MTP layer reads: the 4 streams before the final mixer (Qwen4),
    # or the final-normed hidden state (Qwen3.5)
    if mtp is not None:
        hid = last_layer_out["h"] if variant == "qwen4" else model.model(input_ids=ids[None]).last_hidden_state
        n = len(ids)
        h = mtp.forward_layer(0, hid[:, :-1], torch.arange(1, n)[None], None, input_ids=ids[None, 1:])
        mtp_logits = mtp._project_to_logits(h)[0]
    else:
        mtp_logits = torch.zeros(0, 512)
json.dump({"ids": ids.tolist(), "logits": logits.tolist(), "mtp_logits": mtp_logits.tolist()},
          open(os.path.join(out, "reference.json"), "w"))
print("saved", out, "logits", tuple(logits.shape), "mtp", tuple(mtp_logits.shape))
