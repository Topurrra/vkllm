# Native Georgian OmniVoice acoustic tokens

The native graph implements single-utterance voice design for the pinned Georgian checkpoint. It uses language `ka`, voice instruction `female, young adult` and 24 denoising steps. The caller supplies the seed. A successful graph call returns frame-major `[frames][8]` code IDs in `0…1023` for the Higgs Audio V2 decoder. The reference implementation is OmniVoice 0.2.1. [OmniVoice release and source distribution](https://pypi.org/project/omnivoice/0.2.1/) · [Pinned Georgian model configuration](https://huggingface.co/NMikka/omnivoice-finetuned-ka/resolve/00b17ee41107cf77fb90e1be2bcbd3943126104f/config.json)

## Conditioning and duration

The conditional branch concatenates the tokenized style string `<|lang_start|>ka<|lang_end|><|instruct_start|>female, young adult<|instruct_end|>`, the text wrapped in `<|text_start|>` and `<|text_end|>`, and the acoustic frames. Text preparation trims outer whitespace, removes CR and LF, collapses ASCII spaces and tabs, and converts fullwidth parentheses. Each supported nonverbal tag is tokenized as its own span. The unconditional branch consists of the same acoustic frames starting at position zero. An acoustic frame embedding sums one embedding from each of the eight codebooks.

The duration estimate uses the original text before prompt whitespace processing. Unicode letters count as 1, number characters as 3.5, separator characters as 0.2, and combining marks as 0. Georgian punctuation and other ordinary symbols count as 0.5. Control characters in C0 and C1 count as 1. The fallback reference phrase “Nice to meet you.” has weight 14.1 and duration 25 frames. For total target weight `w`, the unboosted estimate is `25 * w / 14.1` frames. Estimates `d` below 50 use `50 * (d / 50)^(1/3)`. The graph truncates to an integer and uses at least one frame. At 25 frames per second, the 750-frame limit permits up to 30 seconds before decoder postprocessing. Text is bounded to 8,192 UTF-8 bytes and the complete conditioning prefix to 2,048 token IDs.

## Checkpoint bindings and sampling

| Checkpoint keys | Native use |
| --- | --- |
| `llm.embed_tokens.weight` | 151,676 × 1,024 text embeddings |
| `llm.layers.N.input_layernorm.weight`, `llm.layers.N.post_attention_layernorm.weight`, `llm.norm.weight` | Per-row RMSNorm with epsilon 10⁻⁶ |
| `llm.layers.N.self_attn.{q,k,v,o}_proj.weight` and `{q,k}_norm.weight` | 16 query heads and eight key/value heads of width 128, with per-head query/key RMSNorm, split-half RoPE at base 1,000,000 and full attention within each branch |
| `llm.layers.N.mlp.{gate,up,down}_proj.weight` | Width 3,072 SwiGLU in each of the 28 residual blocks |
| `audio_embeddings.weight`, `audio_heads.weight` | Eight contiguous embedding/output ranges of 1,025 entries, with ID 1,024 reserved for masking |

The graph uses F32 weights and activations. Projections use the shared speech dispatch on CPU or Vulkan. Bidirectional grouped-query attention stays on CPU and uses the common dot-product, vector accumulation and worker pool. The Qwen3 text decoder has causal attention and persistent KV state. In this graph all positions in a branch can attend to each other and embeddings can change at every denoising step, so the text decoder's forward loop and KV cache cannot be reused. [Transformers 5.5.0 Qwen3 implementation](https://github.com/huggingface/transformers/blob/v5.5.0/src/transformers/models/qwen3/modeling_qwen3.py)

All acoustic IDs start at the mask. Each step runs the branch pair and applies classifier-free guidance at scale 2 with normalization over all 1,025 classes. The maximum-scoring real class is the prediction for each masked slot. Position ranking subtracts a penalty of 5 times the codebook index, divides the score by temperature 5 and adds Gumbel noise. The 0.1 time shift determines the reveal count each step, with all remaining slots revealed by the final step. Revealed IDs enter both branches together for the next step.

## Reference comparison

Use the same text, style and language, with reference audio disabled. Compare the tokenizer IDs and frame estimate first, then check embedding sums, each branch's first-layer Q/K normalization and RoPE, attention output, and per-codebook logits on a fixed masked input. Compare reveal counts, codebook ordering and chosen classes with shared position noise. Compare decoded sample count, duration and Georgian pronunciation with the normal seed. Native position noise uses request-local random state and differs from PyTorch's seeded stream. AI-Guide's FP16 evaluation can also differ from native F32 near class and ranking ties.

This graph supports the pinned single-utterance voice design path. Voice cloning, speech chunking, user-selectable instructions, multilingual duration heuristics, and upstream optional text normalization are outside its current scope.
