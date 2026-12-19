# DiffusionGemma text contract

Experimental CPU implementation for [google/diffusiongemma-26B-A4B-it](https://huggingface.co/google/diffusiongemma-26B-A4B-it/tree/cd40195554d3cfcb56f34b9adfb66efc790ed5b6), revision `cd40195554d3cfcb56f34b9adfb66efc790ed5b6`. Scope is one unpadded text sequence with the checkpoint's default sampler. The Fast-dLLM study does not define this algorithm.

DiffusionGemma uses native version 4 `.vklm` files. It runs on CPU with one user message per request. The CLI accepts independent prompts on separate lines. It has a fixed 256-position block schedule and sampler. Use `--seed N` to set the seed. Tools, MTP, GPU offload and cache slots are unsupported.

```powershell
python tools/convert.py --download google/diffusiongemma-26B-A4B-it diffusion.vklm
vkllm -m diffusion.vklm -p "Why is the sky blue?" -n 256 --seed 1
vkllm -m diffusion.vklm -p "raw prompt text" --raw
vkllm -m diffusion.vklm -f prompt.txt
vkllm -m diffusion.vklm --auto --dry-run
vkllm -m diffusion.vklm --serve
```

Serving supports both API dialects with one user message per request. Legacy `.vktxt` packages remain readable through `--text-cpu`. Runtime validation is pending.

## DG3 manual integration

The [standard model command](FULL_GUIDE.md#nemotron-lightning-and-diffusiongemma) uses VKLLM001 version 4 family 2. `tools/diffusiongemma.py` checks all 11 source shards including excluded bytes, emits only 691 physical BF16 text tensors (50,501,973,624 bytes) and leaves 628 logical aliases to runtime binding. `tools/dg_token.py` builds a tokenizer section for `src/dg_token.c`.

`src/dg_model.c` owns causal prompt encoding, shared weights, temporary canvas attention and committed history. `src/dg_math.c` tiles BF16 projections with FP32 accumulation, including full-vocabulary conditioning. The sampler's 384 MiB score and previous-logit matrices overlap a 128 MiB probability plane on later passes. The CLI admits graph, KV and sampler workspace separately from the mapping.

`src/text_cli.c` supplies SplitMix64 draws and prints only finalized output, stopping before IDs 1, 106 or 50. Only a complete EOS-free canvas is re-encoded when another block is needed. An error ends the request. Earlier output cannot be retracted. Seeds do not synchronize PyTorch RNG streams. Runtime acceptance needs reference comparisons.

## Sources and import boundary

Use the pinned [config](https://huggingface.co/google/diffusiongemma-26B-A4B-it/blob/cd40195554d3cfcb56f34b9adfb66efc790ed5b6/config.json), [index](https://huggingface.co/google/diffusiongemma-26B-A4B-it/blob/cd40195554d3cfcb56f34b9adfb66efc790ed5b6/model.safetensors.index.json) and [generation config](https://huggingface.co/google/diffusiongemma-26B-A4B-it/blob/cd40195554d3cfcb56f34b9adfb66efc790ed5b6/generation_config.json). The [Hub metadata](https://huggingface.co/api/models/google/diffusiongemma-26B-A4B-it/revision/cd40195554d3cfcb56f34b9adfb66efc790ed5b6?expand=safetensors) reports BF16. Shapes follow the reference constructors. The index lists names and shards only. Require actual shape and dtype descriptors from the streaming reader, without inferring either from byte totals.

Following the [Transformers guide](https://huggingface.co/docs/transformers/model_doc/diffusion_gemma), freeze Transformers `60758eb3a90f2aa18a911a4d56be0bb76e18f1d1` for [model](https://github.com/huggingface/transformers/blob/60758eb3a90f2aa18a911a4d56be0bb76e18f1d1/src/transformers/models/diffusion_gemma/modeling_diffusion_gemma.py), [layer configuration](https://github.com/huggingface/transformers/blob/60758eb3a90f2aa18a911a4d56be0bb76e18f1d1/src/transformers/models/diffusion_gemma/configuration_diffusion_gemma.py) and [generation](https://github.com/huggingface/transformers/blob/60758eb3a90f2aa18a911a4d56be0bb76e18f1d1/src/transformers/models/diffusion_gemma/generation_diffusion_gemma.py). The checkpoint's 5.8.0.dev0 string alone cannot identify that source.

The 1,047 indexed tensors include 691 required text entries. Exclude the 355 vision tower entries and `model.encoder.embed_vision.embedding_projection.weight`. Reject multimodal inputs. The reference encoder substitutes projected features at image slots and may unmask vision blocks. Neither operation applies to plain text.

Use contiguous row-major tensors, last stride one, linear weights [output,input], expert weights [expert,output,input]. Under `model.decoder.`, let H = 2816, M = 2112, F = 704, E = 128, V = 262144. No biases. Use these exact leaves and model lines 1464–1476, 1591 for aliases.

| Source | Shape and ownership |
|---|---|
| embed_tokens.weight, norm.weight | [V,H], [H] shared with model.encoder.language_model. The LM head reads the same unscaled embedding matrix. |
| self_conditioning.pre_norm.weight, gate_proj.weight, up_proj.weight, down_proj.weight (all under self_conditioning) | [H], [M,H], [M,H], [H,M] decoder only |
| layers.i.layer_scalar | [1] per side. Require the separate model.encoder.language_model.layers.i.layer_scalar too. All other layer leaves alias across sides. |
| layers.i.self_attn.{q,k,v,o}_proj.weight | [16d,H], [Kd,H], [Kd,H] local only, [H,16d] |
| layers.i.self_attn.{q,k}_norm.weight | [d] each |
| layers.i.{input,post_attention,pre_feedforward,post_feedforward}_layernorm.weight plus pre_feedforward_layernorm_2.weight and post_feedforward_layernorm_{1,2}.weight | seven [H] scales |
| layers.i.mlp.{gate,up,down}_proj.weight | [M,H], [M,H], [H,M] |
| layers.i.router.{scale,proj.weight,per_expert_scale} | [H], [E,H], [E] |
| layers.i.experts.{gate_up_proj,down_proj} | [E,2F,H] gate then up, [E,H,F] |

The pinned [template](https://huggingface.co/google/diffusiongemma-26B-A4B-it/blob/cd40195554d3cfcb56f34b9adfb66efc790ed5b6/chat_template.jinja) and [tokenizer](https://huggingface.co/google/diffusiongemma-26B-A4B-it/blob/cd40195554d3cfcb56f34b9adfb66efc790ed5b6/tokenizer.json) define pad 0, EOS 1, BOS 2, unknown 3, tool response opener 50, think 98, channel 100/101, turn 105/106 and image start/slot/end 255999/258880/258882. Plain one-turn input renders `<bos><|turn>user\nTEXT<turn|>\n<|turn>model\n`. Assistant maps to model. Thinking defaults off. Preserve template handling of system/developer, stripped thoughts and role boundaries when adding text formatting later. Exclude tools and media from initial dispatch.

## Forward operations

* Encoder embeds IDs at scale sqrt(H) cast to embedding precision. Text attention is causal. Each group of six layers repeats five local (d=256, K=8 KV heads, window 1024 including self) and one global (d=512, K=2). Use 16 query heads, contiguous GQA groups, unit score scale and FP32 softmax. Normalize Q and K per head before split-half RoPE. Local theta 10000 rotates all pairs. Global [proportional frequencies](https://github.com/huggingface/transformers/blob/60758eb3a90f2aa18a911a4d56be0bb76e18f1d1/src/transformers/modeling_rope_utils.py#L247-L261) use 64 active pairs (i,i+256) with theta 1000000 and exponent 2i/512, then 192 zero frequencies. V uses unweighted RMS on projected V locally and on raw projected K globally.
* The encoder alone writes KV. At committed length P the decoder uses absolute positions P through P+255 every pass, with P+256 ≤ 262144 even for short output. Concatenate temporary canvas KV with valid encoded history per layer. Every canvas query sees the whole canvas plus all global history or the last min(P,1023) local tokens, without a moving causal cutoff. Exclude padding and unused static slots. See model lines 459–491, 1148–1176, 1313–1423 and [dynamic cache](https://github.com/huggingface/transformers/blob/60758eb3a90f2aa18a911a4d56be0bb76e18f1d1/src/transformers/cache_utils.py#L254-L277).
* RMS uses FP32 mean square plus 1e-6 and direct weight multiplication where learned. Add post-normalized attention of input-normalized states to the residual. From that sum, run dense and routed branches with distinct pre/post norms. Both use tanh-approximate GELU(gate) times up then down. Router independently takes unweighted RMS of that residual, multiplies by learned channel scale and 1/sqrt(H), projects, computes FP32 softmax, selects top eight, renormalizes those probabilities, then applies per-expert scales. Sum weighted expert results before branch post-norm. Normalize the two post-normalized branches' sum, add residual and multiply by that side's scalar. Apply final RMS after layer 29. See model lines 510–739.
* Decoder hard embeddings use the same scale. First step soft input is zero. Later compute FP32 softmax over previous BF16 processed logits, cast probabilities to BF16, multiply by the shared embedding table and scale by sqrt(H) in embedding precision. Apply learned pre-RMS and the dedicated gated MLP to this signal, add to hard embeddings and always apply unweighted post-RMS. Project final normalized states with tied head, cast to FP32 and apply 30 tanh(x/30). See model lines 795–819, 1254–1267, 1657–1662.
* The decoder uses a separate CPU attention and vocabulary path. Ordinary causal KV writes and shortlist scoring would violate canvas visibility and conditioning.

## One-canvas state machine

Use generation lines 316–317, 395–470, 518–538, 717–821 and 964–1123. Keep all drafts private to one call. Caller owns immutable encoded prefix, decoder scratch, randomness and cancellation context. Decoder receives 256 contiguous uint32 IDs, P, remaining step and previous processed BF16 bits (null initially). It must fill a distinct contiguous FP32 [256,V] of finite softcapped scores, strides [V,1], without retaining pointers or mutating history. Callback failure or observed cancellation discards the call. Poll between phases and rows. Long-running callbacks must cooperate.

1. Start with 256 independent uniform integer IDs in [0,V). Reset stability and self-conditioning on every call. No custom starting state or processors.
2. Count down s = 48 through 1. Divide returned logits by 0.4 + 0.4(s/48). Retain these processed logits rounded nearest-even to BF16 for the next call to the decoder. Compute lowest-index argmax, categorical draw from softmax, and entropy in nats per row. Supply 256 independent uniform variates in [0,1) in row order each step. Inverse CDF is distribution-equivalent to multinomial. Seeds alone cannot reproduce PyTorch draws.
3. Sort by ascending entropy with row index breaking ties locally. Accept the sampled token where cumulative entropy through the row minus that row's entropy ≤ 0.1. Redraw 256 uniform vocabulary IDs even on the last step, replacing all unaccepted rows. Recompute acceptance from scratch next step. Reference sort ties and reduction rounding may differ.
4. Stop when all 256 argmax IDs equal the immediately preceding step and mean entropy is strictly below 0.005, or after step 48. Publish only the last argmax, never the sampled/renoised input. The reference runs ceil(budget/256) canvases and pads after the first EOS. Locally trim to remaining budget and include the first in-budget EOS (1, 106 or 50). The full canvas still participates in denoising. Zero budget needs no call.
5. To continue after a full EOS-free canvas, encode exactly those 256 finalized IDs causally at P once before the next call, advance P by 256 and reset drafts. No speculative KV promotion or final partial append. DG3 owns this outer loop, prompt encoding and atomic history updates. A failed call cannot retract earlier committed canvases or rewind caller RNG.

## Memory accounting

* Text descriptors imply 25,250,986,812 BF16 elements including buffers (50,501,973,624 bytes). One layer's experts weigh 1452 MiB. Eight experts are 90.75 MiB per token per layer without reuse. Across 256 rows all 128 may be touched. Grouping by expert changes traffic. Budget mapping, conversion copies and any dequantization separately.
* At P, packed BF16 committed K and V occupy 20480P + 204800 min(P,1023) bytes. FP32 doubles it. Account separately for static allocation, alignment, encoder append staging and attention copies. Temporary BF16 canvas K+V for one layer adds 2 MiB local or 1 MiB global.
* One FP32 hidden plane is 2.75 MiB. Residual, normalized, dense and routed outputs can overlap. Global FP32 Q alone is 8 MiB. Dense gate/up add 4.125 MiB, router scores 0.125 MiB and all 2048 dispatched gate/up rows 11 MiB plus 22 MiB for corresponding hidden outputs. Materialized global FP32 attention scores cost 16384(P+256) bytes per layer before probabilities. Tile queries or maintain a stable online softmax with rounding comparisons.
* DG2 overlaps a 256 MiB FP32 score matrix with 128 MiB previous BF16 conditioning. Reuse rows in place after decoder return, plus small fixed token, entropy and sort arrays. No 48-step archive. Decoder activations and retained weights/KV are additional. Eager reference can overlap raw, processed and probability planes (3 × 256 MiB), BF16 conditioning and categorical temporaries. A separate full FP32 soft embedding probability matrix would add 256 MiB during conditioning.
* Row tiling preserves independent vocabulary distributions after full bidirectional hidden states exist. Vocabulary tiling requires full normalization for entropy, sampling and soft embeddings. Retain partials or revisit scores for inverse CDF and BF16 probability rounding. Top-k truncation changes the distribution. No tiled memory savings assumed.

## DG2 integration handoff

**Target and status.** Google DiffusionGemma-26B-A4B-it at `cd40195554d3cfcb56f34b9adfb66efc790ed5b6`, Transformers at `60758eb3a90f2aa18a911a4d56be0bb76e18f1d1`.

* **Import.** In `tools/diffusiongemma.py`, call `parse_metadata(revision, config, generation_config)` for preflight or `plan_text_import(revision, config, generation_config, weight_map)` for an immutable TextPlan including that preflight. Supply original decoded JSON objects and the index's weight_map. The upstream reader must reject duplicate keys, verify provenance and reject duplicate physical names across shards before building dictionaries. Only indexed text sources are required. The plan records logical aliases and whitelists explicit vision exclusions. All eleven pinned shards contain text, including the mixed final shard. Pass that plan and the observed physical name → `Descriptor(shard, shape, dtype)` mapping to `validate_text_tensors`. Use integer shape tuples and safetensors dtype `BF16`. Failures raise ValueError. This is a metadata boundary. Shard bytes, offsets, checksums and alias storage ownership remain the streaming reader's responsibility.
* **CPU.** `src/diffusiongemma.h` declares and `src/diffusiongemma.c` implements `dg_generate_canvas` and `dg_canvas_workspace_bytes`. For nonempty output require 1 ≤ P ≤ 261888. Give DGCallbacks a synchronous decoder returning post-softcap FP32 scores in [-30,30], independent ID and uniform draws as above, and optional cancellation polling. The sampler allocates and frees 402,653,184 bytes of matrices per call, plus fixed stack arrays (Canvas contains 256 × (3 uint32 + 2 double), sort order 256 unsigned and one local DGResult). It detects incomplete callback writes using sentinels. Only DG_OK yields a finalized DGResult. Count includes an in-budget EOS. Zero budget returns an empty success. Errors including cancellation leave an empty result.
* **Parity limits.** For binary32 scores, processing uses float temperature and nearest-even BF16 feedback. Entropy uses the shifted log partition plus mean gap to the peak. Its sums and inverse CDF use double. Transformers uses FP32 softmax and categorical entropy with backend-specific reductions and multinomial RNG. Equal-entropy ordering, boundary comparisons and sampled IDs may diverge. Compare replayed draws and tolerances separately from distribution quality. There is no seed-for-seed parity claim.
* **Review.** The coordinator independently reviewed DG1 before DG2 and inspected both implementations for aliasing, unsupported inputs, sampler fidelity, final EOS handling, bounds and cleanup. No blocking findings remained. Private x86-64 WinLibs GCC 16.2.0 C11 object compilation passed with `-O2 -pedantic -Wall -Wextra -Wconversion -Wshadow -Werror`. The temporary object was removed. No Python execution, tests, device probes, weights, conversion, benchmarks or inference. Actual shard descriptors and numerical behavior are unverified.
* **DG3.** The manual CPU path above connects these modules. GPU, Auto, server and multimodal generation remain outside this integration.

**Owner checks for testgaps.md**

* Compare pinned config, all 691 physical text descriptors, 628 logical aliases and 356 exclusions. Exercise missing/extra weights, mismatched shapes, serialized aliases, altered sampler, unsupported dtype and revision.
* With identical prompt IDs and captured per-row choices, compare encoder KV, local/global masks, router selections, first softcapped logits, BF16 feedback, repeated logits, entropies, acceptance, drafts, convergence and 48-pass cutoff. Record ties and threshold sensitivity.
* Check a second canvas against re-encoding finalized IDs, each EOS including position zero, zero and partial budgets, context edge, failed callbacks, invalid draws/scores, allocation failures and cancellation through final publication. Verify no draft leaks or persistent KV mutation.
* Across multiple seeds record revision, build, precision, prompt, context, output quality, time to first finalized output, passes per canvas, wall time, committed tokens per second including encoding and peak memory.

DG3 runtime validation pending.
