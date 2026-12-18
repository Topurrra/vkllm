# Spark-X2.6-4B and DSpark compatibility assessment

**Assessment-only, Wave 14 / task 5.6.** No model assets, code, or datasets were downloaded or executed. This is a compatibility and planning review, not a runtime result or an implementation commitment.

## Verdict

| Route | vkllm verdict | Why |
|---|---|---|
| Spark-X2.6-4B target alone | **Unsupported by the current direct-GGUF route** | 5.1 accepts a constrained GGUF v3 dense `llama` geometry and 128,256-piece Llama-3 byte-level BPE tokenizer for raw CPU text only. Spark declares `spark2_5`, a 131,072-token vocabulary, and a hybrid sliding/full-attention design with Spark-specific head gating and RoPE metadata. Its GGUF is not eligible merely because it is a GGUF. |
| Target + DSpark | **Unsupported; separate future backend/algorithm work** | DSpark is a coupled draft requiring target hidden-state taps at specified layers, its own BF16 draft weights/cache, block verification, and a DSpark-aware verifier. No such Spark model/draft interface exists in the accepted 5.1 subset. It is not standard MTP and must not be treated as interchangeable with DFlash. |

Neither verdict says Spark is a poor model. It says the current vkllm interfaces do not implement this architecture or paired draft contract. Keep this path out of Auto, native calibration, dense-layout and Quest-Verify routes unless a later task explicitly implements and validates it.

## Primary-source identity and model contract

The publisher's [Spark-X2.6-4B GGUF card](https://huggingface.co/XHToken/Spark-X2.6-4B-GGUF) identifies architecture `spark2_5`, Apache-2.0, 4B parameters, and official Q4_K_M (3.54 GB) and Q8_0 (4.38 GB) files. The publisher's [config.json at revision `8a82a0aa8b124fe1b267853cd1d85635f1029c1b`](https://huggingface.co/XHToken/Spark-X2.6-4B/blob/8a82a0aa8b124fe1b267853cd1d85635f1029c1b/config.json) declares `Spark2_5ForCausalLM`, 36 layers, hidden size 2,560, intermediate size 10,240, 16 query heads / 4 KV heads, head dimension 256, vocabulary 131,072, tied embeddings, 27 sliding-attention layers and 9 full-attention layers, sliding window 512, and maximum positions 1,048,576. Full attention uses partial RoPE factor 0.25 / theta 5,000,000; sliding attention uses factor 1.0 / theta 10,000. X2.6 retains X2.5's architecture; its reported changes are post-training, not evidence of a Llama architecture.

The publisher's target file pin in the DSpark quick start is revision `9d716770ac7477776de5f891f70cdf98b003a5cd`; its paired draft file is pinned at `7c7d0dc1dc15ea59eb976189b278d742f9a578f4`. That pairing detail matters: the recommendation below is not based on an unpinned community conversion. The target tokenizer/template are Spark-specific: the card invokes the publisher's tokenizer `apply_chat_template`, including `enable_thinking`; the GGUF runtime uses its embedded Spark template (`--jinja` in the paired example). vkllm 5.1 deliberately does not execute a GGUF chat template and only admits the Llama-3 tokenizer subset, so it cannot safely render Spark chat, tools, or thinking controls. The target config's BOS/EOS IDs are 0/1 (PAD 2), unlike the 5.1 Llama-3 contract.

For target-only raw decoding, both architecture and tokenizer are blockers. Serving/chat/tools are additionally outside 5.1 scope. Do not replace the tokenizer with a similar byte-level BPE or apply Llama-3 positions, stopping rules, or prompt tokens. Establish token-for-token parity, special-token IDs, position behavior, and stop semantics against the exact publisher revision before any future implementation claim.

## DSpark coupling, verification, and output correctness

The publisher describes DSpark as a 624M-parameter BF16 draft with five sliding-window-attention layers, window 512, hidden size 2,560, draft length up to seven, and target hidden-state taps `[2, 10, 18, 25, 33]`. It reports target-side verification of drafted tokens. The [official GGUF card](https://huggingface.co/XHToken/Spark-X2.6-4B-DSpark-GGUF) calls the draft architecture `dflash`; the independent [vLLM Speculators DSpark description](https://github.com/vllm-project/speculators/blob/main/docs/user_guide/algorithms/dspark.md) describes DSpark's additional low-rank Markov head and per-position confidence head on a block-parallel DFlash backbone. Thus the shared backbone does not collapse the algorithms into “DFlash” or ordinary MTP: compatibility requires DSpark-specific draft tensor names/shapes, hidden-state selection, Markov/confidence processing, draft proposal policy, target verification, accepted-prefix handling and cache rollback.

The publisher's documented tested client is XHToken/llama.cpp commit `22c0ae1871b60123c5afc008a78fe9c6fffa2858` with `--spec-type draft-dspark`; its quick start uses greedy draft sampling and a maximum of four drafts. The same card records an upstream llama.cpp load failure at `eae11d221` because `blk.0.attn_q_norm.weight` was missing, and points to upstream PR #31372 (reported open in the card). This is evidence that even a GGUF-aware runtime needs the correct implementation and artifact pairing, not proof of vkllm compatibility.

Spark supports thinking **off / low / high** (high is the documented default in the publisher's serving example). Thinking is prompt/template behavior, not a decoder feature that can be emulated by setting a generic sampler. The publisher documents empty final content and a `length` stop when reasoning consumed the total output budget; a tool returning successfully or valid JSON alone is not task completion. Keep reasoning text, visible answer, tool calls/results, finish/stop reason, parse/schema validation and whether the final answer actually uses the tool result as separate records. Give generation an answer reserve after any reasoning budget; for direct transcription or extraction, start with thinking off. For tools, confirm that the assistant's final response uses the returned result and satisfies application rules. Treat empty or length-truncated final content as incomplete. These are model-card/FAQ operational recommendations, not a vkllm integration.

## Memory sizing (planning lower bounds only)

The official target Q4_K_M / Q8_0 and draft BF16 **file** sizes are 3.54 / 4.38 / 1.25 decimal GB. A paired Q4_K_M + DSpark store therefore starts around 4.79 GB of weights; paired Q8_0 + DSpark starts around 5.63 GB. This is not process, VRAM, or peak memory: mapping/allocator behavior, staging, conversion/repack, activation/scratch, graph buffers, driver reservation, fragmentation, display use and other processes are additional and are not measured here. No cross-checkpoint weight sharing is established; count the draft file as additional weights, not as a replacement for the target.

For a transparent target-KV estimate from the publisher config, assume K and V each hold 4 KV heads × 256 elements × 2 bytes per token per layer in F16. Each layer costs 4,096 bytes/token. The 9 global layers therefore cost 36,864 bytes per retained token; an ideal sliding ring holding 512 positions per sliding layer retains `27 × 512 × 4,096 = 56.6 MB` (decimal) once full. Under that assumption and at context depths of at least 512, target KV is estimated as `context × 36,864 + 56.6 MB`. This is a retention estimate, not a physical allocation upper bound: a runtime that reserves the full context for sliding layers can allocate much more. vkllm does not implement this model. The draft's exact tensor/cache geometry and runtime workspace were not independently established; if it uses the same 4-head/256-dimension K/V geometry, its five layers would add about 10.5 MB F16 KV with the same ideal 512-position ring assumption. This estimate is conditional, not an upper bound on draft allocation. The draft's verifier taps and per-position logits add live working buffers whose exact sizes/lifetimes are implementation-dependent.

The table's Q8 and Q4 are rough vkllm-style cache planning factors from the project guide: Q8 ≈ half F16, Q4 ≈ one third. They are **not** the external llama.cpp `q4_0` cache layout and do not establish Spark cache compatibility or parity. Weight-plus-target-KV columns use official Q4_K_M weight size; paired columns add the full BF16 draft file and the conditional small draft KV. All totals are decimal GB lower bounds, before scratch/runtime/driver headroom, so they are not fit claims.

| Target context | Target KV F16 / Q8 / Q4 (GB) | Target-only Q4_K_M + KV (GB) | Q4_K_M target + DSpark + KV (GB) |
|---:|---:|---:|---:|
| 4,096 | 0.208 / 0.104 / 0.069 | 3.75 / 3.64 / 3.61 | 5.00 / 4.90 / 4.86 |
| 16,384 | 0.661 / 0.331 / 0.220 | 4.20 / 3.87 / 3.76 | 5.46 / 5.12 / 5.01 |
| 32,768 | 1.265 / 0.632 / 0.422 | 4.81 / 4.17 / 3.96 | 6.06 / 5.42 / 5.21 |
| 65,536 | 2.473 / 1.237 / 0.824 | 6.01 / 4.78 / 4.36 | 7.27 / 6.02 / 5.61 |
| 131,072 | 4.889 / 2.444 / 1.630 | 8.43 / 5.98 / 5.17 | 9.69 / 7.24 / 6.43 |
| 262,144 | 9.721 / 4.860 / 3.240 | 13.26 / 8.40 / 6.78 | 14.52 / 9.66 / 8.04 |
| 1,048,576 | 38.712 / 19.356 / 12.904 | 42.25 / 22.90 / 16.44 | 43.52 / 24.16 / 17.70 |

### Clean 12 GB device scenario

For arithmetic only, assume a budget of 12.00 decimal GB (12,000,000,000 bytes). A nominal 12 GiB physical device has about 12.88 decimal GB of total capacity, not necessarily that much free VRAM. Under the assumed 12.00 GB budget, the paired Q4_K_M weights consume a file-size floor of roughly 4.79 GB before any cache or runtime. The arithmetic lower bound is about 9.69 GB for a 131K F16 context or 7.24 GB for Q8; that leaves only about 2.31 or 4.76 GB, respectively, for **all** non-KV buffers, device/runtime overhead, reservation and fragmentation. At 262K, paired F16 is already about 14.52 decimal GB on weights plus KV alone, exceeding both the assumed 12.00 GB budget and the entire capacity of a 12 GiB device. Paired Q8 is about 9.66 GB and Q4 about 8.04 GB before overhead. None of these arithmetic estimates establishes a usable context or fit; compare against actual free VRAM and measured peak allocations. The owner-supplied external RTX 3060 report of 128K F16 at 11.37 GB and 262K with external q4_0 is unverified and uses another runtime/cache format; do not use it as vkllm memory admission or a speed claim.

## Recommendation and owner validation gate

**Recommendation: keep both routes unsupported for now; do not advertise a Spark run path or DSpark speedup.** If Spark is prioritized, make a separate architecture proposal for `spark2_5` first (attention pattern, per-layer RoPE, head gates, 131,072-token tokenizer, template/reasoning/tool/stop contract and bounded memory planner). Only after target-only acceptance should a separate DSpark proposal define tensor mapping, target-layer taps, BF16 draft execution, seven-token block verification, accepted-prefix/cache rollback and the policy for draft length. Keep target-only as the fallback; compare the paired draft on the owner's device rather than assuming it is faster.

Before support or recommendation, the owner should validate exact pinned files/build; tokenizer IDs and chat-template rendering; raw greedy target continuation; stop and thinking modes; final-answer/length accounting; tool result consumption and structured-output correctness; target-only versus paired output quality and accepted tokens; and repeated TTFT, useful final-answer throughput, peak GPU allocation and retained host RAM at fixed prompt, sampling, context, cache format and draft length. Repeat at several context depths, including a clean 12 GB setup. Record final answer and tool outcomes separately from reasoning-only generations. No runtime tests or measurements were performed for this assessment.

## Evidence links

- [Publisher target GGUF card](https://huggingface.co/XHToken/Spark-X2.6-4B-GGUF) and [publisher target config pinned at `8a82a0aa8b124fe1b267853cd1d85635f1029c1b`](https://huggingface.co/XHToken/Spark-X2.6-4B/blob/8a82a0aa8b124fe1b267853cd1d85635f1029c1b/config.json)
- [Publisher DSpark GGUF card and paired quick start](https://huggingface.co/XHToken/Spark-X2.6-4B-DSpark-GGUF), with target file revision `9d716770ac7477776de5f891f70cdf98b003a5cd`, draft file revision `7c7d0dc1dc15ea59eb976189b278d742f9a578f4`, and tested runtime commit `22c0ae1871b60123c5afc008a78fe9c6fffa2858`
- [Publisher Spark-X2.6 FAQ](https://github.com/XHToken/Spark-X2.6/wiki/FAQ)
- [DSpark algorithm overview](https://github.com/vllm-project/speculators/blob/main/docs/user_guide/algorithms/dspark.md)
- [vkllm direct-GGUF scope and owner validation guide](FULL_GUIDE.md#wave-14-direct-gguf-and-architecture-assessments)
