# Berry and mimalloc in vkllm

## Recommendation

Keep the C inference engine standalone. Use Berry as an optional client for agent workflows. Remove repeated CPU allocations before evaluating mimalloc as an optional build. These are independent decisions. Neither is a prerequisite for Smart Auto.

This review used the local checkouts `AI/berry` and `mimalloc` alongside `vkllm`. Source references below are relative to each repository. Berry identifies itself as `berry-runtime` 1.0.0, ESM, Node 26 in `package.json`, with Apache-2.0 in `LICENSE`. The allocator checkout has `MI_MALLOC_VERSION 30702` in `include/mimalloc.h` and an MIT license. Pin reviewed revisions and retain applicable notices if code is redistributed. No dependency has been added.

| Deployment | First improvement to evaluate | What matters |
|---|---|---|
| Small CPU laptop or shared-memory iGPU | Keep the standalone CLI. Start Berry only for agent tasks. Bound retained workspace and context. | First visible answer, sustained decode, available RAM and paging |
| Multicore workstation or large MoE host | Reuse per-model CPU job arrays. Keep model selection independent of the agent. | Prompt throughput, verified tokens/s, memory bandwidth and worker balance |
| Discrete GPU desktop | Keep the active model warm. Send short tool exchanges over loopback. | Queue wait, CPU preparation, transfer stalls and GPU utilization |
| Shared inference service | Apply backpressure per model. Benchmark several clients and separate model workers where capacity allows. | p50/p95 wait and first answer, completed tasks/min, peak and idle resident bytes |
| ARM64 and Apple Silicon | Preserve the system allocator and CPU fallback as baselines. Measure shared-memory pressure per device. | Sustained throughput, footprint and recovery after bursts |

## Berry can use vkllm today through a routine

The shortest path is an authorized Berry code routine using the local host's buffered HTTP binding. Berry's `host/local-runtime.ts` lines 133–137 enable loopback. `adapters/http/request.ts` defines the request envelope, a 30 s default and 120 s maximum timeout, and a 1 MiB default and 4 MiB maximum response size. `packages/mcp/mcp.mjs` lines 48–55 and 114–120 demonstrate the call and wait convention. No MCP translation layer is needed for chat.

For a vkllm server already running in chat mode, use its actual endpoint and the model ID returned by `GET /v1/models`. The default is `127.0.0.1:8080`. Verify `GET /health` reports chat mode. Use loopback only when the processes share a reachable network namespace. A WSL or container deployment may require a separately configured route. For remote deployments, use an operator-controlled HTTPS endpoint with authentication. Do not expose the default plain socket directly as a public agent service.

Illustrative code inside a granted Berry routine, with `modelId` supplied by the operator's selection and `prompt` by the task. The example assumes a loopback server without a configured key.

```js
const handle = await ctx.call('http_request', {
  url: 'http://127.0.0.1:8080/v1/chat/completions',
  method: 'POST',
  headers: {'content-type': 'application/json'},
  body: JSON.stringify({
    model: modelId,
    messages: [{role: 'user', content: prompt}],
    stream: false,
    max_tokens: 96,
    temperature: 0
  }),
  timeoutMs: 90000,
  maxBytes: 262144
})
const outcome = await handle.wait()
if (outcome.status !== 'completed') return outcome
const response = outcome.value
if (response.status !== 200 || response.encoding) throw new Error('Unexpected inference response')
const reply = JSON.parse(response.body)
const choice = reply.choices?.[0]
if (reply.model !== modelId || choice?.finish_reason !== 'stop' ||
    typeof choice.message?.content !== 'string') throw new Error('Incomplete or unexpected reply')
return {text: choice.message.content, usage: reply.usage, timings: reply.timings}
```

The sketch assumes an authorized routine and requires no new provider registration. If vkllm uses `VKLLM_API_KEY`, add an authorized header reference such as `authorization: {secret: 'VKLLM_API_KEY', prefix: 'Bearer '}` to the Berry headers and provision that origin's credential separately. The two processes do not automatically share secrets. Keep the endpoint fixed by the operator. Preserve Berry's failure or unknown outcome instead of retrying blindly. The timeout and output cap here are examples. Long reasoning or queued requests can exceed them.

## A first-class Berry provider needs a dedicated adapter

| Local source | Integration consequence |
|---|---|
| Berry `host/models.ts` lines 39–40 and `adapters/models/model.ts` lines 12–34 | A catalog-backed adapter or discoverable supplier must be registered. A supplier fits one live model per endpoint. |
| Berry `adapters/models/openai/client.ts` and `responses.ts` | The standard adapter addresses OpenAI's fixed origin and uses Responses. vkllm exposes Chat Completions. |
| Berry `host/local-models.ts` lines 362–369 and `adapters/models/model-server/client.ts` | The existing `BERRY_MODEL_SERVER` route serves transcription via `/v1/infer`. It cannot select a chat model. |
| Berry `adapters/models/openrouter/client.ts`, `chat.ts` and `completion.ts` | Study the chat mapping. Its fixed remote origin, funding behavior and strict delta parser cannot be reused unchanged. In particular, the parser does not accept vkllm's `reasoning_content`. |
| vkllm [server routes](../src/server.c#L757) and [model ID](../src/main.c#L3308) | One process exposes one loaded model. The ID comes from a filename. Do not route multiple weights by changing the request's model string. |

**Proposed provider contract**

1. Operator config selects an endpoint, expected ID, model revision or deployment identity and optional secret reference. Use Berry's `serviceURL` conventions and credential scoping. Fail on a catalog mismatch. An ID alone cannot distinguish two quantizations with the same filename.
2. Start with text generation. Map chat turns and bounded output settings. Stream with `stream_options.include_usage=true`. Track text, reasoning and tool arguments separately. Keep reasoning out of the answer and default logs. Handle a finish chunk, a usage-only chunk, `[DONE]`, and an error after headers. Treat a length stop as truncated. Fail closed on unsupported required features such as strict schema output or forced tool choice.
3. Add tool calls after text works. Accumulate by index and ID, parse complete arguments and validate the tool name and schema. Berry alone owns permissions, budgets, approval, invocation, receipts and replay. The HTTP path [returns calls](../src/main.c#L2538). The [CLI tool runner](../src/main.c#L2030) must never execute the same action. A lost response cannot justify replaying an external side effect.
4. Preserve stable system and tool text and append conversation turns to improve prefix reuse. Berry's `GenerationPrefix` binds logical history. vkllm caches model state separately. Keep these identities distinct. Use separate workers where session isolation requires it. A server slot holds cached state and the [engine lock](../src/server.c#L720) still serializes generation.
5. Report [queue, restore, fresh prefill, first internal token, first answer and total](../src/server.c#L448) beside client-observed latency. First-answer time already includes queueing. Track accepted tools, failed tasks and time to successful completion. An HTTP abort can be detected late. A new request must tolerate an engine still finishing the previous one.
6. Optionally map Berry classification to a separately provisioned JEV server. Its `/v1/decide` needs question and state, with 2–16 options for choice. Reject incompatible schemas. Never use classification as tool authorization.

The routine path can be prototyped outside both source trees. A real provider would require a separately scoped Berry change covering host registration, model selection, credential custody and architecture checks. No Berry runtime belongs in the vkllm executable.

## mimalloc is a measured experiment

| Allocation site in vkllm | First change to evaluate |
|---|---|
| [CPU MoE](../src/model.c#L1154) and [hybrid MoE](../src/model.c#L1226) | Allocate checked job capacity once per live execution workspace. The two paths currently allocate `E+4` and `E+1` jobs, respectively. Prove there is no concurrent or nested use before sharing storage. |
| [Matrix scheduling](../src/model.c#L236) | Preserve the 64-job stack path. Reuse bounded overflow arrays. Guard failed allocation before writing either array. |
| [Forward batches](../src/model.c#L2733) | Reuse the `B+1` next-token array per model or execution context. Preserve MTP lookahead, cancellation and separate target and draft owners. |
| [Request scoring](../src/main.c#L1318) | Keep candidate, seen and verification buffers paired with their allocator. Consider bounded reuse and clear request-specific state. Avoid reserving a maximum scratch block for every idle slot. |
| [Server buffers](../src/server.c#L55) | Measure per-connection buffers under contention. Verify ownership across callbacks. Leave cJSON allocations paired with their existing frees. |
| [Snapshots](../src/model.c#L3016), [mapped files and huge pages](../src/platform.c#L173) | A faster malloc cannot remove state copies or weight traffic. Preserve mapping, huge-page registry, aligned frees, SSD buffers and Vulkan allocations. |

**Size and performance bounds.** For a hypothetical vocabulary of 248,000 and [SPEC_MAX of 16](../src/model.h#L140), one speculative logits buffer uses 248,000 × 17 × 4 = 16,864,000 bytes, about 16.1 MiB. Retaining it for eight idle slots would cost about 129 MiB. The current serialized engine allocates it per speculative generation. A shared workspace must have an explicit lifetime and a release policy.

If allocation accounts for a fraction f of elapsed time, making allocation twice as fast gives an ideal total speedup of 1 / (1 − f + f / 2). At f = 1%, 5% and 15%, the gains would be about 0.5%, 2.6% and 8.1%. These scenarios assume unchanged memory locality and all other work held constant. The actual allocation fraction is unknown. A bandwidth-bound decode loop can see no useful change.

### Experimental build boundary

- Keep the default dependency-free. Compare the original system allocator, system allocator with scratch reuse, and the same reuse with optional mimalloc. A fourth build with only mimalloc can isolate the effects.
- Use an explicitly selected source or library path and a pinned revision. The local `CMakeLists.txt` defaults `MI_OVERRIDE` on. For a separate static dependency disable override, shared builds and tests. Alternatively compile `src/static.c` exactly once with `MI_MALLOC_OVERRIDE` undefined. Check platform link dependencies, especially Windows. No global allocation macros, preload injection or replacement DLL.
- Begin with one closed family of transient host buffers. Pair `mi_malloc`, `mi_calloc` and `mi_realloc` with `mi_free`. Preserve allocation failure handling. Do not mix CRT, aligned, cJSON or driver frees. Avoid bulk heap destruction while pointers can survive in session snapshots, worker jobs or responses. The local `include/mimalloc.h` distinguishes moving live allocations on heap deletion from freeing them on destruction.
- Compare like-for-like loads and build options. Include dense single-client decode, MoE prompt and verification batches, tool-heavy short requests, long prefixes and burst/idle cycles. Record allocator time and calls, prompt and committed rates, p95 queue and answer delay, peak and post-idle RSS, Windows private commit and page faults where available. Separate compiler, OS, CPU and GPU results.
- For adoption on a target class, require repeatable improvement beyond noise on a named workload, unchanged output and recovery, no meaningful sustained decode regression and acceptable post-idle memory. Keep the system allocator if reuse accounts for the benefit. Do not select an allocator from installed RAM alone.

All examples and estimates are design guidance. No code in either external checkout was changed or executed for this review. Owner validation remains separate.
