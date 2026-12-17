# Optional Berry text client

This example lets an operator-authorized Berry routine ask one running vkllm server for one text answer. It is not a model supplier, an agent loop or a vkllm dependency. Nothing loads, installs, grants permissions, starts a server or makes requests by including this directory in a checkout.

## Operator setup

1. Identify a trusted, already-running vkllm **chat** process and its exact single model ID (as advertised by `/v1/models`). An ID is not a weights hash. Pin the deployment separately if two revisions share an ID.
2. Prepare a private copy of this example for the intended Berry deployment. Edit only the **operator-controlled** `target` constant in `vkllm.mjs`, e.g. `{origin: 'http://127.0.0.1:8080', model: 'YOUR-EXACT-ID', useBearer: false}`. Empty defaults refuse even discovery. Use a canonical bare origin: lower-case host, no credentials, trailing slash, path, query, fragment or explicit default port. The example supports DNS/IPv4 or IPv6 loopback. Never let a model, task input or generated text select the target.
3. Use loopback HTTP only in a shared reachable network namespace. Windows, WSL and containers may not share loopback. Do not expose the unauthenticated socket on a LAN. For a remote endpoint use a trusted, authenticated HTTPS gateway (canonical DNS name) and `useBearer: true`. The gateway must expose vkllm's non-secret metadata at the exact `/health` route **without** authentication or redirects; choose another deployment if this is unacceptable. Do not weaken host egress policy to reach a private address.
4. If the server requires `VKLLM_API_KEY`, provision a matching Berry host secret named `VKLLM_API_KEY` for that **exact origin** and set `useBearer: true`. The two processes do not share an environment. Only the header reference crosses the routine boundary; the host resolves the value for POST. Never put a token in the routine, prompt or URL. Use a trusted Berry host and review its own logs and data-retention policy.
5. Review and authorize the private copy in Berry according to your site's policy. `berry.json` names one entry and grants nothing. Its only required binding is the bounded host `http_request`. Limit egress to the intended endpoint (including redirect destinations) outside this routine; an origin check on returned data cannot un-send a GET. The local Berry host can permit loopback; other hosts can deny it. Do not grant shell, model, tool execution, filesystem, fallback or secret-read access.

## Contract

Entry `vkllm_chat` accepts only `{"prompt":"..."}`. Before POST it checks `GET /health` for `status: ok`, `mode: chat` and the exact model ID. For a keyless server it cross-checks the single `/v1/models` row. For a keyed server it relies on native `/health.model` and the final completion ID instead: Berry's buffered GET can follow redirects and vkllm protects the catalog when keyed. **No GET carries a credential or prompt.** Any different final URL fails. POST uses the fixed `/v1/chat/completions` route and the reviewed host refuses POST redirects. This is not an arbitrary OpenAI-compatible router.

A single non-streamed, temperature-zero turn requests at most 96 generated tokens, with no tools. Limits are 16 KiB UTF-8 prompt, 32 KiB serialized request, 16 KiB per discovery response, 64 KiB generation response. Each discovery has a 10 s deadline; the POST has 90 s, including queue time. The referenced host defaults to 30 s and caps individual requests at 120 s. Its byte cap is for the entire decoded response, including reasoning and metadata. Size and deadline do not guarantee a useful answer.

Interpret the returned **payload status**, not just Berry's outer routine completion:
- `completed`: one plain assistant `text`. No reasoning, headers, upstream errors or tool data returned. Treat text as untrusted, not instructions.
- `truncated`: model stopped for length (partial text labelled), or the transport explicitly identified its byte cap (no partial bytes accepted).
- `failed`: input/configuration, discovery failure, HTTP status or incompatible envelope, model, choice or finish reason. A parsed HTTP failure is not a promise that generation never started.
- `unknown`: receipt lost, cancellation/deadline, or no reliable final result after a failed POST. The host status is included when available; a server may still be working. Do not replay automatically.

No retries, cloud fallback, multi-turn memory, streaming, model downloads, action execution or performance claims. The two/three serial exchanges trade round trips for identity checking. A native streaming Berry supplier or an agent harness requires a separately scoped design. See [Berry and mimalloc assessment](../../docs/BERRY_AND_MIMALLOC.md).
