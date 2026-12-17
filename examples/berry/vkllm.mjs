// Configure a private deployment copy. These values are never routine arguments.
const target = Object.freeze({origin: '', model: '', useBearer: false})
const promptBytes = 16384
const requestBytes = 32768
const metadataBytes = 16384
const replyBytes = 65536

function validTarget() {
  // Canonical bare origin: deliberately limited to DNS names/IPv4 and IPv6 loopback.
  const m = /^(https?):\/\/(\[::1\]|[a-z0-9.-]+)(?::([1-9][0-9]{0,4}))?$/.exec(target.origin)
  if (!m || m[0] !== target.origin || target.origin.length > 260) return false
  const [, protocol, host, port] = m
  if (port && (+port > 65535 || +port === (protocol === 'http' ? 80 : 443))) return false
  const local = ['127.0.0.1', 'localhost', '[::1]'].includes(host)
  if (!local && (protocol !== 'https' || target.useBearer !== true)) return false
  return typeof target.useBearer === 'boolean' && typeof target.model === 'string'
    && target.model.length > 0 && target.model.length <= 255 && !/[\x00-\x1f\x7f]/.test(target.model)
}

// Standard JS only: no ambient Node, fetch, filesystem, credentials or model binding.
function utf8Bytes(s) {
  let n = 0
  for (const c of s) {
    const v = c.codePointAt(0)
    n += v < 128 ? 1 : v < 2048 ? 2 : v < 65536 ? 3 : 4
  }
  return n
}

function stop(status, stage, reason, extra) {
  return {status, stage, reason, ...extra}
}

async function jsonCall(ctx, stage, path, body) {
  const generate = stage === 'chat'
  const url = target.origin + path
  const maxBytes = generate ? replyBytes : metadataBytes
  const headers = {accept: 'application/json'}
  if (generate) {
    headers['content-type'] = 'application/json'
    if (target.useBearer) headers.authorization = {secret: 'VKLLM_API_KEY', prefix: 'Bearer '}
  }
  // Berry GET can follow redirects. No prompt or secret on discovery. Its POST refuses redirects.
  let o
  try {
    const call = await ctx.call('http_request', {url, method: generate ? 'POST' : 'GET', headers,
      ...(generate ? {body} : {}), timeoutMs: generate ? 90000 : 10000, maxBytes})
    o = await call.wait()
  } catch {
    return {end: stop('unknown', stage, 'no_receipt')}
  }
  if (o?.status !== 'completed') {
    const host = ['failed', 'cancelled', 'deadline', 'unknown'].includes(o?.status) ? o.status : 'unknown'
    if (host === 'failed' && o.value === 'Response exceeds ' + maxBytes + ' bytes; no partial content was accepted')
      return {end: stop('truncated', stage, 'response_byte_limit', {host})}
    // On POST, even a transport failure may arrive after generation began. Never replay.
    return {end: stop(!generate && host === 'failed' ? 'failed' : 'unknown', stage, 'host_outcome', {host})}
  }
  const v = o.value
  if (v?.url !== url) return {end: stop('failed', stage, 'unexpected_route')}
  if (v.status !== 200) return {end: stop('failed', stage, 'http_status',
    Number.isInteger(v.status) ? {httpStatus: v.status} : {})}
  if (typeof v.body !== 'string' || v.encoding || !Number.isInteger(v.bytes) || v.bytes < 0 ||
      v.bytes > maxBytes || v.body.length > maxBytes || utf8Bytes(v.body) > maxBytes)
    return {end: stop('failed', stage, 'invalid_envelope')}
  try {return {data: JSON.parse(v.body)}} catch {return {end: stop('failed', stage, 'invalid_json')}}
}

export async function vkllm_chat(input, ctx) {
  if (!validTarget()) return stop('failed', 'config', 'configure_origin_and_model')
  const prompt = input?.prompt
  if (typeof prompt !== 'string' || !prompt.length || prompt.length > promptBytes ||
      utf8Bytes(prompt) > promptBytes || Object.keys(input).some(k => k !== 'prompt'))
    return stop('failed', 'input', 'invalid_prompt')
  const body = JSON.stringify({model: target.model, messages: [{role: 'user', content: prompt}],
    stream: false, max_tokens: 96, temperature: 0})
  if (utf8Bytes(body) > requestBytes) return stop('failed', 'input', 'request_byte_limit')

  const health = await jsonCall(ctx, 'health', '/health')
  if (health.end) return health.end
  if (health.data?.status !== 'ok' || health.data.mode !== 'chat' || health.data.model !== target.model)
    return stop('failed', 'health', 'not_selected_chat_model')
  // Native /health exposes the live ID even on keyed servers. Never attach a bearer to a GET.
  if (!target.useBearer) {
    const catalog = await jsonCall(ctx, 'models', '/v1/models')
    if (catalog.end) return catalog.end
    const rows = catalog.data?.data
    if (!Array.isArray(rows) || rows.length !== 1 || rows[0]?.id !== target.model)
      return stop('failed', 'models', 'model_mismatch')
  }

  const reply = await jsonCall(ctx, 'chat', '/v1/chat/completions', body)
  if (reply.end) return reply.end
  const data = reply.data
  if (data?.model !== target.model || !Array.isArray(data.choices) || data.choices.length !== 1)
    return stop('failed', 'chat', 'unexpected_completion')
  const c = data.choices[0], msg = c?.message
  if (c?.index !== 0 || msg?.role !== 'assistant' || typeof msg.content !== 'string' ||
      msg.tool_calls != null || msg.function_call != null)
    return stop('failed', 'chat', 'not_plain_text')
  if (c.finish_reason === 'length') return stop('truncated', 'chat', 'output_token_limit', {text: msg.content})
  if (c.finish_reason !== 'stop') return stop('failed', 'chat', 'unsupported_finish')
  return {status: 'completed', text: msg.content}
}

vkllm_chat.description = 'Get one bounded plain-text answer from the configured vkllm server; never executes actions.'
vkllm_chat.input = {
  type: 'object', required: ['prompt'], additionalProperties: false,
  properties: {prompt: {type: 'string', minLength: 1, maxLength: promptBytes}},
}
