import type {
  DrivesResponse,
  HfSearchResult,
  HfVariant,
  LibraryResponse,
  SessionSummary,
  SettingsState,
  ToolCallItem,
  TurnTimings,
} from './types';

const KEY_SESSION = 'vkllm_api_key_session';
const KEY_LOCAL = 'vkllm_api_key_local';

export function getApiKey(): string {
  try {
    return sessionStorage.getItem(KEY_SESSION) || localStorage.getItem(KEY_LOCAL) || '';
  } catch {
    return '';
  }
}

export function setApiKey(key: string, remember: boolean): void {
  try {
    if (!key) {
      sessionStorage.removeItem(KEY_SESSION);
      localStorage.removeItem(KEY_LOCAL);
      return;
    }
    sessionStorage.setItem(KEY_SESSION, key);
    if (remember) localStorage.setItem(KEY_LOCAL, key);
    else localStorage.removeItem(KEY_LOCAL);
  } catch {
    /* ignore storage errors in restricted contexts */
  }
}

function makeHeaders(json: boolean): Record<string, string> {
  const h: Record<string, string> = {};
  if (json) h['Content-Type'] = 'application/json';
  const k = getApiKey();
  if (k) h['Authorization'] = 'Bearer ' + k;
  return h;
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function parseJsonError(r: Response): Promise<string> {
  try {
    const j = await r.json();
    if (j?.error?.message) return String(j.error.message);
    if (typeof j?.error === 'string') return j.error;
    if (typeof j?.message === 'string') return j.message;
  } catch {
    /* fallback to status text */
  }
  return `Request failed (${r.status})`;
}

export async function apiGet<T>(path: string, signal?: AbortSignal): Promise<T> {
  const r = await fetch(path, { method: 'GET', headers: makeHeaders(false), signal });
  if (!r.ok) throw new ApiError(r.status, await parseJsonError(r));
  return r.json() as Promise<T>;
}

export async function apiPost<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const r = await fetch(path, {
    method: 'POST',
    headers: makeHeaders(true),
    body: JSON.stringify(body),
    signal,
  });
  if (!r.ok) throw new ApiError(r.status, await parseJsonError(r));
  return r.json() as Promise<T>;
}

export const fetchLibrary = () => apiGet<LibraryResponse>('/v1/library');
export const fetchDrives = () => apiGet<DrivesResponse>('/v1/drives');
export const fetchSettings = () => apiGet<SettingsState>('/v1/settings');
export const fetchSessions = () => apiGet<{ sessions: SessionSummary[] }>('/v1/sessions');

export const updateLibraryRoots = (op: 'add' | 'remove' | 'clear', path?: string) =>
  apiPost<{ ok: boolean; roots: { path: string; free_gb?: number; custom: boolean }[] }>(
    '/v1/library/roots',
    path ? { op, path } : { op },
  );

export const loadModel = (model: string, save: boolean) =>
  apiPost<{ ok: boolean; model: string; path: string; jev: boolean; saved: boolean }>(
    '/v1/models/load',
    { model, save },
  );

export const searchHfHub = (query: string, signal?: AbortSignal) =>
  apiPost<{ ok: boolean; query: string; results: HfSearchResult[] }>(
    '/v1/models/hf_search',
    { query },
    signal,
  );

export const browseHfRepo = (repo: string, dest_dir?: string, signal?: AbortSignal) =>
  apiPost<{
    ok: boolean;
    repo: string;
    dest_dir: string;
    dest_free_gb?: number;
    recommended?: string;
    files: HfVariant[];
  }>('/v1/models/browse', { repo, dest_dir }, signal);

export const cancelImportJob = () => apiPost<{ ok: boolean; cancelling: boolean }>('/v1/models/cancel', {});

export const streamModelLab = (
  body: Record<string, unknown>,
  onData: (payload: Record<string, unknown>) => void,
  signal?: AbortSignal,
) => streamSseJson('/v1/models/lab', body, onData, signal);

export async function streamSseJson(
  path: string,
  body: Record<string, unknown>,
  onData: (payload: Record<string, unknown>) => void,
  signal?: AbortSignal,
): Promise<void> {
  const r = await fetch(path, {
    method: 'POST',
    headers: makeHeaders(true),
    body: JSON.stringify({ ...body, stream: true }),
    signal,
  });
  if (!r.ok) throw new ApiError(r.status, await parseJsonError(r));
  if (!r.body) throw new ApiError(500, 'Streaming response body unavailable');
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = '';
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let idx: number;
    while ((idx = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, idx).replace(/\r$/, '');
      buf = buf.slice(idx + 1);
      if (!line.startsWith('data:')) continue;
      const raw = line.slice(5).trim();
      if (!raw || raw === '[DONE]') continue;
      try {
        const parsed = JSON.parse(raw) as Record<string, unknown>;
        onData(parsed);
      } catch {
        /* ignore malformed partial lines */
      }
    }
  }
}

export interface ChatStreamCallbacks {
  onText: (chunk: string) => void;
  onReasoning: (chunk: string) => void;
  onToolCall: (tc: ToolCallItem) => void;
  onTimings: (t: TurnTimings) => void;
  onFinish?: (reason: string) => void;
  onError: (msg: string) => void;
}

export async function streamChatCompletion(
  payload: Record<string, unknown>,
  cb: ChatStreamCallbacks,
  signal: AbortSignal,
): Promise<void> {
  await streamSseJson(
    '/v1/chat/completions',
    { ...payload, stream: true, stream_options: { include_usage: true } },
    (j) => {
      if (j.error && typeof j.error === 'object') {
        const errObj = j.error as { message?: string };
        if (errObj.message) cb.onError(errObj.message);
        return;
      }
      if (j.timings && typeof j.timings === 'object') {
        cb.onTimings(j.timings as TurnTimings);
      }
      const choices = j.choices as Array<{
        finish_reason?: string | null;
        delta?: {
          content?: string;
          reasoning_content?: string;
          tool_calls?: Array<{
            id?: string;
            function?: { name?: string; arguments?: string };
          }>;
        };
      }> | undefined;
      const fr = choices?.[0]?.finish_reason;
      if (typeof fr === 'string' && fr) cb.onFinish?.(fr);
      const delta = choices?.[0]?.delta;
      if (!delta) return;
      if (typeof delta.reasoning_content === 'string' && delta.reasoning_content) {
        cb.onReasoning(delta.reasoning_content);
      }
      if (typeof delta.content === 'string' && delta.content) {
        cb.onText(delta.content);
      }
      if (Array.isArray(delta.tool_calls)) {
        for (const tc of delta.tool_calls) {
          cb.onToolCall({
            id: tc.id || `call_${Date.now()}`,
            name: tc.function?.name || 'tool',
            arguments: tc.function?.arguments || '{}',
          });
        }
      }
    },
    signal,
  );
}

export async function transcribeWav(wav: Blob, partial: boolean): Promise<{ text?: string; eou?: number }> {
  const h = makeHeaders(false);
  h['Content-Type'] = 'audio/wav';
  const r = await fetch(`/v1/audio/transcriptions${partial ? '?partial=1' : ''}`, {
    method: 'POST',
    headers: h,
    body: wav,
  });
  if (!r.ok) throw new ApiError(r.status, await parseJsonError(r));
  return r.json();
}

export async function synthesizeWav(text: string): Promise<Blob> {
  const r = await fetch('/v1/audio/speech', {
    method: 'POST',
    headers: makeHeaders(true),
    body: JSON.stringify({ input: text }),
  });
  if (!r.ok) throw new ApiError(r.status, await parseJsonError(r));
  return r.blob();
}

export function encodeWav16k(chunks: Float32Array[], sampleRate: number): Blob {
  let total = 0;
  for (const c of chunks) total += c.length;
  const ratio = sampleRate / 16000;
  const outLen = Math.max(1, Math.floor(total / ratio));
  const pcm = new Int16Array(outLen);
  const flat = new Float32Array(total);
  let off = 0;
  for (const c of chunks) {
    flat.set(c, off);
    off += c.length;
  }
  for (let i = 0; i < outLen; i++) {
    const idx = Math.min(total - 1, Math.floor(i * ratio));
    const s = Math.max(-1, Math.min(1, flat[idx] || 0));
    pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  const buf = new ArrayBuffer(44 + pcm.byteLength);
  const view = new DataView(buf);
  const writeStr = (pos: number, str: string) => {
    for (let i = 0; i < str.length; i++) view.setUint8(pos + i, str.charCodeAt(i));
  };
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + pcm.byteLength, true);
  writeStr(8, 'WAVEfmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, 16000, true);
  view.setUint32(28, 32000, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, pcm.byteLength, true);
  new Int16Array(buf, 44).set(pcm);
  return new Blob([buf], { type: 'audio/wav' });
}
