import { useEffect, useRef, useState } from 'preact/hooks';
import type {
  Capabilities,
  ChatMessage,
  JevChoice,
  LibraryModel,
  TurnTimings,
} from '../types';
import {
  apiPost,
  encodeWav16k,
  synthesizeWav,
  transcribeWav,
} from '../api';
import { MarkdownView } from '../markdown';
import {
  IconBranch,
  IconCheck,
  IconChevron,
  IconClose,
  IconCopy,
  IconCpu,
  IconEdit,
  IconImage,
  IconMic,
  IconRefresh,
  IconSend,
  IconSpark,
  IconStop,
  IconTerminal,
  IconVolume,
} from '../icons';

interface ChatWorkspaceProps {
  messages: ChatMessage[];
  busy: boolean;
  activeModel: LibraryModel | null;
  activeModelName: string;
  capabilities: Capabilities;
  jevMode: boolean;
  thinkingMode: 'instant' | 'smart' | 'deep';
  onThinkingModeChange: (m: 'instant' | 'smart' | 'deep') => void;
  onSend: (text: string, images: string[]) => void;
  onStop: () => void;
  onRegenerate: (index: number) => void;
  onEditResend: (index: number, newText: string) => void;
  onBranchFrom: (index: number) => void;
  onContinueFrom: (index: number) => void;
  onSubmitToolResult: (callId: string, toolName: string, resultText: string) => void;
  onOpenHub: () => void;
  onPrefillDraft: (text: string) => void;
  onToast: (msg: string, isError?: boolean) => void;
}

const STARTER_PROMPTS = [
  'Explain how a Vulkan compute shader dispatches workgroups in 4 concise bullet points.',
  'Write a clean, allocation-free C23 ring buffer for fixed-size structs.',
  'Compare 2-bit Hadamard quantization against Q4_K_M for local 30B inference.',
];

function ReasoningTrace({
  reasoning,
  streaming,
  hasAnswer,
  thinkingMs,
}: {
  reasoning: string;
  streaming: boolean;
  hasAnswer: boolean;
  thinkingMs?: number;
}) {
  const [expanded, setExpanded] = useState(true);
  const [userToggled, setUserToggled] = useState(false);

  useEffect(() => {
    if (!userToggled && hasAnswer && expanded) {
      setExpanded(false);
    }
  }, [hasAnswer, userToggled, expanded]);

  const secs = thinkingMs !== undefined ? (thinkingMs / 1000).toFixed(1) : null;
  const approxToks = Math.max(1, Math.round(reasoning.length / 4));

  return (
    <div class={`trace-card ${expanded ? 'open' : ''}`}>
      <button
        type="button"
        class="trace-head"
        aria-expanded={expanded}
        onClick={() => {
          setUserToggled(true);
          setExpanded((v) => !v);
        }}
      >
        <IconChevron size={14} className={`chev ${expanded ? 'rot' : ''}`} />
        {streaming && !hasAnswer ? <span class="pulse-dot" aria-hidden="true" /> : <IconSpark size={13} />}
        <span class="trace-title">
          {streaming && !hasAnswer ? 'Thinking…' : 'Thought process'}
        </span>
        <span class="trace-meta num">
          {secs ? `${secs}s · ` : ''}~{approxToks} tok
        </span>
      </button>
      {expanded ? <pre class="trace-body">{reasoning}</pre> : null}
    </div>
  );
}

function ToolCallCard({
  call,
  onReply,
}: {
  call: { id: string; name: string; arguments: string };
  onReply: (callId: string, name: string, result: string) => void;
}) {
  const [copied, setCopied] = useState(false);
  const [replyOpen, setReplyOpen] = useState(false);
  const [replyText, setReplyText] = useState('');

  let prettyArgs = call.arguments;
  try {
    prettyArgs = JSON.stringify(JSON.parse(call.arguments), null, 2);
  } catch {
    /* keep raw string */
  }

  return (
    <div class="tool-card">
      <div class="tool-head">
        <IconTerminal size={14} />
        <strong class="tool-name">{call.name}</strong>
        <span class="tool-id num">{call.id}</span>
        <div class="tool-acts">
          <button
            type="button"
            class="btn-ghost-xs"
            onClick={() => setReplyOpen((v) => !v)}
          >
            Send result
          </button>
          <button
            type="button"
            class="btn-ghost-xs"
            onClick={() => {
              navigator.clipboard?.writeText(prettyArgs).catch(() => {});
              setCopied(true);
              setTimeout(() => setCopied(false), 1400);
            }}
          >
            {copied ? <IconCheck size={12} /> : <IconCopy size={12} />}
            <span>{copied ? 'Copied' : 'Copy'}</span>
          </button>
        </div>
      </div>
      <pre class="tool-args">{prettyArgs}</pre>
      {replyOpen ? (
        <form
          class="tool-reply-form"
          onSubmit={(e) => {
            e.preventDefault();
            if (!replyText.trim()) return;
            onReply(call.id, call.name, replyText.trim());
            setReplyText('');
            setReplyOpen(false);
          }}
        >
          <label class="sr-only" for={`tr-${call.id}`}>Tool result JSON or text</label>
          <textarea
            id={`tr-${call.id}`}
            rows={2}
            value={replyText}
            onInput={(e) => setReplyText((e.target as HTMLTextAreaElement).value)}
            placeholder='{"status":"ok","value":"..."}'
          />
          <button type="submit" class="btn-sec-sm">Submit tool result</button>
        </form>
      ) : null}
    </div>
  );
}

function TurnStats({ t }: { t: TurnTimings }) {
  const parts: string[] = [];
  if (t.decode_tok_per_s && t.decode_tok_per_s > 0) parts.push(`${t.decode_tok_per_s.toFixed(1)} tok/s`);
  if (t.ttft_s !== undefined && t.ttft_s >= 0) parts.push(`TTFT ${Math.round(t.ttft_s * 1000)} ms`);
  if (t.cached_tokens && t.cached_tokens > 0) parts.push(`cached ${t.cached_tokens.toLocaleString()} tok`);
  if (t.spec_drafted && t.spec_drafted > 0) {
    const pct = Math.round(((t.spec_accepted || 0) * 100) / t.spec_drafted);
    parts.push(`draft ${pct}%`);
  }
  if (!parts.length) return null;
  return <span class="turn-stats num">{parts.join(' · ')}</span>;
}

function JevStudio({
  activeModelName,
  onToast,
}: {
  activeModelName: string;
  onToast: (msg: string, isError?: boolean) => void;
}) {
  const [context, setContext] = useState('');
  const [question, setQuestion] = useState('Should we deploy this change to production?');
  const [optionsText, setOptionsText] = useState('yes\nno');
  const [running, setRunning] = useState(false);
  const [results, setResults] = useState<JevChoice[]>([]);
  const [rawJson, setRawJson] = useState('');

  async function runDecide(e: Event) {
    e.preventDefault();
    const opts = optionsText.split('\n').map((s) => s.trim()).filter(Boolean);
    if (!question.trim() || opts.length < 2) {
      onToast('Enter a question and at least two choices (one per line).', true);
      return;
    }
    setRunning(true);
    try {
      const payload = {
        context: context.trim() || undefined,
        question: question.trim(),
        choices: opts,
      };
      const r = await apiPost<Record<string, unknown>>('/v1/decide', payload);
      setRawJson(JSON.stringify(r, null, 2));
      const parsed: JevChoice[] = [];
      const probs = r.probabilities as Record<string, number> | undefined;
      if (probs && typeof probs === 'object') {
        for (const [k, v] of Object.entries(probs)) {
          parsed.push({ label: k, probability: Number(v) || 0 });
        }
      } else if (Array.isArray(r.choices)) {
        for (const item of r.choices as Array<{ label?: string; text?: string; probability?: number; prob?: number }>) {
          parsed.push({
            label: item.label || item.text || 'choice',
            probability: Number(item.probability ?? item.prob ?? 0),
          });
        }
      }
      parsed.sort((a, b) => b.probability - a.probability);
      setResults(parsed);
    } catch (err) {
      onToast(err instanceof Error ? err.message : 'Decision request failed', true);
    } finally {
      setRunning(false);
    }
  }

  return (
    <div class="jev-wrap">
      <div class="jev-card">
        <div class="jev-hd">
          <h2>JEV Decision Studio</h2>
          <span class="chip chip-accent">{activeModelName}</span>
        </div>
        <p class="muted-sm">Single-pass calibrated probability scoring via <code>POST /v1/decide</code>.</p>
        <form class="jev-form" onSubmit={runDecide}>
          <div class="form-sec">
            <label class="form-lbl" for="jev-ctx">Context (optional)</label>
            <textarea
              id="jev-ctx"
              rows={3}
              value={context}
              onInput={(e) => setContext((e.target as HTMLTextAreaElement).value)}
              placeholder="Paste supporting evidence or facts…"
            />
          </div>
          <div class="form-sec">
            <label class="form-lbl" for="jev-q">Decision question</label>
            <input
              id="jev-q"
              type="text"
              value={question}
              onInput={(e) => setQuestion((e.target as HTMLInputElement).value)}
            />
          </div>
          <div class="form-sec">
            <label class="form-lbl" for="jev-opts">Choices (one per line)</label>
            <textarea
              id="jev-opts"
              rows={3}
              value={optionsText}
              onInput={(e) => setOptionsText((e.target as HTMLTextAreaElement).value)}
            />
          </div>
          <div class="form-footer">
            <span />
            <button type="submit" class="btn-primary" disabled={running}>
              {running ? 'Scoring…' : 'Score probabilities'}
            </button>
          </div>
        </form>

        {results.length > 0 ? (
          <div class="jev-results">
            {results.map((r) => {
              const pct = Math.max(0, Math.min(100, r.probability * 100));
              return (
                <div class="jev-bar-row" key={r.label}>
                  <div class="jev-bar-hd">
                    <span>{r.label}</span>
                    <strong class="num">{pct.toFixed(1)}%</strong>
                  </div>
                  <svg class="prog-bar" viewBox="0 0 100 6" preserveAspectRatio="none" aria-hidden="true">
                    <rect class="bar-bg" width="100" height="6" rx="3" />
                    <rect class="bar-fill" width={pct} height="6" rx="3" />
                  </svg>
                </div>
              );
            })}
          </div>
        ) : rawJson ? (
          <pre class="tool-args">{rawJson}</pre>
        ) : null}
      </div>
    </div>
  );
}

export function ChatWorkspace({
  messages,
  busy,
  activeModel,
  activeModelName,
  capabilities,
  jevMode,
  thinkingMode,
  onThinkingModeChange,
  onSend,
  onStop,
  onRegenerate,
  onEditResend,
  onBranchFrom,
  onContinueFrom,
  onSubmitToolResult,
  onOpenHub,
  onPrefillDraft,
  onToast,
}: ChatWorkspaceProps) {
  const [draft, setDraft] = useState('');
  const [pendingImgs, setPendingImgs] = useState<string[]>([]);
  const [dragOver, setDragOver] = useState(false);
  const [copiedId, setCopiedId] = useState('');
  const [editIdx, setEditIdx] = useState<number | null>(null);
  const [editText, setEditText] = useState('');
  const [speakingId, setSpeakingId] = useState('');
  const [recOn, setRecOn] = useState(false);
  const [recSec, setRecSec] = useState(0);

  const feedRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const stickBottomRef = useRef(true);
  const prefillTimerRef = useRef<number | null>(null);

  // Mic capture state
  const micRef = useRef<{
    stream?: MediaStream;
    ctx?: AudioContext;
    proc?: ScriptProcessorNode;
    chunks: Float32Array[];
    rate: number;
    poll?: number;
    tick?: number;
    baseText: string;
    busy: boolean;
    spoke: boolean;
    quiet: number;
  }>({ chunks: [], rate: 16000, baseText: '', busy: false, spoke: false, quiet: 0 });

  useEffect(() => {
    const el = feedRef.current;
    if (!el) return;
    if (stickBottomRef.current) el.scrollTop = el.scrollHeight;
  }, [messages]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === '/' && document.activeElement?.tagName !== 'INPUT' && document.activeElement?.tagName !== 'TEXTAREA') {
        e.preventDefault();
        inputRef.current?.focus();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  function onFeedScroll() {
    const el = feedRef.current;
    if (!el) return;
    stickBottomRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 64;
  }

  function addImageFile(file: File | null) {
    if (!file || !file.type.startsWith('image/')) return;
    if (pendingImgs.length >= 8) {
      onToast('Maximum 8 images per message.', true);
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setPendingImgs((prev) => [...prev, reader.result as string]);
      }
    };
    reader.readAsDataURL(file);
  }

  function handleDraftChange(val: string) {
    setDraft(val);
    if (prefillTimerRef.current) window.clearTimeout(prefillTimerRef.current);
    if (!busy && val.trim().length >= 24) {
      prefillTimerRef.current = window.setTimeout(() => {
        onPrefillDraft(val);
      }, 900);
    }
  }

  function submitCurrent() {
    if (busy) return;
    const text = draft.trim();
    if (!text && pendingImgs.length === 0) return;
    stickBottomRef.current = true;
    const imgs = [...pendingImgs];
    setDraft('');
    setPendingImgs([]);
    onSend(text, imgs);
  }

  function stopSpeaking() {
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current = null;
    }
    window.speechSynthesis?.cancel();
    setSpeakingId('');
  }

  async function toggleSpeak(msg: ChatMessage) {
    if (speakingId === msg.id) {
      stopSpeaking();
      return;
    }
    stopSpeaking();
    const clean = msg.content.trim();
    if (!clean) return;
    setSpeakingId(msg.id);
    if (capabilities.tts) {
      try {
        const blob = await synthesizeWav(clean);
        const url = URL.createObjectURL(blob);
        const a = new Audio(url);
        audioRef.current = a;
        a.onended = () => {
          URL.revokeObjectURL(url);
          setSpeakingId('');
        };
        a.onerror = () => {
          URL.revokeObjectURL(url);
          setSpeakingId('');
        };
        await a.play();
        return;
      } catch {
        /* fallback to browser speech synthesis */
      }
    }
    if ('speechSynthesis' in window) {
      const u = new SpeechSynthesisUtterance(clean);
      u.onend = () => setSpeakingId('');
      u.onerror = () => setSpeakingId('');
      window.speechSynthesis.speak(u);
    } else {
      setSpeakingId('');
      onToast('No local or browser speech voice available.', true);
    }
  }

  function releaseMic() {
    const m = micRef.current;
    if (m.poll) window.clearInterval(m.poll);
    if (m.tick) window.clearInterval(m.tick);
    m.poll = undefined;
    m.tick = undefined;
    try { m.proc?.disconnect(); } catch { /* ignore */ }
    try { m.ctx?.close(); } catch { /* ignore */ }
    m.stream?.getTracks().forEach((t) => t.stop());
    m.proc = undefined;
    m.ctx = undefined;
    m.stream = undefined;
    setRecOn(false);
    setRecSec(0);
  }

  async function finishMic() {
    const m = micRef.current;
    const chunks = m.chunks.slice();
    const rate = m.rate;
    const base = m.baseText;
    m.chunks = [];
    releaseMic();
    if (!chunks.length) return;
    try {
      const wav = encodeWav16k(chunks, rate);
      const res = await transcribeWav(wav, false);
      const text = (res.text || '').trim();
      if (text) setDraft(base ? `${base} ${text}` : text);
    } catch (err) {
      onToast(err instanceof Error ? err.message : 'Transcription failed', true);
    }
  }

  async function toggleMic() {
    if (recOn) {
      await finishMic();
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      onToast('Microphone capture is not supported in this browser.', true);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const ctx = new AudioContext();
      const src = ctx.createMediaStreamSource(stream);
      const proc = ctx.createScriptProcessor(4096, 1, 1);
      const m = micRef.current;
      m.stream = stream;
      m.ctx = ctx;
      m.proc = proc;
      m.rate = ctx.sampleRate || 16000;
      m.chunks = [];
      m.baseText = draft.trim();
      m.busy = false;
      m.spoke = false;
      m.quiet = 0;

      proc.onaudioprocess = (ev) => {
        const ch = ev.inputBuffer.getChannelData(0);
        const copy = new Float32Array(ch.length);
        let peak = 0;
        for (let i = 0; i < ch.length; i++) {
          copy[i] = ch[i];
          const a = Math.abs(ch[i]);
          if (a > peak) peak = a;
        }
        m.chunks.push(copy);
        const dt = ch.length / m.rate;
        if (peak > 0.025) {
          m.spoke = true;
          m.quiet = 0;
        } else if (m.spoke) {
          m.quiet += dt;
        }
      };
      src.connect(proc);
      proc.connect(ctx.destination);
      setRecOn(true);
      setRecSec(0);
      m.tick = window.setInterval(() => setRecSec((s) => s + 1), 1000);
      m.poll = window.setInterval(async () => {
        if (m.busy || !m.chunks.length) return;
        m.busy = true;
        try {
          const wav = encodeWav16k(m.chunks.slice(), m.rate);
          const j = await transcribeWav(wav, true);
          const t = (j.text || '').trim();
          if (t) setDraft(m.baseText ? `${m.baseText} ${t}` : t);
          if (m.spoke && ((j.eou !== undefined && j.eou >= 0.65 && m.quiet >= 0.6) || m.quiet >= 2.5)) {
            await finishMic();
          }
        } catch {
          /* ignore transient partial errors */
        } finally {
          m.busy = false;
        }
      }, 1200);
    } catch {
      releaseMic();
      onToast('Microphone permission denied.', true);
    }
  }

  if (jevMode) {
    return <JevStudio activeModelName={activeModelName} onToast={onToast} />;
  }

  const lineCount = draft.split('\n').length;
  const rows = Math.min(10, Math.max(2, lineCount));

  return (
    <div
      class={`chat-wrap ${dragOver ? 'drag-over' : ''}`}
      onDragOver={(e) => {
        if (e.dataTransfer?.types.includes('Files')) {
          e.preventDefault();
          setDragOver(true);
        }
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setDragOver(false);
      }}
      onDrop={(e) => {
        setDragOver(false);
        const files = e.dataTransfer?.files;
        if (!files) return;
        let any = false;
        for (let i = 0; i < files.length; i++) {
          if (files[i].type.startsWith('image/')) {
            any = true;
            addImageFile(files[i]);
          }
        }
        if (any) e.preventDefault();
      }}
    >
      <div class="chat-feed" ref={feedRef} onScroll={onFeedScroll}>
        {messages.length === 0 ? (
          <div class="empty-stage">
            <div class="empty-hero">
              <div class="empty-badge">
                <IconCpu size={14} />
                <span>{activeModelName || 'Local engine'}</span>
                {activeModel?.quant ? <span class="chip chip-accent">{activeModel.quant}</span> : null}
              </div>
              <h1>What do you want to work on?</h1>
              <p class="empty-sub">
                Running 100% locally on your hardware. Press <kbd class="kbd">Ctrl K</kbd> anytime to search models, scan drives, convert, or download.
              </p>
              <div class="starter-grid">
                {STARTER_PROMPTS.map((sp) => (
                  <button
                    type="button"
                    key={sp}
                    class="starter-card"
                    onClick={() => onSend(sp, [])}
                    disabled={busy}
                  >
                    {sp}
                  </button>
                ))}
              </div>
              <div class="empty-links">
                <button type="button" class="btn-sec-sm" onClick={onOpenHub}>
                  Switch model or scan drives
                </button>
              </div>
            </div>
          </div>
        ) : (
          <div class="msg-stream">
            {messages.map((msg, idx) => (
              <article
                class={`msg-row msg-${msg.role}`}
                key={msg.id}
              >
                <div class="msg-head">
                  <span class="msg-role">
                    {msg.role === 'user' ? 'You' : msg.role === 'tool' ? `Tool · ${msg.tool_name || msg.tool_call_id || 'result'}` : activeModelName || 'Assistant'}
                  </span>
                  <div class="msg-actions">
                    {msg.timings ? <TurnStats t={msg.timings} /> : null}
                    {msg.role === 'user' && !busy ? (
                      <button
                        type="button"
                        class="btn-ghost-xs"
                        onClick={() => {
                          setEditIdx(idx);
                          setEditText(msg.content);
                        }}
                      >
                        <IconEdit size={12} />
                        <span>Edit</span>
                      </button>
                    ) : null}
                    {msg.role === 'assistant' && !msg.streaming ? (
                      <>
                        <button
                          type="button"
                          class="btn-ghost-xs"
                          disabled={busy}
                          onClick={() => onRegenerate(idx)}
                        >
                          <IconRefresh size={12} />
                          <span>Regenerate</span>
                        </button>
                        <button
                          type="button"
                          class="btn-ghost-xs"
                          disabled={busy}
                          onClick={() => onBranchFrom(idx)}
                          title="Start a branch from this turn"
                        >
                          <IconBranch size={12} />
                          <span>Branch</span>
                        </button>
                        <button
                          type="button"
                          class={`btn-ghost-xs ${speakingId === msg.id ? 'active' : ''}`}
                          onClick={() => toggleSpeak(msg)}
                          aria-label={speakingId === msg.id ? 'Stop speaking' : 'Read reply aloud'}
                        >
                          <IconVolume size={12} />
                          <span>{speakingId === msg.id ? 'Stop' : 'Speak'}</span>
                        </button>
                      </>
                    ) : null}
                    <button
                      type="button"
                      class="btn-ghost-xs"
                      onClick={() => {
                        navigator.clipboard?.writeText(msg.content).catch(() => {});
                        setCopiedId(msg.id);
                        setTimeout(() => setCopiedId(''), 1400);
                      }}
                    >
                      {copiedId === msg.id ? <IconCheck size={12} /> : <IconCopy size={12} />}
                      <span>{copiedId === msg.id ? 'Copied' : 'Copy'}</span>
                    </button>
                  </div>
                </div>

                {msg.images && msg.images.length > 0 ? (
                  <div class="msg-imgs">
                    {msg.images.map((src, ii) => (
                      <img key={ii} src={src} alt={`Attached image ${ii + 1}`} />
                    ))}
                  </div>
                ) : null}

                {msg.reasoning ? (
                  <ReasoningTrace
                    reasoning={msg.reasoning}
                    streaming={!!msg.streaming}
                    hasAnswer={msg.content.length > 0}
                    thinkingMs={msg.thinking_ms}
                  />
                ) : null}

                {editIdx === idx ? (
                  <form
                    class="edit-form"
                    onSubmit={(e) => {
                      e.preventDefault();
                      setEditIdx(null);
                      onEditResend(idx, editText);
                    }}
                  >
                    <label class="sr-only" for={`edit-${msg.id}`}>Edit message</label>
                    <textarea
                      id={`edit-${msg.id}`}
                      rows={Math.min(8, Math.max(2, editText.split('\n').length))}
                      value={editText}
                      onInput={(e) => setEditText((e.target as HTMLTextAreaElement).value)}
                    />
                    <div class="edit-btns">
                      <button type="submit" class="btn-primary-sm">Resend edited message</button>
                      <button type="button" class="btn-sec-sm" onClick={() => setEditIdx(null)}>Cancel</button>
                    </div>
                  </form>
                ) : msg.role === 'assistant' ? (
                  msg.content ? (
                    <MarkdownView text={msg.content} />
                  ) : msg.streaming && !msg.reasoning ? (
                    <div class="streaming-placeholder">
                      <span class="pulse-dot" aria-hidden="true" />
                      <span>Generating…</span>
                    </div>
                  ) : null
                ) : (
                  <div class="user-text">{msg.content}</div>
                )}

                {msg.tool_calls && msg.tool_calls.length > 0 ? (
                  <div class="tool-stack">
                    {msg.tool_calls.map((tc) => (
                      <ToolCallCard
                        key={tc.id}
                        call={tc}
                        onReply={onSubmitToolResult}
                      />
                    ))}
                  </div>
                ) : null}

                {msg.role === 'assistant' && !msg.streaming && !msg.error &&
                (msg.timings?.terminal_reason === 'token_budget' || msg.finish_reason === 'length') ? (
                  <div class="limit-banner" role="status">
                    <span>
                      Reached reply limit
                      {msg.timings?.completion_tokens
                        ? ` (${msg.timings.completion_tokens.toLocaleString()} tokens)`
                        : ''}
                      {' — paused at max_tokens.'}
                    </span>
                    <button
                      type="button"
                      class="btn-primary-sm"
                      disabled={busy}
                      onClick={() => onContinueFrom(idx)}
                    >
                      Continue →
                    </button>
                  </div>
                ) : null}

                {msg.role === 'assistant' && !msg.streaming && !msg.error &&
                msg.timings?.terminal_reason === 'context_limit' ? (
                  <div class="limit-banner" role="status">
                    <span>Reached full context window — start a new chat or branch from an earlier turn.</span>
                  </div>
                ) : null}

                {msg.error ? <div class="msg-err" role="alert">{msg.error}</div> : null}
              </article>
            ))}
          </div>
        )}
      </div>

      {/* Composer */}
      <footer class="composer-bar">
        <div class="composer-inner">
          {pendingImgs.length > 0 ? (
            <div class="img-tray">
              {pendingImgs.map((src, i) => (
                <div class="img-thumb" key={i}>
                  <img src={src} alt={`Pending upload ${i + 1}`} />
                  <button
                    type="button"
                    class="img-rm"
                    aria-label={`Remove image ${i + 1}`}
                    onClick={() => setPendingImgs((prev) => prev.filter((_, idx) => idx !== i))}
                  >
                    <IconClose size={11} />
                  </button>
                </div>
              ))}
            </div>
          ) : null}

          <div class="composer-box">
            <label class="sr-only" for="chat-input">Message</label>
            <textarea
              id="chat-input"
              ref={inputRef}
              rows={rows}
              value={draft}
              onInput={(e) => handleDraftChange((e.target as HTMLTextAreaElement).value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  submitCurrent();
                }
              }}
              onPaste={(e) => {
                const items = e.clipboardData?.items;
                if (!items) return;
                for (let i = 0; i < items.length; i++) {
                  if (items[i].type.startsWith('image/')) {
                    e.preventDefault();
                    addImageFile(items[i].getAsFile());
                  }
                }
              }}
              placeholder="Message vkllm… (Enter to send, Shift+Enter for new line)"
            />

            <div class="composer-foot">
              <div class="comp-left">
                <input
                  ref={fileRef}
                  type="file"
                  accept="image/*"
                  multiple
                  hidden
                  onChange={(e) => {
                    const fs = (e.target as HTMLInputElement).files;
                    if (fs) for (let i = 0; i < fs.length; i++) addImageFile(fs[i]);
                    (e.target as HTMLInputElement).value = '';
                  }}
                />
                {capabilities.vision ? (
                  <button
                    type="button"
                    class="btn-icon-sm"
                    onClick={() => fileRef.current?.click()}
                    aria-label="Attach image"
                    title="Attach image"
                  >
                    <IconImage size={16} />
                  </button>
                ) : null}
                {capabilities.asr ? (
                  <button
                    type="button"
                    class={`btn-ghost-sm ${recOn ? 'rec-active' : ''}`}
                    onClick={toggleMic}
                    aria-label={recOn ? 'Stop recording voice' : 'Dictate with TinyASR microphone'}
                  >
                    <IconMic size={15} />
                    <span class="num">{recOn ? `Stop (${recSec}s)` : 'Mic'}</span>
                  </button>
                ) : null}

                <div class="effort-seg" role="group" aria-label="Thinking effort">
                  {(
                    [
                      ['instant', 'Instant'],
                      ['smart', 'Smart'],
                      ['deep', 'Deep'],
                    ] as const
                  ).map(([val, lbl]) => (
                    <button
                      type="button"
                      key={val}
                      class={`eff-btn ${thinkingMode === val ? 'active' : ''}`}
                      aria-pressed={thinkingMode === val}
                      onClick={() => onThinkingModeChange(val)}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
              </div>

              <div class="comp-right">
                {busy ? (
                  <button type="button" class="btn-danger-sm" onClick={onStop}>
                    <IconStop size={14} />
                    <span>Stop</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    class="btn-primary-sm"
                    onClick={submitCurrent}
                    disabled={!draft.trim() && pendingImgs.length === 0}
                  >
                    <IconSend size={14} />
                    <span>Send</span>
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      </footer>
    </div>
  );
}
