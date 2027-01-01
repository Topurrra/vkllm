import { useEffect, useState } from 'preact/hooks';
import type { HardwareInfo, SettingsState, TurnTimings } from '../types';
import { IconClose, IconSpark } from '../icons';

interface InspectorDrawerProps {
  open: boolean;
  onClose: () => void;
  settings: SettingsState | null;
  hardware?: HardwareInfo;
  lastTimings: TurnTimings | null;
  saving: boolean;
  attachingDraft: boolean;
  onApplySettings: (payload: Record<string, unknown>) => void;
  onOpenDrafts: () => void;
  onDetachDraft: (saveDefault: boolean) => void;
}

export function InspectorDrawer({
  open,
  onClose,
  settings,
  hardware,
  lastTimings,
  saving,
  attachingDraft,
  onApplySettings,
  onOpenDrafts,
  onDetachDraft,
}: InspectorDrawerProps) {
  const [style, setStyle] = useState<'balanced' | 'coding' | 'creative'>('balanced');
  const [thinking, setThinking] = useState<'instant' | 'smart' | 'deep'>('smart');
  const [length, setLength] = useState<'short' | 'normal' | 'long' | 'max'>('normal');
  const [pcMode, setPcMode] = useState<'max_speed' | 'multitask'>('max_speed');
  const [copyAhead, setCopyAhead] = useState(true);
  const [mtpOn, setMtpOn] = useState(true);
  const [draftTokens, setDraftTokens] = useState(4);
  const [system, setSystem] = useState('');
  const [saveDef, setSaveDef] = useState(true);
  const [applyHw, setApplyHw] = useState(false);

  const [temp, setTemp] = useState(0.6);
  const [topP, setTopP] = useState(0.95);
  const [topK, setTopK] = useState(20);
  const [presPen, setPresPen] = useState(0.0);
  const [maxTok, setMaxTok] = useState(4096);
  const [thinkBud, setThinkBud] = useState(-1);
  const [gpuCache, setGpuCache] = useState(-1);
  const [threads, setThreads] = useState(0);

  useEffect(() => {
    if (!settings) return;
    setStyle(settings.style);
    setThinking(settings.thinking);
    setLength(settings.length);
    setPcMode(settings.pc_mode);
    setSystem(settings.system || '');
    if (settings.speculation) {
      setCopyAhead(settings.speculation.copy_ahead);
      setMtpOn(settings.speculation.mtp_enabled);
      setDraftTokens(settings.speculation.draft_tokens || 4);
    }
    if (settings.advanced) {
      setTemp(settings.advanced.temperature);
      setTopP(settings.advanced.top_p);
      setTopK(settings.advanced.top_k);
      setPresPen(settings.advanced.presence_penalty);
      setMaxTok(settings.advanced.max_tokens);
      setThinkBud(settings.advanced.thinking_budget);
      setGpuCache(settings.advanced.gpu_expert_cache);
      setThreads(settings.advanced.threads);
    }
  }, [settings]);

  const ctxMax = settings?.context || hardware?.context || 16384;
  const usedTok = (lastTimings?.prompt_tokens || 0) + (lastTimings?.completion_tokens || 0);
  const ctxPct = ctxMax > 0 ? Math.min(100, (usedTok * 100) / ctxMax) : 0;
  const cachePct =
    lastTimings && lastTimings.prompt_tokens
      ? Math.round(((lastTimings.cached_tokens || 0) * 100) / lastTimings.prompt_tokens)
      : 0;
  const draftPct =
    lastTimings && lastTimings.spec_drafted
      ? Math.round(((lastTimings.spec_accepted || 0) * 100) / lastTimings.spec_drafted)
      : null;

  const spec = settings?.speculation;
  const specMode = spec?.active_mode || 'none';
  const hasAttachedDraft = specMode === 'external_lm' || specMode === 'dflash' || specMode === 'solospec';
  const specModeLabel =
    specMode === 'external_lm'
      ? 'External'
      : specMode === 'dflash'
        ? 'DFlash'
        : specMode === 'solospec'
          ? 'SoloSpec'
          : specMode === 'mtp'
            ? 'MTP'
            : specMode === 'copy'
              ? 'AutoCopy'
              : 'Off';

  function submitSettings(e: Event) {
    e.preventDefault();
    onApplySettings({
      style,
      thinking,
      length,
      pc_mode: pcMode,
      copy_ahead: copyAhead,
      mtp: spec && (spec.mtp_active || spec.mtp_enabled) ? mtpOn : undefined,
      draft_tokens: draftTokens,
      system,
      save: saveDef,
      apply_hardware: applyHw,
      advanced: {
        temperature: Number(temp),
        top_p: Number(topP),
        top_k: Number(topK),
        presence_penalty: Number(presPen),
        max_tokens: Number(maxTok),
        thinking_budget: Number(thinkBud),
        gpu_expert_cache: Number(gpuCache),
        threads: Number(threads),
      },
    });
  }

  return (
    <aside class={`inspector ${open ? 'open' : 'closed'}`} aria-label="Engine telemetry and settings">
      <div class="ins-hd">
        <h2>Tune &amp; Telemetry</h2>
        <button type="button" class="btn-icon-sm" onClick={onClose} aria-label="Close inspector">
          <IconClose size={16} />
        </button>
      </div>

      <div class="ins-body">
        {/* Live Telemetry */}
        <section class="ins-sec" aria-label="Live telemetry">
          <span class="ins-lbl">Live telemetry</span>
          <div class="ctx-box">
            <div class="ctx-hd">
              <span>Context window</span>
              <span class="num">{usedTok.toLocaleString()} / {ctxMax.toLocaleString()}</span>
            </div>
            <svg class="prog-bar" viewBox="0 0 100 6" preserveAspectRatio="none" aria-hidden="true">
              <rect class="bar-bg" width="100" height="6" rx="3" />
              <rect class="bar-fill" width={ctxPct} height="6" rx="3" />
            </svg>
          </div>
          <div class="stat-grid">
            <div class="stat-tile">
              <span class="stat-k">Decode</span>
              <strong class="stat-v num">
                {lastTimings?.decode_tok_per_s ? `${lastTimings.decode_tok_per_s.toFixed(1)} tok/s` : '—'}
              </strong>
            </div>
            <div class="stat-tile">
              <span class="stat-k">Prefill</span>
              <strong class="stat-v num">
                {lastTimings?.prefill_tok_per_s ? `${Math.round(lastTimings.prefill_tok_per_s)} tok/s` : '—'}
              </strong>
            </div>
            <div class="stat-tile">
              <span class="stat-k">First token</span>
              <strong class="stat-v num">
                {lastTimings?.ttft_s !== undefined ? `${Math.round(lastTimings.ttft_s * 1000)} ms` : '—'}
              </strong>
            </div>
            <div class="stat-tile">
              <span class="stat-k">Prefix cache</span>
              <strong class="stat-v num">{lastTimings ? `${cachePct}%` : '—'}</strong>
            </div>
            <div class="stat-tile">
              <span class="stat-k">Draft accept</span>
              <strong class="stat-v num">{draftPct !== null ? `${draftPct}%` : '—'}</strong>
            </div>
            <div class="stat-tile">
              <span class="stat-k">RAM free</span>
              <strong class="stat-v num">
                {hardware?.ram_avail_gb ? `${hardware.ram_avail_gb.toFixed(1)} GB` : '—'}
              </strong>
            </div>
          </div>
        </section>

        {/* Settings Form */}
        <form id="ins-settings-form" class="ins-form" onSubmit={submitSettings}>
          <div class="ins-sec">
            <span class="ins-lbl">Answer style</span>
            <div class="seg-3">
              {(
                [
                  ['balanced', 'Balanced'],
                  ['coding', 'Coding'],
                  ['creative', 'Creative'],
                ] as const
              ).map(([v, l]) => (
                <button
                  type="button"
                  key={v}
                  class={`seg-btn ${style === v ? 'active' : ''}`}
                  aria-pressed={style === v}
                  onClick={() => {
                    setStyle(v);
                    if (v === 'coding') { setTemp(0.1); setTopP(0.9); setTopK(20); }
                    else if (v === 'creative') { setTemp(1.0); setTopP(0.98); setTopK(64); }
                    else { setTemp(0.6); setTopP(0.95); setTopK(40); }
                  }}
                >
                  {l}
                </button>
              ))}
            </div>
          </div>

          <div class="ins-sec">
            <span class="ins-lbl">Thinking</span>
            <div class="seg-3">
              {(
                [
                  ['instant', 'Instant'],
                  ['smart', 'Smart'],
                  ['deep', 'Deep'],
                ] as const
              ).map(([v, l]) => (
                <button
                  type="button"
                  key={v}
                  class={`seg-btn ${thinking === v ? 'active' : ''}`}
                  aria-pressed={thinking === v}
                  onClick={() => setThinking(v)}
                >
                  {l}
                </button>
              ))}
            </div>
          </div>

          <div class="ins-sec">
            <span class="ins-lbl">Reply length</span>
            <div class="seg-4">
              {(
                [
                  ['short', 'Short'],
                  ['normal', 'Normal'],
                  ['long', 'Long'],
                  ['max', 'Max'],
                ] as const
              ).map(([v, l]) => (
                <button
                  type="button"
                  key={v}
                  class={`seg-btn ${length === v ? 'active' : ''}`}
                  aria-pressed={length === v}
                  onClick={() => {
                    setLength(v);
                    setMaxTok(v === 'short' ? 1024 : v === 'long' ? 8192 : v === 'max' ? 16384 : 4096);
                  }}
                >
                  {l}
                </button>
              ))}
            </div>
          </div>

          <div class="ins-sec">
            <span class="ins-lbl">Hardware mode</span>
            <div class="seg-2">
              <button
                type="button"
                class={`seg-btn ${pcMode === 'max_speed' ? 'active' : ''}`}
                aria-pressed={pcMode === 'max_speed'}
                onClick={() => { setPcMode('max_speed'); setGpuCache(-1); }}
              >
                Max speed
              </button>
              <button
                type="button"
                class={`seg-btn ${pcMode === 'multitask' ? 'active' : ''}`}
                aria-pressed={pcMode === 'multitask'}
                onClick={() => { setPcMode('multitask'); setGpuCache(1536); }}
              >
                Multitask
              </button>
            </div>
          </div>

          <section class="spec-card" aria-label="Speculative drafting">
            <div class="spec-hd">
              <span class="ins-lbl">Speculative drafting</span>
              <span class={`chip ${hasAttachedDraft || specMode === 'mtp' ? 'chip-accent' : ''}`}>
                {specModeLabel}
              </span>
            </div>
            <div class="spec-name">
              <span title={spec?.active_path || ''}>
                {spec?.active_name || 'No external draft attached'}
              </span>
              {draftPct !== null ? <small class="num">{draftPct}% accepted</small> : null}
            </div>
            <div class="spec-acts">
              <button type="button" class="btn-sec-sm" onClick={onOpenDrafts}>
                <IconSpark size={13} />
                <span>Pick draft model…</span>
              </button>
              {hasAttachedDraft ? (
                <button
                  type="button"
                  class="btn-danger-xs"
                  disabled={attachingDraft}
                  onClick={() => onDetachDraft(saveDef)}
                >
                  {attachingDraft ? 'Detaching…' : 'Detach'}
                </button>
              ) : null}
            </div>
            <label class="chk-inline">
              <input
                type="checkbox"
                checked={copyAhead}
                onChange={(e) => setCopyAhead((e.target as HTMLInputElement).checked)}
              />
              <span>AutoCopy prompt-span drafting</span>
            </label>
            {spec && (spec.mtp_active || spec.mtp_enabled) ? (
              <label class="chk-inline">
                <input
                  type="checkbox"
                  checked={mtpOn}
                  onChange={(e) => setMtpOn((e.target as HTMLInputElement).checked)}
                />
                <span>Built-in multi-token prediction (MTP)</span>
              </label>
            ) : null}
            <div class="ins-sec">
              <span class="stat-k">Lookahead tokens</span>
              <div class="seg-4">
                {([2, 4, 6, 8] as const).map((n) => (
                  <button
                    type="button"
                    key={n}
                    class={`seg-btn num ${draftTokens === n ? 'active' : ''}`}
                    aria-pressed={draftTokens === n}
                    onClick={() => setDraftTokens(n)}
                  >
                    {n}
                  </button>
                ))}
              </div>
            </div>
          </section>

          <div class="ins-sec">
            <label class="ins-lbl" for="ins-sys">System instructions</label>
            <textarea
              id="ins-sys"
              rows={3}
              value={system}
              onInput={(e) => setSystem((e.target as HTMLTextAreaElement).value)}
              placeholder="Optional instructions for every reply…"
            />
          </div>

          <details class="ins-adv">
            <summary>Advanced sampling &amp; hardware</summary>
            <div class="adv-grid">
              <label>
                Temperature
                <input type="number" step="0.05" min="0" max="2" value={temp} onInput={(e) => setTemp(Number((e.target as HTMLInputElement).value))} />
              </label>
              <label>
                Top-P
                <input type="number" step="0.05" min="0.05" max="1" value={topP} onInput={(e) => setTopP(Number((e.target as HTMLInputElement).value))} />
              </label>
              <label>
                Top-K
                <input type="number" step="1" min="0" max="1000" value={topK} onInput={(e) => setTopK(Number((e.target as HTMLInputElement).value))} />
              </label>
              <label>
                Presence
                <input type="number" step="0.05" min="-2" max="2" value={presPen} onInput={(e) => setPresPen(Number((e.target as HTMLInputElement).value))} />
              </label>
              <label>
                Max tokens
                <input type="number" step="1" min="64" max="65536" value={maxTok} onInput={(e) => setMaxTok(Number((e.target as HTMLInputElement).value))} />
              </label>
              <label>
                Think budget
                <input type="number" step="1" min="-1" max="65536" value={thinkBud} onInput={(e) => setThinkBud(Number((e.target as HTMLInputElement).value))} />
              </label>
              <label>
                Expert cache MB
                <input type="number" step="1" min="-1" max="65536" value={gpuCache} onInput={(e) => setGpuCache(Number((e.target as HTMLInputElement).value))} />
              </label>
              <label>
                CPU threads
                <input type="number" step="1" min="0" max="256" value={threads} onInput={(e) => setThreads(Number((e.target as HTMLInputElement).value))} />
              </label>
            </div>
            <label class="chk-inline">
              <input type="checkbox" checked={applyHw} onChange={(e) => setApplyHw((e.target as HTMLInputElement).checked)} />
              <span>Reload model immediately if hardware changed</span>
            </label>
          </details>
        </form>
      </div>

      <div class="ins-foot">
        <label class="chk-inline">
          <input type="checkbox" checked={saveDef} onChange={(e) => setSaveDef((e.target as HTMLInputElement).checked)} />
          <span>Save as default in vkllm.ini</span>
        </label>
        <button type="submit" form="ins-settings-form" class="btn-primary ins-submit" disabled={saving}>
          {saving ? 'Applying…' : 'Apply settings'}
        </button>
      </div>
    </aside>
  );
}
