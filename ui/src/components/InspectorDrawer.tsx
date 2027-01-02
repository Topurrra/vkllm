import { useEffect, useState } from 'preact/hooks';
import type { AdapterItem, HardwareInfo, SettingsState, TurnTimings, VectorItem } from '../types';
import { IconClose, IconSpark } from '../icons';

interface InspectorDrawerProps {
  open: boolean;
  onClose: () => void;
  settings: SettingsState | null;
  hardware?: HardwareInfo;
  adapters: AdapterItem[];
  vectors: VectorItem[];
  lastTimings: TurnTimings | null;
  saving: boolean;
  attachingDraft: boolean;
  onApplySettings: (payload: Record<string, unknown>) => void;
  onOpenDrafts: () => void;
  onOpenLab: () => void;
  onDetachDraft: (saveDefault: boolean) => void;
}

export function InspectorDrawer({
  open,
  onClose,
  settings,
  hardware,
  adapters,
  vectors,
  lastTimings,
  saving,
  attachingDraft,
  onApplySettings,
  onOpenDrafts,
  onOpenLab,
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
  const [cvecPath, setCvecPath] = useState('');
  const [cvecScale, setCvecScale] = useState(1.0);
  const [cvecMode, setCvecMode] = useState<'project' | 'add'>('project');
  const [loraPath, setLoraPath] = useState('');
  const [loraScale, setLoraScale] = useState(1.0);

  useEffect(() => {
    if (!settings) return;
    setStyle(settings.style);
    setThinking(settings.thinking);
    setLength(settings.length);
    setPcMode(settings.pc_mode);
    setSystem(settings.system || '');
    setCvecPath(settings.control_vector || '');
    setCvecScale(settings.control_vector_scale ?? 1.0);
    setCvecMode(settings.control_vector_mode || 'project');
    setLoraPath(settings.lora || '');
    if (settings.lora_adapters && settings.lora_adapters.length > 0) {
      setLoraScale(settings.lora_adapters[0].scale);
    }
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

          {/* Wave ML4: Live Activation Steering & Runtime LoRA Sliders */}
          <section class="spec-card" aria-label="Live steering and LoRA">
            <div class="spec-hd">
              <span class="ins-lbl">Live steering &amp; LoRA</span>
              <button type="button" class="btn-sec-xs" onClick={onOpenLab}>
                Open Lab…
              </button>
            </div>

            <div class="steer-group">
              <div class="steer-hd">
                <label class="stat-k" for="ins-cvec">Control vector</label>
                {settings?.control_vector_active_layers ? (
                  <span class="chip chip-accent num">{settings.control_vector_active_layers}L active</span>
                ) : null}
              </div>
              <div class="steer-row">
                <input
                  id="ins-cvec"
                  type="text"
                  list="ins-cvec-list"
                  value={cvecPath}
                  onInput={(e) => setCvecPath((e.target as HTMLInputElement).value)}
                  placeholder="Path to .cvec.gguf"
                />
                <datalist id="ins-cvec-list">
                  {vectors.map((v) => (
                    <option key={v.path} value={v.path}>{v.name}</option>
                  ))}
                </datalist>
                <button
                  type="button"
                  class="btn-sec-xs"
                  onClick={() =>
                    onApplySettings({
                      control_vector: cvecPath.trim() || 'none',
                      control_vector_scale: cvecScale,
                      control_vector_mode: cvecMode,
                    })
                  }
                >
                  Apply
                </button>
                {settings?.control_vector ? (
                  <button
                    type="button"
                    class="btn-danger-xs"
                    onClick={() => {
                      setCvecPath('');
                      onApplySettings({ control_vector: 'none' });
                    }}
                  >
                    Off
                  </button>
                ) : null}
              </div>
              <div class="steer-slider">
                <label class="stat-k num" for="ins-cvec-scale">Scale {cvecScale.toFixed(2)}</label>
                <input
                  id="ins-cvec-scale"
                  type="range"
                  min="-2.5"
                  max="2.5"
                  step="0.05"
                  value={cvecScale}
                  onInput={(e) => setCvecScale(Number((e.target as HTMLInputElement).value))}
                  onChange={(e) => {
                    const v = Number((e.target as HTMLInputElement).value);
                    setCvecScale(v);
                    if (settings?.control_vector) onApplySettings({ control_vector_scale: v, control_vector_mode: cvecMode });
                  }}
                />
              </div>
              <div class="seg-2">
                <button
                  type="button"
                  class={`seg-btn ${cvecMode === 'project' ? 'active' : ''}`}
                  aria-pressed={cvecMode === 'project'}
                  onClick={() => {
                    setCvecMode('project');
                    if (settings?.control_vector) onApplySettings({ control_vector_mode: 'project' });
                  }}
                >
                  Project out
                </button>
                <button
                  type="button"
                  class={`seg-btn ${cvecMode === 'add' ? 'active' : ''}`}
                  aria-pressed={cvecMode === 'add'}
                  onClick={() => {
                    setCvecMode('add');
                    if (settings?.control_vector) onApplySettings({ control_vector_mode: 'add' });
                  }}
                >
                  Add
                </button>
              </div>
            </div>

            <div class="steer-group">
              <div class="steer-hd">
                <label class="stat-k" for="ins-lora">Runtime LoRA</label>
                {settings?.lora_adapters && settings.lora_adapters.length > 0 ? (
                  <span class="chip chip-accent num">
                    {settings.lora_adapters[0].modules} mod · r={settings.lora_adapters[0].rank}
                  </span>
                ) : null}
              </div>
              <div class="steer-row">
                <input
                  id="ins-lora"
                  type="text"
                  list="ins-lora-list"
                  value={loraPath}
                  onInput={(e) => setLoraPath((e.target as HTMLInputElement).value)}
                  placeholder="PEFT dir or .safetensors"
                />
                <datalist id="ins-lora-list">
                  {adapters.map((a) => (
                    <option key={a.path} value={a.path}>{a.name}</option>
                  ))}
                </datalist>
                <button
                  type="button"
                  class="btn-sec-xs"
                  onClick={() => onApplySettings({ lora: loraPath.trim() || 'none' })}
                >
                  Attach
                </button>
                {settings?.lora ? (
                  <button
                    type="button"
                    class="btn-danger-xs"
                    onClick={() => {
                      setLoraPath('');
                      onApplySettings({ lora: 'none' });
                    }}
                  >
                    Off
                  </button>
                ) : null}
              </div>
              {settings?.lora_adapters && settings.lora_adapters.length > 0 ? (
                <div class="steer-slider">
                  <label class="stat-k num" for="ins-lora-scale">Adapter scale {loraScale.toFixed(2)}</label>
                  <input
                    id="ins-lora-scale"
                    type="range"
                    min="-1.0"
                    max="2.0"
                    step="0.05"
                    value={loraScale}
                    onInput={(e) => setLoraScale(Number((e.target as HTMLInputElement).value))}
                    onChange={(e) => {
                      const v = Number((e.target as HTMLInputElement).value);
                      setLoraScale(v);
                      onApplySettings({ lora_scales: [v] });
                    }}
                  />
                </div>
              ) : null}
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
