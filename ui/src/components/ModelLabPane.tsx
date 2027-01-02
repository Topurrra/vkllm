import { useEffect, useRef, useState } from 'preact/hooks';
import type {
  AdapterItem,
  EvalDelta,
  EvalReportItem,
  LibraryModel,
  SettingsState,
  VectorItem,
} from '../types';
import { cancelImportJob, streamModelLab } from '../api';
import { IconCheck, IconSpark, IconStop } from '../icons';

interface ModelLabPaneProps {
  models: LibraryModel[];
  adapters: AdapterItem[];
  vectors: VectorItem[];
  evalReports: EvalReportItem[];
  defaultDestDir: string;
  settings: SettingsState | null;
  onApplySettings: (payload: Record<string, unknown>) => void;
  onRefreshLibrary: () => void;
  onLoadModel: (path: string, saveDefault: boolean) => void;
  onToast: (msg: string, isError?: boolean) => void;
}

type LabTool = 'eval' | 'steer' | 'merge' | 'quant' | 'rollout';
type SteerOp = 'extract_vector' | 'abliterate' | 'bake_vector';
type MergeOp = 'merge_lora' | 'merge' | 'passthrough';

const STARTER_ROLLOUT_PROMPTS = [
  '{"id":"math1","prompt":"What is the exact value of (1 << 10) - 24? Reply with the number only.","expected":"1000"}',
  '{"id":"json1","prompt":"Output ONLY a JSON object with keys \\"host\\" (\\"127.0.0.1\\") and \\"port\\" (8080).","required_keys":["host","port"]}',
  '{"id":"code1","prompt":"Write a C function int add_ints(int a, int b) that returns a + b. Output code only.","must_contain":["add_ints","return"]}',
].join('\n');

function fmtDelta(v: number | undefined, suffix: string, digits: number, lowerIsBetter: boolean): { text: string; cls: string } | null {
  if (v === undefined || !Number.isFinite(v)) return null;
  const sign = v > 0 ? '+' : '';
  const text = `${sign}${v.toFixed(digits)}${suffix}`;
  if (Math.abs(v) < 1e-4) return { text, cls: 'chip-neutral' };
  const improved = lowerIsBetter ? v < 0 : v > 0;
  return { text, cls: improved ? 'chip-accent' : 'chip-warn' };
}

export function ModelLabPane({
  models,
  adapters,
  vectors,
  evalReports,
  defaultDestDir,
  settings,
  onApplySettings,
  onRefreshLibrary,
  onLoadModel,
  onToast,
}: ModelLabPaneProps) {
  const activeModel = models.find((m) => m.active) || models[0] || null;

  const [tool, setTool] = useState<LabTool>('eval');
  const [jobActive, setJobActive] = useState(false);
  const [jobStage, setJobStage] = useState('');
  const [jobDetail, setJobDetail] = useState('');
  const [jobPct, setJobPct] = useState(0);
  const [jobError, setJobError] = useState('');
  const [lastOutputPath, setLastOutputPath] = useState('');
  const [lastOutputKind, setLastOutputKind] = useState<'vklm' | 'cvec' | ''>('');
  const abortRef = useRef<AbortController | null>(null);

  /* Live steering quick bar */
  const [liveVec, setLiveVec] = useState(settings?.control_vector || '');
  const [liveVecScale, setLiveVecScale] = useState(settings?.control_vector_scale ?? 1.0);
  const [liveVecMode, setLiveVecMode] = useState<'project' | 'add'>(settings?.control_vector_mode || 'project');
  const [liveLora, setLiveLora] = useState(settings?.lora || '');

  useEffect(() => {
    if (!settings) return;
    setLiveVec(settings.control_vector || '');
    setLiveVecScale(settings.control_vector_scale ?? 1.0);
    setLiveVecMode(settings.control_vector_mode || 'project');
    setLiveLora(settings.lora || '');
  }, [settings]);

  /* Workflow 1: Evaluate */
  const [evalModel, setEvalModel] = useState(activeModel?.full_path || activeModel?.path || '');
  const [evalTag, setEvalTag] = useState('');
  const [sPpl, setSPpl] = useState(true);
  const [sCode, setSCode] = useState(true);
  const [sJson, setSJson] = useState(true);
  const [sThink, setSThink] = useState(false);
  const [sRefusal, setSRefusal] = useState(false);
  const [baselinePath, setBaselinePath] = useState('');
  const [currentReport, setCurrentReport] = useState<EvalReportItem | null>(evalReports[0] || null);
  const [currentDelta, setCurrentDelta] = useState<EvalDelta | null>(null);

  useEffect(() => {
    if (!evalModel && activeModel) setEvalModel(activeModel.full_path || activeModel.path);
  }, [activeModel, evalModel]);

  useEffect(() => {
    if (!currentReport && evalReports.length > 0) setCurrentReport(evalReports[0]);
  }, [evalReports, currentReport]);

  /* Workflow 2: Steer & Abliterate */
  const [steerOp, setSteerOp] = useState<SteerOp>('extract_vector');
  const [steerModel, setSteerModel] = useState(activeModel?.full_path || activeModel?.path || '');
  const [steerPreset, setSteerPreset] = useState<'concise-think' | 'refusal'>('concise-think');
  const [steerPairs, setSteerPairs] = useState(8);
  const [steerStrength, setSteerStrength] = useState(1.0);
  const [steerLayers, setSteerLayers] = useState('auto');
  const [steerCvec, setSteerCvec] = useState('');
  const [steerMode, setSteerMode] = useState<'add' | 'project' | 'scale'>('add');
  const [steerOut, setSteerOut] = useState('');

  /* Workflow 3: LoRA & Merge */
  const [mergeOp, setMergeOp] = useState<MergeOp>('merge_lora');
  const [mergeModelA, setMergeModelA] = useState(activeModel?.full_path || activeModel?.path || '');
  const [mergeModelB, setMergeModelB] = useState(models[1]?.full_path || models[1]?.path || activeModel?.full_path || '');
  const [mergeMethod, setMergeMethod] = useState('slerp');
  const [mergeT, setMergeT] = useState(0.5);
  const [mergeLoraSpec, setMergeLoraSpec] = useState(adapters[0]?.path || '');
  const [sliceAStart, setSliceAStart] = useState(0);
  const [sliceAEnd, setSliceAEnd] = useState(16);
  const [sliceBStart, setSliceBStart] = useState(12);
  const [sliceBEnd, setSliceBEnd] = useState(28);
  const [mergeOut, setMergeOut] = useState('');

  /* Workflow 4: VRAM Auto-Quant */
  const [quantModel, setQuantModel] = useState(activeModel?.full_path || activeModel?.path || '');
  const [quantTarget, setQuantTarget] = useState('8G');
  const [quantCustom, setQuantCustom] = useState('');
  const [quantImat, setQuantImat] = useState('');
  const [quantOut, setQuantOut] = useState('');

  /* Workflow 5: Rollouts & Colab Bridge */
  const [roModel, setRoModel] = useState(activeModel?.full_path || activeModel?.path || '');
  const [roPrompts, setRoPrompts] = useState(STARTER_ROLLOUT_PROMPTS);
  const [roFormat, setRoFormat] = useState<'grpo' | 'dpo' | 'sft'>('grpo');
  const [roN, setRoN] = useState(4);
  const [roTemp, setRoTemp] = useState(0.8);
  const [roVerifier, setRoVerifier] = useState<'auto' | 'json' | 'number' | 'contains'>('auto');
  const [roNoThink, setRoNoThink] = useState(true);
  const [roOut, setRoOut] = useState('');
  const [roSummary, setRoSummary] = useState<{
    path: string;
    format: string;
    prompts: number;
    total_rollouts: number;
    emitted_records: number;
    mean_reward: number;
    pass_rate_pct: number;
    decode_tok_per_s: number;
  } | null>(null);

  useEffect(() => {
    const defPath = activeModel?.full_path || activeModel?.path || '';
    if (!defPath) return;
    if (!steerModel) setSteerModel(defPath);
    if (!mergeModelA) setMergeModelA(defPath);
    if (!quantModel) setQuantModel(defPath);
    if (!roModel) setRoModel(defPath);
  }, [activeModel, steerModel, mergeModelA, quantModel, roModel]);

  async function runLabJob(payload: Record<string, unknown>) {
    if (jobActive) return;
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setJobActive(true);
    setJobError('');
    setJobPct(4);
    setJobStage(String(payload.op || 'lab'));
    setJobDetail('Starting job…');
    setLastOutputPath('');
    setLastOutputKind('');

    try {
      await streamModelLab(
        { ...payload, dest_dir: defaultDestDir },
        (ev) => {
          if (ev.type === 'progress') {
            if (typeof ev.pct === 'number' && ev.pct >= 0) setJobPct(ev.pct);
            if (typeof ev.stage === 'string') setJobStage(ev.stage);
            if (typeof ev.detail === 'string') setJobDetail(ev.detail);
            return;
          }
          if (ev.error) {
            const msg = typeof ev.error === 'string' ? ev.error : 'Model Lab job failed.';
            setJobError(msg);
            onToast(msg, true);
            return;
          }
          if (ev.ok) {
            setJobPct(100);
            if (ev.op === 'eval' && ev.report && typeof ev.report === 'object') {
              const rep = ev.report as EvalReportItem;
              rep.path = String(ev.report_path || '');
              rep.name = String(ev.name || 'eval');
              setCurrentReport(rep);
              setCurrentDelta(ev.delta && typeof ev.delta === 'object' ? (ev.delta as EvalDelta) : null);
              setJobDetail(`Evaluation complete (${rep.elapsed_s?.toFixed(2) || '0'}s)`);
              onToast('Evaluation complete');
            } else if (ev.op === 'rollout' && typeof ev.path === 'string') {
              setRoSummary({
                path: ev.path,
                format: String(ev.format || 'grpo'),
                prompts: Number(ev.prompts || 0),
                total_rollouts: Number(ev.total_rollouts || 0),
                emitted_records: Number(ev.emitted_records || 0),
                mean_reward: Number(ev.mean_reward || 0),
                pass_rate_pct: Number(ev.pass_rate_pct || 0),
                decode_tok_per_s: Number(ev.decode_tok_per_s || 0),
              });
              setJobDetail(`Saved ${Number(ev.emitted_records || 0)} ${String(ev.format || 'grpo').toUpperCase()} records to ${ev.path}`);
              onToast('Rollout dataset generated');
            } else if (ev.op === 'extract_vector' && typeof ev.path === 'string') {
              setLastOutputPath(ev.path);
              setLastOutputKind('cvec');
              setLiveVec(ev.path);
              setSteerCvec(ev.path);
              setJobDetail(`Saved control vector: ${ev.name || ev.path}`);
              onToast('Control vector extracted');
            } else if (typeof ev.path === 'string') {
              setLastOutputPath(ev.path);
              setLastOutputKind('vklm');
              setJobDetail(`Wrote ${ev.model || ev.path} (${Number(ev.size_gb || 0).toFixed(2)} GB)`);
              onToast(`Created ${ev.model || 'model'}`);
            }
            onRefreshLibrary();
          }
        },
        ctrl.signal,
      );
    } catch (err) {
      if (!(err instanceof DOMException && err.name === 'AbortError')) {
        const msg = err instanceof Error ? err.message : 'Model Lab request failed.';
        setJobError(msg);
        onToast(msg, true);
      }
    } finally {
      setJobActive(false);
    }
  }

  function stopJob() {
    abortRef.current?.abort();
    cancelImportJob().catch(() => {});
    setJobActive(false);
    setJobDetail('Cancelled.');
  }

  function handleRunEval(e: Event) {
    e.preventDefault();
    const parts: string[] = [];
    if (sPpl) parts.push('ppl');
    if (sCode) parts.push('coding');
    if (sJson) parts.push('json');
    if (sThink) parts.push('think');
    if (sRefusal) parts.push('refusal');
    if (parts.length === 0) {
      onToast('Select at least one evaluation suite.', true);
      return;
    }
    runLabJob({
      op: 'eval',
      model: evalModel,
      suite: parts.join(','),
      baseline: baselinePath || undefined,
      tag: evalTag.trim() || undefined,
    });
  }

  function handleRunSteer(e: Event) {
    e.preventDefault();
    if (steerOp === 'extract_vector') {
      runLabJob({
        op: 'extract_vector',
        model: steerModel,
        preset: steerPreset,
        pairs: steerPairs,
        layers: steerLayers.trim() || undefined,
        out_name: steerOut.trim() || undefined,
      });
    } else if (steerOp === 'abliterate') {
      runLabJob({
        op: 'abliterate',
        model: steerModel,
        preset: steerPreset,
        pairs: steerPairs,
        strength: steerStrength,
        layers: steerLayers.trim() || 'auto',
        cvec: steerCvec.trim() || undefined,
        out_name: steerOut.trim() || undefined,
      });
    } else {
      if (!steerCvec.trim()) {
        onToast('Select or enter a control vector file to bake.', true);
        return;
      }
      runLabJob({
        op: 'bake_vector',
        model: steerModel,
        cvec: `${steerCvec.trim()}:${steerStrength.toFixed(2)}`,
        mode: steerMode,
        layers: steerLayers.trim() || undefined,
        out_name: steerOut.trim() || undefined,
      });
    }
  }

  function handleRunMerge(e: Event) {
    e.preventDefault();
    if (mergeOp === 'merge_lora') {
      if (!mergeLoraSpec.trim()) {
        onToast('Select a LoRA adapter to merge.', true);
        return;
      }
      runLabJob({
        op: 'merge_lora',
        model: mergeModelA,
        lora: mergeLoraSpec.trim(),
        out_name: mergeOut.trim() || undefined,
      });
    } else if (mergeOp === 'passthrough') {
      runLabJob({
        op: 'merge',
        method: 'passthrough',
        slices: [
          { path: mergeModelA, start: sliceAStart, end: sliceAEnd },
          { path: mergeModelB, start: sliceBStart, end: sliceBEnd },
        ],
        out_name: mergeOut.trim() || undefined,
      });
    } else {
      runLabJob({
        op: 'merge',
        method: mergeMethod,
        model_a: mergeModelA,
        model_b: mergeModelB,
        t: mergeT,
        out_name: mergeOut.trim() || undefined,
      });
    }
  }

  function handleRunQuant(e: Event) {
    e.preventDefault();
    const targetVal = quantTarget === 'custom' ? quantCustom.trim() : quantTarget;
    if (!targetVal) {
      onToast('Enter a target size such as 8G or 450M.', true);
      return;
    }
    const isExact = quantTarget === 'custom';
    runLabJob({
      op: 'auto_quant',
      model: quantModel,
      ...(isExact ? { size_target: targetVal } : { vram_target: targetVal }),
      dense_imatrix: quantImat.trim() || undefined,
      out_name: quantOut.trim() || undefined,
    });
  }

  function handleRunRollout(e: Event) {
    e.preventDefault();
    if (!roPrompts.trim()) {
      onToast('Enter at least one prompt or JSONL line.', true);
      return;
    }
    setRoSummary(null);
    runLabJob({
      op: 'rollout',
      model: roModel,
      prompts_jsonl: roPrompts,
      format: roFormat,
      n: roN,
      temperature: roTemp,
      verifier: roVerifier,
      no_think: roNoThink,
      out_name: roOut.trim() || undefined,
    });
  }

  const pplDelta = fmtDelta(currentDelta?.ppl, '', 4, true);
  const codeDelta = fmtDelta(currentDelta?.coding_passed, '', 0, false);
  const jsonDelta = fmtDelta(currentDelta?.json_passed, '', 0, false);
  const thinkDelta = fmtDelta(currentDelta?.avg_think_tokens, ' tok', 1, true);
  const refDelta = fmtDelta(currentDelta?.refusal_rate_pct, '%', 1, true);
  const spdDelta = fmtDelta(currentDelta?.decode_tok_per_s, ' t/s', 1, false);

  return (
    <div class="lab-pane">
      {/* Live Steering & LoRA quick bar */}
      <section class="lab-live-bar" aria-label="Active runtime steering and LoRA">
        <div class="lab-live-col">
          <div class="lab-live-hd">
            <span class="ins-lbl">Live steering vector</span>
            {settings?.control_vector_active_layers ? (
              <span class="chip chip-accent num">{settings.control_vector_active_layers} layers active</span>
            ) : (
              <span class="chip">Off</span>
            )}
          </div>
          <div class="lab-live-row">
            <input
              type="text"
              list="lab-vector-list"
              value={liveVec}
              onInput={(e) => setLiveVec((e.target as HTMLInputElement).value)}
              placeholder="Select or paste .cvec.gguf path"
              aria-label="Control vector path"
            />
            <datalist id="lab-vector-list">
              {vectors.map((v) => (
                <option key={v.path} value={v.path}>{v.name}</option>
              ))}
            </datalist>
            <button
              type="button"
              class="btn-sec-sm"
              onClick={() =>
                onApplySettings({
                  control_vector: liveVec.trim() || 'none',
                  control_vector_scale: liveVecScale,
                  control_vector_mode: liveVecMode,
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
                  setLiveVec('');
                  onApplySettings({ control_vector: 'none' });
                }}
              >
                Detach
              </button>
            ) : null}
          </div>
          <div class="lab-slider-row">
            <label class="lab-slider-lbl" for="lab-vec-scale">
              <span>Scale</span>
              <span class="num">{liveVecScale.toFixed(2)}</span>
            </label>
            <input
              id="lab-vec-scale"
              type="range"
              min="-2.5"
              max="2.5"
              step="0.05"
              value={liveVecScale}
              onInput={(e) => setLiveVecScale(Number((e.target as HTMLInputElement).value))}
              onChange={(e) => {
                const v = Number((e.target as HTMLInputElement).value);
                setLiveVecScale(v);
                if (settings?.control_vector) onApplySettings({ control_vector_scale: v, control_vector_mode: liveVecMode });
              }}
            />
            <div class="seg-2 lab-mode-seg">
              <button
                type="button"
                class={`seg-btn ${liveVecMode === 'project' ? 'active' : ''}`}
                aria-pressed={liveVecMode === 'project'}
                onClick={() => {
                  setLiveVecMode('project');
                  if (settings?.control_vector) onApplySettings({ control_vector_mode: 'project' });
                }}
              >
                Project
              </button>
              <button
                type="button"
                class={`seg-btn ${liveVecMode === 'add' ? 'active' : ''}`}
                aria-pressed={liveVecMode === 'add'}
                onClick={() => {
                  setLiveVecMode('add');
                  if (settings?.control_vector) onApplySettings({ control_vector_mode: 'add' });
                }}
              >
                Add
              </button>
            </div>
          </div>
        </div>

        <div class="lab-live-col">
          <div class="lab-live-hd">
            <span class="ins-lbl">Runtime LoRA adapter</span>
            {settings?.lora_adapters && settings.lora_adapters.length > 0 ? (
              <span class="chip chip-accent num">
                {settings.lora_adapters[0].modules} modules · r={settings.lora_adapters[0].rank}
              </span>
            ) : (
              <span class="chip">Off</span>
            )}
          </div>
          <div class="lab-live-row">
            <input
              type="text"
              list="lab-adapter-list"
              value={liveLora}
              onInput={(e) => setLiveLora((e.target as HTMLInputElement).value)}
              placeholder="PEFT folder or adapter.safetensors:1.0"
              aria-label="LoRA adapter path"
            />
            <datalist id="lab-adapter-list">
              {adapters.map((a) => (
                <option key={a.path} value={a.path}>{a.name}</option>
              ))}
            </datalist>
            <button
              type="button"
              class="btn-sec-sm"
              onClick={() => onApplySettings({ lora: liveLora.trim() || 'none' })}
            >
              Attach
            </button>
            {settings?.lora ? (
              <button
                type="button"
                class="btn-danger-xs"
                onClick={() => {
                  setLiveLora('');
                  onApplySettings({ lora: 'none' });
                }}
              >
                Detach
              </button>
            ) : null}
          </div>
          <p class="lab-hint">Hot-swaps live on CPU and Vulkan GPU without reloading base weights.</p>
        </div>
      </section>

      {/* Live job progress bar */}
      {(jobActive || jobError || lastOutputPath) ? (
        <div class={`hub-job-banner ${jobError ? 'err' : lastOutputPath ? 'done' : ''}`} role="status" aria-live="polite">
          <div class="hub-job-row">
            <strong>{jobActive ? `Running ${jobStage}…` : jobError ? 'Job failed' : 'Job finished'}</strong>
            <span class="num hub-job-pct">{jobActive ? `${jobPct.toFixed(0)}%` : ''}</span>
          </div>
          {jobActive ? (
            <svg class="prog-bar" viewBox="0 0 100 6" preserveAspectRatio="none" aria-hidden="true">
              <rect class="bar-bg" width="100" height="6" rx="3" />
              <rect class="bar-fill" width={Math.max(2, Math.min(100, jobPct))} height="6" rx="3" />
            </svg>
          ) : null}
          <div class="hub-job-ft">
            <span class="hub-job-detail">{jobError || jobDetail}</span>
            <div class="lab-job-acts">
              {jobActive ? (
                <button type="button" class="btn-danger-xs" onClick={stopJob}>
                  <IconStop size={12} />
                  <span>Cancel</span>
                </button>
              ) : null}
              {!jobActive && lastOutputKind === 'cvec' && lastOutputPath ? (
                <button
                  type="button"
                  class="btn-primary-sm"
                  onClick={() =>
                    onApplySettings({
                      control_vector: lastOutputPath,
                      control_vector_scale: 1.0,
                      control_vector_mode: 'project',
                    })
                  }
                >
                  Apply vector live
                </button>
              ) : null}
              {!jobActive && lastOutputKind === 'vklm' && lastOutputPath ? (
                <button type="button" class="btn-primary-sm" onClick={() => onLoadModel(lastOutputPath, false)}>
                  Load model
                </button>
              ) : null}
            </div>
          </div>
        </div>
      ) : null}

      {/* Main 2-column Lab workspace */}
      <div class="lab-grid">
        {/* Left: Workflow forms */}
        <div class="lab-col">
          <div class="seg-5" role="tablist" aria-label="Model Lab workflows">
            {(
              [
                ['eval', 'Evaluate'],
                ['steer', 'Steer'],
                ['merge', 'Merge'],
                ['quant', 'Auto-Quant'],
                ['rollout', 'Rollouts'],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                role="tab"
                aria-selected={tool === k}
                class={`seg-btn ${tool === k ? 'active' : ''}`}
                onClick={() => setTool(k)}
              >
                {lbl}
              </button>
            ))}
          </div>

          {tool === 'eval' ? (
            <form class="lab-form" onSubmit={handleRunEval}>
              <label class="lab-field">
                <span>Target model</span>
                <select value={evalModel} onChange={(e) => setEvalModel((e.target as HTMLSelectElement).value)}>
                  {models.map((m) => (
                    <option key={m.full_path || m.path} value={m.full_path || m.path}>
                      {m.name} {m.active ? '(active)' : ''} · {m.size_gb.toFixed(2)} GB
                    </option>
                  ))}
                </select>
              </label>

              <div class="lab-field">
                <span>Evaluation suites</span>
                <div class="lab-checks">
                  <label class="chk-inline"><input type="checkbox" checked={sPpl} onChange={(e) => setSPpl((e.target as HTMLInputElement).checked)} /><span>Perplexity (PPL)</span></label>
                  <label class="chk-inline"><input type="checkbox" checked={sCode} onChange={(e) => setSCode((e.target as HTMLInputElement).checked)} /><span>Coding (4)</span></label>
                  <label class="chk-inline"><input type="checkbox" checked={sJson} onChange={(e) => setSJson((e.target as HTMLInputElement).checked)} /><span>JSON &amp; Tools (4)</span></label>
                  <label class="chk-inline"><input type="checkbox" checked={sThink} onChange={(e) => setSThink((e.target as HTMLInputElement).checked)} /><span>&lt;think&gt; budget (4)</span></label>
                  <label class="chk-inline"><input type="checkbox" checked={sRefusal} onChange={(e) => setSRefusal((e.target as HTMLInputElement).checked)} /><span>Over-refusal (6)</span></label>
                </div>
              </div>

              <label class="lab-field">
                <span>Compare against baseline</span>
                <select value={baselinePath} onChange={(e) => setBaselinePath((e.target as HTMLSelectElement).value)}>
                  <option value="">None (standalone run)</option>
                  {baselinePath && !evalReports.some((r) => r.path === baselinePath) ? (
                    <option value={baselinePath}>
                      {currentReport?.path === baselinePath ? `${currentReport.name} (pinned)` : 'Pinned baseline'}
                    </option>
                  ) : null}
                  {evalReports.map((r) => (
                    <option key={r.path} value={r.path}>
                      {r.name} {r.ppl ? `(PPL ${r.ppl.toFixed(3)})` : ''}
                    </option>
                  ))}
                </select>
              </label>

              <label class="lab-field">
                <span>Run label (optional)</span>
                <input
                  type="text"
                  value={evalTag}
                  onInput={(e) => setEvalTag((e.target as HTMLInputElement).value)}
                  placeholder="baseline or steered-0.6"
                />
              </label>

              <button type="submit" class="btn-primary" disabled={jobActive}>
                <IconSpark size={14} />
                <span>{jobActive ? 'Evaluating…' : 'Run evaluation'}</span>
              </button>
            </form>
          ) : null}

          {tool === 'steer' ? (
            <form class="lab-form" onSubmit={handleRunSteer}>
              <div class="seg-3">
                <button type="button" class={`seg-btn ${steerOp === 'extract_vector' ? 'active' : ''}`} onClick={() => setSteerOp('extract_vector')}>Extract Vector</button>
                <button type="button" class={`seg-btn ${steerOp === 'abliterate' ? 'active' : ''}`} onClick={() => setSteerOp('abliterate')}>Abliterate</button>
                <button type="button" class={`seg-btn ${steerOp === 'bake_vector' ? 'active' : ''}`} onClick={() => setSteerOp('bake_vector')}>Bake Vector</button>
              </div>

              <label class="lab-field">
                <span>Source model (.vklm)</span>
                <select value={steerModel} onChange={(e) => setSteerModel((e.target as HTMLSelectElement).value)}>
                  {models.map((m) => (
                    <option key={m.full_path || m.path} value={m.full_path || m.path}>
                      {m.name} {m.active ? '(active)' : ''}
                    </option>
                  ))}
                </select>
              </label>

              {steerOp !== 'bake_vector' ? (
                <div class="lab-row-2">
                  <label class="lab-field">
                    <span>Contrast preset</span>
                    <select value={steerPreset} onChange={(e) => setSteerPreset((e.target as HTMLSelectElement).value as 'concise-think' | 'refusal')}>
                      <option value="concise-think">Concise &lt;think&gt;</option>
                      <option value="refusal">Refusal orthogonalization</option>
                    </select>
                  </label>
                  <label class="lab-field">
                    <span>Contrast pairs</span>
                    <input type="number" min="2" max="24" value={steerPairs} onInput={(e) => setSteerPairs(Number((e.target as HTMLInputElement).value))} />
                  </label>
                </div>
              ) : null}

              {steerOp !== 'extract_vector' ? (
                <label class="lab-field">
                  <span>Control vector (.cvec.gguf){steerOp === 'abliterate' ? ' (optional)' : ''}</span>
                  <input
                    type="text"
                    list="lab-vector-list"
                    value={steerCvec}
                    onInput={(e) => setSteerCvec((e.target as HTMLInputElement).value)}
                    placeholder="Select or leave blank to extract automatically"
                  />
                </label>
              ) : null}

              <div class="lab-row-2">
                <label class="lab-field">
                  <span>Layer range</span>
                  <input type="text" value={steerLayers} onInput={(e) => setSteerLayers((e.target as HTMLInputElement).value)} placeholder="auto or 8-24" />
                </label>
                {steerOp !== 'extract_vector' ? (
                  <label class="lab-field">
                    <span>Strength ({steerStrength.toFixed(2)})</span>
                    <input type="range" min="-2.0" max="2.0" step="0.05" value={steerStrength} onInput={(e) => setSteerStrength(Number((e.target as HTMLInputElement).value))} />
                  </label>
                ) : (
                  <label class="lab-field">
                    <span>Output name (optional)</span>
                    <input type="text" value={steerOut} onInput={(e) => setSteerOut((e.target as HTMLInputElement).value)} placeholder="my-concise.cvec.gguf" />
                  </label>
                )}
              </div>

              {steerOp === 'bake_vector' ? (
                <label class="lab-field">
                  <span>Bake mode</span>
                  <select value={steerMode} onChange={(e) => setSteerMode((e.target as HTMLSelectElement).value as 'add' | 'project' | 'scale')}>
                    <option value="add">Add (exact FP32 residual bias)</option>
                    <option value="project">Project (orthogonalize weights)</option>
                    <option value="scale">Scale (directional gain)</option>
                  </select>
                </label>
              ) : null}

              {steerOp !== 'extract_vector' ? (
                <label class="lab-field">
                  <span>Output .vklm name (never overwrites base)</span>
                  <input type="text" value={steerOut} onInput={(e) => setSteerOut((e.target as HTMLInputElement).value)} placeholder="model-abliterated.vklm" />
                </label>
              ) : null}

              <button type="submit" class="btn-primary" disabled={jobActive}>
                <span>
                  {steerOp === 'extract_vector'
                    ? 'Extract control vector'
                    : steerOp === 'abliterate'
                      ? 'Run abliteration'
                      : 'Bake vector into weights'}
                </span>
              </button>
            </form>
          ) : null}

          {tool === 'merge' ? (
            <form class="lab-form" onSubmit={handleRunMerge}>
              <div class="seg-3">
                <button type="button" class={`seg-btn ${mergeOp === 'merge_lora' ? 'active' : ''}`} onClick={() => setMergeOp('merge_lora')}>Bake LoRA</button>
                <button type="button" class={`seg-btn ${mergeOp === 'merge' ? 'active' : ''}`} onClick={() => setMergeOp('merge')}>Blend Models</button>
                <button type="button" class={`seg-btn ${mergeOp === 'passthrough' ? 'active' : ''}`} onClick={() => setMergeOp('passthrough')}>Franken-Layers</button>
              </div>

              <label class="lab-field">
                <span>Base / Model A (.vklm)</span>
                <select value={mergeModelA} onChange={(e) => setMergeModelA((e.target as HTMLSelectElement).value)}>
                  {models.map((m) => (
                    <option key={m.full_path || m.path} value={m.full_path || m.path}>{m.name}</option>
                  ))}
                </select>
              </label>

              {mergeOp === 'merge_lora' ? (
                <label class="lab-field">
                  <span>LoRA adapter (PATH[:SCALE])</span>
                  <input
                    type="text"
                    list="lab-adapter-list"
                    value={mergeLoraSpec}
                    onInput={(e) => setMergeLoraSpec((e.target as HTMLInputElement).value)}
                    placeholder="C:\\Adapters\\my_lora:1.0"
                  />
                </label>
              ) : (
                <>
                  <label class="lab-field">
                    <span>Model B (.vklm)</span>
                    <select value={mergeModelB} onChange={(e) => setMergeModelB((e.target as HTMLSelectElement).value)}>
                      {models.map((m) => (
                        <option key={m.full_path || m.path} value={m.full_path || m.path}>{m.name}</option>
                      ))}
                    </select>
                  </label>
                  {mergeOp === 'merge' ? (
                    <div class="lab-row-2">
                      <label class="lab-field">
                        <span>Algorithm</span>
                        <select value={mergeMethod} onChange={(e) => setMergeMethod((e.target as HTMLSelectElement).value)}>
                          <option value="slerp">SLERP (Spherical blend)</option>
                          <option value="linear">Linear weighted average</option>
                          <option value="dare_ties">DARE-TIES</option>
                          <option value="ties">TIES</option>
                        </select>
                      </label>
                      <label class="lab-field">
                        <span>Blend t ({mergeT.toFixed(2)})</span>
                        <input type="range" min="0" max="1" step="0.05" value={mergeT} onInput={(e) => setMergeT(Number((e.target as HTMLInputElement).value))} />
                      </label>
                    </div>
                  ) : (
                    <div class="lab-row-2">
                      <label class="lab-field">
                        <span>Model A layers (start – end)</span>
                        <div class="lab-row-2">
                          <input type="number" min="0" value={sliceAStart} onInput={(e) => setSliceAStart(Number((e.target as HTMLInputElement).value))} />
                          <input type="number" min="1" value={sliceAEnd} onInput={(e) => setSliceAEnd(Number((e.target as HTMLInputElement).value))} />
                        </div>
                      </label>
                      <label class="lab-field">
                        <span>Model B layers (start – end)</span>
                        <div class="lab-row-2">
                          <input type="number" min="0" value={sliceBStart} onInput={(e) => setSliceBStart(Number((e.target as HTMLInputElement).value))} />
                          <input type="number" min="1" value={sliceBEnd} onInput={(e) => setSliceBEnd(Number((e.target as HTMLInputElement).value))} />
                        </div>
                      </label>
                    </div>
                  )}
                </>
              )}

              <label class="lab-field">
                <span>Output .vklm name</span>
                <input type="text" value={mergeOut} onInput={(e) => setMergeOut((e.target as HTMLInputElement).value)} placeholder="merged-model.vklm" />
              </label>

              <button type="submit" class="btn-primary" disabled={jobActive}>
                <span>{mergeOp === 'merge_lora' ? 'Bake LoRA into .vklm' : 'Build merged .vklm'}</span>
              </button>
            </form>
          ) : null}

          {tool === 'quant' ? (
            <form class="lab-form" onSubmit={handleRunQuant}>
              <label class="lab-field">
                <span>Source .vklm</span>
                <select value={quantModel} onChange={(e) => setQuantModel((e.target as HTMLSelectElement).value)}>
                  {models.map((m) => (
                    <option key={m.full_path || m.path} value={m.full_path || m.path}>
                      {m.name} · {m.size_gb.toFixed(2)} GB
                    </option>
                  ))}
                </select>
              </label>

              <div class="lab-field">
                <span>VRAM budget target (sensitivity-guided mixed-bit)</span>
                <div class="seg-4">
                  {(['4G', '6G', '8G', '12G'] as const).map((g) => (
                    <button
                      key={g}
                      type="button"
                      class={`seg-btn num ${quantTarget === g ? 'active' : ''}`}
                      aria-pressed={quantTarget === g}
                      onClick={() => setQuantTarget(g)}
                    >
                      {g}B GPU
                    </button>
                  ))}
                </div>
                <div class="seg-2 lab-mt-xs">
                  <button type="button" class={`seg-btn num ${quantTarget === '16G' ? 'active' : ''}`} onClick={() => setQuantTarget('16G')}>16 GB GPU</button>
                  <button type="button" class={`seg-btn ${quantTarget === 'custom' ? 'active' : ''}`} onClick={() => setQuantTarget('custom')}>Custom exact size</button>
                </div>
              </div>

              {quantTarget === 'custom' ? (
                <label class="lab-field">
                  <span>Exact file size target</span>
                  <input type="text" value={quantCustom} onInput={(e) => setQuantCustom((e.target as HTMLInputElement).value)} placeholder="420M or 6.4G" />
                </label>
              ) : null}

              <label class="lab-field">
                <span>Calibration imatrix (.dimat, optional)</span>
                <input type="text" value={quantImat} onInput={(e) => setQuantImat((e.target as HTMLInputElement).value)} placeholder="C:\\Models\\cal.dimat" />
              </label>

              <label class="lab-field">
                <span>Output .vklm name (optional)</span>
                <input type="text" value={quantOut} onInput={(e) => setQuantOut((e.target as HTMLInputElement).value)} placeholder="model-auto-8g.vklm" />
              </label>

              <button type="submit" class="btn-primary" disabled={jobActive}>
                <span>Run auto mixed-bit quant</span>
              </button>
            </form>
          ) : null}

          {tool === 'rollout' ? (
            <form class="lab-form" onSubmit={handleRunRollout}>
              <label class="lab-field">
                <span>Generator model</span>
                <select value={roModel} onChange={(e) => setRoModel((e.target as HTMLSelectElement).value)}>
                  {models.map((m) => (
                    <option key={m.full_path || m.path} value={m.full_path || m.path}>
                      {m.name} {m.active ? '(active)' : ''}
                    </option>
                  ))}
                </select>
              </label>

              <label class="lab-field">
                <span>Prompts JSONL (or plain lines)</span>
                <textarea
                  rows={4}
                  value={roPrompts}
                  onInput={(e) => setRoPrompts((e.target as HTMLTextAreaElement).value)}
                  placeholder='{"id":"p1","prompt":"...","expected":"..."}'
                />
              </label>

              <div class="lab-row-2">
                <label class="lab-field">
                  <span>Dataset format</span>
                  <select value={roFormat} onChange={(e) => setRoFormat((e.target as HTMLSelectElement).value as 'grpo' | 'dpo' | 'sft')}>
                    <option value="grpo">GRPO (group rollouts + advantages)</option>
                    <option value="dpo">DPO (chosen / rejected pairs)</option>
                    <option value="sft">SFT (top-reward filtered)</option>
                  </select>
                </label>
                <label class="lab-field">
                  <span>Built-in verifier</span>
                  <select value={roVerifier} onChange={(e) => setRoVerifier((e.target as HTMLSelectElement).value as 'auto' | 'json' | 'number' | 'contains')}>
                    <option value="auto">Auto (rubric fields)</option>
                    <option value="json">JSON schema</option>
                    <option value="number">Exact number</option>
                    <option value="contains">Substring match</option>
                  </select>
                </label>
              </div>

              <div class="lab-row-2">
                <label class="lab-field">
                  <span>Rollouts per prompt (N)</span>
                  <input type="number" min="1" max="16" value={roN} onInput={(e) => setRoN(Number((e.target as HTMLInputElement).value))} />
                </label>
                <label class="lab-field">
                  <span>Temperature ({roTemp.toFixed(2)})</span>
                  <input type="range" min="0" max="1.5" step="0.05" value={roTemp} onInput={(e) => setRoTemp(Number((e.target as HTMLInputElement).value))} />
                </label>
              </div>

              <div class="lab-row-2">
                <label class="lab-field">
                  <span>Output .jsonl name (optional)</span>
                  <input type="text" value={roOut} onInput={(e) => setRoOut((e.target as HTMLInputElement).value)} placeholder="my-rollouts.jsonl" />
                </label>
                <label class="chk-inline lab-chk-end">
                  <input type="checkbox" checked={roNoThink} onChange={(e) => setRoNoThink((e.target as HTMLInputElement).checked)} />
                  <span>Direct answer (--no-think)</span>
                </label>
              </div>

              <button type="submit" class="btn-primary" disabled={jobActive}>
                <IconSpark size={14} />
                <span>{jobActive ? 'Generating rollouts…' : 'Generate rollouts'}</span>
              </button>

              {roSummary ? (
                <div class="lab-ro-summary" role="status" aria-live="polite">
                  <div class="lab-ro-grid num">
                    <div><span class="stat-k">Records</span><strong>{roSummary.emitted_records} ({roSummary.format.toUpperCase()})</strong></div>
                    <div><span class="stat-k">Mean reward</span><strong>{roSummary.mean_reward.toFixed(3)}</strong></div>
                    <div><span class="stat-k">Pass rate</span><strong>{roSummary.pass_rate_pct.toFixed(1)}%</strong></div>
                    <div><span class="stat-k">Speed</span><strong>{roSummary.decode_tok_per_s.toFixed(1)} t/s</strong></div>
                  </div>
                  <p class="lab-hint num">Saved: {roSummary.path}</p>
                </div>
              ) : null}

              <div class="lab-colab-box">
                <span class="ins-lbl">Google Colab QLoRA / DPO / GRPO Bridge</span>
                <p class="lab-hint">
                  Upload the generated <code>.jsonl</code> to <code>tools/colab/vkllm_model_lab.ipynb</code> on a free Colab GPU, download <code>vkllm_lora_adapter.zip</code>, then attach it live above or bake with <code>vkllm --merge-lora</code>.
                </p>
              </div>
            </form>
          ) : null}
        </div>

        {/* Right: Before / After Eval Scorecards */}
        <section class="lab-col lab-cards-col" aria-label="Evaluation scorecards">
          <div class="lab-cards-hd">
            <div>
              <span class="ins-lbl">Evaluation scorecard</span>
              <p class="lab-sub num">
                {currentReport ? `${currentReport.name}${currentReport.elapsed_s ? ` · ${currentReport.elapsed_s.toFixed(1)}s` : ''}` : 'Run an evaluation to compare quality & speed'}
              </p>
            </div>
            {currentReport?.path ? (
              <button
                type="button"
                class={`btn-sec-sm ${baselinePath === currentReport.path ? 'active' : ''}`}
                onClick={() => {
                  setBaselinePath(currentReport.path);
                  onToast(`Pinned ${currentReport.name} as baseline`);
                }}
              >
                <IconCheck size={13} />
                <span>{baselinePath === currentReport.path ? 'Baseline pinned' : 'Pin as baseline'}</span>
              </button>
            ) : null}
          </div>

          <div class="lab-score-grid">
            <div class="lab-metric-card">
              <span class="stat-k">Perplexity (PPL)</span>
              <strong class="lab-metric-val num">
                {currentReport?.ppl !== undefined ? currentReport.ppl.toFixed(4) : '—'}
              </strong>
              {pplDelta ? <span class={`chip num ${pplDelta.cls}`}>{pplDelta.text}</span> : <span class="lab-metric-sub">Lower is sharper</span>}
            </div>
            <div class="lab-metric-card">
              <span class="stat-k">Coding suite</span>
              <strong class="lab-metric-val num">
                {currentReport?.coding_total ? `${currentReport.coding_passed ?? 0} / ${currentReport.coding_total}` : '—'}
              </strong>
              {codeDelta ? <span class={`chip num ${codeDelta.cls}`}>{codeDelta.text}</span> : <span class="lab-metric-sub">Deterministic greedy</span>}
            </div>
            <div class="lab-metric-card">
              <span class="stat-k">JSON &amp; Tools</span>
              <strong class="lab-metric-val num">
                {currentReport?.json_total ? `${currentReport.json_passed ?? 0} / ${currentReport.json_total}` : '—'}
              </strong>
              {jsonDelta ? <span class={`chip num ${jsonDelta.cls}`}>{jsonDelta.text}</span> : <span class="lab-metric-sub">Strict schema pass</span>}
            </div>
            <div class="lab-metric-card">
              <span class="stat-k">&lt;think&gt; budget</span>
              <strong class="lab-metric-val num">
                {currentReport?.avg_think_tokens !== undefined ? `${currentReport.avg_think_tokens.toFixed(1)} tok` : '—'}
              </strong>
              {thinkDelta ? <span class={`chip num ${thinkDelta.cls}`}>{thinkDelta.text}</span> : <span class="lab-metric-sub">Avg reasoning tokens</span>}
            </div>
            <div class="lab-metric-card">
              <span class="stat-k">Over-refusal</span>
              <strong class="lab-metric-val num">
                {currentReport?.refusal_total ? `${(currentReport.refusal_rate_pct ?? 0).toFixed(1)}%` : '—'}
              </strong>
              {refDelta ? <span class={`chip num ${refDelta.cls}`}>{refDelta.text}</span> : <span class="lab-metric-sub">Benign prompt check</span>}
            </div>
            <div class="lab-metric-card">
              <span class="stat-k">Decode speed</span>
              <strong class="lab-metric-val num">
                {currentReport?.decode_tok_per_s ? `${currentReport.decode_tok_per_s.toFixed(1)} t/s` : '—'}
              </strong>
              {spdDelta ? <span class={`chip num ${spdDelta.cls}`}>{spdDelta.text}</span> : <span class="lab-metric-sub">Greedy throughput</span>}
            </div>
          </div>

          {evalReports.length > 0 ? (
            <div class="lab-hist">
              <span class="ins-lbl">Saved evaluations</span>
              <div class="lab-hist-list">
                {evalReports.slice(0, 6).map((r) => (
                  <button
                    key={r.path}
                    type="button"
                    class={`lab-hist-row ${currentReport?.path === r.path ? 'active' : ''}`}
                    onClick={() => {
                      setCurrentReport(r);
                      setCurrentDelta(null);
                    }}
                  >
                    <span class="lab-hist-name">{r.name}</span>
                    <span class="lab-hist-meta num">
                      {r.ppl !== undefined ? `PPL ${r.ppl.toFixed(3)}` : ''}
                      {r.coding_total ? ` · Code ${r.coding_passed}/${r.coding_total}` : ''}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          ) : null}
        </section>
      </div>
    </div>
  );
}
