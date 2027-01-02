import { useCallback, useEffect, useMemo, useRef, useState } from 'preact/hooks';
import type {
  AdapterItem,
  Capabilities,
  ChatMessage,
  ConvertibleSource,
  DraftSidecar,
  DriveInfo,
  EvalReportItem,
  HardwareInfo,
  ImportProgress,
  LibraryModel,
  ScanProgress,
  ScanRoot,
  SessionSummary,
  SettingsState,
  TurnTimings,
  VectorItem,
} from './types';
import {
  ApiError,
  apiPost,
  cancelImportJob,
  fetchDrives,
  fetchLibrary,
  fetchSessions,
  fetchSettings,
  getApiKey,
  loadModel,
  setApiKey,
  streamChatCompletion,
  streamSseJson,
} from './api';
import { Sidebar } from './components/Sidebar';
import { ModelHubModal, type HubTab } from './components/ModelHubModal';
import { ChatWorkspace } from './components/ChatWorkspace';
import { InspectorDrawer } from './components/InspectorDrawer';
import { IconDrive, IconSidebar, IconSliders } from './icons';

let msgSeq = 0;
function nextId(prefix: string): string {
  return `${prefix}_${Date.now()}_${++msgSeq}`;
}

const EMPTY_IMPORT: ImportProgress = {
  active: false,
  stage: '',
  file: '',
  pct: 0,
  detail: '',
};

const EMPTY_SCAN: ScanProgress = {
  active: false,
  currentDir: '',
  detail: '',
  scannedDirs: 0,
  elapsedMs: 0,
};

export function App() {
  const [sidebarOpen, setSidebarOpen] = useState(() => window.innerWidth >= 960);
  const [inspectorOpen, setInspectorOpen] = useState(() => window.innerWidth >= 1280);
  const [hubOpen, setHubOpen] = useState(false);
  const [hubTab, setHubTab] = useState<HubTab>('models');

  const [authNeeded, setAuthNeeded] = useState(false);
  const [authInput, setAuthInput] = useState(() => getApiKey());
  const [authRemember, setAuthRemember] = useState(false);

  const [activeModelName, setActiveModelName] = useState('');
  const [models, setModels] = useState<LibraryModel[]>([]);
  const [drafts, setDrafts] = useState<DraftSidecar[]>([]);
  const [convertible, setConvertible] = useState<ConvertibleSource[]>([]);
  const [adapters, setAdapters] = useState<AdapterItem[]>([]);
  const [vectors, setVectors] = useState<VectorItem[]>([]);
  const [evalReports, setEvalReports] = useState<EvalReportItem[]>([]);
  const [roots, setRoots] = useState<ScanRoot[]>([]);
  const [drives, setDrives] = useState<DriveInfo[]>([]);
  const [defaultDestDir, setDefaultDestDir] = useState('');
  const [capabilities, setCapabilities] = useState<Capabilities>({ vision: false, asr: false, tts: false });
  const [hardware, setHardware] = useState<HardwareInfo | undefined>(undefined);
  const [settings, setSettings] = useState<SettingsState | null>(null);
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [currentSessionId, setCurrentSessionId] = useState('');

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [busy, setBusy] = useState(false);
  const [loadingModel, setLoadingModel] = useState(false);
  const [attachingDraft, setAttachingDraft] = useState(false);
  const [savingSettings, setSavingSettings] = useState(false);
  const [lastTimings, setLastTimings] = useState<TurnTimings | null>(null);
  const [thinkingMode, setThinkingMode] = useState<'instant' | 'smart' | 'deep'>('smart');

  const [importJob, setImportJob] = useState<ImportProgress>(EMPTY_IMPORT);
  const [scanProg, setScanProg] = useState<ScanProgress>(EMPTY_SCAN);
  const [toast, setToast] = useState<{ text: string; err: boolean } | null>(null);

  const chatAbortRef = useRef<AbortController | null>(null);
  const scanAbortRef = useRef<AbortController | null>(null);
  const importAbortRef = useRef<AbortController | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  const showToast = useCallback((text: string, err = false) => {
    setToast({ text, err });
    if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current);
    if (!err) {
      toastTimerRef.current = window.setTimeout(() => setToast(null), 4000);
    }
  }, []);

  const refreshLibrary = useCallback(async () => {
    try {
      const lib = await fetchLibrary();
      setAuthNeeded(false);
      setActiveModelName(lib.active_model || '');
      setModels(lib.models || []);
      setDrafts(lib.drafts || []);
      setConvertible(lib.convertible || []);
      setAdapters(lib.adapters || []);
      setVectors(lib.vectors || []);
      setEvalReports(lib.eval_reports || []);
      setRoots(lib.roots || []);
      setDefaultDestDir(lib.default_dest_dir || lib.models_dir || '');
      setCapabilities(lib.capabilities || { vision: false, asr: false, tts: false });
      setHardware(lib.hardware);
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        setAuthNeeded(true);
      } else {
        showToast(err instanceof Error ? err.message : 'Unable to load model library', true);
      }
    }
  }, [showToast]);

  const refreshDrives = useCallback(async () => {
    try {
      const d = await fetchDrives();
      setDrives(d.drives || []);
      if (d.roots) setRoots(d.roots);
    } catch {
      /* ignore if drives endpoint disabled */
    }
  }, []);

  const refreshSettings = useCallback(async () => {
    try {
      const s = await fetchSettings();
      setSettings(s);
      setThinkingMode(s.thinking);
    } catch {
      /* ignore */
    }
  }, []);

  const refreshSessions = useCallback(async () => {
    try {
      const s = await fetchSessions();
      setSessions(s.sessions || []);
    } catch {
      /* ignore */
    }
  }, []);

  const bootLoad = useCallback(async () => {
    await refreshLibrary();
    await Promise.all([refreshDrives(), refreshSettings(), refreshSessions()]);
  }, [refreshLibrary, refreshDrives, refreshSettings, refreshSessions]);

  useEffect(() => {
    bootLoad();
  }, [bootLoad]);

  // Auto-close overlay drawers when viewport narrows below 900px
  const prevWidthRef = useRef<number>(typeof window !== 'undefined' ? window.innerWidth : 1280);
  useEffect(() => {
    const onResize = () => {
      const w = window.innerWidth;
      if (w < 900 && prevWidthRef.current >= 900) {
        setSidebarOpen(false);
        setInspectorOpen(false);
      }
      prevWidthRef.current = w;
    };
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, []);

  const toggleSidebar = useCallback(() => {
    setSidebarOpen((v) => {
      const next = !v;
      if (next && window.innerWidth < 900) setInspectorOpen(false);
      return next;
    });
  }, []);

  const toggleInspector = useCallback(() => {
    setInspectorOpen((v) => {
      const next = !v;
      if (next && window.innerWidth < 900) setSidebarOpen(false);
      return next;
    });
  }, []);

  // Global keyboard shortcuts
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setHubTab('models');
        setHubOpen((v) => !v);
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'b') {
        e.preventDefault();
        toggleSidebar();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'i') {
        e.preventDefault();
        toggleInspector();
      } else if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === 'o') {
        e.preventDefault();
        if (!busy) {
          setMessages([]);
          setCurrentSessionId('');
          setLastTimings(null);
        }
      } else if (e.key === 'Escape' && busy && !hubOpen) {
        chatAbortRef.current?.abort();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [busy, hubOpen, toggleSidebar, toggleInspector]);

  const activeModel = useMemo(
    () => models.find((m) => m.active) || models.find((m) => m.name === activeModelName) || null,
    [models, activeModelName],
  );

  function buildWireMessages(list: ChatMessage[]) {
    const out: Record<string, unknown>[] = [];
    if (settings?.system && settings.system.trim()) {
      out.push({ role: 'system', content: settings.system.trim() });
    }
    for (const m of list) {
      if (m.role === 'user') {
        if (m.images && m.images.length > 0) {
          const parts: Record<string, unknown>[] = [];
          if (m.content) parts.push({ type: 'text', text: m.content });
          for (const url of m.images) parts.push({ type: 'image_url', image_url: { url } });
          out.push({ role: 'user', content: parts });
        } else {
          out.push({ role: 'user', content: m.content });
        }
      } else if (m.role === 'assistant') {
        const o: Record<string, unknown> = { role: 'assistant', content: m.content };
        if (m.tool_calls && m.tool_calls.length > 0) {
          o.tool_calls = m.tool_calls.map((tc) => ({
            id: tc.id,
            type: 'function',
            function: { name: tc.name, arguments: tc.arguments },
          }));
        }
        out.push(o);
      } else if (m.role === 'tool') {
        out.push({
          role: 'tool',
          tool_call_id: m.tool_call_id || '',
          content: m.content,
        });
      }
    }
    return out;
  }

  async function runCompletion(history: ChatMessage[]) {
    const asstId = nextId('asst');
    const asstMsg: ChatMessage = {
      id: asstId,
      role: 'assistant',
      content: '',
      reasoning: '',
      tool_calls: [],
      streaming: true,
    };
    setMessages([...history, asstMsg]);
    setBusy(true);

    const ctrl = new AbortController();
    chatAbortRef.current = ctrl;
    const effort =
      thinkingMode === 'instant' ? 'off' : thinkingMode === 'deep' ? 'high' : 'auto';
    let thinkStart = 0;
    let thinkMs: number | undefined;
    let textBuf = '';
    let reasonBuf = '';
    const calls: ChatMessage['tool_calls'] = [];
    let finalTimings: TurnTimings | undefined;
    let finishReason: string | undefined;
    let errText = '';

    let rafPending = false;
    const flush = () => {
      rafPending = false;
      setMessages((prev) =>
        prev.map((m) =>
          m.id === asstId
            ? {
                ...m,
                content: textBuf,
                reasoning: reasonBuf,
                tool_calls: calls.length ? [...calls] : undefined,
                thinking_ms: thinkMs,
                timings: finalTimings,
                finish_reason: finishReason,
                error: errText || undefined,
              }
            : m,
        ),
      );
    };
    const scheduleFlush = () => {
      if (!rafPending) {
        rafPending = true;
        requestAnimationFrame(flush);
      }
    };

    try {
      await streamChatCompletion(
        {
          model: activeModelName || 'local',
          messages: buildWireMessages(history),
          reasoning_effort: effort,
        },
        {
          onReasoning: (chunk) => {
            if (!thinkStart) thinkStart = performance.now();
            reasonBuf += chunk;
            thinkMs = performance.now() - thinkStart;
            scheduleFlush();
          },
          onText: (chunk) => {
            if (thinkStart && thinkMs === undefined) thinkMs = performance.now() - thinkStart;
            textBuf += chunk;
            scheduleFlush();
          },
          onToolCall: (tc) => {
            calls.push(tc);
            scheduleFlush();
          },
          onTimings: (t) => {
            finalTimings = t;
            setLastTimings(t);
            scheduleFlush();
          },
          onFinish: (reason) => {
            finishReason = reason;
            scheduleFlush();
          },
          onError: (msg) => {
            errText = msg;
            scheduleFlush();
          },
        },
        ctrl.signal,
      );
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        /* stopped by user */
      } else if (err instanceof ApiError && err.status === 401) {
        setAuthNeeded(true);
        errText = 'API key required.';
      } else {
        errText = err instanceof Error ? err.message : 'Request failed.';
      }
    } finally {
      chatAbortRef.current = null;
      setBusy(false);
      setMessages((prev) =>
        prev.map((m) =>
          m.id === asstId
            ? {
                ...m,
                content: textBuf,
                reasoning: reasonBuf,
                tool_calls: calls.length ? [...calls] : undefined,
                thinking_ms: thinkMs,
                timings: finalTimings,
                finish_reason: finishReason,
                streaming: false,
                error: errText || undefined,
              }
            : m,
        ),
      );
    }
  }

  function handleSend(text: string, images: string[]) {
    const userMsg: ChatMessage = {
      id: nextId('user'),
      role: 'user',
      content: text,
      images: images.length ? images : undefined,
    };
    const nextHist = [...messages, userMsg];
    runCompletion(nextHist);
  }

  function handleRegenerate(idx: number) {
    if (busy) return;
    const base = messages.slice(0, idx);
    if (base.length === 0) return;
    runCompletion(base);
  }

  function handleEditResend(idx: number, newText: string) {
    if (busy) return;
    const old = messages[idx];
    if (!old) return;
    const updated: ChatMessage = { ...old, content: newText };
    const nextHist = [...messages.slice(0, idx), updated];
    runCompletion(nextHist);
  }

  function handleBranchFrom(idx: number) {
    if (busy) return;
    setMessages(messages.slice(0, idx + 1));
    setCurrentSessionId('');
    showToast('Branched conversation from selected turn');
  }

  function handleContinueFrom(idx: number) {
    if (busy) return;
    const base = messages.slice(0, idx + 1);
    const contMsg: ChatMessage = {
      id: nextId('user'),
      role: 'user',
      content: 'Continue right where you left off without repeating anything.',
    };
    runCompletion([...base, contMsg]);
  }

  function handleSubmitToolResult(callId: string, toolName: string, resultText: string) {
    if (busy) return;
    const toolMsg: ChatMessage = {
      id: nextId('tool'),
      role: 'tool',
      tool_call_id: callId,
      tool_name: toolName,
      content: resultText,
    };
    runCompletion([...messages, toolMsg]);
  }

  async function handleLoadModel(path: string, saveDefault: boolean) {
    if (loadingModel) return;
    setLoadingModel(true);
    showToast('Loading model…');
    try {
      const r = await loadModel(path, saveDefault);
      setActiveModelName(r.model);
      setMessages([]);
      setCurrentSessionId('');
      setLastTimings(null);
      await Promise.all([refreshLibrary(), refreshSettings()]);
      setHubOpen(false);
      showToast(`Loaded ${r.model}`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Failed to load model', true);
    } finally {
      setLoadingModel(false);
    }
  }

  async function handleStartScan(paths: string[], maxDepth: number) {
    scanAbortRef.current?.abort();
    const ctrl = new AbortController();
    scanAbortRef.current = ctrl;
    setScanProg({
      active: true,
      currentDir: paths[0] || '',
      detail: 'Starting scan…',
      scannedDirs: 0,
      elapsedMs: 0,
    });
    try {
      await streamSseJson(
        '/v1/library/scan',
        { paths, max_depth: maxDepth, save_found_roots: true },
        (ev) => {
          if (ev.type === 'progress') {
            setScanProg((p) => ({
              ...p,
              active: true,
              currentDir: String(ev.file || p.currentDir),
              detail: String(ev.detail || p.detail),
            }));
          } else if (ev.ok) {
            const foundM = Array.isArray(ev.models) ? ev.models.length : 0;
            const foundD = Array.isArray(ev.drafts) ? ev.drafts.length : 0;
            const foundC = Array.isArray(ev.convertible) ? ev.convertible.length : 0;
            const dirs = Number(ev.scanned_dirs || 0);
            const ms = Number(ev.elapsed_ms || 0);
            const parts = [`${foundM} models`];
            if (foundD > 0) parts.push(`${foundD} drafts`);
            if (foundC > 0) parts.push(`${foundC} convertible`);
            setScanProg({
              active: false,
              currentDir: '',
              detail: `Scanned ${dirs.toLocaleString()} folders in ${(ms / 1000).toFixed(2)}s · ${parts.join(', ')}`,
              scannedDirs: dirs,
              elapsedMs: ms,
            });
            refreshLibrary();
            refreshDrives();
          } else if (ev.error) {
            setScanProg((p) => ({ ...p, active: false, error: String(ev.error) }));
          }
        },
        ctrl.signal,
      );
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        setScanProg((p) => ({ ...p, active: false, detail: 'Scan stopped.' }));
      } else {
        setScanProg((p) => ({
          ...p,
          active: false,
          error: err instanceof Error ? err.message : 'Scan failed',
        }));
      }
    } finally {
      scanAbortRef.current = null;
    }
  }

  async function runImportStream(endpoint: string, body: Record<string, unknown>, initialStage: string) {
    importAbortRef.current?.abort();
    const ctrl = new AbortController();
    importAbortRef.current = ctrl;
    setImportJob({
      active: true,
      stage: initialStage,
      file: String(body.file || body.src_dir || body.repo || ''),
      pct: 0,
      detail: 'Starting…',
    });
    try {
      await streamSseJson(
        endpoint,
        body,
        (ev) => {
          if (ev.type === 'progress') {
            setImportJob((prev) => ({
              ...prev,
              active: true,
              stage: String(ev.stage || prev.stage),
              file: String(ev.file || prev.file),
              pct: ev.pct !== undefined ? Number(ev.pct) : prev.pct,
              done_gb: ev.done_gb !== undefined ? Number(ev.done_gb) : prev.done_gb,
              total_gb: ev.total_gb !== undefined ? Number(ev.total_gb) : prev.total_gb,
              mbps: ev.mbps !== undefined ? Number(ev.mbps) : prev.mbps,
              eta_s: ev.eta_s !== undefined ? Number(ev.eta_s) : prev.eta_s,
              detail: String(ev.detail || prev.detail),
            }));
          } else if (ev.ok) {
            const outPath = String(ev.path || '');
            const outModel = String(ev.model || '');
            setImportJob({
              active: false,
              stage: 'done',
              file: outModel || outPath,
              pct: 100,
              detail: ev.size_gb ? `${Number(ev.size_gb).toFixed(2)} GB ready` : 'Ready to load',
              resultPath: outPath,
              resultModel: outModel,
            });
            refreshLibrary();
            showToast(`Ready: ${outModel || 'Model imported'}`);
          } else if (ev.error) {
            setImportJob((prev) => ({ ...prev, active: false, error: String(ev.error) }));
            showToast(String(ev.error), true);
          }
        },
        ctrl.signal,
      );
    } catch (err) {
      const msg =
        err instanceof DOMException && err.name === 'AbortError'
          ? 'Cancelled.'
          : err instanceof Error
            ? err.message
            : 'Import failed';
      setImportJob((prev) => ({ ...prev, active: false, error: msg }));
    } finally {
      importAbortRef.current = null;
    }
  }

  async function handleCancelImport() {
    try {
      await cancelImportJob();
    } catch {
      /* ignore */
    }
    importAbortRef.current?.abort();
  }

  async function handleApplySettings(payload: Record<string, unknown>) {
    setSavingSettings(true);
    try {
      const updated = await apiPost<SettingsState>('/v1/settings', payload);
      setSettings(updated);
      setThinkingMode(updated.thinking);
      showToast('Settings applied');
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Unable to apply settings', true);
    } finally {
      setSavingSettings(false);
    }
  }

  async function handleAttachDraft(path: string, gpuLayers: number, saveDefault: boolean) {
    if (attachingDraft) return;
    setAttachingDraft(true);
    showToast('Attaching speculative draft…');
    try {
      const updated = await apiPost<SettingsState>('/v1/settings', {
        draft_model: path,
        draft_gpu_layers: gpuLayers,
        save: saveDefault,
      });
      setSettings(updated);
      await refreshLibrary();
      const name = updated.speculation?.active_name || path.split(/[\\/]/).pop() || 'draft';
      showToast(`Attached draft: ${name}`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Unable to attach draft model', true);
    } finally {
      setAttachingDraft(false);
    }
  }

  async function handleDetachDraft(saveDefault: boolean) {
    if (attachingDraft) return;
    setAttachingDraft(true);
    try {
      const updated = await apiPost<SettingsState>('/v1/settings', {
        draft_model: 'none',
        solospec: false,
        save: saveDefault,
      });
      setSettings(updated);
      await refreshLibrary();
      showToast('Detached speculative draft');
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Unable to detach draft', true);
    } finally {
      setAttachingDraft(false);
    }
  }

  async function handleSaveSession(title: string, updateExisting: boolean) {
    try {
      const firstUser = messages.find((m) => m.role === 'user')?.content || 'Untitled session';
      const resolvedTitle = title || firstUser.slice(0, 64);
      const r = await apiPost<{ ok: boolean; id: string; title: string; tokens: number }>(
        '/v1/sessions/save',
        {
          id: updateExisting ? currentSessionId : undefined,
          title: resolvedTitle,
          messages: messages.map((m) => ({
            role: m.role,
            content: m.content,
            reasoning: m.reasoning || undefined,
            tool_calls: m.tool_calls || undefined,
          })),
        },
      );
      setCurrentSessionId(r.id);
      await refreshSessions();
      showToast(`Saved session “${r.title}” (${r.tokens} tok)`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Unable to save session', true);
    }
  }

  async function handleLoadSession(id: string) {
    try {
      const r = await apiPost<{
        ok: boolean;
        id: string;
        title: string;
        tokens: number;
        resume_ms: number;
        messages: Array<{ role: 'user' | 'assistant' | 'tool'; content: string; reasoning?: string }>;
      }>('/v1/sessions/load', { id });
      setCurrentSessionId(r.id);
      setMessages(
        (r.messages || []).map((m) => ({
          id: nextId(m.role),
          role: m.role,
          content: m.content || '',
          reasoning: m.reasoning,
        })),
      );
      showToast(`Resumed “${r.title}” in ${Math.round(r.resume_ms)} ms`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Unable to load session', true);
    }
  }

  async function handleDeleteSession(id: string) {
    try {
      await apiPost('/v1/sessions/delete', { id });
      if (currentSessionId === id) setCurrentSessionId('');
      await refreshSessions();
      showToast('Session deleted');
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Unable to delete session', true);
    }
  }

  function handlePrefillDraft(text: string) {
    if (busy || hardware?.jev) return;
    const wire = buildWireMessages([...messages, { id: 'pf', role: 'user', content: text }]);
    apiPost('/v1/chat/prefill', { model: activeModelName || 'local', messages: wire }).catch(() => {});
  }

  return (
    <div class="app-shell">
      <a href="#main-workspace" class="skip-link">Skip to chat</a>

      <Sidebar
        open={sidebarOpen}
        onCloseMobile={() => setSidebarOpen(false)}
        activeModel={activeModel}
        activeModelName={activeModelName}
        modelCount={models.length}
        convertibleCount={convertible.length}
        speculation={settings?.speculation}
        sessions={sessions}
        currentSessionId={currentSessionId}
        hasMessages={messages.length > 0}
        busy={busy}
        importJob={importJob}
        onNewChat={() => {
          setMessages([]);
          setCurrentSessionId('');
          setLastTimings(null);
        }}
        onOpenHub={(t) => {
          setHubTab(t);
          setHubOpen(true);
          refreshDrives();
        }}
        onSaveSession={handleSaveSession}
        onLoadSession={handleLoadSession}
        onDeleteSession={handleDeleteSession}
      />

      <div class="center-col">
        <header class="topbar">
          <div class="tb-left">
            <button
              type="button"
              class="btn-icon-sm"
              onClick={toggleSidebar}
              aria-label={sidebarOpen ? 'Hide sidebar' : 'Show sidebar'}
              aria-expanded={sidebarOpen}
            >
              <IconSidebar size={16} />
            </button>
            <button
              type="button"
              class="tb-model-btn"
              onClick={() => {
                setHubTab('models');
                setHubOpen(true);
                refreshDrives();
              }}
            >
              <span class="tb-model-name">{activeModelName || 'Select model'}</span>
              {activeModel?.quant ? <span class="chip chip-accent">{activeModel.quant}</span> : null}
            </button>
          </div>

          <div class="tb-metrics num" aria-label="Latest inference metrics">
            <span>TTFT <b>{lastTimings?.ttft_s !== undefined ? `${Math.round(lastTimings.ttft_s * 1000)} ms` : '—'}</b></span>
            <span>Decode <b>{lastTimings?.decode_tok_per_s ? `${lastTimings.decode_tok_per_s.toFixed(1)} tok/s` : '—'}</b></span>
            <span>Cache <b>{lastTimings && lastTimings.prompt_tokens ? `${Math.round(((lastTimings.cached_tokens || 0) * 100) / lastTimings.prompt_tokens)}%` : '—'}</b></span>
          </div>

          <div class="tb-right">
            <button
              type="button"
              class="btn-sec-sm"
              aria-label="Open Model Hub"
              onClick={() => {
                setHubTab('models');
                setHubOpen(true);
                refreshDrives();
              }}
            >
              <IconDrive size={14} />
              <span class="hide-sm">Models</span>
            </button>
            <button
              type="button"
              class={`btn-icon-sm ${inspectorOpen ? 'active' : ''}`}
              onClick={toggleInspector}
              aria-label={inspectorOpen ? 'Hide tune and telemetry panel' : 'Show tune and telemetry panel'}
              aria-expanded={inspectorOpen}
            >
              <IconSliders size={16} />
            </button>
          </div>
        </header>

        {authNeeded ? (
          <form
            class="auth-bar"
            onSubmit={(e) => {
              e.preventDefault();
              setApiKey(authInput.trim(), authRemember);
              bootLoad();
            }}
          >
            <label for="api-key-in">API key required</label>
            <input
              id="api-key-in"
              type="password"
              value={authInput}
              onInput={(e) => setAuthInput((e.target as HTMLInputElement).value)}
              placeholder="Enter VKLLM_API_KEY"
              autocomplete="off"
            />
            <label class="chk-inline">
              <input
                type="checkbox"
                checked={authRemember}
                onChange={(e) => setAuthRemember((e.target as HTMLInputElement).checked)}
              />
              <span>Remember</span>
            </label>
            <button type="submit" class="btn-primary-sm">Connect</button>
          </form>
        ) : null}

        <main id="main-workspace" class="workspace">
          <ChatWorkspace
            messages={messages}
            busy={busy}
            activeModel={activeModel}
            activeModelName={activeModelName}
            capabilities={capabilities}
            jevMode={!!hardware?.jev}
            thinkingMode={thinkingMode}
            onThinkingModeChange={setThinkingMode}
            onSend={handleSend}
            onStop={() => chatAbortRef.current?.abort()}
            onRegenerate={handleRegenerate}
            onEditResend={handleEditResend}
            onBranchFrom={handleBranchFrom}
            onContinueFrom={handleContinueFrom}
            onSubmitToolResult={handleSubmitToolResult}
            onOpenHub={() => {
              setHubTab('models');
              setHubOpen(true);
              refreshDrives();
            }}
            onPrefillDraft={handlePrefillDraft}
            onToast={showToast}
          />
        </main>
      </div>

      <InspectorDrawer
        open={inspectorOpen}
        onClose={() => setInspectorOpen(false)}
        settings={settings}
        hardware={hardware}
        adapters={adapters}
        vectors={vectors}
        lastTimings={lastTimings}
        saving={savingSettings}
        attachingDraft={attachingDraft}
        onApplySettings={handleApplySettings}
        onOpenDrafts={() => {
          setHubTab('drafts');
          setHubOpen(true);
          refreshDrives();
        }}
        onOpenLab={() => {
          setHubTab('lab');
          setHubOpen(true);
          refreshLibrary();
        }}
        onDetachDraft={handleDetachDraft}
      />

      <ModelHubModal
        open={hubOpen}
        tab={hubTab}
        onTabChange={setHubTab}
        onClose={() => setHubOpen(false)}
        models={models}
        drafts={drafts}
        convertible={convertible}
        adapters={adapters}
        vectors={vectors}
        evalReports={evalReports}
        roots={roots}
        drives={drives}
        defaultDestDir={defaultDestDir}
        hardware={hardware}
        settings={settings}
        speculation={settings?.speculation}
        loadingModel={loadingModel}
        attachingDraft={attachingDraft}
        scanProg={scanProg}
        importJob={importJob}
        onLoadModel={handleLoadModel}
        onApplySettings={handleApplySettings}
        onAttachDraft={handleAttachDraft}
        onDetachDraft={handleDetachDraft}
        onStartScan={handleStartScan}
        onStopScan={() => scanAbortRef.current?.abort()}
        onRefreshLibrary={refreshLibrary}
        onStartConvert={(req) => runImportStream('/v1/models/convert', req, 'convert')}
        onStartPull={(req) => runImportStream('/v1/models/pull', req, 'download')}
        onCancelImport={handleCancelImport}
        onToast={showToast}
        toast={toast}
        onDismissToast={() => setToast(null)}
      />

      {/* Stable polite live region for non-urgent status & errors */}
      <div class="toast-region" role="status" aria-live="polite">
        {toast && !hubOpen ? (
          <div class={`toast ${toast.err ? 'toast-err' : ''}`}>
            <span>{toast.text}</span>
            <button type="button" class="toast-x" aria-label="Dismiss message" onClick={() => setToast(null)}>
              ×
            </button>
          </div>
        ) : null}
      </div>
    </div>
  );
}
