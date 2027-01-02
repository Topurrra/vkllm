import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
import type {
  AdapterItem,
  ConvertibleSource,
  DraftSidecar,
  DriveInfo,
  EvalReportItem,
  HardwareInfo,
  HfSearchResult,
  HfVariant,
  ImportProgress,
  LibraryModel,
  ScanProgress,
  ScanRoot,
  SettingsState,
  SpeculationInfo,
  VectorItem,
} from '../types';
import { ModelLabPane } from './ModelLabPane';
import {
  browseHfRepo,
  searchHfHub,
  updateLibraryRoots,
} from '../api';
import {
  IconCheck,
  IconChevron,
  IconClose,
  IconConvert,
  IconCopy,
  IconDownload,
  IconDrive,
  IconFolder,
  IconPlus,
  IconSearch,
  IconSpark,
  IconStop,
} from '../icons';

export type HubTab = 'models' | 'drafts' | 'convert' | 'download' | 'lab';

interface ModelHubModalProps {
  open: boolean;
  tab: HubTab;
  onTabChange: (t: HubTab) => void;
  onClose: () => void;
  models: LibraryModel[];
  drafts: DraftSidecar[];
  convertible: ConvertibleSource[];
  adapters: AdapterItem[];
  vectors: VectorItem[];
  evalReports: EvalReportItem[];
  roots: ScanRoot[];
  drives: DriveInfo[];
  defaultDestDir: string;
  hardware?: HardwareInfo;
  settings: SettingsState | null;
  speculation?: SpeculationInfo;
  loadingModel: boolean;
  attachingDraft: boolean;
  scanProg: ScanProgress;
  importJob: ImportProgress;
  onLoadModel: (path: string, saveDefault: boolean) => void;
  onApplySettings: (payload: Record<string, unknown>) => void;
  onAttachDraft: (path: string, gpuLayers: number, saveDefault: boolean) => void;
  onDetachDraft: (saveDefault: boolean) => void;
  onStartScan: (paths: string[], maxDepth: number) => void;
  onStopScan: () => void;
  onRefreshLibrary: () => void;
  onStartConvert: (req: {
    src_dir: string;
    dest_dir: string;
    quant: string;
    hadamard: boolean;
    vram_target?: string;
    expert_quant?: string;
    out_name?: string;
  }) => void;
  onStartPull: (req: { repo: string; file: string; dest_dir: string }) => void;
  onCancelImport: () => void;
  onToast: (msg: string, isError?: boolean) => void;
  toast?: { text: string; err: boolean } | null;
  onDismissToast?: () => void;
}

const QUANT_PRESETS = [
  { id: 'q4', name: 'Q4 · Fast 4-bit', desc: 'Best speed/quality default for most GPUs & CPUs', hadDef: false },
  { id: 'kf4', name: 'KF4 · LUT 4-bit', desc: 'Non-uniform 4-bit accelerated by CPU/GPU LUT kernels', hadDef: false },
  { id: 'q2', name: 'Q2 · Ultra-Compact 2-bit', desc: 'Q2_K mixed precision + Hadamard (~50% smaller than Q4)', hadDef: true },
  { id: 'q3', name: 'Q3 · Compact 3-bit', desc: 'Balanced sub-4-bit with Hadamard rotation', hadDef: true },
  { id: 'q8', name: 'Q8 · Exact 8-bit', desc: 'Near-lossless quality for small or high-RAM models', hadDef: false },
  { id: 'tq2', name: 'TQ2 · 1.58-bit Ternary', desc: 'Ultra-lightweight ternary weights for BitNet & small dense', hadDef: false },
];

const CURATED_REPOS = [
  { repo: 'Topurrra/Qwen3.5-4B-VKLM', note: 'Fast 4B · Fits 8 GB VRAM' },
  { repo: 'unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF', note: '30B MoE Coding' },
  { repo: 'Topurrra/Qwen4-35B-A3B-VKLM', note: '35B Hybrid MoE' },
  { repo: 'OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored', note: '30B Dense · Q2 Hadamard' },
  { repo: 'microsoft/bitnet-b1.58-2B-4T-gguf', note: '2B Direct I2_S' },
];

function fmtEta(sec?: number): string {
  if (sec === undefined || sec < 0 || !Number.isFinite(sec)) return '';
  const s = Math.round(sec);
  if (s < 60) return `${s}s left`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}m ${rem}s left`;
}

function fitBadge(sizeGb: number, hw?: HardwareInfo): { label: string; cls: string } {
  if (sizeGb <= 6.8) return { label: 'Fits 8 GB GPU', cls: 'chip-accent' };
  if (hw && hw.ram_avail_gb > 0 && sizeGb <= hw.ram_avail_gb * 0.85)
    return { label: 'Hybrid GPU+RAM', cls: 'chip-neutral' };
  if (hw && hw.ram_total_gb > 0 && sizeGb > hw.ram_total_gb * 0.85)
    return { label: 'NVMe stream', cls: 'chip-warn' };
  return { label: 'Hybrid', cls: 'chip-neutral' };
}

function previewOutName(src: string, quant: string, hadamard: boolean): string {
  const leaf = src.replace(/[\\/]+$/, '').split(/[\\/]/).pop() || 'model';
  const stem = leaf.replace(/\.(gguf|vklm|q4pc)$/i, '').toLowerCase().replace(/[^a-z0-9._-]+/g, '-');
  return `${stem}-${quant}${hadamard ? '-had' : ''}.vklm`;
}

export function ModelHubModal({
  open,
  tab,
  onTabChange,
  onClose,
  models,
  drafts,
  convertible,
  adapters,
  vectors,
  evalReports,
  roots,
  drives,
  defaultDestDir,
  hardware,
  settings,
  speculation,
  loadingModel,
  attachingDraft,
  scanProg,
  importJob,
  onLoadModel,
  onApplySettings,
  onAttachDraft,
  onDetachDraft,
  onStartScan,
  onStopScan,
  onRefreshLibrary,
  onStartConvert,
  onStartPull,
  onCancelImport,
  onToast,
  toast,
  onDismissToast,
}: ModelHubModalProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  const draftSearchRef = useRef<HTMLInputElement>(null);

  // Tab 1: Searchable library + multi-drive scanner
  const [query, setQuery] = useState('');
  const [filterKind, setFilterKind] = useState<'all' | 'ready' | 'convertible' | 'vklm' | 'gguf'>('all');
  const [sortBy, setSortBy] = useState<'name' | 'size_asc' | 'size_desc' | 'drive'>('name');
  const [saveAsDefault, setSaveAsDefault] = useState(true);
  const [selectedDrives, setSelectedDrives] = useState<string[]>([]);
  const [customDir, setCustomDir] = useState('');
  const [scanDepth, setScanDepth] = useState(5);
  const [scannerExpanded, setScannerExpanded] = useState(false);
  const [copiedPath, setCopiedPath] = useState('');
  const [selIndex, setSelIndex] = useState(0);

  // Tab 2: Speculative Drafts
  const [draftQuery, setDraftQuery] = useState('');
  const [draftFilter, setDraftFilter] = useState<'all' | 'recommended' | 'sidecars' | 'small'>('all');
  const [draftGpu, setDraftGpu] = useState<number>(-1);
  const [customDraftPath, setCustomDraftPath] = useState('');

  // Tab 2: Convert local
  const [convSrc, setConvSrc] = useState('');
  const [convQuant, setConvQuant] = useState('q4');
  const [convHad, setConvHad] = useState(false);
  const [convVramTarget, setConvVramTarget] = useState('');
  const [convExpertQuant, setConvExpertQuant] = useState('');
  const [convDest, setConvDest] = useState('');
  const [convOutName, setConvOutName] = useState('');

  // Tab 3: Download (HuggingFace)
  const [hfQuery, setHfQuery] = useState('');
  const [hfResults, setHfResults] = useState<HfSearchResult[]>([]);
  const [hfSearching, setHfSearching] = useState(false);
  const [hfRepoInput, setHfRepoInput] = useState('');
  const [hfBrowsing, setHfBrowsing] = useState(false);
  const [hfBrowseRepo, setHfBrowseRepo] = useState('');
  const [hfVariants, setHfVariants] = useState<HfVariant[]>([]);
  const [hfDest, setHfDest] = useState('');
  const [hfDestFree, setHfDestFree] = useState<number | undefined>(undefined);
  const [hfErr, setHfErr] = useState('');

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (open && !dlg.open) {
      dlg.showModal();
      setTimeout(() => {
        if (tab === 'models') searchRef.current?.focus();
        else if (tab === 'drafts') draftSearchRef.current?.focus();
      }, 20);
    } else if (!open && dlg.open) {
      dlg.close();
    } else if (open && dlg.open) {
      if (tab === 'models') searchRef.current?.focus();
      else if (tab === 'drafts') draftSearchRef.current?.focus();
    }
  }, [open, tab]);

  useEffect(() => {
    if (speculation && typeof speculation.draft_gpu_layers === 'number') {
      setDraftGpu(speculation.draft_gpu_layers === 0 ? 0 : -1);
    }
  }, [speculation?.draft_gpu_layers]);

  useEffect(() => {
    if (defaultDestDir) {
      if (!convDest) setConvDest(defaultDestDir);
      if (!hfDest) setHfDest(defaultDestDir);
    }
  }, [defaultDestDir]);

  useEffect(() => {
    if (selectedDrives.length === 0 && drives.length > 0) {
      const sug = drives.flatMap((d) => d.suggested_dirs);
      if (sug.length > 0) setSelectedDrives(sug.slice(0, 4));
      else setSelectedDrives(drives.slice(0, 2).map((d) => d.root));
    }
  }, [drives]);

  const filteredModels = useMemo(() => {
    if (filterKind === 'convertible') return [];
    const q = query.trim().toLowerCase();
    const list = models.filter((m) => {
      if (filterKind === 'vklm' && m.format !== 'vklm' && m.format !== 'q4pc') return false;
      if (filterKind === 'gguf' && m.format !== 'gguf') return false;
      if (!q) return true;
      const hay = `${m.name} ${m.family || ''} ${m.quant || ''} ${m.format || ''} ${m.dir || ''} ${m.drive || ''}`.toLowerCase();
      return q.split(/\s+/).every((part) => hay.includes(part));
    });
    return [...list].sort((a, b) => {
      if (a.active !== b.active) return a.active ? -1 : 1;
      if (sortBy === 'size_asc') return a.size_gb - b.size_gb;
      if (sortBy === 'size_desc') return b.size_gb - a.size_gb;
      if (sortBy === 'drive') return (a.drive || '').localeCompare(b.drive || '') || a.name.localeCompare(b.name);
      return a.name.localeCompare(b.name);
    });
  }, [models, query, filterKind, sortBy]);

  const filteredConvertible = useMemo(() => {
    if (filterKind === 'ready' || filterKind === 'vklm' || filterKind === 'gguf') return [];
    const q = query.trim().toLowerCase();
    return convertible.filter((c) => {
      if (!q) return true;
      const hay = `${c.name} ${c.arch} ${c.path} ${c.drive}`.toLowerCase();
      return q.split(/\s+/).every((part) => hay.includes(part));
    });
  }, [convertible, query, filterKind]);

  useEffect(() => {
    setSelIndex(0);
  }, [query, filterKind, sortBy]);

  function toggleScanTarget(p: string) {
    setSelectedDrives((prev) => (prev.includes(p) ? prev.filter((x) => x !== p) : [...prev, p]));
  }

  async function addCustomFolder(e: Event) {
    e.preventDefault();
    const trimmed = customDir.trim();
    if (!trimmed) return;
    try {
      await updateLibraryRoots('add', trimmed);
      setCustomDir('');
      onToast(`Added folder ${trimmed}`);
      onRefreshLibrary();
      onStartScan([trimmed], 4);
    } catch (err) {
      onToast(err instanceof Error ? err.message : 'Unable to add folder', true);
    }
  }

  async function removeRoot(path: string) {
    try {
      await updateLibraryRoots('remove', path);
      onToast(`Removed folder ${path}`);
      onRefreshLibrary();
    } catch (err) {
      onToast(err instanceof Error ? err.message : 'Unable to remove folder', true);
    }
  }

  function jumpToConvert(srcPath: string, suggestedQuant?: string) {
    setConvSrc(srcPath);
    if (suggestedQuant) {
      setConvQuant(suggestedQuant);
      setConvHad(suggestedQuant === 'q2' || suggestedQuant === 'q3');
    }
    if (!convDest) {
      const parent = srcPath.replace(/[\\/][^\\/]+$/, '');
      setConvDest(parent || defaultDestDir);
    }
    onTabChange('convert');
  }

  function onSearchKeyDown(e: KeyboardEvent) {
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setSelIndex((i) => Math.min(Math.max(0, filteredModels.length - 1), i + 1));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setSelIndex((i) => Math.max(0, i - 1));
    } else if (e.key === 'Enter' && filteredModels[selIndex]) {
      e.preventDefault();
      const m = filteredModels[selIndex];
      if (!m.active && !loadingModel) onLoadModel(m.full_path || m.path, saveAsDefault);
    }
  }

  async function runHfSearch(e?: Event, qOverride?: string) {
    if (e) e.preventDefault();
    const q = (qOverride !== undefined ? qOverride : hfQuery).trim();
    if (!q) return;
    setHfSearching(true);
    setHfErr('');
    try {
      const r = await searchHfHub(q);
      setHfResults(r.results || []);
      if (!r.results || r.results.length === 0) setHfErr(`No HuggingFace models matched “${q}”.`);
    } catch (err) {
      setHfErr(err instanceof Error ? err.message : 'Search failed. Check your connection.');
    } finally {
      setHfSearching(false);
    }
  }

  async function inspectRepo(repo: string) {
    const clean = repo.trim();
    if (!clean) return;
    setHfRepoInput(clean);
    setHfBrowsing(true);
    setHfErr('');
    setHfVariants([]);
    try {
      const r = await browseHfRepo(clean, hfDest || defaultDestDir);
      setHfBrowseRepo(r.repo);
      setHfVariants(r.files || []);
      if (r.dest_dir) setHfDest(r.dest_dir);
      setHfDestFree(r.dest_free_gb);
    } catch (err) {
      setHfErr(err instanceof Error ? err.message : 'Unable to inspect repository files.');
    } finally {
      setHfBrowsing(false);
    }
  }

  const destChoices = useMemo(() => {
    const list: { path: string; free_gb?: number }[] = [];
    const seen = new Set<string>();
    const add = (p: string, fg?: number) => {
      const k = p.toLowerCase().replace(/[\\/]+$/, '');
      if (!k || seen.has(k)) return;
      seen.add(k);
      list.push({ path: p, free_gb: fg });
    };
    if (defaultDestDir) add(defaultDestDir);
    for (const r of roots) add(r.path, r.free_gb);
    for (const d of drives) {
      for (const s of d.suggested_dirs) add(s, d.free_gb);
      add(`${d.root}Models`, d.free_gb);
    }
    return list.slice(0, 8);
  }, [defaultDestDir, roots, drives]);

  const ggufModels = useMemo(() => models.filter((m) => m.format === 'gguf'), [models]);
  const activeTarget = useMemo(() => models.find((m) => m.active) || null, [models]);
  const showScanner = scannerExpanded || models.length === 0 || scanProg.active;

  const draftCandidates = useMemo(() => {
    type Candidate = {
      id: string;
      name: string;
      path: string;
      kind: 'dflash' | 'dflash2' | 'solospec' | 'lm';
      formatLabel: string;
      family: string;
      quant: string;
      size_gb: number;
      active: boolean;
      compatible: boolean;
      reason: string;
      recommended: boolean;
      isSidecar: boolean;
    };
    const normPath = (p: string) => p.toLowerCase().replace(/\\/g, '/').replace(/\/+$/, '');
    const activePathNorm = speculation?.active_path ? normPath(speculation.active_path) : '';
    const targetFam = (speculation?.target_family || activeTarget?.family || '').toLowerCase();
    const targetSize = speculation?.target_size_gb || activeTarget?.size_gb || 0;
    const out: Candidate[] = [];

    for (const d of drafts) {
      const isSolo = d.kind === 'solospec';
      const compatible =
        d.compatible !== undefined
          ? d.compatible
          : isSolo
            ? !!speculation?.supports_solospec
            : speculation
              ? speculation.supports_dflash
              : true;
      const reason = compatible
        ? ''
        : d.compat_reason || (isSolo ? 'Requires Nemotron 3.5 Lightning' : 'Incompatible with active target');
      const recommended = compatible;
      const isAct = d.active || (!!activePathNorm && normPath(d.path) === activePathNorm);
      out.push({
        id: `sidecar:${d.path}`,
        name: d.name,
        path: d.path,
        kind: d.kind,
        formatLabel: isSolo ? 'SoloSpec' : d.kind === 'dflash2' ? 'DFlash2' : 'DFlash',
        family: d.family || '',
        quant: '',
        size_gb: d.size_gb,
        active: isAct,
        compatible,
        reason,
        recommended,
        isSidecar: true,
      });
    }

    for (const m of models) {
      if (m.active || m.jev) continue;
      const fullPath = m.full_path || m.path;
      const compatible =
        m.draft_compatible !== undefined
          ? m.draft_compatible
          : speculation
            ? speculation.supports_external_lm
            : true;
      const reason = compatible ? '' : m.draft_reason || 'Needs plain-attention target';
      const famLower = (m.family || '').toLowerCase();
      const smaller = targetSize <= 0 || m.size_gb < targetSize;
      const famMatch = !targetFam || famLower === targetFam;
      const recommended = compatible && famMatch && m.size_gb <= 6.0 && smaller;
      const isAct = !!activePathNorm && normPath(fullPath) === activePathNorm;
      out.push({
        id: `lm:${fullPath}`,
        name: m.name,
        path: fullPath,
        kind: 'lm',
        formatLabel: (m.format || 'vklm').toUpperCase(),
        family: m.family || '',
        quant: m.quant || '',
        size_gb: m.size_gb,
        active: isAct,
        compatible,
        reason,
        recommended,
        isSidecar: false,
      });
    }

    return out.sort((a, b) => {
      if (a.active !== b.active) return a.active ? -1 : 1;
      if (a.recommended !== b.recommended) return a.recommended ? -1 : 1;
      if (a.compatible !== b.compatible) return a.compatible ? -1 : 1;
      if (a.isSidecar !== b.isSidecar) return a.isSidecar ? -1 : 1;
      if (a.size_gb !== b.size_gb) return a.size_gb - b.size_gb;
      return a.name.localeCompare(b.name);
    });
  }, [drafts, models, speculation, activeTarget]);

  const filteredDrafts = useMemo(() => {
    const q = draftQuery.trim().toLowerCase();
    return draftCandidates.filter((c) => {
      if (draftFilter === 'recommended' && !c.recommended && !c.active) return false;
      if (draftFilter === 'sidecars' && !c.isSidecar) return false;
      if (draftFilter === 'small' && (c.isSidecar || c.size_gb > 4.0)) return false;
      if (!q) return true;
      const hay = `${c.name} ${c.formatLabel} ${c.family} ${c.quant} ${c.path}`.toLowerCase();
      return q.split(/\s+/).every((part) => hay.includes(part));
    });
  }, [draftCandidates, draftQuery, draftFilter]);

  const specModeMeta = (() => {
    const m = speculation?.active_mode || 'none';
    if (m === 'external_lm') return { label: 'External draft', attached: true, cls: 'chip-accent' };
    if (m === 'dflash') return { label: 'DFlash sidecar', attached: true, cls: 'chip-accent' };
    if (m === 'solospec') return { label: 'SoloSpec', attached: true, cls: 'chip-accent' };
    if (m === 'mtp') return { label: 'Built-in MTP', attached: false, cls: 'chip-accent' };
    if (m === 'copy') return { label: 'AutoCopy', attached: false, cls: '' };
    return { label: 'Off', attached: false, cls: 'chip-neutral' };
  })();

  const specCompatHint = (() => {
    if (!speculation) return 'Pick a smaller same-family model, .dflash sidecar, or SoloSpec adapter to speed up token generation.';
    if (speculation.supports_solospec) {
      return 'Supports SoloSpec adapters, DFlash sidecars, and built-in AutoCopy.';
    }
    if (!speculation.supports_external_lm && speculation.supports_dflash) {
      return 'Hybrid or DeltaNet target: supports DFlash sidecars, built-in MTP, and AutoCopy. External draft LMs require a plain-attention target.';
    }
    if (speculation.supports_external_lm) {
      return 'Plain-attention target: supports smaller same-family draft LMs, DFlash sidecars, and built-in AutoCopy.';
    }
    return 'Speculative drafting is unavailable for the currently loaded model mode.';
  })();

  function jumpToHfDraftSearch() {
    const q = `${speculation?.target_family || activeTarget?.family || 'Qwen3'} 0.6B GGUF`;
    setHfQuery(q);
    onTabChange('download');
    runHfSearch(undefined, q);
  }

  return (
    <dialog
      ref={dialogRef}
      class="hub-dialog"
      aria-labelledby="hub-title"
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onClick={(e) => {
        if (e.target === dialogRef.current) onClose();
      }}
    >
      <div class="hub-shell">
        <div class="hub-header">
          <h2 id="hub-title">Model Hub</h2>
          <div class="hub-tabs" role="tablist" aria-label="Model Hub sections">
            <button
              type="button"
              role="tab"
              aria-selected={tab === 'models'}
              class={`hub-tab ${tab === 'models' ? 'active' : ''}`}
              onClick={() => onTabChange('models')}
            >
              <IconDrive size={15} />
              <span>Models &amp; Drives</span>
              <span class="tab-cnt num">{models.length}</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === 'drafts'}
              class={`hub-tab ${tab === 'drafts' ? 'active' : ''}`}
              onClick={() => onTabChange('drafts')}
            >
              <IconSpark size={15} />
              <span>Drafts</span>
              {drafts.length > 0 ? <span class="tab-cnt num">{drafts.length}</span> : null}
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === 'convert'}
              class={`hub-tab ${tab === 'convert' ? 'active' : ''}`}
              onClick={() => onTabChange('convert')}
            >
              <IconConvert size={15} />
              <span>Convert local</span>
              {convertible.length > 0 ? <span class="tab-cnt num">{convertible.length}</span> : null}
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === 'download'}
              class={`hub-tab ${tab === 'download' ? 'active' : ''}`}
              onClick={() => onTabChange('download')}
            >
              <IconDownload size={15} />
              <span>Download</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === 'lab'}
              class={`hub-tab ${tab === 'lab' ? 'active' : ''}`}
              onClick={() => onTabChange('lab')}
            >
              <IconSpark size={15} />
              <span>Model Lab</span>
            </button>
          </div>
          <button
            type="button"
            class="btn-icon-sm"
            onClick={onClose}
            aria-label="Close Model Hub"
          >
            <IconClose size={17} />
          </button>
        </div>

        {/* Live import/convert progress banner across tabs */}
        {(importJob.active || importJob.resultPath || importJob.error) ? (
          <div class={`hub-job-banner ${importJob.error ? 'err' : importJob.resultPath ? 'done' : ''}`}>
            <div class="hub-job-row">
              <strong>
                {importJob.active
                  ? `${importJob.stage === 'convert' ? 'Converting' : importJob.stage === 'validate' ? 'Validating' : 'Downloading'} ${importJob.file}`
                  : importJob.error
                    ? 'Import failed'
                    : `Ready: ${importJob.resultModel || importJob.file}`}
              </strong>
              <span class="num hub-job-pct">
                {importJob.active ? `${importJob.pct.toFixed(1)}%` : ''}
              </span>
            </div>
            {importJob.active ? (
              <svg class="prog-bar" viewBox="0 0 100 6" preserveAspectRatio="none" aria-hidden="true">
                <rect class="bar-bg" width="100" height="6" rx="3" />
                <rect class="bar-fill" width={Math.max(1, Math.min(100, importJob.pct))} height="6" rx="3" />
              </svg>
            ) : null}
            <div class="hub-job-ft">
              <span class="hub-job-detail num">
                {importJob.error ||
                  [
                    importJob.detail,
                    importJob.done_gb !== undefined && importJob.total_gb !== undefined
                      ? `${importJob.done_gb.toFixed(2)} / ${importJob.total_gb.toFixed(2)} GB`
                      : importJob.done_gb !== undefined && importJob.done_gb > 0
                        ? `${importJob.done_gb.toFixed(2)} GB`
                        : '',
                    importJob.mbps ? `${importJob.mbps.toFixed(1)} MB/s` : '',
                    fmtEta(importJob.eta_s),
                  ]
                    .filter(Boolean)
                    .join(' · ')}
              </span>
              {importJob.active ? (
                <button type="button" class="btn-danger-sm" onClick={onCancelImport}>
                  <IconStop size={13} />
                  <span>Cancel job</span>
                </button>
              ) : importJob.resultPath ? (
                <button
                  type="button"
                  class="btn-primary-sm"
                  disabled={loadingModel}
                  onClick={() => onLoadModel(importJob.resultPath!, saveAsDefault)}
                >
                  Load converted model
                </button>
              ) : null}
            </div>
          </div>
        ) : null}

        <div class="hub-body">
          {tab === 'models' ? (
            <div class="hub-pane">
              {/* Compact Collapsible Drive & Folder Scanner */}
              <section class={`scanner-box ${showScanner ? 'expanded' : 'collapsed'}`} aria-label="Drive and folder scanner">
                <div class="scanner-compact">
                  <div class="scanner-compact-info">
                    <IconDrive size={15} />
                    <span class="num">
                      <strong>{drives.length} {drives.length === 1 ? 'drive' : 'drives'}</strong>
                      {' · '}
                      {roots.length} indexed {roots.length === 1 ? 'folder' : 'folders'}
                    </span>
                    {!showScanner && scanProg.detail ? (
                      <span class="muted-sm scan-compact-note">{scanProg.detail}</span>
                    ) : null}
                  </div>
                  <div class="scanner-controls">
                    {scanProg.active ? (
                      <button type="button" class="btn-danger-sm" onClick={onStopScan}>
                        <IconStop size={14} />
                        <span>Stop scan</span>
                      </button>
                    ) : (
                      <button
                        type="button"
                        class="btn-primary-sm"
                        disabled={selectedDrives.length === 0}
                        onClick={() => onStartScan(selectedDrives, scanDepth)}
                      >
                        <IconSearch size={14} />
                        <span>Scan selected ({selectedDrives.length})</span>
                      </button>
                    )}
                    <button
                      type="button"
                      class="btn-sec-sm"
                      aria-expanded={showScanner}
                      onClick={() => setScannerExpanded((v) => !v)}
                    >
                      <span>{showScanner ? 'Hide folders' : 'Manage folders'}</span>
                      <IconChevron size={13} className={`ico chev ${showScanner ? 'rot' : ''}`} />
                    </button>
                  </div>
                </div>

                {showScanner ? (
                  <div class="scanner-body">
                    <div class="scanner-hd">
                      <p class="muted-sm">
                        Select drives or folders to discover .vklm / .gguf models, .dflash / SoloSpec drafts, and .safetensors folders.
                      </p>
                      <label class="depth-lbl" for="scan-depth">
                        Depth
                        <select
                          id="scan-depth"
                          value={scanDepth}
                          onChange={(e) => setScanDepth(Number((e.target as HTMLSelectElement).value))}
                        >
                          <option value={3}>Fast (3)</option>
                          <option value={5}>Standard (5)</option>
                          <option value={7}>Deep (7)</option>
                        </select>
                      </label>
                    </div>

                    <div class="drive-chips">
                      {drives.map((d) => {
                        const checked = selectedDrives.includes(d.root);
                        return (
                          <div class="drive-group" key={d.root}>
                            <button
                              type="button"
                              class={`drive-chip ${checked ? 'selected' : ''}`}
                              aria-pressed={checked}
                              onClick={() => toggleScanTarget(d.root)}
                            >
                              <IconDrive size={14} />
                              <span class="drive-root">{d.root}</span>
                              {d.label ? <span class="drive-lbl">{d.label}</span> : null}
                              <span class="drive-free num">{d.free_gb.toFixed(0)} GB free</span>
                            </button>
                            {d.suggested_dirs.map((sd) => {
                              const sSel = selectedDrives.includes(sd);
                              return (
                                <button
                                  type="button"
                                  key={sd}
                                  class={`dir-chip ${sSel ? 'selected' : ''}`}
                                  aria-pressed={sSel}
                                  onClick={() => toggleScanTarget(sd)}
                                  title={`Quick-scan ${sd}`}
                                >
                                  <IconFolder size={13} />
                                  <span>{sd}</span>
                                </button>
                              );
                            })}
                          </div>
                        );
                      })}
                    </div>

                    <form class="add-folder-row" onSubmit={addCustomFolder}>
                      <label class="sr-only" for="custom-folder-in">Add custom model folder</label>
                      <input
                        id="custom-folder-in"
                        type="text"
                        value={customDir}
                        onInput={(e) => setCustomDir((e.target as HTMLInputElement).value)}
                        placeholder="Add custom folder, e.g. E:\AI\Models"
                      />
                      <button type="submit" class="btn-sec-sm">
                        <IconPlus size={14} />
                        <span>Add &amp; scan folder</span>
                      </button>
                    </form>

                    {scanProg.active || scanProg.detail ? (
                      <div class={`scan-status ${scanProg.error ? 'err' : ''}`}>
                        {scanProg.active ? <span class="pulse-dot" aria-hidden="true" /> : null}
                        <span class="scan-status-txt">
                          {scanProg.error || (scanProg.active ? `Scanning ${scanProg.currentDir} — ${scanProg.detail}` : scanProg.detail)}
                        </span>
                      </div>
                    ) : null}

                    {roots.length > 0 ? (
                      <div class="roots-row">
                        <span class="roots-lbl">Indexed folders:</span>
                        {roots.map((r) => (
                          <span class="root-tag" key={r.path} title={r.path}>
                            <span>{r.path}</span>
                            {r.free_gb !== undefined ? <small class="num">{r.free_gb.toFixed(0)} GB</small> : null}
                            {r.custom ? (
                              <button
                                type="button"
                                class="root-rm"
                                aria-label={`Remove folder ${r.path}`}
                                onClick={() => removeRoot(r.path)}
                              >
                                <IconClose size={11} />
                              </button>
                            ) : null}
                          </span>
                        ))}
                      </div>
                    ) : null}
                  </div>
                ) : null}
              </section>

              {/* Search, filter & sort bar */}
              <div class="lib-toolbar">
                <div class="lib-search">
                  <IconSearch size={15} />
                  <label class="sr-only" for="hub-search">Search local models</label>
                  <input
                    id="hub-search"
                    ref={searchRef}
                    type="search"
                    value={query}
                    onInput={(e) => setQuery((e.target as HTMLInputElement).value)}
                    onKeyDown={onSearchKeyDown}
                    placeholder="Search models by name, family, quant, or drive… (↑↓ Enter to load)"
                  />
                </div>
                <div class="filter-pills" role="group" aria-label="Filter models">
                  {(
                    [
                      ['all', `All (${models.length + convertible.length})`],
                      ['ready', `Ready (${models.length})`],
                      ['convertible', `Convertible (${convertible.length})`],
                      ['vklm', 'VKLM'],
                      ['gguf', 'GGUF'],
                    ] as const
                  ).map(([id, label]) => (
                    <button
                      type="button"
                      key={id}
                      class={`fpill ${filterKind === id ? 'active' : ''}`}
                      aria-pressed={filterKind === id}
                      onClick={() => setFilterKind(id)}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                <div class="lib-sort">
                  <label class="chk-inline">
                    <input
                      type="checkbox"
                      checked={saveAsDefault}
                      onChange={(e) => setSaveAsDefault((e.target as HTMLInputElement).checked)}
                    />
                    <span>Set default</span>
                  </label>
                  <label class="sr-only" for="lib-sort-sel">Sort models</label>
                  <select
                    id="lib-sort-sel"
                    value={sortBy}
                    onChange={(e) => setSortBy((e.target as HTMLSelectElement).value as typeof sortBy)}
                  >
                    <option value="name">Sort: Name</option>
                    <option value="size_asc">Size: Smallest</option>
                    <option value="size_desc">Size: Largest</option>
                    <option value="drive">Sort: Drive</option>
                  </select>
                </div>
              </div>

              {/* Model Cards Grid */}
              {filteredModels.length === 0 && filteredConvertible.length === 0 ? (
                <div class="hub-empty">
                  <p>
                    {query
                      ? `No local models match “${query}”.`
                      : 'No models found in indexed folders yet.'}
                  </p>
                  <div class="hub-empty-actions">
                    {query ? (
                      <button type="button" class="btn-sec-sm" onClick={() => setQuery('')}>
                        Clear search
                      </button>
                    ) : null}
                    <button type="button" class="btn-sec-sm" onClick={() => onTabChange('download')}>
                      Download from HuggingFace
                    </button>
                  </div>
                </div>
              ) : (
                <div class="model-list">
                  {filteredModels.map((m, idx) => {
                    const fit = fitBadge(m.size_gb, hardware);
                    const fullPath = m.full_path || m.path;
                    return (
                      <div
                        class={`model-card ${m.active ? 'active' : ''} ${idx === selIndex ? 'focused' : ''}`}
                        key={fullPath}
                      >
                        <div class="mc-main">
                          <div class="mc-title-row">
                            <span class="mc-name">{m.name}</span>
                            {m.active ? <span class="chip chip-accent">Active</span> : null}
                            {m.family ? <span class="chip">{m.family}</span> : null}
                            {m.quant ? <span class="chip chip-mono">{m.quant}</span> : null}
                            <span class="chip">{(m.format || 'vklm').toUpperCase()}</span>
                            <span class={`chip ${fit.cls}`}>{fit.label}</span>
                          </div>
                          <div class="mc-meta">
                            <span class="num mc-size">{m.size_gb.toFixed(2)} GB</span>
                            <span class="mc-path" title={fullPath}>{fullPath}</span>
                          </div>
                        </div>
                        <div class="mc-actions">
                          <button
                            type="button"
                            class="btn-icon-sm"
                            aria-label={`Copy path for ${m.name}`}
                            onClick={() => {
                              navigator.clipboard?.writeText(fullPath).catch(() => {});
                              setCopiedPath(fullPath);
                              setTimeout(() => setCopiedPath(''), 1400);
                            }}
                            title="Copy file path"
                          >
                            {copiedPath === fullPath ? <IconCheck size={14} /> : <IconCopy size={14} />}
                          </button>
                          {m.format === 'gguf' ? (
                            <button
                              type="button"
                              class="btn-sec-sm"
                              onClick={() => jumpToConvert(fullPath, 'q4')}
                            >
                              Convert
                            </button>
                          ) : null}
                          {m.active ? (
                            <span class="loaded-badge">
                              <IconCheck size={14} />
                              Loaded
                            </span>
                          ) : (
                            <button
                              type="button"
                              class="btn-sec-sm mc-load-btn"
                              disabled={loadingModel}
                              onClick={() => onLoadModel(fullPath, saveAsDefault)}
                            >
                              {loadingModel ? 'Loading…' : 'Load model'}
                            </button>
                          )}
                        </div>
                      </div>
                    );
                  })}

                  {filteredConvertible.length > 0 ? (
                    <>
                      <div class="list-divider">
                        <span>Convertible local HuggingFace folders ({filteredConvertible.length})</span>
                      </div>
                      {filteredConvertible.map((c) => (
                        <div class="model-card conv-card" key={c.path}>
                          <div class="mc-main">
                            <div class="mc-title-row">
                              <span class="mc-name">{c.name}</span>
                              <span class="chip chip-warn">Safetensors</span>
                              {c.arch ? <span class="chip">{c.arch}</span> : null}
                              <span class="chip num">{c.shards} {c.shards === 1 ? 'shard' : 'shards'}</span>
                              {c.has_vklm ? <span class="chip chip-accent">Has .vklm</span> : null}
                            </div>
                            <div class="mc-meta">
                              <span class="num mc-size">{c.size_gb.toFixed(2)} GB raw</span>
                              <span class="mc-path" title={c.path}>{c.path}</span>
                            </div>
                          </div>
                          <div class="mc-actions">
                            <button
                              type="button"
                              class="btn-sec-sm"
                              onClick={() => jumpToConvert(c.path, c.size_gb > 25 ? 'q2' : 'q4')}
                            >
                              <IconConvert size={14} />
                              <span>Convert to .vklm</span>
                            </button>
                          </div>
                        </div>
                      ))}
                    </>
                  ) : null}
                </div>
              )}
            </div>
          ) : null}

          {tab === 'drafts' ? (
            <div class="hub-pane">
              {/* Active Target & Compatibility Banner */}
              <section class="draft-banner" aria-label="Active target and speculative decoding status">
                <div class="draft-banner-main">
                  <div class="mc-title-row">
                    <strong>Active target: {activeTarget?.name || 'Loaded model'}</strong>
                    {speculation?.target_family ? <span class="chip">{speculation.target_family}</span> : null}
                    <span class={`chip ${specModeMeta.cls}`}>{specModeMeta.label}</span>
                    {speculation?.active_name ? (
                      <span class="chip chip-mono">{speculation.active_name}</span>
                    ) : null}
                  </div>
                  <p class="muted-sm">{specCompatHint}</p>
                </div>
                {specModeMeta.attached ? (
                  <button
                    type="button"
                    class="btn-danger-sm"
                    disabled={attachingDraft}
                    onClick={() => onDetachDraft(saveAsDefault)}
                  >
                    {attachingDraft ? 'Detaching…' : 'Detach draft'}
                  </button>
                ) : null}
              </section>

              {/* Search, filter & placement toolbar */}
              <div class="lib-toolbar">
                <div class="lib-search">
                  <IconSearch size={15} />
                  <label class="sr-only" for="draft-search">Search speculative draft models</label>
                  <input
                    id="draft-search"
                    ref={draftSearchRef}
                    type="search"
                    value={draftQuery}
                    onInput={(e) => setDraftQuery((e.target as HTMLInputElement).value)}
                    placeholder="Search draft models, .dflash sidecars, or SoloSpec adapters…"
                  />
                </div>
                <div class="filter-pills" role="group" aria-label="Filter draft candidates">
                  {(
                    [
                      ['recommended', 'Recommended'],
                      ['sidecars', `Sidecars (${drafts.length})`],
                      ['small', 'Small models (≤ 4 GB)'],
                      ['all', `All (${draftCandidates.length})`],
                    ] as const
                  ).map(([id, label]) => (
                    <button
                      type="button"
                      key={id}
                      class={`fpill ${draftFilter === id ? 'active' : ''}`}
                      aria-pressed={draftFilter === id}
                      onClick={() => setDraftFilter(id)}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                <div class="lib-sort">
                  <label class="sr-only" for="draft-gpu-sel">Draft model device</label>
                  <select
                    id="draft-gpu-sel"
                    value={draftGpu}
                    onChange={(e) => setDraftGpu(Number((e.target as HTMLSelectElement).value))}
                  >
                    <option value={-1}>Device: Auto GPU</option>
                    <option value={0}>Device: CPU only</option>
                  </select>
                  <label class="chk-inline">
                    <input
                      type="checkbox"
                      checked={saveAsDefault}
                      onChange={(e) => setSaveAsDefault((e.target as HTMLInputElement).checked)}
                    />
                    <span>Save default</span>
                  </label>
                </div>
              </div>

              {/* Direct local path attach + Scan + HF Draft search */}
              <form
                class="draft-direct-row"
                onSubmit={(e) => {
                  e.preventDefault();
                  const p = customDraftPath.trim();
                  if (!p) {
                    onToast('Enter a local draft file or SoloSpec folder path.', true);
                    return;
                  }
                  onAttachDraft(p, draftGpu, saveAsDefault);
                }}
              >
                <label class="sr-only" for="draft-path-in">Attach local draft path</label>
                <input
                  id="draft-path-in"
                  type="text"
                  value={customDraftPath}
                  onInput={(e) => setCustomDraftPath((e.target as HTMLInputElement).value)}
                  placeholder="Attach local .dflash, .dflash2, .vklm, .gguf, or SoloSpec folder path…"
                />
                <button type="submit" class="btn-sec-sm" disabled={attachingDraft}>
                  {attachingDraft ? 'Attaching…' : 'Attach path'}
                </button>
                <button
                  type="button"
                  class="btn-sec-sm"
                  onClick={() => {
                    setScannerExpanded(true);
                    onTabChange('models');
                  }}
                >
                  <IconDrive size={14} />
                  <span>Scan drives</span>
                </button>
                <button type="button" class="btn-sec-sm" onClick={jumpToHfDraftSearch}>
                  <IconDownload size={14} />
                  <span>Search HuggingFace for drafts →</span>
                </button>
              </form>

              {/* Unified Candidate List */}
              {filteredDrafts.length === 0 ? (
                <div class="hub-empty">
                  <p>
                    {draftQuery
                      ? `No draft candidates match “${draftQuery}”.`
                      : draftFilter === 'recommended'
                        ? 'No recommended draft matches the active target in your indexed folders yet.'
                        : draftFilter === 'sidecars'
                          ? 'No .dflash, .dflash2, or SoloSpec sidecars found in indexed folders.'
                          : 'No local draft candidates found yet.'}
                  </p>
                  <div class="hub-empty-actions">
                    {draftFilter !== 'all' ? (
                      <button type="button" class="btn-sec-sm" onClick={() => setDraftFilter('all')}>
                        Show all candidates ({draftCandidates.length})
                      </button>
                    ) : null}
                    <button type="button" class="btn-primary-sm" onClick={jumpToHfDraftSearch}>
                      Search HuggingFace for drafts
                    </button>
                  </div>
                </div>
              ) : (
                <div class="model-list">
                  {filteredDrafts.map((c) => (
                    <div
                      class={`model-card ${c.active ? 'active' : ''} ${!c.compatible ? 'disabled' : ''}`}
                      key={c.id}
                    >
                      <div class="mc-main">
                        <div class="mc-title-row">
                          <span class="mc-name">{c.name}</span>
                          {c.active ? <span class="chip chip-accent">Attached</span> : null}
                          {!c.active && c.recommended ? <span class="chip chip-accent">Recommended</span> : null}
                          <span class="chip">{c.formatLabel}</span>
                          {c.family ? <span class="chip">{c.family}</span> : null}
                          {c.quant ? <span class="chip chip-mono">{c.quant}</span> : null}
                        </div>
                        <div class="mc-meta">
                          <span class="num mc-size">{c.size_gb.toFixed(2)} GB</span>
                          <span class="mc-path" title={c.path}>{c.path}</span>
                        </div>
                        {!c.compatible && c.reason ? (
                          <span class="draft-compat-note">{c.reason}</span>
                        ) : null}
                      </div>
                      <div class="mc-actions">
                        {c.active ? (
                          <button
                            type="button"
                            class="btn-danger-sm"
                            disabled={attachingDraft}
                            onClick={() => onDetachDraft(saveAsDefault)}
                          >
                            {attachingDraft ? 'Updating…' : 'Detach'}
                          </button>
                        ) : (
                          <button
                            type="button"
                            class={c.recommended ? 'btn-primary-sm' : 'btn-sec-sm'}
                            disabled={!c.compatible || attachingDraft}
                            onClick={() => onAttachDraft(c.path, draftGpu, saveAsDefault)}
                          >
                            {attachingDraft ? 'Attaching…' : 'Attach draft'}
                          </button>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          ) : null}

          {tab === 'convert' ? (
            <form
              class="hub-pane conv-form"
              onSubmit={(e) => {
                e.preventDefault();
                if (!convSrc.trim()) {
                  onToast('Select or enter a local HuggingFace folder or .gguf file.', true);
                  return;
                }
                onStartConvert({
                  src_dir: convSrc.trim(),
                  dest_dir: (convDest || defaultDestDir).trim(),
                  quant: convQuant,
                  hadamard: convHad,
                  vram_target: convVramTarget || undefined,
                  expert_quant: convExpertQuant || undefined,
                  out_name: convOutName.trim() || undefined,
                });
              }}
            >
              <div class="form-sec">
                <label class="form-lbl" for="conv-src">Source folder (.safetensors) or .gguf file</label>
                {convertible.length > 0 || ggufModels.length > 0 ? (
                  <div class="quick-sources">
                    {convertible.map((c) => (
                      <button
                        type="button"
                        key={c.path}
                        class={`src-pill ${convSrc === c.path ? 'active' : ''}`}
                        onClick={() => {
                          setConvSrc(c.path);
                          setConvDest(c.dir || defaultDestDir);
                        }}
                      >
                        <IconFolder size={13} />
                        <span>{c.name}</span>
                        <small class="num">{c.size_gb.toFixed(1)} GB</small>
                      </button>
                    ))}
                    {ggufModels.slice(0, 6).map((g) => {
                      const gp = g.full_path || g.path;
                      return (
                        <button
                          type="button"
                          key={gp}
                          class={`src-pill ${convSrc === gp ? 'active' : ''}`}
                          onClick={() => {
                            setConvSrc(gp);
                            setConvDest(g.dir || defaultDestDir);
                          }}
                        >
                          <span>{g.name}.gguf</span>
                          <small class="num">{g.size_gb.toFixed(1)} GB</small>
                        </button>
                      );
                    })}
                  </div>
                ) : null}
                <input
                  id="conv-src"
                  type="text"
                  value={convSrc}
                  onInput={(e) => setConvSrc((e.target as HTMLInputElement).value)}
                  placeholder="D:\Models\OpenUncensored\Muse-Glimmer-1.5-30B-Uncensored"
                />
              </div>

              <div class="form-sec">
                <span class="form-lbl">Quantization preset</span>
                <div class="quant-grid">
                  {QUANT_PRESETS.map((qp) => (
                    <button
                      type="button"
                      key={qp.id}
                      class={`quant-card ${convQuant === qp.id ? 'active' : ''}`}
                      aria-pressed={convQuant === qp.id}
                      onClick={() => {
                        setConvQuant(qp.id);
                        setConvHad(qp.hadDef);
                      }}
                    >
                      <strong>{qp.name}</strong>
                      <small>{qp.desc}</small>
                    </button>
                  ))}
                </div>
              </div>

              <div class="form-row-2">
                <label class="chk-card">
                  <input
                    type="checkbox"
                    checked={convHad}
                    onChange={(e) => setConvHad((e.target as HTMLInputElement).checked)}
                  />
                  <span>
                    <strong>Apply Hadamard outlier rotation</strong>
                    <small>Recommended for Q2 and Q3 to preserve coherence without extra VRAM.</small>
                  </span>
                </label>

                <div class="form-sec compact">
                  <label class="form-lbl" for="conv-vram-t">Auto mixed-bit VRAM target (optional)</label>
                  <select
                    id="conv-vram-t"
                    value={convVramTarget}
                    onChange={(e) => setConvVramTarget((e.target as HTMLSelectElement).value)}
                  >
                    <option value="">Off — use uniform preset above</option>
                    <option value="4G">Fit 4 GB GPU (auto mixed-bit)</option>
                    <option value="6G">Fit 6 GB GPU (auto mixed-bit)</option>
                    <option value="8G">Fit 8 GB GPU (auto mixed-bit)</option>
                    <option value="12G">Fit 12 GB GPU (auto mixed-bit)</option>
                    <option value="16G">Fit 16 GB GPU (auto mixed-bit)</option>
                  </select>
                </div>

                <div class="form-sec compact">
                  <label class="form-lbl" for="conv-exp-q">MoE expert quantization (optional)</label>
                  <select
                    id="conv-exp-q"
                    value={convExpertQuant}
                    onChange={(e) => setConvExpertQuant((e.target as HTMLSelectElement).value)}
                  >
                    <option value="">Match main quantization ({convQuant.toUpperCase()})</option>
                    <option value="q4">Q4 experts</option>
                    <option value="kf4">KF4 experts (LUT)</option>
                    <option value="q3">Q3 experts</option>
                    <option value="q2">Q2 experts (smallest MoE)</option>
                  </select>
                </div>
              </div>

              <div class="form-sec">
                <label class="form-lbl" for="conv-dest">Save converted .vklm to folder</label>
                <div class="dest-pills">
                  {destChoices.map((dc) => (
                    <button
                      type="button"
                      key={dc.path}
                      class={`dir-chip ${convDest === dc.path ? 'selected' : ''}`}
                      onClick={() => setConvDest(dc.path)}
                    >
                      <IconFolder size={13} />
                      <span>{dc.path}</span>
                      {dc.free_gb !== undefined ? <small class="num">{dc.free_gb.toFixed(0)} GB free</small> : null}
                    </button>
                  ))}
                </div>
                <div class="form-row-2">
                  <input
                    id="conv-dest"
                    type="text"
                    value={convDest}
                    onInput={(e) => setConvDest((e.target as HTMLInputElement).value)}
                    placeholder="C:\Models"
                  />
                  <input
                    id="conv-outname"
                    type="text"
                    value={convOutName}
                    onInput={(e) => setConvOutName((e.target as HTMLInputElement).value)}
                    aria-label="Optional output filename"
                    placeholder={convSrc ? previewOutName(convSrc, convQuant, convHad) : 'Auto-generated .vklm filename'}
                  />
                </div>
              </div>

              <div class="form-footer">
                <span class="muted-sm">
                  {convSrc
                    ? `Output: ${(convDest || defaultDestDir).replace(/[\\/]+$/, '')}\\${convOutName.trim() || previewOutName(convSrc, convQuant, convHad)}`
                    : 'Zero-Python native C23 converter with pre-transposed weights.'}
                </span>
                <button type="submit" class="btn-primary" disabled={importJob.active}>
                  <IconConvert size={15} />
                  <span>{importJob.active ? 'Job in progress…' : 'Convert to .vklm'}</span>
                </button>
              </div>
            </form>
          ) : null}

          {tab === 'download' ? (
            <div class="hub-pane">
              <div class="form-sec">
                <label class="form-lbl" for="hf-dest">Save downloads to folder</label>
                <div class="dest-pills">
                  {destChoices.map((dc) => (
                    <button
                      type="button"
                      key={dc.path}
                      class={`dir-chip ${hfDest === dc.path ? 'selected' : ''}`}
                      onClick={() => {
                        setHfDest(dc.path);
                        setHfDestFree(dc.free_gb);
                      }}
                    >
                      <IconFolder size={13} />
                      <span>{dc.path}</span>
                      {dc.free_gb !== undefined ? <small class="num">{dc.free_gb.toFixed(0)} GB free</small> : null}
                    </button>
                  ))}
                </div>
                <div class="srow-inline">
                  <input
                    id="hf-dest"
                    type="text"
                    value={hfDest}
                    onInput={(e) => setHfDest((e.target as HTMLInputElement).value)}
                    placeholder="C:\Models"
                  />
                  {hfDestFree !== undefined ? (
                    <span class="free-tag num">{hfDestFree.toFixed(1)} GB free</span>
                  ) : null}
                </div>
              </div>

              <form class="hf-search-bar" onSubmit={(e) => runHfSearch(e)}>
                <div class="lib-search">
                  <IconSearch size={15} />
                  <label class="sr-only" for="hf-search-in">Search HuggingFace Hub</label>
                  <input
                    id="hf-search-in"
                    type="search"
                    value={hfQuery}
                    onInput={(e) => setHfQuery((e.target as HTMLInputElement).value)}
                    placeholder="Search HuggingFace Hub (e.g. Qwen3-Coder, Gemma-4, BitNet, OpenUncensored)…"
                  />
                </div>
                <button type="submit" class="btn-sec" disabled={hfSearching}>
                  {hfSearching ? 'Searching…' : 'Search Hub'}
                </button>
              </form>

              <form
                class="hf-direct-bar"
                onSubmit={(e) => {
                  e.preventDefault();
                  inspectRepo(hfRepoInput);
                }}
              >
                <label class="sr-only" for="hf-repo-in">Direct HuggingFace repo or URL</label>
                <input
                  id="hf-repo-in"
                  type="text"
                  value={hfRepoInput}
                  onInput={(e) => setHfRepoInput((e.target as HTMLInputElement).value)}
                  placeholder="Or paste owner/repo or huggingface.co URL directly…"
                />
                <button type="submit" class="btn-sec-sm" disabled={hfBrowsing}>
                  {hfBrowsing ? 'Checking…' : 'Inspect files'}
                </button>
              </form>

              <div class="curated-row">
                {CURATED_REPOS.map((cr) => (
                  <button
                    type="button"
                    key={cr.repo}
                    class="curated-pill"
                    onClick={() => inspectRepo(cr.repo)}
                  >
                    <strong>{cr.repo}</strong>
                    <small>{cr.note}</small>
                  </button>
                ))}
              </div>

              {hfErr ? <div class="inline-alert" role="alert">{hfErr}</div> : null}

              {hfVariants.length > 0 ? (
                <section class="variant-box" aria-label={`Files in ${hfBrowseRepo}`}>
                  <div class="variant-hd">
                    <h3>{hfBrowseRepo}</h3>
                    <span class="muted-sm num">{hfVariants.length} compatible variants</span>
                  </div>
                  <div class="variant-list">
                    {hfVariants.map((v) => (
                      <div class="variant-row" key={v.name}>
                        <div class="var-main">
                          <span class="var-name">{v.label || v.name}</span>
                          <div class="var-tags">
                            {v.recommended ? <span class="chip chip-accent">Recommended</span> : null}
                            {v.size_gb !== undefined ? <span class="chip num">{v.size_gb.toFixed(2)} GB</span> : null}
                          </div>
                        </div>
                        <button
                          type="button"
                          class={v.recommended ? 'btn-primary-sm' : 'btn-sec-sm'}
                          disabled={importJob.active}
                          onClick={() =>
                            onStartPull({
                              repo: hfBrowseRepo,
                              file: v.name,
                              dest_dir: (hfDest || defaultDestDir).trim(),
                            })
                          }
                        >
                          <IconDownload size={14} />
                          <span>Download</span>
                        </button>
                      </div>
                    ))}
                  </div>
                </section>
              ) : null}

              {hfResults.length > 0 ? (
                <section class="hf-results" aria-label="HuggingFace search results">
                  <div class="variant-hd">
                    <h3>Hub results</h3>
                    <span class="muted-sm">Select a repository to inspect downloadable files</span>
                  </div>
                  <div class="hf-grid">
                    {hfResults.map((r) => (
                      <button
                        type="button"
                        key={r.repo}
                        class="hf-card"
                        onClick={() => inspectRepo(r.repo)}
                      >
                        <div class="hf-card-top">
                          <span class="hf-repo">{r.repo}</span>
                          <span class={`chip ${r.format_hint === 'VKLM' ? 'chip-accent' : ''}`}>
                            {r.format_hint}
                          </span>
                        </div>
                        <div class="hf-card-meta num">
                          <span>{r.downloads.toLocaleString()} downloads</span>
                          <span>{r.likes.toLocaleString()} likes</span>
                        </div>
                      </button>
                    ))}
                  </div>
                </section>
              ) : null}
            </div>
          ) : null}

          {tab === 'lab' ? (
            <div class="hub-pane">
              <ModelLabPane
                models={models}
                adapters={adapters}
                vectors={vectors}
                evalReports={evalReports}
                defaultDestDir={defaultDestDir}
                settings={settings}
                onApplySettings={onApplySettings}
                onRefreshLibrary={onRefreshLibrary}
                onLoadModel={onLoadModel}
                onToast={onToast}
              />
            </div>
          ) : null}
        </div>
        {open && toast ? (
          <div class="hub-toast-wrap" role="status" aria-live="polite">
            <div class={`toast ${toast.err ? 'toast-err' : ''}`}>
              <span>{toast.text}</span>
              {onDismissToast ? (
                <button type="button" class="toast-x" aria-label="Dismiss message" onClick={onDismissToast}>
                  ×
                </button>
              ) : null}
            </div>
          </div>
        ) : null}
      </div>
    </dialog>
  );
}
