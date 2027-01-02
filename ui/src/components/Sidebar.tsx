import { useMemo, useState } from 'preact/hooks';
import type { ImportProgress, LibraryModel, SessionSummary, SpeculationInfo } from '../types';
import {
  IconClose,
  IconConvert,
  IconCpu,
  IconDownload,
  IconDrive,
  IconPlus,
  IconSave,
  IconSearch,
  IconSpark,
  IconTrash,
} from '../icons';

interface SidebarProps {
  open: boolean;
  onCloseMobile: () => void;
  activeModel: LibraryModel | null;
  activeModelName: string;
  modelCount: number;
  convertibleCount: number;
  speculation?: SpeculationInfo;
  sessions: SessionSummary[];
  currentSessionId: string;
  hasMessages: boolean;
  busy: boolean;
  importJob: ImportProgress;
  onNewChat: () => void;
  onOpenHub: (tab: 'models' | 'drafts' | 'convert' | 'download' | 'lab') => void;
  onSaveSession: (title: string, updateExisting: boolean) => void;
  onLoadSession: (id: string) => void;
  onDeleteSession: (id: string) => void;
}

function fmtRelative(epochSec: number): string {
  if (!epochSec) return '';
  const d = new Date(epochSec * 1000);
  return new Intl.DateTimeFormat(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  }).format(d);
}

export function Sidebar({
  open,
  onCloseMobile,
  activeModel,
  activeModelName,
  modelCount,
  convertibleCount,
  speculation,
  sessions,
  currentSessionId,
  hasMessages,
  busy,
  importJob,
  onNewChat,
  onOpenHub,
  onSaveSession,
  onLoadSession,
  onDeleteSession,
}: SidebarProps) {
  const [query, setQuery] = useState('');
  const [saveOpen, setSaveOpen] = useState(false);
  const [saveTitle, setSaveTitle] = useState('');
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return sessions;
    return sessions.filter(
      (s) =>
        s.title.toLowerCase().includes(q) ||
        s.model.toLowerCase().includes(q),
    );
  }, [sessions, query]);

  function submitSave(e: Event) {
    e.preventDefault();
    onSaveSession(saveTitle.trim(), false);
    setSaveTitle('');
    setSaveOpen(false);
  }

  const specBadge = (() => {
    const m = speculation?.active_mode;
    if (m === 'external_lm') return { label: 'External', accent: true };
    if (m === 'dflash') return { label: 'DFlash', accent: true };
    if (m === 'solospec') return { label: 'SoloSpec', accent: true };
    if (m === 'mtp') return { label: 'MTP', accent: false };
    if (m === 'copy') return { label: 'Copy', accent: false };
    return null;
  })();

  return (
    <aside class={`sidebar ${open ? 'open' : 'closed'}`} aria-label="Workspace navigation">
      <div class="sb-top">
        <div class="brand-row">
          <span class="brand-mark" aria-hidden="true" />
          <span class="brand-name">vkllm</span>
          <span class="brand-tag">Studio</span>
          <button
            type="button"
            class="btn-icon-sm sb-mobile-close"
            onClick={onCloseMobile}
            aria-label="Close sidebar"
          >
            <IconClose size={16} />
          </button>
        </div>

        <button
          type="button"
          class="model-trigger"
          onClick={() => onOpenHub('models')}
          aria-label={`Active model ${activeModelName || 'none'}. Open models and drive scanner`}
        >
          <span class="model-trigger-row">
            <IconCpu size={15} />
            <span class="model-trigger-name" title={activeModelName}>
              {activeModelName || 'No model loaded'}
            </span>
            <kbd class="kbd">Ctrl K</kbd>
          </span>
          <span class="model-trigger-meta">
            {activeModel?.quant ? <span class="chip chip-accent">{activeModel.quant}</span> : null}
            {activeModel?.format ? <span class="chip">{activeModel.format.toUpperCase()}</span> : null}
            {activeModel ? <span class="num">{activeModel.size_gb.toFixed(2)} GB</span> : null}
          </span>
        </button>

        <div class="sb-actions">
          <button type="button" class="sb-nav-btn" onClick={onNewChat} disabled={busy}>
            <IconPlus size={15} />
            <span>New chat</span>
          </button>
          <button type="button" class="sb-nav-btn" onClick={() => onOpenHub('models')}>
            <IconDrive size={15} />
            <span>Models &amp; Drives</span>
            <span class="sb-count num">{modelCount}</span>
          </button>
          <button type="button" class="sb-nav-btn" onClick={() => onOpenHub('drafts')}>
            <IconSpark size={15} />
            <span>Drafts &amp; Speculation</span>
            {specBadge ? (
              <span class={`sb-badge chip ${specBadge.accent ? 'chip-accent' : ''}`}>
                {specBadge.label}
              </span>
            ) : null}
          </button>
          <button type="button" class="sb-nav-btn" onClick={() => onOpenHub('convert')}>
            <IconConvert size={15} />
            <span>Convert local</span>
            {convertibleCount > 0 ? <span class="sb-count num">{convertibleCount}</span> : null}
          </button>
          <button type="button" class="sb-nav-btn" onClick={() => onOpenHub('download')}>
            <IconDownload size={15} />
            <span>Download</span>
          </button>
          <button type="button" class="sb-nav-btn" onClick={() => onOpenHub('lab')}>
            <IconSpark size={15} />
            <span>Model Lab</span>
          </button>
        </div>

        {importJob.active ? (
          <button
            type="button"
            class="job-pill"
            onClick={() => onOpenHub(importJob.stage === 'convert' ? 'convert' : 'download')}
          >
            <div class="job-pill-hd">
              <span class="pulse-dot" aria-hidden="true" />
              <span class="job-pill-title">{importJob.file || 'Working…'}</span>
              <span class="num">{Math.round(importJob.pct)}%</span>
            </div>
            <svg class="mini-bar" viewBox="0 0 100 4" preserveAspectRatio="none" aria-hidden="true">
              <rect class="bar-bg" width="100" height="4" rx="2" />
              <rect class="bar-fill" width={Math.max(2, Math.min(100, importJob.pct))} height="4" rx="2" />
            </svg>
          </button>
        ) : null}
      </div>

      <div class="sb-sessions">
        <div class="sb-sec-hd">
          <span class="sb-sec-title">Sessions</span>
          <div class="sb-sec-btns">
            {currentSessionId && hasMessages ? (
              <button
                type="button"
                class="btn-ghost-xs"
                onClick={() => onSaveSession('', true)}
                disabled={busy}
                title="Update current saved session"
              >
                Update
              </button>
            ) : null}
            {hasMessages ? (
              <button
                type="button"
                class="btn-ghost-xs"
                onClick={() => setSaveOpen((v) => !v)}
                disabled={busy}
                aria-expanded={saveOpen}
              >
                <IconSave size={12} />
                <span>Save</span>
              </button>
            ) : null}
          </div>
        </div>

        {saveOpen ? (
          <form class="sb-save-form" onSubmit={submitSave}>
            <label class="sr-only" for="sess-title-in">Session title</label>
            <input
              id="sess-title-in"
              type="text"
              value={saveTitle}
              onInput={(e) => setSaveTitle((e.target as HTMLInputElement).value)}
              placeholder="e.g. Vulkan shader refactor"
            />
            <button type="submit" class="btn-sec-sm">Save session</button>
          </form>
        ) : null}

        {sessions.length > 3 ? (
          <div class="sb-search">
            <IconSearch size={14} />
            <label class="sr-only" for="sess-filter">Filter sessions</label>
            <input
              id="sess-filter"
              type="search"
              value={query}
              onInput={(e) => setQuery((e.target as HTMLInputElement).value)}
              placeholder="Filter sessions…"
            />
          </div>
        ) : null}

        <div class="sb-list">
          {filtered.length === 0 ? (
            <div class="sb-empty">
              {sessions.length === 0
                ? 'Saved chats store exact KV state on disk for instant resume.'
                : `No sessions match “${query}”.`}
            </div>
          ) : (
            filtered.map((s) => {
              const isCur = s.id === currentSessionId;
              const isConfirm = confirmDeleteId === s.id;
              const specBadge = (() => {
    const m = speculation?.active_mode;
    if (m === 'external_lm') return { label: 'External', accent: true };
    if (m === 'dflash') return { label: 'DFlash', accent: true };
    if (m === 'solospec') return { label: 'SoloSpec', accent: true };
    if (m === 'mtp') return { label: 'MTP', accent: false };
    if (m === 'copy') return { label: 'Copy', accent: false };
    return null;
  })();

  return (
                <div class={`sess-row ${isCur ? 'active' : ''}`} key={s.id}>
                  {isConfirm ? (
                    <div class="sess-confirm">
                      <span class="sess-confirm-txt">Delete “{s.title}”?</span>
                      <div class="sess-confirm-btns">
                        <button
                          type="button"
                          class="btn-danger-xs"
                          onClick={() => {
                            setConfirmDeleteId(null);
                            onDeleteSession(s.id);
                          }}
                        >
                          Delete session
                        </button>
                        <button
                          type="button"
                          class="btn-ghost-xs"
                          onClick={() => setConfirmDeleteId(null)}
                        >
                          Cancel
                        </button>
                      </div>
                    </div>
                  ) : (
                    <>
                      <button
                        type="button"
                        class="sess-load"
                        disabled={busy}
                        onClick={() => onLoadSession(s.id)}
                      >
                        <span class="sess-title">{s.title}</span>
                        <span class="sess-meta">
                          <span>{s.model}</span>
                          <span class="num">{s.tokens.toLocaleString()} tok</span>
                          <span>{fmtRelative(s.updated)}</span>
                        </span>
                      </button>
                      <button
                        type="button"
                        class="btn-icon-xs sess-del"
                        aria-label={`Delete session ${s.title}`}
                        onClick={() => setConfirmDeleteId(s.id)}
                      >
                        <IconTrash size={13} />
                      </button>
                    </>
                  )}
                </div>
              );
            })
          )}
        </div>
      </div>
    </aside>
  );
}
