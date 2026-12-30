import {
  invokeDesktop as invoke,
  isPickerUnavailable,
  PICKER_UNAVAILABLE_MESSAGE,
} from '@/api/desktopTransport';
import { useCallback, useEffect, useRef, useState } from 'react';
import { HardDrive } from 'lucide-react';
import { formatSizeMB } from '@/utils/format';
import {
  analyzeFolderDraft,
  discardFolderDraft,
  pickFolderDraft,
  startFolderDraft,
  listDesktopFolders,
  listDesktopGitSources,
  scanDesktopFolder,
  refreshDesktopGitSource,
  cancelDesktopFolder,
  cancelDesktopGitSource,
  removeDesktopFolder,
  removeDesktopGitSource,
  fetchDesktopGitBranches,
  analyzeDesktopGitDraft,
  startDesktopGitDraft,
  discardDesktopGitDraft,
  type DesktopAnalysisResult,
  type DesktopFolderDraftSelection,
  type DesktopSourceOptions,
  type DesktopIndexSource,
} from '@/api/desktopIndexer';
import { SearchModeField } from './SearchModeField';
import { AnalysisStats } from './AnalysisStats';
import { FileTypeStatsTable } from './FileTypeStatsTable';
import { SuggestedExclusionsBanner } from './SuggestedExclusionsBanner';
import { WarningsBanner } from './WarningsBanner';
import { DesktopSourceCard } from './DesktopSourceCard';
import { DesktopSourceSearch } from './DesktopSourceSearch';
import { GitIndexWizard } from './GitIndexWizard';
import '@/styles/desktop-folders.css';

const pollInterval = 1000;
const addFolderFallback = 'Could not add the folder. Check access and try again.';

/** Tauri rejects with a plain string; only single-line, user-safe text is shown. */
function folderPickerMessage(error: unknown): string {
  if (typeof error === 'string' && error.trim() && !/[\r\n]|traceback|stack trace/i.test(error))
    return error.trim();
  if (error instanceof Error && error.message) return error.message;
  return addFolderFallback;
}

function FolderDraftWizard({
  draft,
  onClose,
  onStarted,
}: {
  draft: DesktopFolderDraftSelection;
  onClose: () => void;
  onStarted: (id: string) => void;
}) {
  const [options, setOptions] = useState<DesktopSourceOptions>({
    search_mode: 'hybrid',
    include_code: false,
    file_patterns: [],
    exclude_patterns: [],
  });
  const [include, setInclude] = useState('');
  const [exclude, setExclude] = useState('');
  const [result, setResult] = useState<DesktopAnalysisResult>();
  const [stale, setStale] = useState(false);
  const [applied, setApplied] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState('');
  const generation = useRef(0);
  const headingRef = useRef<HTMLHeadingElement>(null);
  const hasResult = Boolean(result);
  useEffect(() => {
    headingRef.current?.focus();
  }, [hasResult]);
  const analyze = useCallback(
    async (next: DesktopSourceOptions) => {
      const current = ++generation.current;
      setBusy(true);
      setError('');
      setStale(true);
      try {
        const analysis = await analyzeFolderDraft(draft.draft_id, next);
        if (generation.current === current) {
          setResult(analysis);
          setStale(false);
          setApplied(false);
        }
      } catch (err) {
        if (generation.current === current)
          setError(err instanceof Error ? err.message : 'Analysis failed.');
      } finally {
        if (generation.current === current) setBusy(false);
      }
    },
    [draft.draft_id],
  );
  useEffect(() => {
    const currentGeneration = generation;
    void analyze({
      search_mode: 'hybrid',
      include_code: false,
      file_patterns: [],
      exclude_patterns: [],
    });
    return () => {
      currentGeneration.current++;
    };
  }, [analyze]);
  const change = (next: DesktopSourceOptions) => {
    setOptions(next);
    setStale(true);
  };
  const cancel = () => {
    generation.current++;
    void discardFolderDraft(draft.draft_id).catch(() => {});
    onClose();
  };
  const start = async () => {
    if (!result || stale || busy || result.over_limit) return;
    setBusy(true);
    setError('');
    try {
      const source = await startFolderDraft(draft.draft_id, result.review_token, options);
      onStarted(source.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not start indexing.');
      setBusy(false);
    }
  };
  const patterns = (value: string) =>
    value
      .split(',')
      .map((item) => item.trim())
      .filter(Boolean);
  return (
    <section
      id="desktop-source-wizard"
      onKeyDown={(event) => {
        if (event.key === 'Escape') {
          event.stopPropagation();
          cancel();
        }
      }}
    >
      {!result ? (
        <>
          <h3 ref={headingRef} tabIndex={-1}>
            {error ? `Could not check ${draft.label}` : `Checking ${draft.label}…`}
          </h3>
          {busy && <p role="status">Scanning files…</p>}
        </>
      ) : (
        <>
          <h3 ref={headingRef} tabIndex={-1}>
            Review {draft.label}
          </h3>
          <WarningsBanner warnings={result.warnings} />
          <SuggestedExclusionsBanner
            exclusions={result.suggested_exclusions}
            applied={applied}
            onApply={() => {
              const exclusions = [
                ...new Set([...options.exclude_patterns, ...result.suggested_exclusions]),
              ];
              setExclude(exclusions.join(', '));
              change({ ...options, exclude_patterns: exclusions });
              setExpanded(true);
              setApplied(true);
            }}
          />
          <AnalysisStats result={result} chunkLimit={result.chunk_limit || 8192} />
          <FileTypeStatsTable stats={result.file_type_stats} maxRows={10} />
          <SearchModeField
            id="desktop-draft-search-mode"
            mode={options.search_mode}
            provider="builtin"
            disabled={busy}
            onChange={(search_mode) => change({ ...options, search_mode })}
          />
          <label className="checkbox-label">
            <input
              type="checkbox"
              checked={options.include_code}
              disabled={busy}
              onChange={(event) => change({ ...options, include_code: event.target.checked })}
            />{' '}
            Include code files
          </label>
          <p>
            When included, code is searchable here only. Chats can't read code from local folders.
          </p>
          <details
            data-desktop-filters
            open={expanded}
            onToggle={(event) => setExpanded(event.currentTarget.open)}
          >
            <summary>Advanced file filters</summary>
            <div className="form-group">
              <label htmlFor="desktop-draft-includes">Include patterns</label>
              <input
                id="desktop-draft-includes"
                type="text"
                placeholder="docs/**, *.md (comma-separated)"
                value={include}
                disabled={busy}
                onChange={(event) => {
                  setInclude(event.target.value);
                  change({ ...options, file_patterns: patterns(event.target.value) });
                }}
              />
            </div>
            <div className="form-group">
              <label htmlFor="desktop-draft-excludes">Exclude patterns</label>
              <input
                id="desktop-draft-excludes"
                type="text"
                placeholder="docs/**, *.md (comma-separated)"
                value={exclude}
                disabled={busy}
                onChange={(event) => {
                  setExclude(event.target.value);
                  change({ ...options, exclude_patterns: patterns(event.target.value) });
                }}
              />
            </div>
          </details>
          {busy && <p role="status">Analyzing…</p>}
          {!busy && stale && (
            <p role="status">Settings changed. Re-analyze before starting indexing.</p>
          )}
          {result.over_limit && (
            <p id="desktop-draft-over-limit" role="alert">
              This folder exceeds the 8,192-chunk limit. Exclude some files, then re-analyze.
            </p>
          )}
        </>
      )}
      {error && <p role="alert">{error}</p>}
      <div className="wizard-actions" data-wizard-actions>
        <button type="button" className="btn btn-secondary" onClick={cancel}>
          {result ? "Don't add" : 'Cancel'}
        </button>
        {(result || error) && (
          <button
            type="button"
            className="btn btn-secondary"
            disabled={busy}
            onClick={() => void analyze(options)}
          >
            Re-analyze
          </button>
        )}
        {result && (
          <button
            type="button"
            className="btn"
            disabled={busy || stale || result.over_limit}
            aria-describedby={result.over_limit ? 'desktop-draft-over-limit' : undefined}
            onClick={() => void start()}
          >
            Start indexing
          </button>
        )}
      </div>
    </section>
  );
}

export function DesktopFolders({ onOpenTools }: { onOpenTools?: () => void }) {
  const [sources, setSources] = useState<DesktopIndexSource[]>();
  const [gitState, setGitState] = useState<'unknown' | 'available' | 'missing'>('unknown');
  const [gitFailed, setGitFailed] = useState(false);
  const gitSourcesRef = useRef<DesktopIndexSource[]>([]);
  const [draft, setDraft] = useState<DesktopFolderDraftSelection>();
  const [showGitWizard, setShowGitWizard] = useState(false);
  const [revision, setRevision] = useState(0);
  const [selectionRevision, setSelectionRevision] = useState(0);
  const [listFailed, setListFailed] = useState(false);
  const [actionError, setActionError] = useState('');
  const [actionStatus, setActionStatus] = useState('');
  const [busy, setBusy] = useState(false);
  const [focusId, setFocusId] = useState('');
  const addButton = useRef<HTMLButtonElement>(null);
  const addGitButton = useRef<HTMLButtonElement>(null);
  const draftRef = useRef<DesktopFolderDraftSelection>();
  const pendingSourceFocus = useRef<string>();
  const focusMoved = useRef(false);
  const generation = useRef(0);
  useEffect(
    () => () => {
      if (draftRef.current) void discardFolderDraft(draftRef.current.draft_id).catch(() => {});
    },
    [],
  );
  useEffect(() => {
    if (pendingSourceFocus.current && sources) {
      const card = document.getElementById(`desktop-source-folder-${pendingSourceFocus.current}`);
      if (card) {
        card.setAttribute('tabindex', '-1');
        card.focus();
      } else {
        addButton.current?.focus();
      }
      pendingSourceFocus.current = undefined;
    }
  }, [sources]);
  const reload = () => {
    generation.current++;
    setRevision((value) => value + 1);
  };

  useEffect(() => {
    if (!busy && focusId) {
      const action =
        focusId === 'add'
          ? addButton.current
          : document.getElementById(`desktop-folder-action-${focusId}`);
      if (
        !focusMoved.current &&
        (document.activeElement === document.body || document.activeElement === action)
      ) {
        (action ?? addButton.current)?.focus();
      }
      setFocusId('');
    }
  }, [busy, focusId, sources]);

  useEffect(() => {
    const currentGeneration = generation;
    const current = ++currentGeneration.current;
    let timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      try {
        const [folders, git] = await Promise.all([
          listDesktopFolders()
            .then((value) => ({ value }))
            .catch(() => ({ value: null })),
          listDesktopGitSources()
            .then((value) => ({ value }))
            .catch(() => ({ value: null })),
        ]);
        if (currentGeneration.current !== current) return;
        if (git.value) {
          gitSourcesRef.current = git.value.sources;
          setGitState(git.value.git_available ? 'available' : 'missing');
          setGitFailed(false);
        } else {
          setGitFailed(true);
        }
        if (!folders.value) {
          setListFailed(true);
          return;
        }
        const next = [
          ...folders.value.map((folder) => ({
            ...folder,
            source_kind: 'folder' as const,
            search_mode: folder.search_mode ?? 'text',
            include_code: folder.include_code ?? false,
            file_patterns: folder.file_patterns ?? [],
            exclude_patterns: folder.exclude_patterns ?? [],
          })),
          ...gitSourcesRef.current,
        ];
        setSources(next);
        setListFailed(false);
        if (next.some((source) => source.state === 'scanning'))
          timer = setTimeout(refresh, pollInterval);
      } catch {
        if (currentGeneration.current === current) setListFailed(true);
      }
    }
    void refresh();
    return () => {
      currentGeneration.current++;
      clearTimeout(timer);
    };
  }, [revision]);

  function trackPickerFocus(button: HTMLElement | null) {
    focusMoved.current = false;
    const onFocus = (event: FocusEvent) => {
      if (event.target !== button) focusMoved.current = true;
    };
    document.addEventListener('focusin', onFocus);
    return () => document.removeEventListener('focusin', onFocus);
  }

  async function selectAgain(source: DesktopIndexSource) {
    const stopTrackingFocus = trackPickerFocus(
      document.getElementById(`desktop-folder-action-${source.id}`),
    );
    setBusy(true);
    setActionError('');
    setActionStatus('');
    try {
      if (await invoke<boolean>('desktop_pick_folder')) {
        setSelectionRevision((value) => value + 1);
        setActionStatus('Folder list updated.');
        reload();
      }
    } catch (error) {
      setActionError(
        isPickerUnavailable(error)
          ? PICKER_UNAVAILABLE_MESSAGE
          : `Could not select ${source.label} again. Check access and try again.`,
      );
    } finally {
      stopTrackingFocus();
      setFocusId(source.id);
      setBusy(false);
    }
  }

  async function addFolder() {
    const stopTrackingFocus = trackPickerFocus(addButton.current);
    setBusy(true);
    setActionError('');
    let opened = false;
    try {
      const chosen = await pickFolderDraft();
      if (chosen && typeof chosen.draft_id === 'string' && typeof chosen.label === 'string') {
        setShowGitWizard(false);
        draftRef.current = chosen;
        setDraft(chosen);
        opened = true;
      }
    } catch (error) {
      setActionError(
        isPickerUnavailable(error) ? PICKER_UNAVAILABLE_MESSAGE : folderPickerMessage(error),
      );
    } finally {
      stopTrackingFocus();
      if (!opened) setFocusId('add');
      setBusy(false);
    }
  }

  async function action(operation: () => Promise<unknown>, failure: string) {
    setBusy(true);
    setActionError('');
    try {
      await operation();
      reload();
    } catch {
      setActionError(failure);
      throw new Error(failure);
    } finally {
      setBusy(false);
    }
  }

  function selectionChanged() {
    setSelectionRevision((value) => value + 1);
    window.dispatchEvent(new Event('ragtime-desktop-tools-changed'));
    reload();
  }

  const gitAdapter = {
    gitAvailable: gitState !== 'missing',
    fetchBranches: fetchDesktopGitBranches,
    analyzeDraft: analyzeDesktopGitDraft,
    startDraft: startDesktopGitDraft,
    discardDraft: discardDesktopGitDraft,
  };
  const totalBytes = sources?.reduce((sum, source) => sum + (source.size_bytes ?? 0), 0) ?? 0;

  return (
    <>
      <section
        id="desktop-indexer-sources"
        className="card"
        aria-labelledby="desktop-folders-title"
      >
        <header id="desktop-folder-toolbar">
          <h2 id="desktop-folders-title">Indexed sources</h2>
          {totalBytes > 0 && (
            <span className="memory-badge">
              <HardDrive size={12} /> {formatSizeMB(totalBytes / (1024 * 1024))} indexed
            </span>
          )}
          <div className="desktop-toolbar-actions" data-toolbar-actions>
            <button
              ref={addButton}
              className="btn btn-sm"
              disabled={busy || Boolean(draft) || showGitWizard}
              onClick={() => void addFolder()}
            >
              Add a folder
            </button>
            <button
              ref={addGitButton}
              className="btn btn-sm"
              disabled={busy || Boolean(draft) || showGitWizard}
              onClick={() => {
                if (draft) void discardFolderDraft(draft.draft_id).catch(() => {});
                setDraft(undefined);
                setShowGitWizard(true);
              }}
            >
              Add Git repository
            </button>
          </div>
        </header>
        <p>
          Ragtime reads only the folders and repositories you add. Git repositories are downloaded
          from their host; indexing and search run on this computer. Choose which sources each chat
          can read with the wrench button in the chat composer
          {onOpenTools ? (
            <>
              {' '}
              (manage connections in{' '}
              <button type="button" className="btn-link" onClick={onOpenTools}>
                Tools
              </button>
              ).
            </>
          ) : (
            '.'
          )}
        </p>
        {draft && (
          <FolderDraftWizard
            key={draft.draft_id}
            draft={draft}
            onClose={() => {
              draftRef.current = undefined;
              setDraft(undefined);
              requestAnimationFrame(() => addButton.current?.focus());
            }}
            onStarted={(id) => {
              draftRef.current = undefined;
              pendingSourceFocus.current = id;
              setDraft(undefined);
              selectionChanged();
            }}
          />
        )}
        {showGitWizard && (
          <div id="desktop-source-wizard">
            <GitIndexWizard
              desktopAdapter={gitAdapter}
              onJobCreated={() => {
                setShowGitWizard(false);
                selectionChanged();
              }}
              onCancel={() => {
                setShowGitWizard(false);
                requestAnimationFrame(() => addGitButton.current?.focus());
              }}
            />
          </div>
        )}
        {actionError && <p role="alert">{actionError}</p>}
        {gitFailed && (
          <p role="alert">
            Could not refresh Git repositories.{' '}
            <button className="btn btn-sm" onClick={reload}>
              Retry
            </button>
          </p>
        )}
        <p role="status" id="desktop-folder-action-status">
          {actionStatus}
        </p>
        {listFailed ? (
          <p role="alert">
            Could not refresh local folders.{' '}
            <button className="btn btn-sm" onClick={reload}>
              Retry
            </button>
          </p>
        ) : !sources ? (
          <p role="status">Loading indexed sources…</p>
        ) : (
          !sources.length && <p>Add a folder or Git repository to start searching your files.</p>
        )}
        {!!sources?.length && (
          <ul id="desktop-folder-list">
            {sources.map((source) => (
              <DesktopSourceCard
                key={`${source.source_kind}:${source.id}`}
                source={source}
                busy={busy}
                onScanFolder={async (item, changes) => {
                  await scanDesktopFolder(item.id, changes);
                  reload();
                }}
                onRefreshGit={async (item, params) => {
                  await refreshDesktopGitSource(item.id, params ?? {});
                  reload();
                }}
                onCancelScan={async (item) =>
                  action(
                    () =>
                      item.source_kind === 'folder'
                        ? cancelDesktopFolder(item.id)
                        : cancelDesktopGitSource(item.id),
                    `Could not cancel the scan for ${item.label}. Try again.`,
                  ).catch(() => {})
                }
                onSelectAgain={selectAgain}
                onRemove={async (item) => {
                  await action(async () => {
                    if (item.source_kind === 'folder') await removeDesktopFolder(item.id);
                    else {
                      await removeDesktopGitSource(item.id);
                      gitSourcesRef.current = gitSourcesRef.current.filter(
                        (source) => source.id !== item.id,
                      );
                    }
                    setSources((current) =>
                      current?.filter(
                        (source) =>
                          source.id !== item.id || source.source_kind !== item.source_kind,
                      ),
                    );
                    setSelectionRevision((value) => value + 1);
                    window.dispatchEvent(new Event('ragtime-desktop-tools-changed'));
                    focusMoved.current = false;
                    setFocusId('add');
                  }, `Could not remove ${item.label}. Try again.`).catch(() => {});
                }}
              />
            ))}
          </ul>
        )}
      </section>
      <DesktopSourceSearch
        sources={sources ?? []}
        resetKey={JSON.stringify([
          selectionRevision,
          sources
            ?.map((source) => [source.source_kind, source.id, source.state === 'reselect'])
            .sort(),
        ])}
      />
    </>
  );
}
