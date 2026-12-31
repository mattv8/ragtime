import {
  invokeDesktop as invoke,
  isPickerUnavailable,
  PICKER_UNAVAILABLE_MESSAGE,
} from '@/api/desktopTransport';
import { useEffect, useRef, useState } from 'react';
import { HardDrive } from 'lucide-react';
import { formatSizeMB } from '@/utils/format';
import {
  analyzeDesktopGitDraft,
  analyzeDesktopGitSource,
  discardDesktopGitDraft,
  discardFolderDraft,
  fetchDesktopGitBranches,
  pickFolderDraft,
  refreshDesktopGitSource,
  startDesktopGitDraft,
  type DesktopIndexSource,
} from '@/api/desktopIndexer';
import { useDesktopSources } from '@/hooks/useDesktopSources';
import { DesktopFolderWizard, type DesktopFolderWizardMode } from './DesktopFolderWizard';
import { DesktopSourceCard } from './DesktopSourceCard';
import { DesktopSourceSearchDialog } from './DesktopSourceSearch';
import { GitIndexWizard } from './GitIndexWizard';
import { IndexSectionHeader } from './IndexSectionHeader';
import '@/styles/desktop-folders.css';

const addFolderFallback = 'Could not add the folder. Check access and try again.';

const addFolderId = 'desktop-add-folder';
const folderTitleId = 'desktop-folders-title';
const addGitId = 'desktop-add-git';
const gitTitleId = 'desktop-git-title';

/** Tauri rejects with a plain string; only single-line, user-safe text is shown. */
function folderPickerMessage(error: unknown): string {
  if (typeof error === 'string' && error.trim() && !/[\r\n]|traceback|stack trace/i.test(error))
    return error.trim();
  if (error instanceof Error && error.message) return error.message;
  return addFolderFallback;
}

type GitWizardMode = { mode: 'create' } | { mode: 'edit'; source: DesktopIndexSource };

/**
 * Focuses the first listed element that exists and is enabled. Disabled controls are skipped,
 * and a non-focusable container such as a card gets tabindex -1 so it can take focus.
 */
function focusFirst(ids: readonly string[]) {
  for (const id of ids) {
    const element = id ? document.getElementById(id) : null;
    if (!element || element.matches(':disabled')) continue;
    if (element.tabIndex === -1 && !element.hasAttribute('tabindex'))
      element.setAttribute('tabindex', '-1');
    element.focus();
    return;
  }
}

/** Returns a stop function that reports whether focus moved to another element meanwhile. */
function trackPickerFocus(button: HTMLElement | null) {
  let moved = false;
  const onFocusIn = (event: FocusEvent) => {
    if (event.target !== button) moved = true;
  };
  document.addEventListener('focusin', onFocusIn);
  return () => {
    document.removeEventListener('focusin', onFocusIn);
    return moved;
  };
}

function sizeBadge(bytes: number) {
  if (bytes <= 0) return undefined;
  return (
    <span className="memory-badge" title="Index size on this computer">
      <HardDrive size={12} /> {formatSizeMB(bytes / (1024 * 1024))}
    </span>
  );
}

export function DesktopFolders({ onOpenTools }: { onOpenTools?: () => void }) {
  const {
    folderSources,
    gitSources,
    allSources,
    gitState,
    foldersFailed,
    gitFailed,
    busy,
    folderActionError,
    gitActionError,
    actionStatus,
    selectionRevision,
    settledRevision,
    setFolderActionError,
    setActionStatus,
    reload,
    notifyToolsChanged,
    scanFolder,
    refreshGit,
    cancelScan,
    removeSource,
  } = useDesktopSources();
  const [gitWizard, setGitWizard] = useState<GitWizardMode | null>(null);
  const [folderWizard, setFolderWizard] = useState<DesktopFolderWizardMode | null>(null);
  const [gitSubmitting, setGitSubmitting] = useState(false);
  const [folderSubmitting, setFolderSubmitting] = useState(false);
  const [pickingFolder, setPickingFolder] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);
  const [searchScope, setSearchScope] = useState('');
  const searchTriggerRef = useRef<HTMLElement | null>(null);
  const mountedRef = useRef(false);
  const addGitButton = useRef<HTMLButtonElement>(null);
  const addFolderButton = useRef<HTMLButtonElement>(null);
  /** Focus targets, in order, to restore once the native picker closes without a change */
  const focusAfterPicker = useRef<string[] | null>(null);
  /** Focus targets, in order, to restore once the next list reload settles */
  const focusAfterList = useRef<string[] | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    if (pickingFolder || !focusAfterPicker.current) return;
    focusFirst(focusAfterPicker.current);
    focusAfterPicker.current = null;
  }, [pickingFolder]);

  useEffect(() => {
    if (!focusAfterList.current) return;
    focusFirst(focusAfterList.current);
    // Cleared after one settled reload, so a later background poll never steals focus.
    focusAfterList.current = null;
  }, [settledRevision]);

  function closeGitWizard() {
    const id = gitWizard?.mode === 'edit' ? gitWizard.source.id : '';
    setGitWizard(null);
    setGitSubmitting(false);
    requestAnimationFrame(() => focusFirst([id ? `desktop-edit-${id}` : '', addGitId, gitTitleId]));
  }

  function closeFolderWizard() {
    const id = folderWizard?.mode === 'edit' ? folderWizard.source.id : '';
    setFolderWizard(null);
    setFolderSubmitting(false);
    requestAnimationFrame(() =>
      focusFirst([id ? `desktop-edit-${id}` : '', addFolderId, folderTitleId]),
    );
  }

  async function addFolder() {
    const stopTracking = trackPickerFocus(addFolderButton.current);
    setPickingFolder(true);
    setFolderActionError('');
    let opened = false;
    try {
      const chosen = await pickFolderDraft();
      if (!mountedRef.current) {
        // The panel closed while the picker was open, so nothing can review this draft.
        if (chosen && typeof chosen.draft_id === 'string')
          void discardFolderDraft(chosen.draft_id).catch(() => {});
        return;
      }
      if (chosen && typeof chosen.draft_id === 'string' && typeof chosen.label === 'string') {
        opened = true;
        setFolderWizard({ mode: 'draft', draft: chosen });
      }
    } catch (error) {
      setFolderActionError(
        isPickerUnavailable(error) ? PICKER_UNAVAILABLE_MESSAGE : folderPickerMessage(error),
      );
    } finally {
      const moved = stopTracking();
      setPickingFolder(false);
      if (!opened && !moved) focusAfterPicker.current = [addFolderId, folderTitleId];
    }
  }

  async function selectAgain(source: DesktopIndexSource) {
    const actionId = `desktop-folder-action-${source.id}`;
    const stopTracking = trackPickerFocus(document.getElementById(actionId));
    setPickingFolder(true);
    setFolderActionError('');
    setActionStatus('');
    let selected = false;
    try {
      selected = Boolean(await invoke<boolean>('desktop_pick_folder'));
      if (selected) setActionStatus('Folder list updated.');
    } catch (error) {
      setFolderActionError(
        isPickerUnavailable(error)
          ? PICKER_UNAVAILABLE_MESSAGE
          : `Could not select ${source.label} again. Check access and try again.`,
      );
    } finally {
      const moved = stopTracking();
      setPickingFolder(false);
      if (!moved) {
        const targets = [actionId, addFolderId, folderTitleId];
        if (selected) focusAfterList.current = targets;
        else focusAfterPicker.current = targets;
      }
      if (selected) notifyToolsChanged();
    }
  }

  async function handleRemove(source: DesktopIndexSource) {
    await removeSource(source);
    requestAnimationFrame(() => {
      if (document.getElementById(`desktop-source-${source.source_kind}-${source.id}`)) return;
      focusFirst(
        source.source_kind === 'git' ? [addGitId, gitTitleId] : [addFolderId, folderTitleId],
      );
    });
  }

  function handleOpenSearch(source: DesktopIndexSource, trigger: HTMLButtonElement) {
    searchTriggerRef.current = trigger;
    setSearchScope(`${source.source_kind}:${source.id}`);
    setSearchOpen(true);
  }

  const gitBytes = gitSources?.reduce((sum, source) => sum + (source.size_bytes ?? 0), 0) ?? 0;
  const folderBytes =
    folderSources?.reduce((sum, source) => sum + (source.size_bytes ?? 0), 0) ?? 0;
  const pickerBusy = busy || pickingFolder;

  const renderCard = (source: DesktopIndexSource, onEdit: (item: DesktopIndexSource) => void) => (
    <DesktopSourceCard
      key={`${source.source_kind}:${source.id}`}
      source={source}
      busy={pickerBusy}
      onSearch={handleOpenSearch}
      onEdit={onEdit}
      onScanFolder={scanFolder}
      onRefreshGit={refreshGit}
      onCancelScan={cancelScan}
      onSelectAgain={selectAgain}
      onRemove={handleRemove}
    />
  );

  return (
    <>
      <section
        id="desktop-git-sources"
        className="card"
        aria-labelledby="desktop-git-title"
        onKeyDown={(event) => {
          if (event.key !== 'Escape' || gitWizard === null || gitSubmitting) return;
          if (event.target instanceof Element && event.target.closest('#desktop-git-wizard'))
            return;
          closeGitWizard();
        }}
      >
        <IndexSectionHeader
          title="Git Repositories"
          headingId={gitTitleId}
          badge={sizeBadge(gitBytes)}
          isExpanded={gitWizard !== null}
          onAction={() => (gitWizard ? closeGitWizard() : setGitWizard({ mode: 'create' }))}
          actionLabel="Add Git Repository"
          closeLabel={
            gitWizard?.mode === 'edit'
              ? `Close Edit ${gitWizard.source.label}`
              : 'Close Add Git Repository'
          }
          actionButtonId={addGitId}
          actionButtonRef={addGitButton}
          actionDisabled={gitSubmitting || (gitWizard === null && gitState === 'missing')}
          actionDescribedBy={
            gitWizard === null && gitState === 'missing' ? 'desktop-git-missing-notice' : undefined
          }
        />
        {gitActionError && <p role="alert">{gitActionError}</p>}
        {gitWizard ? (
          <div id="desktop-git-wizard">
            <GitIndexWizard
              key={gitWizard.mode === 'edit' ? `edit:${gitWizard.source.id}` : 'create'}
              desktopAdapter={{
                gitAvailable: gitState !== 'missing',
                fetchBranches: fetchDesktopGitBranches,
                analyzeDraft: analyzeDesktopGitDraft,
                startDraft: startDesktopGitDraft,
                discardDraft: discardDesktopGitDraft,
                editSource: gitWizard.mode === 'edit' ? gitWizard.source : null,
                analyzeSource: analyzeDesktopGitSource,
                saveSource: refreshDesktopGitSource,
                onBusyChange: setGitSubmitting,
              }}
              onJobCreated={() => {
                setGitWizard(null);
                setGitSubmitting(false);
                notifyToolsChanged();
                requestAnimationFrame(() => focusFirst([addGitId, gitTitleId]));
              }}
              onConfigSaved={() => {
                const id = gitWizard.mode === 'edit' ? gitWizard.source.id : '';
                setGitWizard(null);
                setGitSubmitting(false);
                focusAfterList.current = [`desktop-source-git-${id}`, addGitId, gitTitleId];
                reload();
              }}
              onCancel={closeGitWizard}
            />
          </div>
        ) : (
          <>
            <p className="section-description">
              Ragtime downloads a snapshot of each repository and indexes it on this computer.
              Choose what each chat can read with the wrench button in the composer
              {onOpenTools ? (
                <>
                  {' '}
                  (manage connections in{' '}
                  <button type="button" className="btn-link" onClick={onOpenTools}>
                    Tools
                  </button>
                  )
                </>
              ) : null}
              .
            </p>
            {gitState === 'missing' && (
              <p id="desktop-git-missing-notice" role="status" className="folder-reason">
                Git 2.31 or later is not installed on this computer. Install Git to add or refresh
                repositories.
              </p>
            )}
            {gitFailed && (
              <div className="error-banner" role="alert">
                <span>Could not refresh Git repositories.</span>
                <button type="button" className="btn btn-sm btn-secondary" onClick={reload}>
                  Retry
                </button>
              </div>
            )}
            {!gitSources && !gitFailed && <div className="empty-state">Loading...</div>}
            {gitSources && gitSources.length === 0 && (
              <div className="empty-state">
                <p>No Git repositories configured yet.</p>
                <p className="muted">
                  Choose &quot;Add Git Repository&quot; to index an HTTPS repository on this
                  computer.
                </p>
              </div>
            )}
            {gitSources && gitSources.length > 0 && (
              <ul id="desktop-git-list" className="desktop-index-list">
                {gitSources.map((source) =>
                  renderCard(source, (item) => setGitWizard({ mode: 'edit', source: item })),
                )}
              </ul>
            )}
          </>
        )}
      </section>

      <section
        id="desktop-local-folders"
        className="card filesystem-index-panel"
        aria-labelledby={folderTitleId}
        onKeyDown={(event) => {
          if (event.key !== 'Escape' || folderWizard === null || folderSubmitting) return;
          if (event.target instanceof Element && event.target.closest('#desktop-folder-wizard'))
            return;
          closeFolderWizard();
        }}
      >
        <IndexSectionHeader
          title="Local Folders"
          headingId={folderTitleId}
          badge={sizeBadge(folderBytes)}
          isExpanded={folderWizard !== null}
          onAction={() => (folderWizard ? closeFolderWizard() : void addFolder())}
          actionLabel="Add Local Folder"
          closeLabel={
            folderWizard?.mode === 'edit'
              ? `Close Edit ${folderWizard.source.label}`
              : 'Close Add Local Folder'
          }
          actionButtonId={addFolderId}
          actionButtonRef={addFolderButton}
          actionDisabled={(folderWizard === null && pickerBusy) || folderSubmitting}
        />
        {folderActionError && <p role="alert">{folderActionError}</p>}
        {folderWizard ? (
          <DesktopFolderWizard
            key={
              folderWizard.mode === 'draft'
                ? `draft:${folderWizard.draft.draft_id}`
                : `edit:${folderWizard.source.id}`
            }
            target={folderWizard}
            onSubmittingChange={setFolderSubmitting}
            onCancel={closeFolderWizard}
            onStarted={(id) => {
              setFolderWizard(null);
              setFolderSubmitting(false);
              focusAfterList.current = [`desktop-source-folder-${id}`, addFolderId, folderTitleId];
              notifyToolsChanged();
            }}
            onSaved={(id) => {
              setFolderWizard(null);
              setFolderSubmitting(false);
              focusAfterList.current = [`desktop-source-folder-${id}`, addFolderId, folderTitleId];
              reload();
            }}
          />
        ) : (
          <>
            <p className="section-description">
              Ragtime reads these folders where they are and doesn&apos;t copy your files. The
              search index stores extracted text on this computer. Choose what each chat can read
              with the wrench button in the composer.
            </p>
            <p role="status" id="desktop-folder-action-status">
              {actionStatus}
            </p>
            {foldersFailed && (
              <div className="error-banner" role="alert">
                <span>Could not refresh local folders.</span>
                <button type="button" className="btn btn-sm btn-secondary" onClick={reload}>
                  Retry
                </button>
              </div>
            )}
            {!folderSources && !foldersFailed && <div className="empty-state">Loading...</div>}
            {folderSources && folderSources.length === 0 && (
              <div className="empty-state">
                <p>No local folders configured yet.</p>
                <p className="muted">
                  Choose &quot;Add Local Folder&quot; to pick a folder on this computer.
                </p>
              </div>
            )}
            {folderSources && folderSources.length > 0 && (
              <ul id="desktop-folder-list" className="desktop-index-list">
                {folderSources.map((source) =>
                  renderCard(source, (item) => setFolderWizard({ mode: 'edit', source: item })),
                )}
              </ul>
            )}
          </>
        )}
      </section>

      <DesktopSourceSearchDialog
        isOpen={searchOpen}
        initialScope={searchScope}
        returnFocusRef={searchTriggerRef}
        sources={allSources}
        resetKey={JSON.stringify([
          selectionRevision,
          allSources
            .map((source) => [source.source_kind, source.id, source.state === 'reselect'])
            .sort(),
        ])}
        onClose={() => setSearchOpen(false)}
      />
    </>
  );
}
