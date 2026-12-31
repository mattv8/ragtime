import { useEffect, useRef, useState, type KeyboardEvent } from 'react';
import { HardDrive } from 'lucide-react';
import {
  DesktopRequestError,
  type DesktopIndexSource,
  type DesktopSourceOptions,
} from '@/api/desktopIndexer';
import { formatSizeMB } from '@/utils/format';
import { IndexCard } from './IndexCard';
import { IndexingPill } from './IndexingPill';

export interface DesktopSourceCardProps {
  source: DesktopIndexSource;
  busy: boolean;
  onSearch?: (source: DesktopIndexSource, trigger: HTMLButtonElement) => void;
  onEdit?: (source: DesktopIndexSource) => void;
  onScanFolder: (
    source: DesktopIndexSource,
    changes?: Partial<DesktopSourceOptions>,
  ) => Promise<void> | void;
  onRefreshGit: (
    source: DesktopIndexSource,
    params?: Partial<DesktopSourceOptions> & { git_token?: string },
  ) => Promise<void>;
  onCancelScan: (source: DesktopIndexSource) => Promise<void> | void;
  onSelectAgain: (source: DesktopIndexSource) => Promise<void> | void;
  onRemove: (source: DesktopIndexSource) => Promise<void> | void;
}

type Drawer = 'remove' | 'token' | null;

/** Focuses the first listed control that exists and is enabled. */
function focusEnabled(ids: readonly string[]) {
  for (const id of ids) {
    const element = document.getElementById(id);
    if (element && !element.matches(':disabled')) {
      element.focus();
      return;
    }
  }
}

export function DesktopSourceCard({
  source,
  busy,
  onSearch,
  onEdit,
  onScanFolder,
  onRefreshGit,
  onCancelScan,
  onSelectAgain,
  onRemove,
}: DesktopSourceCardProps) {
  const isFolder = source.source_kind === 'folder';
  const scanning = source.state === 'scanning';
  const reselect = isFolder && source.state === 'reselect';
  const searchId = `desktop-search-${source.id}`;
  const editId = `desktop-edit-${source.id}`;
  const removeId = `desktop-remove-${source.id}`;
  const fetchId = `desktop-fetch-${source.id}`;
  const actionId = `desktop-folder-action-${source.id}`;
  const errorId = `desktop-folder-reason-${source.id}`;
  const tokenHelpId = `desktop-token-help-${source.id}`;
  const removeDescriptionId = `desktop-remove-desc-${source.id}`;
  const [drawer, setDrawer] = useState<Drawer>(null);
  const [token, setToken] = useState('');
  const [error, setError] = useState('');
  const [refreshing, setRefreshing] = useState(false);
  const [announcement, setAnnouncement] = useState('');
  const tokenRef = useRef<HTMLInputElement>(null);
  const previousState = useRef(source.state);

  useEffect(() => {
    if (drawer === 'token') tokenRef.current?.focus();
  }, [drawer]);
  useEffect(() => {
    if (previousState.current === 'scanning' && source.state === 'ready')
      setAnnouncement(`${source.label} indexing complete.`);
    else if (previousState.current === 'scanning' && source.state === 'error')
      setAnnouncement(`${source.label} indexing failed.`);
    else if (source.state === 'scanning' && previousState.current !== 'scanning')
      setAnnouncement(`${source.label} indexing started.`);
    previousState.current = source.state;
  }, [source.state, source.label]);

  const close = (focusId?: string) => {
    setToken('');
    setDrawer(null);
    if (focusId) document.getElementById(focusId)?.focus();
  };
  const escape = (event: KeyboardEvent, focusId: string) => {
    if (event.key === 'Escape') {
      event.stopPropagation();
      close(focusId);
    }
  };
  const refresh = async (gitToken?: string) => {
    setError('');
    setRefreshing(true);
    let succeeded = false;
    try {
      await onRefreshGit(source, gitToken ? { git_token: gitToken } : {});
      succeeded = true;
      setToken('');
      setDrawer(null);
    } catch (err) {
      if (err instanceof DesktopRequestError && (err.status === 401 || err.status === 403)) {
        setDrawer('token');
        if (gitToken) setError("That token didn't work. Check that it can read this repository.");
      } else {
        setError(err instanceof Error ? err.message : 'Could not refresh repository.');
      }
    } finally {
      setRefreshing(false);
    }
    // Runs after the pull button is re-enabled, so focus never lands on a disabled control.
    if (succeeded) requestAnimationFrame(() => focusEnabled([fetchId, searchId]));
  };
  const fetchGit = () => {
    setToken('');
    if (source.requires_token) {
      setDrawer('token');
    } else {
      void refresh();
    }
  };
  const scan = async () => {
    setError('');
    setRefreshing(true);
    try {
      await onScanFolder(source);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not scan folder.');
    } finally {
      setRefreshing(false);
    }
  };

  const metaPills = (
    <>
      {isFolder ? (
        <span className="meta-pill">In-place folder</span>
      ) : (
        <>
          {source.url && (
            <span className="meta-pill path" title={source.url}>
              {source.url}
            </span>
          )}
          {source.branch && <span className="meta-pill">{source.branch}</span>}
          {source.commit_sha && <span className="meta-pill">{source.commit_sha.slice(0, 7)}</span>}
        </>
      )}
      {typeof source.file_count === 'number' && (
        <span className="meta-pill">{source.file_count.toLocaleString()} files</span>
      )}
      {typeof source.chunk_count === 'number' && (
        <span className="meta-pill">{source.chunk_count.toLocaleString()} / 8,192 chunks</span>
      )}
      {typeof source.size_bytes === 'number' && source.size_bytes > 0 && (
        <span className="meta-pill">
          <HardDrive size={12} /> {formatSizeMB(source.size_bytes / (1024 * 1024))}
        </span>
      )}
      <span className="meta-pill">
        {source.search_mode === 'hybrid' ? 'Text & semantic' : 'Text only'}
      </span>
      {source.search_mode === 'hybrid' && source.semantic_available === false && (
        <span className="meta-pill warning">Embeddings pending</span>
      )}
      {source.include_code && <span className="meta-pill">Code included</span>}
      {source.exclude_patterns.length > 0 && (
        <span className="meta-pill">{source.exclude_patterns.length} exclusions</span>
      )}
      {source.skipped > 0 && <span className="meta-pill">{source.skipped} skipped</span>}
      {source.last_indexed_at && (
        <span className="meta-pill">
          Updated {new Date(source.last_indexed_at).toLocaleString()}
        </span>
      )}
      {scanning && (
        <IndexingPill
          activeJob={{
            status: 'indexing',
            progress_percent:
              source.total && source.total > 0 ? (source.processed / source.total) * 100 : 0,
          }}
        />
      )}
      {reselect && <span className="meta-pill warning">Select again to keep using</span>}
      {source.state === 'error' && <span className="meta-pill error">Scan failed</span>}
    </>
  );

  const primaryAction = reselect ? (
    <button
      type="button"
      className="btn btn-sm btn-primary"
      id={actionId}
      aria-label={`Select again: ${source.label}`}
      aria-describedby={errorId}
      disabled={busy}
      onClick={() => void onSelectAgain(source)}
    >
      Select again
    </button>
  ) : scanning ? (
    <button
      type="button"
      className="btn btn-sm"
      id={actionId}
      aria-label={`Cancel scan for ${source.label}`}
      disabled={busy}
      onClick={() => void onCancelScan(source)}
    >
      Cancel scan
    </button>
  ) : isFolder ? (
    <button
      type="button"
      className="btn btn-sm btn-primary"
      id={actionId}
      aria-label={`Re-Index ${source.label}`}
      disabled={busy || refreshing}
      onClick={() => void scan()}
    >
      Re-Index
    </button>
  ) : (
    <button
      type="button"
      className="btn btn-sm btn-primary"
      id={fetchId}
      aria-label={`Pull and re-index ${source.label}`}
      disabled={busy || refreshing}
      onClick={() => fetchGit()}
    >
      Pull &amp; Re-index
    </button>
  );

  const actions = (
    <div
      data-folder-actions={source.id}
      onKeyDown={(event) => {
        if (drawer === 'remove') escape(event, removeId);
        else if (drawer === 'token') escape(event, fetchId);
      }}
    >
      {!reselect && onSearch && (
        <button
          type="button"
          className="btn btn-sm btn-secondary"
          id={searchId}
          aria-label={`Search ${source.label}`}
          disabled={busy}
          onClick={(event) => onSearch(source, event.currentTarget)}
        >
          Search
        </button>
      )}
      {!reselect && (
        <button
          type="button"
          className="btn btn-sm btn-secondary"
          id={editId}
          aria-label={`Edit ${source.label}`}
          disabled={busy || scanning}
          onClick={() => onEdit?.(source)}
        >
          Edit
        </button>
      )}
      {primaryAction}
      <button
        type="button"
        className="btn btn-sm btn-secondary"
        id={removeId}
        aria-label={`Remove ${source.label}`}
        aria-expanded={drawer === 'remove'}
        disabled={busy}
        onClick={() => {
          setToken('');
          setDrawer(drawer === 'remove' ? null : 'remove');
        }}
      >
        Remove
      </button>
    </div>
  );

  return (
    <IndexCard
      as="li"
      className="filesystem-index-item"
      id={`desktop-source-${source.source_kind}-${source.id}`}
      title={source.label}
      dataAttributes={{
        'data-source-kind': source.source_kind,
        ...(isFolder
          ? { 'data-folder-grant': source.id, 'data-folder-state': source.state }
          : { 'data-git-source': source.id, 'data-git-state': source.state }),
      }}
      metaPills={metaPills}
      actions={actions}
    >
      {reselect && (
        <p id={errorId} className="folder-reason">
          {source.error ||
            "Ragtime can't confirm that this is the same folder. Select it again to keep using its index."}
        </p>
      )}
      {scanning && (
        <p
          className="desktop-source-progress"
          role="progressbar"
          aria-label={`${source.label} indexing progress`}
          aria-valuemin={source.total != null ? 0 : undefined}
          aria-valuemax={source.total ?? undefined}
          aria-valuenow={source.total != null ? source.processed : undefined}
        >
          {source.processed}
          {source.total != null ? ` of ${source.total}` : ''} files
        </p>
      )}
      <p role="status" aria-live="polite">
        {announcement}
      </p>
      {source.state === 'error' && source.error && <p role="alert">{source.error}</p>}
      {error && <p role="alert">{error}</p>}
      {drawer === 'token' && (
        <div data-git-token={source.id} onKeyDown={(event) => escape(event, fetchId)}>
          <label htmlFor={`desktop-token-${source.id}`}>Personal access token</label>
          <input
            ref={tokenRef}
            id={`desktop-token-${source.id}`}
            type="password"
            autoComplete="off"
            aria-describedby={tokenHelpId}
            disabled={refreshing}
            value={token}
            onChange={(event) => setToken(event.target.value)}
          />
          <p id={tokenHelpId}>
            This repository needs a read-only access token. Ragtime uses it for this fetch and
            doesn't save it.
          </p>
          <div className="wizard-actions">
            <button
              type="button"
              className="btn btn-sm btn-secondary"
              onClick={() => close(fetchId)}
            >
              Cancel
            </button>
            <button
              type="button"
              className="btn btn-sm btn-primary"
              disabled={busy || refreshing || !token}
              onClick={() => {
                const submitted = token;
                setToken('');
                void refresh(submitted);
              }}
            >
              {refreshing ? 'Fetching…' : 'Fetch with token'}
            </button>
          </div>
        </div>
      )}
      {drawer === 'remove' && (
        <div
          data-folder-confirm={source.id}
          role="group"
          aria-label={`Remove ${source.label}?`}
          onKeyDown={(event) => escape(event, removeId)}
        >
          <p id={removeDescriptionId}>
            {isFolder
              ? 'Removing access clears the search index, not your files on disk. Past messages and backups may still contain file content.'
              : 'Removing this repository deletes its local index and snapshot, not the remote repository. Past messages and backups may still contain file content.'}
          </p>
          <div className="wizard-actions">
            <button
              type="button"
              className="btn btn-sm btn-secondary"
              onClick={() => close(removeId)}
            >
              Keep {isFolder ? 'folder' : 'repository'}
            </button>
            <button
              type="button"
              className="btn btn-sm btn-danger"
              aria-describedby={removeDescriptionId}
              disabled={busy}
              onClick={() => void onRemove(source)}
            >
              Remove {isFolder ? 'folder' : 'repository'}
            </button>
          </div>
        </div>
      )}
    </IndexCard>
  );
}
