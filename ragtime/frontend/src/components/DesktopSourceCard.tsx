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
import { SearchModeField } from './SearchModeField';

export interface DesktopSourceCardProps {
  source: DesktopIndexSource;
  busy: boolean;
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

const patterns = (value: string) =>
  value
    .split(',')
    .map((part) => part.trim())
    .filter(Boolean);

export function DesktopSourceCard({
  source,
  busy,
  onScanFolder,
  onRefreshGit,
  onCancelScan,
  onSelectAgain,
  onRemove,
}: DesktopSourceCardProps) {
  const isFolder = source.source_kind === 'folder';
  const scanning = source.state === 'scanning';
  const reselect = isFolder && source.state === 'reselect';
  const editId = `desktop-edit-${source.id}`;
  const removeId = `desktop-remove-${source.id}`;
  const fetchId = `desktop-fetch-${source.id}`;
  const errorId = `desktop-folder-reason-${source.id}`;
  const tokenHelpId = `desktop-token-help-${source.id}`;
  const removeDescriptionId = `desktop-remove-desc-${source.id}`;
  const [drawer, setDrawer] = useState<'edit' | 'remove' | 'token' | null>(null);
  const [mode, setMode] = useState(source.search_mode);
  const [includeCode, setIncludeCode] = useState(source.include_code);
  const [includePatterns, setIncludePatterns] = useState(source.file_patterns.join(', '));
  const [excludePatterns, setExcludePatterns] = useState(source.exclude_patterns.join(', '));
  const [token, setToken] = useState('');
  const [tokenTrigger, setTokenTrigger] = useState(fetchId);
  const [pendingOptions, setPendingOptions] = useState<Partial<DesktopSourceOptions> | undefined>();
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
  const refresh = async (options?: Partial<DesktopSourceOptions>, gitToken?: string) => {
    setError('');
    setRefreshing(true);
    try {
      await onRefreshGit(source, { ...options, ...(gitToken ? { git_token: gitToken } : {}) });
      close(drawer === 'edit' ? editId : drawer === 'token' ? tokenTrigger : undefined);
    } catch (err) {
      if (err instanceof DesktopRequestError && (err.status === 401 || err.status === 403)) {
        setPendingOptions(options);
        setDrawer('token');
        if (gitToken) setError("That token didn't work. Check that it can read this repository.");
      } else {
        setError(err instanceof Error ? err.message : 'Could not refresh repository.');
      }
    } finally {
      setRefreshing(false);
    }
  };
  const fetchGit = (options?: Partial<DesktopSourceOptions>) => {
    setToken('');
    setTokenTrigger(options ? editId : fetchId);
    if (source.requires_token) {
      setPendingOptions(options);
      setDrawer('token');
    } else {
      void refresh(options);
    }
  };
  const openEdit = () => {
    if (drawer === 'edit') {
      close(editId);
      return;
    }
    setToken('');
    setMode(source.search_mode);
    setIncludeCode(source.include_code);
    setIncludePatterns(source.file_patterns.join(', '));
    setExcludePatterns(source.exclude_patterns.join(', '));
    setDrawer('edit');
  };
  const save = async () => {
    setError('');
    const options = {
      search_mode: mode,
      include_code: includeCode,
      file_patterns: patterns(includePatterns),
      exclude_patterns: patterns(excludePatterns),
    };
    if (!isFolder) {
      fetchGit(options);
      return;
    }
    try {
      await onScanFolder(source, options);
      close(editId);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not scan folder.');
    }
  };
  const scan = async () => {
    setError('');
    try {
      await onScanFolder(source);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not scan folder.');
    }
  };

  const metaPills = (
    <>
      <span className="meta-pill">{isFolder ? 'Local folder' : 'Git'}</span>
      {!isFolder && source.branch && <span className="meta-pill">{source.branch}</span>}
      {!isFolder && source.commit_sha && (
        <span className="meta-pill">{source.commit_sha.slice(0, 7)}</span>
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
  const actions = (
    <div
      data-folder-actions={source.id}
      onKeyDown={(event) => {
        if (drawer)
          escape(event, drawer === 'remove' ? removeId : drawer === 'edit' ? editId : tokenTrigger);
      }}
    >
      {!reselect && (
        <button
          type="button"
          className="btn btn-sm btn-secondary"
          id={editId}
          aria-label={`Edit ${source.label}`}
          aria-expanded={drawer === 'edit'}
          disabled={busy || scanning}
          onClick={openEdit}
        >
          Edit
        </button>
      )}
      {reselect ? (
        <button
          type="button"
          className="btn btn-sm btn-primary"
          id={`desktop-folder-action-${source.id}`}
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
          id={`desktop-folder-action-${source.id}`}
          aria-label={`Cancel scan for ${source.label}`}
          disabled={busy}
          onClick={() => void onCancelScan(source)}
        >
          Cancel scan
        </button>
      ) : (
        <button
          type="button"
          className="btn btn-sm btn-primary"
          id={isFolder ? undefined : fetchId}
          aria-label={isFolder ? `Scan ${source.label}` : `Fetch and re-index ${source.label}`}
          disabled={busy || refreshing}
          onClick={() => (isFolder ? void scan() : fetchGit())}
        >
          {isFolder ? 'Scan' : 'Fetch & re-index'}
        </button>
      )}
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
        <div data-git-token={source.id} onKeyDown={(event) => escape(event, tokenTrigger)}>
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
              onClick={() => close(tokenTrigger)}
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
                void refresh(pendingOptions, submitted);
              }}
            >
              {refreshing ? 'Fetching…' : 'Fetch with token'}
            </button>
          </div>
        </div>
      )}
      {drawer === 'edit' && (
        <div data-desktop-edit={source.id} onKeyDown={(event) => escape(event, editId)}>
          <SearchModeField
            id={`desktop-edit-mode-${source.id}`}
            provider="builtin"
            mode={mode}
            onChange={setMode}
            disabled={busy}
          />
          <label className="checkbox-label">
            <input
              type="checkbox"
              checked={includeCode}
              disabled={busy}
              onChange={(event) => setIncludeCode(event.target.checked)}
            />
            Include code files
          </label>
          <p>
            {isFolder
              ? "When included, code is searchable here only. Chats can't read code from local folders."
              : 'Code is searchable here and can be read by chats that use this repository.'}
          </p>
          <div className="form-group">
            <label htmlFor={`desktop-include-${source.id}`}>Include patterns</label>
            <input
              id={`desktop-include-${source.id}`}
              type="text"
              placeholder="docs/**, *.md (comma-separated)"
              value={includePatterns}
              disabled={busy}
              onChange={(event) => setIncludePatterns(event.target.value)}
            />
          </div>
          <div className="form-group">
            <label htmlFor={`desktop-exclude-${source.id}`}>Exclude patterns</label>
            <input
              id={`desktop-exclude-${source.id}`}
              type="text"
              placeholder="docs/**, *.md (comma-separated)"
              value={excludePatterns}
              disabled={busy}
              onChange={(event) => setExcludePatterns(event.target.value)}
            />
          </div>
          <div className="wizard-actions">
            <button
              type="button"
              className="btn btn-sm btn-secondary"
              onClick={() => close(editId)}
            >
              Cancel
            </button>
            <button
              type="button"
              className="btn btn-sm btn-primary"
              disabled={busy}
              onClick={() => void save()}
            >
              Save &amp; rescan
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
              ? 'Removing access clears the folder index, not your files. Past messages and backups may still contain file content.'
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
              Confirm removal
            </button>
          </div>
        </div>
      )}
    </IndexCard>
  );
}
