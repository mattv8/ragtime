import {
  invokeDesktop as invoke,
  isPickerUnavailable,
  PICKER_UNAVAILABLE_MESSAGE,
} from '@/api/desktopTransport';
import { useEffect, useRef, useState } from 'react';
import { apiFetch } from '@/api/client';
import type { SearchMode } from '@/types';
import { SearchModeField } from './SearchModeField';
import '@/styles/desktop-folders.css';

interface FolderOptions {
  search_mode: SearchMode;
  include_code: boolean;
}

interface Folder extends FolderOptions {
  id: string;
  label: string;
  state: string;
  processed: number;
  skipped: number;
  total?: number;
  error?: string;
}

interface Match {
  grant_id: string;
  path: string;
  ordinal: number;
  content: string;
  score: number;
}

const base = '/desktop/folders';
const pollInterval = 1000;

function FolderSearchOptions({
  folder,
  options,
  disabled,
  onChange,
}: {
  folder?: Folder;
  options: FolderOptions;
  disabled: boolean;
  onChange: (options: FolderOptions) => void;
}) {
  const suffix = folder ? ` for ${folder.label}` : '';
  const changed =
    folder &&
    (options.search_mode !== (folder.search_mode ?? 'text') ||
      options.include_code !== (folder.include_code ?? false));
  return (
    <div data-folder-options={folder?.id ?? 'new'}>
      <SearchModeField
        id={`desktop-search-mode-${folder?.id ?? 'new'}`}
        label={`Search mode${suffix}`}
        mode={options.search_mode}
        provider="builtin"
        disabled={disabled}
        onChange={(search_mode) => onChange({ ...options, search_mode })}
      />
      <label
        className="toggle-container"
        style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-sm)' }}
      >
        <input
          type="checkbox"
          style={{ width: 'auto', margin: 0 }}
          checked={options.include_code}
          disabled={disabled}
          onChange={(event) => onChange({ ...options, include_code: event.target.checked })}
        />
        Include code files{suffix}
      </label>
      {changed && <p role="status">Scan to rebuild this local index with the new settings.</p>}
    </div>
  );
}

async function folderRequest(path: string, options?: RequestInit) {
  const response = await apiFetch(base + path, options);
  if (!response.ok) throw new Error('Folder request failed');
  return response;
}

async function postJson<T>(path: string, body: object): Promise<T> {
  const response = await folderRequest(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  return response.json();
}

function FolderSearch({ folders, resetKey }: { folders: Folder[]; resetKey: string }) {
  const [query, setQuery] = useState('');
  const [scope, setScope] = useState('');
  const [matches, setMatches] = useState<Match[]>();
  const [preview, setPreview] = useState<{ match: Match; content: string }>();
  const [loading, setLoading] = useState<'search' | 'preview'>();
  const [error, setError] = useState('');
  const generation = useRef(0);

  useEffect(() => {
    resetResults();
    setQuery('');
  }, [resetKey]);

  useEffect(() => {
    if (scope && !folders.some((folder) => folder.id === scope && folder.state !== 'reselect')) {
      setScope('');
      resetResults();
    }
  }, [folders, scope]);

  function resetResults() {
    generation.current++;
    setMatches(undefined);
    setPreview(undefined);
    setError('');
    setLoading(undefined);
  }

  async function search() {
    if (!query.trim() || loading === 'search') return;
    resetResults();
    const current = generation.current;
    setLoading('search');
    try {
      const results = await postJson<Match[]>('/search', {
        query: query.trim(),
        grant_id: scope || undefined,
      });
      if (current === generation.current) setMatches(results);
    } catch {
      if (current === generation.current)
        setError('Search failed. Check the folder status and try again.');
    } finally {
      if (current === generation.current) setLoading(undefined);
    }
  }

  async function showPreview(match: Match) {
    const current = ++generation.current;
    setPreview(undefined);
    setError('');
    setLoading('preview');
    try {
      const { content } = await postJson<{ content: string }>('/preview', {
        grant_id: match.grant_id,
        path: match.path,
      });
      if (current === generation.current) setPreview({ match, content });
    } catch {
      if (current === generation.current)
        setError('Could not preview this file. Scan the folder again.');
    } finally {
      if (current === generation.current) setLoading(undefined);
    }
  }

  return (
    <section id="desktop-folder-search" aria-labelledby="desktop-folder-search-title">
      <h2 id="desktop-folder-search-title">Search files</h2>
      <form
        id="desktop-folder-query"
        role="search"
        aria-label="Local files"
        onSubmit={(event) => {
          event.preventDefault();
          void search();
        }}
      >
        <select
          aria-label="Folder"
          value={scope}
          onChange={(event) => {
            resetResults();
            setScope(event.target.value);
          }}
        >
          <option value="">All folders</option>
          {folders.map((folder) => (
            <option key={folder.id} value={folder.id} disabled={folder.state === 'reselect'}>
              {folder.label}
              {folder.state === 'reselect' && ' (select again)'}
            </option>
          ))}
        </select>
        <input
          type="search"
          aria-label="Search files"
          placeholder="Search indexed text"
          value={query}
          onChange={(event) => {
            resetResults();
            setQuery(event.target.value);
          }}
        />
        <button className="btn btn-sm" disabled={!query.trim() || loading === 'search'}>
          Search
        </button>
      </form>
      <div role="status">
        {loading === 'preview' && 'Loading preview…'}
        {loading === 'search' && 'Searching…'}
        {!loading && matches && `Matches: ${matches.length}`}
      </div>
      {error && <p role="alert">{error}</p>}
      {!!matches?.length && (
        <ul id="desktop-folder-results">
          {matches.map((match) => {
            const key = JSON.stringify([match.grant_id, match.path, match.ordinal]);
            return (
              <li key={key} data-folder-result={key}>
                <button
                  type="button"
                  aria-expanded={preview?.match === match}
                  onClick={() => void showPreview(match)}
                >
                  {folders.find((folder) => folder.id === match.grant_id)?.label} / {match.path}
                </button>
                <p>{match.content}</p>
                {preview?.match === match && (
                  <pre id="desktop-folder-preview" tabIndex={0} aria-label="File preview">
                    {preview.content}
                  </pre>
                )}
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}

export function DesktopFolders() {
  const [folders, setFolders] = useState<Folder[]>();
  const [newOptions, setNewOptions] = useState<FolderOptions>({
    search_mode: 'hybrid',
    include_code: false,
  });
  const [edits, setEdits] = useState<Record<string, FolderOptions>>({});
  const [revision, setRevision] = useState(0);
  const [listFailed, setListFailed] = useState(false);
  const [actionError, setActionError] = useState('');
  const [actionStatus, setActionStatus] = useState('');
  const [busy, setBusy] = useState(false);
  const [confirmId, setConfirmId] = useState('');
  const [focusId, setFocusId] = useState('');
  const [selectionRevision, setSelectionRevision] = useState(0);
  const addButton = useRef<HTMLButtonElement>(null);
  const focusMoved = useRef(false);
  const listController = useRef<AbortController>();
  const reload = () => setRevision((value) => value + 1);

  useEffect(() => {
    if (!busy && focusId) {
      const action =
        focusId === 'add'
          ? addButton.current
          : document.getElementById(`desktop-folder-action-${focusId.slice(4)}`);
      if (
        !focusMoved.current &&
        (document.activeElement === document.body || document.activeElement === action)
      ) {
        (action ?? addButton.current)?.focus();
      }
      setFocusId('');
    }
  }, [busy, focusId, folders]);

  useEffect(() => {
    const controller = new AbortController();
    listController.current = controller;
    const { signal } = controller;
    let timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      if (signal.aborted) return;
      try {
        const response = await folderRequest('', { signal });
        const next: Folder[] = await response.json();
        if (signal.aborted) return;
        setFolders(next);
        setListFailed(false);
        if (next.some((folder) => folder.state === 'scanning'))
          timer = setTimeout(refresh, pollInterval);
      } catch {
        if (!signal.aborted) setListFailed(true);
      }
    }
    void refresh();
    return () => {
      controller.abort();
      listController.current?.abort();
      clearTimeout(timer);
    };
  }, [revision]);

  async function runAction(action: () => Promise<boolean>, failure: string) {
    setBusy(true);
    setActionError('');
    setActionStatus('');
    try {
      if (await action()) reload();
    } catch (error) {
      setActionError(isPickerUnavailable(error) ? PICKER_UNAVAILABLE_MESSAGE : failure);
    } finally {
      setBusy(false);
    }
  }

  function trackPickerFocus(button: HTMLElement | null) {
    focusMoved.current = false;
    const onFocus = (event: FocusEvent) => {
      if (event.target !== button) focusMoved.current = true;
    };
    document.addEventListener('focusin', onFocus);
    return () => document.removeEventListener('focusin', onFocus);
  }

  async function selectAgain(folder: Folder) {
    const stopTrackingFocus = trackPickerFocus(
      document.getElementById(`desktop-folder-action-${folder.id}`),
    );
    setBusy(true);
    setActionError('');
    setActionStatus('');
    try {
      if (await invoke<boolean>('desktop_pick_folder')) {
        setSelectionRevision((value) => value + 1);
        listController.current?.abort();
        const controller = new AbortController();
        listController.current = controller;
        const { signal } = controller;
        let next: Folder[];
        try {
          const response = await folderRequest('', { signal });
          next = await response.json();
        } catch {
          if (!signal.aborted) setListFailed(true);
          return;
        }
        if (signal.aborted) return;
        setFolders(next);
        setListFailed(false);
        setActionStatus('Folder list updated.');
        if (next.some((item) => item.state === 'scanning')) reload();
      }
    } catch (error) {
      setActionError(
        isPickerUnavailable(error)
          ? PICKER_UNAVAILABLE_MESSAGE
          : `Could not select ${folder.label} again. Check access and try again.`,
      );
    } finally {
      stopTrackingFocus();
      setFocusId(`row:${folder.id}`);
      setBusy(false);
    }
  }

  function changeFolder(folder: Folder, action: 'scan' | 'cancel' | 'remove') {
    const path = `/${encodeURIComponent(folder.id)}`;
    void runAction(
      async () => {
        if (action === 'remove') {
          await folderRequest(path, { method: 'DELETE' });
          setFolders((current) => current?.filter((item) => item.id !== folder.id));
          setConfirmId('');
          requestAnimationFrame(() => addButton.current?.focus());
        } else if (action === 'scan' && edits[folder.id]) {
          const options = edits[folder.id];
          const changes = {
            ...(options.search_mode !== folder.search_mode && { search_mode: options.search_mode }),
            ...(options.include_code !== folder.include_code && {
              include_code: options.include_code,
            }),
          };
          await folderRequest(`${path}/scan`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(changes),
          });
        } else {
          await folderRequest(`${path}/${action}`, { method: 'POST' });
        }
        if (action !== 'cancel')
          setEdits((current) => {
            const next = { ...current };
            delete next[folder.id];
            return next;
          });
        return true;
      },
      `Could not ${action === 'cancel' ? 'cancel the scan for' : action} ${folder.label}. Try again.`,
    );
  }

  return (
    <div id="desktop-folders">
      <section id="desktop-folder-grants" aria-labelledby="desktop-folders-title">
        <header id="desktop-folder-toolbar">
          <h2 id="desktop-folders-title">Local folders</h2>
          <button
            ref={addButton}
            className="btn btn-sm"
            disabled={busy}
            onClick={() =>
              void runAction(async () => {
                const stopTrackingFocus = trackPickerFocus(addButton.current);
                try {
                  const chosen = await invoke<boolean>('desktop_pick_folder', {
                    searchMode: newOptions.search_mode,
                    includeCode: newOptions.include_code,
                  });
                  if (chosen) setSelectionRevision((value) => value + 1);
                  return chosen;
                } finally {
                  stopTrackingFocus();
                  setFocusId('add');
                }
              }, 'Could not add the folder. Check access and try again.')
            }
          >
            Add a folder
          </button>
        </header>
        <p>Ragtime reads only folders you choose. Indexing and search stay on this computer.</p>
        <FolderSearchOptions options={newOptions} disabled={busy} onChange={setNewOptions} />
        {actionError && <p role="alert">{actionError}</p>}
        <p role="status" id="desktop-folder-action-status">
          {actionStatus}
        </p>
        {listFailed ? (
          <p role="alert">
            Could not refresh folders.{' '}
            <button className="btn btn-sm" onClick={reload}>
              Retry
            </button>
          </p>
        ) : !folders ? (
          <p role="status">Loading folders…</p>
        ) : (
          !folders.length && <p>Add a folder to start searching your files.</p>
        )}
        {!!folders?.length && (
          <ul id="desktop-folder-list">
            {folders.map((folder) => {
              const scanning = folder.state === 'scanning';
              const reselect = folder.state === 'reselect';
              const removeId = `desktop-folder-remove-${folder.id}`;
              const errorId = `desktop-folder-reason-${folder.id}`;
              function keepFolder() {
                setConfirmId('');
                document.getElementById(removeId)?.focus();
              }
              return (
                <li
                  key={folder.id}
                  data-folder-grant={folder.id}
                  data-folder-state={folder.state}
                  onKeyDown={(event) => {
                    if (event.key === 'Escape' && confirmId === folder.id) keepFolder();
                  }}
                >
                  <div>
                    <strong>{folder.label}</strong>
                    {reselect ? (
                      <p id={errorId} className="folder-reason">
                        {folder.error ||
                          "Ragtime can't confirm that this is the same folder. Select it again to keep using its index."}
                      </p>
                    ) : (
                      <>
                        <p>
                          {folder.state} · {folder.processed}
                          {folder.total != null && ` of ${folder.total}`} processed ·{' '}
                          {folder.skipped} skipped
                        </p>
                        {folder.error && <p role="alert">{folder.error}</p>}
                        <FolderSearchOptions
                          folder={folder}
                          disabled={busy || scanning}
                          options={
                            edits[folder.id] ?? {
                              search_mode: folder.search_mode ?? 'text',
                              include_code: folder.include_code ?? false,
                            }
                          }
                          onChange={(options) =>
                            setEdits((current) => ({ ...current, [folder.id]: options }))
                          }
                        />
                      </>
                    )}
                  </div>
                  <div
                    data-folder-actions={folder.id}
                    style={{ display: 'flex', flexWrap: 'wrap', gap: 'var(--space-sm)' }}
                  >
                    {reselect ? (
                      <button
                        id={`desktop-folder-action-${folder.id}`}
                        className="btn btn-sm"
                        disabled={busy}
                        aria-label={`Select again: ${folder.label}`}
                        aria-describedby={errorId}
                        onClick={() => void selectAgain(folder)}
                      >
                        Select again
                      </button>
                    ) : (
                      <button
                        id={`desktop-folder-action-${folder.id}`}
                        className="btn btn-sm"
                        disabled={busy}
                        aria-label={`${scanning ? 'Cancel scan for' : 'Scan'} ${folder.label}`}
                        onClick={() => changeFolder(folder, scanning ? 'cancel' : 'scan')}
                      >
                        {scanning ? 'Cancel scan' : 'Scan'}
                      </button>
                    )}
                    <button
                      id={removeId}
                      className="btn btn-sm"
                      disabled={busy}
                      aria-label={`Remove ${folder.label}`}
                      aria-expanded={confirmId === folder.id}
                      onClick={() => {
                        setActionError('');
                        setActionStatus('');
                        setConfirmId(confirmId === folder.id ? '' : folder.id);
                      }}
                    >
                      Remove
                    </button>
                  </div>
                  {confirmId === folder.id && (
                    <div
                      data-folder-confirm={folder.id}
                      role="group"
                      aria-label={`Remove ${folder.label}?`}
                      aria-describedby={`${removeId}-consequences`}
                    >
                      <p id={`${removeId}-consequences`}>
                        Removing access clears the folder index, not your files. Past messages and
                        backups may still contain file content.
                      </p>
                      <button className="btn btn-sm" disabled={busy} onClick={keepFolder}>
                        Keep folder
                      </button>
                      <button
                        className="btn btn-sm btn-danger"
                        disabled={busy}
                        onClick={() => changeFolder(folder, 'remove')}
                      >
                        Confirm removal
                      </button>
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
        )}
      </section>
      {!!folders?.length && (
        <FolderSearch
          resetKey={JSON.stringify([
            selectionRevision,
            folders.map((folder) => [folder.id, folder.state === 'reselect']).sort(),
          ])}
          folders={folders}
        />
      )}
    </div>
  );
}
