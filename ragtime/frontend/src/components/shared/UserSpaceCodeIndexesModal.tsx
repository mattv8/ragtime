import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { RotateCcw } from 'lucide-react';

import { api } from '@/api/client';
import { useDialogFocusTrap } from '@/hooks/useDialogFocusTrap';
import type { SearchMode, UserSpaceCodeIndexAdminItem, UserSpaceCodeIndexJob } from '@/types';

import { DeleteConfirmButton } from '../DeleteConfirmButton';
import { SearchRebuild } from '../SearchModeField';
import { MiniLoadingSpinner } from './MiniLoadingSpinner';
import { ToastContainer, useToast } from './Toast';

const ACTIVE_INDEX_POLL_INTERVAL = 2000;

interface UserSpaceCodeIndexesModalProps {
  isOpen: boolean;
  onClose: () => void;
}

function formatDate(value: string | null): string {
  if (!value) return 'Never';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString();
}

function formatCount(value: number): string {
  return value.toLocaleString();
}

function clampProgressPercent(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(100, Math.round(value)));
}

function getUserSpaceCodePhaseText(phase: string | null | undefined): string {
  switch (phase) {
    case 'collecting':
      return 'Collecting files';
    case 'loading_files':
      return 'Loading files';
    case 'chunking':
      return 'Chunking';
    case 'embedding':
      return 'Embedding';
    case 'indexing_symbols':
      return 'Indexing symbols';
    case 'finalizing':
      return 'Finalizing';
    default:
      return 'Indexing';
  }
}

export function UserSpaceCodeIndexesModal({ isOpen, onClose }: UserSpaceCodeIndexesModalProps) {
  return isOpen ? <WorkspaceCodeIndexesDialog onClose={onClose} /> : null;
}

function WorkspaceCodeIndexesDialog({ onClose }: Pick<UserSpaceCodeIndexesModalProps, 'onClose'>) {
  const dialogRef = useRef<HTMLDivElement>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  useDialogFocusTrap(dialogRef, closeButtonRef, { onEscape: onClose });
  const [toasts, toast] = useToast();
  const [items, setItems] = useState<UserSpaceCodeIndexAdminItem[]>([]);
  const [jobs, setJobs] = useState<UserSpaceCodeIndexJob[]>([]);
  const [loading, setLoading] = useState(false);
  const [settingsLoading, setSettingsLoading] = useState(false);
  const [indexingEnabled, setIndexingEnabled] = useState(true);
  const [provider, setProvider] = useState<string>();
  const [editingWorkspace, setEditingWorkspace] = useState<string | null>(null);
  const [compactRows, setCompactRows] = useState(false);
  const [savingToggle, setSavingToggle] = useState(false);
  const [actionWorkspaceId, setActionWorkspaceId] = useState<string | null>(null);
  const [reconciling, setReconciling] = useState(false);

  const loadItems = useCallback(async () => {
    setLoading(true);
    try {
      const [rows, jobRows] = await Promise.all([
        api.listUserSpaceCodeIndexes(),
        api.listUserSpaceCodeIndexJobs(),
      ]);
      setItems(rows);
      setJobs(jobRows);
      setEditingWorkspace((id) => (rows.some((row) => row.workspace_id === id) ? id : null));
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to load code indexes');
    } finally {
      setLoading(false);
    }
  }, [toast]);

  const loadIndexingSetting = useCallback(async () => {
    setSettingsLoading(true);
    try {
      const { settings } = await api.getSettings();
      setProvider(settings.embedding_provider);
      setIndexingEnabled(settings.userspace_code_index_enabled ?? true);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to load code indexing setting');
    } finally {
      setSettingsLoading(false);
    }
  }, [toast]);

  useEffect(() => {
    void loadItems();
    void loadIndexingSetting();
  }, [loadIndexingSetting, loadItems]);

  useEffect(() => {
    const media = window.matchMedia?.('(max-width: 768px)');
    if (!media) return;
    const sync = () => setCompactRows(media.matches);
    sync();
    media.addEventListener('change', sync);
    return () => media.removeEventListener('change', sync);
  }, []);

  const sortedItems = useMemo(() => {
    return [...items].sort((a, b) => b.updated_at.localeCompare(a.updated_at));
  }, [items]);

  const latestJobsByWorkspace = useMemo(() => {
    const byWorkspace = new Map<string, UserSpaceCodeIndexJob>();
    for (const job of jobs) {
      const existing = byWorkspace.get(job.workspace_id);
      if (!existing || job.created_at.localeCompare(existing.created_at) > 0) {
        byWorkspace.set(job.workspace_id, job);
      }
    }
    return byWorkspace;
  }, [jobs]);

  const hasActiveIndexing = useMemo(() => {
    return (
      sortedItems.some((item) => ['pending', 'stale', 'indexing'].includes(item.status)) ||
      jobs.some((job) => job.status === 'pending' || job.status === 'indexing')
    );
  }, [jobs, sortedItems]);

  useEffect(() => {
    if (!hasActiveIndexing) return;
    const interval = setInterval(() => {
      void loadItems();
    }, ACTIVE_INDEX_POLL_INTERVAL);
    return () => clearInterval(interval);
  }, [hasActiveIndexing, loadItems]);

  const handleReindex = async (workspaceId: string, adoptMode?: SearchMode) => {
    if (!indexingEnabled) {
      toast.error('Enable User Space code indexing before scheduling reindex jobs');
      return;
    }
    setActionWorkspaceId(workspaceId);
    try {
      if (adoptMode) await api.reindexUserSpaceCodeIndex(workspaceId, adoptMode);
      else await api.reindexUserSpaceCodeIndex(workspaceId);
      if (adoptMode) setEditingWorkspace(null);
      toast.success('Workspace code index queued for reindexing');
      await loadItems();
    } catch (err) {
      if (adoptMode) throw err;
      toast.error(err instanceof Error ? err.message : 'Failed to queue reindex');
    } finally {
      setActionWorkspaceId(null);
    }
  };

  const handleDelete = async (workspaceId: string) => {
    setActionWorkspaceId(workspaceId);
    try {
      await api.deleteUserSpaceCodeIndex(workspaceId);
      setItems((current) => current.filter((item) => item.workspace_id !== workspaceId));
      toast.success('Workspace code index deleted');
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to delete code index');
    } finally {
      setActionWorkspaceId(null);
    }
  };

  const handleReconcile = async () => {
    if (!indexingEnabled) {
      toast.error('Enable User Space code indexing before indexing workspaces');
      return;
    }
    setReconciling(true);
    try {
      const result = await api.reconcileUserSpaceCodeIndexes();
      toast.success(
        `${result.scheduled_count.toLocaleString()} workspace index reconciliation job(s) scheduled`,
      );
      await loadItems();
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to reconcile code indexes');
    } finally {
      setReconciling(false);
    }
  };

  const handleToggleIndexing = async (enabled: boolean) => {
    setSavingToggle(true);
    try {
      const updated = await api.updateSettings({ userspace_code_index_enabled: enabled });
      setEditingWorkspace(null);
      setIndexingEnabled(updated.userspace_code_index_enabled ?? enabled);
      toast.success(
        enabled ? 'User Space code indexing enabled' : 'User Space code indexing disabled',
      );
      if (enabled) {
        await loadItems();
      }
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to update code indexing setting');
    } finally {
      setSavingToggle(false);
    }
  };

  const reconcileLabel =
    sortedItems.length === 0 ? 'Index all workspaces' : 'Reconcile all workspaces now';
  const rowLabel = (label: string) => (compactRows ? <strong>{label}:</strong> : null);

  return (
    <div id="workspace-code-indexes-modal" className="modal-overlay" onClick={onClose}>
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="workspace-code-indexes-title"
        className="modal-content modal-large"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="modal-header">
          <h3 id="workspace-code-indexes-title">User Space Code Indexes</h3>
          <button
            ref={closeButtonRef}
            type="button"
            aria-label="Close User Space Code Indexes"
            className="modal-close"
            onClick={onClose}
          >
            &times;
          </button>
        </div>
        <div className="modal-body">
          <p className="field-help" style={{ margin: '0 0 0.75rem 0' }}>
            Hidden per-workspace indexes power code search inside User Space conversations. They are
            separate from normal document indexes and tool selection.
          </p>

          <div className="form-group" style={{ marginBottom: 12 }}>
            <label
              className="chat-toggle-control"
              style={{ display: 'flex', alignItems: 'center', gap: 8 }}
            >
              <span className="toggle-switch">
                <input
                  type="checkbox"
                  checked={indexingEnabled}
                  disabled={settingsLoading || savingToggle || actionWorkspaceId !== null}
                  onChange={(event) => void handleToggleIndexing(event.target.checked)}
                />
                <span className="toggle-slider"></span>
              </span>
              <span>
                Enable User Space code indexing
                {savingToggle && <span className="muted"> Saving...</span>}
              </span>
            </label>
            <p className="field-help">
              When disabled, Ragtime stops creating and updating User Space code indexes. Existing
              indexes remain available for deletion and are not removed automatically.
            </p>
          </div>

          {indexingEnabled && (
            <div className="form-actions" style={{ borderTop: 'none', paddingTop: 0, gap: 8 }}>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={handleReconcile}
                disabled={reconciling || loading}
              >
                {reconciling ? (
                  <MiniLoadingSpinner variant="icon" size={12} />
                ) : (
                  <RotateCcw size={13} />
                )}
                {reconcileLabel}
              </button>
            </div>
          )}

          {loading && sortedItems.length === 0 ? (
            <p className="userspace-muted">Loading code indexes...</p>
          ) : sortedItems.length === 0 ? (
            <p className="userspace-muted">No workspace code indexes have been created yet.</p>
          ) : (
            <div className="jobs-table-wrapper">
              <table
                id="workspace-code-indexes"
                className="jobs-table"
                style={{ whiteSpace: 'nowrap' }}
              >
                <thead>
                  <tr>
                    <th>Workspace</th>
                    <th>Status</th>
                    <th>Files</th>
                    <th>Chunks</th>
                    <th>Symbols</th>
                    <th>Dirty</th>
                    <th>Progress</th>
                    <th>Last Indexed</th>
                    <th>Last Reconciled</th>
                    <th>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {sortedItems.map((item) => {
                    const isBusy = actionWorkspaceId === item.workspace_id;
                    const editing = editingWorkspace === item.workspace_id;
                    const latestJob = latestJobsByWorkspace.get(item.workspace_id) ?? null;
                    const activeStatus =
                      latestJob && ['pending', 'indexing'].includes(latestJob.status)
                        ? latestJob.status
                        : ['pending', 'stale', 'indexing'].includes(item.status)
                          ? item.status === 'indexing'
                            ? 'indexing'
                            : 'pending'
                          : null;
                    const activeProgressPercent = activeStatus
                      ? clampProgressPercent(latestJob?.progress_percent ?? 0)
                      : null;
                    return (
                      <tr key={item.workspace_id} data-workspace-index={item.workspace_id}>
                        <td
                          style={{
                            gridColumn: '1 / -1',
                            flexDirection: 'column',
                            alignItems: 'stretch',
                            whiteSpace: 'normal',
                            overflowWrap: 'anywhere',
                          }}
                        >
                          <strong>{item.workspace_name}</strong>
                          <div style={{ width: '19rem', maxWidth: '100%' }}>
                            <SearchRebuild
                              key={indexingEnabled ? 'enabled' : 'disabled'}
                              id={`workspace-search-mode-${item.workspace_id}`}
                              mode={item.search_mode}
                              provider={provider}
                              disabled={
                                isBusy ||
                                !indexingEnabled ||
                                savingToggle ||
                                settingsLoading ||
                                (editingWorkspace !== null && !editing) ||
                                Boolean(activeStatus)
                              }
                              onEditingChange={(open) =>
                                setEditingWorkspace(open ? item.workspace_id : null)
                              }
                              onRebuild={(mode) => handleReindex(item.workspace_id, mode)}
                            />
                          </div>
                          {item.last_error && (
                            <div className="field-error" style={{ marginTop: 4 }}>
                              {item.last_error}
                            </div>
                          )}
                        </td>
                        <td>
                          {rowLabel('Status')}
                          {item.status}
                        </td>
                        <td>
                          {rowLabel('Files')}
                          {formatCount(item.file_count)}
                        </td>
                        <td>
                          {rowLabel('Chunks')}
                          {formatCount(item.chunk_count)}
                        </td>
                        <td>
                          {rowLabel('Symbols')}
                          {formatCount(item.symbol_count)}
                        </td>
                        <td>
                          {rowLabel('Dirty')}
                          {formatCount(item.dirty_path_count)}
                        </td>
                        <td className="progress-cell">
                          {rowLabel('Progress')}
                          {activeStatus === 'pending' ? (
                            <span className="progress-pending">
                              {latestJob?.status === 'pending' && latestJob.waiting_for_job_id
                                ? `Waiting for ${latestJob.waiting_for_job_id} to finish`
                                : 'Waiting...'}
                            </span>
                          ) : activeStatus === 'indexing' && activeProgressPercent !== null ? (
                            <div className="progress-container">
                              <div
                                className="progress-bar"
                                role="progressbar"
                                aria-label={`${item.workspace_name} indexing progress`}
                                aria-valuemin={0}
                                aria-valuemax={100}
                                aria-valuenow={activeProgressPercent}
                              >
                                <div
                                  className="progress-fill"
                                  style={{ width: `${activeProgressPercent}%` }}
                                />
                              </div>
                              <div className="progress-details">
                                <span className="progress-phase">
                                  {getUserSpaceCodePhaseText(latestJob?.phase)}{' '}
                                  {activeProgressPercent}%
                                </span>
                                {latestJob && (
                                  <span className="progress-stats">
                                    {['embedding', 'indexing_symbols', 'finalizing'].includes(
                                      latestJob.phase ?? '',
                                    ) && latestJob.total_chunks > 0
                                      ? `${formatCount(latestJob.processed_chunks)} / ${formatCount(latestJob.total_chunks)} chunks`
                                      : `${formatCount(latestJob.processed_files)} / ${formatCount(latestJob.total_files)} files`}
                                  </span>
                                )}
                              </div>
                            </div>
                          ) : latestJob?.status === 'completed' ? (
                            <span className="progress-complete">
                              {formatCount(latestJob.total_files)} files,{' '}
                              {formatCount(latestJob.total_chunks)} chunks
                            </span>
                          ) : latestJob?.status === 'failed' ? (
                            <span className="progress-failed">Failed</span>
                          ) : (
                            <span className="progress-failed">--</span>
                          )}
                          {latestJob && !activeStatus && latestJob.status !== 'completed' && (
                            <div className="muted" style={{ fontSize: '0.8em', marginTop: 2 }}>
                              {formatCount(latestJob.processed_files)} /{' '}
                              {formatCount(latestJob.total_files)} files
                            </div>
                          )}
                          {activeStatus === 'indexing' && latestJob?.current_file && (
                            <div className="muted" style={{ fontSize: '0.8em', marginTop: 2 }}>
                              {latestJob.current_file}
                            </div>
                          )}
                        </td>
                        <td style={{ gridColumn: '1 / -1' }}>
                          {rowLabel('Last indexed')}
                          {formatDate(item.last_indexed_at)}
                        </td>
                        <td style={{ gridColumn: '1 / -1' }}>
                          {rowLabel('Last reconciled')}
                          {formatDate(item.last_reconciled_at)}
                        </td>
                        <td>
                          {!editing && (
                            <div style={{ display: 'flex', gap: 6, flexWrap: 'nowrap' }}>
                              <button
                                type="button"
                                className="btn btn-secondary btn-sm"
                                title="Reindex with current search settings"
                                onClick={() => void handleReindex(item.workspace_id)}
                                disabled={isBusy || !indexingEnabled || Boolean(activeStatus)}
                              >
                                {isBusy ? (
                                  <MiniLoadingSpinner variant="icon" size={12} />
                                ) : (
                                  <RotateCcw size={13} />
                                )}
                                Reindex
                              </button>
                              <DeleteConfirmButton
                                onDelete={() => void handleDelete(item.workspace_id)}
                                disabled={actionWorkspaceId !== null && !isBusy}
                                deleting={isBusy}
                                buttonText="Delete index"
                              />
                            </div>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
        <ToastContainer toasts={toasts} onDismiss={toast.dismiss} />
      </div>
    </div>
  );
}
