import { useEffect, useRef, useState } from 'react';
import { HardDrive, MemoryStick, GitCommitHorizontal, AlertTriangle } from 'lucide-react';
import { api } from '@/api';
import { formatSizeMB } from '@/utils';
import {
  formatAccessSummaryPill,
  summarizeDraftAccessPolicy,
  toToolAccessGroupOptions,
  toToolAccessUserOptions,
} from '@/utils/toolAccessOptions';
import type {
  AccessSummaryMode,
  ImportFaissIndexResponse,
  IndexInfo,
  IndexJob,
  RepoVisibilityResponse,
  IndexLoadingDetail,
  ToolAccessPolicy,
} from '@/types';
import { GitIndexWizard } from './GitIndexWizard';
import { UploadForm } from './UploadForm';
import { ImportFaissForm } from './ImportFaissForm';
import { IndexCard } from './IndexCard';
import { DeleteConfirmButton } from './DeleteConfirmButton';
import { IndexSectionHeader } from './IndexSectionHeader';
import { IndexingPill } from './IndexingPill';
import { isGitAuthenticationError, useGitTokenValidation } from './gitTokenValidation';
import { ToolAccessModal } from './ToolAccessModal';
import type { ToolAccessGroupOption, ToolAccessUserOption } from './ToolAccessEditor';
import { ToastContainer, useToast } from './shared/Toast';

interface IndexesListProps {
  indexes: IndexInfo[];
  jobs?: IndexJob[];
  loading: boolean;
  error: string | null;
  onDelete: () => void;
  onToggle?: () => void;
  onDescriptionUpdate?: () => void;
  onJobCreated?: () => void;
  /** When true, hide search weight controls (not used in aggregate mode) */
  aggregateSearch?: boolean;
  /** Embedding dimensions for memory calculation (from app settings) */
  embeddingDimensions?: number | null;
  /** Called when user wants to navigate to settings */
  onNavigateToSettings?: () => void;
  /** When false, hide the per-index Access control and summary pill (e.g. Desktop) */
  allowUserAccessControl?: boolean;
}

type SourceType = 'upload' | 'git' | 'import';

interface WeightModalProps {
  index: IndexInfo;
  onSave: (name: string, weight: number) => Promise<void>;
  onClose: () => void;
  saving: boolean;
}

function EditWeightModal({ index, onSave, onClose, saving }: WeightModalProps) {
  const [weight, setWeight] = useState(index.search_weight);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const clampedWeight = Math.max(0, Math.min(10, weight));
    await onSave(index.name, clampedWeight);
  };

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()} style={{ maxWidth: '400px' }}>
        <div className="modal-header">
          <h3>Search Weight: {index.name}</h3>
          <button className="modal-close" onClick={onClose}>
            &times;
          </button>
        </div>
        <form onSubmit={handleSubmit}>
          <div className="modal-body">
            <p
              style={{ fontSize: '0.9rem', color: 'var(--color-text-muted)', marginBottom: '16px' }}
            >
              Search weight influences how the AI prioritizes results from this index relative to
              others.
            </p>
            <div style={{ marginBottom: '16px' }}>
              <label style={{ display: 'block', marginBottom: '8px' }}>
                Weight: <strong>{weight.toFixed(1)}</strong>
              </label>
              <input
                type="range"
                min="0"
                max="10"
                step="0.1"
                value={weight}
                onChange={(e) => setWeight(parseFloat(e.target.value))}
                style={{ width: '100%' }}
                disabled={saving}
              />
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  fontSize: '0.75rem',
                  color: 'var(--color-text-muted)',
                }}
              >
                <span>0 (lowest)</span>
                <span>1 (default)</span>
                <span>10 (highest)</span>
              </div>
            </div>
            <div
              style={{
                fontSize: '0.85rem',
                color: 'var(--color-text-muted)',
                background: 'var(--color-bg-tertiary)',
                padding: '12px',
                borderRadius: '6px',
              }}
            >
              <div>
                <strong>1.0</strong> = Default/equal weighting
              </div>
              <div>
                <strong>&gt;1.0</strong> = Higher priority (preferred by AI)
              </div>
              <div>
                <strong>&lt;1.0</strong> = Lower priority
              </div>
              <div>
                <strong>0.0</strong> = Deprioritized (still searchable)
              </div>
            </div>
          </div>
          <div className="modal-footer">
            <button type="button" className="btn btn-secondary" onClick={onClose} disabled={saving}>
              Cancel
            </button>
            <button type="submit" className="btn" disabled={saving}>
              {saving ? 'Saving...' : 'Save'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}

export function IndexesList({
  indexes,
  jobs = [],
  loading,
  error,
  onDelete,
  onToggle,
  onDescriptionUpdate,
  onJobCreated,
  aggregateSearch = true,
  embeddingDimensions,
  onNavigateToSettings,
  allowUserAccessControl = true,
}: IndexesListProps) {
  const [deleting, setDeleting] = useState<string | null>(null);
  const [toasts, toast] = useToast();

  // Document index access modal state
  const [accessModalIndex, setAccessModalIndex] = useState<IndexInfo | null>(null);
  const [accessPolicy, setAccessPolicy] = useState<ToolAccessPolicy | null>(null);
  const [accessUserOptions, setAccessUserOptions] = useState<ToolAccessUserOption[]>([]);
  const [accessGroupOptions, setAccessGroupOptions] = useState<ToolAccessGroupOption[]>([]);
  const [accessLoading, setAccessLoading] = useState(false);
  const [accessLoadError, setAccessLoadError] = useState<string | null>(null);
  const [accessSaving, setAccessSaving] = useState(false);
  // Invalidates in-flight policy loads when the modal is closed, saved, or reopened.
  const accessLoadSeqRef = useRef(0);
  const [localSummaryOverrides, setLocalSummaryOverrides] = useState<
    Record<string, AccessSummaryMode>
  >({});
  const [_toggling, setToggling] = useState<string | null>(null);
  // editingIndex removed in favor of inline editing
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [archiveMaxTotalSizeBytes, setArchiveMaxTotalSizeBytes] = useState<number | null>(null);
  const [archiveMaxFileCount, setArchiveMaxFileCount] = useState<number | null>(null);

  useEffect(() => {
    api
      .getSettings()
      .then((response) => {
        const s = response.settings;
        if (s.archive_max_total_size_bytes != null)
          setArchiveMaxTotalSizeBytes(s.archive_max_total_size_bytes);
        if (s.archive_max_file_count != null) setArchiveMaxFileCount(s.archive_max_file_count);
      })
      .catch(() => {
        // Silently fail
      });
  }, []);

  // Index memory info from health endpoint
  const [indexMemoryMap, setIndexMemoryMap] = useState<Map<string, IndexLoadingDetail>>(new Map());

  // Weight modal state
  const [weightEditIndex, setWeightEditIndex] = useState<IndexInfo | null>(null);
  const [savingWeight, setSavingWeight] = useState(false);

  // Reindex modal state
  const [reindexingIndex, setReindexingIndex] = useState<IndexInfo | null>(null);
  const [reindexToken, setReindexToken] = useState('');
  const [reindexing, setReindexing] = useState(false);
  const [reindexVisibility, setReindexVisibility] = useState<RepoVisibilityResponse | null>(null);
  const [checkingReindexVisibility, setCheckingReindexVisibility] = useState(false);
  const [reindexAuthFailure, setReindexAuthFailure] = useState<string | null>(null);
  const reindexTokenValidation = useGitTokenValidation(
    reindexingIndex?.source || '',
    reindexingIndex?.name,
  );
  const isSshReindexUrl = /^git@[^:]+:[^/]+\/[^/]+(?:\.git)?$/.test(reindexingIndex?.source || '');
  const reindexTokenBlocked =
    (Boolean(reindexToken.trim()) && reindexTokenValidation.state !== 'valid') ||
    (!isSshReindexUrl &&
      Boolean(reindexAuthFailure || reindexVisibility?.needs_token) &&
      !reindexToken.trim());

  const closeReindexModal = () => {
    setReindexingIndex(null);
    setReindexToken('');
    setReindexVisibility(null);
    setReindexAuthFailure(null);
    reindexTokenValidation.invalidate();
  };

  // Download state
  const [downloading, setDownloading] = useState<string | null>(null);

  // Create wizard state
  const [showCreateWizard, setShowCreateWizard] = useState(false);
  const [activeSource, setActiveSource] = useState<SourceType>('git');
  const [recoverName, setRecoverName] = useState<string | null>(null);

  // Git index edit state
  const [editingGitIndex, setEditingGitIndex] = useState<IndexInfo | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);

  // Fetch index memory info from health endpoint
  useEffect(() => {
    const fetchIndexMemory = async () => {
      try {
        const health = await api.getHealth();
        if (health.index_details) {
          const map = new Map<string, IndexLoadingDetail>();
          for (const detail of health.index_details) {
            map.set(detail.name, detail);
          }
          setIndexMemoryMap(map);
        }
      } catch {
        // Silently ignore - memory info is supplementary
      }
    };
    fetchIndexMemory();
    // Re-fetch when indexes change
  }, [indexes]);

  // Calculate total memory for enabled indexes using health data
  const calculateTotalMemory = (): { total: number; enabled: number } | null => {
    if (indexMemoryMap.size === 0) {
      // Fallback to embedding dimensions calculation if no health data
      if (!embeddingDimensions || embeddingDimensions <= 0) return null;

      let totalChunks = 0;
      let enabledChunks = 0;

      for (const idx of indexes) {
        totalChunks += idx.chunk_count;
        if (idx.enabled) {
          enabledChunks += idx.chunk_count;
        }
      }

      const bytesPerChunk = embeddingDimensions * 4 * 1.1;
      const totalMb = (totalChunks * bytesPerChunk) / (1024 * 1024);
      const enabledMb = (enabledChunks * bytesPerChunk) / (1024 * 1024);

      return { total: totalMb, enabled: enabledMb };
    }

    // Use actual memory from health endpoint
    let totalMb = 0;
    let enabledMb = 0;

    for (const idx of indexes) {
      const detail = indexMemoryMap.get(idx.name);
      const sizeMb = detail?.size_mb ?? 0;
      totalMb += sizeMb;
      if (idx.enabled) {
        enabledMb += sizeMb;
      }
    }

    return { total: totalMb, enabled: enabledMb };
  };

  // Get per-index memory from health endpoint
  const getIndexMemory = (indexName: string): number | null => {
    const detail = indexMemoryMap.get(indexName);
    return detail?.size_mb ?? null;
  };

  // Get per-index load error from health endpoint
  const getIndexLoadError = (indexName: string): string | null => {
    const detail = indexMemoryMap.get(indexName);
    if (detail?.status === 'error' && detail?.error) {
      return detail.error;
    }
    return null;
  };

  const memoryEstimate = calculateTotalMemory();

  // Check repo visibility when reindex modal opens
  useEffect(() => {
    if (!reindexingIndex?.source) {
      setReindexVisibility(null);
      return;
    }

    let cancelled = false;
    const checkVisibility = async () => {
      setCheckingReindexVisibility(true);
      try {
        const result = await api.checkRepoVisibility({
          git_url: reindexingIndex.source!,
          index_name: reindexingIndex.name,
        });
        if (!cancelled) setReindexVisibility(result);
      } catch {
        // Fallback to has_stored_token if check fails
        if (!cancelled)
          setReindexVisibility({
            visibility: 'error',
            has_stored_token: reindexingIndex.has_stored_token,
            needs_token: !reindexingIndex.has_stored_token,
            message: 'Could not check repository visibility',
          });
      } finally {
        if (!cancelled) setCheckingReindexVisibility(false);
      }
    };

    void checkVisibility();
    return () => {
      cancelled = true;
    };
  }, [reindexingIndex?.source, reindexingIndex?.name, reindexingIndex?.has_stored_token]);

  const handleCancelWizard = () => {
    setRecoverName(null);
    setShowCreateWizard(false);
  };

  const handleGitJobCreated = () => {
    onJobCreated?.();
  };

  const handleCompletedCreate = () => {
    setRecoverName(null);
    setShowCreateWizard(false);
    onJobCreated?.();
  };

  const handleImportedFaiss = (result: ImportFaissIndexResponse) => {
    onJobCreated?.();
    if (result.loaded === true) {
      setShowCreateWizard(false);
    }
  };

  const handleDeleteIndex = async (name: string) => {
    setDeleting(name);
    try {
      await api.deleteIndex(name);
      onDelete();
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Delete failed');
      setTimeout(() => setErrorMessage(null), 5000);
    } finally {
      setDeleting(null);
    }
  };

  const handleToggle = async (name: string, currentEnabled: boolean, hasError: boolean) => {
    setToggling(name);
    try {
      // If index has error, we're retrying load - always enable it
      const newEnabled = hasError ? true : !currentEnabled;
      await api.toggleIndex(name, newEnabled);

      // Refetch health data to get updated load status
      // This is important after retrying a failed load
      try {
        const health = await api.getHealth();
        if (health.index_details) {
          const map = new Map<string, IndexLoadingDetail>();
          for (const detail of health.index_details) {
            map.set(detail.name, detail);
          }
          setIndexMemoryMap(map);
        }
      } catch {
        // Silently ignore - will be updated on next poll
      }

      onToggle?.();
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Toggle failed');
      setTimeout(() => setErrorMessage(null), 5000);
    } finally {
      setToggling(null);
    }
  };

  const handleSaveDescription = async (name: string, description: string) => {
    try {
      await api.updateIndexDescription(name, description);
      onDescriptionUpdate?.();
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Save failed');
      setTimeout(() => setErrorMessage(null), 5000);
      throw err; // Re-throw to let InlineEdit know it failed
    }
  };

  const handleRename = async (currentName: string, newName: string) => {
    try {
      await api.renameIndex(currentName, newName);
      // Trigger list refresh - onToggle does this in App.tsx
      onToggle?.();
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Rename failed');
      setTimeout(() => setErrorMessage(null), 5000);
      throw err;
    }
  };

  const handleSaveWeight = async (name: string, weight: number) => {
    setSavingWeight(true);
    try {
      await api.updateIndexWeight(name, weight);
      setWeightEditIndex(null);
      onToggle?.(); // Refresh index list
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Failed to update weight');
      setTimeout(() => setErrorMessage(null), 5000);
    } finally {
      setSavingWeight(false);
    }
  };

  const loadAccessPolicy = async (index: IndexInfo) => {
    const seq = ++accessLoadSeqRef.current;
    setAccessLoading(true);
    setAccessLoadError(null);
    setAccessPolicy(null);
    try {
      const [policy, users, groups] = await Promise.all([
        api.getIndexAccessPolicy(index.name),
        api.listUsers(),
        api.listAuthGroups(),
      ]);
      if (accessLoadSeqRef.current !== seq) return;
      setAccessPolicy(policy);
      setAccessUserOptions(toToolAccessUserOptions(users));
      setAccessGroupOptions(toToolAccessGroupOptions(groups));
    } catch (err) {
      if (accessLoadSeqRef.current !== seq) return;
      setAccessLoadError(err instanceof Error ? err.message : 'Failed to load index access');
    } finally {
      if (accessLoadSeqRef.current === seq) setAccessLoading(false);
    }
  };

  const handleOpenAccess = (index: IndexInfo) => {
    setAccessModalIndex(index);
    void loadAccessPolicy(index);
  };

  const closeAccessModal = () => {
    if (accessSaving) return;
    accessLoadSeqRef.current += 1;
    setAccessModalIndex(null);
    setAccessPolicy(null);
    setAccessLoadError(null);
    setAccessLoading(false);
  };

  const handleSaveAccess = async (policy: ToolAccessPolicy) => {
    if (!accessModalIndex) return;
    const index = accessModalIndex;
    setAccessSaving(true);
    try {
      const savedPolicy = await api.updateIndexAccessPolicy(index.name, policy);
      setLocalSummaryOverrides((prev) => ({
        ...prev,
        [index.name]: summarizeDraftAccessPolicy(savedPolicy),
      }));
      toast.success(`Access updated for ${index.display_name || index.name}`);
      accessLoadSeqRef.current += 1;
      setAccessModalIndex(null);
      setAccessPolicy(null);
    } finally {
      setAccessSaving(false);
    }
  };

  const handleReindex = async () => {
    if (!reindexingIndex) return;
    if (reindexTokenBlocked) {
      setReindexAuthFailure(
        reindexToken.trim()
          ? 'Check the replacement token before re-indexing.'
          : 'A replacement token is required to restore repository access.',
      );
      return;
    }

    setReindexing(true);
    try {
      await api.reindexFromGit(reindexingIndex.name, reindexToken || undefined);
      closeReindexModal();
      onJobCreated?.();
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Reindex failed';
      if (isGitAuthenticationError(message) && !isSshReindexUrl) {
        setReindexAuthFailure(
          'Repository authentication failed. Provide and check a replacement token, then try again.',
        );
      } else {
        setErrorMessage(message);
      }
      if (!isGitAuthenticationError(message) || isSshReindexUrl)
        setTimeout(() => setErrorMessage(null), 5000);
    } finally {
      setReindexing(false);
    }
  };

  const handleRetryIndex = async (idx: IndexInfo) => {
    // Find the failed job for this index
    const failedJob = jobs?.find(
      (j) => j.name === idx.name && (j.status === 'failed' || j.status === 'interrupted'),
    );
    if (!failedJob) {
      setErrorMessage('No failed job found for this index');
      setTimeout(() => setErrorMessage(null), 5000);
      return;
    }

    setReindexing(true);
    try {
      await api.retryJob(failedJob.id, reindexToken || undefined);
      onJobCreated?.();
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Retry failed';
      setErrorMessage(message);
      setTimeout(() => setErrorMessage(null), 5000);
    } finally {
      setReindexing(false);
    }
  };

  const handleDownload = async (name: string) => {
    setDownloading(name);
    try {
      await api.downloadIndex(name);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Download failed');
      setTimeout(() => setErrorMessage(null), 5000);
    } finally {
      setDownloading(null);
    }
  };

  return (
    <div className="card">
      <IndexSectionHeader
        title="Document Indexes"
        badge={
          memoryEstimate && indexes.length > 0 ? (
            <span
              className="memory-badge"
              title={`${formatSizeMB(memoryEstimate.enabled)} loaded / ${formatSizeMB(memoryEstimate.total)} total`}
            >
              {formatSizeMB(memoryEstimate.enabled)}
              {memoryEstimate.enabled !== memoryEstimate.total && (
                <span className="memory-total"> / {formatSizeMB(memoryEstimate.total)}</span>
              )}
            </span>
          ) : undefined
        }
        isExpanded={showCreateWizard}
        onAction={() => {
          setRecoverName(null);
          if (showCreateWizard) {
            setShowCreateWizard(false);
          } else {
            setActiveSource('git');
            setShowCreateWizard(true);
          }
        }}
        actionLabel="Add Document Index"
      />

      <p className="section-description">
        FAISS-based indexes created from uploaded archives or Git repositories. Used for document
        search and RAG context retrieval.
      </p>

      {/* Create Wizard */}
      {showCreateWizard && (
        <div className="create-wizard">
          <div className="wizard-header">
            <div className="wizard-tabs">
              <button
                type="button"
                className={`wizard-tab ${activeSource === 'git' ? 'active' : ''}`}
                onClick={() => setActiveSource('git')}
                disabled={isAnalyzing}
              >
                Git Repository
              </button>
              <button
                type="button"
                className={`wizard-tab ${activeSource === 'upload' ? 'active' : ''}`}
                onClick={() => setActiveSource('upload')}
                disabled={isAnalyzing}
              >
                Upload Archive
              </button>
              <button
                type="button"
                className={`wizard-tab ${activeSource === 'import' ? 'active' : ''}`}
                onClick={() => setActiveSource('import')}
                disabled={isAnalyzing}
              >
                Import FAISS
              </button>
            </div>
          </div>

          {/* Help text explaining the difference */}
          <p
            className="field-help"
            style={{
              marginTop: '0.5rem',
              marginBottom: '1rem',
              padding: '0.75rem',
              backgroundColor: 'var(--color-surface)',
              borderRadius: '4px',
            }}
          >
            {activeSource === 'git' ? (
              <>
                <strong>Git Repository:</strong> Clone from GitHub or GitLab. Supports automatic
                updates via "Pull & Re-index" to keep your index current with the latest changes.
              </>
            ) : activeSource === 'upload' ? (
              <>
                <strong>Upload Archive:</strong> One-time indexing from a file. To update, you must
                delete and re-upload. Use Git indexing for content that changes frequently.
                {archiveMaxTotalSizeBytes != null && archiveMaxFileCount != null && (
                  <>
                    {' '}
                    Maximum archive size: {formatSizeMB(archiveMaxTotalSizeBytes / (1024 * 1024))},
                    maximum files: {archiveMaxFileCount.toLocaleString()}.
                  </>
                )}
              </>
            ) : (
              <>
                <strong>Import FAISS:</strong> Restore a previously exported FAISS index from a zip
                file (use the <em>Download</em> button on an existing index to get one). The
                original description, source, and configuration are restored automatically.
              </>
            )}
          </p>

          {activeSource === 'git' ? (
            <GitIndexWizard
              onJobCreated={handleGitJobCreated}
              onCancel={handleCancelWizard}
              onAnalysisStart={() => setIsAnalyzing(true)}
              onAnalysisComplete={() => setIsAnalyzing(false)}
              onNavigateToSettings={onNavigateToSettings}
            />
          ) : activeSource === 'upload' ? (
            <UploadForm
              initialName={recoverName ?? undefined}
              onJobCreated={handleCompletedCreate}
              onCancel={handleCancelWizard}
              onAnalysisStart={() => setIsAnalyzing(true)}
              onAnalysisComplete={() => setIsAnalyzing(false)}
              onNavigateToSettings={onNavigateToSettings}
            />
          ) : (
            <ImportFaissForm onImported={handleImportedFaiss} onCancel={handleCancelWizard} />
          )}
        </div>
      )}

      {/* Hide existing indexes when wizard is open */}
      {!showCreateWizard && (
        <>
          <ToastContainer toasts={toasts} onDismiss={toast.dismiss} />
          {errorMessage && (
            <div className="error-banner">
              {errorMessage}
              <button onClick={() => setErrorMessage(null)}>×</button>
            </div>
          )}

          {loading && indexes.length === 0 && <div className="empty-state">Loading...</div>}

          {error && (
            <div className="empty-state" style={{ color: 'var(--color-error)' }}>
              Error loading indexes: {error}
            </div>
          )}

          {!loading && !error && indexes.length === 0 && (
            <div className="empty-state">No indexes created yet</div>
          )}

          {indexes.map((idx) => {
            const indexJobs = jobs.filter((j) => j.name === idx.name);
            const latestJob = indexJobs.reduce((latest, current) => {
              if (!latest) return current;
              return new Date(current.created_at).getTime() > new Date(latest.created_at).getTime()
                ? current
                : latest;
            }, indexJobs[0]);

            // Check if there's an active indexing job for this index
            const activeJob = indexJobs.find(
              (j) => j.status === 'pending' || j.status === 'processing',
            );
            const hasActiveGitJob = idx.source_type === 'git' && Boolean(activeJob);
            // Check if this is an optimistic index (0 documents = not yet indexed or re-index in progress)
            const isOptimistic = idx.document_count === 0;
            // Only show incomplete if the latest job failed/interrupted and no job is active.
            // This prevents stale old failures from marking cards incomplete after a successful run.
            const latestFailedOrInterrupted = latestJob
              ? latestJob.status === 'failed' || latestJob.status === 'interrupted'
              : false;
            const isFailedOrInterrupted =
              !activeJob && (latestFailedOrInterrupted || (isOptimistic && indexJobs.length === 0));

            // Check if this index has a load error
            const loadError = getIndexLoadError(idx.name);
            // Don't show load error if actively indexing - it's expected
            const hasError = loadError !== null && !activeJob;
            // Show toggle as off if disabled OR if has load error (but not during indexing)
            const effectiveEnabled = idx.enabled && !hasError;

            const metaPills = (
              <>
                <span className="meta-pill documents">{idx.document_count} documents</span>
                {allowUserAccessControl && (
                  <span className="meta-pill">
                    {formatAccessSummaryPill(
                      localSummaryOverrides[idx.name] ?? idx.access_summary ?? 'admins_only',
                    )}
                  </span>
                )}
                {(() => {
                  const ramMb = getIndexMemory(idx.name);
                  const diskMb = idx.size_mb;
                  const showBoth = ramMb !== null && Math.abs(ramMb - diskMb) > 1; // Show both if >1MB difference

                  if (ramMb !== null) {
                    return (
                      <>
                        <span
                          className={`meta-pill ram ${idx.enabled ? 'ram-loaded' : 'ram-unloaded'}`}
                          title={`${idx.enabled ? 'Loaded in RAM' : 'Not loaded (disabled)'}: ${formatSizeMB(ramMb)} (${idx.chunk_count.toLocaleString()} chunks)`}
                        >
                          <MemoryStick size={12} />
                          {formatSizeMB(ramMb)}
                        </span>
                        {showBoth && (
                          <span
                            className="meta-pill size"
                            title={`Size on disk: ${formatSizeMB(diskMb)}`}
                          >
                            <HardDrive size={12} />
                            {formatSizeMB(diskMb)}
                          </span>
                        )}
                      </>
                    );
                  }
                  // Fallback to disk size when RAM info not available
                  return (
                    <span
                      className="meta-pill size"
                      title={`Size on disk: ${formatSizeMB(diskMb)}`}
                    >
                      <HardDrive size={12} />
                      {formatSizeMB(diskMb)}
                    </span>
                  );
                })()}
                {idx.source_type === 'git' && idx.source && (
                  <span
                    className="meta-pill git"
                    title={`Git: ${idx.source}${idx.git_branch ? ` (${idx.git_branch})` : ''}`}
                  >
                    Git
                  </span>
                )}
                {idx.has_git_history && idx.git_repo_size_mb !== null && (
                  <span
                    className="meta-pill git-history"
                    title={`Git history available: ${formatSizeMB(idx.git_repo_size_mb)} on disk (searchable via git_history tool)`}
                  >
                    <GitCommitHorizontal size={12} />
                    {formatSizeMB(idx.git_repo_size_mb)}
                  </span>
                )}
                {idx.last_modified && (
                  <span
                    className="meta-pill date"
                    title={`Last updated: ${new Date(idx.last_modified).toLocaleString()}`}
                  >
                    {`Updated ${new Date(idx.last_modified).toLocaleString()}`}
                  </span>
                )}
                <IndexingPill
                  isOptimistic={isOptimistic}
                  activeJob={activeJob}
                  progressLabelPrefix="Processing"
                />
                {isFailedOrInterrupted && (
                  <span
                    className="meta-pill warning"
                    title="Indexing was interrupted or failed. Click 'Retry' to resume."
                  >
                    <AlertTriangle size={12} />
                    Incomplete
                  </span>
                )}
                {!aggregateSearch && (
                  <span
                    className={`meta-pill weight ${idx.search_weight !== 1.0 ? 'weight-modified' : ''}`}
                    title={
                      hasActiveGitJob
                        ? 'Search weight is unavailable while git indexing is active.'
                        : 'Search weight: Higher values prioritize this index in results. Click to edit.'
                    }
                    style={hasActiveGitJob ? undefined : { cursor: 'pointer' }}
                    onClick={hasActiveGitJob ? undefined : () => setWeightEditIndex(idx)}
                  >
                    Weight: {idx.search_weight.toFixed(1)}
                  </span>
                )}
                {!idx.enabled && <span className="meta-pill disabled">Excluded from RAG</span>}
                {hasError && (
                  <span className="meta-pill error" title={loadError || 'Load error'}>
                    <AlertTriangle size={12} />
                    Load Error
                  </span>
                )}
              </>
            );

            const actions = (
              <>
                {idx.source_type === 'git' && idx.source ? (
                  <button
                    className="btn btn-sm btn-secondary"
                    onClick={() => setEditingGitIndex(idx)}
                    title="Edit index configuration (patterns, branch, etc.)"
                  >
                    Edit
                  </button>
                ) : // For uploaded indexes, we don't need a separate Edit button anymore as description is inline
                // But we might want to keep it if there are other settings?
                // Currently uploaded indexes only have description.
                // So we can remove the Edit button for non-git indexes.
                null}
                {allowUserAccessControl && (
                  <button
                    type="button"
                    className="btn btn-sm btn-secondary"
                    data-access-resource={idx.name}
                    aria-label={`Access for ${idx.display_name || idx.name}`}
                    onClick={() => handleOpenAccess(idx)}
                  >
                    Access
                  </button>
                )}
                {/* Only show Download for completed indexes */}
                {!hasActiveGitJob && !isFailedOrInterrupted && !hasError && (
                  <button
                    className="btn btn-sm btn-secondary"
                    onClick={() => handleDownload(idx.name)}
                    disabled={downloading === idx.name}
                    title="Download FAISS index files as zip"
                  >
                    {downloading === idx.name ? 'Downloading...' : 'Download'}
                  </button>
                )}
                {!hasActiveGitJob && hasError && idx.source_type !== 'git' && (
                  <button
                    className="btn btn-sm btn-primary"
                    onClick={() => {
                      setRecoverName(idx.name);
                      setActiveSource('upload');
                      setShowCreateWizard(true);
                    }}
                    title="Rebuild this index by re-uploading its source archive"
                  >
                    Recover
                  </button>
                )}
                {/* Retry button for failed/interrupted indexes (git or upload) */}
                {!hasActiveGitJob && isFailedOrInterrupted && (
                  <button
                    className="btn btn-sm btn-primary"
                    onClick={() => handleRetryIndex(idx)}
                    title="Retry failed indexing job"
                  >
                    Retry
                  </button>
                )}
                {/* Pull & Re-index for completed git indexes */}
                {!hasActiveGitJob &&
                  !isFailedOrInterrupted &&
                  idx.source_type === 'git' &&
                  idx.source && (
                    <button
                      className="btn btn-sm btn-primary"
                      onClick={() => setReindexingIndex(idx)}
                      title="Pull latest changes from git and re-index"
                    >
                      Pull &amp; Re-index
                    </button>
                  )}
                {!hasActiveGitJob && (
                  <DeleteConfirmButton
                    onDelete={() => handleDeleteIndex(idx.name)}
                    deleting={deleting === idx.name}
                    className="btn btn-sm btn-danger"
                    title="Delete index"
                  />
                )}
              </>
            );

            return (
              <IndexCard
                key={idx.name}
                id={`document-index-${idx.name}`}
                dataAttributes={{ 'data-index-kind': 'document' }}
                title={idx.display_name || idx.name}
                description={idx.description}
                enabled={effectiveEnabled}
                toggleDisabled={hasActiveGitJob}
                onToggle={() => handleToggle(idx.name, idx.enabled, hasError)}
                onEditTitle={
                  hasActiveGitJob ? undefined : (newName) => handleRename(idx.name, newName)
                }
                onEditDescription={
                  hasActiveGitJob
                    ? undefined
                    : (newDesc) => handleSaveDescription(idx.name, newDesc)
                }
                metaPills={metaPills}
                actions={actions}
                toggleTitle={
                  hasError
                    ? `Load error - click to retry: ${loadError}`
                    : idx.enabled
                      ? 'Enabled for RAG'
                      : 'Disabled from RAG'
                }
              />
            );
          })}

          {allowUserAccessControl && (
            <ToolAccessModal
              open={accessModalIndex != null}
              toolName={accessModalIndex?.display_name || accessModalIndex?.name || ''}
              policy={accessPolicy}
              userOptions={accessUserOptions}
              groupOptions={accessGroupOptions}
              loading={accessLoading}
              saving={accessSaving}
              resourceKind="index"
              supportsWrite={false}
              showContentProtection={false}
              loadError={accessLoadError}
              onRetryLoad={() => {
                if (accessModalIndex) void loadAccessPolicy(accessModalIndex);
              }}
              onPreview={(request) =>
                api.previewIndexAccessPolicy(accessModalIndex?.name ?? '', request)
              }
              onChange={(policy) => setAccessPolicy(policy)}
              onSave={handleSaveAccess}
              onClose={closeAccessModal}
            />
          )}

          {weightEditIndex && (
            <EditWeightModal
              index={weightEditIndex}
              onSave={handleSaveWeight}
              onClose={() => setWeightEditIndex(null)}
              saving={savingWeight}
            />
          )}

          {reindexingIndex && (
            <div
              id="git-reindex-modal"
              className="modal-overlay"
              onClick={() => {
                closeReindexModal();
              }}
            >
              <div
                className="modal"
                role="dialog"
                aria-modal="true"
                aria-labelledby="git-reindex-modal-title"
                onClick={(e) => e.stopPropagation()}
                style={{ maxWidth: '500px' }}
              >
                <div className="modal-header">
                  <h3 id="git-reindex-modal-title">Pull &amp; Re-index</h3>
                  <button
                    className="modal-close"
                    aria-label="Close Pull and Re-index dialog"
                    onClick={closeReindexModal}
                  >
                    &times;
                  </button>
                </div>
                <div className="modal-body">
                  <p style={{ marginBottom: '16px', color: 'var(--color-text-secondary)' }}>
                    Re-index <strong>{reindexingIndex.name}</strong> from Git repository.
                  </p>
                  <div
                    style={{
                      marginBottom: '16px',
                      padding: '12px',
                      background: 'var(--color-bg-tertiary)',
                      borderRadius: '8px',
                      fontSize: '13px',
                    }}
                  >
                    <div style={{ marginBottom: '4px' }}>
                      <strong>Source:</strong> {reindexingIndex.source}
                    </div>
                    {reindexingIndex.git_branch && (
                      <div>
                        <strong>Branch:</strong> {reindexingIndex.git_branch}
                      </div>
                    )}
                  </div>

                  {/* Show loading state while checking visibility */}
                  {checkingReindexVisibility && (
                    <div
                      style={{
                        marginBottom: '16px',
                        padding: '12px',
                        background: 'var(--color-bg-tertiary)',
                        borderRadius: '8px',
                        color: 'var(--color-text-secondary)',
                      }}
                    >
                      Checking repository access...
                    </div>
                  )}

                  {/* Private repo with valid stored token */}
                  {!checkingReindexVisibility &&
                    reindexVisibility?.visibility === 'private' &&
                    !reindexVisibility.needs_token && (
                      <div className="status-message success">
                        Private repository - will use stored token.
                      </div>
                    )}

                  {!checkingReindexVisibility &&
                    !isSshReindexUrl &&
                    (reindexVisibility?.needs_token ||
                      reindexAuthFailure ||
                      !reindexVisibility?.has_stored_token) && (
                      <section
                        id="git-reindex-credentials"
                        className="form-group"
                        aria-label="Git credentials"
                      >
                        {(reindexAuthFailure || reindexVisibility?.visibility === 'error') && (
                          <div className="status-message error" aria-live="polite">
                            {reindexAuthFailure || reindexVisibility?.message}
                          </div>
                        )}
                        <label htmlFor="reindex-token">
                          Personal access token{' '}
                          {reindexVisibility?.needs_token || reindexAuthFailure
                            ? '*'
                            : '(optional)'}
                        </label>
                        <small id="reindex-token-help" className="field-help">
                          GitHub fine-grained tokens need Contents: Read-only, repository selection,
                          and any required organization approval or SSO. Classic tokens need repo
                          scope for private repositories. No write permission is required.
                        </small>
                        <input
                          id="reindex-token"
                          type="password"
                          className="form-input"
                          value={reindexToken}
                          onChange={(e) => {
                            setReindexToken(e.target.value);
                            reindexTokenValidation.invalidate();
                          }}
                          onBlur={() => {
                            if (reindexToken.trim())
                              void reindexTokenValidation.validate(reindexToken);
                          }}
                          placeholder="ghp_xxxx... or glpat-xxxx..."
                          autoComplete="off"
                          aria-describedby="reindex-token-help reindex-token-status"
                          aria-invalid={reindexTokenValidation.state === 'invalid'}
                        />
                        <div id="reindex-token-status" className="field-help" aria-live="polite">
                          {reindexTokenValidation.state === 'checking' && 'Checking token access…'}
                          {reindexTokenValidation.state === 'valid' &&
                            'Token can access this repository.'}
                          {reindexTokenValidation.state === 'invalid' &&
                            'This token cannot access this repository.'}
                          {reindexTokenValidation.state === 'failed' &&
                            'Token access check could not complete. Try again.'}
                        </div>
                        <button
                          type="button"
                          className="btn btn-secondary"
                          aria-describedby="reindex-token-status"
                          onClick={() => void reindexTokenValidation.validate(reindexToken)}
                          disabled={
                            !reindexToken.trim() || reindexTokenValidation.state === 'checking'
                          }
                        >
                          Check token
                        </button>
                      </section>
                    )}
                </div>
                <div className="modal-footer">
                  <button
                    className="btn btn-secondary"
                    onClick={closeReindexModal}
                    disabled={reindexing || checkingReindexVisibility}
                  >
                    Cancel
                  </button>
                  <button
                    className="btn btn-primary"
                    onClick={handleReindex}
                    disabled={reindexing || checkingReindexVisibility || reindexTokenBlocked}
                  >
                    {checkingReindexVisibility
                      ? 'Checking...'
                      : reindexing
                        ? 'Starting...'
                        : 'Re-index'}
                  </button>
                </div>
              </div>
            </div>
          )}

          {editingGitIndex && (
            <div
              id="git-index-edit-modal"
              className="modal-overlay"
              onClick={() => setEditingGitIndex(null)}
            >
              <div
                className="modal"
                role="dialog"
                aria-modal="true"
                aria-labelledby="git-index-edit-modal-title"
                onClick={(e) => e.stopPropagation()}
                style={{ maxWidth: '700px' }}
              >
                <div className="modal-header">
                  <h3 id="git-index-edit-modal-title">Edit Index Configuration</h3>
                  <button
                    className="modal-close"
                    aria-label="Close Edit Index Configuration dialog"
                    onClick={() => setEditingGitIndex(null)}
                  >
                    &times;
                  </button>
                </div>
                <div className="modal-body">
                  <GitIndexWizard
                    key={editingGitIndex.name}
                    editIndex={editingGitIndex}
                    onCancel={() => setEditingGitIndex(null)}
                    onConfigSaved={(result) => {
                      onToggle?.(); // Refresh the list to show updated config
                      if (result?.renamed) setEditingGitIndex(null);
                    }}
                    onJobCreated={onJobCreated}
                    onNavigateToSettings={onNavigateToSettings}
                  />
                </div>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
