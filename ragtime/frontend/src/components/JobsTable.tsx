import { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowUp, ArrowDown, Search } from 'lucide-react';
import { api } from '@/api';
import { formatElapsedTime } from '@/utils';
import { indexProgress } from '@/utils/solidworksPdmAccess';
import type {
  IndexJob,
  IndexJobPhase,
  IndexingWarnings,
  FilesystemIndexJob,
  SchemaIndexJob,
  PdmIndexJob,
  UserSpaceCodeIndexJob,
} from '@/types';
import { useToast, ToastContainer } from './shared/Toast';
import { useIndexResourceStatus } from '@/hooks/useIndexResourceStatus';
import type { IndexResourceReason } from '@/types';
import { JobsTableFrame } from './shared/JobsTableFrame';
import { IndexJobDetailsDialog } from './shared/IndexJobDetailsDialog';
import { getIndexJobWarningCount } from './shared/IndexJobWarnings';

interface JobsTableProps {
  jobs: IndexJob[];
  filesystemJobs?: FilesystemIndexJob[];
  schemaJobs?: SchemaIndexJob[];
  pdmJobs?: PdmIndexJob[];
  userspaceCodeJobs?: UserSpaceCodeIndexJob[];
  loading: boolean;
  error: string | null;
  onJobsChanged?: () => void;
  onFilesystemJobsChanged?: () => void;
  onSchemaJobsChanged?: () => void;
  onPdmJobsChanged?: () => void;
  onUserSpaceCodeJobsChanged?: () => void;
  onCancelFilesystemJob?: (toolId: string, jobId: string) => void;
  onCancelSchemaJob?: (toolId: string, jobId: string) => void;
  onCancelPdmJob?: (toolId: string, jobId: string) => void;
}

// Unified job type for display
type UnifiedJob = {
  id: string;
  name: string;
  type: 'document' | 'filesystem' | 'schema' | 'pdm' | 'userspace_code';
  status: string;
  progress: number;
  totalFiles: number;
  processedFiles: number;
  skippedFiles: number;
  totalChunks: number;
  processedChunks: number;
  errorMessage: string | null;
  createdAt: string;
  startedAt: string | null;
  completedAt: string | null;
  phase: string;
  cancelRequested?: boolean;
  // Collection phase info (filesystem jobs)
  filesScanned?: number;
  currentDirectory?: string | null;
  // For filesystem/schema/pdm jobs
  toolConfigId?: string;
  // Schema-specific fields
  totalTables?: number;
  processedTables?: number;
  // PDM-specific fields
  totalDocuments?: number;
  processedDocuments?: number;
  skippedDocuments?: number;
  // User Space code-specific fields
  currentFile?: string | null;
  waitingForJobId?: string | null;
  warnings?: IndexingWarnings | null;
};

type ActionableJobType = 'document' | 'filesystem' | 'schema' | 'pdm';

const RECENT_LIMIT = 5;
const TERMINAL_JOB_STATUSES = new Set(['completed', 'failed', 'cancelled']);

function isTerminalJobStatus(status: string): boolean {
  return TERMINAL_JOB_STATUSES.has(status);
}

function isActionableJobType(type: UnifiedJob['type']): type is ActionableJobType {
  return type !== 'userspace_code';
}

function getCommonIndexingJobPhase(
  status: string,
  cancelRequested?: boolean,
  cancelProgress = 0,
): { phase: string; progress: number } | null {
  if (status === 'completed') {
    return { phase: 'Complete', progress: 100 };
  }
  if (status === 'pending') {
    return { phase: 'Queued', progress: 0 };
  }
  if (status === 'failed' || status === 'cancelled') {
    return { phase: status === 'failed' ? 'Failed' : 'Cancelled', progress: 0 };
  }
  if (status === 'indexing' && cancelRequested) {
    return { phase: 'Cancelling...', progress: cancelProgress };
  }
  return null;
}

/**
 * Get a human-readable status message for a processing job
 */
function getDocumentJobPhaseLabel(phase: IndexJobPhase): string {
  switch (phase) {
    case 'preparing':
      return 'Preparing';
    case 'cloning':
      return 'Cloning repository';
    case 'scanning':
      return 'Scanning files';
    case 'loading':
      return 'Loading files';
    case 'chunking':
      return 'Chunking';
    case 'embedding':
      return 'Embedding';
    case 'finalizing':
      return 'Finalizing';
    case 'completed':
      return 'Complete';
    case 'failed':
      return 'Failed';
    case 'cancelled':
      return 'Cancelled';
    default:
      return 'Processing';
  }
}

function getProcessingPhase(job: IndexJob): string {
  if (job.status !== 'processing') return '';
  return getDocumentJobPhaseLabel(job.phase);
}

/**
 * Calculate overall progress percentage for a document job
 */
function calculateProgress(job: IndexJob): number {
  return clampProgressPercent(job.progress_percent);
}

/**
 * Convert IndexJob to unified job format
 */
function toUnifiedJob(job: IndexJob): UnifiedJob {
  return {
    id: job.id,
    name: job.name,
    type: 'document',
    status: job.status,
    progress: calculateProgress(job),
    totalFiles: job.total_files,
    processedFiles: job.processed_files,
    skippedFiles: 0,
    totalChunks: job.total_chunks,
    processedChunks: job.processed_chunks,
    errorMessage: job.error_message,
    createdAt: job.created_at,
    startedAt: job.started_at,
    completedAt: job.completed_at,
    phase: getProcessingPhase(job),
    warnings: job.warnings,
  };
}

/**
 * Convert FilesystemIndexJob to unified job format
 */
function toUnifiedFilesystemJob(job: FilesystemIndexJob): UnifiedJob {
  // Determine the phase and progress based on job state
  let phase = '';
  let progress = 0;
  const commonPhase = getCommonIndexingJobPhase(job.status, job.cancel_requested, 5);

  if (commonPhase) {
    ({ phase, progress } = commonPhase);
  } else if (job.status === 'indexing') {
    if (job.total_files === 0 && job.files_scanned === 0) {
      // Haven't started scanning yet
      phase = 'Starting...';
      progress = 0;
    } else if (job.total_files === 0 && job.files_scanned > 0) {
      // Still scanning for files
      phase = `Scanning: ${job.files_scanned.toLocaleString()} files found`;
      if (job.current_directory) {
        const dir =
          job.current_directory.length > 30
            ? '...' + job.current_directory.slice(-30)
            : job.current_directory;
        phase += ` (${dir})`;
      }
      progress = 5 + (job.files_scanned % 10);
    } else if (job.total_files > 0) {
      const processedTotal = job.processed_files + job.skipped_files;
      // Check what sub-phase we're in
      if (processedTotal < job.total_files) {
        // Still processing files
        progress = Math.round((processedTotal / job.total_files) * 70); // Files = 0-70%
        phase = 'Loading files';
      } else if (job.total_chunks === 0) {
        // Files done, chunking
        phase = 'Chunking documents';
        progress = 75;
      } else if (job.processed_chunks === 0) {
        // Chunks created, preparing to embed
        phase = 'Preparing embeddings';
        progress = 80;
      } else if (job.processed_chunks < job.total_chunks) {
        // Embedding in progress
        progress = 80 + Math.round((job.processed_chunks / job.total_chunks) * 19);
        phase = `Embedding: ${job.processed_chunks.toLocaleString()}/${job.total_chunks.toLocaleString()}`;
      } else {
        // All done, finalizing
        phase = 'Finalizing index';
        progress = 99;
      }
    } else {
      phase = 'Starting...';
      progress = 0;
    }
  }

  return {
    id: job.id,
    name: job.index_name,
    type: 'filesystem',
    status: job.status,
    progress,
    totalFiles: job.total_files,
    processedFiles: job.processed_files,
    skippedFiles: job.skipped_files,
    totalChunks: job.total_chunks,
    processedChunks: job.processed_chunks,
    errorMessage: job.error_message,
    createdAt: job.created_at,
    startedAt: job.started_at,
    completedAt: job.completed_at,
    phase,
    filesScanned: job.files_scanned,
    currentDirectory: job.current_directory,
    toolConfigId: job.tool_config_id,
    cancelRequested: job.cancel_requested,
    warnings: job.warnings,
  };
}

/**
 * Convert SchemaIndexJob to unified job format
 */
function toUnifiedSchemaJob(job: SchemaIndexJob): UnifiedJob {
  // Determine the phase and progress based on job state
  let phase = '';
  let progress = 0;
  const commonPhase = getCommonIndexingJobPhase(job.status, job.cancel_requested);

  if (commonPhase) {
    ({ phase, progress } = commonPhase);
  } else if (job.status === 'indexing') {
    if (job.total_tables === 0 && !job.status_detail) {
      // Very early: haven't started introspection yet
      phase = 'Connecting to database...';
      progress = 2;
    } else if (
      job.introspected_tables < job.total_tables ||
      (job.total_tables > 0 &&
        job.processed_tables === 0 &&
        job.introspected_tables > 0 &&
        job.introspected_tables < job.total_tables)
    ) {
      // Introspection phase: tables discovered but not all introspected yet
      // Use status_detail for rich info, fallback to generic
      if (job.status_detail) {
        phase = job.status_detail;
      } else {
        phase = `Introspecting: ${job.introspected_tables}/${job.total_tables}`;
      }
      // Introspection is 0-30% of total progress
      progress =
        job.total_tables > 0 ? Math.round((job.introspected_tables / job.total_tables) * 30) : 5;
    } else if (job.processed_tables < job.total_tables) {
      // Embedding phase: all tables introspected, now generating embeddings
      progress = 30 + Math.round((job.processed_tables / job.total_tables) * 65);
      phase = `Embedding: ${job.processed_tables}/${job.total_tables}`;
    } else {
      // All done, finalizing
      phase = 'Finalizing index';
      progress = 99;
    }
  }

  return {
    id: job.id,
    name: job.index_name,
    type: 'schema',
    status: job.status,
    progress,
    totalFiles: 0,
    processedFiles: 0,
    skippedFiles: 0,
    totalChunks: job.total_chunks,
    processedChunks: job.processed_chunks,
    errorMessage: job.error_message,
    createdAt: job.created_at,
    startedAt: job.started_at,
    completedAt: job.completed_at,
    phase,
    toolConfigId: job.tool_config_id,
    cancelRequested: job.cancel_requested,
    totalTables: job.total_tables,
    processedTables: job.processed_tables,
  };
}

/**
 * Convert PdmIndexJob to unified job format
 */
function toUnifiedPdmJob(job: PdmIndexJob): UnifiedJob {
  // Determine the phase and progress based on job state
  let phase = '';
  let progress = 0;
  const commonPhase = getCommonIndexingJobPhase(job.status, job.cancel_requested);

  if (commonPhase) {
    ({ phase, progress } = commonPhase);
  } else if (job.status === 'indexing') {
    const index = indexProgress(job);
    if (index.counting) {
      phase = 'Counting documents...';
      progress = 5;
    } else {
      progress = index.percent;
      phase = `Indexing: ${index.done.toLocaleString()} of ${index.total.toLocaleString()} documents`;
      if (index.unchanged > 0) {
        phase += ` (${index.unchanged.toLocaleString()} unchanged)`;
      }
    }
  }

  return {
    id: job.id,
    name: job.index_name,
    type: 'pdm',
    status: job.status,
    progress,
    totalFiles: job.total_documents,
    processedFiles: job.processed_documents,
    skippedFiles: job.skipped_documents,
    totalChunks: job.total_chunks,
    processedChunks: job.processed_chunks,
    errorMessage: job.error_message,
    createdAt: job.created_at,
    startedAt: job.started_at,
    completedAt: job.completed_at,
    phase,
    toolConfigId: job.tool_config_id,
    cancelRequested: job.cancel_requested,
    totalDocuments: job.total_documents,
    processedDocuments: job.processed_documents,
    skippedDocuments: job.skipped_documents,
  };
}

function getUserSpaceCodePhaseLabel(phase: string | null | undefined): string {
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
      return 'Indexing workspace files';
  }
}

function clampProgressPercent(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(100, Math.round(value)));
}

const resourceWaitLabels: Record<IndexResourceReason, string> = {
  none: 'Waiting for scheduler admission',
  memory_headroom: 'Waiting for memory headroom',
  memory_budget: 'Waiting for indexing memory budget',
  cpu_capacity: 'Waiting for CPU capacity',
  provider_limit: 'Waiting for embedding provider capacity',
  user_limit: 'Waiting for configured resource limit',
  memory_pressure: 'Waiting for memory pressure to settle',
  metrics_unavailable: 'Waiting for resource metrics',
};

function toUnifiedUserSpaceCodeJob(job: UserSpaceCodeIndexJob): UnifiedJob {
  const commonPhase = getCommonIndexingJobPhase(job.status, job.cancel_requested);
  let phase = commonPhase?.phase ?? '';
  let progress = commonPhase?.progress ?? clampProgressPercent(job.progress_percent);

  if (!commonPhase && job.status === 'indexing') {
    progress = clampProgressPercent(job.progress_percent);
    phase = getUserSpaceCodePhaseLabel(job.phase);
  }

  if (job.status === 'pending' && job.waiting_for_job_id) {
    phase = `Waiting for ${job.waiting_for_job_id} to finish`;
  }

  return {
    id: job.id,
    name: job.workspace_name || job.index_name,
    type: 'userspace_code',
    status: job.status,
    progress,
    totalFiles: job.total_files,
    processedFiles: job.processed_files,
    skippedFiles: 0,
    totalChunks: job.total_chunks,
    processedChunks: job.processed_chunks,
    errorMessage: job.error_message,
    createdAt: job.created_at,
    startedAt: job.started_at,
    completedAt: job.completed_at,
    phase,
    currentFile: job.current_file,
    waitingForJobId: job.waiting_for_job_id ?? null,
    cancelRequested: job.cancel_requested,
  };
}

function getElapsedDuration(job: UnifiedJob, nowMs: number): string {
  const startTimestamp = job.startedAt ?? job.createdAt;
  const startMs = new Date(startTimestamp).getTime();
  if (Number.isNaN(startMs)) {
    return '-';
  }

  const endMs = job.completedAt
    ? new Date(job.completedAt).getTime()
    : isTerminalJobStatus(job.status)
      ? startMs
      : nowMs;
  if (Number.isNaN(endMs)) {
    return '-';
  }

  return formatElapsedTime(Math.max(0, endMs - startMs));
}

export function JobsTable({
  jobs,
  filesystemJobs = [],
  schemaJobs = [],
  pdmJobs = [],
  userspaceCodeJobs = [],
  loading,
  error,
  onJobsChanged,
  onFilesystemJobsChanged,
  onSchemaJobsChanged,
  onPdmJobsChanged,
  onUserSpaceCodeJobsChanged,
  onCancelFilesystemJob,
  onCancelSchemaJob,
  onCancelPdmJob,
}: JobsTableProps) {
  const indexingResources = useIndexResourceStatus(true);
  const [toasts, toast] = useToast();
  const [showAll, setShowAll] = useState(false);
  const [searchText, setSearchText] = useState('');
  const [sortConfig, setSortConfig] = useState<{
    key: keyof UnifiedJob;
    direction: 'asc' | 'desc';
  } | null>(null);
  const [selectedJobIdentity, setSelectedJobIdentity] = useState<string | null>(null);
  const jobsHeadingRef = useRef<HTMLHeadingElement>(null);
  const previousJobStatusesRef = useRef(new Map<string, string>());
  const [terminalAnnouncement, setTerminalAnnouncement] = useState('');
  const [actionLoading, setActionLoading] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [cancelConfirmId, setCancelConfirmId] = useState<string | null>(null);
  const [retryConfirmId, setRetryConfirmId] = useState<string | null>(null);
  const [nowMs, setNowMs] = useState(() => Date.now());
  const resourceWaits = useMemo(
    () =>
      new Map(
        (indexingResources.data?.jobs ?? [])
          .filter((resourceJob) => resourceJob.state === 'waiting')
          .map((resourceJob) => [resourceJob.job_id, resourceJob.reason]),
      ),
    [indexingResources.data],
  );

  const handleSort = (key: keyof UnifiedJob) => {
    if (sortConfig && sortConfig.key === key) {
      if (sortConfig.direction === 'asc') {
        setSortConfig({ key, direction: 'desc' });
      } else {
        setSortConfig(null);
      }
    } else {
      setSortConfig({ key, direction: 'asc' });
    }
  };

  const formatDate = (dateStr: string) => {
    return new Date(dateStr).toLocaleString();
  };

  const handleCancel = async (jobId: string) => {
    // Show inline confirmation
    if (cancelConfirmId === jobId) {
      setCancelConfirmId(null);
      return;
    }
    setCancelConfirmId(jobId);
  };

  const confirmCancel = async (
    jobId: string,
    jobType: 'document' | 'filesystem' | 'schema' | 'pdm' | 'userspace_code',
    toolConfigId?: string,
  ) => {
    setCancelConfirmId(null);
    setActionLoading(jobId);
    try {
      if (jobType === 'filesystem' && toolConfigId) {
        await onCancelFilesystemJob?.(toolConfigId, jobId);
        onFilesystemJobsChanged?.();
      } else if (jobType === 'schema' && toolConfigId) {
        await onCancelSchemaJob?.(toolConfigId, jobId);
        onSchemaJobsChanged?.();
      } else if (jobType === 'pdm' && toolConfigId) {
        await onCancelPdmJob?.(toolConfigId, jobId);
        onPdmJobsChanged?.();
      } else if (jobType === 'userspace_code') {
        await api.cancelUserSpaceCodeIndexJob(jobId);
        onUserSpaceCodeJobsChanged?.();
      } else {
        await api.cancelJob(jobId);
        onJobsChanged?.();
      }
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Failed to cancel job');
      setTimeout(() => setErrorMessage(null), 5000);
    } finally {
      setActionLoading(null);
    }
  };

  const handleRetry = async (jobId: string) => {
    // Show inline confirmation
    if (retryConfirmId === jobId) {
      setRetryConfirmId(null);
      return;
    }
    setRetryConfirmId(jobId);
  };

  const confirmRetry = async (
    jobId: string,
    jobType: 'document' | 'filesystem' | 'schema' | 'pdm',
    toolConfigId?: string,
  ) => {
    setRetryConfirmId(null);
    setActionLoading(jobId);
    try {
      if (jobType === 'filesystem' && toolConfigId) {
        await api.retryFilesystemJob(toolConfigId, jobId);
        onFilesystemJobsChanged?.();
      } else if (jobType === 'schema' && toolConfigId) {
        await api.retrySchemaJob(toolConfigId, jobId);
        onSchemaJobsChanged?.();
      } else if (jobType === 'pdm' && toolConfigId) {
        await api.retryPdmJob(toolConfigId, jobId);
        onPdmJobsChanged?.();
      } else {
        await api.retryJob(jobId);
        onJobsChanged?.();
      }
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Failed to retry job');
      setTimeout(() => setErrorMessage(null), 5000);
    } finally {
      setActionLoading(null);
    }
  };

  // Combine all jobs
  const combinedJobs = useMemo<UnifiedJob[]>(
    () => [
      ...jobs.map(toUnifiedJob),
      ...filesystemJobs.map(toUnifiedFilesystemJob),
      ...schemaJobs.map(toUnifiedSchemaJob),
      ...pdmJobs.map(toUnifiedPdmJob),
      ...userspaceCodeJobs.map(toUnifiedUserSpaceCodeJob),
    ],
    [filesystemJobs, jobs, pdmJobs, schemaJobs, userspaceCodeJobs],
  );
  const selectedJob = selectedJobIdentity
    ? (combinedJobs.find((job) => `${job.type}:${job.id}` === selectedJobIdentity) ?? null)
    : null;

  const restoreDetailsFocus = (jobIdentity: string) => {
    window.setTimeout(() => {
      const detailControl = document.querySelector<HTMLElement>(
        `[data-index-job-detail-control="${jobIdentity}"]`,
      );
      (detailControl ?? jobsHeadingRef.current)?.focus();
    }, 0);
  };

  useEffect(() => {
    if (selectedJobIdentity && !selectedJob) {
      setSelectedJobIdentity(null);
      restoreDetailsFocus(selectedJobIdentity);
    }
  }, [selectedJob, selectedJobIdentity]);

  useEffect(() => {
    const previousJobStatuses = previousJobStatusesRef.current;
    for (const job of combinedJobs) {
      const jobIdentity = `${job.type}:${job.id}`;
      const previousStatus = previousJobStatuses.get(jobIdentity);
      if (
        previousStatus &&
        (previousStatus === 'processing' || previousStatus === 'indexing') &&
        job.status === 'completed' &&
        getIndexJobWarningCount(job.warnings) > 0
      ) {
        const warningCount = getIndexJobWarningCount(job.warnings);
        setTerminalAnnouncement(
          `Indexing completed with warnings. ${warningCount} ${warningCount === 1 ? 'source' : 'sources'} skipped during OCR.`,
        );
      }
      previousJobStatuses.set(jobIdentity, job.status);
    }
  }, [combinedJobs]);

  // Filter and sort
  const allJobs = combinedJobs
    .filter((job) => {
      if (!searchText) return true;
      const search = searchText.toLowerCase();
      return (
        job.name.toLowerCase().includes(search) ||
        job.id.toLowerCase().includes(search) ||
        job.status.toLowerCase().includes(search) ||
        job.type.toLowerCase().includes(search) ||
        (getIndexJobWarningCount(job.warnings) > 0 && 'warnings'.includes(search))
      );
    })
    .sort((a, b) => {
      // Active jobs (pending/processing/indexing) always at top
      const aActive =
        a.status === 'pending' || a.status === 'processing' || a.status === 'indexing';
      const bActive =
        b.status === 'pending' || b.status === 'processing' || b.status === 'indexing';
      if (aActive && !bActive) return -1;
      if (!aActive && bActive) return 1;

      if (sortConfig) {
        const { key, direction } = sortConfig;

        // Handle null values
        if (a[key] === null && b[key] === null) return 0;
        if (a[key] === null) return 1;
        if (b[key] === null) return -1;

        if (a[key]! < b[key]!) {
          return direction === 'asc' ? -1 : 1;
        }
        if (a[key]! > b[key]!) {
          return direction === 'asc' ? 1 : -1;
        }
        return 0;
      }
      // Default sort by created date desc
      return new Date(b.createdAt).getTime() - new Date(a.createdAt).getTime();
    });

  const displayedJobs = showAll ? allJobs : allJobs.slice(0, RECENT_LIMIT);
  const hasMore = allJobs.length > RECENT_LIMIT;
  const hasActiveJobs = combinedJobs.some(
    (j) => j.status === 'pending' || j.status === 'processing' || j.status === 'indexing',
  );

  useEffect(() => {
    if (!hasActiveJobs) return;

    const timerId = window.setInterval(() => {
      setNowMs(Date.now());
    }, 1000);

    return () => window.clearInterval(timerId);
  }, [hasActiveJobs]);

  return (
    <section id="indexing-jobs-section" className="card">
      {terminalAnnouncement && (
        <p role="status" aria-live="polite">
          {terminalAnnouncement}
        </p>
      )}
      <div className="section-header">
        <h2 ref={jobsHeadingRef} tabIndex={-1}>
          Indexing Jobs
          {hasActiveJobs && (
            <span className="live-indicator" title="Auto-refreshing">
              LIVE
            </span>
          )}
        </h2>
        <div className="search-input-wrapper" style={{ position: 'relative' }}>
          <Search
            size={16}
            className="search-icon"
            style={{
              position: 'absolute',
              left: '10px',
              top: '50%',
              transform: 'translateY(-50%)',
              color: 'var(--color-text-secondary)',
            }}
          />
          <input
            type="text"
            placeholder="Filter jobs..."
            value={searchText}
            onChange={(e) => setSearchText(e.target.value)}
            className="form-input"
            style={{ paddingLeft: '32px', width: '250px' }}
          />
        </div>
      </div>
      {errorMessage && (
        <div className="error-banner">
          {errorMessage}
          <button onClick={() => setErrorMessage(null)}>×</button>
        </div>
      )}

      {loading && allJobs.length === 0 && <div className="empty-state">Loading...</div>}

      {error && (
        <div className="empty-state" style={{ color: 'var(--color-error)' }}>
          Error loading jobs: {error}
        </div>
      )}

      {!loading && !error && allJobs.length === 0 && (
        <div className="empty-state">No indexing jobs yet</div>
      )}

      {allJobs.length > 0 && (
        <>
          <JobsTableFrame id="indexing-jobs-table">
            <thead>
              <tr>
                <th onClick={() => handleSort('type')} style={{ cursor: 'pointer' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                    Type
                    {sortConfig?.key === 'type' &&
                      (sortConfig.direction === 'asc' ? (
                        <ArrowUp size={12} />
                      ) : (
                        <ArrowDown size={12} />
                      ))}
                  </div>
                </th>
                <th onClick={() => handleSort('name')} style={{ cursor: 'pointer' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                    Name
                    {sortConfig?.key === 'name' &&
                      (sortConfig.direction === 'asc' ? (
                        <ArrowUp size={12} />
                      ) : (
                        <ArrowDown size={12} />
                      ))}
                  </div>
                </th>
                <th onClick={() => handleSort('createdAt')} style={{ cursor: 'pointer' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                    Created
                    {sortConfig?.key === 'createdAt' &&
                      (sortConfig.direction === 'asc' ? (
                        <ArrowUp size={12} />
                      ) : (
                        <ArrowDown size={12} />
                      ))}
                  </div>
                </th>
                <th onClick={() => handleSort('completedAt')} style={{ cursor: 'pointer' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                    Completed
                    {sortConfig?.key === 'completedAt' &&
                      (sortConfig.direction === 'asc' ? (
                        <ArrowUp size={12} />
                      ) : (
                        <ArrowDown size={12} />
                      ))}
                  </div>
                </th>
                <th>Elapsed</th>
                <th onClick={() => handleSort('progress')} style={{ cursor: 'pointer' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                    Progress
                    {sortConfig?.key === 'progress' &&
                      (sortConfig.direction === 'asc' ? (
                        <ArrowUp size={12} />
                      ) : (
                        <ArrowDown size={12} />
                      ))}
                  </div>
                </th>
                <th onClick={() => handleSort('id')} style={{ cursor: 'pointer' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                    ID
                    {sortConfig?.key === 'id' &&
                      (sortConfig.direction === 'asc' ? (
                        <ArrowUp size={12} />
                      ) : (
                        <ArrowDown size={12} />
                      ))}
                  </div>
                </th>
                <th className="sticky-action-header">Actions</th>
              </tr>
            </thead>
            <tbody>
              {displayedJobs.map((job) => {
                const isActive =
                  job.status === 'pending' ||
                  job.status === 'processing' ||
                  job.status === 'indexing';
                const actionableJobType = isActionableJobType(job.type) ? job.type : null;
                const cancellableJobType =
                  isActionableJobType(job.type) || job.type === 'userspace_code' ? job.type : null;
                const waitReason = job.type === 'document' ? resourceWaits.get(job.id) : undefined;

                return (
                  <tr key={`${job.type}-${job.id}`} data-index-job={`${job.type}:${job.id}`}>
                    <td data-label="Type">
                      <span className={`badge type-${job.type}`}>
                        {job.type === 'document'
                          ? 'Document'
                          : job.type === 'filesystem'
                            ? 'Filesystem'
                            : job.type === 'pdm'
                              ? 'PDM'
                              : job.type === 'userspace_code'
                                ? 'User Space Code'
                                : 'Schema'}
                      </span>
                    </td>
                    <td data-label="Name" title={job.name}>
                      {job.name}
                    </td>
                    <td data-label="Created">{formatDate(job.createdAt)}</td>
                    <td data-label="Completed">
                      {job.completedAt ? formatDate(job.completedAt) : '-'}
                    </td>
                    <td data-label="Elapsed">{getElapsedDuration(job, nowMs)}</td>
                    <td data-label="Progress" className="progress-cell">
                      {job.status === 'failed' ? (
                        job.errorMessage || getIndexJobWarningCount(job.warnings) > 0 ? (
                          <button
                            className="badge failed clickable"
                            type="button"
                            onClick={() => setSelectedJobIdentity(`${job.type}:${job.id}`)}
                            data-index-job-detail-control={`${job.type}:${job.id}`}
                            title="Click to view error details"
                          >
                            failed <span className="info-icon">i</span>
                          </button>
                        ) : (
                          <span className="badge failed">failed</span>
                        )
                      ) : job.status === 'completed' &&
                        getIndexJobWarningCount(job.warnings) > 0 ? (
                        <div className="index-job-result">
                          <button
                            type="button"
                            className="badge clickable index-job-warning-badge"
                            onClick={() => setSelectedJobIdentity(`${job.type}:${job.id}`)}
                            data-index-job-detail-control={`${job.type}:${job.id}`}
                            aria-label={`Completed with warnings: ${job.name}. View ${getIndexJobWarningCount(job.warnings)} ${getIndexJobWarningCount(job.warnings) === 1 ? 'source' : 'sources'}.`}
                          >
                            Completed with warnings
                          </button>
                          <span>
                            {getIndexJobWarningCount(job.warnings).toLocaleString()}{' '}
                            {getIndexJobWarningCount(job.warnings) === 1 ? 'source' : 'sources'}{' '}
                            skipped during OCR
                          </span>
                          {job.totalChunks > 0 && (
                            <span>{job.totalChunks.toLocaleString()} chunks</span>
                          )}
                        </div>
                      ) : job.status === 'processing' || job.status === 'indexing' ? (
                        <div className="progress-container">
                          <div className="progress-bar">
                            <div className="progress-fill" style={{ width: `${job.progress}%` }} />
                          </div>
                          <div className="progress-details">
                            <span className="progress-phase">{job.phase}</span>
                            {waitReason && (
                              <span className="field-help" data-resource-wait-reason={waitReason}>
                                {resourceWaitLabels[waitReason]}
                              </span>
                            )}
                            {getIndexJobWarningCount(job.warnings) > 0 && (
                              <button
                                type="button"
                                className="link-btn"
                                onClick={() => setSelectedJobIdentity(`${job.type}:${job.id}`)}
                                data-index-job-detail-control={`${job.type}:${job.id}`}
                              >
                                {getIndexJobWarningCount(job.warnings).toLocaleString()}{' '}
                                {getIndexJobWarningCount(job.warnings) === 1 ? 'source' : 'sources'}{' '}
                                skipped during OCR so far
                              </button>
                            )}
                            <span className="progress-stats">
                              {job.type === 'schema' ? (
                                // Schema jobs: show appropriate progress based on phase
                                job.phase.startsWith('Embedding') ? (
                                  <>
                                    {job.processedTables}/{job.totalTables ?? 0} tables
                                  </>
                                ) : job.phase.startsWith('Introspecting') ||
                                  job.phase.startsWith('Discovering') ||
                                  job.phase.startsWith('Connecting') ? (
                                  (job.totalTables ?? 0) > 0 ? (
                                    <>{job.totalTables} tables found</>
                                  ) : null
                                ) : (job.totalTables ?? 0) > 0 ? (
                                  <>
                                    {job.processedTables}/{job.totalTables} tables
                                  </>
                                ) : null
                              ) : job.type === 'filesystem' ? (
                                // Filesystem jobs: show appropriate progress based on phase
                                job.phase.startsWith('Embedding') ? (
                                  <>
                                    {job.processedChunks.toLocaleString()}/
                                    {job.totalChunks.toLocaleString()} chunks
                                  </>
                                ) : job.phase.startsWith('Loading') ||
                                  job.phase.startsWith('Scanning') ? (
                                  <>
                                    {(job.processedFiles + job.skippedFiles).toLocaleString()}/
                                    {job.totalFiles.toLocaleString()} files
                                    {job.skippedFiles > 0 &&
                                      ` (${job.skippedFiles.toLocaleString()} unchanged)`}
                                  </>
                                ) : job.totalChunks > 0 ? (
                                  <>{job.totalChunks.toLocaleString()} chunks</>
                                ) : (
                                  <>
                                    {job.processedFiles.toLocaleString()}/
                                    {job.totalFiles.toLocaleString()} files
                                  </>
                                )
                              ) : job.type === 'pdm' ? (
                                // PDM jobs: phase already shows doc progress, just show chunk count
                                <>{job.totalChunks.toLocaleString()} chunks</>
                              ) : job.type === 'userspace_code' ? (
                                // User Space code jobs: show chunk progress during chunk-heavy
                                // phases, files/current file otherwise
                                ['Embedding', 'Indexing symbols', 'Finalizing'].includes(
                                  job.phase,
                                ) && job.totalChunks > 0 ? (
                                  <>
                                    {job.processedChunks.toLocaleString()}/
                                    {job.totalChunks.toLocaleString()} chunks
                                  </>
                                ) : job.currentFile ? (
                                  <>
                                    {job.processedFiles.toLocaleString()}/
                                    {job.totalFiles.toLocaleString()} files ({job.currentFile})
                                  </>
                                ) : (
                                  <>
                                    {job.processedFiles.toLocaleString()}/
                                    {job.totalFiles.toLocaleString()} files
                                  </>
                                )
                              ) : // Document jobs: show appropriate progress based on phase
                              job.phase === 'Embedding' ? (
                                <>
                                  {job.processedChunks.toLocaleString()}/
                                  {job.totalChunks.toLocaleString()} chunks
                                </>
                              ) : job.phase === 'Chunking' ? (
                                <>
                                  {job.processedChunks.toLocaleString()}/
                                  {job.totalChunks.toLocaleString()} documents
                                </>
                              ) : job.phase === 'Loading files' ||
                                job.phase === 'Scanning files' ? (
                                <>
                                  {job.processedFiles.toLocaleString()}/
                                  {job.totalFiles.toLocaleString()} files
                                </>
                              ) : job.totalChunks > 0 ? (
                                <>{job.totalChunks.toLocaleString()} chunks</>
                              ) : job.totalFiles > 0 ? (
                                <>
                                  {job.processedFiles.toLocaleString()}/
                                  {job.totalFiles.toLocaleString()} files
                                </>
                              ) : null}
                            </span>
                          </div>
                        </div>
                      ) : job.status === 'completed' ? (
                        <span className="progress-complete">
                          {job.type === 'schema' ? (
                            <>
                              {job.totalTables} tables, {job.totalChunks} chunks
                            </>
                          ) : job.type === 'filesystem' ? (
                            <>
                              {job.processedFiles > 0 ? (
                                <>
                                  {job.processedFiles} indexed, {job.totalChunks} chunks
                                  {job.skippedFiles > 0 && ` (${job.skippedFiles} unchanged)`}
                                </>
                              ) : job.skippedFiles > 0 ? (
                                <>All {job.skippedFiles} files unchanged</>
                              ) : (
                                <>No files to index</>
                              )}
                            </>
                          ) : job.type === 'userspace_code' ? (
                            <>
                              {job.totalFiles} files, {job.totalChunks} chunks
                            </>
                          ) : (
                            <>
                              {job.totalFiles} files, {job.totalChunks} chunks
                              {job.skippedFiles > 0 && ` (${job.skippedFiles} skipped)`}
                            </>
                          )}
                        </span>
                      ) : job.status === 'pending' ? (
                        <span className="progress-pending">
                          {job.type === 'userspace_code' && job.waitingForJobId
                            ? `Waiting for ${job.waitingForJobId} to finish`
                            : 'Waiting...'}
                        </span>
                      ) : job.status === 'cancelled' ? (
                        <span className="progress-cancelled">Cancelled</span>
                      ) : (
                        <span className="progress-failed">--</span>
                      )}
                    </td>
                    <td data-label="ID">
                      <code>{job.id.slice(0, 8)}</code>
                    </td>
                    <td data-label="Actions" className="sticky-action-cell">
                      <div className="actions-cell">
                        {actionLoading === job.id ? (
                          <span className="action-loading">...</span>
                        ) : (
                          <>
                            {isActive &&
                              cancellableJobType &&
                              (cancelConfirmId === job.id ? (
                                <div style={{ display: 'flex', gap: '4px' }}>
                                  <button
                                    className="action-btn action-btn-confirm"
                                    onClick={() =>
                                      confirmCancel(job.id, cancellableJobType, job.toolConfigId)
                                    }
                                    title="Confirm cancel"
                                  >
                                    Confirm
                                  </button>
                                  <button
                                    className="action-btn action-btn-secondary"
                                    onClick={() => setCancelConfirmId(null)}
                                    title="Cancel"
                                  >
                                    Back
                                  </button>
                                </div>
                              ) : (
                                <button
                                  className="action-btn action-btn-cancel"
                                  onClick={() => handleCancel(job.id)}
                                  title="Cancel this job"
                                >
                                  Cancel
                                </button>
                              ))}
                            {(job.status === 'failed' || job.status === 'cancelled') &&
                              actionableJobType &&
                              (retryConfirmId === job.id ? (
                                <div style={{ display: 'flex', gap: '4px' }}>
                                  <button
                                    className="action-btn action-btn-confirm"
                                    onClick={() =>
                                      confirmRetry(job.id, actionableJobType, job.toolConfigId)
                                    }
                                    title="Confirm retry"
                                  >
                                    Confirm
                                  </button>
                                  <button
                                    className="action-btn action-btn-secondary"
                                    onClick={() => setRetryConfirmId(null)}
                                    title="Cancel"
                                  >
                                    Back
                                  </button>
                                </div>
                              ) : (
                                <button
                                  className="action-btn action-btn-retry"
                                  onClick={() => handleRetry(job.id)}
                                  title="Retry this failed job"
                                >
                                  Retry
                                </button>
                              ))}
                          </>
                        )}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </JobsTableFrame>

          {hasMore && (
            <div style={{ textAlign: 'center', marginTop: '12px' }}>
              <button className="link-btn" onClick={() => setShowAll(!showAll)}>
                {showAll ? `Show Recent (${RECENT_LIMIT})` : `Show All (${allJobs.length})`}
              </button>
            </div>
          )}
        </>
      )}

      {selectedJob && (
        <IndexJobDetailsDialog
          job={selectedJob}
          onClose={() => {
            const jobIdentity = `${selectedJob.type}:${selectedJob.id}`;
            setSelectedJobIdentity(null);
            restoreDetailsFocus(jobIdentity);
          }}
          onCopySuccess={() => toast.success('Error message copied')}
          onCopyError={() => toast.error('Failed to copy error message')}
        />
      )}

      <ToastContainer toasts={toasts} onDismiss={toast.dismiss} />
    </section>
  );
}
