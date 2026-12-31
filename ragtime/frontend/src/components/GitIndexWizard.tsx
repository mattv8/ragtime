import { useCallback, useEffect, useRef, useState } from 'react';
import { api } from '@/api';
import {
  DesktopRequestError,
  type DesktopAnalysisResult,
  type DesktopGitWizardAdapter,
  type DesktopIndexSource,
  type DesktopSourceOptions,
} from '@/api/desktopIndexer';
import type {
  GitWebhookConfig,
  GitWebhookEnableResponse,
  IndexAnalysisResult,
  IndexJob,
  IndexInfo,
  OcrMode,
  OcrProvider,
  SearchMode,
  VectorStoreType,
} from '@/types';
import { GitSourceFields } from './GitSourceFields';
import { IndexConfigFields } from './IndexConfigFields';
import { IndexReviewAndConfig } from './IndexReviewAndConfig';
import {
  isSearchRebuildRejected,
  SearchModeField,
  SearchRebuild,
  useNewIndexSearch,
} from './SearchModeField';
import {
  isOcrTargetComplete,
  OcrVectorStoreFields,
  OCR_PROVIDER_LABELS,
} from './OcrVectorStoreFields';
import { ReindexIntervalSelect } from './ReindexIntervalSelect';
import { defaultScheduleStartMinute, defaultScheduleTimezone } from './ScheduleStartTimeInput';
import { GitWebhookSettings } from './GitWebhookSettings';
import {
  GitHistoryDepthAndAdvancedOptions,
  GitHistoryDepthField,
} from './GitHistoryDepthAndAdvancedOptions';
import { isGitAuthenticationError, useGitTokenValidation } from './gitTokenValidation';
import { IndexJobWarnings, getIndexJobWarningCount } from './shared/IndexJobWarnings';

type StatusType = 'info' | 'success' | 'error' | null;
type WizardStep = 'input' | 'analyzing' | 'review' | 'indexing';

/**
 * Compute clone timeout from depth using exponential scaling.
 * Matches backend logic in service.py: 5 min (shallow) -> 120 min (full).
 * Grows slowly at first, then rapidly as depth increases.
 */
function computeCloneTimeout(depth: number): number {
  const minTimeout = 5;
  const maxTimeout = 120;

  // depth=0 means full history
  if (depth === 0) return maxTimeout;

  // depth=1 means shallow clone
  if (depth === 1) return minTimeout;

  const maxDepth = 1001; // Slider full + sentinel
  const effectiveDepth = Math.min(depth, maxDepth);
  // Use power curve (exponent > 1) for slow-then-fast growth
  const factor = Math.pow(effectiveDepth / maxDepth, 2.5);
  const timeout = minTimeout + (maxTimeout - minTimeout) * factor;

  return Math.round(Math.max(minTimeout, Math.min(maxTimeout, timeout)));
}

const INDEX_JOB_POLL_INTERVAL_MS = 1000;

function isIndexJobTerminal(job: IndexJob | null): boolean {
  if (!job) return false;
  return job.status === 'completed' || job.status === 'failed' || job.status === 'interrupted';
}

function formatIndexJobPhase(job: IndexJob): string {
  const labels: Record<IndexJob['phase'], string> = {
    preparing: 'Preparing',
    cloning: 'Cloning repository',
    scanning: 'Scanning files',
    loading: 'Loading files',
    chunking: 'Chunking',
    embedding: 'Embedding',
    finalizing: 'Finalizing',
    completed: 'Completed',
    failed: 'Failed',
    cancelled: 'Cancelled',
  };
  return labels[job.phase] || 'Processing';
}

function hasIndexJobWarnings(job: IndexJob | null): boolean {
  return getIndexJobWarningCount(job?.warnings) > 0;
}

/**
 * Display percentage for the job. During the clone phase the overall
 * indexing percent is still 0, so surface the dedicated clone progress.
 */
function getIndexJobDisplayPercent(job: IndexJob): number {
  if (job.status === 'completed') return 100;
  if (job.phase === 'cloning' && typeof job.clone_progress === 'number') {
    return Math.max(0, Math.min(100, Math.round(job.clone_progress * 100)));
  }
  return Math.max(0, Math.min(100, Math.round(job.progress_percent)));
}

function getWebhookErrorMessage(prefix: string, err: unknown): string {
  return `${prefix}: ${err instanceof Error ? err.message : 'Request failed'}`;
}

interface GitIndexWizardProps {
  desktopAdapter?: DesktopGitWizardAdapter;
  onJobCreated?: () => void;
  onCancel?: () => void;
  onAnalysisStart?: () => void;
  onAnalysisComplete?: () => void;
  /** When provided, wizard operates in edit mode for an existing git index */
  editIndex?: IndexInfo;
  /** Called when config is saved in edit mode (without triggering re-index) */
  onConfigSaved?: (result?: { renamed: boolean }) => void;
  /** Called when user wants to navigate to settings */
  onNavigateToSettings?: () => void;
  /** If set, vector store type is locked (for consistency with existing indexes) */
  existingVectorStoreType?: VectorStoreType | null;
}

// Default file patterns to include all files
const DEFAULT_FILE_PATTERNS = '**/*';

function validDesktopGitUrl(value: string): boolean {
  try {
    const parsed = new URL(value);
    return (
      /^https:\/\/[^/?#@\\\s]+(?:\/[^?#\\\s]*)?$/i.test(value) &&
      parsed.protocol === 'https:' &&
      !parsed.username &&
      !parsed.password &&
      !parsed.search &&
      !parsed.hash
    );
  } catch {
    return false;
  }
}

type DesktopEditDefaults = {
  branch: string;
  searchMode: DesktopSourceOptions['search_mode'];
  includeCode: boolean;
  filePatterns: string;
  excludePatterns: string;
  needsToken: boolean;
};

function desktopEditDefaults(source: DesktopIndexSource | null): DesktopEditDefaults {
  return {
    branch: source?.branch ?? '',
    searchMode: source?.search_mode ?? 'hybrid',
    includeCode: source?.include_code ?? true,
    filePatterns: source?.file_patterns.join(', ') || DEFAULT_FILE_PATTERNS,
    excludePatterns: source?.exclude_patterns.join(', ') ?? '',
    needsToken: Boolean(source?.requires_token),
  };
}

function DesktopGitIndexWizard({
  desktopAdapter,
  onCancel,
  onJobCreated,
  onAnalysisStart,
  onAnalysisComplete,
  onConfigSaved,
}: GitIndexWizardProps & { desktopAdapter: DesktopGitWizardAdapter }) {
  const headingRef = useRef<HTMLHeadingElement>(null);
  const activeRef = useRef(true);
  const generationRef = useRef(0);
  const submittingRef = useRef(false);
  const latestDraftIdRef = useRef<string | null>(null);
  const startedOrDiscardedRef = useRef(false);
  const mountedRef = useRef(false);
  const editSource = desktopAdapter.editSource ?? null;
  const editDefaults = desktopEditDefaults(editSource);
  const [url, setUrl] = useState('');
  const [token, setToken] = useState('');
  const [isPrivate, setIsPrivate] = useState(false);
  const [branches, setBranches] = useState<string[]>([]);
  const [branch, setBranch] = useState(editDefaults.branch);
  const [searchMode, setSearchMode] = useState(editDefaults.searchMode);
  const [includeCode, setIncludeCode] = useState(editDefaults.includeCode);
  const [filePatterns, setFilePatterns] = useState(editDefaults.filePatterns);
  const [excludePatterns, setExcludePatterns] = useState(editDefaults.excludePatterns);
  const [expanded, setExpanded] = useState(Boolean(editSource));
  const [applied, setApplied] = useState(false);
  const [review, setReview] = useState<(DesktopAnalysisResult & { draft_id: string }) | null>(null);
  const [editAnalysis, setEditAnalysis] = useState<DesktopAnalysisResult | null>(null);
  const [needsToken, setNeedsToken] = useState(editDefaults.needsToken);
  const [showEditToken, setShowEditToken] = useState(false);
  const [stale, setStale] = useState(false);
  const [busy, setBusy] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');
  const [branchNotice, setBranchNotice] = useState('');
  const hasReview = review !== null;
  const editId = editSource?.id;

  useEffect(() => {
    activeRef.current = true;
    return () => {
      activeRef.current = false;
    };
  }, []);

  // Release an unstarted draft when the wizard unmounts, e.g. the card header × or leaving the route.
  useEffect(() => {
    const mounted = mountedRef;
    const latestDraftId = latestDraftIdRef;
    const startedOrDiscarded = startedOrDiscardedRef;
    mounted.current = true;
    return () => {
      mounted.current = false;
      // Defer so a StrictMode remount, which runs synchronously, can cancel the discard.
      queueMicrotask(() => {
        const draftId = latestDraftId.current;
        if (mounted.current || startedOrDiscarded.current || !draftId) return;
        startedOrDiscarded.current = true;
        void desktopAdapter.discardDraft?.(draftId).catch(() => {});
      });
    };
  }, [desktopAdapter]);

  // Move focus to the wizard heading on mount and when entering or leaving review.
  useEffect(() => {
    headingRef.current?.focus();
  }, [hasReview]);

  // Load a different source's values, ignoring any request still running for the old one.
  useEffect(() => {
    if (!editId) return;
    const next = desktopEditDefaults(desktopAdapter.editSource ?? null);
    generationRef.current += 1;
    setBranch(next.branch);
    setSearchMode(next.searchMode);
    setIncludeCode(next.includeCode);
    setFilePatterns(next.filePatterns);
    setExcludePatterns(next.excludePatterns);
    setNeedsToken(next.needsToken);
    setShowEditToken(false);
    setToken('');
    setBranches([]);
    setEditAnalysis(null);
    setStale(false);
    setApplied(false);
    setExpanded(true);
    setError('');
    // Only a different source id should reset the form.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [editId]);

  // Results from requests started before a cancel are ignored.
  const isCurrentRequest = (generation: number) =>
    activeRef.current && generation === generationRef.current;

  const options: DesktopSourceOptions = {
    search_mode: searchMode,
    include_code: includeCode,
    file_patterns: filePatterns
      .split(',')
      .map((value) => value.trim())
      .filter(Boolean),
    exclude_patterns: excludePatterns
      .split(',')
      .map((value) => value.trim())
      .filter(Boolean),
  };

  const repoUrl = editSource ? (editSource.url ?? '') : url;
  const usesToken = editSource ? needsToken || showEditToken : isPrivate;

  const loadBranches = async () => {
    if (!validDesktopGitUrl(repoUrl)) {
      setError('Enter a valid HTTPS Git URL without credentials, query, or fragment.');
      return;
    }
    const generation = generationRef.current;
    setBusy(true);
    setError('');
    setBranchNotice('');
    try {
      const result = await desktopAdapter.fetchBranches(
        repoUrl,
        usesToken ? token.trim() || undefined : undefined,
      );
      if (!isCurrentRequest(generation)) return;
      setBranches(result.branches);
      // Keep a branch the user already chose when the repository still has it.
      setBranch((current) =>
        current && result.branches.includes(current)
          ? current
          : result.default_branch || result.branches[0] || '',
      );
      if (result.visibility === 'error') {
        setError(result.message || 'Could not load branches.');
      } else if (result.branches.length === 0) {
        setBranchNotice(
          'No branches returned; enter a branch name manually or check repository permissions.',
        );
      }
    } catch (err) {
      if (!isCurrentRequest(generation)) return;
      setError(err instanceof Error ? err.message : 'Could not load branches.');
    } finally {
      if (isCurrentRequest(generation)) setBusy(false);
    }
  };

  const analyze = async () => {
    if (!validDesktopGitUrl(url)) {
      setError('Enter a valid HTTPS Git URL without credentials, query, or fragment.');
      return;
    }
    const generation = generationRef.current;
    setBusy(true);
    setError('');
    setStale(true);
    onAnalysisStart?.();
    try {
      const result = await desktopAdapter.analyzeDraft({
        ...options,
        draft_id: review?.draft_id,
        url,
        branch: branch || undefined,
        git_token: isPrivate ? token.trim() || undefined : undefined,
      });
      if (!isCurrentRequest(generation)) {
        // Cancelled while analyzing: release the draft the backend just created.
        void desktopAdapter.discardDraft?.(result.draft_id).catch(() => {});
        return;
      }
      latestDraftIdRef.current = result.draft_id;
      setReview(result);
      setStale(false);
      setApplied(false);
    } catch (err) {
      if (!isCurrentRequest(generation)) return;
      setError(err instanceof Error ? err.message : 'Analysis failed.');
    } finally {
      if (isCurrentRequest(generation)) setBusy(false);
      onAnalysisComplete?.();
    }
  };

  const analyzeExisting = async () => {
    if (!editSource || !desktopAdapter.analyzeSource) return;
    const generation = generationRef.current;
    setBusy(true);
    setError('');
    onAnalysisStart?.();
    try {
      const result = await desktopAdapter.analyzeSource(editSource.id, options);
      if (!isCurrentRequest(generation)) return;
      setEditAnalysis(result);
      setStale(false);
      setApplied(false);
    } catch (err) {
      if (!isCurrentRequest(generation)) return;
      setError(err instanceof Error ? err.message : 'Analysis failed.');
    } finally {
      if (isCurrentRequest(generation)) setBusy(false);
      onAnalysisComplete?.();
    }
  };

  const saveExisting = async () => {
    if (!editSource || !desktopAdapter.saveSource || submittingRef.current) return;
    const generation = generationRef.current;
    const submittedToken = token.trim();
    submittingRef.current = true;
    setSubmitting(true);
    desktopAdapter.onBusyChange?.(true);
    setBusy(true);
    setError('');
    try {
      await desktopAdapter.saveSource(editSource.id, {
        ...options,
        branch: branch.trim() || undefined,
        ...(submittedToken ? { git_token: submittedToken } : {}),
      });
      if (!isCurrentRequest(generation)) return;
      if (onConfigSaved) onConfigSaved();
      else onJobCreated?.();
    } catch (err) {
      if (!isCurrentRequest(generation)) return;
      if (err instanceof DesktopRequestError && (err.status === 401 || err.status === 403)) {
        setNeedsToken(true);
        setToken('');
        setError(
          submittedToken
            ? "That token didn't work. Check that it can read this repository."
            : 'Enter a personal access token to refresh this repository.',
        );
        return;
      }
      setError(err instanceof Error ? err.message : 'Could not save this repository.');
    } finally {
      submittingRef.current = false;
      if (activeRef.current) setSubmitting(false);
      desktopAdapter.onBusyChange?.(false);
      if (isCurrentRequest(generation)) setBusy(false);
    }
  };

  const start = async () => {
    if (!review || stale || review.over_limit || busy || submittingRef.current) return;
    const generation = generationRef.current;
    // The draft is being consumed; an unmount during the request must not discard it.
    startedOrDiscardedRef.current = true;
    submittingRef.current = true;
    setSubmitting(true);
    desktopAdapter.onBusyChange?.(true);
    setBusy(true);
    setError('');
    try {
      await desktopAdapter.startDraft(review.draft_id, review.review_token, options);
      if (!isCurrentRequest(generation)) return;
      onJobCreated?.();
    } catch (err) {
      // The draft was not consumed, so it may still be released on unmount.
      startedOrDiscardedRef.current = false;
      if (!isCurrentRequest(generation)) return;
      setError(err instanceof Error ? err.message : 'Could not start indexing.');
      setBusy(false);
    } finally {
      submittingRef.current = false;
      if (activeRef.current) setSubmitting(false);
      desktopAdapter.onBusyChange?.(false);
    }
  };

  const cancel = () => {
    if (submittingRef.current) return;
    generationRef.current += 1;
    setBusy(false);
    if (review && desktopAdapter.discardDraft) {
      startedOrDiscardedRef.current = true;
      void desktopAdapter.discardDraft(review.draft_id).catch(() => {});
    }
    onCancel?.();
  };

  const clearFields = () => {
    setUrl('');
    setToken('');
    setIsPrivate(false);
    setBranches([]);
    setBranch('');
    setBranchNotice('');
    setSearchMode('hybrid');
    setIncludeCode(true);
    setFilePatterns(DEFAULT_FILE_PATTERNS);
    setExcludePatterns('');
    setExpanded(false);
    setError('');
  };

  const handleWizardKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'Escape') {
      event.stopPropagation();
      cancel();
    }
  };

  const applySuggestions = (suggestions: string[]) => {
    setExcludePatterns([...new Set([...options.exclude_patterns, ...suggestions])].join(', '));
    setExpanded(true);
    setApplied(true);
    setStale(true);
  };

  const changeSearchMode = (mode: DesktopSourceOptions['search_mode']) => {
    setSearchMode(mode);
    setStale(true);
  };
  const changeIncludeCode = (checked: boolean) => {
    setIncludeCode(checked);
    setStale(true);
  };
  const changeFilePatterns = (value: string) => {
    setFilePatterns(value);
    setStale(true);
  };
  const changeExcludePatterns = (value: string) => {
    setExcludePatterns(value);
    setStale(true);
  };

  if (!desktopAdapter.gitAvailable) {
    return (
      <div id="desktop-git-index-wizard" onKeyDown={handleWizardKeyDown}>
        <h3 ref={headingRef} tabIndex={-1}>
          Add Git repository
        </h3>
        <p role="alert">
          Git 2.31 or later is not installed on this computer. Install Git to index remote
          repositories; local folders still work.
        </p>
        <button type="button" className="btn btn-secondary" onClick={cancel} disabled={submitting}>
          Cancel
        </button>
      </div>
    );
  }

  const searchModeSlot = (
    <SearchModeField
      id="desktop-git-search-mode"
      mode={searchMode}
      provider="builtin"
      disabled={busy}
      onChange={changeSearchMode}
    />
  );

  const includeCodeSlot = (
    <>
      <label className="checkbox-label">
        <input
          type="checkbox"
          checked={includeCode}
          disabled={busy}
          onChange={(event) => changeIncludeCode(event.target.checked)}
        />{' '}
        Include code files
      </label>
      <p className="fieldset-help">
        Code is searchable here and can be read by chats that use this repository.
      </p>
    </>
  );

  const advancedSummaryStyle = {
    cursor: 'pointer',
    color: 'var(--color-text-primary)',
    fontWeight: 500,
  };

  const inputView = (
    <>
      <h3 ref={headingRef} tabIndex={-1}>
        Add Git repository
      </h3>
      {error && <p role="alert">{error}</p>}
      <GitSourceFields
        idPrefix="desktop-git"
        gitUrl={url}
        onGitUrlChange={(next) => {
          setUrl(next);
          setBranches([]);
          setBranch('');
          setBranchNotice('');
        }}
        urlInputType="url"
        urlPlaceholder="https://github.com/owner/repo.git"
        urlHelpText="HTTPS repository URL without credentials, query, or fragment."
        isPrivateRepo={isPrivate}
        onPrivateRepoChange={setIsPrivate}
        privateLabel="Private repository (requires personal access token)"
        privateCheckboxBeforeBranch={true}
        credentialsSlot={
          isPrivate ? (
            <div className="form-group">
              <label htmlFor="desktop-git-token">Personal access token</label>
              <input
                id="desktop-git-token"
                type="password"
                autoComplete="off"
                value={token}
                disabled={busy}
                onChange={(event) => setToken(event.target.value)}
              />
            </div>
          ) : null
        }
        branchActionSlot={
          <div style={{ marginBottom: 'var(--space-sm)' }}>
            <button
              type="button"
              className="btn btn-secondary"
              disabled={busy}
              onClick={() => void loadBranches()}
            >
              Load branches
            </button>
          </div>
        }
        branches={branches}
        selectedBranch={branch}
        onBranchChange={setBranch}
        branchNotice={branchNotice}
        disabled={busy}
      />
      {searchModeSlot}
      {includeCodeSlot}
      <details
        data-desktop-filters
        open={expanded}
        onToggle={(event) => setExpanded(event.currentTarget.open)}
      >
        <summary style={advancedSummaryStyle}>Advanced Options</summary>
        <IndexConfigFields
          idPrefix="desktop-git"
          isLoading={busy}
          filePatterns={filePatterns}
          setFilePatterns={changeFilePatterns}
          excludePatterns={excludePatterns}
          setExcludePatterns={changeExcludePatterns}
        />
      </details>
      {busy && <p role="status">Analyzing…</p>}
      <div className="wizard-actions" data-wizard-actions>
        <button type="button" className="btn btn-secondary" onClick={cancel} disabled={submitting}>
          Cancel
        </button>
        <button type="button" className="btn btn-secondary" onClick={clearFields} disabled={busy}>
          Clear Fields
        </button>
        <button
          type="button"
          className="btn btn-secondary"
          disabled={busy}
          onClick={() => void analyze()}
        >
          Analyze Repository
        </button>
      </div>
    </>
  );

  const reviewView = review ? (
    <IndexReviewAndConfig
      idPrefix="desktop-git-review"
      heading={`Analysis Results for: ${review.label || url}`}
      headingRef={headingRef}
      contextPills={
        review.branch || review.commit_sha ? (
          <>
            {review.branch && <span className="meta-pill">{review.branch}</span>}
            {review.commit_sha && (
              <span className="meta-pill">{review.commit_sha.slice(0, 7)}</span>
            )}
          </>
        ) : undefined
      }
      analysisResult={review}
      chunkLimit={review.chunk_limit || 8192}
      exclusionsApplied={applied}
      onApplySuggestedExclusions={() => applySuggestions(review.suggested_exclusions)}
      searchModeSlot={searchModeSlot}
      platformFieldsSlot={includeCodeSlot}
      filePatterns={filePatterns}
      onFilePatternsChange={changeFilePatterns}
      excludePatterns={excludePatterns}
      onExcludePatternsChange={changeExcludePatterns}
      patternsExpanded={expanded}
      onPatternsExpandedChange={setExpanded}
      reanalyzeFooter={
        <button
          type="button"
          className="btn btn-secondary"
          disabled={busy}
          onClick={() => void analyze()}
          style={{ marginTop: 'var(--space-xs)' }}
        >
          Re-analyze
        </button>
      }
      alertsSlot={
        <>
          {error && <p role="alert">{error}</p>}
          {busy && !submitting && <p role="status">Analyzing…</p>}
          {review.over_limit && (
            <p id="desktop-git-over-limit" role="alert">
              This repository exceeds the 8,192-chunk limit. Exclude more files, then re-analyze.
            </p>
          )}
          {!busy && stale && (
            <p role="status">Review is out of date. Re-analyze before indexing.</p>
          )}
        </>
      }
      actionsSlot={
        <>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={cancel}
            disabled={submitting}
          >
            Cancel
          </button>
          <button
            type="button"
            className="btn btn-secondary"
            disabled={busy}
            onClick={() => {
              setReview(null);
              setStale(false);
            }}
          >
            Back
          </button>
          {stale && (
            <button
              type="button"
              className="btn btn-secondary"
              disabled={busy}
              onClick={() => void analyze()}
            >
              Re-analyze
            </button>
          )}
          <button
            type="button"
            className="btn"
            disabled={busy || stale || review.over_limit}
            aria-describedby={review.over_limit ? 'desktop-git-over-limit' : undefined}
            onClick={() => void start()}
          >
            {submitting ? 'Starting…' : 'Start Indexing'}
          </button>
        </>
      }
      disabled={busy}
    />
  ) : null;

  const editBranchAndTokenSlot = editSource ? (
    <div id="desktop-git-edit-source">
      {editSource.url && (
        <div style={{ marginBottom: 'var(--space-sm)' }}>
          <button
            type="button"
            className="btn btn-secondary"
            disabled={busy}
            onClick={() => void loadBranches()}
          >
            Load branches
          </button>
        </div>
      )}
      <div className="form-group">
        <label htmlFor="desktop-git-edit-branch">Branch</label>
        {branches.length ? (
          <select
            id="desktop-git-edit-branch"
            value={branch}
            disabled={busy}
            onChange={(event) => setBranch(event.target.value)}
          >
            {branches.map((name) => (
              <option key={name}>{name}</option>
            ))}
          </select>
        ) : (
          <input
            id="desktop-git-edit-branch"
            type="text"
            value={branch}
            disabled={busy}
            onChange={(event) => setBranch(event.target.value)}
          />
        )}
      </div>
      {branchNotice && <p role="status">{branchNotice}</p>}
      {!needsToken && (
        <label className="checkbox-label">
          <input
            type="checkbox"
            checked={showEditToken}
            disabled={busy}
            onChange={(event) => setShowEditToken(event.target.checked)}
          />{' '}
          Provide personal access token
        </label>
      )}
      {(needsToken || showEditToken) && (
        <div className="form-group">
          <label htmlFor="desktop-git-edit-token">Personal access token</label>
          <input
            id="desktop-git-edit-token"
            type="password"
            autoComplete="off"
            value={token}
            disabled={busy}
            aria-describedby="desktop-git-edit-token-help"
            onChange={(event) => setToken(event.target.value)}
          />
          <small id="desktop-git-edit-token-help" className="field-help">
            {needsToken
              ? "This repository needs a read-only access token. Ragtime uses it for this fetch and doesn't save it."
              : "Read-only personal access token. Ragtime uses it for this fetch and doesn't save it."}
          </small>
        </div>
      )}
    </div>
  ) : null;

  const editView = editSource ? (
    <IndexReviewAndConfig
      idPrefix="desktop-git-edit"
      heading={`Edit ${editSource.label}`}
      headingRef={headingRef}
      contextPills={
        <>
          {editSource.url && <span className="meta-pill path">{editSource.url}</span>}
          {editSource.branch && <span className="meta-pill">{editSource.branch}</span>}
          {editSource.commit_sha && (
            <span className="meta-pill">{editSource.commit_sha.slice(0, 7)}</span>
          )}
        </>
      }
      analysisResult={editAnalysis}
      chunkLimit={editAnalysis?.chunk_limit || 8192}
      exclusionsApplied={applied}
      onApplySuggestedExclusions={() => applySuggestions(editAnalysis?.suggested_exclusions ?? [])}
      searchModeSlot={searchModeSlot}
      platformFieldsSlot={includeCodeSlot}
      beforeAdvancedSlot={editBranchAndTokenSlot}
      filePatterns={filePatterns}
      onFilePatternsChange={changeFilePatterns}
      excludePatterns={excludePatterns}
      onExcludePatternsChange={changeExcludePatterns}
      patternsExpanded={expanded}
      onPatternsExpandedChange={setExpanded}
      alertsSlot={
        <>
          {error && <p role="alert">{error}</p>}
          {busy && !submitting && <p role="status">Analyzing…</p>}
          {editAnalysis?.over_limit && (
            <p id="desktop-git-edit-over-limit" role="alert">
              This repository exceeds the 8,192-chunk limit. Exclude more files, then re-analyze.
            </p>
          )}
          {editAnalysis && stale && (
            <p role="status">
              {editAnalysis.over_limit
                ? 'Re-analyze to check whether the repository is now within the 8,192-chunk limit.'
                : 'Settings changed. Re-analyze to update these estimates.'}
            </p>
          )}
        </>
      }
      actionsSlot={
        <>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={cancel}
            disabled={submitting}
          >
            Cancel
          </button>
          <button
            type="button"
            className="btn btn-secondary"
            disabled={busy || !desktopAdapter.analyzeSource}
            onClick={() => void analyzeExisting()}
          >
            Re-analyze
          </button>
          <button
            type="button"
            className="btn"
            disabled={busy || Boolean(editAnalysis?.over_limit) || (needsToken && !token.trim())}
            aria-describedby={editAnalysis?.over_limit ? 'desktop-git-edit-over-limit' : undefined}
            onClick={() => void saveExisting()}
          >
            {submitting ? 'Saving…' : 'Save & rescan'}
          </button>
        </>
      }
      disabled={busy}
    />
  ) : null;

  return (
    <div id="desktop-git-index-wizard" onKeyDown={handleWizardKeyDown}>
      {editSource ? editView : review ? reviewView : inputView}
    </div>
  );
}

export function GitIndexWizard(props: GitIndexWizardProps) {
  return props.desktopAdapter ? (
    <DesktopGitIndexWizard {...props} desktopAdapter={props.desktopAdapter} />
  ) : (
    <WebGitIndexWizard {...props} />
  );
}

function WebGitIndexWizard({
  onJobCreated,
  onCancel,
  onAnalysisStart,
  onAnalysisComplete,
  editIndex,
  onConfigSaved,
  onNavigateToSettings,
  existingVectorStoreType,
}: GitIndexWizardProps) {
  const isEditMode = !!editIndex;
  const { mode, provider, setChoice, setDefaults, failDefaults, defaults, ready } =
    useNewIndexSearch();
  const [editingSearch, setEditingSearch] = useState(false);
  const [pullUnconfirmed, setPullUnconfirmed] = useState(false);
  const [checkingJobs, setCheckingJobs] = useState(isEditMode);
  const existingMode = editIndex?.search_mode ?? editIndex?.config_snapshot?.search_mode;

  const [isLoading, setIsLoading] = useState(false);
  const [status, setStatus] = useState<{ type: StatusType; message: string }>({
    type: null,
    message: '',
  });
  const [wizardStep, setWizardStep] = useState<WizardStep>('input');
  const [analysisResult, setAnalysisResult] = useState<IndexAnalysisResult | null>(null);
  const [indexingJob, setIndexingJob] = useState<IndexJob | null>(null);
  const activeJob = indexingJob?.status === 'pending' || indexingJob?.status === 'processing';
  const jobBlocked = checkingJobs || activeJob || pullUnconfirmed;
  const [terminalAnnouncement, setTerminalAnnouncement] = useState('');
  const notifiedJobCreatedRef = useRef(false);
  const webhookRequestRef = useRef(0);
  const branchRequestRef = useRef(0);

  const [gitUrl, setGitUrl] = useState(editIndex?.source || '');
  const [gitToken, setGitToken] = useState('');
  const [isPrivateRepo, setIsPrivateRepo] = useState(false);
  const [hasStoredToken, setHasStoredToken] = useState(editIndex?.has_stored_token || false);
  const [replacementMode, setReplacementMode] = useState(false);
  const [requiresTokenRepair, setRequiresTokenRepair] = useState(false);
  const [repoVisibility, setRepoVisibility] = useState<'public' | 'private' | 'error' | null>(null);
  const [checkingVisibility, setCheckingVisibility] = useState(false);
  const [branches, setBranches] = useState<string[]>([]);
  const [selectedBranch, setSelectedBranch] = useState(editIndex?.git_branch || '');
  const [loadingBranches, setLoadingBranches] = useState(false);
  const [branchError, setBranchError] = useState<string | null>(null);

  // Initialize from editIndex config_snapshot if available
  const configSnapshot = editIndex?.config_snapshot;
  const [filePatterns, setFilePatterns] = useState(
    configSnapshot?.file_patterns?.join(', ') || DEFAULT_FILE_PATTERNS,
  );
  const [excludePatterns, setExcludePatterns] = useState(
    configSnapshot?.exclude_patterns?.join(', ') || '',
  );
  const [chunkSize, setChunkSize] = useState(configSnapshot?.chunk_size || 1000);
  const [chunkOverlap, setChunkOverlap] = useState(configSnapshot?.chunk_overlap || 200);
  const [maxFileSizeKb, setMaxFileSizeKb] = useState(configSnapshot?.max_file_size_kb || 500);
  const [ocrMode, setOcrMode] = useState<OcrMode>(configSnapshot?.ocr_mode || 'disabled');
  const [ocrProvider, setOcrProvider] = useState<OcrProvider | null>(
    configSnapshot?.ocr_provider ?? null,
  );
  const [ocrVisionModel, setOcrVisionModel] = useState(configSnapshot?.ocr_vision_model || '');
  const [vectorStoreType, setVectorStoreType] = useState<VectorStoreType>(
    existingVectorStoreType ?? editIndex?.vector_store_type ?? 'faiss',
  );
  const [visionOcrAvailable] = useState(true);
  const [defaultOcrProviderLabel, setDefaultOcrProviderLabel] = useState<string | undefined>(
    undefined,
  );
  const [defaultOcrProvider, setDefaultOcrProvider] = useState<OcrProvider | null>(null);
  const [defaultOcrVisionModelLabel, setDefaultOcrVisionModelLabel] = useState<string | undefined>(
    undefined,
  );
  const [gitCloneTimeoutMinutes, setGitCloneTimeoutMinutes] = useState(
    configSnapshot?.git_clone_timeout_minutes || 5,
  );
  const [gitHistoryDepth, setGitHistoryDepth] = useState(configSnapshot?.git_history_depth ?? 1);
  const [reindexIntervalHours, setReindexIntervalHours] = useState(
    configSnapshot?.reindex_interval_hours || 0,
  );
  const [reindexStartMinute, setReindexStartMinute] = useState<number | null>(
    configSnapshot?.reindex_start_minute ?? null,
  );
  const [reindexTimezone, setReindexTimezone] = useState<string | null>(
    configSnapshot?.reindex_timezone ?? null,
  );
  const [timeoutManuallySet, setTimeoutManuallySet] = useState(false); // Track if user overrode timeout
  const [exclusionsApplied, setExclusionsApplied] = useState(false);
  const [patternsExpanded, setPatternsExpanded] = useState(isEditMode); // Expand by default in edit mode
  const [description, setDescription] = useState(editIndex?.description || '');
  const [indexName, setIndexName] = useState(editIndex?.display_name || editIndex?.name || '');
  const [configureWebhookAfterCreate, setConfigureWebhookAfterCreate] = useState(false);
  const [webhookConfig, setWebhookConfig] = useState<GitWebhookConfig | null>(null);
  const [revealedWebhookSecret, setRevealedWebhookSecret] = useState<string | null>(null);
  const [webhookError, setWebhookError] = useState<string | null>(null);
  const [webhookRequestState, setWebhookRequestState] = useState<'idle' | 'loading' | 'mutating'>(
    'idle',
  );
  const tokenValidation = useGitTokenValidation(gitUrl, editIndex?.name);
  const invalidateTokenValidation = tokenValidation.invalidate;
  const hasReplacementToken = Boolean(gitToken.trim());
  const isSshGitUrl = /^git@[^:]+:[^/]+\/[^/]+(?:\.git)?$/.test(gitUrl);
  const tokenActionBlocked =
    (hasReplacementToken && tokenValidation.state !== 'valid') ||
    (!isSshGitUrl && requiresTokenRepair && !hasReplacementToken) ||
    (!isSshGitUrl && isPrivateRepo && !hasStoredToken && !hasReplacementToken);

  const showTokenRepair =
    replacementMode ||
    (!isSshGitUrl && requiresTokenRepair) ||
    (!isSshGitUrl && isPrivateRepo) ||
    (!isEditMode && !hasStoredToken && !isSshGitUrl && isPrivateRepo);
  const handleTokenChange = (value: string) => {
    setGitToken(value);
    tokenValidation.invalidate();
  };
  const guardTokenAction = () => {
    if (!tokenActionBlocked) return false;
    setStatus({
      type: 'error',
      message: hasReplacementToken
        ? 'Check the replacement token before continuing.'
        : 'A replacement token is required to restore repository access.',
    });
    return true;
  };

  useEffect(() => {
    return () => {
      webhookRequestRef.current += 1;
    };
  }, []);

  const loadWebhookState = useCallback(async (name: string) => {
    const requestId = webhookRequestRef.current + 1;
    webhookRequestRef.current = requestId;
    setWebhookRequestState('loading');
    setWebhookError(null);

    try {
      const nextConfig = await api.getIndexWebhook(name);
      if (requestId !== webhookRequestRef.current) {
        return;
      }
      if (nextConfig.enabled) {
        setReindexIntervalHours(0);
        setReindexStartMinute(null);
        setReindexTimezone(null);
      }
      setWebhookConfig(nextConfig);
    } catch (err) {
      if (requestId !== webhookRequestRef.current) {
        return;
      }
      setWebhookError(getWebhookErrorMessage('Failed to load webhook settings', err));
    } finally {
      if (requestId === webhookRequestRef.current) {
        setWebhookRequestState('idle');
      }
    }
  }, []);

  const applyWebhookMutation = useCallback(
    async (
      runMutation: () => Promise<void | GitWebhookConfig | GitWebhookEnableResponse>,
      fallbackConfig?: GitWebhookConfig,
    ): Promise<boolean> => {
      const requestId = webhookRequestRef.current + 1;
      webhookRequestRef.current = requestId;
      setWebhookRequestState('mutating');
      setWebhookError(null);

      try {
        const result = await runMutation();
        if (requestId !== webhookRequestRef.current) {
          return false;
        }

        let reflectedLocally = false;

        if (result) {
          setWebhookConfig({
            enabled: result.enabled,
            paused: result.paused,
            webhook_url: result.webhook_url,
            provider: result.provider,
            branch: result.branch,
            created_at: result.created_at,
          });
          setRevealedWebhookSecret('secret' in result ? result.secret || null : null);
          reflectedLocally = true;
        } else if (fallbackConfig) {
          setWebhookConfig(fallbackConfig);
          setRevealedWebhookSecret(null);
          reflectedLocally = true;
        }
        if (requestId !== webhookRequestRef.current) {
          return false;
        }
        return reflectedLocally;
      } catch (err) {
        if (requestId !== webhookRequestRef.current) {
          return false;
        }
        setWebhookError(getWebhookErrorMessage('Webhook setup failed', err));
        return false;
      } finally {
        if (requestId === webhookRequestRef.current) {
          setWebhookRequestState('idle');
        }
      }
    },
    [],
  );

  // Auto-update timeout when depth changes (unless user manually overrode it)
  useEffect(() => {
    if (!timeoutManuallySet) {
      const computed = computeCloneTimeout(gitHistoryDepth);
      setGitCloneTimeoutMinutes(computed);
    }
  }, [gitHistoryDepth, timeoutManuallySet]);

  // Sync state when editIndex changes (for when modal reopens with different index)
  useEffect(() => {
    if (editIndex) {
      setIndexName(editIndex.display_name || editIndex.name || '');
      setGitUrl(editIndex.source || '');
      setSelectedBranch(editIndex.git_branch || '');
      setDescription(editIndex.description || '');
      setHasStoredToken(editIndex.has_stored_token || false);
      setReplacementMode(false);
      setRequiresTokenRepair(false);
      setGitToken('');
      const snapshot = editIndex.config_snapshot;
      if (snapshot) {
        setFilePatterns(snapshot.file_patterns?.join(', ') || DEFAULT_FILE_PATTERNS);
        setExcludePatterns(snapshot.exclude_patterns?.join(', ') || '');
        setChunkSize(snapshot.chunk_size || 1000);
        setChunkOverlap(snapshot.chunk_overlap || 200);
        setMaxFileSizeKb(snapshot.max_file_size_kb || 500);
        setOcrMode(snapshot.ocr_mode || 'disabled');
        setOcrProvider(snapshot.ocr_provider ?? null);
        setOcrVisionModel(snapshot.ocr_vision_model || '');
        setReindexIntervalHours(snapshot.reindex_interval_hours || 0);
        setReindexStartMinute(snapshot.reindex_start_minute ?? null);
        setReindexTimezone(snapshot.reindex_timezone ?? null);

        // Use nullish coalescing - 0 is a valid depth (full history)
        const loadedDepth = snapshot.git_history_depth ?? 1;
        const loadedTimeout = snapshot.git_clone_timeout_minutes ?? 5;
        const expectedTimeout = computeCloneTimeout(loadedDepth);

        setGitHistoryDepth(loadedDepth);
        setGitCloneTimeoutMinutes(loadedTimeout);
        // If timeout differs from what would be auto-computed, mark as manually set
        setTimeoutManuallySet(loadedTimeout !== expectedTimeout);
      } else {
        setFilePatterns(DEFAULT_FILE_PATTERNS);
        setExcludePatterns('');
        setChunkSize(1000);
        setChunkOverlap(200);
        setMaxFileSizeKb(500);
        setOcrMode('disabled');
        setOcrProvider(null);
        setOcrVisionModel('');
        setReindexIntervalHours(0);
        setReindexStartMinute(null);
        setReindexTimezone(null);
        setGitCloneTimeoutMinutes(5);
        setGitHistoryDepth(1);
        setTimeoutManuallySet(false);
      }
      setPatternsExpanded(true);
      setConfigureWebhookAfterCreate(false);
      setWebhookConfig(null);
      setRevealedWebhookSecret(null);
      setWebhookError(null);
      setWebhookRequestState('idle');
      webhookRequestRef.current += 1;
    }
  }, [editIndex]);

  useEffect(() => {
    if (!isEditMode || editIndex?.source_type !== 'git' || !editIndex?.name) {
      return;
    }

    void loadWebhookState(editIndex.name);
  }, [editIndex?.name, editIndex?.source_type, isEditMode, loadWebhookState]);

  useEffect(() => {
    let cancelled = false;
    setEditingSearch(false);
    setPullUnconfirmed(false);
    if (!editIndex?.name) {
      setCheckingJobs(false);
      return;
    }
    setCheckingJobs(true);
    api
      .listJobs()
      .then((jobs) => {
        if (cancelled) return;
        const active = jobs.find(
          (job) =>
            job.name === editIndex.name &&
            (job.status === 'pending' || job.status === 'processing'),
        );
        setIndexingJob(active ?? null);
        setCheckingJobs(false);
      })
      .catch(() => {
        if (cancelled) return;
        setCheckingJobs(false);
        setPullUnconfirmed(true);
        setStatus({
          type: 'error',
          message: 'Could not check indexing jobs. Reopen this index to try again.',
        });
      });
    return () => {
      cancelled = true;
    };
  }, [editIndex?.name]);

  useEffect(() => {
    let cancelled = false;
    api
      .getSettings()
      .then((response) => {
        if (cancelled) return;
        const settings = response.settings;
        setDefaults(settings);
        if (settings.default_ocr_provider) {
          setDefaultOcrProvider(settings.default_ocr_provider);
          setDefaultOcrProviderLabel(
            OCR_PROVIDER_LABELS[settings.default_ocr_provider] || settings.default_ocr_provider,
          );
        }
        if (settings.default_ocr_vision_model) {
          setDefaultOcrVisionModelLabel(settings.default_ocr_vision_model);
        }
      })
      .catch(() => {
        if (!cancelled) failDefaults();
      });
    return () => {
      cancelled = true;
    };
  }, [defaults.requestKey, failDefaults, setDefaults]);

  // Check repo visibility in edit mode to detect if repo became private
  useEffect(() => {
    if (!isEditMode || !editIndex?.source) return;

    let cancelled = false;
    const checkVisibility = async () => {
      setCheckingVisibility(true);
      try {
        const result = await api.checkRepoVisibility({
          git_url: editIndex.source!,
          index_name: editIndex.name,
        });

        if (cancelled) return;
        if (result.visibility === 'private') {
          setRepoVisibility('private');
          setIsPrivateRepo(true);
          setHasStoredToken(result.has_stored_token);
          setRequiresTokenRepair(result.needs_token);
          if (result.message) setBranchError(result.message);
        } else if (result.visibility === 'public') {
          setRepoVisibility('public');
          setIsPrivateRepo(false);
          if (result.has_stored_token) setHasStoredToken(true);
          setRequiresTokenRepair(result.needs_token);
          if (result.needs_token) setBranchError(result.message);
          else setBranchError(null);
        } else {
          setRepoVisibility('error');
          setHasStoredToken(result.has_stored_token);
          setRequiresTokenRepair(result.needs_token);
          if (result.message) setBranchError(result.message);
        }
      } catch {
        // Silently fail - don't break the UI
      } finally {
        if (!cancelled) setCheckingVisibility(false);
      }
    };

    void checkVisibility();
    return () => {
      cancelled = true;
    };
  }, [isEditMode, editIndex?.source, editIndex?.name]);

  const resetState = useCallback(() => {
    setIsLoading(false);
    setStatus({ type: null, message: '' });
    setWizardStep('input');
    setAnalysisResult(null);
    setIndexingJob(null);
    notifiedJobCreatedRef.current = false;
    setGitUrl('');
    setGitToken('');
    setReplacementMode(false);
    setRequiresTokenRepair(false);
    setRepoVisibility(null);
    tokenValidation.invalidate();
    setIsPrivateRepo(false);
    setBranches([]);
    setSelectedBranch('');
    setBranchError(null);
    setFilePatterns(DEFAULT_FILE_PATTERNS);
    setExcludePatterns('');
    setChunkSize(1000);
    setChunkOverlap(200);
    setMaxFileSizeKb(500);
    setOcrMode('disabled');
    setOcrProvider(null);
    setOcrVisionModel('');
    setVectorStoreType('faiss');
    setChoice(undefined);
    setReindexIntervalHours(0);
    setReindexStartMinute(null);
    setReindexTimezone(null);
    setExclusionsApplied(false);
    setPatternsExpanded(false);
    setConfigureWebhookAfterCreate(false);
    setWebhookConfig(null);
    setRevealedWebhookSecret(null);
    setWebhookError(null);
    setWebhookRequestState('idle');
    webhookRequestRef.current += 1;
  }, [tokenValidation, setChoice]);

  /**
   * Parse a Git URL to extract the repository name.
   * Used for generating index names and URL validation.
   */
  const parseGitUrl = useCallback((url: string): { repo: string } | null => {
    if (!url || typeof url !== 'string') {
      return null;
    }

    // HTTPS format: https://github.com/owner/repo.git
    const httpsMatch = url.match(/^https?:\/\/[^/]+\/[^/]+\/([^/]+?)(\.git)?$/);
    if (httpsMatch) {
      return { repo: httpsMatch[1] };
    }

    // SSH format: git@github.com:owner/repo.git
    const sshMatch = url.match(/^git@[^:]+:[^/]+\/([^/]+?)(\.git)?$/);
    if (sshMatch) {
      return { repo: sshMatch[1] };
    }

    return null;
  }, []);

  const fetchBranches = useCallback(
    async (url: string, token?: string, silent404 = false) => {
      if (!url) {
        setBranches([]);
        setBranchError(null);
        return;
      }

      const request = ++branchRequestRef.current;
      setLoadingBranches(true);
      setBranchError(null);

      try {
        const result = await api.fetchBranches({
          git_url: url,
          git_token: token || undefined,
          index_name: editIndex?.name,
        });

        if (request !== branchRequestRef.current) return;
        if (result.error) {
          if (!silent404 && result.error) {
            setBranchError(result.error);
          }
          setBranches([]);
          return;
        }

        const branchNames = result.branches;
        setBranches(branchNames);

        if (branchNames.length > 0 && !selectedBranch) {
          const defaultBranch = branchNames.includes('main')
            ? 'main'
            : branchNames.includes('master')
              ? 'master'
              : branchNames[0];
          setSelectedBranch(defaultBranch);
        }
      } catch {
        if (request !== branchRequestRef.current) return;
        if (!silent404) {
          setBranchError('Failed to fetch branches');
        }
        setBranches([]);
      } finally {
        if (request === branchRequestRef.current) setLoadingBranches(false);
      }
    },
    [editIndex?.name, selectedBranch],
  );

  // Fetch branches on mount in edit mode (if we have a git URL)
  useEffect(() => {
    if (isEditMode && editIndex?.source) {
      // Immediately try to fetch branches for the existing URL
      fetchBranches(editIndex.source, undefined, true);
    }
  }, [isEditMode, editIndex?.source, fetchBranches]);

  useEffect(() => {
    if (!gitUrl) {
      setBranches([]);
      if (!isEditMode) {
        setSelectedBranch('');
      }
      setBranchError(null);
      return;
    }

    if (!isEditMode && !isPrivateRepo && !gitToken.trim())
      void fetchBranches(gitUrl, undefined, true);
  }, [fetchBranches, gitToken, gitUrl, isEditMode, isPrivateRepo]);

  useEffect(() => {
    if (tokenValidation.state === 'valid' && gitToken.trim()) {
      void fetchBranches(gitUrl, gitToken, false);
    }
  }, [fetchBranches, gitToken, gitUrl, tokenValidation.state]);

  // Poll the indexing job so the wizard can show live clone/indexing progress.
  const indexingJobId = indexingJob?.id ?? null;
  const indexingJobStatus = indexingJob?.status ?? null;
  useEffect(() => {
    if (!indexingJobId || (indexingJobStatus !== 'pending' && indexingJobStatus !== 'processing')) {
      return;
    }
    const jobId = indexingJobId;
    let cancelled = false;
    let pollInFlight = false;

    const pollJob = async () => {
      if (pollInFlight) return;
      pollInFlight = true;
      try {
        const nextJob = await api.getJob(jobId);
        if (cancelled) return;
        setIndexingJob(nextJob);
        if (nextJob.status === 'completed') {
          if (hasIndexJobWarnings(nextJob)) {
            setTerminalAnnouncement(
              `Indexing completed with warnings. ${getIndexJobWarningCount(nextJob.warnings)} ${getIndexJobWarningCount(nextJob.warnings) === 1 ? 'source' : 'sources'} skipped.`,
            );
          }
          setStatus({
            type: hasIndexJobWarnings(nextJob) ? 'info' : 'success',
            message: hasIndexJobWarnings(nextJob)
              ? `Indexing completed with warnings: ${nextJob.name}`
              : `Indexing complete: ${nextJob.name}`,
          });
        } else if (nextJob.status === 'failed' || nextJob.status === 'interrupted') {
          const message = nextJob.error_message || 'Indexing failed.';
          if (isGitAuthenticationError(message)) {
            setRequiresTokenRepair(true);
            setReplacementMode(true);
            setWizardStep('input');
            invalidateTokenValidation();
            setStatus({
              type: 'error',
              message:
                'Repository authentication failed. Provide and check a replacement token, then try again.',
            });
          } else {
            setStatus({
              type: 'error',
              message: 'Indexing stopped. Check indexing jobs for details.',
            });
          }
        }
      } catch {
        if (!cancelled) {
          setStatus({
            type: 'error',
            message: 'Could not refresh indexing progress. Check indexing jobs for details.',
          });
        }
      } finally {
        pollInFlight = false;
      }
    };

    void pollJob();
    const intervalId = window.setInterval(() => {
      void pollJob();
    }, INDEX_JOB_POLL_INTERVAL_MS);
    return () => {
      cancelled = true;
      window.clearInterval(intervalId);
    };
  }, [indexingJobId, indexingJobStatus, invalidateTokenValidation]);

  const handleAnalyze = async () => {
    if (!isOcrTargetComplete(ocrMode, ocrProvider, ocrVisionModel, defaultOcrProvider)) {
      setStatus({ type: 'error', message: 'Select a vision model for the overridden provider.' });
      return;
    }
    if (guardTokenAction()) return;
    if (!gitUrl) {
      setStatus({ type: 'error', message: 'Please enter a Git URL' });
      return;
    }

    const parsed = parseGitUrl(gitUrl);
    if (!parsed) {
      setStatus({ type: 'error', message: 'Invalid Git URL format' });
      return;
    }
    const name = parsed.repo.toLowerCase().replace(/[^a-z0-9_-]/g, '-');

    setWizardStep('analyzing');
    setIsLoading(true);
    setStatus({ type: 'info', message: 'Analyzing repository (this may take a minute)...' });
    onAnalysisStart?.();

    try {
      const result = await api.analyzeRepository({
        index_name: name,
        git_url: gitUrl,
        git_branch: selectedBranch || 'main',
        git_token: gitToken.trim() || undefined,
        file_patterns: filePatterns
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean),
        exclude_patterns: excludePatterns
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean),
        chunk_size: chunkSize,
        chunk_overlap: chunkOverlap,
        max_file_size_kb: maxFileSizeKb,
        ocr_mode: ocrMode,
        ocr_provider: ocrMode === 'vision' ? ocrProvider : null,
        ocr_vision_model: ocrMode === 'vision' ? ocrVisionModel || null : null,
      });
      setAnalysisResult(result);
      setWizardStep('review');
      setStatus({ type: null, message: '' });
    } catch (err) {
      setStatus({
        type: 'error',
        message: `Analysis failed: ${err instanceof Error ? err.message : 'Request failed'}`,
      });
      setWizardStep('input');
    } finally {
      setIsLoading(false);
      onAnalysisComplete?.();
    }
  };

  const applySuggestedExclusions = () => {
    if (!analysisResult?.suggested_exclusions.length) {
      return;
    }

    const currentExcludes = excludePatterns
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    const newExcludes = [...new Set([...currentExcludes, ...analysisResult.suggested_exclusions])];
    setExcludePatterns(newExcludes.join(','));
    setExclusionsApplied(true);
    setPatternsExpanded(true);
  };

  const handleReanalyze = async () => {
    setExclusionsApplied(false);
    setWizardStep('analyzing');
    await handleAnalyze();
  };

  const handleStartIndexing = async () => {
    if (!ready || !mode) return;
    if (!isOcrTargetComplete(ocrMode, ocrProvider, ocrVisionModel, defaultOcrProvider)) {
      setStatus({ type: 'error', message: 'Select a vision model for the overridden provider.' });
      return;
    }
    if (guardTokenAction()) return;
    const parsed = parseGitUrl(gitUrl);
    if (!parsed) {
      setStatus({ type: 'error', message: 'Invalid Git URL format' });
      return;
    }
    const name = parsed.repo.toLowerCase().replace(/[^a-z0-9_-]/g, '-');

    setWizardStep('indexing');
    setIsLoading(true);
    notifiedJobCreatedRef.current = false;
    setIndexingJob(null);
    setStatus({ type: 'info', message: 'Starting git clone and indexing...' });
    setWebhookError(null);
    setRevealedWebhookSecret(null);

    try {
      const job: IndexJob = await api.indexFromGit({
        name,
        git_url: gitUrl,
        git_branch: selectedBranch || 'main',
        git_token: gitToken.trim() || undefined,
        config: {
          name,
          description: '',
          file_patterns: filePatterns
            .split(',')
            .map((s) => s.trim())
            .filter(Boolean),
          exclude_patterns: excludePatterns
            .split(',')
            .map((s) => s.trim())
            .filter(Boolean),
          chunk_size: chunkSize,
          chunk_overlap: chunkOverlap,
          max_file_size_kb: maxFileSizeKb,
          vector_store_type: vectorStoreType,
          search_mode: mode,
          ocr_mode: ocrMode,
          ocr_provider: ocrMode === 'vision' ? ocrProvider : null,
          ocr_vision_model: ocrMode === 'vision' ? ocrVisionModel || null : null,
          git_clone_timeout_minutes: gitCloneTimeoutMinutes,
          git_history_depth: gitHistoryDepth,
          reindex_interval_hours: reindexIntervalHours,
          reindex_start_minute:
            reindexIntervalHours > 0 ? (reindexStartMinute ?? defaultScheduleStartMinute()) : null,
          reindex_timezone:
            reindexIntervalHours > 0 ? (reindexTimezone ?? defaultScheduleTimezone()) : null,
        },
      });
      // Keep the job in state and poll it so the wizard shows live
      // clone + indexing progress instead of dismissing immediately.
      setIndexingJob(job);
      notifiedJobCreatedRef.current = true;
      onJobCreated?.();
      setStatus({ type: 'info', message: 'Cloning repository...' });

      if (configureWebhookAfterCreate) {
        await applyWebhookMutation(() => api.enableIndexWebhook(name));
      } else {
        setWebhookConfig(null);
      }
    } catch (err) {
      setStatus({
        type: 'error',
        message: `Error: ${err instanceof Error ? err.message : 'Request failed'}`,
      });
      setWizardStep('review');
    } finally {
      setIsLoading(false);
    }
  };

  const handleBack = () => {
    setWizardStep('input');
    setAnalysisResult(null);
    setStatus({ type: null, message: '' });
    setExclusionsApplied(false);
  };

  const handleCancel = () => {
    resetState();
    onCancel?.();
  };

  const handleClearFields = async () => {
    if (isLoading) return;

    const parsedForClear = parseGitUrl(gitUrl);
    const clearTokenIndexName =
      isEditMode && editIndex && hasStoredToken
        ? editIndex.name
        : !isEditMode && analysisResult && isPrivateRepo && gitToken.trim() && parsedForClear
          ? parsedForClear.repo.toLowerCase().replace(/[^a-z0-9_-]/g, '-')
          : null;

    setStatus({ type: null, message: '' });
    setWizardStep('input');
    setAnalysisResult(null);
    setIndexingJob(null);
    notifiedJobCreatedRef.current = false;
    setGitUrl(isEditMode ? editIndex?.source || '' : '');
    setGitToken('');
    setReplacementMode(false);
    setRequiresTokenRepair(false);
    tokenValidation.invalidate();
    setIsPrivateRepo(false);
    setBranches([]);
    setSelectedBranch('');
    setLoadingBranches(false);
    setBranchError(null);
    setFilePatterns(DEFAULT_FILE_PATTERNS);
    setExcludePatterns('');
    setChunkSize(1000);
    setChunkOverlap(200);
    setMaxFileSizeKb(500);
    setOcrMode('disabled');
    setOcrProvider(null);
    setOcrVisionModel('');
    setVectorStoreType(existingVectorStoreType ?? editIndex?.vector_store_type ?? 'faiss');
    setChoice(undefined);
    setGitHistoryDepth(1);
    setGitCloneTimeoutMinutes(5);
    setTimeoutManuallySet(false);
    setReindexIntervalHours(0);
    setReindexStartMinute(null);
    setReindexTimezone(null);
    setExclusionsApplied(false);
    setPatternsExpanded(false);
    setConfigureWebhookAfterCreate(false);
    setWebhookConfig(null);
    setRevealedWebhookSecret(null);
    setWebhookError(null);
    setWebhookRequestState('idle');
    webhookRequestRef.current += 1;

    if (clearTokenIndexName) {
      setIsLoading(true);
      setStatus({ type: 'info', message: 'Clearing fields and removing stored token...' });
      try {
        await api.updateIndexConfig(clearTokenIndexName, { git_token: null });
        setHasStoredToken(false);
        setStatus({ type: 'success', message: 'Fields cleared and stored token removed.' });
        onConfigSaved?.();
      } catch (err) {
        setStatus({
          type: 'error',
          message: `Fields cleared, but stored token could not be removed: ${err instanceof Error ? err.message : 'Request failed'}`,
        });
      } finally {
        setIsLoading(false);
      }
      return;
    }

    setHasStoredToken(false);
    setStatus({ type: 'success', message: 'Fields cleared.' });
  };

  /**
   * Save config changes in edit mode (does not trigger re-index)
   */
  const handleSaveConfig = async () => {
    if (!editIndex || editingSearch || jobBlocked) return;
    if (!isOcrTargetComplete(ocrMode, ocrProvider, ocrVisionModel, defaultOcrProvider)) {
      setStatus({ type: 'error', message: 'Select a vision model for the overridden provider.' });
      return;
    }
    if (guardTokenAction()) return;

    setIsLoading(true);
    setStatus({ type: 'info', message: 'Saving configuration...' });

    try {
      let currentName = editIndex.name;
      const trimmedName = indexName.trim();
      const originalDisplayName = editIndex.display_name || editIndex.name;
      const trimmedToken = gitToken.trim();
      const updated = await api.updateIndexConfig(currentName, {
        git_branch: selectedBranch || undefined,
        git_token: trimmedToken || undefined,
        file_patterns: filePatterns
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean),
        exclude_patterns: excludePatterns
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean),
        chunk_size: chunkSize,
        chunk_overlap: chunkOverlap,
        max_file_size_kb: maxFileSizeKb,
        ocr_mode: ocrMode,
        ocr_provider: ocrMode === 'vision' ? ocrProvider : null,
        ocr_vision_model: ocrMode === 'vision' ? ocrVisionModel || null : null,
        git_clone_timeout_minutes: gitCloneTimeoutMinutes,
        git_history_depth: gitHistoryDepth,
        reindex_interval_hours: reindexIntervalHours,
        reindex_start_minute:
          reindexIntervalHours > 0 ? (reindexStartMinute ?? defaultScheduleStartMinute()) : null,
        reindex_timezone:
          reindexIntervalHours > 0 ? (reindexTimezone ?? defaultScheduleTimezone()) : null,
      });
      // Validate and persist a replacement credential before renaming. A
      // rejected candidate must not leave the modal pointing at a stale name.
      await api.updateIndexDescription(currentName, description);
      if (trimmedName && trimmedName !== originalDisplayName) {
        setStatus({ type: 'info', message: 'Renaming index...' });
        const renameResult = await api.renameIndex(editIndex.name, trimmedName);
        currentName = renameResult.new_name;
        setIndexName(renameResult.display_name);
      }
      // Reflect saved config locally so the UI shows persisted values
      const snap = updated?.config_snapshot;
      if (snap) {
        setGitHistoryDepth(snap.git_history_depth ?? gitHistoryDepth);
        setGitCloneTimeoutMinutes(snap.git_clone_timeout_minutes ?? gitCloneTimeoutMinutes);
        setReindexIntervalHours(snap.reindex_interval_hours ?? reindexIntervalHours);
        setReindexStartMinute(snap.reindex_start_minute ?? null);
        setReindexTimezone(snap.reindex_timezone ?? null);
        setFilePatterns(snap.file_patterns?.join(', ') || filePatterns);
        setExcludePatterns(snap.exclude_patterns?.join(', ') || excludePatterns);
        setChunkSize(snap.chunk_size ?? chunkSize);
        setChunkOverlap(snap.chunk_overlap ?? chunkOverlap);
        setMaxFileSizeKb(snap.max_file_size_kb ?? maxFileSizeKb);
        setOcrMode(snap.ocr_mode ?? ocrMode);
        setOcrProvider(snap.ocr_provider !== undefined ? snap.ocr_provider : ocrProvider);
        setOcrVisionModel(snap.ocr_vision_model ?? ocrVisionModel);
      }

      const wasRenamed = currentName !== editIndex.name;
      const savedMessage = wasRenamed
        ? `Index renamed to "${indexName}" and configuration saved. Click "Pull & Re-index" to apply changes.`
        : 'Configuration saved. Click "Pull & Re-index" to apply changes.';
      setStatus({ type: 'success', message: savedMessage });
      if (trimmedToken) {
        setGitToken('');
        setHasStoredToken(true);
        setReplacementMode(false);
        setRequiresTokenRepair(false);
        tokenValidation.invalidate();
      }
      onConfigSaved?.({ renamed: wasRenamed });
    } catch (err) {
      setStatus({
        type: 'error',
        message: `Error: ${err instanceof Error ? err.message : 'Save failed'}`,
      });
    } finally {
      setIsLoading(false);
    }
  };

  const currentWebhookIndexName = isEditMode
    ? (editIndex?.name ?? null)
    : (indexingJob?.name ?? null);
  const isWebhookLoading = webhookRequestState === 'loading';
  const shouldRenderWebhookSection = isWebhookLoading || !!webhookError || !!webhookConfig?.enabled;

  const handleEnableWebhook = useCallback(async (): Promise<boolean> => {
    if (!currentWebhookIndexName) {
      return false;
    }
    return applyWebhookMutation(() => api.enableIndexWebhook(currentWebhookIndexName));
  }, [applyWebhookMutation, currentWebhookIndexName]);

  const handleRotateWebhookSecret = useCallback(async () => {
    if (!currentWebhookIndexName) {
      return;
    }
    await applyWebhookMutation(() => api.rotateIndexWebhookSecret(currentWebhookIndexName));
  }, [applyWebhookMutation, currentWebhookIndexName]);

  const handleDisableWebhook = useCallback(async (): Promise<boolean> => {
    if (!currentWebhookIndexName || !webhookConfig) {
      return false;
    }
    return applyWebhookMutation(
      async () => {
        await api.disableIndexWebhook(currentWebhookIndexName);
      },
      {
        ...webhookConfig,
        enabled: false,
        paused: false,
        webhook_url: null,
        created_at: null,
      },
    );
  }, [applyWebhookMutation, currentWebhookIndexName, webhookConfig]);

  const handlePauseWebhook = useCallback(async () => {
    if (!currentWebhookIndexName) {
      return;
    }
    await applyWebhookMutation(() => api.pauseIndexWebhook(currentWebhookIndexName));
  }, [applyWebhookMutation, currentWebhookIndexName]);

  const handleResumeWebhook = useCallback(async () => {
    if (!currentWebhookIndexName) {
      return;
    }
    await applyWebhookMutation(() => api.resumeIndexWebhook(currentWebhookIndexName));
  }, [applyWebhookMutation, currentWebhookIndexName]);

  const handlePullNow = useCallback(
    async (adoptMode?: SearchMode) => {
      if (!currentWebhookIndexName || jobBlocked || (editingSearch && !adoptMode)) {
        return;
      }
      if (tokenActionBlocked) {
        setStatus({ type: 'error', message: 'Check the replacement token before continuing.' });
        return;
      }
      setIsLoading(true);
      setWebhookError(null);
      setStatus({ type: 'info', message: 'Cloning repository...' });
      try {
        const token = gitToken.trim() || undefined;
        const job = adoptMode
          ? await api.reindexFromGit(currentWebhookIndexName, token, adoptMode)
          : await api.reindexFromGit(currentWebhookIndexName, token);
        setIndexingJob(job);
        setWizardStep('indexing');
        notifiedJobCreatedRef.current = true;
        onJobCreated?.();
      } catch (err) {
        const message = err instanceof Error ? err.message : 'Request failed';
        if (isGitAuthenticationError(message)) {
          setRequiresTokenRepair(true);
          setReplacementMode(true);
          invalidateTokenValidation();
        }
        const unconfirmed =
          !isSearchRebuildRejected(err) &&
          (Boolean(adoptMode) || !isGitAuthenticationError(message));
        setPullUnconfirmed(unconfirmed);
        if (adoptMode) {
          setStatus({ type: null, message: '' });
          throw err;
        }
        setStatus({
          type: 'error',
          message: isGitAuthenticationError(message)
            ? 'Repository authentication failed. Provide and check a replacement token, then try again.'
            : unconfirmed
              ? 'Pull unconfirmed. Check indexing jobs before trying again.'
              : 'Could not start the pull. Check the repository settings and try again.',
        });
      } finally {
        setIsLoading(false);
      }
    },
    [
      currentWebhookIndexName,
      editingSearch,
      jobBlocked,
      gitToken,
      invalidateTokenValidation,
      onJobCreated,
      tokenActionBlocked,
    ],
  );

  const handleWebhookDeliveryChange = useCallback(
    async (enabled: boolean): Promise<boolean> => {
      if (!enabled) {
        if (!currentWebhookIndexName) {
          setConfigureWebhookAfterCreate(false);
          return true;
        }
        const disabled = await handleDisableWebhook();
        if (disabled) {
          setConfigureWebhookAfterCreate(false);
          setReindexStartMinute(null);
          setReindexTimezone(null);
        }
        return disabled;
      }

      if (!currentWebhookIndexName) {
        setConfigureWebhookAfterCreate(true);
        setReindexIntervalHours(0);
        setReindexStartMinute(null);
        setReindexTimezone(null);
        return true;
      }

      const webhookEnabled = await handleEnableWebhook();
      if (webhookEnabled) {
        setConfigureWebhookAfterCreate(false);
        setReindexIntervalHours(0);
        setReindexStartMinute(null);
        setReindexTimezone(null);
      }
      return webhookEnabled;
    },
    [currentWebhookIndexName, handleDisableWebhook, handleEnableWebhook],
  );

  const webhookSection = shouldRenderWebhookSection ? (
    <div className="git-index-webhook-section">
      {isWebhookLoading && (
        <div className="git-index-webhook-loading">Loading webhook settings...</div>
      )}
      {webhookConfig?.enabled && (
        <GitWebhookSettings
          config={webhookConfig}
          revealedSecret={revealedWebhookSecret}
          disabled={
            isEditMode
              ? isLoading || webhookRequestState === 'mutating'
              : webhookRequestState === 'mutating'
          }
          onRotate={() => void handleRotateWebhookSecret()}
          onPause={() => void handlePauseWebhook()}
          onResume={() => void handleResumeWebhook()}
        />
      )}
      {webhookError && <div className="status-message error">{webhookError}</div>}
    </div>
  ) : null;

  const credentialsSection = (sectionId: string) =>
    (isEditMode || isPrivateRepo || requiresTokenRepair) && (
      <section id={sectionId} className="form-group" aria-label="Git credentials">
        {isEditMode && hasStoredToken && !requiresTokenRepair && repoVisibility !== 'error' && (
          <div className="status-message success">
            Stored credentials are available.
            <button
              type="button"
              className="btn btn-secondary"
              style={{ marginLeft: '12px' }}
              onClick={() => setReplacementMode(true)}
              disabled={isLoading}
            >
              Update token
            </button>
          </div>
        )}
        {isEditMode && !hasStoredToken && !requiresTokenRepair && repoVisibility !== 'public' && (
          <div className="field-help" aria-live="polite">
            Repository access is unknown. Provide a token to check access before saving or pulling.
          </div>
        )}
        {requiresTokenRepair && (
          <div className="status-message error" aria-live="polite">
            Repository authentication needs a replacement token.
          </div>
        )}
        {showTokenRepair &&
          (!isEditMode || !hasStoredToken || replacementMode || requiresTokenRepair) && (
            <>
              <label htmlFor={`${sectionId}-token`}>
                Personal access token{' '}
                {requiresTokenRepair || (isPrivateRepo && !hasStoredToken) ? '*' : ''}
              </label>
              <input
                id={`${sectionId}-token`}
                type="password"
                value={gitToken}
                onChange={(e) => handleTokenChange(e.target.value)}
                onBlur={() => {
                  if (gitToken.trim()) void tokenValidation.validate(gitToken);
                }}
                placeholder="ghp_xxxx... or glpat-xxxx..."
                autoComplete="off"
                aria-describedby={`${sectionId}-token-help ${sectionId}-token-status`}
                aria-invalid={tokenValidation.state === 'invalid'}
                disabled={isLoading}
              />
              <small id={`${sectionId}-token-help`} className="field-help">
                GitHub fine-grained tokens need Contents: Read-only, repository selection, and any
                required organization approval or SSO. Classic tokens need repo scope for private
                repositories. No write permission is required.
              </small>
              <div id={`${sectionId}-token-status`} className="field-help" aria-live="polite">
                {tokenValidation.state === 'checking' && 'Checking token access…'}
                {tokenValidation.state === 'valid' && 'Token can access this repository.'}
                {tokenValidation.state === 'invalid' && 'This token cannot access this repository.'}
                {tokenValidation.state === 'failed' &&
                  'Token access check could not complete. Try again.'}
              </div>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => void tokenValidation.validate(gitToken)}
                disabled={isLoading || !gitToken.trim() || tokenValidation.state === 'checking'}
              >
                Check token
              </button>
            </>
          )}
      </section>
    );

  // Edit mode: show simplified config editor
  if (isEditMode && wizardStep === 'input') {
    return (
      <div id="git-index-edit-wizard">
        <h4 style={{ marginBottom: '12px' }}>Edit Index Configuration</h4>
        <p className="field-help" style={{ marginBottom: '16px' }}>
          Update settings for the next time you click "Pull & Re-index". Changes will not take
          effect until you re-index.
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
          <div>
            <strong>Source:</strong> {editIndex.source}
          </div>
        </div>

        {credentialsSection('git-index-edit-credentials')}

        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            gap: '16px',
            marginBottom: '16px',
            alignItems: 'flex-start',
          }}
        >
          <div className="form-group" style={{ flex: '1 1 160px', minWidth: '160px', margin: 0 }}>
            <label htmlFor="git-index-edit-branch">
              Branch
              {loadingBranches && (
                <span
                  style={{
                    marginLeft: '0.5rem',
                    color: 'var(--color-text-muted)',
                    fontSize: '0.85em',
                  }}
                >
                  (loading...)
                </span>
              )}
            </label>
            {branches.length > 0 ? (
              <select
                id="git-index-edit-branch"
                value={selectedBranch}
                onChange={(e) => setSelectedBranch(e.target.value)}
                style={{ width: '100%' }}
                disabled={isLoading}
              >
                {branches.map((branch) => (
                  <option key={branch} value={branch}>
                    {branch}
                  </option>
                ))}
              </select>
            ) : (
              <input
                id="git-index-edit-branch"
                type="text"
                value={selectedBranch}
                onChange={(e) => setSelectedBranch(e.target.value)}
                placeholder={branchError ? 'Enter branch name' : 'main'}
                disabled={isLoading}
              />
            )}
          </div>
          <ReindexIntervalSelect
            value={reindexIntervalHours}
            onChange={(nextInterval) => {
              setReindexIntervalHours(nextInterval);
              setConfigureWebhookAfterCreate(false);
            }}
            webhookDeliveryEnabled={
              currentWebhookIndexName
                ? Boolean(webhookConfig?.enabled)
                : configureWebhookAfterCreate
            }
            onWebhookDeliveryChange={handleWebhookDeliveryChange}
            startMinute={reindexStartMinute}
            timezone={reindexTimezone}
            onStartMinuteChange={setReindexStartMinute}
            onTimezoneChange={setReindexTimezone}
            disabled={isLoading || webhookRequestState === 'mutating'}
            style={{ flex: '1 1 300px' }}
            action={
              currentWebhookIndexName ? (
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => {
                    void handlePullNow();
                  }}
                  disabled={
                    isLoading ||
                    webhookRequestState === 'mutating' ||
                    editingSearch ||
                    jobBlocked ||
                    tokenActionBlocked
                  }
                >
                  Pull now
                </button>
              ) : undefined
            }
          />
        </div>

        {webhookSection}

        {activeJob && (
          <p role="status">
            Indexing is in progress. Wait for the job to finish before making changes.
          </p>
        )}
        <SearchRebuild
          key={editIndex.name}
          id="git-search-mode"
          mode={existingMode}
          defaults={defaults}
          onEditingChange={setEditingSearch}
          provider={provider}
          disabled={
            isLoading ||
            jobBlocked ||
            tokenActionBlocked ||
            webhookRequestState === 'mutating' ||
            !currentWebhookIndexName
          }
          onRebuild={handlePullNow}
        />
        <OcrVectorStoreFields
          showVectorStore={existingMode !== 'text'}
          isLoading={isLoading}
          ocrMode={ocrMode}
          setOcrMode={setOcrMode}
          ocrProvider={ocrProvider}
          setOcrProvider={setOcrProvider}
          ocrVisionModel={ocrVisionModel}
          setOcrVisionModel={setOcrVisionModel}
          visionOcrAvailable={visionOcrAvailable}
          defaultOcrProviderLabel={defaultOcrProviderLabel}
          defaultOcrProvider={defaultOcrProvider}
          defaultOcrVisionModelLabel={defaultOcrVisionModelLabel}
          vectorStoreType={vectorStoreType}
          setVectorStoreType={setVectorStoreType}
          vectorStoreDisabled={true}
        />

        <GitHistoryDepthAndAdvancedOptions
          gitHistoryDepth={gitHistoryDepth}
          onGitHistoryDepthChange={setGitHistoryDepth}
          gitCloneTimeoutMinutes={gitCloneTimeoutMinutes}
          onGitCloneTimeoutMinutesChange={setGitCloneTimeoutMinutes}
          filePatterns={filePatterns}
          onFilePattersChange={setFilePatterns}
          excludePatterns={excludePatterns}
          onExcludePattersChange={setExcludePatterns}
          chunkSize={chunkSize}
          onChunkSizeChange={setChunkSize}
          chunkOverlap={chunkOverlap}
          onChunkOverlapChange={setChunkOverlap}
          maxFileSizeKb={maxFileSizeKb}
          onMaxFileSizeKbChange={setMaxFileSizeKb}
          isLoading={isLoading}
          onTimeoutManuallySet={setTimeoutManuallySet}
        />

        <div className="wizard-actions" style={{ marginTop: '16px' }}>
          {onCancel && (
            <button
              type="button"
              className="btn btn-secondary"
              onClick={handleCancel}
              disabled={isLoading}
            >
              Cancel
            </button>
          )}
          <button
            type="button"
            className="btn btn-secondary"
            onClick={handleClearFields}
            disabled={isLoading || editingSearch || jobBlocked}
          >
            Clear Fields
          </button>
          <button
            type="button"
            className="btn"
            onClick={handleSaveConfig}
            disabled={isLoading || tokenActionBlocked || editingSearch || jobBlocked}
          >
            {isLoading ? 'Saving...' : 'Save Configuration'}
          </button>
        </div>

        {status.type && <div className={`status-message ${status.type}`}>{status.message}</div>}
      </div>
    );
  }

  if (wizardStep === 'input' || wizardStep === 'analyzing') {
    return (
      <div id="git-index-create-wizard">
        <GitSourceFields
          idPrefix="git-index-create"
          gitUrl={gitUrl}
          onGitUrlChange={setGitUrl}
          urlPlaceholder="https://github.com/user/repo.git or https://your-git-server.com/user/repo.git"
          urlRequired={true}
          isPrivateRepo={isPrivateRepo}
          onPrivateRepoChange={(checked) => {
            setIsPrivateRepo(checked);
            if (!checked) {
              handleTokenChange('');
              if (gitUrl) {
                fetchBranches(gitUrl);
              }
            }
          }}
          checkingVisibility={checkingVisibility}
          privateCheckboxBeforeBranch={false}
          credentialsSlot={credentialsSection('git-index-create-credentials')}
          branches={branches}
          selectedBranch={selectedBranch}
          onBranchChange={setSelectedBranch}
          loadingBranches={loadingBranches}
          branchError={branchError}
          branchCompanionSlot={
            <ReindexIntervalSelect
              value={reindexIntervalHours}
              onChange={(nextInterval) => {
                setReindexIntervalHours(nextInterval);
                setConfigureWebhookAfterCreate(false);
              }}
              webhookDeliveryEnabled={
                currentWebhookIndexName
                  ? Boolean(webhookConfig?.enabled)
                  : configureWebhookAfterCreate
              }
              onWebhookDeliveryChange={handleWebhookDeliveryChange}
              startMinute={reindexStartMinute}
              timezone={reindexTimezone}
              onStartMinuteChange={setReindexStartMinute}
              onTimezoneChange={setReindexTimezone}
              disabled={isLoading || webhookRequestState === 'mutating'}
              style={{ flex: '1 1 300px' }}
            />
          }
          disabled={isLoading}
        />

        <p className="field-help" style={{ marginBottom: '16px' }}>
          Index name will be derived from the repository name. Click "Analyze" to preview the index
          before creating.
        </p>
        <SearchModeField
          id="git-search-mode"
          defaults={defaults}
          mode={mode}
          provider={provider}
          onChange={setChoice}
          disabled={isLoading}
        />
        <OcrVectorStoreFields
          showVectorStore={mode === 'hybrid'}
          isLoading={isLoading}
          ocrMode={ocrMode}
          setOcrMode={setOcrMode}
          ocrProvider={ocrProvider}
          setOcrProvider={setOcrProvider}
          ocrVisionModel={ocrVisionModel}
          setOcrVisionModel={setOcrVisionModel}
          visionOcrAvailable={visionOcrAvailable}
          defaultOcrProviderLabel={defaultOcrProviderLabel}
          defaultOcrProvider={defaultOcrProvider}
          defaultOcrVisionModelLabel={defaultOcrVisionModelLabel}
          vectorStoreType={vectorStoreType}
          setVectorStoreType={setVectorStoreType}
          vectorStoreDisabled={!!existingVectorStoreType}
        />

        <GitHistoryDepthAndAdvancedOptions
          gitHistoryDepth={gitHistoryDepth}
          onGitHistoryDepthChange={setGitHistoryDepth}
          gitCloneTimeoutMinutes={gitCloneTimeoutMinutes}
          onGitCloneTimeoutMinutesChange={setGitCloneTimeoutMinutes}
          filePatterns={filePatterns}
          onFilePattersChange={setFilePatterns}
          excludePatterns={excludePatterns}
          onExcludePattersChange={setExcludePatterns}
          chunkSize={chunkSize}
          onChunkSizeChange={setChunkSize}
          chunkOverlap={chunkOverlap}
          onChunkOverlapChange={setChunkOverlap}
          maxFileSizeKb={maxFileSizeKb}
          onMaxFileSizeKbChange={setMaxFileSizeKb}
          isLoading={isLoading}
          onTimeoutManuallySet={setTimeoutManuallySet}
        />

        <div className="wizard-actions">
          {onCancel && (
            <button
              type="button"
              className="btn btn-secondary"
              onClick={handleCancel}
              disabled={isLoading}
            >
              Cancel
            </button>
          )}
          <button
            type="button"
            className="btn btn-secondary"
            onClick={handleClearFields}
            disabled={isLoading}
          >
            Clear Fields
          </button>
          <button
            type="button"
            className="btn"
            onClick={handleAnalyze}
            disabled={isLoading || !gitUrl || tokenActionBlocked}
          >
            {isLoading ? 'Analyzing...' : 'Analyze Repository'}
          </button>
        </div>

        {status.type && <div className={`status-message ${status.type}`}>{status.message}</div>}
      </div>
    );
  }

  if (wizardStep === 'review' && analysisResult) {
    return (
      <IndexReviewAndConfig
        idPrefix="git-index-review"
        heading={`Analysis Results for: ${gitUrl.split('/').pop()?.replace('.git', '')}`}
        analysisResult={analysisResult}
        onNavigateToSettings={onNavigateToSettings}
        exclusionsApplied={exclusionsApplied}
        onApplySuggestedExclusions={applySuggestedExclusions}
        searchModeSlot={
          <SearchModeField
            id="git-search-mode"
            defaults={defaults}
            mode={mode}
            provider={provider}
            onChange={setChoice}
            disabled={isLoading}
          />
        }
        platformFieldsSlot={
          <>
            <OcrVectorStoreFields
              showVectorStore={mode === 'hybrid'}
              isLoading={isLoading}
              ocrMode={ocrMode}
              setOcrMode={setOcrMode}
              ocrProvider={ocrProvider}
              setOcrProvider={setOcrProvider}
              ocrVisionModel={ocrVisionModel}
              setOcrVisionModel={setOcrVisionModel}
              visionOcrAvailable={visionOcrAvailable}
              defaultOcrProviderLabel={defaultOcrProviderLabel}
              defaultOcrProvider={defaultOcrProvider}
              defaultOcrVisionModelLabel={defaultOcrVisionModelLabel}
              vectorStoreType={vectorStoreType}
              setVectorStoreType={setVectorStoreType}
              vectorStoreDisabled={!!existingVectorStoreType}
            />
            {/* Auto Re-index Interval - visible outside Advanced Options */}
            <ReindexIntervalSelect
              value={reindexIntervalHours}
              onChange={(nextInterval) => {
                setReindexIntervalHours(nextInterval);
                setConfigureWebhookAfterCreate(false);
              }}
              webhookDeliveryEnabled={
                currentWebhookIndexName
                  ? Boolean(webhookConfig?.enabled)
                  : configureWebhookAfterCreate
              }
              onWebhookDeliveryChange={handleWebhookDeliveryChange}
              startMinute={reindexStartMinute}
              timezone={reindexTimezone}
              onStartMinuteChange={setReindexStartMinute}
              onTimezoneChange={setReindexTimezone}
              disabled={isLoading || webhookRequestState === 'mutating'}
              style={{ marginBottom: '16px', maxWidth: '300px' }}
            />
          </>
        }
        beforeAdvancedSlot={
          <GitHistoryDepthField
            gitHistoryDepth={gitHistoryDepth}
            onGitHistoryDepthChange={setGitHistoryDepth}
            isLoading={isLoading}
            commitHistory={analysisResult.commit_history}
          />
        }
        filePatterns={filePatterns}
        onFilePatternsChange={setFilePatterns}
        excludePatterns={excludePatterns}
        onExcludePatternsChange={setExcludePatterns}
        chunkSize={chunkSize}
        onChunkSizeChange={setChunkSize}
        chunkOverlap={chunkOverlap}
        onChunkOverlapChange={setChunkOverlap}
        maxFileSizeKb={maxFileSizeKb}
        onMaxFileSizeKbChange={setMaxFileSizeKb}
        gitCloneTimeoutMinutes={gitCloneTimeoutMinutes}
        onGitCloneTimeoutMinutesChange={setGitCloneTimeoutMinutes}
        onTimeoutManuallySet={setTimeoutManuallySet}
        patternsExpanded={patternsExpanded}
        onPatternsExpandedChange={setPatternsExpanded}
        reanalyzeFooter={
          <button
            type="button"
            className="btn btn-secondary"
            onClick={handleReanalyze}
            disabled={isLoading}
            style={{ marginTop: '8px' }}
          >
            {isLoading ? 'Re-analyzing...' : 'Re-analyze'}
          </button>
        }
        alertsSlot={
          status.type ? (
            <div className={`status-message ${status.type}`}>{status.message}</div>
          ) : null
        }
        actionsSlot={
          <>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={handleBack}
              disabled={isLoading}
            >
              Back
            </button>
            {onCancel && (
              <button
                type="button"
                className="btn btn-secondary"
                onClick={handleCancel}
                disabled={isLoading}
              >
                Cancel
              </button>
            )}
            <button
              type="button"
              className="btn btn-secondary"
              onClick={handleClearFields}
              disabled={isLoading}
            >
              Clear Fields
            </button>
            <button
              type="button"
              className="btn"
              onClick={handleStartIndexing}
              disabled={isLoading || tokenActionBlocked || !ready}
            >
              {isLoading ? 'Starting...' : 'Start Indexing'}
            </button>
          </>
        }
        disabled={isLoading}
      />
    );
  }

  const jobDone = isIndexJobTerminal(indexingJob);
  const jobFailed = indexingJob?.status === 'failed' || indexingJob?.status === 'interrupted';
  const jobWarned = indexingJob?.status === 'completed' && hasIndexJobWarnings(indexingJob);
  const displayPercent = indexingJob ? getIndexJobDisplayPercent(indexingJob) : 0;
  const progressSummary = indexingJob
    ? indexingJob.phase === 'loading' || indexingJob.phase === 'scanning'
      ? `${indexingJob.processed_files}/${indexingJob.total_files} files`
      : indexingJob.phase === 'chunking'
        ? `${indexingJob.processed_chunks}/${indexingJob.total_chunks} documents`
        : indexingJob.phase !== 'cloning' && indexingJob.total_files > 0
          ? `${indexingJob.processed_files}/${indexingJob.total_files} files${indexingJob.total_chunks > 0 ? ` · ${indexingJob.processed_chunks}/${indexingJob.total_chunks} chunks` : ''}`
          : null
    : null;

  return (
    <div id="git-index-job-result" style={{ padding: '24px' }}>
      {terminalAnnouncement && (
        <p role="status" aria-live="polite">
          {terminalAnnouncement}
        </p>
      )}
      {!indexingJob ? (
        <div style={{ textAlign: 'center', padding: '16px' }}>
          <div style={{ fontSize: '1.2rem', marginBottom: '16px' }}>Starting indexing job...</div>
        </div>
      ) : (
        <div style={{ display: 'grid', gap: '16px' }}>
          <div style={{ fontSize: '1.1rem', fontWeight: 600 }}>
            {jobFailed
              ? 'Indexing failed'
              : jobWarned
                ? 'Indexing completed with warnings'
                : jobDone
                  ? 'Indexing complete'
                  : formatIndexJobPhase(indexingJob)}
          </div>

          {!jobFailed && (
            <div>
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  fontSize: '0.85rem',
                  marginBottom: '6px',
                }}
              >
                <span>
                  {indexingJob.phase === 'cloning'
                    ? 'Cloning repository'
                    : jobWarned
                      ? 'Processing finished'
                      : formatIndexJobPhase(indexingJob)}
                </span>
                <span style={{ fontFamily: 'var(--font-mono)' }}>{displayPercent}%</span>
              </div>
              <div
                style={{
                  height: 8,
                  borderRadius: 999,
                  background: 'var(--color-bg-tertiary)',
                  overflow: 'hidden',
                }}
              >
                <div
                  style={{
                    height: '100%',
                    width: `${displayPercent}%`,
                    background: 'var(--color-accent)',
                    transition: 'width 200ms ease',
                  }}
                />
              </div>
              {progressSummary && (
                <small
                  style={{
                    color: 'var(--color-text-muted)',
                    fontSize: '0.8rem',
                    display: 'block',
                    marginTop: '6px',
                  }}
                >
                  {progressSummary}
                </small>
              )}
            </div>
          )}

          {indexingJob && hasIndexJobWarnings(indexingJob) && (
            <IndexJobWarnings
              warnings={indexingJob.warnings}
              jobIdentity={`git-${indexingJob.id}`}
            />
          )}

          {webhookSection}

          {jobDone && (
            <div className="wizard-actions">
              <button type="button" className="btn" onClick={handleCancel}>
                Done
              </button>
            </div>
          )}
        </div>
      )}

      {status.type === 'error' && (
        <div className={`status-message ${status.type}`}>{status.message}</div>
      )}
    </div>
  );
}
