import { useCallback, useEffect, useRef, useState, type KeyboardEvent } from 'react';
import {
  analyzeDesktopFolder,
  analyzeFolderDraft,
  discardFolderDraft,
  scanDesktopFolder,
  startFolderDraft,
  type DesktopAnalysisResult,
  type DesktopFolderDraftSelection,
  type DesktopIndexSource,
  type DesktopSourceOptions,
} from '@/api/desktopIndexer';
import { IndexReviewAndConfig } from './IndexReviewAndConfig';
import { SearchModeField } from './SearchModeField';

export type DesktopFolderWizardMode =
  | { mode: 'draft'; draft: DesktopFolderDraftSelection }
  | { mode: 'edit'; source: DesktopIndexSource };

export interface DesktopFolderWizardProps {
  target: DesktopFolderWizardMode;
  onCancel: () => void;
  onStarted: (id: string) => void;
  onSaved: (id: string) => void;
  onSubmittingChange?: (submitting: boolean) => void;
}

const DEFAULT_CHUNK_LIMIT = 8192;

const DRAFT_DEFAULT_OPTIONS: DesktopSourceOptions = {
  search_mode: 'hybrid',
  include_code: false,
  file_patterns: [],
  exclude_patterns: [],
};

function splitPatterns(value: string): string[] {
  return value
    .split(',')
    .map((item) => item.trim())
    .filter(Boolean);
}

/**
 * Local-folder draft review (new folders) and existing-folder edit, built on
 * the shared IndexReviewAndConfig layout. Draft mode discards the server-side
 * draft unless it was started or the wizard was cancelled through a path that
 * already discarded it.
 */
export function DesktopFolderWizard({
  target,
  onCancel,
  onStarted,
  onSaved,
  onSubmittingChange,
}: DesktopFolderWizardProps) {
  const isDraft = target.mode === 'draft';
  const label = isDraft ? target.draft.label : target.source.label;
  const draftId = target.mode === 'draft' ? target.draft.draft_id : undefined;
  const sourceId = target.mode === 'edit' ? target.source.id : undefined;
  const modeId = isDraft ? 'desktop-draft-search-mode' : 'desktop-edit-search-mode';
  const idPrefix = isDraft ? 'desktop-folder-draft' : 'desktop-folder-edit';
  const overLimitId = isDraft ? 'desktop-draft-over-limit' : 'desktop-edit-over-limit';

  const initial: DesktopSourceOptions =
    target.mode === 'edit' ? target.source : DRAFT_DEFAULT_OPTIONS;
  const [searchMode, setSearchMode] = useState(initial.search_mode);
  const [includeCode, setIncludeCode] = useState(initial.include_code);
  const [filePatternsText, setFilePatternsText] = useState(initial.file_patterns.join(', '));
  const [excludePatternsText, setExcludePatternsText] = useState(
    initial.exclude_patterns.join(', '),
  );
  const [patternsExpanded, setPatternsExpanded] = useState(target.mode === 'edit');
  const [result, setResult] = useState<DesktopAnalysisResult>();
  const [reviewedOptions, setReviewedOptions] =
    useState<DesktopSourceOptions>(DRAFT_DEFAULT_OPTIONS);
  const [stale, setStale] = useState(false);
  const [applied, setApplied] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');

  const headingRef = useRef<HTMLHeadingElement>(null);
  const generationRef = useRef(0);
  const startedRef = useRef(false);
  const discardedRef = useRef(false);
  const mountedRef = useRef(false);
  const hasResult = Boolean(result);

  const currentOptions: DesktopSourceOptions = {
    search_mode: searchMode,
    include_code: includeCode,
    file_patterns: splitPatterns(filePatternsText),
    exclude_patterns: splitPatterns(excludePatternsText),
  };

  useEffect(() => {
    headingRef.current?.focus();
  }, [hasResult]);

  const analyze = useCallback(
    async (next: DesktopSourceOptions) => {
      const current = ++generationRef.current;
      setAnalyzing(true);
      setError('');
      try {
        const analysis =
          draftId !== undefined
            ? await analyzeFolderDraft(draftId, next)
            : await analyzeDesktopFolder(sourceId ?? '', next);
        if (generationRef.current === current) {
          setResult(analysis);
          setReviewedOptions(next);
          setStale(false);
          setApplied(false);
        }
      } catch (err) {
        if (generationRef.current === current)
          setError(err instanceof Error ? err.message : 'Analysis failed.');
      } finally {
        if (generationRef.current === current) setAnalyzing(false);
      }
    },
    [draftId, sourceId],
  );

  const runAnalyze = async () => {
    await analyze(currentOptions);
    headingRef.current?.focus();
  };

  useEffect(() => {
    if (draftId === undefined) return;
    void analyze(DRAFT_DEFAULT_OPTIONS);
  }, [analyze, draftId]);

  useEffect(() => {
    const generation = generationRef;
    return () => {
      generation.current++;
    };
  }, []);

  // Keeps the latest callback for the unmount reset below, so the reset never runs with a stale one.
  const submittingChangeRef = useRef(onSubmittingChange);
  useEffect(() => {
    submittingChangeRef.current = onSubmittingChange;
  }, [onSubmittingChange]);
  useEffect(() => {
    const submittingChange = submittingChangeRef;
    return () => {
      submittingChange.current?.(false);
    };
  }, []);

  useEffect(() => {
    if (draftId === undefined) return;
    const mounted = mountedRef;
    const started = startedRef;
    const discarded = discardedRef;
    mounted.current = true;
    return () => {
      mounted.current = false;
      // Defer so a StrictMode remount, which runs synchronously, can cancel the discard.
      queueMicrotask(() => {
        if (mounted.current || started.current || discarded.current) return;
        discarded.current = true;
        void discardFolderDraft(draftId).catch(() => {});
      });
    };
  }, [draftId]);

  const discardDraft = () => {
    if (draftId === undefined || startedRef.current || discardedRef.current) return;
    discardedRef.current = true;
    void discardFolderDraft(draftId).catch(() => {});
  };

  const handleCancel = () => {
    generationRef.current++;
    discardDraft();
    onCancel();
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key !== 'Escape') return;
    event.stopPropagation();
    if (!submitting) handleCancel();
  };

  const handleApplyExclusions = () => {
    if (!result) return;
    const exclusions = [
      ...new Set([...currentOptions.exclude_patterns, ...result.suggested_exclusions]),
    ];
    setExcludePatternsText(exclusions.join(', '));
    setStale(true);
    setPatternsExpanded(true);
    setApplied(true);
  };

  const handleStart = async () => {
    if (draftId === undefined || !result || stale || analyzing || submitting) return;
    if (result.over_limit) return;
    // Keep startedRef set through the request so an in-flight start is never discarded.
    setSubmitting(true);
    onSubmittingChange?.(true);
    setError('');
    startedRef.current = true;
    try {
      const source = await startFolderDraft(draftId, result.review_token, reviewedOptions);
      onStarted(source.id);
    } catch (err) {
      startedRef.current = false;
      setError(err instanceof Error ? err.message : 'Could not start indexing.');
    } finally {
      setSubmitting(false);
      onSubmittingChange?.(false);
    }
  };

  const handleSave = async () => {
    if (sourceId === undefined || submitting) return;
    setSubmitting(true);
    onSubmittingChange?.(true);
    setError('');
    try {
      await scanDesktopFolder(sourceId, currentOptions);
      onSaved(sourceId);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not save folder settings.');
    } finally {
      setSubmitting(false);
      onSubmittingChange?.(false);
    }
  };

  // Plain wrapper: `.form-group > label` would otherwise override the checkbox label's inline layout.
  const includeCodeSlot = (
    <div>
      <label className="checkbox-label" htmlFor="desktop-folder-include-code">
        <input
          id="desktop-folder-include-code"
          type="checkbox"
          checked={includeCode}
          disabled={analyzing || submitting}
          onChange={(e) => {
            setIncludeCode(e.target.checked);
            setStale(true);
          }}
        />{' '}
        Include code files
      </label>
      <p className="fieldset-help">
        When included, code is searchable here only. Chats can&apos;t read code from local folders.
      </p>
    </div>
  );

  const alertsSlot = (
    <>
      {analyzing && <p role="status">Analyzing…</p>}
      {isDraft && !analyzing && stale && (
        <p role="status">Settings changed. Re-analyze before starting indexing.</p>
      )}
      {!isDraft && result && stale && !analyzing && (
        <p role="status">Settings changed. Re-analyze to update these estimates.</p>
      )}
      {result?.over_limit && (
        <p id={overLimitId} role="alert">
          This folder exceeds the 8,192-chunk limit. Exclude some files, then re-analyze.
        </p>
      )}
      {error && <p role="alert">{error}</p>}
    </>
  );

  const reanalyzeButton = (
    <button
      type="button"
      className="btn btn-secondary"
      disabled={analyzing || submitting}
      onClick={() => void runAnalyze()}
    >
      Re-analyze
    </button>
  );

  // Edit mode already offers Re-analyze in its actions row, so the footer copy is draft-only.
  const reanalyzeFooter = isDraft ? (
    <button
      type="button"
      className="btn btn-secondary"
      disabled={analyzing || submitting}
      onClick={() => void runAnalyze()}
      style={{ marginTop: 'var(--space-xs)' }}
    >
      Re-analyze
    </button>
  ) : undefined;

  const draftActions = (
    <>
      <button
        type="button"
        className="btn btn-secondary"
        disabled={submitting}
        onClick={handleCancel}
      >
        Cancel
      </button>
      {(stale || Boolean(error)) && reanalyzeButton}
      <button
        type="button"
        className="btn"
        disabled={analyzing || submitting || stale || Boolean(result?.over_limit)}
        aria-describedby={result?.over_limit ? overLimitId : undefined}
        onClick={() => void handleStart()}
      >
        {submitting ? 'Starting…' : 'Start Indexing'}
      </button>
    </>
  );

  const editActions = (
    <>
      <button
        type="button"
        className="btn btn-secondary"
        disabled={submitting}
        onClick={handleCancel}
      >
        Cancel
      </button>
      {reanalyzeButton}
      <button
        type="button"
        className="btn"
        disabled={analyzing || submitting || Boolean(result?.over_limit)}
        aria-describedby={result?.over_limit ? overLimitId : undefined}
        onClick={() => void handleSave()}
      >
        {submitting ? 'Saving…' : 'Save & rescan'}
      </button>
    </>
  );

  return (
    <div id="desktop-folder-wizard" onKeyDown={handleKeyDown}>
      {isDraft && !result ? (
        <>
          <h3 ref={headingRef} tabIndex={-1}>
            {error ? `Could not check ${label}` : `Checking ${label}…`}
          </h3>
          {analyzing && <p role="status">Scanning files…</p>}
          {error && <p role="alert">{error}</p>}
          <div className="wizard-actions" data-wizard-actions>
            <button type="button" className="btn btn-secondary" onClick={handleCancel}>
              Cancel
            </button>
            {error && (
              <button
                type="button"
                className="btn btn-secondary"
                disabled={analyzing}
                onClick={() => void runAnalyze()}
              >
                Re-analyze
              </button>
            )}
          </div>
        </>
      ) : (
        <IndexReviewAndConfig
          idPrefix={idPrefix}
          heading={isDraft ? `Analysis Results for: ${label}` : `Edit ${label}`}
          headingRef={headingRef}
          contextPills={<span className="meta-pill">In-place folder</span>}
          analysisResult={result ?? null}
          chunkLimit={result?.chunk_limit || DEFAULT_CHUNK_LIMIT}
          exclusionsApplied={applied}
          onApplySuggestedExclusions={handleApplyExclusions}
          searchModeSlot={
            <SearchModeField
              id={modeId}
              mode={searchMode}
              provider="builtin"
              disabled={analyzing || submitting}
              onChange={(next) => {
                setSearchMode(next);
                setStale(true);
              }}
            />
          }
          platformFieldsSlot={includeCodeSlot}
          filePatterns={filePatternsText}
          onFilePatternsChange={(val) => {
            setFilePatternsText(val);
            setStale(true);
          }}
          excludePatterns={excludePatternsText}
          onExcludePatternsChange={(val) => {
            setExcludePatternsText(val);
            setStale(true);
          }}
          patternsExpanded={patternsExpanded}
          onPatternsExpandedChange={setPatternsExpanded}
          reanalyzeFooter={reanalyzeFooter}
          alertsSlot={alertsSlot}
          actionsSlot={isDraft ? draftActions : editActions}
          disabled={analyzing || submitting}
        />
      )}
    </div>
  );
}
