import type { Ref, ReactNode } from 'react';
import type { IndexAnalysisResult } from '@/types';
import { AnalysisStats } from './AnalysisStats';
import { FileTypeStatsTable } from './FileTypeStatsTable';
import { IndexConfigFields } from './IndexConfigFields';
import { SuggestedExclusionsBanner } from './SuggestedExclusionsBanner';
import { WarningsBanner } from './WarningsBanner';

export interface IndexReviewAndConfigProps {
  /** Prefix for element ids so multiple instances on one page stay unique */
  idPrefix: string;
  heading: string;
  headingRef?: Ref<HTMLHeadingElement>;
  contextPills?: ReactNode;

  analysisResult?: IndexAnalysisResult | null;
  chunkLimit?: number;
  onNavigateToSettings?: () => void;
  exclusionsApplied?: boolean;
  onApplySuggestedExclusions?: () => void;

  searchModeSlot?: ReactNode;
  platformFieldsSlot?: ReactNode;
  beforeAdvancedSlot?: ReactNode;

  filePatterns: string;
  onFilePatternsChange: (val: string) => void;
  excludePatterns: string;
  onExcludePatternsChange: (val: string) => void;
  chunkSize?: number;
  onChunkSizeChange?: (val: number) => void;
  chunkOverlap?: number;
  onChunkOverlapChange?: (val: number) => void;
  maxFileSizeKb?: number;
  onMaxFileSizeKbChange?: (val: number) => void;
  gitCloneTimeoutMinutes?: number;
  onGitCloneTimeoutMinutesChange?: (val: number) => void;
  onTimeoutManuallySet?: (val: boolean) => void;

  patternsExpanded?: boolean;
  onPatternsExpandedChange?: (expanded: boolean) => void;
  reanalyzeFooter?: ReactNode;
  alertsSlot?: ReactNode;
  actionsSlot: ReactNode;
  disabled?: boolean;
}

/**
 * Shared review-and-configure layout for Git and local-folder indexing.
 * Renders analysis results, search/platform options, advanced patterns and
 * caller-supplied actions. Controllers own state and submit behavior.
 */
export function IndexReviewAndConfig({
  idPrefix,
  heading,
  headingRef,
  contextPills,
  analysisResult,
  chunkLimit,
  onNavigateToSettings,
  exclusionsApplied,
  onApplySuggestedExclusions,
  searchModeSlot,
  platformFieldsSlot,
  beforeAdvancedSlot,
  filePatterns,
  onFilePatternsChange,
  excludePatterns,
  onExcludePatternsChange,
  chunkSize,
  onChunkSizeChange,
  chunkOverlap,
  onChunkOverlapChange,
  maxFileSizeKb,
  onMaxFileSizeKbChange,
  gitCloneTimeoutMinutes,
  onGitCloneTimeoutMinutesChange,
  onTimeoutManuallySet,
  patternsExpanded,
  onPatternsExpandedChange,
  reanalyzeFooter,
  alertsSlot,
  actionsSlot,
  disabled = false,
}: IndexReviewAndConfigProps) {
  return (
    <div id={`${idPrefix}-review-config`}>
      <h3 ref={headingRef} tabIndex={-1}>
        {heading}
      </h3>

      {contextPills && (
        <div className="index-meta" style={{ marginBottom: 'var(--space-md)' }}>
          {contextPills}
        </div>
      )}

      {analysisResult && (
        <>
          <WarningsBanner warnings={analysisResult.warnings} />
          <AnalysisStats
            result={analysisResult}
            chunkLimit={chunkLimit}
            onNavigateToSettings={onNavigateToSettings}
          />
          {analysisResult.file_type_stats.length > 0 && (
            <div style={{ marginBottom: 'var(--space-md)' }}>
              <h4 style={{ marginBottom: 'var(--space-xs)' }}>File Types (by estimated chunks)</h4>
              <FileTypeStatsTable stats={analysisResult.file_type_stats} maxRows={15} />
            </div>
          )}
          {onApplySuggestedExclusions && (
            <SuggestedExclusionsBanner
              exclusions={analysisResult.suggested_exclusions}
              applied={Boolean(exclusionsApplied)}
              onApply={onApplySuggestedExclusions}
            />
          )}
        </>
      )}

      {searchModeSlot}
      {platformFieldsSlot}
      {beforeAdvancedSlot}

      <details
        data-desktop-filters
        style={{ marginBottom: 'var(--space-md)' }}
        open={patternsExpanded}
        onToggle={(e) => onPatternsExpandedChange?.((e.currentTarget as HTMLDetailsElement).open)}
      >
        <summary
          style={{
            cursor: 'pointer',
            color: 'var(--color-text-primary)',
            fontWeight: 500,
            marginBottom: 'var(--space-xs)',
          }}
        >
          Advanced Options
        </summary>
        <IndexConfigFields
          idPrefix={idPrefix}
          isLoading={disabled}
          filePatterns={filePatterns}
          setFilePatterns={onFilePatternsChange}
          excludePatterns={excludePatterns}
          setExcludePatterns={onExcludePatternsChange}
          chunkSize={chunkSize}
          setChunkSize={onChunkSizeChange}
          chunkOverlap={chunkOverlap}
          setChunkOverlap={onChunkOverlapChange}
          maxFileSizeKb={maxFileSizeKb}
          setMaxFileSizeKb={onMaxFileSizeKbChange}
          gitCloneTimeoutMinutes={gitCloneTimeoutMinutes}
          setGitCloneTimeoutMinutes={onGitCloneTimeoutMinutesChange}
          setTimeoutManuallySet={onTimeoutManuallySet}
        />
        {reanalyzeFooter}
      </details>

      {alertsSlot}

      <div className="wizard-actions" data-wizard-actions>
        {actionsSlot}
      </div>
    </div>
  );
}
