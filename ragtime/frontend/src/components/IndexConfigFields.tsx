// Placeholders should match constants in GitIndexWizard.tsx
const PLACEHOLDER_FILE_PATTERNS = 'e.g. **/*.py, **/*.md (default: all files)';
const PLACEHOLDER_EXCLUDE_PATTERNS = 'e.g. **/node_modules/**, **/__pycache__/**';

/**
 * IndexConfigFields renders ADVANCED indexing options (patterns, chunking, timeouts).
 * OCR Mode and Vector Store are handled by OcrVectorStoreFields for prominent visibility.
 * Chunking and file-size fields render only when both their value and setter are provided.
 */
export interface IndexConfigFieldsProps {
  isLoading: boolean;
  /** Prefix for element ids so multiple instances on one page stay unique */
  idPrefix?: string;
  filePatterns: string;
  setFilePatterns: (val: string) => void;
  excludePatterns: string;
  setExcludePatterns: (val: string) => void;
  chunkSize?: number;
  setChunkSize?: (val: number) => void;
  chunkOverlap?: number;
  setChunkOverlap?: (val: number) => void;
  maxFileSizeKb?: number;
  setMaxFileSizeKb?: (val: number) => void;

  // Git-specific props (optional)
  gitCloneTimeoutMinutes?: number;
  setGitCloneTimeoutMinutes?: (val: number) => void;
  setTimeoutManuallySet?: (val: boolean) => void;
}

export function IndexConfigFields({
  isLoading,
  idPrefix = 'index-config',
  filePatterns,
  setFilePatterns,
  excludePatterns,
  setExcludePatterns,
  chunkSize,
  setChunkSize,
  chunkOverlap,
  setChunkOverlap,
  maxFileSizeKb,
  setMaxFileSizeKb,
  gitCloneTimeoutMinutes,
  setGitCloneTimeoutMinutes,
  setTimeoutManuallySet,
}: IndexConfigFieldsProps) {
  return (
    <div
      style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 240px), 1fr))',
        gap: '16px',
        marginBottom: '16px',
      }}
    >
      <div className="form-group">
        <label htmlFor={`${idPrefix}-file-patterns`}>File Patterns (comma-separated)</label>
        <input
          id={`${idPrefix}-file-patterns`}
          type="text"
          value={filePatterns}
          onChange={(e) => setFilePatterns(e.target.value)}
          placeholder={PLACEHOLDER_FILE_PATTERNS}
          disabled={isLoading}
        />
      </div>
      <div className="form-group">
        <label htmlFor={`${idPrefix}-exclude-patterns`}>Exclude Patterns</label>
        <input
          id={`${idPrefix}-exclude-patterns`}
          type="text"
          value={excludePatterns}
          onChange={(e) => setExcludePatterns(e.target.value)}
          placeholder={PLACEHOLDER_EXCLUDE_PATTERNS}
          disabled={isLoading}
        />
      </div>

      {chunkSize !== undefined && setChunkSize && (
        <div className="form-group">
          <label htmlFor={`${idPrefix}-chunk-size`}>Chunk Size</label>
          <input
            id={`${idPrefix}-chunk-size`}
            type="number"
            value={chunkSize}
            onChange={(e) => setChunkSize(parseInt(e.target.value, 10) || 1000)}
            min={100}
            max={4000}
            disabled={isLoading}
          />
        </div>
      )}
      {chunkOverlap !== undefined && setChunkOverlap && (
        <div className="form-group">
          <label htmlFor={`${idPrefix}-chunk-overlap`}>Chunk Overlap</label>
          <input
            id={`${idPrefix}-chunk-overlap`}
            type="number"
            value={chunkOverlap}
            onChange={(e) => setChunkOverlap(parseInt(e.target.value, 10) || 200)}
            min={0}
            max={1000}
            disabled={isLoading}
          />
        </div>
      )}

      {maxFileSizeKb !== undefined && setMaxFileSizeKb && (
        <div className="form-group">
          <label htmlFor={`${idPrefix}-max-file-size`}>Max File Size (KB)</label>
          <input
            id={`${idPrefix}-max-file-size`}
            type="number"
            value={maxFileSizeKb}
            onChange={(e) => setMaxFileSizeKb(parseInt(e.target.value, 10) || 500)}
            min={10}
            max={10000}
            disabled={isLoading}
          />
          <small style={{ color: 'var(--color-text-muted)', fontSize: '0.8rem' }}>
            Files larger than this are skipped
          </small>
        </div>
      )}

      {gitCloneTimeoutMinutes !== undefined && setGitCloneTimeoutMinutes && (
        <div className="form-group">
          <label htmlFor={`${idPrefix}-clone-timeout`}>Clone Timeout (min)</label>
          <input
            id={`${idPrefix}-clone-timeout`}
            type="number"
            value={gitCloneTimeoutMinutes}
            onChange={(e) => {
              setGitCloneTimeoutMinutes(parseInt(e.target.value, 10) || 5);
              if (setTimeoutManuallySet) setTimeoutManuallySet(true);
            }}
            min={1}
            max={480}
            disabled={isLoading}
          />
          <small style={{ color: 'var(--color-text-muted)', fontSize: '0.8rem' }}>
            Auto-scales with history depth
          </small>
        </div>
      )}
    </div>
  );
}
