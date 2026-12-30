import type { IndexAnalysisResult } from '@/types';

interface AnalysisStatsProps {
  result: IndexAnalysisResult;
  /** Called when user clicks the sequential loading link */
  onNavigateToSettings?: () => void;
  chunkLimit?: number;
}

/**
 * Shared component for displaying index analysis statistics.
 * Used by GitIndexWizard and UploadForm.
 */
export function AnalysisStats({ result, onNavigateToSettings, chunkLimit }: AnalysisStatsProps) {
  const formatMemory = (mb: number): string => {
    if (mb < 1024) return `${mb.toLocaleString()} MB`;
    return `${(mb / 1024).toFixed(1)} GB`;
  };

  // Build array of stat items to render
  const stats: Array<{ value: string; label: string; color?: string; warning?: string }> = [
    { value: result.total_files.toLocaleString(), label: 'Files' },
    { value: `${result.total_size_mb.toLocaleString()} MB`, label: 'Source Size' },
    {
      value: `${result.estimated_chunks.toLocaleString()}${chunkLimit === undefined ? '' : ` / ${chunkLimit.toLocaleString()}`}`,
      label: 'Est. Chunks',
      color:
        chunkLimit !== undefined && result.estimated_chunks > chunkLimit
          ? 'var(--color-error)'
          : undefined,
      warning:
        chunkLimit !== undefined && result.estimated_chunks > chunkLimit ? 'Over limit' : undefined,
    },
    {
      value: `${result.estimated_index_size_mb.toLocaleString()} MB`,
      label: 'Est. Index Size',
      color: result.estimated_index_size_mb > 500 ? 'var(--color-error)' : undefined,
      warning: result.estimated_index_size_mb > 500 ? 'Over 500 MB' : undefined,
    },
  ];

  // Add commit history if available
  if (result.commit_history && result.commit_history.total_commits > 0) {
    stats.push({
      value: result.commit_history.total_commits.toLocaleString(),
      label: 'Total Commits',
    });
  }

  // Add memory estimates if available
  if (result.memory_estimate) {
    stats.push({
      value: formatMemory(result.memory_estimate.steady_memory_mb),
      label: 'Steady-State RAM',
      color: 'var(--color-success)',
    });
    stats.push({
      value: formatMemory(result.memory_estimate.peak_memory_mb),
      label: 'Peak RAM (loading)',
      color: 'var(--color-warning)',
    });
    if (result.total_memory_with_existing_mb) {
      stats.push({
        value: formatMemory(result.total_memory_with_existing_mb),
        label: 'Total w/ Existing',
        color: 'var(--color-accent)',
      });
    }
  }

  const statBoxStyle: React.CSSProperties = {
    border: '1px solid var(--color-border)',
    background: 'var(--color-panel, var(--color-surface))',
    padding: '12px',
    borderRadius: 'var(--radius-sm)',
    textAlign: 'center',
    flex: '1 1 0',
    minWidth: '80px',
  };

  // Source order is label then value (valid <dl>); column-reverse keeps the value visually on top.
  const statBoxColumnStyle: React.CSSProperties = {
    ...statBoxStyle,
    display: 'flex',
    flexDirection: 'column-reverse',
  };

  return (
    <div style={{ marginBottom: '16px' }}>
      <dl
        data-analysis-stats
        style={{ display: 'flex', flexWrap: 'wrap', gap: '12px', margin: '0 0 12px' }}
      >
        {stats.map((stat) => (
          <div key={stat.label} data-analysis-stat={stat.label} style={statBoxColumnStyle}>
            <dt style={{ fontSize: '0.85rem', color: 'var(--color-text-secondary)' }}>
              {stat.label}
            </dt>
            <dd
              style={{
                fontSize: '1.5rem',
                fontWeight: 'bold',
                color: stat.color || 'var(--color-accent)',
                margin: 0,
              }}
            >
              {stat.value}
              {stat.warning && (
                <span
                  style={{
                    display: 'block',
                    fontSize: '0.85rem',
                    fontWeight: 'normal',
                    color: 'var(--color-error)',
                  }}
                >
                  {stat.warning}
                </span>
              )}
            </dd>
          </div>
        ))}
      </dl>

      {/* Memory note with dimension info */}
      {result.memory_estimate && (
        <div
          style={{ fontSize: '0.85rem', color: 'var(--color-text-secondary)', marginTop: '8px' }}
        >
          RAM estimates based on {result.memory_estimate.embedding_dimension}-dim embeddings. Peak
          memory occurs during index loading.{' '}
          {onNavigateToSettings ? (
            <a
              href="#settings"
              onClick={(e) => {
                e.preventDefault();
                onNavigateToSettings();
              }}
              style={{
                color: 'var(--color-accent)',
                textDecoration: 'underline',
                cursor: 'pointer',
              }}
            >
              Use sequential loading
            </a>
          ) : (
            <span>Use sequential loading in Settings</span>
          )}{' '}
          to reduce peak.
        </div>
      )}
    </div>
  );
}
