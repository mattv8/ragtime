import type { ReactNode } from 'react';

export interface GitSourceFieldsProps {
  /** Prefix for element ids so Web and Desktop instances stay unique */
  idPrefix: string;
  gitUrl: string;
  onGitUrlChange: (url: string) => void;
  urlInputType?: 'text' | 'url';
  urlPlaceholder?: string;
  /** Marks the Git URL label with a required indicator */
  urlRequired?: boolean;
  urlHelpText?: ReactNode;
  isPrivateRepo: boolean;
  onPrivateRepoChange: (checked: boolean) => void;
  privateLabel?: string;
  checkingVisibility?: boolean;
  /** Desktop places the private toggle before credentials and the branch row; Web places it after */
  privateCheckboxBeforeBranch?: boolean;
  /** Credential inputs (token, username, etc.) supplied by the caller */
  credentialsSlot?: ReactNode;
  branches: string[];
  selectedBranch: string;
  onBranchChange: (branch: string) => void;
  loadingBranches?: boolean;
  branchError?: string | null;
  branchNotice?: string;
  branchPlaceholder?: string;
  /** Caller-supplied branch action, e.g. a "Load branches" button */
  branchActionSlot?: ReactNode;
  /** Caller-supplied control shown beside the branch field, e.g. a reindex interval select */
  branchCompanionSlot?: ReactNode;
  disabled?: boolean;
}

/**
 * Shared Git source inputs (URL, private repository, credentials, branch) used by
 * both the Web and Desktop Git index wizards. Callers own the state and fetch logic.
 */
export function GitSourceFields({
  idPrefix,
  gitUrl,
  onGitUrlChange,
  urlInputType = 'text',
  urlPlaceholder,
  urlRequired = false,
  urlHelpText,
  isPrivateRepo,
  onPrivateRepoChange,
  privateLabel = 'Private repository (requires authentication)',
  checkingVisibility = false,
  privateCheckboxBeforeBranch = false,
  credentialsSlot,
  branches,
  selectedBranch,
  onBranchChange,
  loadingBranches = false,
  branchError,
  branchNotice,
  branchPlaceholder,
  branchActionSlot,
  branchCompanionSlot,
  disabled = false,
}: GitSourceFieldsProps) {
  const privateCheckbox = (
    <div className="form-group" style={{ marginBottom: '16px' }}>
      <label
        className="checkbox-label"
        htmlFor={`${idPrefix}-private`}
        style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', cursor: 'pointer' }}
      >
        <input
          id={`${idPrefix}-private`}
          type="checkbox"
          checked={isPrivateRepo}
          onChange={(event) => onPrivateRepoChange(event.target.checked)}
          style={{ width: 'auto', margin: 0 }}
          disabled={disabled || checkingVisibility}
        />
        {privateLabel}
        {checkingVisibility && (
          <span style={{ color: 'var(--color-text-muted)', fontSize: '0.85em' }}>
            (checking...)
          </span>
        )}
      </label>
    </div>
  );

  const branchDescribedBy =
    [
      branchError ? `${idPrefix}-branch-error` : null,
      branchNotice ? `${idPrefix}-branch-notice` : null,
    ]
      .filter(Boolean)
      .join(' ') || undefined;

  return (
    <div id={`${idPrefix}-source-fields`}>
      <div className="form-group" style={{ marginBottom: '16px' }}>
        <label htmlFor={`${idPrefix}-url`}>Git URL{urlRequired ? ' *' : ''}</label>
        <input
          id={`${idPrefix}-url`}
          type={urlInputType}
          value={gitUrl}
          placeholder={urlPlaceholder}
          onChange={(event) => onGitUrlChange(event.target.value)}
          aria-describedby={urlHelpText ? `${idPrefix}-url-help` : undefined}
          disabled={disabled}
        />
        {urlHelpText && (
          <div id={`${idPrefix}-url-help`} className="field-help">
            {urlHelpText}
          </div>
        )}
      </div>

      {privateCheckboxBeforeBranch && privateCheckbox}
      {credentialsSlot}
      {branchActionSlot}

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
          <label htmlFor={`${idPrefix}-branch`}>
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
              id={`${idPrefix}-branch`}
              value={selectedBranch}
              onChange={(event) => onBranchChange(event.target.value)}
              style={{ width: '100%' }}
              aria-describedby={branchDescribedBy}
              aria-invalid={Boolean(branchError) || undefined}
              disabled={disabled}
            >
              {branches.map((branch) => (
                <option key={branch} value={branch}>
                  {branch}
                </option>
              ))}
            </select>
          ) : (
            <input
              id={`${idPrefix}-branch`}
              type="text"
              value={selectedBranch}
              onChange={(event) => onBranchChange(event.target.value)}
              placeholder={branchPlaceholder ?? (branchError ? 'Enter branch name' : 'main')}
              aria-describedby={branchDescribedBy}
              aria-invalid={Boolean(branchError) || undefined}
              disabled={disabled}
            />
          )}
          {branchError && (
            <small
              id={`${idPrefix}-branch-error`}
              style={{
                color: 'var(--color-error)',
                fontSize: '0.85em',
                display: 'block',
                marginTop: '0.25rem',
              }}
            >
              {branchError}
            </small>
          )}
          {branchNotice && (
            <small
              id={`${idPrefix}-branch-notice`}
              role="status"
              className="field-help"
              style={{ display: 'block' }}
            >
              {branchNotice}
            </small>
          )}
        </div>
        {branchCompanionSlot}
      </div>

      {!privateCheckboxBeforeBranch && privateCheckbox}
    </div>
  );
}
