import { useEffect, useId, useMemo, useRef, useState, type ReactNode, type RefObject } from 'react';
import { Ban, X } from 'lucide-react';
import { api } from '@/api/client';
import {
  contentProtectionApi,
  updateContentProtectionConfigSlice,
  withRequirement,
  type ContentProtectionConfig,
  type ContentProtectionRequirementMode,
} from '@/api/contentProtection';
import { useDialogFocusTrap } from '@/hooks/useDialogFocusTrap';
import type {
  AccessPolicyPreviewRequest,
  AccessPolicyPreviewResponse,
  AccessPolicyPreviewRuleMatch,
  AccessPolicyPreviewSurfaceResult,
  ToolAccessEntry,
  ToolAccessEntryUpdate,
  ToolAccessLevel,
} from '@/types';
import { countEmptyAccessEntries, stripEmptyAccessEntries } from '@/utils/toolAccessOptions';
import { ModalTabs, type ModalTab } from './shared/ModalTabs';
import { ToastContainer, useToast } from './shared/Toast';
import {
  ToolAccessEditor,
  type ToolAccessGroupOption,
  type ToolAccessPolicy,
  type ToolAccessUserOption,
} from './ToolAccessEditor';

type ResourceKind = 'tool' | 'index';
type PreviewFn = (request: AccessPolicyPreviewRequest) => Promise<AccessPolicyPreviewResponse>;

export interface ToolAccessModalProps {
  open: boolean;
  toolName: string;
  policy: ToolAccessPolicy | null;
  userOptions: ToolAccessUserOption[];
  groupOptions: ToolAccessGroupOption[];
  loading?: boolean;
  saving?: boolean;
  disabled?: boolean;
  globalWriteEnabled?: boolean;
  resourceKind?: ResourceKind;
  supportsWrite?: boolean;
  showContentProtection?: boolean;
  loadError?: string | null;
  onRetryLoad?: () => void;
  onPreview?: PreviewFn;
  onChange: (policy: ToolAccessPolicy) => void;
  onSave: (policy: ToolAccessPolicy) => void | Promise<void>;
  onContentProtectionModeChange?: (toolId: string, mode: ContentProtectionRequirementMode) => void;
  onClose: () => void;
}

type CheckStatus = 'loading' | 'ready' | 'error';

interface CheckState {
  status: CheckStatus;
  subject?: string;
  result?: AccessPolicyPreviewResponse;
}

const DEFAULT_ACCESS_LEVEL: ToolAccessLevel = 'deny';
const SHARED_CREDENTIAL_SUBJECT = 'shared_credential';
const USER_SUBJECT_PREFIX = 'user:';
const RULES_TAB_ID = 'rules';
const CHECK_TAB_ID = 'check';

const LEVEL_LABELS: Record<ToolAccessLevel | 'not_applicable', string> = {
  not_applicable: 'Not applicable',
  deny: 'Deny',
  read: 'Read',
  read_write: 'Read+Write',
};

const CHECK_SURFACES = [
  { key: 'chat', label: 'Chat' },
  { key: 'workspace', label: 'Workspace' },
  { key: 'mcp', label: 'MCP' },
] as const;

function formatLevel(level: ToolAccessLevel): string {
  return LEVEL_LABELS[level];
}

function formatProvider(provider: string): string {
  if (provider === 'local_managed') return 'Internal';
  if (provider === 'ldap') return 'LDAP';
  return provider;
}

function formatRuleSource(rule: AccessPolicyPreviewRuleMatch): string {
  if (rule.principal_kind === 'user') return `${rule.display_name} (user)`;
  const provider = rule.provider ? `, ${formatProvider(rule.provider)}` : '';
  return `${rule.display_name} (group${provider})`;
}

function explainSurface(surface: AccessPolicyPreviewSurfaceResult): {
  reason: string;
  overrides: string | null;
} {
  const overrides =
    surface.overridden_rules.length > 0
      ? `Overrides: ${surface.overridden_rules.map(formatRuleSource).join(', ')}`
      : null;

  switch (surface.source) {
    case 'explicit_deny':
      return {
        reason: surface.winning_rules
          .map((rule) => `Denied by ${formatRuleSource(rule)}`)
          .join(', '),
        overrides,
      };
    case 'explicit_grant':
      return {
        reason: surface.winning_rules
          .map((rule) => `Granted by ${formatRuleSource(rule)}`)
          .join(', '),
        overrides,
      };
    case 'default':
      return {
        reason: `No matching rule. Default is ${formatLevel(surface.default_level)}.`,
        overrides: null,
      };
    case 'admin':
      return { reason: 'Admins always have full access.', overrides: null };
    case 'shared_credential_default':
      return {
        reason: `Shared MCP credential has no user; Default (${formatLevel(surface.default_level)}) applies.`,
        overrides: null,
      };
    case 'not_applicable':
      return { reason: 'Shared MCP credentials apply only to MCP endpoints.', overrides: null };
  }
}

function toPreviewEntry(entry: ToolAccessEntry): ToolAccessEntryUpdate {
  return {
    principal_id: entry.principal_id,
    chat_access: entry.chat_access ?? null,
    workspace_access: entry.workspace_access ?? null,
    mcp_access: entry.mcp_access ?? null,
  };
}

function buildPreviewRequest(
  policy: ToolAccessPolicy,
  subject: string,
): AccessPolicyPreviewRequest {
  const isShared = subject === SHARED_CREDENTIAL_SUBJECT;
  return {
    subject_kind: isShared ? 'shared_credential' : 'user',
    user_id: isShared ? null : subject.slice(USER_SUBJECT_PREFIX.length),
    policy: {
      default_chat_access: policy.default_chat_access,
      default_workspace_access: policy.default_workspace_access,
      default_mcp_access: policy.default_mcp_access ?? DEFAULT_ACCESS_LEVEL,
      users: stripEmptyAccessEntries(policy.users).map(toPreviewEntry),
      groups: stripEmptyAccessEntries(policy.groups).map(toPreviewEntry),
    },
  };
}

function canonicalEntries(entries: readonly ToolAccessEntry[]) {
  return stripEmptyAccessEntries(entries)
    .map((entry) => toPreviewEntry(entry))
    .sort((left, right) => left.principal_id.localeCompare(right.principal_id));
}

/** Stable serialization of the saved shape, used to detect unsaved changes. */
function canonicalPolicy(policy: ToolAccessPolicy): string {
  return JSON.stringify({
    default_chat_access: policy.default_chat_access,
    default_workspace_access: policy.default_workspace_access,
    default_mcp_access: policy.default_mcp_access ?? DEFAULT_ACCESS_LEVEL,
    users: canonicalEntries(policy.users),
    groups: canonicalEntries(policy.groups),
  });
}

export function ToolAccessModal(props: ToolAccessModalProps) {
  if (!props.open) {
    return null;
  }
  return <ToolAccessDialog {...props} />;
}

function AccessCheckPanel({
  userOptions,
  selectedSubject,
  onSubjectChange,
  checkState,
  onRetry,
  subjectSelectRef,
}: {
  userOptions: ToolAccessUserOption[];
  selectedSubject: string;
  onSubjectChange: (subject: string) => void;
  checkState: CheckState;
  onRetry: () => void;
  subjectSelectRef: RefObject<HTMLSelectElement>;
}) {
  const subjectId = useId();
  const { result, status } = checkState;

  return (
    <div className="tool-access-check" data-access-check>
      <div className="tool-access-check-controls">
        <label htmlFor={subjectId}>Person or credential</label>
        <select
          id={subjectId}
          ref={subjectSelectRef}
          value={selectedSubject}
          onChange={(event) => onSubjectChange(event.target.value)}
        >
          <option value="">Choose a person or credential...</option>
          {userOptions.map((user) => (
            <option key={user.id} value={`${USER_SUBJECT_PREFIX}${user.id}`}>
              {`${user.display_name || user.username} (@${user.username})`}
            </option>
          ))}
          <option value={SHARED_CREDENTIAL_SUBJECT}>Shared MCP credential (no user)</option>
        </select>
        <p className="tool-access-check-note">Includes your unsaved changes.</p>
      </div>

      {selectedSubject === '' ? (
        <p className="field-help">Choose a person to see their access and the rule behind it.</p>
      ) : null}

      {selectedSubject !== '' && status === 'error' ? (
        <div className="tool-access-check-error" role="alert">
          <p>Unable to check access right now.</p>
          <button type="button" className="btn btn-secondary btn-sm" onClick={onRetry}>
            Retry
          </button>
        </div>
      ) : null}

      {selectedSubject !== '' && status === 'loading' ? (
        <p className="field-help" role="status">
          Checking access...
        </p>
      ) : null}

      {selectedSubject !== '' && result ? (
        <table
          className="tool-access-check-table"
          aria-label="Access check results"
          aria-busy={status === 'loading' ? 'true' : undefined}
          data-access-check-result
        >
          <thead>
            <tr>
              <th scope="col">Surface</th>
              <th scope="col">Access</th>
              <th scope="col">Why</th>
            </tr>
          </thead>
          <tbody>
            {CHECK_SURFACES.map((surfaceRow) => {
              const surface = result[surfaceRow.key];
              const explanation = explainSurface(surface);
              return (
                <tr key={surfaceRow.key} data-access-check-surface={surfaceRow.key}>
                  <th scope="row">{surfaceRow.label}</th>
                  <td className="tool-access-check-source">
                    <span className="tool-access-check-level">
                      {LEVEL_LABELS[surface.effective_level]}
                      {surface.effective_level === 'deny' ? (
                        <Ban size={13} aria-hidden="true" />
                      ) : null}
                    </span>
                  </td>
                  <td>
                    <div className="tool-access-check-source">{explanation.reason}</div>
                    {explanation.overrides ? (
                      <div className="tool-access-check-note">{explanation.overrides}</div>
                    ) : null}
                    {surface.write_disabled_on_tool ? (
                      <div className="tool-access-check-note">
                        Write Access is off for this tool.
                      </div>
                    ) : null}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      ) : null}
    </div>
  );
}

function ToolAccessDialog({
  toolName,
  policy,
  userOptions,
  groupOptions,
  loading = false,
  saving = false,
  disabled = false,
  globalWriteEnabled = true,
  resourceKind = 'tool',
  supportsWrite,
  showContentProtection,
  loadError = null,
  onRetryLoad,
  onPreview,
  onChange,
  onSave,
  onContentProtectionModeChange,
  onClose,
}: ToolAccessModalProps) {
  const titleId = useId();
  const dialogRef = useRef<HTMLDivElement>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const checkSubjectSelectRef = useRef<HTMLSelectElement>(null);
  const keepEditingButtonRef = useRef<HTMLButtonElement>(null);
  const discardTriggerRef = useRef<HTMLElement | null>(null);
  const previewRunnerRef = useRef<PreviewFn | null>(null);
  const [activeTab, setActiveTab] = useState(RULES_TAB_ID);
  const [selectedSubject, setSelectedSubject] = useState('');
  const [checkState, setCheckState] = useState<CheckState>({ status: 'loading' });
  const [checkRetryCount, setCheckRetryCount] = useState(0);
  const [initialSnapshot, setInitialSnapshot] = useState<string | null>(null);
  const [confirmingDiscard, setConfirmingDiscard] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [contentProtectionConfig, setContentProtectionConfig] =
    useState<ContentProtectionConfig | null>(null);
  const [contentProtectionSaving, setContentProtectionSaving] = useState(false);
  const [toasts, toast] = useToast();

  const isIndex = resourceKind === 'index';
  const effectiveSupportsWrite = supportsWrite ?? !isIndex;
  const effectiveShowContentProtection = showContentProtection ?? !isIndex;
  const toolId = policy?.tool_id ?? '';
  const runPreview: PreviewFn =
    onPreview ??
    (isIndex
      ? (request) => api.previewIndexAccessPolicy(toolId, request)
      : (request) => api.previewToolAccessPolicy(toolId, request));

  const currentSnapshot = policy ? canonicalPolicy(policy) : null;
  const isDirty = initialSnapshot !== null && currentSnapshot !== initialSnapshot;

  const handleCloseRequest = () => {
    if (saving) return;
    if (isDirty) {
      discardTriggerRef.current = document.activeElement as HTMLElement | null;
      setConfirmingDiscard(true);
      return;
    }
    onClose();
  };

  const dismissDiscardPrompt = () => {
    setConfirmingDiscard(false);
    requestAnimationFrame(() => (discardTriggerRef.current ?? closeButtonRef.current)?.focus());
  };

  const handleEscape = () => {
    if (confirmingDiscard) {
      dismissDiscardPrompt();
      return;
    }
    handleCloseRequest();
  };

  useDialogFocusTrap(dialogRef, closeButtonRef, { onEscape: handleEscape });

  useEffect(() => {
    if (confirmingDiscard) keepEditingButtonRef.current?.focus();
  }, [confirmingDiscard]);

  useEffect(() => {
    previewRunnerRef.current = runPreview;
  });

  useEffect(() => {
    if (initialSnapshot === null && policy && !loading) {
      setInitialSnapshot(canonicalPolicy(policy));
    }
  }, [initialSnapshot, loading, policy]);

  useEffect(() => {
    if (!effectiveShowContentProtection) return undefined;

    let active = true;
    void contentProtectionApi
      .getConfig()
      .then((config) => {
        if (active) setContentProtectionConfig(config);
      })
      .catch(() => {
        if (active) setContentProtectionConfig(null);
      });
    return () => {
      active = false;
    };
  }, [effectiveShowContentProtection]);

  const checkRequest = useMemo(
    () =>
      activeTab === CHECK_TAB_ID && policy && selectedSubject !== ''
        ? buildPreviewRequest(policy, selectedSubject)
        : null,
    [activeTab, policy, selectedSubject],
  );

  useEffect(() => {
    if (!checkRequest || !previewRunnerRef.current) return undefined;

    let current = true;
    setCheckState((previous) => ({
      status: 'loading',
      subject: selectedSubject,
      result: previous.subject === selectedSubject ? previous.result : undefined,
    }));
    previewRunnerRef.current(checkRequest).then(
      (result) => {
        if (current) setCheckState({ status: 'ready', subject: selectedSubject, result });
      },
      () => {
        if (current) setCheckState({ status: 'error', subject: selectedSubject });
      },
    );
    return () => {
      current = false;
    };
  }, [checkRequest, checkRetryCount, selectedSubject]);

  const handleContentProtectionModeChange = async (mode: ContentProtectionRequirementMode) => {
    if (!policy || contentProtectionSaving) return;

    setContentProtectionSaving(true);
    try {
      const savedConfig = await updateContentProtectionConfigSlice((config) =>
        withRequirement(config, 'tool', policy.tool_id, mode),
      );
      setContentProtectionConfig(savedConfig);
      onContentProtectionModeChange?.(policy.tool_id, mode);
      toast.success('Content protection updated');
    } catch (error) {
      toast.error(error instanceof Error ? error.message : 'Failed to update content protection');
    } finally {
      setContentProtectionSaving(false);
    }
  };

  const handleSave = async () => {
    if (!policy) return;

    const draft: ToolAccessPolicy = {
      ...policy,
      users: stripEmptyAccessEntries(policy.users),
      groups: stripEmptyAccessEntries(policy.groups),
      default_mcp_access: policy.default_mcp_access ?? DEFAULT_ACCESS_LEVEL,
    };
    setSaveError(null);
    try {
      await onSave(draft);
      setInitialSnapshot(canonicalPolicy(draft));
      setConfirmingDiscard(false);
    } catch (error) {
      setSaveError(error instanceof Error ? error.message : 'Unable to save access changes.');
    }
  };

  const handleCheckUserAccess = (userId: string) => {
    setSelectedSubject(`${USER_SUBJECT_PREFIX}${userId}`);
    setActiveTab(CHECK_TAB_ID);
    window.requestAnimationFrame(() => checkSubjectSelectRef.current?.focus());
  };

  const heading = isIndex ? `Index Access - ${toolName}` : `Tool Access - ${toolName}`;
  const editorDisabled = disabled || loading || saving || policy == null;
  const emptyEntryCount = policy ? countEmptyAccessEntries([...policy.users, ...policy.groups]) : 0;
  const contentProtectionMode =
    contentProtectionConfig && policy
      ? contentProtectionConfig.requirements.some(
          (requirement) =>
            requirement.scope_kind === 'tool' &&
            requirement.scope_key === policy.tool_id &&
            requirement.mode === 'require',
        )
        ? 'require'
        : 'inherit'
      : 'inherit';

  // A result belongs to the person it was checked for; never show it under another name.
  const visibleCheckState: CheckState =
    checkState.subject === selectedSubject ? checkState : { status: 'loading' };

  let modalBody: ReactNode;
  if (loadError) {
    modalBody = (
      <div
        id="tool-access-load-error"
        className="tool-access-load-error tool-access-modal-alert"
        role="alert"
      >
        <p>{loadError}</p>
        {onRetryLoad ? (
          <button type="button" className="btn btn-secondary" onClick={onRetryLoad}>
            Retry
          </button>
        ) : null}
      </div>
    );
  } else if (loading || policy == null) {
    modalBody = (
      <p className="field-help" role="status" style={{ margin: 0 }}>
        Loading access policy...
      </p>
    );
  } else {
    const tabs: ModalTab[] = [
      {
        id: RULES_TAB_ID,
        label: 'Access rules',
        content: (
          <div id="tool-access-rules">
            <ToolAccessEditor
              policy={policy}
              userOptions={userOptions}
              groupOptions={groupOptions}
              disabled={editorDisabled}
              globalWriteEnabled={globalWriteEnabled}
              supportsWrite={effectiveSupportsWrite}
              onCheckUserAccess={handleCheckUserAccess}
              onChange={onChange}
            />
            {effectiveShowContentProtection && contentProtectionConfig?.enabled ? (
              <section id="tool-content-protection" data-tool-content-protection>
                <div className="tool-access-content-protection-heading">
                  <label htmlFor="tool-content-protection-mode">Content protection</label>
                  <span className="field-help">Saves immediately</span>
                </div>
                <select
                  id="tool-content-protection-mode"
                  data-tool-content-protection-mode
                  value={contentProtectionMode}
                  disabled={disabled || contentProtectionSaving}
                  onChange={(event) =>
                    void handleContentProtectionModeChange(
                      event.target.value as ContentProtectionRequirementMode,
                    )
                  }
                >
                  <option value="inherit">Inherit</option>
                  <option value="require">Require classification</option>
                </select>
                {contentProtectionConfig.coverage_mode === 'all_supported_traffic' && (
                  <p className="field-help">
                    Coverage is currently All supported traffic; scope requirements apply when
                    coverage is Selected scopes.
                  </p>
                )}
              </section>
            ) : null}
          </div>
        ),
      },
      {
        id: CHECK_TAB_ID,
        label: 'Check access',
        content: (
          <div id="tool-access-check">
            <AccessCheckPanel
              userOptions={userOptions}
              selectedSubject={selectedSubject}
              onSubjectChange={setSelectedSubject}
              checkState={visibleCheckState}
              onRetry={() => setCheckRetryCount((count) => count + 1)}
              subjectSelectRef={checkSubjectSelectRef}
            />
          </div>
        ),
      },
    ];
    modalBody = (
      <ModalTabs
        idPrefix="tool-access"
        label="Access configuration tabs"
        tabs={tabs}
        activeTabId={activeTab}
        onChange={setActiveTab}
      />
    );
  }

  return (
    <div className="modal-overlay" onClick={handleCloseRequest}>
      <div
        ref={dialogRef}
        id="tool-access-dialog"
        className="modal-content modal-large modal-with-tabs tool-access-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        tabIndex={-1}
        onClick={(event) => event.stopPropagation()}
      >
        <div className="modal-header">
          <h3 id={titleId}>{heading}</h3>
          <button
            ref={closeButtonRef}
            type="button"
            className="modal-close"
            aria-label="Close"
            disabled={saving}
            onClick={handleCloseRequest}
          >
            <X size={18} aria-hidden="true" />
          </button>
        </div>
        <div className="modal-body">{modalBody}</div>
        {confirmingDiscard ? (
          <div
            className="tool-access-callout tool-access-discard-banner"
            role="alert"
            data-tool-access-discard-confirm
          >
            <p>
              <strong>Discard access changes?</strong> Unsaved changes will be lost.
            </p>
            <div className="tool-access-discard-actions">
              <button
                ref={keepEditingButtonRef}
                type="button"
                className="btn btn-secondary"
                disabled={saving}
                onClick={dismissDiscardPrompt}
              >
                Keep editing
              </button>
              <button type="button" className="btn btn-danger" disabled={saving} onClick={onClose}>
                Discard changes
              </button>
            </div>
          </div>
        ) : null}
        {saveError ? (
          <div
            className="tool-access-callout tool-access-modal-alert"
            role="alert"
            data-tool-access-save-error
          >
            {saveError}
          </div>
        ) : null}
        <div className="modal-footer">
          {policy != null && emptyEntryCount > 0 ? (
            <p className="field-help tool-access-footer-note">
              {emptyEntryCount === 1
                ? "1 entry has no rule and won't be saved."
                : `${emptyEntryCount} entries have no rule and won't be saved.`}
            </p>
          ) : null}
          <button
            type="button"
            className="btn btn-secondary"
            disabled={saving}
            onClick={handleCloseRequest}
          >
            Cancel
          </button>
          <button
            type="button"
            className="btn btn-primary"
            disabled={policy == null || loading || saving || disabled || Boolean(loadError)}
            onClick={() => void handleSave()}
          >
            {saving ? 'Saving...' : 'Save Access'}
          </button>
        </div>
        <ToastContainer toasts={toasts} onDismiss={toast.dismiss} />
      </div>
    </div>
  );
}
