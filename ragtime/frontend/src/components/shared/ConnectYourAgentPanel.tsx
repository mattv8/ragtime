import { useCallback, useEffect, useRef, useState } from 'react';
import { X } from 'lucide-react';
import { api } from '@/api';
import type { WorkspaceDevelopmentCredential } from '@/types';
import { DeleteConfirmButton } from '../DeleteConfirmButton';
import { InlineCopyButton } from './InlineCopyButton';
import { MiniLoadingSpinner } from './MiniLoadingSpinner';
import {
  CODING_AGENT_CLIENTS,
  type CodingAgentClientId,
  type CodingAgentSelectionRequest,
} from './codingAgentClients';
import { CodingAgentClientGuide } from './CodingAgentClientGuide';
import './CodingAgentSetup.css';
import './CodingAgentCredentialOptions.css';

interface ConnectYourAgentPanelProps {
  workspaceId: string;
  canManage: boolean;
  selectionRequest?: CodingAgentSelectionRequest;
}

type SetupStep = 'create' | 'connect' | 'start';
const PREVIEW_TOKEN_PLACEHOLDER = '‹credential included when you copy›';

function getErrorMessage(reason: unknown, fallback: string): string {
  return reason instanceof Error ? reason.message : fallback;
}

function buildSetupInstructions(
  bootstrapManifestUrl: string,
  workspaceId: string,
  token: string,
  credentialName: string,
  scopes: string[],
  clientId: CodingAgentClientId,
): string {
  const client = CODING_AGENT_CLIENTS.find((item) => item.id === clientId)!;
  return [
    `# Set up ${client.label}`,
    '',
    `Authenticate with this workspace's development credential. Authorized scopes: ${scopes.join(', ') || 'workspace development access'}. Use the manifest URL to discover and install required skills, configuration, and rules.`,
    '',
    '**Manifest URL:**',
    bootstrapManifestUrl,
    '',
    '**Workspace ID:**',
    workspaceId,
    '',
    `**Credential (${credentialName}):**`,
    token,
    '',
    '**Selected client profile:**',
    client.label,
    '',
    `**Profile ID:** ${client.id}`,
    '',
    '## Instructions for trusted receiving agent',
    '',
    `1. **Fetch the manifest** from the URL above with an Authorization: Bearer <credential> header. Use only the selected \`${client.id}\` profile.`,
    '',
    '2. **Download and verify** all required skills, rules, and configuration files. Verify checksums as indicated in the manifest.',
    '',
    '3. **Install locally for the selected profile** using that profile’s destinations and merge instructions. Preserve unrelated configuration, provider settings, and user rules; update managed entries without duplicating them. Keep setup files separate from the remote workspace’s application source.',
    '',
    '4. **Store the credential privately** outside version control. Arrange the environment variable(s) declared in the manifest when launching your client.',
    '',
    '5. **Load core guidance** and verify MCP connectivity and workspace context are accessible.',
    '',
    '6. **Report** whether your agent client needs a restart or new session to load the installed configuration.',
    '',
    'Keep the credential in the private store or launch environment from step 4. Do not repeat it in outputs, application files, managed configuration, summaries, or logs.',
    '',
    'If this credential has been revoked or rotated, create or rotate a new credential instead of re-using it.',
  ].join('\n');
}

const CREDENTIAL_SCOPE_PRESETS = [
  { label: 'Read only', scopes: ['read'] },
  { label: 'Read / Write', scopes: ['read', 'write'] },
  { label: 'Read / Write / Execute', scopes: ['read', 'write', 'exec'] },
] as const;

const CREDENTIAL_EXPIRATIONS = [
  { label: 'No expiration', value: 'none', days: null },
  { label: '7 days', value: '7d', days: 7 },
  { label: '30 days', value: '30d', days: 30 },
  { label: '90 days', value: '90d', days: 90 },
  { label: '1 year', value: '365d', days: 365 },
] as const;

type CredentialExpirationValue = (typeof CREDENTIAL_EXPIRATIONS)[number]['value'];

function isCredentialExpirationValue(value: string): value is CredentialExpirationValue {
  return CREDENTIAL_EXPIRATIONS.some((option) => option.value === value);
}

function getExpiry(value: CredentialExpirationValue): string | null {
  const option = CREDENTIAL_EXPIRATIONS.find((item) => item.value === value)!;
  return option.days === null
    ? null
    : new Date(Date.now() + option.days * 86_400_000).toISOString();
}

const NATIVE_MANIFEST_CLIENT_IDS = new Set<CodingAgentClientId>([
  'opencode',
  'claude-code',
  'codex',
]);

function getCredentialStatus(
  credential: WorkspaceDevelopmentCredential,
): 'Active' | 'Expired' | 'Revoked' {
  if (credential.revoked_at) return 'Revoked';
  if (credential.expires_at && new Date(credential.expires_at).getTime() <= Date.now())
    return 'Expired';
  return 'Active';
}

function getScopeDescription(credential: WorkspaceDevelopmentCredential): string {
  return credential.scopes.length > 0
    ? `Authorized scopes: ${credential.scopes.join(', ')}`
    : 'Authorized workspace development access';
}

function getExpiryDescription(credential: WorkspaceDevelopmentCredential): string {
  if (!credential.expires_at) return 'No expiration';
  const expiry = new Date(credential.expires_at);
  if (Number.isNaN(expiry.getTime())) return 'Expiration unavailable';
  const formatter = new Intl.DateTimeFormat(undefined, {
    dateStyle: 'medium',
    timeStyle: 'short',
  });
  return `Expires ${formatter.format(expiry)} (${formatter.resolvedOptions().timeZone})`;
}

function buildFirstRequest(workspaceId: string): string {
  return `Use workspace_development_context with workspace ID ${workspaceId} to inspect this workspace and summarize the current project and available capabilities. Do not change files or run commands.`;
}

/**
 * Wraps children in optional details disclosure for OAuth clients.
 * Returns uncontrolled details element or fragment based on isOptional.
 * React state remains in parent; DOM node is stable for credential state preservation.
 */
function OptionalCredentialManagement({
  isOptional,
  children,
}: {
  isOptional: boolean;
  children: React.ReactNode;
}) {
  if (isOptional) {
    return (
      <details
        className="userspace-connect-agent-oauth-advanced"
        data-userspace-disclosure="oauth-workspace-credentials"
      >
        <summary>Advanced: workspace credentials</summary>
        {children}
      </details>
    );
  }
  return <>{children}</>;
}

function SetupSteps({ step }: { step: SetupStep }) {
  const steps: Array<{ id: SetupStep; label: string }> = [
    { id: 'create', label: 'Create access' },
    { id: 'connect', label: 'Connect agent' },
    { id: 'start', label: 'Start working' },
  ];
  const currentIndex = steps.findIndex((item) => item.id === step);
  return (
    <ol
      className="wizard-progress userspace-connect-agent-steps"
      aria-label="Coding agent setup steps"
    >
      {steps.map((item, index) => (
        <li
          key={item.id}
          className={`wizard-step${index === currentIndex ? ' active' : ''}${index < currentIndex ? ' completed' : ''}`}
          aria-current={item.id === step ? 'step' : undefined}
        >
          <span className="step-number">{index + 1}</span>
          <span className="step-title">{item.label}</span>
        </li>
      ))}
    </ol>
  );
}

export function ConnectYourAgentPanel({
  workspaceId,
  canManage,
  selectionRequest,
}: ConnectYourAgentPanelProps) {
  const [credentials, setCredentials] = useState<WorkspaceDevelopmentCredential[]>([]);
  const [token, setToken] = useState<string | null>(null);
  const [tokenCredentialId, setTokenCredentialId] = useState<string | null>(null);
  const [activeCredentialId, setActiveCredentialId] = useState<string | null>(null);
  const [step, setStep] = useState<SetupStep>('create');
  const [showCreateForm, setShowCreateForm] = useState(true);
  const [pendingRotationId, setPendingRotationId] = useState<string | null>(null);
  const [name, setName] = useState('External agent');
  const [scopes, setScopes] = useState<string[]>(['read', 'write', 'exec']);
  const [expiration, setExpiration] = useState<CredentialExpirationValue>('none');
  const [loading, setLoading] = useState(false);
  const [listState, setListState] = useState<'loading' | 'ready' | 'error'>('loading');
  const [listError, setListError] = useState('');
  const listRequestRef = useRef(0);
  const credentialsHeadingRef = useRef<HTMLHeadingElement>(null);
  const [isCreating, setIsCreating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedClientId, setSelectedClientId] = useState<CodingAgentClientId>('opencode');
  const [instructionsExpanded, setInstructionsExpanded] = useState(false);
  const workspaceRef = useRef(workspaceId);
  const canManageRef = useRef(canManage);
  const selectedRequestIdRef = useRef<number | null>(null);
  const selectedWorkspaceRef = useRef(workspaceId);
  workspaceRef.current = workspaceId;
  canManageRef.current = canManage;

  const isCurrentContext = useCallback(
    (requestedWorkspaceId: string) =>
      workspaceRef.current === requestedWorkspaceId && canManageRef.current,
    [],
  );

  const runWorkspaceAction = useCallback(
    async (action: (requestedWorkspaceId: string) => Promise<void>, fallback: string) => {
      const requestedWorkspaceId = workspaceId;
      setLoading(true);
      setError(null);
      try {
        await action(requestedWorkspaceId);
      } catch (reason) {
        if (isCurrentContext(requestedWorkspaceId)) {
          setError(getErrorMessage(reason, fallback));
        }
      } finally {
        if (isCurrentContext(requestedWorkspaceId)) {
          setLoading(false);
        }
      }
    },
    [isCurrentContext, workspaceId],
  );

  const loadCredentials = useCallback(() => {
    const request = ++listRequestRef.current;
    setListState('loading');
    void api
      .listWorkspaceDevelopmentCredentials(workspaceId)
      .then((items) => {
        if (request !== listRequestRef.current || !isCurrentContext(workspaceId)) return;
        setCredentials(items);
        setShowCreateForm(items.length === 0);
        setListState('ready');
      })
      .catch((reason) => {
        if (request !== listRequestRef.current || !isCurrentContext(workspaceId)) return;
        setListError(getErrorMessage(reason, 'Failed to load credentials'));
        setListState('error');
      });
  }, [workspaceId, isCurrentContext]);

  useEffect(() => {
    setCredentials([]);
    setToken(null);
    setTokenCredentialId(null);
    setActiveCredentialId(null);
    setStep('create');
    setShowCreateForm(true);
    setPendingRotationId(null);
    setIsCreating(false);
    setError(null);
    setScopes(['read', 'write', 'exec']);
    setExpiration('none');
    if (!canManage) return;

    loadCredentials();
    const listRequests = listRequestRef;
    return () => {
      listRequests.current++;
    };
  }, [canManage, loadCredentials, workspaceId]);

  useEffect(() => {
    const workspaceChanged = selectedWorkspaceRef.current !== workspaceId;
    if (workspaceChanged) {
      selectedWorkspaceRef.current = workspaceId;
      selectedRequestIdRef.current = null;
      setSelectedClientId('opencode');
      setInstructionsExpanded(false);
    }

    if (
      selectionRequest?.workspaceId === workspaceId &&
      selectionRequest.requestId !== selectedRequestIdRef.current
    ) {
      selectedRequestIdRef.current = selectionRequest.requestId;
      setSelectedClientId(selectionRequest.clientId);
      setInstructionsExpanded(true);
    }
  }, [selectionRequest, workspaceId]);

  const createCredential = () => {
    setIsCreating(true);
    void runWorkspaceAction(async (requestedWorkspaceId) => {
      const created = await api.createWorkspaceDevelopmentCredential(requestedWorkspaceId, {
        name: name.trim() || 'External agent',
        scopes,
        expires_at: getExpiry(expiration),
      });
      if (isCurrentContext(requestedWorkspaceId)) {
        setCredentials((items) => [...items, created]);
        setToken(created.token);
        setTokenCredentialId(created.id);
        setActiveCredentialId(created.id);
        setStep('connect');
        setShowCreateForm(false);
      }
    }, 'Failed to create credential').finally(() => {
      if (isCurrentContext(workspaceId)) setIsCreating(false);
    });
  };

  const rotateCredential = () => {
    if (!pendingRotationId) return;
    const credentialId = pendingRotationId;
    void runWorkspaceAction(async (requestedWorkspaceId) => {
      const rotated = await api.rotateWorkspaceDevelopmentCredential(
        requestedWorkspaceId,
        credentialId,
      );
      if (isCurrentContext(requestedWorkspaceId)) {
        setCredentials((items) => items.map((item) => (item.id === rotated.id ? rotated : item)));
        setToken(rotated.token);
        setTokenCredentialId(rotated.id);
        setActiveCredentialId(rotated.id);
        setStep('connect');
        setPendingRotationId(null);
      }
    }, 'Failed to rotate credential');
  };

  const revokeCredential = (credentialId: string) => {
    void runWorkspaceAction(async (requestedWorkspaceId) => {
      const revoked = await api.revokeWorkspaceDevelopmentCredential(
        requestedWorkspaceId,
        credentialId,
      );
      if (isCurrentContext(requestedWorkspaceId)) {
        setCredentials((items) => items.map((item) => (item.id === revoked.id ? revoked : item)));
        if (tokenCredentialId === credentialId) {
          setToken(null);
          setTokenCredentialId(null);
        }
        if (activeCredentialId === credentialId) {
          setActiveCredentialId(null);
          setStep('create');
        }
      }
    }, 'Failed to revoke credential');
  };

  const bootstrapManifestUrl = `${window.location.origin}/indexes/userspace/development/workspaces/${workspaceId}/bootstrap`;
  const mcpUrl = `${window.location.origin}/mcp`;
  const operationsUrl = `${window.location.origin}/indexes/userspace/development/workspaces/${workspaceId}/operations`;

  const clientGuideSection = (
    <section
      id={`workspace-agent-client-guide-${workspaceId}`}
      className="coding-agent-setup-guide"
      aria-label="Coding agent connection guide"
      data-userspace-panel="coding-agent-connection-guide"
    >
      <div className="coding-agent-setup-endpoint">
        <div>
          <span className="coding-agent-setup-eyebrow">MCP endpoint</span>
          <code>{mcpUrl}</code>
        </div>
        <InlineCopyButton
          copyText={mcpUrl}
          className="btn btn-secondary btn-sm"
          title="Copy MCP endpoint"
          ariaLabel="Copy MCP endpoint"
          label="Copy endpoint"
        />
      </div>
      <h4>Choose your coding agent</h4>
      <p className="muted">
        Coding agents can connect to Ragtime and access your workspace. OAuth clients sign in
        without a credential; other clients use workspace credentials for authentication.
      </p>
      <div
        className="coding-agent-setup-client-picker"
        role="group"
        aria-label="Coding agent client"
      >
        {CODING_AGENT_CLIENTS.map((client) => (
          <button
            key={client.id}
            type="button"
            className="btn btn-secondary btn-sm coding-agent-client-btn"
            data-client-id={client.id}
            aria-pressed={selectedClientId === client.id && instructionsExpanded}
            aria-expanded={selectedClientId === client.id && instructionsExpanded}
            aria-controls={`workspace-agent-client-guide-content-${workspaceId}`}
            onClick={() => {
              if (selectedClientId === client.id && instructionsExpanded) {
                setInstructionsExpanded(false);
                return;
              }
              setSelectedClientId(client.id);
              setInstructionsExpanded(true);
            }}
          >
            {client.label}
          </button>
        ))}
      </div>
      <div id={`workspace-agent-client-guide-content-${workspaceId}`}>
        {instructionsExpanded && (
          <CodingAgentClientGuide
            clientId={selectedClientId}
            mcpUrl={mcpUrl}
            workspaceId={workspaceId}
          />
        )}
      </div>
    </section>
  );

  return (
    <section
      id={`workspace-connect-agent-${workspaceId}`}
      className="userspace-connect-agent"
      data-userspace-panel="connect-your-agent"
      role="region"
      aria-label="Coding Agent Setup"
    >
      <div
        className="userspace-connect-agent-body"
        data-userspace-panel="connect-your-agent-content"
      >
        {clientGuideSection}
        {!canManage && (
          <p className="muted">
            Only workspace owners and admins can manage development credentials.
          </p>
        )}
        {canManage && (
          <OptionalCredentialManagement
            isOptional={
              selectedClientId === 'claude-desktop' ||
              selectedClientId === 'chatgpt' ||
              selectedClientId === 'grokbot'
            }
          >
            <section
              id={`workspace-agent-credentials-${workspaceId}`}
              className="userspace-connect-agent-section"
              aria-label="Development credentials"
              aria-busy={listState === 'loading'}
            >
              <div className="userspace-connect-agent-section-header">
                <h4 ref={credentialsHeadingRef} tabIndex={-1}>
                  Development credentials
                </h4>
                {!showCreateForm && (
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={loading}
                    onClick={() => {
                      setError(null);
                      setShowCreateForm(true);
                      setActiveCredentialId(null);
                      setStep('create');
                    }}
                  >
                    New credential
                  </button>
                )}
              </div>

              {listState === 'loading' && (
                <p
                  id={`workspace-agent-credentials-status-${workspaceId}`}
                  className="userspace-connect-agent-status"
                  role="status"
                >
                  <MiniLoadingSpinner ariaHidden /> Loading credentials…
                </p>
              )}
              {listState === 'error' && (
                <div
                  id={`workspace-agent-credentials-error-${workspaceId}`}
                  className="error-message"
                  role="alert"
                >
                  Couldn't load credentials. {listError}{' '}
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => {
                      credentialsHeadingRef.current?.focus();
                      loadCredentials();
                    }}
                  >
                    Retry
                  </button>
                </div>
              )}
              {showCreateForm && (
                <div
                  id={`workspace-agent-create-${workspaceId}`}
                  className="userspace-connect-agent-create"
                  data-userspace-step="create"
                  aria-busy={isCreating}
                >
                  <div className="userspace-connect-agent-create-header">
                    <SetupSteps step="create" />
                    {credentials.length > 0 && (
                      <button
                        type="button"
                        className="close-btn"
                        aria-label="Dismiss new agent form"
                        disabled={loading}
                        onClick={() => setShowCreateForm(false)}
                      >
                        <X size={16} />
                      </button>
                    )}
                  </div>
                  <p className="muted">
                    Create a credential for one trusted agent. You will copy its setup instructions
                    next.
                  </p>
                  <label
                    className="userspace-connect-agent-field-label"
                    htmlFor={`workspace-agent-name-${workspaceId}`}
                  >
                    Credential name
                  </label>
                  <div className="userspace-connect-agent-input-row">
                    <input
                      id={`workspace-agent-name-${workspaceId}`}
                      type="text"
                      value={name}
                      disabled={loading || listState === 'loading'}
                      onChange={(event) => setName(event.target.value)}
                    />
                  </div>
                  <div
                    className="userspace-credential-options"
                    data-userspace-panel="credential-options"
                  >
                    <div className="userspace-credential-option-group">
                      <span className="userspace-connect-agent-field-label">Access</span>
                      <div
                        className="userspace-credential-option-buttons"
                        role="group"
                        aria-label="Credential access"
                      >
                        {CREDENTIAL_SCOPE_PRESETS.map((preset) => (
                          <button
                            key={preset.label}
                            type="button"
                            className="btn btn-secondary btn-sm"
                            aria-pressed={scopes.join(',') === preset.scopes.join(',')}
                            disabled={loading || listState === 'loading'}
                            onClick={() => setScopes([...preset.scopes])}
                          >
                            {preset.label}
                          </button>
                        ))}
                      </div>
                    </div>
                    <label
                      className="userspace-connect-agent-field-label"
                      htmlFor={`workspace-agent-expiration-${workspaceId}`}
                    >
                      Expiration
                      <select
                        id={`workspace-agent-expiration-${workspaceId}`}
                        className="userspace-credential-expiration"
                        value={expiration}
                        disabled={loading || listState === 'loading'}
                        onChange={(event) => {
                          if (isCredentialExpirationValue(event.target.value)) {
                            setExpiration(event.target.value);
                          }
                        }}
                      >
                        {CREDENTIAL_EXPIRATIONS.map((option) => (
                          <option key={option.value} value={option.value}>
                            {option.label}
                          </option>
                        ))}
                      </select>
                    </label>
                  </div>
                  <footer className="userspace-connect-agent-footer-actions">
                    <button
                      type="button"
                      className="btn btn-primary"
                      disabled={loading || listState !== 'ready'}
                      aria-describedby={
                        listState !== 'ready'
                          ? `workspace-agent-create-reason-${workspaceId}`
                          : undefined
                      }
                      onClick={createCredential}
                    >
                      {isCreating ? 'Creating credential…' : 'Create credential and continue'}
                    </button>
                  </footer>
                  {listState !== 'ready' && (
                    <p
                      id={`workspace-agent-create-reason-${workspaceId}`}
                      className="userspace-connect-agent-hint"
                    >
                      Load your existing credentials before creating a new one.
                    </p>
                  )}
                </div>
              )}

              {!showCreateForm && credentials.length === 0 && !loading ? (
                <p className="userspace-muted">No development credentials yet.</p>
              ) : !showCreateForm ? (
                <div
                  className="userspace-connect-agent-card-list"
                  data-userspace-list="development-credentials"
                >
                  {credentials.map((credential) => {
                    const status = getCredentialStatus(credential);
                    const isActive = activeCredentialId === credential.id;
                    const hasSecret = tokenCredentialId === credential.id && token;
                    return (
                      <article
                        key={credential.id}
                        id={`workspace-development-credential-${credential.id}`}
                        className={`userspace-connect-agent-card${status === 'Revoked' ? ' is-revoked' : ''}`}
                        data-credential-id={credential.id}
                        aria-label={`${credential.name} credential`}
                      >
                        <div className="userspace-connect-agent-card-header">
                          <div className="userspace-connect-agent-card-copy">
                            <div className="userspace-connect-agent-card-title">
                              <strong>{credential.name}</strong>
                              <span
                                className={`userspace-external-api-status${status === 'Revoked' ? ' is-revoked' : ''}`}
                              >
                                {status}
                              </span>
                            </div>
                            <span className="userspace-connect-agent-card-meta">
                              {getScopeDescription(credential)}
                            </span>
                            <span className="userspace-connect-agent-card-meta">
                              {getExpiryDescription(credential)}
                            </span>
                          </div>
                          {!isActive && status !== 'Revoked' && (
                            <div className="userspace-connect-agent-card-actions">
                              <button
                                type="button"
                                className="btn btn-secondary btn-sm"
                                disabled={loading}
                                onClick={() => {
                                  setShowCreateForm(false);
                                  setActiveCredentialId(credential.id);
                                  setStep('connect');
                                }}
                              >
                                Setup instructions
                              </button>
                              <button
                                type="button"
                                className="btn btn-secondary btn-sm"
                                disabled={loading}
                                onClick={() => setPendingRotationId(credential.id)}
                              >
                                Rotate credential
                              </button>
                              <button
                                type="button"
                                className="btn btn-secondary btn-sm"
                                disabled={loading}
                                onClick={() => revokeCredential(credential.id)}
                              >
                                Revoke credential
                              </button>
                            </div>
                          )}
                          {!isActive && status === 'Revoked' && (
                            <div className="userspace-connect-agent-card-actions">
                              <DeleteConfirmButton
                                disabled={loading}
                                deleting={loading}
                                buttonText="Delete"
                                title="Permanently delete this revoked credential"
                                onDelete={() => {
                                  const credentialId = credential.id;
                                  void runWorkspaceAction(async (requestedWorkspaceId) => {
                                    await api.deleteWorkspaceDevelopmentCredential(
                                      requestedWorkspaceId,
                                      credentialId,
                                    );
                                    if (isCurrentContext(requestedWorkspaceId)) {
                                      setCredentials((items) =>
                                        items.filter((item) => item.id !== credentialId),
                                      );
                                    }
                                  }, 'Failed to delete credential');
                                }}
                              />
                            </div>
                          )}
                        </div>

                        {isActive && status !== 'Revoked' && (
                          <div
                            id={`workspace-agent-setup-${credential.id}`}
                            className="userspace-connect-agent-setup"
                            data-userspace-setup={credential.id}
                          >
                            <SetupSteps step={step} />
                            {step === 'connect' && (
                              <section
                                id={`workspace-setup-instructions-${credential.id}`}
                                data-userspace-panel="setup-instructions"
                              >
                                <h5>Connect agent</h5>
                                {selectedClientId === 'chatgpt' ||
                                selectedClientId === 'grokbot' ? (
                                  <div className="userspace-connect-agent-recovery">
                                    <p>
                                      This scoped workspace credential cannot connect{' '}
                                      {selectedClientId === 'grokbot' ? 'GrokBot' : 'ChatGPT'}. Use
                                      the {selectedClientId === 'grokbot' ? 'GrokBot' : 'ChatGPT'}{' '}
                                      OAuth-route guidance below instead; rotating it will not make
                                      it compatible.
                                    </p>
                                  </div>
                                ) : !hasSecret ? (
                                  <div className="userspace-connect-agent-recovery">
                                    <p>
                                      Your secret is only shown when created or rotated. To recover
                                      setup instructions, rotate this credential or create a new
                                      one.
                                    </p>
                                    <button
                                      type="button"
                                      className="btn btn-secondary btn-sm"
                                      disabled={loading}
                                      aria-label="Rotate credential to recover setup"
                                      onClick={() => setPendingRotationId(credential.id)}
                                    >
                                      Rotate credential
                                    </button>
                                  </div>
                                ) : NATIVE_MANIFEST_CLIENT_IDS.has(selectedClientId) ? (
                                  <>
                                    <p>
                                      Copy these instructions and paste them into a new conversation
                                      with your trusted coding agent. They include this credential
                                      and describe this credential&apos;s authorized scopes.
                                    </p>
                                    <InlineCopyButton
                                      copyText={() =>
                                        buildSetupInstructions(
                                          bootstrapManifestUrl,
                                          workspaceId,
                                          token,
                                          credential.name,
                                          credential.scopes,
                                          selectedClientId,
                                        )
                                      }
                                      className="btn btn-primary btn-sm"
                                      title="Copy setup instructions"
                                      ariaLabel="Copy setup instructions"
                                      label="Copy setup instructions"
                                    />
                                    <details className="userspace-connect-agent-preview">
                                      <summary>Preview setup instructions</summary>
                                      <pre>
                                        {buildSetupInstructions(
                                          bootstrapManifestUrl,
                                          workspaceId,
                                          PREVIEW_TOKEN_PLACEHOLDER,
                                          credential.name,
                                          credential.scopes,
                                          selectedClientId,
                                        )}
                                      </pre>
                                    </details>
                                  </>
                                ) : (
                                  <div className="userspace-connect-agent-manual-ready">
                                    <p>
                                      Follow the selected client guide below. Copy this credential
                                      explicitly from Manual connection details when you are ready
                                      to add it to your private local store.
                                    </p>
                                  </div>
                                )}
                                {selectedClientId === 'claude-desktop' && (
                                  <aside
                                    id={`workspace-agent-claude-sharing-note-${credential.id}`}
                                    className="userspace-connect-agent-recovery"
                                    data-userspace-note="claude-credential-sharing"
                                    role="note"
                                  >
                                    <p>
                                      Claude Desktop request-header authentication is limited to the
                                      organization beta. Members using its connector share this
                                      Ragtime credential; create a dedicated connector credential
                                      only when shared access is intended.
                                    </p>
                                  </aside>
                                )}
                                <details
                                  id={`workspace-agent-manual-details-${credential.id}`}
                                  className="userspace-connect-agent-manual-details"
                                  data-userspace-disclosure="manual-connection-details"
                                >
                                  <summary>Manual connection details</summary>
                                  <p>
                                    Authenticate with{' '}
                                    <code>Authorization: Bearer &lt;credential&gt;</code>.{' '}
                                    <code>/mcp</code> is the default endpoint for coding-agent
                                    workspace credentials; HTTP operations are an advanced
                                    alternative.
                                  </p>
                                  <div className="userspace-connect-agent-endpoint">
                                    <span className="userspace-connect-agent-endpoint-label">
                                      MCP endpoint
                                    </span>
                                    <code>{mcpUrl}</code>
                                    <InlineCopyButton
                                      copyText={mcpUrl}
                                      className="userspace-connect-agent-copy"
                                      title="Copy MCP endpoint"
                                      ariaLabel="Copy MCP endpoint"
                                      iconSize={13}
                                    />
                                  </div>
                                  <div className="userspace-connect-agent-endpoint">
                                    <span className="userspace-connect-agent-endpoint-label">
                                      HTTP operations endpoint
                                    </span>
                                    <code>{operationsUrl}</code>
                                    <InlineCopyButton
                                      copyText={operationsUrl}
                                      className="userspace-connect-agent-copy"
                                      title="Copy HTTP operations endpoint"
                                      ariaLabel="Copy HTTP operations endpoint"
                                      iconSize={13}
                                    />
                                  </div>
                                  {hasSecret && (
                                    <div className="api-key-display userspace-connect-agent-token">
                                      <span className="userspace-connect-agent-endpoint-label">
                                        Development credential
                                      </span>
                                      <code>{token}</code>
                                      <InlineCopyButton
                                        copyText={token}
                                        className="btn btn-secondary btn-sm"
                                        title="Copy development credential"
                                        ariaLabel="Copy development credential"
                                        label="Copy token"
                                      />
                                    </div>
                                  )}
                                </details>
                                <footer
                                  id={`workspace-agent-connect-footer-${credential.id}`}
                                  className="userspace-connect-agent-footer-actions"
                                  data-userspace-footer="connect"
                                >
                                  <button
                                    type="button"
                                    className="btn btn-primary btn-sm"
                                    onClick={() => setStep('start')}
                                  >
                                    Next: Start working
                                  </button>
                                </footer>
                              </section>
                            )}
                            {step === 'start' && (
                              <section
                                id={`workspace-agent-start-${credential.id}`}
                                className="userspace-connect-agent-start"
                                aria-label="Start working"
                                data-userspace-step="start"
                              >
                                <h5>Start working</h5>
                                <p>
                                  Ask your agent to load the workspace context. It may need a
                                  restart or a new session after setup.
                                </p>
                                <p>
                                  <strong>Suggested first request:</strong>
                                </p>
                                <div
                                  id={`workspace-agent-first-request-${credential.id}`}
                                  className="userspace-connect-agent-endpoint userspace-connect-agent-first-request"
                                  data-userspace-action="first-request"
                                >
                                  <code>{buildFirstRequest(workspaceId)}</code>
                                  <InlineCopyButton
                                    copyText={() => buildFirstRequest(workspaceId)}
                                    className="btn btn-secondary btn-sm"
                                    title="Copy suggested first request"
                                    ariaLabel="Copy suggested first request"
                                    label="Copy request"
                                  />
                                </div>
                                <div
                                  id={`workspace-agent-start-footer-${credential.id}`}
                                  className="userspace-connect-agent-footer-actions"
                                  data-userspace-footer="start"
                                >
                                  <button
                                    type="button"
                                    className="btn btn-secondary btn-sm"
                                    onClick={() => setStep('connect')}
                                  >
                                    Back to Connect agent
                                  </button>
                                  <button
                                    type="button"
                                    className="btn btn-primary btn-sm"
                                    onClick={() => setActiveCredentialId(null)}
                                  >
                                    Done
                                  </button>
                                </div>
                              </section>
                            )}
                          </div>
                        )}
                      </article>
                    );
                  })}
                </div>
              ) : null}
            </section>

            {pendingRotationId && (
              <section className="userspace-connect-agent-rotation-warning" role="alert">
                <strong>Rotate this credential?</strong>
                <p>
                  The old token stops working immediately. Update the trusted agent with the new
                  setup instructions.
                </p>
                {selectedClientId === 'claude-desktop' && (
                  <p>
                    Claude Desktop request headers change after rotation. Remove and re-add the
                    connector with the new credential.
                  </p>
                )}
                <p>
                  Rotating this workspace credential does not disconnect OAuth sessions using the
                  same workspace.
                </p>
                <div className="userspace-connect-agent-footer-actions">
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    disabled={loading}
                    onClick={() => setPendingRotationId(null)}
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    disabled={loading}
                    onClick={rotateCredential}
                  >
                    Rotate and continue
                  </button>
                </div>
              </section>
            )}

            {error && (
              <p role="alert" className="error-message">
                {error}
              </p>
            )}
          </OptionalCredentialManagement>
        )}
      </div>
    </section>
  );
}
