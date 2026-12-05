import { useEffect, useRef, useState, type ReactNode } from 'react';
import {
  AlertTriangle,
  CheckCircle,
  Circle,
  Info,
  RefreshCw,
  ShieldCheck,
  XCircle,
} from 'lucide-react';
import type {
  PdmSandboxResponse,
  SolidworksHostStatus,
  SolidworksPdmLinkConfig,
} from '../api/solidworks';
import { usePdmRights } from '../hooks/usePdmRights';
import { usePdmFileAccess } from '../hooks/usePdmFileAccess';
import { usePdmWriteCapability } from '../hooks/usePdmWriteCapability';
import type {
  PdmIndexStatusResponse,
  SolidworksPdmConnectionConfig,
  ToolConfig,
} from '../types/api';
import {
  findMatchingView,
  findLinkedVaultStatus,
  formatLastIndexed,
  isLoginProblem,
  machineStateFromError,
  resolveLinkState,
  resolveMachineState,
  resolveVaultRowPill,
  vaultFolderKey,
} from '../utils/solidworksPdmLink';
import {
  allowChangesBlockReason,
  describeAgentColumn,
  describeFileAccess,
  describeFixGuidance,
  describeReadFailure,
  describeVaultAccess,
  describeWriteCheck,
  IDLE_WRITE_CHECK,
  indexProgress,
  fileAccessDenied,
  isWriteVerified,
  shouldOfferFix,
  type VaultAccessState,
  type WriteCheckState,
} from '../utils/solidworksPdmAccess';
import type { RightsState } from '../utils/solidworksPdmRights';
import {
  SolidWorksApprovedFolders,
  type FolderSuggestionSource,
} from './SolidWorksApprovedFolders';
import { SolidWorksPdmSandboxSetup } from './SolidWorksPdmSandboxSetup';
import { SolidWorksPdmAccessGrant } from './SolidWorksPdmAccessGrant';
import { PdmPillIcon } from './shared/PdmPillIcon';
import { InfoPopover } from './shared/InfoPopover';
import { PdmMessage } from './shared/PdmMessage';

export interface VaultRightsReport {
  state: RightsState;
  loading: boolean;
  error: string | null;
  access: VaultAccessState;
  writeCheck: WriteCheckState;
  linkKey: string;
  toolAvailable: boolean;
}

export interface SolidWorksPdmVaultDetailProps {
  toolId: string | null;
  link: SolidworksPdmLinkConfig;
  pdmTool: ToolConfig | undefined;
  indexStatus: PdmIndexStatusResponse | null;
  statusError: string | null;
  toolsLoading: boolean;
  toolsLoadError: string | null;
  hostStatus: SolidworksHostStatus | null;
  selected: boolean;
  refreshNonce: number;
  singleVault: boolean;
  allowScripts: boolean;
  onGoToAllowScripts?: () => void;
  isNewSolidWorksTool?: boolean;
  disabled?: boolean;
  busy?: boolean;
  sandboxBusy: boolean;
  pendingAction: 'index' | 'enable' | null;
  onUnlink: (pdmToolId: string) => void;
  onToggleWrite: (pdmToolId: string, next: boolean) => void;
  onFoldersChange: (pdmToolId: string, folders: string[]) => void;
  onStartIndex: (tool: ToolConfig) => void;
  onEnableTool: (tool: ToolConfig) => void;
  onSandboxBusyChange: (busy: boolean) => void;
  onSandboxCreated: (pdmToolId: string, result: PdmSandboxResponse) => void;
  onRightsReport: (pdmToolId: string, report: VaultRightsReport) => void;
  headingRef?: (node: HTMLHeadingElement | null) => void;
}

function Check({
  name,
  tone,
  children,
  popover,
  id,
  loading,
}: {
  name: string;
  tone: 'success' | 'warning' | 'muted' | 'info' | 'error';
  children: ReactNode;
  popover?: ReactNode;
  id?: string;
  loading?: boolean;
}) {
  const Icon =
    tone === 'success'
      ? CheckCircle
      : tone === 'warning'
        ? AlertTriangle
        : tone === 'info'
          ? Info
          : tone === 'error'
            ? XCircle
            : Circle;
  return (
    <li id={id} className="sw-check" data-sw-check={name} data-tone={tone}>
      {loading ? (
        <span className="rc-polling-indicator" aria-hidden="true" />
      ) : (
        <Icon size={14} aria-hidden="true" />
      )}
      <span>
        {typeof children === 'string' && popover ? (
          <>
            {children.slice(0, children.lastIndexOf(' ') + 1)}
            <span className="sw-nowrap">
              {children.slice(children.lastIndexOf(' ') + 1)} {popover}
            </span>
          </>
        ) : (
          <>
            {children}
            {popover}
          </>
        )}
      </span>
    </li>
  );
}

export function SolidWorksPdmVaultDetail({
  toolId,
  link,
  pdmTool,
  indexStatus,
  statusError,
  toolsLoading,
  toolsLoadError,
  hostStatus,
  selected,
  refreshNonce,
  singleVault,
  allowScripts,
  onGoToAllowScripts,
  isNewSolidWorksTool,
  disabled,
  busy,
  sandboxBusy,
  pendingAction,
  onUnlink,
  onToggleWrite,
  onFoldersChange,
  onStartIndex,
  onEnableTool,
  onSandboxBusyChange,
  onSandboxCreated,
  onRightsReport,
  headingRef,
}: SolidWorksPdmVaultDetailProps) {
  const id = link.pdm_tool_id;
  const config = pdmTool?.connection_config as SolidworksPdmConnectionConfig | undefined;
  const database = config?.database || '';
  const displayName = database || pdmTool?.name || 'Missing PDM tool';
  const linkState = resolveLinkState({
    loading: toolsLoading,
    loadError: toolsLoadError,
    tools: pdmTool ? [pdmTool] : [],
    linkedToolId: id,
    indexStatus,
  });
  const machineState = resolveMachineState(hostStatus, database, id);
  const view = findMatchingView(hostStatus?.pdm?.views ?? [], database);
  const vaultRoot = view?.root ?? null;
  const rights = usePdmRights({
    toolId,
    pdmToolId: pdmTool ? id : null,
    folders: link.approved_folders,
    allowChanges: link.allow_write,
    enabled: Boolean(pdmTool) && machineState === 'ready',
    manual:
      isLoginProblem(machineState) ||
      ['ready', 'not_checked', 'check_failed', 'vault_mismatch', 'no_views'].includes(machineState),
    priority: selected,
  });
  const success = useRef<{
    hostStatus: SolidworksHostStatus | null;
    ok: boolean;
    loading: boolean;
  }>({
    hostStatus,
    ok: false,
    loading: false,
  });
  if (rights.ok && !rights.loading && (!success.current.ok || success.current.loading)) {
    success.current.hostStatus = hostStatus;
  }
  success.current.ok = rights.ok;
  success.current.loading = rights.loading;
  const hostSupersedesRights =
    rights.ok && hostStatus !== success.current.hostStatus && isLoginProblem(machineState);
  const access: VaultAccessState =
    rights.loading && !rights.ok
      ? 'checking'
      : hostSupersedesRights
        ? machineState
        : rights.ok
          ? 'ready'
          : (machineStateFromError(rights.errorInfo) ?? machineState);
  const write = usePdmWriteCapability({
    toolId,
    pdmToolId: id,
    enabled: access === 'ready' && rights.ok,
    priority: selected,
    rootWriteReady: rights.state.rootWriteReady,
    approvedReady: link.approved_folders.filter(
      (path) => rights.state.folders[vaultFolderKey(path)] === 'write_ready',
    ),
  });
  const fileAccess = usePdmFileAccess({
    toolId,
    pdmToolId: pdmTool ? id : null,
    enabled: Boolean(toolId && pdmTool) && access === 'ready',
  });
  const recheckFileAccess = fileAccess.recheck;
  const refreshState = useRef({ access, machineState, selected, rights, write, fileAccess });
  refreshState.current = { access, machineState, selected, rights, write, fileAccess };
  const lastRefresh = useRef(refreshNonce);
  const pendingFileRefresh = useRef(false);
  useEffect(() => {
    if (lastRefresh.current === refreshNonce) return;
    lastRefresh.current = refreshNonce;
    const current = refreshState.current;
    if (
      isLoginProblem(current.machineState) ||
      !['ready', 'not_checked', 'check_failed'].includes(current.access)
    )
      return;
    const run = () => {
      current.rights.recheck();
      current.write.recheck();
      if (current.access === 'ready') current.fileAccess.recheck();
      else pendingFileRefresh.current = true;
    };
    if (current.selected) run();
    else {
      const timer = setTimeout(run, 0);
      return () => clearTimeout(timer);
    }
  }, [refreshNonce]);
  useEffect(() => {
    if (access === 'ready' && pendingFileRefresh.current) {
      pendingFileRefresh.current = false;
      recheckFileAccess();
    }
  }, [access, recheckFileAccess]);
  const report = JSON.stringify({
    state: rights.state,
    loading: rights.loading,
    error: rights.error,
    access: rights.error && access === 'ready' ? 'check_failed' : access,
    writeCheck: rights.error && access === 'ready' ? IDLE_WRITE_CHECK : write,
    linkKey: JSON.stringify([link.allow_write, link.approved_folders]),
    toolAvailable: Boolean(pdmTool),
  });
  const lastReport = useRef<string | null>(null);
  const reportCallback = useRef(onRightsReport);
  reportCallback.current = onRightsReport;
  useEffect(() => {
    const key = `${id}\n${report}`;
    if (lastReport.current === key) return;
    lastReport.current = key;
    reportCallback.current(id, JSON.parse(report) as VaultRightsReport);
  }, [id, report]);

  const [confirming, setConfirming] = useState(false);
  const [grantOpen, setGrantOpen] = useState(false);
  const fixRef = useRef<HTMLButtonElement>(null);
  const recheckRef = useRef<HTMLButtonElement>(null);
  const loginHeadingRef = useRef<HTMLHeadingElement>(null);
  const returnFixFocus = useRef(false);
  useEffect(() => {
    if (!grantOpen && returnFixFocus.current) {
      returnFixFocus.current = false;
      const target = [fixRef.current, recheckRef.current].find(
        (button) => button && !button.disabled,
      );
      (target ?? loginHeadingRef.current)?.focus();
    }
  }, [grantOpen]);
  const unlinkRef = useRef<HTMLButtonElement>(null);
  const returnFocus = useRef(false);
  useEffect(() => {
    if (!confirming && returnFocus.current) {
      returnFocus.current = false;
      unlinkRef.current?.focus();
    }
  }, [confirming]);
  const cancelUnlink = () => {
    returnFocus.current = true;
    setConfirming(false);
  };
  const locked = Boolean(disabled || busy || sandboxBusy || pendingAction !== null);
  const user = rights.user ?? rights.state.user ?? view?.user ?? null;
  const accessCopy = describeVaultAccess(toolId ? access : 'unknown', {
    vault: displayName,
    root: vaultRoot,
    account: hostStatus?.account?.name ?? null,
    pdmUser: user,
    backoff: findLinkedVaultStatus(hostStatus, id)?.backoff,
  });
  const agentCopy = describeAgentColumn(machineState, {
    vault: displayName,
    database,
    clientVersion: hostStatus?.pdm?.client_version ?? null,
  });
  const writeCopy = describeWriteCheck(write, user);
  const readable = rights.state.root !== 'no_read';
  const readCopy = describeReadFailure(user);
  const fileCopy = describeFileAccess(fileAccess.state, user);
  const lastDenied = useRef(false);
  if (fileAccess.state.status !== 'checking')
    lastDenied.current = fileAccessDenied(fileAccess.state);
  const denied = lastDenied.current;
  const writeNone = link.allow_write && write.status === 'none';
  const offerFix = shouldOfferFix({
    saved: Boolean(toolId),
    access,
    unreadable: !readable,
    denied,
    writeNone,
  });
  const fixGuidance = describeFixGuidance({
    unreadable: !readable,
    denied,
    writeNone,
    pdmUser: user,
  });
  const checksRunning =
    rights.loading || write.status === 'checking' || fileAccess.state.status === 'checking';
  const recheckAll = () => {
    rights.recheck();
    write.recheck();
    fileAccess.recheck();
  };
  const blockReason = allowChangesBlockReason({
    saved: Boolean(toolId),
    allowWrite: link.allow_write,
    access,
    write,
    pdmUser: user,
    readable,
  });
  const missingWrite = Object.values(rights.state.folders).filter(
    (item) => item === 'missing_write' || item === 'not_found',
  ).length;
  const pill = resolveVaultRowPill({
    linkState,
    indexStatus,
    machineState: access === 'checking' ? 'unknown' : access,
    rights: rights.state,
    rightsLoading: rights.loading || access === 'checking',
    writeCheck: write,
    rightsError: rights.error,
    allowChanges: link.allow_write,
    approvedFolders: link.approved_folders,
  });
  const folderSuggestions: FolderSuggestionSource =
    access === 'ready' && toolId && !toolsLoading
      ? { toolId, pdmToolId: id }
      : {
          unavailableReason: !toolId
            ? 'Save the connection first to browse the vault. You can still type a path.'
            : toolsLoading
              ? 'Wait for the search index tool to load. You can still type a path.'
              : 'Folder suggestions need the vault login. You can still type a path.',
        };
  const job = indexStatus?.current_job;
  const indexLabel = statusError
    ? 'Index status unavailable'
    : linkState === 'linked_disabled'
      ? 'PDM tool disabled'
      : linkState === 'index_failed'
        ? indexStatus && indexStatus.document_count > 0
          ? 'Index outdated'
          : 'Index failed'
        : linkState === 'never_indexed'
          ? 'Not indexed'
          : linkState === 'index_empty'
            ? 'Index empty'
            : linkState === 'indexing'
              ? 'Indexing'
              : linkState === 'linked_ready'
                ? `${indexStatus?.document_count.toLocaleString()} documents indexed`
                : 'Index status not checked';

  return (
    <div
      id={`solidworks-pdm-vault-detail-${id}`}
      data-sw-vault-detail={id}
      hidden={!selected}
      className="sw-vault-detail"
      role={singleVault ? 'group' : 'tabpanel'}
      aria-labelledby={
        singleVault ? `solidworks-pdm-vault-title-${id}` : `solidworks-pdm-vault-tab-${id}`
      }
    >
      <header
        className="sw-panel-header"
        onKeyDown={(event) => {
          if (confirming && event.key === 'Escape') {
            event.stopPropagation();
            cancelUnlink();
          }
        }}
      >
        <h4 id={`solidworks-pdm-vault-title-${id}`} tabIndex={-1} ref={headingRef}>
          {displayName}
        </h4>
        {pdmTool && database && pdmTool.name !== database && pdmTool.name !== `PDM ${database}` && (
          <span className="sw-muted">via {pdmTool.name}</span>
        )}
        <span className="sw-pill" data-sw-pill="state" data-tone={pill.tone}>
          <PdmPillIcon tone={pill.tone} spinner={pill.spinner} size={12} />
          {pill.label}
        </span>
        <span
          className="sw-pill"
          data-sw-pill="changes"
          data-tone={link.allow_write ? 'warning' : 'muted'}
        >
          {link.allow_write ? (
            <AlertTriangle size={12} aria-hidden="true" />
          ) : (
            <Circle size={12} aria-hidden="true" />
          )}
          {link.allow_write ? 'Changes on' : 'Changes off'}
        </span>
        <div className="sw-detail-actions">
          {confirming ? (
            <div
              role="group"
              aria-labelledby={`solidworks-pdm-unlink-question-${id}`}
              className="sw-unlink-confirm"
            >
              <span id={`solidworks-pdm-unlink-question-${id}`} className="sw-message">
                Unlink {displayName}? Its approved folders are cleared.
              </span>
              <button
                id={`solidworks-pdm-unlink-confirm-${id}`}
                type="button"
                className="btn btn-sm btn-danger"
                disabled={locked}
                onClick={() => onUnlink(id)}
              >
                Unlink
              </button>
              <button
                id={`solidworks-pdm-unlink-cancel-${id}`}
                type="button"
                className="btn btn-secondary btn-sm"
                autoFocus
                onClick={cancelUnlink}
              >
                Keep
              </button>
            </div>
          ) : (
            <>
              {pdmTool && (
                <a
                  id={`solidworks-pdm-open-tools-${id}`}
                  className="sw-inline-link"
                  href="?view=tools#tools-connections"
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  Open in Tools
                </a>
              )}
              <button
                id={`solidworks-pdm-unlink-${id}`}
                ref={unlinkRef}
                type="button"
                className="btn btn-secondary btn-sm"
                aria-label={`Unlink ${displayName}`}
                disabled={locked}
                onClick={() =>
                  link.allow_write || link.approved_folders.length
                    ? setConfirming(true)
                    : onUnlink(id)
                }
              >
                Unlink
              </button>
            </>
          )}
        </div>
      </header>
      {linkState === 'linked_missing' ? (
        <PdmMessage tone="error">
          The linked PDM tool no longer exists. Vault access and changes are off.
        </PdmMessage>
      ) : (
        pdmTool && (
          <>
            <div id={`solidworks-pdm-vault-columns-${id}`} className="sw-vault-grid">
              <div id={`solidworks-pdm-index-box-${id}`} className="sw-box" data-sw-box="index">
                <div className="sw-box-head">
                  <h5 className="sw-box-title">Search index</h5>
                  <span className="sw-pill" data-sw-pill="sql-readonly">
                    <Info size={12} aria-hidden="true" />
                    Read-only SQL
                  </span>
                  <InfoPopover
                    id={`solidworks-pdm-index-box-help-${id}`}
                    label="About the search index"
                  >
                    Ragtime reads vault metadata through this PDM tool's read-only SQL login to
                    build the search index. The login is never used to open or change vault files.
                  </InfoPopover>
                </div>
                {linkState !== 'indexing' && (
                  <ul className="sw-checks">
                    <Check
                      name="index"
                      tone={
                        linkState === 'index_failed' && !indexStatus?.document_count
                          ? 'error'
                          : linkState === 'linked_ready' && !statusError
                            ? 'success'
                            : linkState === 'loading'
                              ? 'muted'
                              : 'warning'
                      }
                      popover={
                        (statusError ||
                          linkState === 'index_failed' ||
                          linkState === 'index_empty') && (
                          <InfoPopover
                            id={`solidworks-pdm-index-state-help-${id}`}
                            label="About index status"
                          >
                            {statusError ||
                              (linkState === 'index_empty'
                                ? 'Check the database name and file extension filter in the PDM tool.'
                                : job?.error_message || 'No error details were recorded.')}
                          </InfoPopover>
                        )
                      }
                    >
                      {indexLabel}
                    </Check>
                  </ul>
                )}
                {linkState === 'indexing' &&
                  job &&
                  (() => {
                    const progress = indexProgress(job);
                    const text = progress.counting
                      ? 'Counting documents…'
                      : `${progress.done.toLocaleString()} of ${progress.total.toLocaleString()} documents`;
                    return (
                      <div
                        id={`solidworks-pdm-index-progress-${id}`}
                        className="progress-container sw-index-progress"
                      >
                        <div className="sw-index-progress-head">
                          <span>Indexing</span>
                          {!progress.counting && (
                            <span className="sw-muted">{progress.percent}%</span>
                          )}
                        </div>
                        <div
                          className="progress-bar"
                          role="progressbar"
                          aria-label={`Indexing ${displayName}`}
                          aria-valuemin={0}
                          aria-valuemax={progress.counting ? undefined : progress.total}
                          aria-valuenow={progress.counting ? undefined : progress.done}
                          aria-valuetext={text}
                        >
                          <div
                            className="progress-fill"
                            style={{ width: `${progress.counting ? 30 : progress.percent}%` }}
                          />
                        </div>
                        <div className="progress-details">
                          <span>{text}</span>
                          {progress.unchanged > 0 && (
                            <span>{progress.unchanged.toLocaleString()} unchanged</span>
                          )}
                        </div>
                      </div>
                    );
                  })()}
                <dl className="sw-facts">
                  <div>
                    <dt>SQL user</dt>
                    <dd>{config?.user || 'Unknown'}</dd>
                  </div>
                  <div>
                    <dt>Last indexed</dt>
                    <dd>{formatLastIndexed(indexStatus)}</dd>
                  </div>
                </dl>
                <div className="sw-actions">
                  {['never_indexed', 'index_empty', 'index_failed'].includes(linkState) && (
                    <button
                      id={`solidworks-pdm-index-start-${id}`}
                      type="button"
                      className="btn btn-sm"
                      disabled={locked}
                      onClick={() => onStartIndex(pdmTool)}
                    >
                      {pendingAction === 'index'
                        ? 'Starting…'
                        : linkState === 'index_failed'
                          ? 'Try again'
                          : 'Index now'}
                    </button>
                  )}
                  {linkState === 'linked_disabled' && (
                    <button
                      id={`solidworks-pdm-enable-tool-${id}`}
                      type="button"
                      className="btn btn-sm"
                      disabled={locked}
                      onClick={() => onEnableTool(pdmTool)}
                    >
                      Enable “{pdmTool.name}”
                    </button>
                  )}
                </div>
              </div>
              <div id={`solidworks-pdm-agent-box-${id}`} className="sw-box" data-sw-box="agent">
                <div className="sw-box-head">
                  <h5 className="sw-box-title">Agent computer</h5>
                  <span className="sw-pill">
                    <Info size={12} aria-hidden="true" /> Windows account
                  </span>
                  <InfoPopover
                    id={`solidworks-pdm-agent-help-${id}`}
                    label="About the agent computer"
                  >
                    The SolidWorks agent uses its Windows account to access the PDM client and vault
                    view.
                  </InfoPopover>
                </div>
                <ul className="sw-checks">
                  <Check
                    name="client"
                    tone={agentCopy.client.tone}
                    popover={
                      agentCopy.client.popover && (
                        <InfoPopover
                          id={`solidworks-pdm-client-help-${id}`}
                          label="About the PDM client"
                        >
                          {agentCopy.client.popover}
                        </InfoPopover>
                      )
                    }
                  >
                    {agentCopy.client.text}
                  </Check>
                  <Check
                    name="view"
                    tone={agentCopy.view.tone}
                    popover={
                      agentCopy.view.popover && (
                        <InfoPopover
                          id={`solidworks-pdm-view-help-${id}`}
                          label="About the vault view"
                        >
                          {agentCopy.view.popover}
                        </InfoPopover>
                      )
                    }
                  >
                    {agentCopy.view.text}
                  </Check>
                </ul>
                {agentCopy.view.guidance && (
                  <p id={`solidworks-pdm-view-guide-${id}`} className="sw-access-guide">
                    {agentCopy.view.guidance}
                  </p>
                )}
                <dl className="sw-facts">
                  <div>
                    <dt>Runs as</dt>
                    <dd data-sw-fact="windows-account">{hostStatus?.account?.name || 'Unknown'}</dd>
                  </div>
                  <div>
                    <dt>Vault view root</dt>
                    <dd data-sw-fact="view-root">
                      {vaultRoot ? (
                        <code>{vaultRoot}</code>
                      ) : ['vault_mismatch', 'no_views'].includes(machineState) ? (
                        'None'
                      ) : (
                        'Unknown'
                      )}
                    </dd>
                  </div>
                </dl>
              </div>
              <div id={`solidworks-pdm-login-box-${id}`} className="sw-box" data-sw-box="login">
                <div className="sw-box-head">
                  <h5 ref={loginHeadingRef} tabIndex={-1} className="sw-box-title">
                    Vault login
                  </h5>
                  <span className="sw-pill">
                    <Info size={12} aria-hidden="true" /> PDM user
                  </span>
                  <InfoPopover
                    id={`solidworks-pdm-access-box-help-${id}`}
                    label="About the vault login"
                  >
                    The agent logs in to PDM automatically as the Windows account it runs as. Until
                    that account has logged in to the vault view once, or has automatic login set
                    up, PDM may refuse the login or show a login prompt on the agent computer's
                    screen. While that prompt is open, PDM calls for every vault wait.
                  </InfoPopover>
                </div>
                <ul className="sw-checks" aria-live="polite">
                  <Check
                    name="login"
                    tone={accessCopy.tone}
                    loading={access === 'checking'}
                    popover={
                      accessCopy.popover && (
                        <InfoPopover
                          id={`solidworks-pdm-login-help-${id}`}
                          label="About vault login"
                        >
                          {accessCopy.popover}
                        </InfoPopover>
                      )
                    }
                  >
                    {accessCopy.text}
                  </Check>
                  {access === 'ready' && !readable && (
                    <Check name="vault-rights" tone={readCopy.tone}>
                      {readCopy.text}
                    </Check>
                  )}
                  {access === 'ready' && readable && writeCopy.text && (
                    <Check
                      id={`solidworks-pdm-write-check-${id}`}
                      name="write"
                      tone={writeCopy.tone}
                      loading={write.status === 'checking'}
                      popover={
                        writeCopy.popover && (
                          <InfoPopover
                            id={`solidworks-pdm-write-help-${id}`}
                            label="About write access"
                          >
                            {writeCopy.popover}
                          </InfoPopover>
                        )
                      }
                    >
                      {writeCopy.text}
                    </Check>
                  )}
                  {access === 'ready' && fileCopy.text && (
                    <Check
                      id={`solidworks-pdm-file-access-${id}`}
                      name="file-access"
                      tone={fileCopy.tone}
                      loading={fileAccess.state.status === 'checking'}
                      popover={
                        fileCopy.popover && (
                          <InfoPopover
                            id={`solidworks-pdm-file-access-help-${id}`}
                            label="About file access"
                          >
                            {fileCopy.popover}
                          </InfoPopover>
                        )
                      }
                    >
                      {fileCopy.text}
                    </Check>
                  )}
                </ul>
                {accessCopy.guidance && (
                  <p
                    id={`solidworks-pdm-access-guide-${id}`}
                    data-sw-access-state={access}
                    className="sw-access-guide"
                  >
                    {accessCopy.guidance}
                  </p>
                )}
                {offerFix && fixGuidance && (
                  <p id={`solidworks-pdm-fix-guide-${id}`} className="sw-access-guide">
                    {fixGuidance}
                  </p>
                )}
                {!offerFix && access === 'ready' && readable && writeCopy.guidance && (
                  <p id={`solidworks-pdm-write-guide-${id}`} className="sw-access-guide">
                    {writeCopy.guidance}
                  </p>
                )}
                {!offerFix && access === 'ready' && !readable && (
                  <p id={`solidworks-pdm-read-guide-${id}`} className="sw-access-guide">
                    {readCopy.guidance}
                  </p>
                )}
                {accessCopy.recheck !== 'hidden' && (
                  <div className="sw-actions">
                    <button
                      id={`solidworks-pdm-rights-recheck-${id}`}
                      ref={recheckRef}
                      type="button"
                      className="btn btn-secondary btn-sm"
                      disabled={locked}
                      aria-disabled={
                        checksRunning || accessCopy.recheck === 'disabled' ? 'true' : undefined
                      }
                      aria-describedby={
                        [
                          accessCopy.guidance && `solidworks-pdm-access-guide-${id}`,
                          agentCopy.view.guidance && `solidworks-pdm-view-guide-${id}`,
                          offerFix && `solidworks-pdm-fix-guide-${id}`,
                          !offerFix &&
                            access === 'ready' &&
                            readable &&
                            writeCopy.guidance &&
                            `solidworks-pdm-write-guide-${id}`,
                          !offerFix &&
                            access === 'ready' &&
                            !readable &&
                            `solidworks-pdm-read-guide-${id}`,
                        ]
                          .filter(Boolean)
                          .join(' ') || undefined
                      }
                      onClick={() => {
                        if (checksRunning || accessCopy.recheck === 'disabled') return;
                        recheckAll();
                      }}
                    >
                      <RefreshCw size={14} aria-hidden="true" /> Check again
                    </button>
                    {offerFix && (
                      <button
                        id={`solidworks-pdm-fix-access-${id}`}
                        ref={fixRef}
                        type="button"
                        className="btn btn-secondary btn-sm"
                        disabled={locked}
                        aria-haspopup="dialog"
                        aria-disabled={checksRunning ? 'true' : undefined}
                        aria-describedby={`solidworks-pdm-fix-guide-${id}`}
                        onClick={() => {
                          if (!checksRunning) setGrantOpen(true);
                        }}
                      >
                        <ShieldCheck size={14} aria-hidden="true" /> Fix access…
                      </button>
                    )}
                  </div>
                )}
                {grantOpen && toolId && (
                  <SolidWorksPdmAccessGrant
                    toolId={toolId}
                    pdmToolId={id}
                    vault={displayName}
                    pdmUser={user || 'the PDM user'}
                    windowsAccount={hostStatus?.account?.name ?? null}
                    hostKeyPinned={fileAccess.state.result?.host_key_pinned ?? null}
                    changesOn={link.allow_write && link.approved_folders.length > 0}
                    hostVersion={hostStatus?.host_version ?? null}
                    onClose={(applied) => {
                      returnFixFocus.current = true;
                      setGrantOpen(false);
                      if (applied) recheckAll();
                    }}
                  />
                )}
              </div>
            </div>
            <fieldset
              id={`solidworks-pdm-changes-${id}`}
              className="sw-pdm-controls"
              data-sw-pdm-changes="true"
              disabled={disabled || busy}
            >
              <legend className="sw-visually-hidden">Vault changes</legend>
              <div className="sw-switch-row">
                <label>
                  <input
                    id={`solidworks-allow-changes-${id}`}
                    className="sw-switch"
                    type="checkbox"
                    role="switch"
                    checked={link.allow_write}
                    aria-label={`Allow changes in ${displayName}`}
                    aria-disabled={blockReason ? 'true' : undefined}
                    aria-describedby={
                      blockReason ? `solidworks-allow-changes-reason-${id}` : undefined
                    }
                    onChange={(event) => {
                      if (!event.target.checked || !blockReason)
                        onToggleWrite(id, event.target.checked);
                    }}
                  />{' '}
                  Allow changes
                </label>
                <InfoPopover id={`solidworks-allow-changes-help-${id}`} label="About vault changes">
                  When on, the AI can add files, check out and check in only in approved folders.
                  When off, it can search, get latest and open files, but cannot change them.
                </InfoPopover>
                {blockReason ? (
                  <p id={`solidworks-allow-changes-reason-${id}`} className="sw-switch-summary">
                    {blockReason}
                  </p>
                ) : (
                  <span className="sw-switch-summary">
                    {link.allow_write
                      ? 'Approved folders only'
                      : 'Search, get latest and open only'}
                  </span>
                )}
              </div>
              {link.allow_write && (
                <div className="sw-subsection" id={`solidworks-pdm-changes-detail-${id}`}>
                  <div>
                    Changes appear in PDM as{' '}
                    <span className="sw-nowrap">
                      {user || 'the PDM user'}{' '}
                      <InfoPopover
                        id={`solidworks-pdm-identity-help-${id}`}
                        label="About the PDM user"
                      >
                        Changes use the PDM user logged in to the vault view. A file's workflow
                        state can still refuse check-out or check-in even when the folder allows it.
                      </InfoPopover>
                    </span>
                  </div>
                  {link.approved_folders.length === 0 && (
                    <PdmMessage tone="warning">
                      Changes are on but no folders are approved. Changes will be refused.
                    </PdmMessage>
                  )}
                  {missingWrite > 0 && (
                    <div
                      id={`solidworks-pdm-rights-missing-write-${id}`}
                      className="sw-message"
                      data-tone="warning"
                    >
                      <AlertTriangle className="sw-message-icon" size={14} aria-hidden="true" />
                      <span>
                        {missingWrite} approved {missingWrite === 1 ? 'folder' : 'folders'} can't be
                        changed by{' '}
                        <span className="sw-nowrap">
                          {user || 'the PDM user'}.{' '}
                          <InfoPopover
                            id={`solidworks-pdm-rights-caveat-help-${id}`}
                            label="About PDM rights"
                          >
                            Grant add and check-out rights in the PDM Administration tool or remove
                            the affected folders. A file's workflow state can still refuse check-out
                            or check-in even when the folder allows it.
                          </InfoPopover>
                        </span>
                      </span>
                    </div>
                  )}
                  <SolidWorksApprovedFolders
                    idScope={id}
                    folders={link.approved_folders}
                    onChange={(next) => onFoldersChange(id, next)}
                    vaultRoot={vaultRoot}
                    disabled={disabled || busy || sandboxBusy}
                    rights={rights.state.folders}
                    suggestions={folderSuggestions}
                  />
                </div>
              )}
              {link.allow_write &&
                link.approved_folders.length > 0 &&
                isWriteVerified(access, write, readable) &&
                toolId &&
                database &&
                pdmTool.enabled && (
                  <SolidWorksPdmSandboxSetup
                    idScope={id}
                    target={{ toolId, pdmToolId: id, vaultName: database }}
                    parents={link.approved_folders.map((path) => ({
                      path,
                      canAddFolders: rights.state.addFolders[vaultFolderKey(path)] ?? null,
                    }))}
                    allowScripts={allowScripts}
                    onGoToAllowScripts={onGoToAllowScripts}
                    isNewSolidWorksTool={isNewSolidWorksTool}
                    disabled={locked}
                    onBusyChange={onSandboxBusyChange}
                    onCreated={(result) => onSandboxCreated(id, result)}
                  />
                )}
            </fieldset>
          </>
        )
      )}
    </div>
  );
}
