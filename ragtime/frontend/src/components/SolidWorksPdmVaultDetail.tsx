import { useEffect, useRef, useState, type ReactNode } from 'react';
import { AlertTriangle, CheckCircle, Circle, Info, XCircle } from 'lucide-react';
import type {
  PdmSandboxResponse,
  SolidworksHostStatus,
  SolidworksPdmLinkConfig,
} from '../api/solidworks';
import { usePdmRights } from '../hooks/usePdmRights';
import type {
  PdmIndexStatusResponse,
  SolidworksPdmConnectionConfig,
  ToolConfig,
} from '../types/api';
import {
  findMatchingView,
  resolveLinkState,
  resolveMachineState,
  resolveVaultRowPill,
} from '../utils/solidworksPdmLink';
import type { RightsState } from '../utils/solidworksPdmRights';
import {
  SolidWorksApprovedFolders,
  type FolderSuggestionSource,
} from './SolidWorksApprovedFolders';
import { SolidWorksPdmSandboxSetup, type SandboxTarget } from './SolidWorksPdmSandboxSetup';
import { InfoPopover } from './shared/InfoPopover';
import { PdmMessage } from './shared/PdmMessage';

export interface VaultRightsReport {
  state: RightsState;
  loading: boolean;
  error: string | null;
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
  singleVault: boolean;
  allowScripts: boolean;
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
}: {
  name: string;
  tone: 'success' | 'warning' | 'muted' | 'info';
  children: ReactNode;
  popover?: ReactNode;
}) {
  const Icon =
    tone === 'success'
      ? CheckCircle
      : tone === 'warning'
        ? AlertTriangle
        : tone === 'info'
          ? Info
          : Circle;
  return (
    <li className="sw-check" data-sw-check={name} data-tone={tone}>
      <Icon size={14} aria-hidden="true" />
      <span>{children}</span>
      {popover}
    </li>
  );
}

function formatLastIndexed(status: PdmIndexStatusResponse | null): string {
  if (!status) return 'Unknown';
  return status.last_indexed ? new Date(status.last_indexed).toLocaleString() : 'Never';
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
  singleVault,
  allowScripts,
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
  const machineState = resolveMachineState(hostStatus, database);
  const view = findMatchingView(hostStatus?.pdm?.views ?? [], database);
  const vaultRoot = view?.root ?? null;
  const rights = usePdmRights({
    toolId,
    pdmToolId: pdmTool ? id : null,
    folders: link.approved_folders,
    allowChanges: link.allow_write,
    enabled: Boolean(pdmTool) && machineState === 'ready',
    priority: selected,
  });
  const report = JSON.stringify({
    state: rights.state,
    loading: rights.loading,
    error: rights.error,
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
  const user = rights.state.user || view?.user || null;
  const missingWrite = Object.values(rights.state.folders).filter(
    (item) => item === 'missing_write' || item === 'not_found',
  ).length;
  const pill = resolveVaultRowPill({
    linkState,
    indexStatus,
    machineState,
    rights: rights.state,
    rightsLoading: rights.loading,
    rightsError: rights.error,
    allowChanges: link.allow_write,
    approvedFolders: link.approved_folders,
  });
  const PillIcon =
    pill.tone === 'success'
      ? CheckCircle
      : pill.tone === 'warning'
        ? AlertTriangle
        : pill.tone === 'info'
          ? Info
          : pill.tone === 'danger'
            ? XCircle
            : Circle;
  const browseReason = !toolId
    ? 'Save the connection first to browse the vault.'
    : !pdmTool || toolsLoading || !database
      ? 'Wait for the search index tool to load.'
      : machineState !== 'ready'
        ? 'Start the SolidWorks agent and log in to the vault view.'
        : null;
  const sandboxBlock = browseReason || (!pdmTool?.enabled ? 'Enable the PDM tool first.' : null);
  const folderSuggestions: FolderSuggestionSource =
    !browseReason && toolId
      ? { toolId, pdmToolId: id }
      : {
          unavailableReason: `${browseReason ?? 'Folder suggestions are unavailable.'} You can type a path and press Enter.`,
        };
  const sandboxTarget: SandboxTarget | null =
    !sandboxBlock && toolId && database ? { toolId, pdmToolId: id, vaultName: database } : null;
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
  const rootLabel =
    machineState !== 'ready'
      ? 'Not checked'
      : rights.loading
        ? 'Checking…'
        : rights.error || rights.state.root === 'not_checked'
          ? 'Not checked'
          : rights.state.root === 'ok'
            ? 'Can read the vault'
            : 'Cannot read the vault';

  return (
    <div
      id={`solidworks-pdm-vault-detail-${id}`}
      data-sw-vault-detail={id}
      hidden={!selected}
      role="group"
      aria-labelledby={`solidworks-pdm-vault-title-${id}`}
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
        {singleVault && (
          <>
            <span className="sw-pill" data-sw-pill="state" data-tone={pill.tone}>
              {pill.spinner ? (
                <span className="rc-polling-indicator" aria-hidden="true" />
              ) : (
                <PillIcon size={12} aria-hidden="true" />
              )}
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
          </>
        )}
        <div className="sw-detail-actions">
          {confirming ? (
            <>
              <span className="sw-message">
                Unlink {displayName}? Its approved folders are cleared.
              </span>
              <button
                id={`solidworks-pdm-unlink-confirm-${id}`}
                type="button"
                className="btn btn-sm"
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
            </>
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
              <div className="sw-box" data-sw-box="index">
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
                <ul className="sw-checks">
                  <Check
                    name="index"
                    tone={
                      linkState === 'linked_ready' && !statusError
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
                    {linkState === 'indexing' && job && (
                      <>
                        <progress
                          id={`solidworks-pdm-index-progress-${id}`}
                          className="sw-progress"
                          aria-label={`Indexing ${displayName}`}
                          max={job.total_documents > 0 ? job.total_documents : undefined}
                          value={job.total_documents > 0 ? job.processed_documents : undefined}
                        />{' '}
                        <span>
                          {job.processed_documents.toLocaleString()}
                          {job.total_documents > 0
                            ? ` of ${job.total_documents.toLocaleString()}`
                            : ''}{' '}
                          documents
                        </span>
                      </>
                    )}
                  </Check>
                </ul>
                <dl className="sw-facts">
                  <dt>SQL user</dt>
                  <dd>{config?.user || 'Unknown'}</dd>
                  <dt>Last indexed</dt>
                  <dd>{formatLastIndexed(indexStatus)}</dd>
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
              <div className="sw-box" data-sw-box="machine">
                <div className="sw-box-head">
                  <h5 className="sw-box-title">Vault files</h5>
                  <span className="sw-pill" data-sw-pill="windows-login">
                    <Info size={12} aria-hidden="true" />
                    Windows PDM login
                  </span>
                  <InfoPopover
                    id={`solidworks-pdm-access-box-help-${id}`}
                    label="About vault files"
                  >
                    The SolidWorks agent gets latest, checks out and checks in files through the PDM
                    client. It uses the Windows account that logs in to the vault view automatically
                    (LoginAuto). This is separate from the SQL login.
                  </InfoPopover>
                </div>
                <ul className="sw-checks">
                  <Check
                    name="client"
                    tone={
                      machineState === 'unknown'
                        ? 'muted'
                        : machineState === 'client_missing'
                          ? 'warning'
                          : 'success'
                    }
                  >
                    {machineState === 'unknown'
                      ? 'PDM client not checked'
                      : machineState === 'client_missing'
                        ? 'PDM client not installed'
                        : `PDM client ${hostStatus?.pdm?.client_version || 'installed'}`}
                  </Check>
                  <Check
                    name="view"
                    tone={
                      machineState === 'unknown' || machineState === 'client_missing'
                        ? 'muted'
                        : machineState === 'no_views' || machineState === 'vault_mismatch'
                          ? 'warning'
                          : 'success'
                    }
                    popover={
                      (machineState === 'no_views' || machineState === 'vault_mismatch') && (
                        <InfoPopover
                          id={`solidworks-pdm-view-help-${id}`}
                          label="About the vault view"
                        >
                          Create a vault view for {database} with the PDM View Setup wizard, then
                          check the SolidWorks agent again.
                        </InfoPopover>
                      )
                    }
                  >
                    {machineState === 'no_views'
                      ? 'No vault view'
                      : machineState === 'vault_mismatch'
                        ? `No view for ${database}`
                        : view
                          ? `Vault view ${view.vault}`
                          : 'Vault view not checked'}
                  </Check>
                  <Check
                    name="user"
                    tone={
                      machineState === 'ready'
                        ? 'success'
                        : machineState === 'logged_out'
                          ? 'warning'
                          : 'muted'
                    }
                    popover={
                      machineState === 'logged_out' && (
                        <InfoPopover
                          id={`solidworks-pdm-login-help-${id}`}
                          label="About vault login"
                        >
                          Log in to the vault view in the PDM client, then check the SolidWorks
                          agent again.
                        </InfoPopover>
                      )
                    }
                  >
                    {machineState === 'ready'
                      ? user
                        ? `Logged in as ${user}`
                        : 'Logged in, user unknown'
                      : machineState === 'logged_out'
                        ? 'Vault view not logged in'
                        : 'Logged-in user not checked'}
                  </Check>
                  <Check
                    name="vault-rights"
                    tone={
                      rootLabel === 'Can read the vault'
                        ? 'success'
                        : rootLabel === 'Cannot read the vault'
                          ? 'warning'
                          : 'muted'
                    }
                  >
                    {rootLabel}
                  </Check>
                  {!link.allow_write && rights.state.extraWriteInfo && (
                    <Check
                      name="extra-write"
                      tone="info"
                      popover={
                        <InfoPopover
                          id={`solidworks-pdm-extra-write-help-${id}`}
                          label="About extra rights"
                        >
                          Ragtime refuses changes while they are off. A read-only PDM user is safer
                          for a tool that only reads.
                        </InfoPopover>
                      }
                    >
                      Can also add and check out. Changes are off here.
                    </Check>
                  )}
                </ul>
                <dl className="sw-facts">
                  <dt>Vault view root</dt>
                  <dd>{vaultRoot ? <code>{vaultRoot}</code> : 'Unknown'}</dd>
                </dl>
                {machineState === 'ready' && (
                  <div className="sw-actions">
                    <button
                      id={`solidworks-pdm-rights-recheck-${id}`}
                      type="button"
                      className="btn btn-secondary btn-sm"
                      disabled={locked || rights.loading}
                      onClick={rights.recheck}
                    >
                      Check access again
                    </button>
                  </div>
                )}
                {selected && (
                  <p
                    id={`solidworks-pdm-rights-status-${id}`}
                    className="sw-visually-hidden"
                    role="status"
                    aria-live="polite"
                  >
                    {rights.loading
                      ? 'Checking vault access.'
                      : rights.error
                        ? `Could not check vault access: ${rights.error}`
                        : rootLabel}
                  </p>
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
                    onChange={(event) => onToggleWrite(id, event.target.checked)}
                  />{' '}
                  Allow changes
                </label>
                <InfoPopover id={`solidworks-allow-changes-help-${id}`} label="About vault changes">
                  When on, the AI can add files, check out and check in only in approved folders.
                  When off, it can search, get latest and open files, but cannot change them.
                </InfoPopover>
                <span className="sw-switch-summary">
                  {link.allow_write ? 'Approved folders only' : 'Search, get latest and open only'}
                </span>
              </div>
              {link.allow_write && (
                <div className="sw-subsection" id={`solidworks-pdm-changes-detail-${id}`}>
                  <div>
                    Changes appear in PDM as {user || 'the vault view user'}{' '}
                    <InfoPopover
                      id={`solidworks-pdm-identity-help-${id}`}
                      label="About the PDM user"
                    >
                      Changes use the PDM user logged in to the vault view. A file's workflow state
                      can still refuse check-out or check-in even when the folder allows it.
                    </InfoPopover>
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
                        changed by {user || 'this PDM user'}.{' '}
                        <InfoPopover
                          id={`solidworks-pdm-rights-caveat-help-${id}`}
                          label="About PDM rights"
                        >
                          Grant add and check-out rights in the PDM Administration tool or remove
                          the affected folders. A file's workflow state can still refuse check-out
                          or check-in even when the folder allows it.
                        </InfoPopover>
                      </span>
                    </div>
                  )}
                  <SolidWorksApprovedFolders
                    idScope={id}
                    folders={link.approved_folders}
                    onChange={(next) => onFoldersChange(id, next)}
                    vaultRoot={vaultRoot}
                    disabled={disabled || busy}
                    rights={rights.state.folders}
                    suggestions={folderSuggestions}
                  />
                </div>
              )}
              <SolidWorksPdmSandboxSetup
                idScope={id}
                target={sandboxTarget}
                unavailableReason={sandboxBlock}
                allowScripts={allowScripts}
                disabled={locked}
                onBusyChange={onSandboxBusyChange}
                onCreated={(result) => onSandboxCreated(id, result)}
              />
            </fieldset>
          </>
        )
      )}
    </div>
  );
}
