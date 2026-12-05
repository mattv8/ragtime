import { useCallback, useEffect, useRef, useState } from 'react';
import { Info, RefreshCw } from 'lucide-react';
import { api } from '../api/client';
import type {
  PdmSandboxResponse,
  SolidworksHostStatus,
  SolidworksPdmLinkConfig,
} from '../api/solidworks';
import { usePdmTools } from '../hooks/usePdmTools';
import type {
  PdmIndexStatusResponse,
  SolidworksPdmConnectionConfig,
  ToolConfig,
} from '../types/api';
import {
  MAX_PDM_LINKS,
  findMatchingView,
  isWithinFolder,
  resolveAggregatePill,
  resolveLinkState,
  resolveMachineState,
  resolveVaultRowPill,
  vaultFolderKey,
} from '../utils/solidworksPdmLink';
import type { RightsState } from '../utils/solidworksPdmRights';
import {
  describeAgentNotice,
  type VaultAccessState,
  type WriteCheckState,
} from '../utils/solidworksPdmAccess';
import { SolidWorksPdmSetupForm } from './SolidWorksPdmSetupForm';
import { SolidWorksPdmVaultDetail, type VaultRightsReport } from './SolidWorksPdmVaultDetail';
import { InfoPopover } from './shared/InfoPopover';
import { PdmMessage } from './shared/PdmMessage';
import { PdmPillIcon } from './shared/PdmPillIcon';

export interface PdmLinkValue {
  pdm_tool_id: string | null;
  approved_folders: string[];
}
export interface PdmTarget {
  tool: ToolConfig;
  status: PdmIndexStatusResponse | null;
  indexStatusPending?: boolean;
}
export type PdmResolution = 'loading' | 'failed' | 'missing' | 'ready';
export interface SolidWorksPdmLinkPanelProps {
  toolId: string | null;
  hostStatus: SolidworksHostStatus | null;
  links?: SolidworksPdmLinkConfig[];
  onLinksChange?: (next: SolidworksPdmLinkConfig[]) => void;
  onTargetsChange?: (targets: Record<string, PdmTarget>) => void;
  onRightsMapChange?: (rights: Record<string, RightsState | null>) => void;
  onAccessMapChange?: (
    map: Record<string, { access: VaultAccessState; writeCheck: WriteCheckState }>,
  ) => void;
  onResolutionsChange?: (resolutions: Record<string, PdmResolution>) => void;
  value?: PdmLinkValue;
  onChange?: (next: PdmLinkValue) => void;
  allowChanges?: boolean;
  onAllowChangesChange?: (next: boolean) => void;
  onTargetChange?: (target: PdmTarget | null) => void;
  onRightsChange?: (state: RightsState | null) => void;
  onResolutionChange?: (state: PdmResolution) => void;
  allowScripts?: boolean;
  onGoToAllowScripts?: () => void;
  isNewSolidWorksTool?: boolean;
  disabled?: boolean;
  onBusyChange?: (busy: boolean) => void;
}

const databaseOf = (tool: ToolConfig) =>
  (tool.connection_config as SolidworksPdmConnectionConfig).database || '';
const errorMessage = (error: unknown) => (error instanceof Error ? error.message : String(error));
const uncheckedRights: RightsState = {
  root: 'not_checked',
  folders: {},
  extraWriteInfo: false,
  rootWriteReady: false,
  addFolders: {},
  user: null,
};

export function SolidWorksPdmLinkPanel(props: SolidWorksPdmLinkPanelProps) {
  const { toolId, hostStatus, disabled, allowScripts = false } = props;
  const activeLinks =
    props.links ??
    (props.value?.pdm_tool_id
      ? [
          {
            pdm_tool_id: props.value.pdm_tool_id,
            approved_folders: props.value.approved_folders,
            allow_write: Boolean(props.allowChanges),
          },
        ]
      : []);
  const { tools, loading, loadError, indexStatuses, statusErrors, refresh, refreshStatuses } =
    usePdmTools(activeLinks.map((link) => link.pdm_tool_id));
  const [selectedId, setSelectedId] = useState<string | null>(activeLinks[0]?.pdm_tool_id ?? null);
  const [pendingAddId, setPendingAddId] = useState('');
  const [formOpen, setFormOpen] = useState(false);
  const [setupBusy, setSetupBusy] = useState(false);
  const [sandboxBusy, setSandboxBusy] = useState(false);
  const [pending, setPending] = useState<{ id: string; action: 'index' | 'enable' } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState('');
  const [refreshNonce, setRefreshNonce] = useState(0);
  const [reports, setReports] = useState<Record<string, VaultRightsReport>>({});
  const headings = useRef<Record<string, HTMLHeadingElement | null>>({});
  const focusId = useRef<string | null | undefined>(undefined);
  const latestLinks = useRef(activeLinks);
  latestLinks.current = activeLinks;
  const callbacks = useRef(props);
  const lastAccessMap = useRef<string | null>(null);
  callbacks.current = props;
  const selected = activeLinks.some((link) => link.pdm_tool_id === selectedId)
    ? selectedId
    : (activeLinks[0]?.pdm_tool_id ?? null);
  const linkedIds = new Set(activeLinks.map((link) => link.pdm_tool_id));
  const unlinkedTools = tools.filter((tool) => !linkedIds.has(tool.id));
  const linkedDatabases = activeLinks
    .map((link) => tools.find((tool) => tool.id === link.pdm_tool_id))
    .filter((tool): tool is ToolConfig => Boolean(tool))
    .map(databaseOf)
    .filter(Boolean);
  const duplicateDatabase = (tool: ToolConfig) =>
    Boolean(
      databaseOf(tool) &&
      linkedDatabases.some(
        (db) => db.trim().toLowerCase() === databaseOf(tool).trim().toLowerCase(),
      ),
    );
  const linkableTools = unlinkedTools.filter((tool) => !duplicateDatabase(tool));
  const suggestions = linkableTools
    .filter((tool) => findMatchingView(hostStatus?.pdm?.views ?? [], databaseOf(tool)))
    .slice(0, 3);
  const machineWideState =
    !hostStatus?.running || !hostStatus.pdm
      ? 'unknown'
      : !hostStatus.pdm.client_installed
        ? 'client_missing'
        : 'ready';
  const locked = Boolean(disabled || setupBusy || sandboxBusy || pending);
  const atLimit = activeLinks.length >= MAX_PDM_LINKS;

  const rows = activeLinks.map((link) => {
    const tool = tools.find((item) => item.id === link.pdm_tool_id);
    const status = indexStatuses[link.pdm_tool_id] ?? null;
    const report = reports[link.pdm_tool_id];
    const linkState = resolveLinkState({
      loading,
      loadError,
      tools,
      linkedToolId: link.pdm_tool_id,
      indexStatus: status,
    });
    const machineState = resolveMachineState(
      hostStatus,
      tool ? databaseOf(tool) : null,
      link.pdm_tool_id,
    );
    const pill = resolveVaultRowPill({
      linkState,
      indexStatus: status,
      machineState: report?.access === 'checking' ? 'unknown' : (report?.access ?? machineState),
      rights: report?.state ?? uncheckedRights,
      rightsLoading: report?.access === 'checking' || (report?.loading ?? false),
      writeCheck: report?.writeCheck,
      rightsError: report?.error ?? statusErrors[link.pdm_tool_id] ?? null,
      allowChanges: link.allow_write,
      approvedFolders: link.approved_folders,
    });
    return { link, tool, status, linkState, pill };
  });
  const agentNotice = activeLinks.length ? describeAgentNotice(hostStatus) : null;
  const aggregate =
    agentNotice && agentNotice.code !== 'client_missing'
      ? {
          label:
            agentNotice.code === 'ssh_unreachable' || agentNotice.code === 'ssh_auth_failed'
              ? 'Agent unreachable'
              : agentNotice.code === 'host_not_running'
                ? 'Agent not running'
                : agentNotice.code === 'no_interactive_session'
                  ? 'No Windows session'
                  : 'Agent unavailable',
          tone: agentNotice.tone === 'error' ? ('danger' as const) : ('warning' as const),
          spinner: false,
        }
      : resolveAggregatePill({
          loading,
          loadError,
          vaultPills: rows.map((row) => row.pill),
        });
  useEffect(() => {
    if (!notice) return;
    const timer = setTimeout(() => setNotice(''), 5000);
    return () => clearTimeout(timer);
  }, [notice]);
  const panelState = loading
    ? 'loading'
    : loadError
      ? 'load_failed'
      : activeLinks.length
        ? 'linked'
        : tools.length
          ? 'none_linked'
          : 'no_tools';

  const activeLinkIdsKey = JSON.stringify(activeLinks.map((link) => link.pdm_tool_id));
  useEffect(() => {
    const ids = JSON.parse(activeLinkIdsKey) as string[];
    const targets: Record<string, PdmTarget> = {};
    const resolutions: Record<string, PdmResolution> = {};
    for (const id of ids) {
      const tool = tools.find((item) => item.id === id);
      if (tool)
        targets[id] = {
          tool,
          status: indexStatuses[id] ?? null,
          ...(!(id in indexStatuses) && !(id in statusErrors) ? { indexStatusPending: true } : {}),
        };
      resolutions[id] = loading ? 'loading' : loadError ? 'failed' : tool ? 'ready' : 'missing';
    }
    callbacks.current.onTargetsChange?.(targets);
    callbacks.current.onResolutionsChange?.(resolutions);
    const first = ids[0];
    callbacks.current.onTargetChange?.(first ? (targets[first] ?? null) : null);
    callbacks.current.onResolutionChange?.(
      first ? resolutions[first] : loading ? 'loading' : loadError ? 'failed' : 'ready',
    );
  }, [activeLinkIdsKey, tools, indexStatuses, statusErrors, loading, loadError]);
  const settledReports = activeLinks.filter((link) => {
    const report = reports[link.pdm_tool_id];
    return (
      !loading &&
      !loadError &&
      tools.some((tool) => tool.id === link.pdm_tool_id) &&
      report &&
      report.toolAvailable &&
      !report.loading &&
      report.linkKey === JSON.stringify([link.allow_write, link.approved_folders])
    );
  });
  const settledReportsKey = JSON.stringify(settledReports.map((link) => link.pdm_tool_id));
  useEffect(() => {
    const ids = JSON.parse(activeLinkIdsKey) as string[];
    const rights: Record<string, RightsState | null> = {};
    for (const id of JSON.parse(settledReportsKey) as string[]) rights[id] = reports[id].state;
    callbacks.current.onRightsMapChange?.(rights);
    callbacks.current.onRightsChange?.(ids[0] ? (reports[ids[0]]?.state ?? null) : null);
  }, [activeLinkIdsKey, settledReportsKey, reports]);
  useEffect(() => {
    const map: Record<string, { access: VaultAccessState; writeCheck: WriteCheckState }> = {};
    for (const id of JSON.parse(settledReportsKey) as string[]) {
      const report = reports[id];
      if (report && report.writeCheck.status !== 'checking')
        map[id] = { access: report.access, writeCheck: report.writeCheck };
    }
    const serialized = JSON.stringify(map);
    if (serialized === lastAccessMap.current) return;
    lastAccessMap.current = serialized;
    callbacks.current.onAccessMapChange?.(map);
  }, [settledReportsKey, reports]);
  useEffect(() => {
    callbacks.current.onBusyChange?.(setupBusy || sandboxBusy);
  }, [setupBusy, sandboxBusy]);
  useEffect(() => {
    if (formOpen || focusId.current === undefined) return;
    const id = focusId.current;
    if (id && !activeLinks.some((link) => link.pdm_tool_id === id)) return;
    focusId.current = undefined;
    if (!id)
      (
        document.getElementById('solidworks-pdm-add-select') ??
        document.getElementById('solidworks-pdm-setup-open')
      )?.focus();
    else if (activeLinks.length >= 2)
      document.getElementById(`solidworks-pdm-vault-tab-${id}`)?.focus();
    else headings.current[id]?.focus();
  });
  const reportRights = useCallback((id: string, report: VaultRightsReport) => {
    setReports((previous) =>
      JSON.stringify(previous[id]) === JSON.stringify(report)
        ? previous
        : { ...previous, [id]: report },
    );
  }, []);
  const publishLinks = (next: SolidworksPdmLinkConfig[]) => {
    if (props.links !== undefined) props.onLinksChange?.(next);
    else {
      const first = next[0];
      props.onChange?.({
        pdm_tool_id: first?.pdm_tool_id ?? null,
        approved_folders: first?.approved_folders ?? [],
      });
      props.onAllowChangesChange?.(first?.allow_write ?? false);
    }
  };
  const updateLink = (
    id: string,
    update: (link: SolidworksPdmLinkConfig) => SolidworksPdmLinkConfig,
  ) =>
    publishLinks(
      latestLinks.current.map((link) => (link.pdm_tool_id === id ? update(link) : link)),
    );
  const selectVault = (id: string) => {
    setSelectedId(id);
    if (window.matchMedia?.('(max-width: 40rem)').matches)
      document
        .getElementById(`solidworks-pdm-vault-detail-${id}`)
        ?.scrollIntoView?.({ block: 'nearest' });
  };
  const linkTool = (tool: ToolConfig, options?: { preserveError?: boolean }) => {
    if (
      latestLinks.current.length >= MAX_PDM_LINKS ||
      linkedIds.has(tool.id) ||
      duplicateDatabase(tool)
    )
      return;
    const next = props.links === undefined ? [] : latestLinks.current;
    publishLinks([...next, { pdm_tool_id: tool.id, allow_write: false, approved_folders: [] }]);
    setSelectedId(tool.id);
    focusId.current = tool.id;
    setPendingAddId('');
    setFormOpen(false);
    if (!options?.preserveError) setError(null);
    setNotice(`Linked ${tool.name}.`);
  };
  const unlink = (id: string) => {
    const index = latestLinks.current.findIndex((link) => link.pdm_tool_id === id);
    const next = latestLinks.current.filter((link) => link.pdm_tool_id !== id);
    const nextId = next[index]?.pdm_tool_id ?? next[index - 1]?.pdm_tool_id ?? null;
    publishLinks(next);
    setReports((previous) => {
      const remaining = { ...previous };
      delete remaining[id];
      return remaining;
    });
    setSelectedId(nextId);
    focusId.current = nextId;
    setNotice('Vault unlinked.');
  };
  const runAction = async (tool: ToolConfig, action: 'index' | 'enable') => {
    setPending({ id: tool.id, action });
    setError(null);
    try {
      if (action === 'index') {
        await api.triggerPdmIndex(tool.id);
        await refreshStatuses([tool.id]);
      } else {
        await api.toggleToolConfig(tool.id, true);
        await refresh();
      }
    } catch (cause) {
      setError(
        `Could not ${action === 'index' ? 'start indexing' : 'enable the PDM tool'}: ${errorMessage(cause)}`,
      );
    } finally {
      setPending(null);
    }
  };
  const handleSandboxCreated = (id: string, result: PdmSandboxResponse) =>
    updateLink(id, (link) => {
      const covered = link.approved_folders.some(
        (folder) =>
          vaultFolderKey(folder) === vaultFolderKey(result.folder) ||
          isWithinFolder(result.folder, folder),
      );
      const folders = covered
        ? link.approved_folders
        : [
            ...link.approved_folders.filter((folder) => !isWithinFolder(folder, result.folder)),
            result.folder,
          ];
      return { ...link, allow_write: true, approved_folders: folders };
    });

  return (
    <section
      id="solidworks-pdm-link-panel"
      className="sw-panel"
      data-testid="solidworks-pdm-link-panel"
      data-sw-pdm-state={panelState}
      data-sw-vault-count={String(activeLinks.length)}
      data-sw-pdm-machine-state={machineWideState}
      aria-labelledby="solidworks-pdm-link-title"
      aria-busy={loading || setupBusy || pending !== null}
    >
      <header className="sw-panel-header">
        <h3 id="solidworks-pdm-link-title">SolidWorks PDM</h3>
        <InfoPopover id="solidworks-pdm-link-help" label="About PDM vaults">
          Link one SolidWorks PDM tool per vault. Each vault has its own change setting and approved
          folders. Everyone who can use this SolidWorks tool can search and read all linked vaults.
          Linking is optional.
        </InfoPopover>
        <span className="sw-pill" data-tone={aggregate.tone}>
          <PdmPillIcon tone={aggregate.tone} spinner={aggregate.spinner} size={12} />
          {aggregate.label}
        </span>
        <button
          id="solidworks-pdm-refresh"
          data-sw-action="refresh"
          type="button"
          className="btn btn-secondary btn-sm"
          disabled={locked}
          onClick={() => {
            setRefreshNonce((value) => value + 1);
            void refresh();
          }}
        >
          <RefreshCw size={14} aria-hidden="true" /> Refresh
        </button>
      </header>
      <p id="solidworks-pdm-link-notice" className="sw-muted" role="status" aria-live="polite">
        {notice}
      </p>
      {(error || loadError) && (
        <PdmMessage id="solidworks-pdm-link-error" tone="error" alert>
          {error || loadError}
        </PdmMessage>
      )}
      {agentNotice && (
        <PdmMessage
          id="solidworks-pdm-agent-notice"
          agentNotice={agentNotice.code}
          tone={agentNotice.tone}
        >
          {agentNotice.text}
          {agentNotice.popover && (
            <>
              {' '}
              <InfoPopover id="solidworks-pdm-agent-notice-help" label="About the agent computer">
                {agentNotice.popover}
              </InfoPopover>
            </>
          )}
        </PdmMessage>
      )}
      {formOpen ? (
        <div id="solidworks-pdm-setup-container">
          <SolidWorksPdmSetupForm
            linkedDatabases={linkedDatabases}
            existingTools={unlinkedTools}
            onLinkExisting={linkTool}
            onCreated={(tool) => {
              linkTool(tool, { preserveError: true });
              void refresh();
            }}
            onCancel={() => {
              setFormOpen(false);
              setTimeout(() => document.getElementById('solidworks-pdm-setup-open')?.focus(), 0);
            }}
            disabled={disabled}
            onBusyChange={setSetupBusy}
            onIndexError={setError}
          />
        </div>
      ) : (
        <>
          {!loading && !loadError && tools.length === 0 && activeLinks.length === 0 ? (
            <div id="solidworks-pdm-empty" className="sw-empty-state">
              <div className="sw-message" data-tone="info">
                <Info className="sw-message-icon" size={14} aria-hidden="true" />
                <span>
                  No PDM tools yet. Linking one is{' '}
                  <span className="sw-nowrap">
                    optional.{' '}
                    <InfoPopover id="solidworks-pdm-no-tools-help" label="About linking a PDM tool">
                      Set up a search index to search a vault, or continue without linking one.
                    </InfoPopover>
                  </span>
                </span>
              </div>
              <div className="sw-actions">
                <button
                  id="solidworks-pdm-setup-open"
                  className="btn btn-sm"
                  type="button"
                  disabled={locked}
                  onClick={() => setFormOpen(true)}
                >
                  Set up a search index
                </button>
                <a
                  className="sw-inline-link"
                  href="?view=tools#tools-connections"
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  Or add one in Tools
                </a>
              </div>
            </div>
          ) : (
            (tools.length > 0 || activeLinks.length > 0) && (
              <>
                <div id="solidworks-pdm-add-bar" className="sw-add-bar">
                  <label htmlFor="solidworks-pdm-add-select">Link a vault</label>
                  <select
                    id="solidworks-pdm-add-select"
                    value={atLimit ? '' : pendingAddId}
                    disabled={locked || atLimit || linkableTools.length === 0}
                    onChange={(event) => setPendingAddId(event.target.value)}
                  >
                    <option value="">
                      {atLimit
                        ? 'Maximum 10 vaults linked'
                        : linkableTools.length
                          ? 'Choose a PDM tool'
                          : 'All PDM tools are linked'}
                    </option>
                    {unlinkedTools.map((tool) => (
                      <option key={tool.id} value={tool.id} disabled={duplicateDatabase(tool)}>
                        {duplicateDatabase(tool)
                          ? `${tool.name} (vault ${databaseOf(tool)} already linked)`
                          : `${tool.name}${!tool.enabled ? ' (disabled)' : ''}`}
                      </option>
                    ))}
                  </select>
                  <button
                    id="solidworks-pdm-add-link"
                    className="btn btn-sm"
                    type="button"
                    disabled={locked || atLimit || !pendingAddId}
                    onClick={() => {
                      const tool = unlinkedTools.find((item) => item.id === pendingAddId);
                      if (tool) linkTool(tool);
                    }}
                  >
                    Link
                  </button>
                  <button
                    id="solidworks-pdm-setup-open"
                    className="btn btn-secondary btn-sm"
                    type="button"
                    aria-label="Set up a new search index"
                    disabled={locked || atLimit}
                    onClick={() => setFormOpen(true)}
                  >
                    New…
                  </button>
                </div>
                {suggestions.length > 0 && (
                  <div id="solidworks-pdm-suggestions" className="sw-suggestions">
                    Found on this machine:{' '}
                    {suggestions.map((tool) => (
                      <button
                        id={`solidworks-pdm-suggestion-link-${tool.id}`}
                        key={tool.id}
                        data-sw-suggestion={tool.id}
                        className="btn btn-secondary btn-sm"
                        type="button"
                        disabled={locked || atLimit}
                        onClick={() => linkTool(tool)}
                      >
                        Link {databaseOf(tool)}
                      </button>
                    ))}
                  </div>
                )}
                {activeLinks.length >= 2 && (
                  <div
                    id="solidworks-pdm-vault-tabs"
                    role="tablist"
                    aria-label={`Linked vaults (${activeLinks.length})`}
                    className="sw-vault-tabs"
                  >
                    {rows.map(({ link, tool, pill }) => {
                      const db = tool ? databaseOf(tool) : '';
                      const isSelected = link.pdm_tool_id === selected;
                      return (
                        <button
                          key={link.pdm_tool_id}
                          id={`solidworks-pdm-vault-tab-${link.pdm_tool_id}`}
                          type="button"
                          role="tab"
                          aria-selected={isSelected}
                          aria-controls={`solidworks-pdm-vault-detail-${link.pdm_tool_id}`}
                          tabIndex={isSelected ? 0 : -1}
                          className="sw-vault-tab"
                          data-sw-vault={link.pdm_tool_id}
                          data-tone={pill.tone}
                          onClick={() => selectVault(link.pdm_tool_id)}
                          onFocus={() => selectVault(link.pdm_tool_id)}
                          onKeyDown={(event) => {
                            const index = rows.findIndex(
                              (row) => row.link.pdm_tool_id === link.pdm_tool_id,
                            );
                            const next =
                              event.key === 'Home'
                                ? 0
                                : event.key === 'End'
                                  ? rows.length - 1
                                  : event.key === 'ArrowRight'
                                    ? (index + 1) % rows.length
                                    : event.key === 'ArrowLeft'
                                      ? (index + rows.length - 1) % rows.length
                                      : -1;
                            if (next < 0) return;
                            event.preventDefault();
                            document
                              .getElementById(
                                `solidworks-pdm-vault-tab-${rows[next].link.pdm_tool_id}`,
                              )
                              ?.focus();
                          }}
                        >
                          <PdmPillIcon tone={pill.tone} spinner={pill.spinner} />
                          <strong>{db || tool?.name || 'Missing PDM tool'}</strong>
                          <span className="sw-visually-hidden">
                            , {pill.needsAttention ? 'needs attention: ' : ''}
                            {pill.label}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                )}
              </>
            )
          )}
        </>
      )}
      <div id="solidworks-pdm-vault-details" hidden={formOpen}>
        {rows.map(({ link, tool, status }) => (
          <SolidWorksPdmVaultDetail
            key={link.pdm_tool_id}
            toolId={toolId}
            link={link}
            pdmTool={tool}
            indexStatus={status}
            statusError={statusErrors[link.pdm_tool_id] ?? null}
            toolsLoading={loading}
            toolsLoadError={loadError}
            hostStatus={hostStatus}
            selected={link.pdm_tool_id === selected}
            refreshNonce={refreshNonce}
            singleVault={activeLinks.length === 1}
            allowScripts={allowScripts}
            onGoToAllowScripts={props.onGoToAllowScripts}
            isNewSolidWorksTool={props.isNewSolidWorksTool}
            disabled={disabled}
            busy={setupBusy || pending !== null}
            sandboxBusy={sandboxBusy}
            pendingAction={pending?.id === link.pdm_tool_id ? pending.action : null}
            onUnlink={unlink}
            onToggleWrite={(id, allow_write) =>
              updateLink(id, (item) => ({ ...item, allow_write }))
            }
            onFoldersChange={(id, approved_folders) =>
              updateLink(id, (item) => ({ ...item, approved_folders }))
            }
            onStartIndex={(item) => void runAction(item, 'index')}
            onEnableTool={(item) => void runAction(item, 'enable')}
            onSandboxBusyChange={setSandboxBusy}
            onSandboxCreated={handleSandboxCreated}
            onRightsReport={reportRights}
            headingRef={(node) => {
              headings.current[link.pdm_tool_id] = node;
            }}
          />
        ))}
      </div>
    </section>
  );
}
