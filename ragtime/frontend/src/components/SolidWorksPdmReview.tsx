import { AlertTriangle, CheckCircle, Info, LoaderCircle, MinusCircle, XCircle } from 'lucide-react';
import type { SolidworksHostStatus, SolidworksPdmLinkConfig } from '../api/solidworks';
import type { SolidworksPdmConnectionConfig } from '../types/api';
import {
  findMatchingView,
  formatLastIndexed,
  resolveLinkState,
  resolveMachineState,
  resolveVaultRowPill,
  vaultFolderKey,
  type VaultStatusPill,
} from '../utils/solidworksPdmLink';
import type { FolderRightsState, RightsState } from '../utils/solidworksPdmRights';
import type { PdmLinkValue, PdmResolution, PdmTarget } from './SolidWorksPdmLinkPanel';
import { PdmMessage } from './shared/PdmMessage';

export interface SolidWorksPdmReviewProps {
  links?: SolidworksPdmLinkConfig[];
  targets?: Record<string, PdmTarget>;
  rightsMap?: Record<string, RightsState | null>;
  resolutions?: Record<string, PdmResolution>;
  link?: PdmLinkValue;
  allowChanges?: boolean;
  target?: PdmTarget | null;
  rights?: RightsState | null;
  resolution?: PdmResolution;
  hostStatus: SolidworksHostStatus | null;
}

const unchecked: RightsState = {
  root: 'not_checked',
  folders: {},
  extraWriteInfo: false,
  rootWriteReady: false,
  addFolders: {},
  user: null,
};
const icons = {
  success: CheckCircle,
  warning: AlertTriangle,
  danger: XCircle,
  info: Info,
  muted: MinusCircle,
};
const folderLabels: Record<FolderRightsState, string> = {
  write_ready: 'Can add and check out',
  missing_write: 'Missing rights',
  not_found: 'Not found',
  not_checked: 'Not checked',
};
const machineLabels = {
  unknown: 'Not checked',
  client_missing: 'PDM client missing',
  no_views: 'No vault view',
  vault_mismatch: 'Vault mismatch',
  logged_out: 'Not logged in',
  login_failed: 'Not logged in',
  pdm_busy: 'PDM busy',
  pdm_timeout: 'PDM timed out',
  ready: 'Logged in',
};

function Pill({ label, tone, spinner }: Pick<VaultStatusPill, 'label' | 'tone' | 'spinner'>) {
  const Icon = spinner ? LoaderCircle : icons[tone];
  return (
    <span className="sw-pill" data-tone={tone}>
      <Icon size={14} aria-hidden="true" />
      {label}
    </span>
  );
}

export function SolidWorksPdmReview(props: SolidWorksPdmReviewProps) {
  const links =
    props.links ??
    (props.link?.pdm_tool_id
      ? [
          {
            pdm_tool_id: props.link.pdm_tool_id,
            approved_folders: props.link.approved_folders,
            allow_write: Boolean(props.allowChanges),
          },
        ]
      : []);
  const vaults = links.map((link) => {
    const id = link.pdm_tool_id;
    const target = props.targets?.[id] ?? (props.target?.tool.id === id ? props.target : null);
    const resolution = props.resolutions?.[id] ?? props.resolution;
    const rights =
      props.rightsMap?.[id] ?? (props.link?.pdm_tool_id === id ? props.rights : null) ?? unchecked;
    const database = target
      ? (target.tool.connection_config as SolidworksPdmConnectionConfig).database
      : null;
    const machineState = resolveMachineState(props.hostStatus, database, id);
    const linkState = resolveLinkState({
      loading: !target && resolution !== 'missing' && resolution !== 'failed',
      loadError: !target && resolution === 'failed' ? 'Load failed' : null,
      tools: target ? [target.tool] : [],
      linkedToolId: id,
      indexStatus: target?.status ?? null,
    });
    const pill = resolveVaultRowPill({
      linkState,
      indexStatus: target?.status ?? null,
      machineState,
      rights,
      rightsLoading: false,
      rightsError: null,
      allowChanges: link.allow_write,
      approvedFolders: link.approved_folders,
    });
    const indexPill = resolveVaultRowPill({
      linkState,
      indexStatus: target?.status ?? null,
      machineState: 'ready',
      rights: { ...unchecked, root: 'ok' },
      rightsLoading: false,
      rightsError: null,
      allowChanges: false,
      approvedFolders: [],
    });
    return {
      link,
      id,
      target,
      resolution,
      rights,
      database,
      machineState,
      linkState,
      pill,
      indexPill,
    };
  });
  const attentionCount = vaults.filter(({ pill }) => pill.needsAttention).length;

  return (
    <div
      id="solidworks-review-pdm"
      className="review-section"
      data-testid="solidworks-review-pdm"
      data-sw-review="pdm"
    >
      <h4>PDM vaults</h4>
      {vaults.length === 0 ? (
        <p>Not linked</p>
      ) : (
        <>
          <p className="sw-muted">
            {vaults.length} {vaults.length === 1 ? 'vault' : 'vaults'} linked
            {attentionCount > 0
              ? `, ${attentionCount} ${attentionCount === 1 ? 'needs' : 'need'} attention. Warnings don't block saving.`
              : '.'}
          </p>
          {vaults.map(
            ({
              link,
              id,
              target,
              resolution,
              rights,
              database,
              machineState,
              linkState,
              pill,
              indexPill,
            }) => {
              const view = findMatchingView(props.hostStatus?.pdm?.views ?? [], database);
              const user = rights.user ?? view?.user;
              const sqlUser =
                target && (target.tool.connection_config as SolidworksPdmConnectionConfig).user;
              return (
                <section
                  id={`solidworks-review-pdm-vault-${id}`}
                  className="sw-review-vault"
                  data-sw-review-vault={id}
                  key={id}
                >
                  {!target ? (
                    resolution === 'missing' ? (
                      <>
                        <header className="sw-review-vault-header">
                          <h5>Missing PDM tool</h5>
                          <Pill {...pill} />
                        </header>
                        <PdmMessage tone="warning">
                          The linked PDM tool no longer exists.
                        </PdmMessage>
                      </>
                    ) : (
                      <p>
                        {resolution === 'failed'
                          ? 'PDM tools could not be loaded.'
                          : 'Loading PDM tool…'}
                      </p>
                    )
                  ) : (
                    <>
                      <header className="sw-review-vault-header">
                        <h5>{database}</h5>
                        <Pill {...pill} />
                      </header>
                      <dl className="sw-review-dl">
                        <div>
                          <dt>Search index (SQL)</dt>
                          <dd>
                            <span>{target.tool.name}</span>
                            {sqlUser && (
                              <span className="sw-review-sql-user">
                                <span className="sw-muted">SQL user</span> <code>{sqlUser}</code>
                              </span>
                            )}
                            {linkState === 'linked_ready' && target.status ? (
                              <>
                                <Pill
                                  label={`${target.status.document_count.toLocaleString()} documents`}
                                  tone="success"
                                />
                                <span>Indexed {formatLastIndexed(target.status)}</span>
                              </>
                            ) : (
                              <Pill {...indexPill} />
                            )}
                          </dd>
                        </div>
                        <div>
                          <dt>Vault files (Windows PDM)</dt>
                          <dd>
                            <span data-sw-review-row="pdm-user">
                              {machineState === 'ready' && user
                                ? `Logged in as ${user}`
                                : machineLabels[machineState]}
                            </span>
                            {view?.root && <code>{view.root}</code>}
                            <span
                              data-sw-review-row="vault-access"
                              className="sw-pill"
                              data-tone={
                                rights.root === 'ok'
                                  ? 'success'
                                  : rights.root === 'no_read'
                                    ? 'warning'
                                    : 'muted'
                              }
                            >
                              {rights.root === 'ok'
                                ? 'Can read'
                                : rights.root === 'no_read'
                                  ? 'Cannot read'
                                  : 'Not checked'}
                            </span>
                            {!link.allow_write && rights.extraWriteInfo && (
                              <span
                                data-sw-review-row="extra-write"
                                className="sw-pill"
                                data-tone="info"
                              >
                                Can also write
                              </span>
                            )}
                          </dd>
                        </div>
                        <div>
                          <dt>Changes</dt>
                          <dd>
                            <Pill
                              label={link.allow_write ? 'On' : 'Off'}
                              tone={link.allow_write ? 'warning' : 'muted'}
                            />
                            {link.allow_write &&
                              (link.approved_folders.length === 0 ? (
                                <Pill label="No folders approved" tone="warning" />
                              ) : (
                                <ul
                                  id={`solidworks-review-pdm-folders-${id}`}
                                  className="sw-review-folders"
                                >
                                  {link.approved_folders.map((folder) => {
                                    const state =
                                      rights.folders[vaultFolderKey(folder)] ?? 'not_checked';
                                    return (
                                      <li
                                        key={folder}
                                        data-sw-folder={folder.toLowerCase()}
                                        data-sw-rights={state}
                                      >
                                        <code>{folder}</code>{' '}
                                        <Pill
                                          label={folderLabels[state]}
                                          tone={
                                            state === 'write_ready'
                                              ? 'success'
                                              : state === 'not_checked'
                                                ? 'muted'
                                                : 'warning'
                                          }
                                        />
                                      </li>
                                    );
                                  })}
                                </ul>
                              ))}
                          </dd>
                        </div>
                      </dl>
                    </>
                  )}
                </section>
              );
            },
          )}
        </>
      )}
    </div>
  );
}
