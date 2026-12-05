import type { SolidworksHostStatus, SolidworksPdmLinkConfig } from '../api/solidworks';
import type { SolidworksPdmConnectionConfig } from '../types/api';
import {
  describeAgentColumn,
  describeReadFailure,
  describeVaultAccess,
  describeWriteCheck,
  IDLE_WRITE_CHECK,
  type VaultAccessState,
  type WriteCheckState,
} from '../utils/solidworksPdmAccess';
import {
  findMatchingView,
  findLinkedVaultStatus,
  formatLastIndexed,
  resolveLinkState,
  resolveMachineState,
  resolveVaultRowPill,
  vaultFolderKey,
  type VaultStatusPill,
} from '../utils/solidworksPdmLink';
import { FOLDER_RIGHTS_LABEL, type RightsState } from '../utils/solidworksPdmRights';
import type { PdmLinkValue, PdmResolution, PdmTarget } from './SolidWorksPdmLinkPanel';
import { PdmMessage } from './shared/PdmMessage';
import { PdmPillIcon } from './shared/PdmPillIcon';

export interface SolidWorksPdmReviewProps {
  links?: SolidworksPdmLinkConfig[];
  targets?: Record<string, PdmTarget>;
  rightsMap?: Record<string, RightsState | null>;
  accessMap?: Record<string, { access: VaultAccessState; writeCheck: WriteCheckState }>;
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
function Pill({ label, tone, spinner }: Pick<VaultStatusPill, 'label' | 'tone' | 'spinner'>) {
  return (
    <span className="sw-pill" data-tone={tone}>
      <PdmPillIcon tone={tone} spinner={spinner} size={12} />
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
    const access = props.accessMap?.[id]?.access;
    const linkState = resolveLinkState({
      loading: !target && resolution !== 'missing' && resolution !== 'failed',
      loadError: !target && resolution === 'failed' ? 'Load failed' : null,
      tools: target ? [target.tool] : [],
      linkedToolId: id,
      indexStatus: target?.status ?? null,
    });
    const rowPill = resolveVaultRowPill({
      linkState,
      indexStatus: target?.status ?? null,
      machineState: access === 'checking' ? 'unknown' : (access ?? machineState),
      rights,
      rightsLoading: access === 'checking',
      writeCheck: props.accessMap?.[id]?.writeCheck,
      rightsError: null,
      allowChanges: link.allow_write,
      approvedFolders: link.approved_folders,
    });
    const resolvedIndexPill = resolveVaultRowPill({
      linkState,
      indexStatus: target?.status ?? null,
      machineState: 'ready',
      rights: { ...unchecked, root: 'ok' },
      rightsLoading: false,
      rightsError: null,
      allowChanges: false,
      approvedFolders: [],
    });
    const unavailableIndex = Boolean(target && !target.status && linkState === 'loading');
    const notChecked = { label: 'Not checked', tone: 'muted' as const, needsAttention: false };
    const pill = unavailableIndex && rowPill.label === 'Checking…' ? notChecked : rowPill;
    const indexPill = unavailableIndex ? notChecked : resolvedIndexPill;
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
              const user = rights.user ?? view?.user ?? null;
              const sqlUser =
                target && (target.tool.connection_config as SolidworksPdmConnectionConfig).user;
              const name = database || target?.tool.name || 'Missing PDM tool';
              const access = props.accessMap?.[id]?.access ?? machineState;
              const write = props.accessMap?.[id]?.writeCheck ?? IDLE_WRITE_CHECK;
              const login = describeVaultAccess(
                access,
                {
                  vault: name,
                  root: view?.root ?? null,
                  account: props.hostStatus?.account?.name ?? null,
                  pdmUser: user,
                  backoff: findLinkedVaultStatus(props.hostStatus, id)?.backoff,
                },
                'review',
              );
              const agent = describeAgentColumn(
                machineState,
                {
                  vault: name,
                  database: database ?? '',
                  clientVersion: props.hostStatus?.pdm?.client_version ?? null,
                },
                'review',
              );
              const writeCopy = describeWriteCheck(write, user, 'review');
              const readFailure = describeReadFailure(user, 'review');
              return (
                <section
                  id={`solidworks-review-pdm-vault-${id}`}
                  aria-labelledby={`solidworks-review-pdm-heading-${id}`}
                  className="sw-review-vault"
                  data-sw-review-vault={id}
                  key={id}
                >
                  {!target ? (
                    resolution === 'missing' ? (
                      <>
                        <header className="sw-review-vault-header">
                          <h5 id={`solidworks-review-pdm-heading-${id}`}>Missing PDM tool</h5>
                          <Pill {...pill} />
                        </header>
                        <PdmMessage tone="warning">
                          The linked PDM tool no longer exists.
                        </PdmMessage>
                      </>
                    ) : (
                      <p id={`solidworks-review-pdm-heading-${id}`}>
                        {resolution === 'failed'
                          ? 'PDM tools could not be loaded.'
                          : 'Loading PDM tool…'}
                      </p>
                    )
                  ) : (
                    <>
                      <header className="sw-review-vault-header">
                        <h5 id={`solidworks-review-pdm-heading-${id}`}>{name}</h5>
                        {database &&
                          target.tool.name !== database &&
                          target.tool.name !== `PDM ${database}` && (
                            <span className="sw-muted">via {target.tool.name}</span>
                          )}
                        <Pill {...pill} />
                      </header>
                      <dl className="sw-review-dl">
                        <div>
                          <dt>Search index</dt>
                          <dd>
                            {sqlUser && (
                              <span className="sw-review-sql-user">
                                <span className="sw-muted">Read-only SQL</span>{' '}
                                <code>{sqlUser}</code>
                              </span>
                            )}
                            {linkState === 'linked_ready' && target.status ? (
                              <>
                                <Pill
                                  label={`${target.status.document_count.toLocaleString()} documents indexed`}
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
                          <dt>Agent computer</dt>
                          <dd>
                            {props.hostStatus?.account?.name && (
                              <span className="sw-muted">
                                Runs as <code>{props.hostStatus.account.name}</code>
                              </span>
                            )}
                            <Pill label={agent.client.text} tone={agent.client.tone} />
                            <Pill label={agent.view.text} tone={agent.view.tone} />
                            {agent.view.guidance && (
                              <span className="sw-muted">{agent.view.guidance}</span>
                            )}
                            <span className="sw-muted">
                              Vault view root{' '}
                              {view?.root ? (
                                <code>{view.root}</code>
                              ) : ['vault_mismatch', 'no_views'].includes(machineState) ? (
                                'None'
                              ) : (
                                'Unknown'
                              )}
                            </span>
                          </dd>
                        </div>
                        <div>
                          <dt>Vault login</dt>
                          <dd>
                            {user && (
                              <span className="sw-muted">
                                PDM user <code>{user}</code>
                              </span>
                            )}
                            <Pill
                              label={login.text}
                              tone={login.tone}
                              spinner={access === 'checking'}
                            />
                            {login.guidance && <span className="sw-muted">{login.guidance}</span>}
                            {rights.root === 'no_read' && (
                              <Pill label={readFailure.text} tone={readFailure.tone} />
                            )}
                            {rights.root === 'no_read' && (
                              <span className="sw-muted">{readFailure.guidance}</span>
                            )}
                            {access === 'ready' && rights.root !== 'no_read' && writeCopy.text && (
                              <Pill
                                label={writeCopy.text}
                                tone={writeCopy.tone}
                                spinner={write.status === 'checking'}
                              />
                            )}
                            {access === 'ready' &&
                              rights.root !== 'no_read' &&
                              writeCopy.guidance && (
                                <span className="sw-muted">{writeCopy.guidance}</span>
                              )}
                          </dd>
                        </div>
                        <div>
                          <dt>Changes</dt>
                          <dd>
                            <Pill
                              label={link.allow_write ? 'Changes on' : 'Changes off'}
                              tone={link.allow_write ? 'warning' : 'muted'}
                            />
                            {link.allow_write &&
                              (link.approved_folders.length === 0 ? (
                                <PdmMessage tone="warning">
                                  Changes are on but no folders are approved. Changes will be
                                  refused.
                                </PdmMessage>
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
                                          label={
                                            state === 'not_checked'
                                              ? 'Not checked'
                                              : FOLDER_RIGHTS_LABEL[state]
                                          }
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
                            {link.allow_write &&
                              link.approved_folders.length > 0 &&
                              access !== 'ready' &&
                              access !== 'checking' && (
                                <PdmMessage tone="warning">
                                  Changes are on but can't be used until the vault login works.
                                </PdmMessage>
                              )}
                            {link.allow_write && access === 'ready' && write.status === 'none' && (
                              <PdmMessage tone="warning">
                                Changes are on but {user ?? 'the PDM user'} can't add or check out
                                in the approved folders. Changes will be refused.
                              </PdmMessage>
                            )}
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
