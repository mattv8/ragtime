import type {
  SolidworksConnectionConfig,
  SolidworksHostStatus,
  SolidworksPdmLinkConfig,
  SolidworksPdmLinkedVaultStatus,
  PdmApiError,
} from '../api/solidworks';
import type { PdmIndexStatus, PdmIndexStatusResponse, ToolConfig } from '../types/api';
import type { RightsState } from './solidworksPdmRights';
import type { WriteCheckState } from './solidworksPdmAccess';

export const MAX_APPROVED_FOLDERS = 25;
export const MAX_PDM_LINKS = 10;

export function formatLastIndexed(status: PdmIndexStatusResponse | null): string {
  if (!status) return 'Unknown';
  return status.last_indexed ? new Date(status.last_indexed).toLocaleString() : 'Never';
}

const MAX_PATH_LENGTH = 260;
const EXAMPLE_FOLDER = '\\13_Ragtime';
const ILLEGAL_CHARACTER = /[*?"<>|:]/;
const ABSOLUTE_PATH = /^(?:[a-z]:|\\\\)/i;
const BACKSLASHES_ONLY = /^\\*$/;
const ACTIVE_INDEX_JOB_STATES: readonly PdmIndexStatus[] = ['pending', 'indexing'];

export type PdmLinkState =
  | 'loading'
  | 'load_failed'
  | 'no_tools'
  | 'none_linked'
  | 'linked_missing'
  | 'linked_disabled'
  | 'never_indexed'
  | 'indexing'
  | 'index_failed'
  | 'index_empty'
  | 'linked_ready';

export type PdmMachineState =
  | 'unknown'
  | 'client_missing'
  | 'no_views'
  | 'vault_mismatch'
  | 'logged_out'
  | 'login_failed'
  | 'pdm_busy'
  | 'pdm_timeout'
  | 'not_checked'
  | 'check_failed'
  | 'ready';

export type VaultPillTone = 'success' | 'warning' | 'info' | 'danger' | 'muted';
export interface VaultStatusPill {
  label: string;
  tone: VaultPillTone;
  spinner?: boolean;
  needsAttention: boolean;
}

export function resolveVaultRowPill(input: {
  linkState: PdmLinkState;
  indexStatus: PdmIndexStatusResponse | null;
  machineState: PdmMachineState;
  rights: RightsState;
  rightsLoading: boolean;
  rightsError: string | null;
  allowChanges: boolean;
  approvedFolders: string[];
  writeCheck?: WriteCheckState;
}): VaultStatusPill {
  const problem = (label: string, tone: VaultPillTone = 'warning'): VaultStatusPill => ({
    label,
    tone,
    needsAttention: true,
  });
  if (input.linkState === 'linked_missing') return problem('Tool not found', 'danger');
  if (input.linkState === 'linked_disabled') return problem('Tool disabled');
  if (input.linkState === 'index_failed') {
    return input.indexStatus && input.indexStatus.document_count > 0
      ? problem('Index outdated')
      : problem('Index failed', 'danger');
  }
  if (input.linkState === 'never_indexed') return problem('Not indexed');
  if (input.linkState === 'index_empty') return problem('Index empty');
  if (input.machineState === 'client_missing') return problem('No PDM client');
  if (input.machineState === 'no_views') return problem('No vault view');
  if (input.machineState === 'vault_mismatch') return problem('Vault mismatch');
  if (input.machineState === 'logged_out' || input.machineState === 'login_failed')
    return problem('Not logged in');
  if (input.machineState === 'pdm_busy') return problem('PDM busy');
  if (input.machineState === 'pdm_timeout') return problem('PDM timed out');
  if (input.machineState === 'not_checked')
    return { label: 'Not checked', tone: 'muted', needsAttention: false };
  if (input.machineState === 'check_failed') return problem('Check failed');
  if (input.rights.root === 'no_read') return problem('Cannot read vault');
  if (input.allowChanges && input.writeCheck?.status === 'none') return problem('No write rights');
  if (
    input.allowChanges &&
    Object.values(input.rights.folders).some(
      (state) => state === 'missing_write' || state === 'not_found',
    )
  )
    return problem('Missing write rights');
  if (input.allowChanges && input.approvedFolders.length === 0)
    return problem('No folders approved');
  if (input.linkState === 'indexing')
    return { label: 'Indexing…', tone: 'info', spinner: true, needsAttention: false };
  if (input.rightsLoading || input.linkState === 'loading')
    return { label: 'Checking…', tone: 'muted', spinner: true, needsAttention: false };
  if (
    input.rightsError ||
    input.machineState !== 'ready' ||
    input.linkState !== 'linked_ready' ||
    input.rights.root !== 'ok' ||
    (input.allowChanges &&
      input.approvedFolders.some(
        (folder) => input.rights.folders[vaultFolderKey(folder)] !== 'write_ready',
      ))
  ) {
    return { label: 'Not checked', tone: 'muted', needsAttention: false };
  }
  return { label: 'Ready', tone: 'success', needsAttention: false };
}

export function resolveAggregatePill(input: {
  loading: boolean;
  loadError: string | null;
  vaultPills: VaultStatusPill[];
}): VaultStatusPill {
  if (input.loading) return { label: 'Loading…', tone: 'muted', needsAttention: false };
  if (input.loadError) return { label: 'Load failed', tone: 'danger', needsAttention: true };
  if (!input.vaultPills.length)
    return { label: 'Not linked', tone: 'muted', needsAttention: false };
  const problems = input.vaultPills.filter((pill) => pill.needsAttention);
  if (problems.length)
    return {
      label: `${problems.length} ${problems.length === 1 ? 'needs' : 'need'} attention`,
      tone: problems.some((pill) => pill.tone === 'danger') ? 'danger' : 'warning',
      needsAttention: true,
    };
  if (input.vaultPills.some((pill) => pill.spinner && pill.label === 'Indexing…'))
    return { label: 'Indexing…', tone: 'info', spinner: true, needsAttention: false };
  if (input.vaultPills.some((pill) => pill.spinner))
    return { label: 'Checking…', tone: 'muted', spinner: true, needsAttention: false };
  const unchecked = input.vaultPills.filter((pill) => pill.label === 'Not checked').length;
  if (unchecked)
    return {
      label: unchecked === 1 ? 'Not checked' : `${unchecked} not checked`,
      tone: 'muted',
      needsAttention: false,
    };
  const count = input.vaultPills.length;
  return {
    label: `${count} ${count === 1 ? 'vault' : 'vaults'} ready`,
    tone: 'success',
    needsAttention: false,
  };
}

export interface PdmViewFacts {
  vault: string;
  root: string;
  logged_in: boolean;
  user: string | null;
}

export interface PdmLinkStateInput {
  loading: boolean;
  loadError: string | null;
  tools: ToolConfig[];
  linkedToolId: string | null;
  indexStatus: PdmIndexStatusResponse | null;
}

export type FolderNormalizeResult =
  | { ok: true; path: string; converted: boolean }
  | { ok: false; error: string };

export type AddFolderResult =
  | { ok: true; folders: string[]; added: string; notice: string | null }
  | { ok: false; error: string; info: boolean };

export interface PdmLinkRelation {
  solidworksToolId: string;
  solidworksToolName: string;
  /** Whether the SolidWorks tool is enabled; disabled tools no longer serve the PDM tool. */
  solidworksEnabled: boolean;
  pdmToolId: string;
  allowWrite: boolean;
  approvedFolderCount: number;
}

const MESSAGES = {
  empty: `Enter a vault folder, for example ${EXAMPLE_FOLDER}.`,
  control: 'Folder paths cannot contain control characters.',
  nonAscii: 'Use plain ASCII characters in approved folder paths.',
  tooLong: `Folder paths can be at most ${MAX_PATH_LENGTH} characters.`,
  rootOnly: 'Approving the whole vault is not allowed. Enter a folder inside it.',
  illegal: 'Folder paths cannot contain “..” or any of * ? " < > | :',
  edgeSpace: 'Folder names cannot start or end with a space, and cannot end with a dot.',
  limit: `You can approve up to ${MAX_APPROVED_FOLDERS} folders.`,
  duplicate: (folder: string) => `${folder} is already in the list.`,
  covered: (folder: string, parent: string) => `${folder} is already covered by ${parent}.`,
};

function hasControlCharacter(value: string): boolean {
  return [...value].some((char) => {
    const code = char.charCodeAt(0);
    return code < 0x20 || code === 0x7f;
  });
}

function hasNonAsciiCharacter(value: string): boolean {
  return /[^\x20-\x7E]/.test(value);
}

function toBackslashes(value: string): string {
  return value.replace(/\//g, '\\');
}

function viewRootPrefix(vaultRoot: string | null): string | null {
  const root = toBackslashes(vaultRoot?.trim() ?? '').replace(/\\+$/, '');
  return root === '' ? null : root;
}

function isWithinViewRoot(value: string, root: string): boolean {
  const lower = value.toLowerCase();
  const prefix = root.toLowerCase();
  return lower === prefix || lower.startsWith(`${prefix}\\`);
}

function outsideMessage(root: string | null): string {
  const where = root ? ` ${root}` : '';
  return `That path is not inside the vault view${where}. Enter the folder inside the vault, for example ${EXAMPLE_FOLDER}.`;
}

function rejected(error: string): FolderNormalizeResult {
  return { ok: false, error };
}

function isDotSegment(segment: string): boolean {
  return segment === '.' || segment === '..';
}

function hasEdgeSpaceOrDot(segment: string): boolean {
  return segment !== segment.trim() || segment.endsWith('.');
}

export function vaultFolderKey(path: string): string {
  return path.toLowerCase();
}

export function isWithinFolder(folder: string, parent: string): boolean {
  return vaultFolderKey(folder).startsWith(`${vaultFolderKey(parent)}\\`);
}

export function normalizeVaultFolder(
  input: string,
  vaultRoot: string | null,
): FolderNormalizeResult {
  const trimmed = input.trim();
  if (trimmed === '') return rejected(MESSAGES.empty);
  if (hasControlCharacter(trimmed)) return rejected(MESSAGES.control);
  if (hasNonAsciiCharacter(trimmed)) return rejected(MESSAGES.nonAscii);
  if (trimmed.length > MAX_PATH_LENGTH) return rejected(MESSAGES.tooLong);

  const root = viewRootPrefix(vaultRoot);
  const slashed = toBackslashes(trimmed);
  const relative =
    root !== null && isWithinViewRoot(slashed, root) ? slashed.slice(root.length) : slashed;
  if (BACKSLASHES_ONLY.test(relative)) return rejected(MESSAGES.rootOnly);
  // Checked before repeated separators are collapsed, so \\server\share is refused rather than read as \server\share.
  if (ABSOLUTE_PATH.test(relative)) return rejected(outsideMessage(root));

  const rooted = relative.startsWith('\\') ? relative : `\\${relative}`;
  const folder = rooted.replace(/\\{2,}/g, '\\').replace(/\\$/, '');
  if (ILLEGAL_CHARACTER.test(folder) || folder.split('\\').some(isDotSegment)) {
    return rejected(MESSAGES.illegal);
  }
  if (folder.slice(1).split('\\').some(hasEdgeSpaceOrDot)) return rejected(MESSAGES.edgeSpace);
  return { ok: true, path: folder, converted: relative !== slashed };
}

export function splitVaultDraft(
  draft: string,
  vaultRoot: string | null,
): { parent: string; prefix: string } | null {
  const slashed = toBackslashes(draft.trimStart());
  if (slashed === '') return { parent: '\\', prefix: '' };
  if (hasControlCharacter(slashed) || hasNonAsciiCharacter(slashed)) return null;

  const root = viewRootPrefix(vaultRoot);
  const relative =
    root !== null && isWithinViewRoot(slashed, root) ? slashed.slice(root.length) : slashed;
  if (ABSOLUTE_PATH.test(relative)) return null;

  const rooted = (relative.startsWith('\\') ? relative : `\\${relative}`).replace(/\\{2,}/g, '\\');
  const separator = rooted.lastIndexOf('\\');
  const parent = rooted.slice(0, separator) || '\\';
  const prefix = rooted.slice(separator + 1);
  if (ILLEGAL_CHARACTER.test(rooted) || rooted.split('\\').some(isDotSegment)) return null;
  if (parent.slice(1).split('\\').some(hasEdgeSpaceOrDot)) return null;
  return { parent, prefix };
}

function buildNotice(parts: {
  input: string;
  converted: boolean;
  path: string;
  replaced: string[];
}): string | null {
  const notices: string[] = [];
  if (parts.converted) notices.push(`Converted ${parts.input.trim()} to ${parts.path}.`);
  if (parts.replaced.length > 0) {
    notices.push(`Replaced ${parts.replaced.join(', ')} with ${parts.path}, which covers them.`);
  }
  return notices.length > 0 ? notices.join(' ') : null;
}

export function addApprovedFolder(
  folders: string[],
  input: string,
  vaultRoot: string | null,
): AddFolderResult {
  const normalized = normalizeVaultFolder(input, vaultRoot);
  if (!normalized.ok) return { ok: false, error: normalized.error, info: false };
  const { path } = normalized;

  const existing = folders.find((folder) => vaultFolderKey(folder) === vaultFolderKey(path));
  if (existing !== undefined) {
    return { ok: false, error: MESSAGES.duplicate(existing), info: false };
  }
  const parent = folders.find((folder) => isWithinFolder(path, folder));
  if (parent !== undefined) {
    return { ok: false, error: MESSAGES.covered(path, parent), info: true };
  }

  const replaced = folders.filter((folder) => isWithinFolder(folder, path));
  const kept = folders.filter((folder) => !isWithinFolder(folder, path));
  if (kept.length >= MAX_APPROVED_FOLDERS) return { ok: false, error: MESSAGES.limit, info: false };

  return {
    ok: true,
    folders: [...kept, path],
    added: path,
    notice: buildNotice({ input, converted: normalized.converted, path, replaced }),
  };
}

export function removeApprovedFolder(folders: string[], path: string): string[] {
  return folders.filter((folder) => vaultFolderKey(folder) !== vaultFolderKey(path));
}

function isPdmTool(tool: ToolConfig): boolean {
  return tool.tool_type === 'solidworks_pdm';
}

function resolveIndexState(status: PdmIndexStatusResponse | null): PdmLinkState {
  if (!status) return 'loading';
  const job = status.current_job;
  if (job && ACTIVE_INDEX_JOB_STATES.includes(job.status)) return 'indexing';
  if (job?.status === 'failed') return 'index_failed';
  if (status.document_count === 0) return status.last_indexed ? 'index_empty' : 'never_indexed';
  return 'linked_ready';
}

export function resolveLinkState(input: PdmLinkStateInput): PdmLinkState {
  if (input.loading) return 'loading';
  if (input.loadError !== null) return 'load_failed';
  const pdmTools = input.tools.filter(isPdmTool);
  if (!input.linkedToolId) return pdmTools.length === 0 ? 'no_tools' : 'none_linked';
  const linked = pdmTools.find((tool) => tool.id === input.linkedToolId);
  if (!linked) return 'linked_missing';
  if (!linked.enabled) return 'linked_disabled';
  return resolveIndexState(input.indexStatus);
}

export function findMatchingView(
  views: PdmViewFacts[],
  database: string | null | undefined,
): PdmViewFacts | null {
  if (!database) return null;
  const key = vaultFolderKey(database);
  return views.find((view) => vaultFolderKey(view.vault) === key) ?? null;
}

export function findLinkedVaultStatus(
  hostStatus: SolidworksHostStatus | null,
  pdmToolId: string | null | undefined,
): SolidworksPdmLinkedVaultStatus | null {
  if (!pdmToolId) return null;
  const pdm = hostStatus?.pdm;
  return (
    pdm?.linked_vaults?.find((entry) => entry.pdm_tool_id === pdmToolId) ??
    (pdm?.linked?.pdm_tool_id === pdmToolId ? pdm.linked : null)
  );
}

export function resolveMachineState(
  hostStatus: SolidworksHostStatus | null,
  database: string | null | undefined,
  pdmToolId?: string | null,
): PdmMachineState {
  const pdm = hostStatus?.running ? hostStatus.pdm : null;
  if (!pdm || !database) return 'unknown';
  if (!pdm.client_installed) return 'client_missing';
  if (pdm.views.length === 0) return 'no_views';
  const view = findMatchingView(pdm.views, database);
  if (view === null) return 'vault_mismatch';
  const entry = findLinkedVaultStatus(hostStatus, pdmToolId);
  if (view.logged_in || entry?.logged_in) return 'ready';
  switch (entry?.problem) {
    case 'login_failed':
      return 'login_failed';
    case 'busy':
      return 'pdm_busy';
    case 'timeout':
      return 'pdm_timeout';
    case 'view_missing':
      return 'vault_mismatch';
    case 'client_missing':
      return 'client_missing';
    case 'not_checked':
      return 'not_checked';
    case 'error':
      return 'check_failed';
    default:
      return 'logged_out';
  }
}

export function machineStateFromError(
  error: PdmApiError | null | undefined,
): PdmMachineState | null {
  if (error?.code === 'operation_timeout') return 'pdm_timeout';
  if (error?.code !== 'pdm_unavailable') return null;
  switch (error.reason) {
    case 'login_failed':
      return 'login_failed';
    case 'busy':
      return 'pdm_busy';
    case 'view_missing':
      return 'vault_mismatch';
    case 'client_missing':
      return 'client_missing';
    default:
      return null;
  }
}

export function isLoginProblem(state: PdmMachineState): boolean {
  return ['logged_out', 'login_failed', 'pdm_busy', 'pdm_timeout'].includes(state);
}

export function getPdmLinkRelations(tools: ToolConfig[]): PdmLinkRelation[] {
  return tools.flatMap((tool) => {
    if (tool.tool_type !== 'solidworks') return [];
    const config = tool.connection_config as Partial<SolidworksConnectionConfig>;
    return normalizePdmLinks(config, tool.allow_write).map((link) => ({
      solidworksToolId: tool.id,
      solidworksToolName: tool.name,
      solidworksEnabled: tool.enabled,
      pdmToolId: link.pdm_tool_id,
      allowWrite: Boolean(tool.allow_write && link.allow_write),
      approvedFolderCount: link.approved_folders.length,
    }));
  });
}

export function normalizePdmLinks(
  config: Partial<SolidworksConnectionConfig> | null | undefined,
  fallbackAllowWrite = false,
): SolidworksPdmLinkConfig[] {
  if (Array.isArray(config?.pdm_links)) {
    return config.pdm_links
      .filter((link) => Boolean(link.pdm_tool_id))
      .map((link) => ({
        pdm_tool_id: link.pdm_tool_id,
        allow_write: Boolean(link.allow_write),
        approved_folders: link.approved_folders ?? [],
      }));
  }
  return config?.pdm_tool_id
    ? [
        {
          pdm_tool_id: config.pdm_tool_id,
          allow_write: fallbackAllowWrite,
          approved_folders: config.pdm_approved_folders ?? [],
        },
      ]
    : [];
}

export function formatPdmSchedule(intervalHours: number | null | undefined): string {
  if (!intervalHours) return 'Manual only';
  return intervalHours === 1 ? 'Every hour' : `Every ${intervalHours} hours`;
}
