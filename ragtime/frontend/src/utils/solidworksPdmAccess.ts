import type {
  PdmAccessError,
  PdmAccessRight,
  PdmApiError,
  PdmFileAccessResponse,
  SolidworksHostStatus,
} from '../api/solidworks';
import type { PdmIndexJob } from '../types/api';
import type { PdmMachineState } from './solidworksPdmLink';

export type WriteCheckStatus = 'idle' | 'checking' | 'verified' | 'none' | 'error';

export interface WriteCheckState {
  status: WriteCheckStatus;
  readyCount: number;
  total: number;
  partial: boolean;
  readyFolders: string[];
  rootReady: boolean;
  error: string | null;
  errorInfo: PdmApiError | null;
}

export const IDLE_WRITE_CHECK: WriteCheckState = {
  status: 'idle',
  readyCount: 0,
  total: 0,
  partial: false,
  readyFolders: [],
  rootReady: false,
  error: null,
  errorInfo: null,
};

export type VaultAccessState = PdmMachineState | 'checking';

export interface CheckCopy {
  tone: 'success' | 'warning' | 'muted';
  text: string;
  popover: string | null;
}

export type FileAccessStatus = 'idle' | 'checking' | 'done' | 'error';
export interface FileAccessState {
  status: FileAccessStatus;
  result: PdmFileAccessResponse | null;
  error: string | null;
}
export const IDLE_FILE_ACCESS: FileAccessState = { status: 'idle', result: null, error: null };
export const ACCESS_RIGHT_LABELS: Record<PdmAccessRight, string> = {
  read_file_contents: 'Read file contents',
  check_out_file: 'Check out file',
  add_or_rename_file: 'Add or rename file',
  show_working_versions: 'Show working versions of files',
  add_or_rename_folder: 'Add or rename folder',
};

export function describeAccessError(error: PdmAccessError, pdmUser: string | null): string {
  switch (error.code) {
    case 'pdm_admin_login_failed':
      return 'PDM refused the administrator login. Check the user name and password, and that the account may log in to this vault.';
    case 'pdm_admin_not_authorized':
      return "This account can't manage users and permissions. Use an account with Can administrate users.";
    case 'host_busy':
      return 'The SolidWorks agent is busy with a script or another permission change. Try again in a minute.';
    case 'plan_changed':
    case 'write_scope_changed':
      return 'The vault changed since the preview. Preview again.';
    case 'outcome_unknown':
      return 'The change may be partly applied. Preview again to see what is in place.';
    case 'write_scope_not_acknowledged':
      return 'Confirm that you understand the changes may reach beyond the approved folders.';
    case 'tool_disabled':
      return 'Enable the SolidWorks tool before fixing access.';
    case 'pdm_link_not_saved':
      return 'Save the PDM link before fixing access.';
    case 'apply_failed':
      if (typeof error.member_added !== 'boolean') return error.message;
      return `${error.message} ${pdmUser ?? 'The PDM user'} was ${error.member_added ? '' : 'not '}added to the group.`;
    default:
      return error.message;
  }
}

export function describeFileAccess(state: FileAccessState, pdmUser: string | null): CheckCopy {
  const base: CheckCopy = { tone: 'muted', text: '', popover: null };
  if (state.status === 'idle') return base;
  if (state.status === 'checking') return { ...base, text: 'Checking file access…' };
  if (state.status === 'error')
    return { tone: 'warning', text: "Couldn't check file access", popover: state.error };
  const result = state.result;
  if (!result) return base;
  if (result.error) {
    if (result.error.code === 'no_index')
      return {
        ...base,
        text: 'File access not checked yet',
        popover: 'The search index has no files to test yet.',
      };
    if (result.error.code === 'host_update_required')
      return {
        ...base,
        text: 'Update the agent to check file access',
        popover: result.error.message,
      };
    return { tone: 'warning', text: "Couldn't check file access", popover: result.error.message };
  }
  const { readable, denied, unknown } = result.summary;
  const tested = readable + denied;
  if (denied) {
    const folders = result.folders
      .filter((folder) => folder.status === 'denied')
      .map((folder) => folder.folder);
    const shown = folders.slice(0, 8);
    if (folders.length > 8) shown.push(`and ${folders.length - 8} more`);
    return {
      tone: 'warning',
      text: `Can't see files in ${denied} of ${tested} ${tested === 1 ? 'folder' : 'folders'}`,
      popover: shown.join('\n'),
    };
  }
  if (!tested)
    return {
      ...base,
      text: 'File access not known',
      popover: 'Ragtime found no file it could test in these folders.',
    };
  return {
    tone: 'success',
    text: `Can see files in all ${tested} checked ${tested === 1 ? 'folder' : 'folders'}`,
    popover: `Ragtime looked up one or two indexed files in each top-level folder as ${pdmUser ?? result.user ?? 'the PDM user'}.${unknown ? ` ${unknown} ${unknown === 1 ? 'folder had' : 'folders had'} no file to test.` : ''}`,
  };
}

export function fileAccessDenied(state: FileAccessState): boolean {
  return (state.result?.summary.denied ?? 0) > 0;
}

export function shouldOfferFix(input: {
  saved: boolean;
  access: VaultAccessState;
  unreadable: boolean;
  denied: boolean;
  writeNone: boolean;
}): boolean {
  return (
    input.saved && input.access === 'ready' && (input.unreadable || input.denied || input.writeNone)
  );
}

export function describeFixGuidance(input: {
  unreadable: boolean;
  denied: boolean;
  writeNone: boolean;
  pdmUser: string | null;
}): string | null {
  const { unreadable, denied, writeNone } = input;
  if (!unreadable && !denied && !writeNone) return null;
  const user = input.pdmUser ?? 'the PDM user';
  let rights: string;
  if (Number(unreadable) + Number(denied) + Number(writeNone) > 1)
    rights = 'the missing read and write rights';
  else if (unreadable) rights = 'Read file contents on the vault root';
  else if (denied)
    rights =
      'Read file contents and Show working versions of files on those folders and Read file contents on their workflow states';
  else rights = 'Add file and Check out in an approved folder and its first workflow state';
  return `Use Fix access, or in PDM Administration grant ${user} ${rights}. Then check again.`;
}

export interface AccessCopy extends CheckCopy {
  guidance: string | null;
  recheck: 'enabled' | 'disabled' | 'hidden';
}

type GuidancePlace = 'detail' | 'review';

function guidanceForPlace(
  text: string,
  place: GuidancePlace,
  step: 'SolidWorks PDM' | 'SolidWorks' = 'SolidWorks PDM',
): string {
  return place === 'review' || step === 'SolidWorks'
    ? `${text}, then go back to the ${step} step and use Check again.`
    : `${text}, then check again.`;
}

export function describeVaultAccess(
  state: VaultAccessState,
  ctx: {
    vault: string;
    root: string | null;
    account: string | null;
    pdmUser: string | null;
    backoff?: boolean;
  },
  place: GuidancePlace = 'detail',
): AccessCopy {
  const backoff = ctx.backoff
    ? {
        popover:
          "After a failed login, Ragtime stops trying this vault for 10 minutes so PDM isn't asked again and again. Refresh doesn't end the pause. " +
          (place === 'review'
            ? 'Go back to the SolidWorks PDM step and use Check again to try right away.'
            : 'Check again tries right away.'),
        suffix: ' Automatic checks are paused for up to 10 minutes.',
      }
    : { popover: null, suffix: '' };
  const base: AccessCopy = {
    tone: 'muted',
    text: 'Login not checked',
    popover: null,
    guidance: null,
    recheck: 'hidden',
  };
  switch (state) {
    case 'checking':
      return { ...base, text: `Checking login to ${ctx.vault}…`, recheck: 'disabled' };
    case 'ready':
      return {
        ...base,
        tone: 'success',
        text: `Logged in as ${ctx.pdmUser ?? 'the PDM user'}`,
        recheck: 'enabled',
      };
    case 'logged_out':
    case 'login_failed':
      return {
        ...base,
        tone: 'warning',
        text: `Not logged in to ${ctx.vault}`,
        guidance:
          guidanceForPlace(
            ctx.root
              ? `Log in to ${ctx.root} once in File Explorer as ${ctx.account ?? "the agent's Windows account"} on the agent computer`
              : `Open the vault view once in File Explorer as ${ctx.account ?? "the agent's Windows account"} on the agent computer`,
            place,
          ) + backoff.suffix,
        popover: backoff.popover,
        recheck: 'enabled',
      };
    case 'pdm_busy':
      return {
        ...base,
        tone: 'warning',
        text: 'PDM may be waiting for a login',
        guidance: guidanceForPlace(
          "Check the agent computer's screen for a PDM login window. Answer it",
          place,
        ),
        recheck: 'enabled',
      };
    case 'pdm_timeout':
      return {
        ...base,
        tone: 'warning',
        text: "PDM didn't answer in time",
        guidance:
          guidanceForPlace(
            "It may be waiting for a login. Check the agent computer's screen",
            place,
          ) + backoff.suffix,
        popover: backoff.popover,
        recheck: 'enabled',
      };
    case 'not_checked':
      return {
        ...base,
        text: 'Login not checked yet',
        recheck: 'enabled',
        popover:
          "Ragtime checks linked vaults one at a time and stopped when another vault was busy or didn't answer. " +
          (place === 'review'
            ? 'Go to the SolidWorks PDM step and use Check again to check this vault now.'
            : 'Check again to check this vault now.'),
      };
    case 'check_failed':
      return {
        ...base,
        tone: 'warning',
        text: "Couldn't check the login",
        recheck: 'enabled',
        popover:
          (place === 'review'
            ? 'Go to the SolidWorks PDM step and use Check again.'
            : 'Check again.') +
          ' If it keeps failing, check the SolidWorks agent on the SolidWorks step.',
      };
    case 'vault_mismatch':
    case 'no_views':
      return { ...base, recheck: 'enabled' };
    default:
      return base;
  }
}

export function describeAgentColumn(
  state: PdmMachineState,
  ctx: { vault: string; database: string; clientVersion: string | null },
  place: GuidancePlace = 'detail',
): { client: CheckCopy; view: CheckCopy & { guidance: string | null } } {
  const muted = (text: string): CheckCopy => ({ tone: 'muted', text, popover: null });
  if (state === 'unknown')
    return {
      client: muted('PDM client not checked'),
      view: { ...muted('Not checked'), guidance: null },
    };
  if (state === 'client_missing')
    return {
      client: { tone: 'warning', text: 'PDM client not installed', popover: null },
      view: { ...muted('Not checked'), guidance: null },
    };
  const client: CheckCopy = {
    tone: 'success',
    text: ctx.clientVersion ? `PDM client ${ctx.clientVersion}` : 'PDM client',
    popover: null,
  };
  if (state === 'no_views')
    return {
      client,
      view: {
        tone: 'warning',
        text: 'No vault view',
        popover: null,
        guidance: guidanceForPlace(
          'Create a vault view with PDM View Setup on the agent computer',
          place,
          'SolidWorks',
        ),
      },
    };
  if (state === 'vault_mismatch')
    return {
      client,
      view: {
        tone: 'warning',
        text: `No vault view for ${ctx.vault}`,
        popover: `Ragtime looks for a vault view whose vault name matches the database ${ctx.database}.`,
        guidance: guidanceForPlace(
          'Create one with PDM View Setup on the agent computer',
          place,
          'SolidWorks',
        ),
      },
    };
  return {
    client,
    view: { tone: 'success', text: `Vault view ${ctx.vault}`, popover: null, guidance: null },
  };
}

export interface AgentNotice {
  code: string;
  tone: 'warning' | 'error';
  text: string;
  popover: string | null;
}

export function describeAgentNotice(hostStatus: SolidworksHostStatus | null): AgentNotice | null {
  if (!hostStatus) return null;
  if (hostStatus.running)
    return hostStatus.pdm?.client_installed === false
      ? {
          code: 'client_missing',
          tone: 'warning',
          text: "The PDM client isn't installed on the agent computer.",
          popover: null,
        }
      : null;
  const code = hostStatus.error?.code ?? 'host_not_running';
  if (code === 'ssh_unreachable')
    return {
      code,
      tone: 'error',
      text: "Ragtime can't reach the agent computer.",
      popover: 'Check that the computer is on and reachable over SSH from Ragtime.',
    };
  if (code === 'ssh_auth_failed')
    return {
      code,
      tone: 'error',
      text: "Ragtime can't sign in to the agent computer over SSH.",
      popover: 'Check the SSH credentials on the SolidWorks step.',
    };
  if (code === 'host_not_running')
    return {
      code,
      tone: 'warning',
      text: "The SolidWorks agent isn't running. Start it on the SolidWorks step.",
      popover: null,
    };
  if (code === 'no_interactive_session')
    return {
      code,
      tone: 'warning',
      text: 'No one is signed in to Windows on the agent computer.',
      popover:
        "PDM needs a signed-in Windows desktop. Sign in as the agent's Windows account, then refresh the agent on the SolidWorks step.",
    };
  return {
    code,
    tone: 'error',
    text: hostStatus.error?.message || 'The SolidWorks agent status could not be checked.',
    popover: null,
  };
}

export function describeReadFailure(
  pdmUser: string | null,
  place: GuidancePlace = 'detail',
): CheckCopy & { guidance: string } {
  return {
    tone: 'warning',
    text: 'Cannot read the vault',
    popover: null,
    guidance: guidanceForPlace(
      `Grant Read file contents to ${pdmUser ?? 'the PDM user'} in PDM Administration`,
      place,
    ),
  };
}

export function describeWriteCheck(
  write: WriteCheckState,
  pdmUser: string | null,
  place: GuidancePlace = 'detail',
): CheckCopy & { guidance: string | null } {
  const base = { tone: 'muted' as const, text: '', popover: null, guidance: null };
  if (write.status === 'idle') return base;
  if (write.status === 'checking') return { ...base, text: 'Checking write access…' };
  if (write.status === 'none')
    return {
      ...base,
      tone: 'warning',
      text: 'No folder with add and check-out rights',
      guidance: guidanceForPlace(
        `Grant Add file and Check out to ${pdmUser ?? 'the PDM user'} in PDM Administration`,
        place,
      ),
    };
  if (write.status === 'error')
    return { ...base, tone: 'warning', text: "Couldn't check write access", popover: write.error };
  const scope = write.rootReady
    ? 'in the vault root'
    : write.total === 0
      ? `in ${write.readyCount} approved ${write.readyCount === 1 ? 'folder' : 'folders'}`
      : write.partial
        ? `in ${write.readyCount} of the first 50 top\u2011level folders`
        : `in ${write.readyCount} of ${write.total} top\u2011level folders`;
  const text = `Folder rights OK ${scope}`;
  const folders = write.readyFolders.slice(0, 8);
  if (write.readyFolders.length > 8) folders.push(`and ${write.readyFolders.length - 8} more`);
  return {
    ...base,
    tone: 'success',
    text,
    guidance: 'Workflow-state permissions were not checked.',
    popover: folders.length ? folders.join('\n') : null,
  };
}

export function isWriteVerified(
  access: VaultAccessState,
  write: WriteCheckState,
  readable = true,
): boolean {
  return readable && access === 'ready' && write.status === 'verified';
}

export function allowChangesBlockReason(input: {
  allowWrite: boolean;
  saved: boolean;
  access: VaultAccessState;
  write: WriteCheckState;
  pdmUser: string | null;
  readable?: boolean;
}): string | null {
  if (input.allowWrite) return null;
  if (!input.saved) return 'Available after you save the connection.';
  if (input.readable === false)
    return `Available when ${input.pdmUser ?? 'the PDM user'} can read the vault.`;
  if (isWriteVerified(input.access, input.write, input.readable)) return null;
  if (input.access !== 'ready') return 'Available after Ragtime confirms the vault login.';
  if (input.write.status === 'idle' || input.write.status === 'checking')
    return 'Available after the write check finishes.';
  if (input.write.status === 'none')
    return `Available when ${input.pdmUser ?? 'the PDM user'} can add and check out in a folder.`;
  return 'Available after a successful write check.';
}

export interface IndexProgress {
  done: number;
  total: number;
  unchanged: number;
  percent: number;
  counting: boolean;
}

export function indexProgress(job: PdmIndexJob): IndexProgress {
  const done = job.processed_documents + job.skipped_documents;
  const total = job.total_documents;
  return {
    done,
    total,
    unchanged: job.skipped_documents,
    percent: total > 0 ? Math.max(0, Math.min(100, Math.round((done / total) * 100))) : 0,
    counting: total === 0,
  };
}
