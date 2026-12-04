import type { PdmApiError, SolidworksHostStatus } from '../api/solidworks';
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

export interface AccessCopy extends CheckCopy {
  guidance: string | null;
  recheck: 'enabled' | 'disabled' | 'hidden';
}

export function describeVaultAccess(
  state: VaultAccessState,
  ctx: { vault: string; root: string | null; account: string | null; pdmUser: string | null },
): AccessCopy {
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
        guidance: ctx.root
          ? `Log in to ${ctx.root} once in File Explorer as ${ctx.account ?? "the agent's Windows account"} on the agent computer.`
          : `Open the vault view once in File Explorer as ${ctx.account ?? "the agent's Windows account"} on the agent computer.`,
        recheck: 'enabled',
      };
    case 'pdm_busy':
      return {
        ...base,
        tone: 'warning',
        text: 'PDM may be waiting for a login',
        guidance:
          "Check the agent computer's screen for a PDM login window. Answer it, then check again.",
        recheck: 'enabled',
      };
    case 'pdm_timeout':
      return {
        ...base,
        tone: 'warning',
        text: "PDM didn't answer in time",
        guidance:
          "It may be waiting for a login. Check the agent computer's screen, then check again.",
        recheck: 'enabled',
      };
    default:
      return base;
  }
}

export function describeAgentColumn(
  state: PdmMachineState,
  ctx: { vault: string; database: string; clientVersion: string | null },
): { client: CheckCopy; view: CheckCopy } {
  const muted = (text: string): CheckCopy => ({ tone: 'muted', text, popover: null });
  if (state === 'unknown')
    return { client: muted('PDM client not checked'), view: muted('Not checked') };
  if (state === 'client_missing')
    return {
      client: { tone: 'warning', text: 'PDM client not installed', popover: null },
      view: muted('Not checked'),
    };
  const client: CheckCopy = {
    tone: 'success',
    text: ctx.clientVersion ? `PDM client ${ctx.clientVersion}` : 'PDM client',
    popover: null,
  };
  if (state === 'no_views')
    return { client, view: { tone: 'warning', text: 'No vault view', popover: null } };
  if (state === 'vault_mismatch')
    return {
      client,
      view: {
        tone: 'warning',
        text: `No vault view for ${ctx.vault}`,
        popover: `Ragtime looks for a vault view whose vault name matches the database ${ctx.database}.`,
      },
    };
  return { client, view: { tone: 'success', text: `Vault view ${ctx.vault}`, popover: null } };
}

export interface AgentNotice {
  code: string;
  tone: 'warning' | 'error';
  text: string;
  popover: string | null;
}

export function describeAgentNotice(hostStatus: SolidworksHostStatus | null): AgentNotice | null {
  if (!hostStatus || hostStatus.running) return null;
  const code = hostStatus.error?.code ?? 'host_not_running';
  if (code === 'ssh_unreachable' || code === 'ssh_auth_failed')
    return {
      code,
      tone: 'error',
      text: "Ragtime can't reach the agent computer.",
      popover: 'Check that the computer is on and reachable over SSH from Ragtime.',
    };
  if (code === 'host_not_running')
    return {
      code,
      tone: 'warning',
      text: "The SolidWorks agent isn't running. Start it in the agent panel above.",
      popover: null,
    };
  if (code === 'no_interactive_session')
    return {
      code,
      tone: 'warning',
      text: 'No one is signed in to Windows on the agent computer.',
      popover:
        "PDM needs a signed-in desktop session. Sign in as the agent's Windows account, then check again.",
    };
  return {
    code,
    tone: 'error',
    text: hostStatus.error?.message || 'The SolidWorks agent status could not be checked.',
    popover: null,
  };
}

export function describeWriteCheck(
  write: WriteCheckState,
  pdmUser: string | null,
): CheckCopy & { guidance: string | null } {
  const base = { tone: 'muted' as const, text: '', popover: null, guidance: null };
  if (write.status === 'idle') return base;
  if (write.status === 'checking') return { ...base, text: 'Checking write access…' };
  if (write.status === 'none')
    return {
      ...base,
      tone: 'warning',
      text: 'No folder with add and check-out rights found',
      guidance: `Grant Add file and Check out to ${pdmUser ?? 'the PDM user'} in PDM Administration, then check again.`,
    };
  if (write.status === 'error')
    return { ...base, tone: 'warning', text: "Couldn't check write access", popover: write.error };
  const text = write.rootReady
    ? 'Can add and check out in the vault root'
    : write.total === 0
      ? `Can add and check out in ${write.readyCount} approved folders`
      : write.partial
        ? `Can add and check out in ${write.readyCount} of the first 50 top\u2011level folders`
        : `Can add and check out in ${write.readyCount} of ${write.total} top\u2011level folders`;
  const folders = write.readyFolders.slice(0, 8);
  if (write.readyFolders.length > 8) folders.push(`and ${write.readyFolders.length - 8} more`);
  return { ...base, tone: 'success', text, popover: folders.length ? folders.join('\n') : null };
}

export function isWriteVerified(access: VaultAccessState, write: WriteCheckState): boolean {
  return access === 'ready' && write.status === 'verified';
}

export function allowChangesBlockReason(input: {
  allowWrite: boolean;
  saved: boolean;
  access: VaultAccessState;
  write: WriteCheckState;
  pdmUser: string | null;
}): string | null {
  if (input.allowWrite) return null;
  if (!input.saved) return 'Save the connection first to check write access.';
  if (isWriteVerified(input.access, input.write)) return null;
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
