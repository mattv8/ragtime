import { describe, expect, it } from 'vitest';
import type { SolidworksHostStatus } from '../api/solidworks';
import type { PdmIndexJob } from '../types/api';
import {
  IDLE_WRITE_CHECK,
  allowChangesBlockReason,
  describeAgentColumn,
  describeAgentNotice,
  describeVaultAccess,
  describeWriteCheck,
  indexProgress,
  isWriteVerified,
} from './solidworksPdmAccess';

const ctx = { vault: 'Vault', root: 'C:\\Vault', account: 'Agent', pdmUser: 'User' };
const verified = {
  ...IDLE_WRITE_CHECK,
  status: 'verified' as const,
  readyCount: 2,
  total: 3,
  readyFolders: ['\\A', '\\B'],
};

describe('vault access copy', () => {
  it.each([
    ['checking', 'Checking login to Vault…', null, 'disabled'],
    ['ready', 'Logged in as User', null, 'enabled'],
    [
      'logged_out',
      'Not logged in to Vault',
      'Log in to C:\\Vault once in File Explorer as Agent on the agent computer.',
      'enabled',
    ],
    [
      'login_failed',
      'Not logged in to Vault',
      'Log in to C:\\Vault once in File Explorer as Agent on the agent computer.',
      'enabled',
    ],
    [
      'pdm_busy',
      'PDM may be waiting for a login',
      "Check the agent computer's screen for a PDM login window. Answer it, then check again.",
      'enabled',
    ],
    [
      'pdm_timeout',
      "PDM didn't answer in time",
      "It may be waiting for a login. Check the agent computer's screen, then check again.",
      'enabled',
    ],
    ['client_missing', 'Login not checked', null, 'hidden'],
    ['vault_mismatch', 'Login not checked', null, 'hidden'],
    ['no_views', 'Login not checked', null, 'hidden'],
    ['unknown', 'Login not checked', null, 'hidden'],
  ] as const)('%s', (state, text, guidance, recheck) => {
    expect(describeVaultAccess(state, ctx)).toMatchObject({ text, guidance, recheck });
  });
  it('uses fallback names without a recheck note', () => {
    expect(describeVaultAccess('logged_out', { ...ctx, root: null, account: null }).guidance).toBe(
      "Open the vault view once in File Explorer as the agent's Windows account on the agent computer.",
    );
    expect(describeVaultAccess('ready', { ...ctx, pdmUser: null }).text).toBe(
      'Logged in as the PDM user',
    );
    expect(describeVaultAccess('pdm_busy', ctx)).not.toHaveProperty('recheckNote');
  });
});

describe('agent copy', () => {
  const agent = { vault: 'Vault', database: 'DB', clientVersion: '1' };
  it('describes each client and view state', () => {
    expect(describeAgentColumn('unknown', agent)).toMatchObject({
      client: { text: 'PDM client not checked' },
      view: { text: 'Not checked' },
    });
    expect(describeAgentColumn('client_missing', agent).client.text).toBe(
      'PDM client not installed',
    );
    expect(describeAgentColumn('no_views', agent).view.text).toBe('No vault view');
    expect(describeAgentColumn('vault_mismatch', agent).view).toMatchObject({
      text: 'No vault view for Vault',
      popover: 'Ragtime looks for a vault view whose vault name matches the database DB.',
    });
    expect(describeAgentColumn('ready', agent)).toMatchObject({
      client: { text: 'PDM client 1' },
      view: { text: 'Vault view Vault' },
    });
  });
  it.each([
    ['ssh_unreachable', "Ragtime can't reach the agent computer."],
    ['ssh_auth_failed', "Ragtime can't reach the agent computer."],
    ['host_not_running', "The SolidWorks agent isn't running. Start it in the agent panel above."],
    ['no_interactive_session', 'No one is signed in to Windows on the agent computer.'],
    ['internal_error', 'host message'],
    ['version_not_installed', 'host message'],
  ])('maps %s', (code, text) => {
    expect(
      describeAgentNotice({
        running: false,
        error: { code, message: 'host message' },
      } as SolidworksHostStatus)?.text,
    ).toBe(text);
  });
  it('hides notices when unloaded or running', () => {
    expect(describeAgentNotice(null)).toBeNull();
    expect(describeAgentNotice({ running: true } as SolidworksHostStatus)).toBeNull();
  });
  it('uses a nonempty fallback when an unknown error has no message', () => {
    expect(
      describeAgentNotice({
        running: false,
        error: { code: 'unknown', message: '' },
      } as SolidworksHostStatus)?.text,
    ).toBe('The SolidWorks agent status could not be checked.');
  });
});

describe('write access and progress', () => {
  it('describes every write check', () => {
    expect(describeWriteCheck(IDLE_WRITE_CHECK, null).text).toBe('');
    expect(describeWriteCheck({ ...verified, status: 'checking' }, null).text).toBe(
      'Checking write access…',
    );
    expect(describeWriteCheck(verified, null)).toMatchObject({
      text: 'Can add and check out in 2 of 3 top\u2011level folders',
      popover: '\\A\n\\B',
    });
    expect(describeWriteCheck({ ...verified, partial: true }, null).text).toBe(
      'Can add and check out in 2 of the first 50 top\u2011level folders',
    );
    expect(describeWriteCheck({ ...verified, rootReady: true }, null).text).toBe(
      'Can add and check out in the vault root',
    );
    expect(describeWriteCheck({ ...verified, total: 0 }, null).text).toBe(
      'Can add and check out in 2 approved folders',
    );
    expect(
      describeWriteCheck(
        { ...verified, readyFolders: Array.from({ length: 10 }, (_, i) => String(i)) },
        null,
      ).popover,
    ).toBe('0\n1\n2\n3\n4\n5\n6\n7\nand 2 more');
    expect(describeWriteCheck({ ...verified, status: 'none' }, null)).toMatchObject({
      text: 'No folder with add and check-out rights found',
      guidance:
        'Grant Add file and Check out to the PDM user in PDM Administration, then check again.',
    });
    expect(
      describeWriteCheck({ ...verified, status: 'error', error: 'failed' }, null),
    ).toMatchObject({ text: "Couldn't check write access", popover: 'failed' });
  });
  it('gates only enabling and gives a reason for each failure', () => {
    const base = {
      allowWrite: false,
      saved: true,
      access: 'ready' as const,
      write: IDLE_WRITE_CHECK,
      pdmUser: null,
    };
    expect(isWriteVerified('ready', verified)).toBe(true);
    expect(isWriteVerified('checking', verified)).toBe(false);
    expect(allowChangesBlockReason({ ...base, allowWrite: true })).toBeNull();
    expect(allowChangesBlockReason({ ...base, saved: false, allowWrite: true })).toBeNull();
    expect(allowChangesBlockReason({ ...base, saved: false, write: verified })).toBe(
      'Save the connection first to check write access.',
    );
    expect(allowChangesBlockReason({ ...base, saved: false, access: 'unknown' })).toBe(
      'Save the connection first to check write access.',
    );
    expect(allowChangesBlockReason({ ...base, write: verified })).toBeNull();
    expect(allowChangesBlockReason({ ...base, access: 'unknown' })).toBe(
      'Available after Ragtime confirms the vault login.',
    );
    expect(allowChangesBlockReason(base)).toBe('Available after the write check finishes.');
    expect(allowChangesBlockReason({ ...base, write: { ...verified, status: 'none' } })).toBe(
      'Available when the PDM user can add and check out in a folder.',
    );
    expect(allowChangesBlockReason({ ...base, write: { ...verified, status: 'error' } })).toBe(
      'Available after a successful write check.',
    );
  });
  it('counts skipped documents, rounds, clamps, and detects counting', () => {
    const job = { processed_documents: 1, skipped_documents: 1, total_documents: 3 } as PdmIndexJob;
    expect(indexProgress(job)).toEqual({
      done: 2,
      total: 3,
      unchanged: 1,
      percent: 67,
      counting: false,
    });
    expect(indexProgress({ ...job, total_documents: 1 }).percent).toBe(100);
    expect(indexProgress({ ...job, processed_documents: -4 }).percent).toBe(0);
    expect(indexProgress({ ...job, total_documents: 0 }).counting).toBe(true);
  });
});
