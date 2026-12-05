import { describe, expect, it } from 'vitest';
import type { SolidworksHostStatus } from '../api/solidworks';
import type { PdmIndexJob } from '../types/api';
import {
  IDLE_WRITE_CHECK,
  allowChangesBlockReason,
  describeAgentColumn,
  describeAgentNotice,
  describeReadFailure,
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
  it.each(['logged_out', 'login_failed', 'pdm_busy', 'pdm_timeout'] as const)(
    'directs review guidance for %s to the SolidWorks PDM step',
    (state) => {
      const detail = describeVaultAccess(state, ctx);
      const review = describeVaultAccess(state, { ...ctx, backoff: true }, 'review');
      expect(review.guidance).toContain(
        'then go back to the SolidWorks PDM step and use Check again.',
      );
      expect(detail.guidance).toContain('then check again.');
      if (state !== 'pdm_busy') {
        expect(review.guidance).toContain('Automatic checks are paused for up to 10 minutes.');
        expect(review.popover).toContain(
          'Go back to the SolidWorks PDM step and use Check again to try right away.',
        );
      }
    },
  );
  it('directs review guidance without a view root', () => {
    expect(describeVaultAccess('logged_out', { ...ctx, root: null }, 'review').guidance).toBe(
      'Open the vault view once in File Explorer as Agent on the agent computer, then go back to the SolidWorks PDM step and use Check again.',
    );
  });
  it.each([
    ['checking', 'Checking login to Vault…', null, 'disabled'],
    ['ready', 'Logged in as User', null, 'enabled'],
    [
      'logged_out',
      'Not logged in to Vault',
      'Log in to C:\\Vault once in File Explorer as Agent on the agent computer, then check again.',
      'enabled',
    ],
    [
      'login_failed',
      'Not logged in to Vault',
      'Log in to C:\\Vault once in File Explorer as Agent on the agent computer, then check again.',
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
    ['vault_mismatch', 'Login not checked', null, 'enabled'],
    ['no_views', 'Login not checked', null, 'enabled'],
    ['not_checked', 'Login not checked yet', null, 'enabled'],
    ['check_failed', "Couldn't check the login", null, 'enabled'],
    ['unknown', 'Login not checked', null, 'hidden'],
  ] as const)('%s', (state, text, guidance, recheck) => {
    expect(describeVaultAccess(state, ctx)).toMatchObject({ text, guidance, recheck });
  });
  it('uses fallback names without a recheck note', () => {
    expect(describeVaultAccess('logged_out', { ...ctx, root: null, account: null }).guidance).toBe(
      "Open the vault view once in File Explorer as the agent's Windows account on the agent computer, then check again.",
    );
    expect(describeVaultAccess('ready', { ...ctx, pdmUser: null }).text).toBe(
      'Logged in as the PDM user',
    );
    expect(describeVaultAccess('pdm_busy', ctx)).not.toHaveProperty('recheckNote');
  });
  it.each(['login_failed', 'logged_out', 'pdm_timeout'] as const)(
    'explains backoff for %s',
    (state) => {
      const plain = describeVaultAccess(state, ctx);
      const paused = describeVaultAccess(state, { ...ctx, backoff: true });
      expect(paused.guidance).toBe(
        `${plain.guidance} Automatic checks are paused for up to 10 minutes.`,
      );
      expect(paused.popover).toBe(
        "After a failed login, Ragtime stops trying this vault for 10 minutes so PDM isn't asked again and again. Refresh doesn't end the pause. Check again tries right away.",
      );
    },
  );
  it('explains unattempted and failed checks', () => {
    expect(describeVaultAccess('not_checked', ctx).popover).toBe(
      "Ragtime checks linked vaults one at a time and stopped when another vault was busy or didn't answer. Check again to check this vault now.",
    );
    expect(describeVaultAccess('check_failed', ctx).popover).toBe(
      'Check again. If it keeps failing, check the SolidWorks agent on the SolidWorks step.',
    );
  });
});

describe('agent copy', () => {
  const agent = { vault: 'Vault', database: 'DB', clientVersion: '1' };
  it('directs missing-view review guidance to the SolidWorks step', () => {
    expect(describeAgentColumn('no_views', agent, 'review').view.guidance).toBe(
      'Create a vault view with PDM View Setup on the agent computer, then go back to the SolidWorks step and use Check again.',
    );
    expect(describeAgentColumn('vault_mismatch', agent, 'review').view.guidance).toBe(
      'Create one with PDM View Setup on the agent computer, then go back to the SolidWorks step and use Check again.',
    );
  });
  it('describes each client and view state', () => {
    expect(describeAgentColumn('unknown', agent)).toMatchObject({
      client: { text: 'PDM client not checked' },
      view: { text: 'Not checked' },
    });
    expect(describeAgentColumn('client_missing', agent).client.text).toBe(
      'PDM client not installed',
    );
    expect(describeAgentColumn('no_views', agent).view.text).toBe('No vault view');
    expect(describeAgentColumn('no_views', agent).view.guidance).toBe(
      'Create a vault view with PDM View Setup on the agent computer, then go back to the SolidWorks step and use Check again.',
    );
    expect(describeAgentColumn('vault_mismatch', agent).view).toMatchObject({
      text: 'No vault view for Vault',
      popover: 'Ragtime looks for a vault view whose vault name matches the database DB.',
      guidance:
        'Create one with PDM View Setup on the agent computer, then go back to the SolidWorks step and use Check again.',
    });
    expect(describeAgentColumn('ready', agent)).toMatchObject({
      client: { text: 'PDM client 1' },
      view: { text: 'Vault view Vault' },
    });
  });
  it.each([
    ['ssh_unreachable', "Ragtime can't reach the agent computer."],
    ['ssh_auth_failed', "Ragtime can't sign in to the agent computer over SSH."],
    ['host_not_running', "The SolidWorks agent isn't running. Start it on the SolidWorks step."],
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
  it('describes SSH authentication, desktop session, and missing client', () => {
    expect(
      describeAgentNotice({
        running: false,
        error: { code: 'ssh_auth_failed', message: '' },
      } as SolidworksHostStatus)?.popover,
    ).toBe('Check the SSH credentials on the SolidWorks step.');
    expect(
      describeAgentNotice({
        running: false,
        error: { code: 'no_interactive_session', message: '' },
      } as SolidworksHostStatus)?.popover,
    ).toBe(
      "PDM needs a signed-in Windows desktop. Sign in as the agent's Windows account, then refresh the agent on the SolidWorks step.",
    );
    expect(
      describeAgentNotice({
        running: true,
        pdm: { client_installed: false },
      } as SolidworksHostStatus),
    ).toEqual({
      code: 'client_missing',
      tone: 'warning',
      text: "The PDM client isn't installed on the agent computer.",
      popover: null,
    });
  });
});

describe('write access and progress', () => {
  it('directs read and write review guidance to the SolidWorks PDM step', () => {
    expect(describeReadFailure(null, 'review').guidance).toBe(
      'Grant Read file contents to the PDM user in PDM Administration, then go back to the SolidWorks PDM step and use Check again.',
    );
    expect(describeWriteCheck({ ...verified, status: 'none' }, null, 'review').guidance).toBe(
      'Grant Add file and Check out to the PDM user in PDM Administration, then go back to the SolidWorks PDM step and use Check again.',
    );
  });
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
    expect(describeWriteCheck({ ...verified, total: 0, readyCount: 1 }, null).text).toBe(
      'Can add and check out in 1 approved folder',
    );
    expect(
      describeWriteCheck(
        { ...verified, readyFolders: Array.from({ length: 10 }, (_, i) => String(i)) },
        null,
      ).popover,
    ).toBe('0\n1\n2\n3\n4\n5\n6\n7\nand 2 more');
    expect(describeWriteCheck({ ...verified, status: 'none' }, null)).toMatchObject({
      text: 'No folder with add and check-out rights',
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
      'Available after you save the connection.',
    );
    expect(allowChangesBlockReason({ ...base, saved: false, access: 'unknown' })).toBe(
      'Available after you save the connection.',
    );
    expect(allowChangesBlockReason({ ...base, write: verified })).toBeNull();
    expect(isWriteVerified('ready', verified, false)).toBe(false);
    expect(allowChangesBlockReason({ ...base, readable: false, write: verified })).toBe(
      'Available when the PDM user can read the vault.',
    );
    expect(allowChangesBlockReason({ ...base, readable: false, pdmUser: 'Alice' })).toBe(
      'Available when Alice can read the vault.',
    );
    expect(allowChangesBlockReason({ ...base, readable: false, allowWrite: true })).toBeNull();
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
  it('describes read failure for named and unknown users', () => {
    expect(describeReadFailure(null)).toEqual({
      tone: 'warning',
      text: 'Cannot read the vault',
      popover: null,
      guidance: 'Grant Read file contents to the PDM user in PDM Administration, then check again.',
    });
    expect(describeReadFailure('Alice').guidance).toBe(
      'Grant Read file contents to Alice in PDM Administration, then check again.',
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
