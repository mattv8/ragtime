import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { solidworksApi } from '../api/solidworks';
import { SolidWorksPdmAccessGrant } from './SolidWorksPdmAccessGrant';

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

const plan = {
  vault: 'Vault',
  connected_user: 'user',
  admin_user: 'admin',
  group: { name: 'Ragtime access (user)', exists: false },
  write: false,
  write_activation: false,
  changes: [{ kind: 'add_member' as const, target: 'user', add: [], remove: [] }],
  unchanged: 0,
  notes: [],
  plan_hash: 'plan',
  applied: false,
  verified: null,
};
const props = {
  toolId: 'tool',
  pdmToolId: 'pdm',
  vault: 'Vault',
  pdmUser: 'user',
  windowsAccount: 'windows',
  changesOn: false,
  hostVersion: '0.7.0',
  hostKeyPinned: null,
  onClose: vi.fn(),
};

function expectPasswordAbsent() {
  expect(
    Array.from(document.querySelectorAll('input, textarea')).some(
      (element) => (element as HTMLInputElement).value === 'secret',
    ),
  ).toBe(false);
  expect(document.body.textContent).not.toContain('secret');
}

describe('SolidWorksPdmAccessGrant', () => {
  it.each([true, null])('does not show an unpinned warning for %s', (hostKeyPinned) => {
    render(<SolidWorksPdmAccessGrant {...props} hostKeyPinned={hostKeyPinned} />);
    expect(screen.queryByText(/SSH host key isn't pinned/)).toBeNull();
  });

  it('says when pinning could not be confirmed before the first send', () => {
    const { rerender } = render(<SolidWorksPdmAccessGrant {...props} hostKeyPinned={null} />);
    expect(
      screen.getByText(/couldn't confirm that the agent computer's SSH host key/),
    ).toBeTruthy();
    rerender(<SolidWorksPdmAccessGrant {...props} hostKeyPinned={true} />);
    expect(
      screen.queryByText(/couldn't confirm that the agent computer's SSH host key/),
    ).toBeNull();
  });

  it('shows the unpinned warning before preview and on review', async () => {
    vi.spyOn(solidworksApi, 'previewPdmAccess').mockResolvedValueOnce({
      plan,
      write_scope: null,
      error: null,
    });
    render(<SolidWorksPdmAccessGrant {...props} hostKeyPinned={false} />);
    expect(screen.getByText(/SSH host key isn't pinned/)).toBeTruthy();
    fireEvent.change(screen.getByLabelText('PDM administrator user name'), {
      target: { value: 'admin' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Preview changes' }));
    await screen.findByRole('button', { name: 'Apply 1 change' });
    expect(screen.getByText(/SSH host key isn't pinned/)).toBeTruthy();
  });

  it('shows an unpinned warning reported by the preview', async () => {
    vi.spyOn(solidworksApi, 'previewPdmAccess').mockResolvedValueOnce({
      plan,
      write_scope: null,
      host_key_pinned: false,
      error: null,
    });
    render(<SolidWorksPdmAccessGrant {...props} />);
    fireEvent.change(screen.getByLabelText('PDM administrator user name'), {
      target: { value: 'admin' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Preview changes' }));
    expect(await screen.findByText(/SSH host key isn't pinned/)).toBeTruthy();
  });

  it('keeps focus in the dialog while preview is pending', () => {
    vi.spyOn(solidworksApi, 'previewPdmAccess').mockImplementation(() => new Promise(() => {}));
    render(<SolidWorksPdmAccessGrant {...props} />);
    const user = screen.getByLabelText('PDM administrator user name') as HTMLInputElement;
    expect(user.type).toBe('text');
    expect(screen.getByRole('dialog').querySelector('[aria-live]')?.textContent).toBe('');
    fireEvent.change(user, { target: { value: 'admin' } });
    fireEvent.click(screen.getByRole('button', { name: 'Preview changes' }));
    expect(screen.getByRole('dialog').contains(document.activeElement)).toBe(true);
    expect(screen.getByText('Logging in to PDM and reading permissions…')).toBeTruthy();
  });

  it('labels the existing group and the vault root in the review', async () => {
    vi.spyOn(solidworksApi, 'previewPdmAccess').mockResolvedValueOnce({
      plan: {
        ...plan,
        group: { ...plan.group, exists: true },
        changes: [{ kind: 'folder', target: '\\', add: [], remove: [] }],
      },
      write_scope: null,
      error: null,
    });
    render(<SolidWorksPdmAccessGrant {...props} />);
    fireEvent.change(screen.getByLabelText('PDM administrator user name'), {
      target: { value: 'admin' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Preview changes' }));
    expect(
      (await screen.findByText(/Use the existing group/)).getAttribute('data-sw-access-change'),
    ).toBe('use_group');
    expect(screen.getByText('(vault root)')).toBeTruthy();
    expect(
      screen
        .getByText('(vault root)')
        .closest('[data-sw-access-change="folder"]')
        ?.getAttribute('data-sw-access-target'),
    ).toBe('\\');
  });

  it('explains grouped workflow counts', async () => {
    vi.spyOn(solidworksApi, 'previewPdmAccess').mockResolvedValueOnce({
      plan: {
        ...plan,
        changes: Array.from({ length: 4 }, (_, i) => ({
          kind: 'state' as const,
          target: `Workflow / ${i}`,
          add: [],
          remove: [],
        })),
      },
      write_scope: null,
      error: null,
    });
    render(<SolidWorksPdmAccessGrant {...props} />);
    fireEvent.change(screen.getByLabelText('PDM administrator user name'), {
      target: { value: 'admin' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Preview changes' }));
    expect(
      await screen.findByText('Workflow states are grouped; each state counts as one change.'),
    ).toBeTruthy();
    expect(screen.getByText(/Workflow \(4 states\)/).getAttribute('data-sw-access-target')).toBe(
      'Workflow',
    );
  });

  it('requires acknowledgment and sends the preview hashes on apply', async () => {
    vi.spyOn(solidworksApi, 'previewPdmAccess').mockResolvedValueOnce({
      plan,
      write_scope: { root: false, folders: [], complete: true, hash: 'scope' },
      error: null,
    });
    const apply = vi.spyOn(solidworksApi, 'applyPdmAccess').mockResolvedValueOnce({
      plan: { ...plan, applied: true, verified: true },
      write_scope: null,
      error: null,
    });
    render(<SolidWorksPdmAccessGrant {...props} />);
    fireEvent.change(screen.getByLabelText('PDM administrator user name'), {
      target: { value: 'admin' },
    });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Preview changes' }));
    const button = await screen.findByRole('button', { name: 'Apply 1 change' });
    expect((button as HTMLButtonElement).disabled).toBe(true);
    expect(button.getAttribute('aria-describedby')).toBe('sw-pdm-access-ack-hint-pdm');
    expect(screen.getByText('Tick the confirmation above to apply.')).toBeTruthy();
    fireEvent.click(screen.getByRole('checkbox'));
    expect((button as HTMLButtonElement).disabled).toBe(false);
    expect(button.hasAttribute('aria-describedby')).toBe(false);
    fireEvent.click(button);
    await waitFor(() =>
      expect(apply).toHaveBeenCalledWith(
        'tool',
        expect.objectContaining({
          plan_hash: 'plan',
          write_scope_hash: 'scope',
          admin_password: 'secret',
        }),
      ),
    );
    expect(await screen.findByText(/Access fixed/)).toBeTruthy();
    expect(screen.getByText('1 change applied.')).toBeTruthy();
    expect(
      screen.getByText(
        'File access and write access are checked again when you close this window.',
      ),
    ).toBeTruthy();
  });

  it('clears the password on back', async () => {
    vi.spyOn(solidworksApi, 'previewPdmAccess').mockResolvedValueOnce({
      plan,
      write_scope: null,
      error: null,
    });
    render(<SolidWorksPdmAccessGrant {...props} />);
    fireEvent.change(screen.getByLabelText('PDM administrator user name'), {
      target: { value: 'admin' },
    });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Preview changes' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Back' }));
    expect((screen.getByLabelText('Password') as HTMLInputElement).value).toBe('');
    expectPasswordAbsent();
  });

  it('closes the zero-change preview as applied', async () => {
    const close = vi.fn();
    vi.spyOn(solidworksApi, 'previewPdmAccess').mockResolvedValueOnce({
      plan: { ...plan, changes: [] },
      write_scope: null,
      error: null,
    });
    render(<SolidWorksPdmAccessGrant {...props} onClose={close} />);
    fireEvent.change(screen.getByLabelText('PDM administrator user name'), {
      target: { value: 'admin' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Preview changes' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Done' }));
    expect(close).toHaveBeenCalledWith(true);
  });

  it('preserves notes without claiming unread settings are correct', async () => {
    vi.spyOn(solidworksApi, 'previewPdmAccess').mockResolvedValueOnce({
      plan: { ...plan, changes: [], notes: ['Older write grants could not be listed.'] },
      write_scope: null,
      error: null,
    });
    render(<SolidWorksPdmAccessGrant {...props} />);
    fireEvent.change(screen.getByLabelText('PDM administrator user name'), {
      target: { value: 'admin' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Preview changes' }));
    expect(
      await screen.findByText('No changes are needed for the settings Ragtime could read.'),
    ).toBeTruthy();
    expect(
      screen.getByText('Older write grants could not be listed.').closest('[data-sw-access-notes]'),
    ).toBeTruthy();
    expect(screen.queryByText('Everything is already in place.')).toBeNull();
  });

  it('allows keyboard focus on a workflow disclosure before Apply', async () => {
    vi.spyOn(solidworksApi, 'previewPdmAccess').mockResolvedValueOnce({
      plan: {
        ...plan,
        changes: Array.from({ length: 4 }, (_, i) => ({
          kind: 'state' as const,
          target: `Engineering / ${i}`,
          add: i === 0 ? ['read_file_contents' as const] : [],
          remove: [],
        })),
      },
      write_scope: null,
      error: null,
    });
    render(<SolidWorksPdmAccessGrant {...props} />);
    fireEvent.change(screen.getByLabelText('PDM administrator user name'), {
      target: { value: 'admin' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Preview changes' }));
    const summary = await screen.findByText(/Engineering \(4 states\)/);
    expect(screen.getByText('different per state')).toBeTruthy();
    const close = screen.getByRole('button', { name: 'Close' });
    close.focus();
    fireEvent.keyDown(document, { key: 'Tab' });
    expect(document.activeElement).toBe(summary);
    expect(summary.closest('[data-sw-access-workflow="Engineering"]')).toBeTruthy();
    expect(
      summary
        .closest('details')
        ?.querySelector('[data-sw-access-change="state"]')
        ?.getAttribute('data-sw-access-target'),
    ).toBe('Engineering / 0');
    await userEvent.keyboard('{Enter}');
    expect(summary.closest('details')?.open).toBe(true);
  });

  it('returns to credentials if apply requires an agent update', async () => {
    vi.spyOn(solidworksApi, 'previewPdmAccess').mockResolvedValueOnce({
      plan,
      write_scope: null,
      error: null,
    });
    vi.spyOn(solidworksApi, 'applyPdmAccess').mockResolvedValueOnce({
      plan: null,
      write_scope: null,
      error: { code: 'host_update_required', message: 'Update needed' },
    });
    render(<SolidWorksPdmAccessGrant {...props} />);
    fireEvent.change(screen.getByLabelText('PDM administrator user name'), {
      target: { value: 'admin' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Preview changes' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Apply 1 change' }));
    expect((await screen.findByRole('alert')).textContent).toContain('Update needed');
    expect(
      (screen.getByRole('button', { name: 'Preview changes' }) as HTMLButtonElement).disabled,
    ).toBe(true);
  });

  it('does not claim membership status when it is unknown', async () => {
    vi.spyOn(solidworksApi, 'previewPdmAccess').mockResolvedValueOnce({
      plan,
      write_scope: null,
      error: null,
    });
    vi.spyOn(solidworksApi, 'applyPdmAccess').mockResolvedValueOnce({
      plan: null,
      write_scope: null,
      error: { code: 'apply_failed', message: 'Unknown outcome', member_added: null },
    });
    render(<SolidWorksPdmAccessGrant {...props} />);
    fireEvent.change(screen.getByLabelText('PDM administrator user name'), {
      target: { value: 'admin' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Preview changes' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Apply 1 change' }));
    const alert = await screen.findByRole('alert');
    expect(alert.textContent).not.toContain('added to the group');
  });

  it('clears and focuses the password after a refused login', async () => {
    vi.spyOn(solidworksApi, 'previewPdmAccess').mockResolvedValueOnce({
      plan: null,
      write_scope: null,
      error: { code: 'pdm_admin_login_failed', message: 'refused' },
    });
    render(<SolidWorksPdmAccessGrant {...props} />);
    fireEvent.change(screen.getByLabelText('PDM administrator user name'), {
      target: { value: 'admin' },
    });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Preview changes' }));
    expect((await screen.findByRole('alert')).textContent).toContain(
      'PDM refused the administrator login. Check the user name and password, and that the account may log in to this vault.',
    );
    expect((screen.getByLabelText('Password') as HTMLInputElement).value).toBe('');
    await waitFor(() => expect(document.activeElement).toBe(screen.getByLabelText('Password')));
  });

  it('keeps browsers from autofilling saved Ragtime credentials', () => {
    render(<SolidWorksPdmAccessGrant {...props} />);
    expect(screen.getByLabelText('PDM administrator user name').getAttribute('autocomplete')).toBe(
      'off',
    );
    expect(screen.getByLabelText('Password').getAttribute('autocomplete')).toBe('new-password');
  });

  it('closes on Escape before apply', () => {
    const close = vi.fn();
    render(<SolidWorksPdmAccessGrant {...props} onClose={close} />);
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(close).toHaveBeenCalledWith(false);
  });

  it('lists the vault root before folders in the write scope', async () => {
    vi.spyOn(solidworksApi, 'previewPdmAccess').mockResolvedValueOnce({
      plan,
      write_scope: { root: true, folders: ['\\Studio'], complete: true, hash: 'scope' },
      error: null,
    });
    render(<SolidWorksPdmAccessGrant {...props} />);
    fireEvent.change(screen.getByLabelText('PDM administrator user name'), {
      target: { value: 'admin' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Preview changes' }));
    const root = await screen.findByText('vault root (everywhere)');
    expect(root.closest('ul')?.textContent).toBe('\\ vault root (everywhere)\\Studio');
    expect(root.tagName).toBe('SPAN');
    expect(
      screen.getByText(
        /in any folder where user already has Add or rename file and Check out file/,
      ),
    ).toBeTruthy();
  });

  it.each(['close', 'unmount'])('removes the typed password after %s', (action) => {
    const view = render(<SolidWorksPdmAccessGrant {...props} onClose={() => view.unmount()} />);
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'secret' } });
    if (action === 'close') fireEvent.click(screen.getByRole('button', { name: 'Close' }));
    else view.unmount();
    expectPasswordAbsent();
    expect(screen.queryByLabelText('Password')).toBeNull();
  });

  it('ignores Escape and close while applying', async () => {
    const close = vi.fn();
    vi.spyOn(solidworksApi, 'previewPdmAccess').mockResolvedValueOnce({
      plan,
      write_scope: null,
      error: null,
    });
    vi.spyOn(solidworksApi, 'applyPdmAccess').mockImplementation(() => new Promise(() => {}));
    render(<SolidWorksPdmAccessGrant {...props} onClose={close} />);
    fireEvent.change(screen.getByLabelText('PDM administrator user name'), {
      target: { value: 'admin' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Preview changes' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Apply 1 change' }));
    expect(screen.getByRole('dialog').contains(document.activeElement)).toBe(true);
    const live = screen.getByText('Applying changes. Keep this window open.');
    expect(live.closest('[role="dialog"]')).toBe(screen.getByRole('dialog'));
    expect(live.closest('[aria-busy]')).toBeNull();
    expect(screen.getByRole('dialog').querySelector('[aria-busy="true"]')).toBeTruthy();
    expect((screen.getByRole('button', { name: 'Close' }) as HTMLButtonElement).disabled).toBe(
      true,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Close' }));
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(close).not.toHaveBeenCalled();
  });

  it.each([
    [
      'pdm_admin_not_authorized',
      "This account can't manage users and permissions. Use an account with Can administrate users.",
    ],
    ['host_update_required', 'backend message'],
    [
      'host_busy',
      'The SolidWorks agent is busy with a script or another permission change. Try again in a minute.',
    ],
    ['group_has_other_members', 'backend message'],
    ['group_name_too_long', 'backend message'],
    ['operation_timeout', 'backend message'],
    ['other', 'backend message'],
  ])('shows the %s preview error', async (code, message) => {
    vi.spyOn(solidworksApi, 'previewPdmAccess').mockResolvedValueOnce({
      plan: null,
      write_scope: null,
      error: { code, message: 'backend message' },
    });
    render(<SolidWorksPdmAccessGrant {...props} />);
    fireEvent.change(screen.getByLabelText('PDM administrator user name'), {
      target: { value: 'admin' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Preview changes' }));
    const alert = await screen.findByRole('alert');
    expect(alert.textContent).toContain(message);
    await waitFor(() => expect(document.activeElement).toBe(alert));
    if (code === 'host_update_required')
      expect(
        (screen.getByRole('button', { name: 'Preview changes' }) as HTMLButtonElement).disabled,
      ).toBe(true);
  });

  it.each([
    ['plan_changed', 'The vault changed since the preview. Preview again.', false],
    ['write_scope_changed', 'The vault changed since the preview. Preview again.', false],
    [
      'outcome_unknown',
      'The change may be partly applied. Preview again to see what is in place.',
      false,
    ],
    ['apply_failed', 'backend message user was not added to the group.', false],
    ['apply_failed', 'backend message user was added to the group.', true],
  ])('shows %s on apply and offers a fresh preview', async (code, message, memberAdded) => {
    vi.spyOn(solidworksApi, 'previewPdmAccess').mockResolvedValueOnce({
      plan,
      write_scope: null,
      error: null,
    });
    vi.spyOn(solidworksApi, 'applyPdmAccess').mockResolvedValueOnce({
      plan: null,
      write_scope: null,
      error: { code, message: 'backend message', member_added: memberAdded },
    });
    render(<SolidWorksPdmAccessGrant {...props} />);
    fireEvent.change(screen.getByLabelText('PDM administrator user name'), {
      target: { value: 'admin' },
    });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Preview changes' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Apply 1 change' }));
    const alert = await screen.findByRole('alert');
    expect(alert.textContent).toContain(message);
    expect(screen.queryByText('Nothing has been changed yet.')).toBeNull();
    expect(screen.queryByRole('button', { name: 'Apply 1 change' })).toBeNull();
    expect(screen.getByRole('button', { name: 'Preview again' }).className).toContain(
      'btn-primary',
    );
    await waitFor(() => expect(document.activeElement).toBe(alert));
    fireEvent.click(screen.getByRole('button', { name: 'Preview again' }));
    expect((screen.getByLabelText('Password') as HTMLInputElement).value).toBe('');
    expectPasswordAbsent();
  });
});
