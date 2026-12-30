import { invoke } from '@tauri-apps/api/core';
import { bindDesktopLaunch } from '@/api/desktopTransport';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { DesktopData } from './DesktopData';

vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }));

const native = vi.mocked(invoke);
const button = (name: string) => screen.getByRole('button', { name }) as HTMLButtonElement;
const password = 'test-only-12';

const launchId = 'active';
beforeEach(() => bindDesktopLaunch(launchId));
afterEach(() => {
  bindDesktopLaunch(undefined);
  cleanup();
  vi.resetAllMocks();
});

it('requires twelve characters and clears the password even on picker cancellation', async () => {
  native.mockResolvedValueOnce(null);
  render(<DesktopData />);
  expect(native).not.toHaveBeenCalled();
  const field = screen.getByLabelText('Backup password') as HTMLInputElement;
  fireEvent.change(field, { target: { value: password.slice(1) } });
  expect(button('Export backup').disabled).toBe(true);
  expect(button('Restore backup').disabled).toBe(true);
  fireEvent.change(field, { target: { value: password } });
  fireEvent.click(button('Export backup'));
  fireEvent.click(button('Export chats'));
  expect(native).toHaveBeenCalledTimes(1);
  expect(native).toHaveBeenCalledWith('desktop_data_transfer', {
    launchId,
    operation: 'backup',
    password,
  });
  await screen.findByText(/cancelled/i);
  expect(field.value).toBe('');
});

it('hides native errors and requires a restart after a successful restore', async () => {
  native
    .mockRejectedValueOnce(new Error(password))
    .mockResolvedValueOnce({ ok: true, imported: null });
  render(<DesktopData />);
  const field = screen.getByLabelText('Backup password') as HTMLInputElement;
  function restore() {
    fireEvent.change(field, { target: { value: password } });
    fireEvent.click(button('Restore backup'));
  }
  restore();
  expect(native).toHaveBeenCalledWith('desktop_data_transfer', {
    launchId,
    operation: 'restore',
    password,
  });
  expect((await screen.findByRole('alert')).textContent).not.toContain(password);
  expect(field.value).toBe('');
  restore();
  await screen.findByText(/backup restored.*restart/i);
  expect(button('Import chats').disabled).toBe(true);
  expect(field.value).toBe('');
});

it('never sends the backup password with chats and distinguishes failure from a zero import', async () => {
  native
    .mockResolvedValueOnce({ ok: false, imported: null })
    .mockResolvedValueOnce({ ok: true, imported: 0 });
  render(<DesktopData />);
  fireEvent.change(screen.getByLabelText('Backup password'), { target: { value: password } });
  fireEvent.click(button('Export chats'));
  await screen.findByRole('alert');
  fireEvent.click(button('Import chats'));
  await screen.findByText(/0 chats/i);
  expect(native.mock.calls).toEqual([
    ['desktop_data_transfer', { launchId, operation: 'export', password: '' }],
    ['desktop_data_transfer', { launchId, operation: 'import', password: '' }],
  ]);
});

it('never announces an old restore result to the replacement session', async () => {
  let finish!: (value: unknown) => void;
  native.mockReturnValueOnce(
    new Promise((resolve) => {
      finish = resolve;
    }),
  );
  const notice = vi.fn();
  window.addEventListener('ragtime-desktop-restored', notice);
  try {
    render(<DesktopData />);
    fireEvent.change(screen.getByLabelText('Backup password'), { target: { value: password } });
    fireEvent.click(button('Restore backup'));
    bindDesktopLaunch('replacement');
    await act(async () => {
      finish({ ok: true, imported: 1 });
    });
    expect(notice).not.toHaveBeenCalled();
    expect(screen.queryByText(/backup restored.*restart/i)).toBeNull();
  } finally {
    window.removeEventListener('ragtime-desktop-restored', notice);
  }
});

it('announces only a successful chat import to mounted chat views', async () => {
  native
    .mockResolvedValueOnce({ ok: true, imported: 2 })
    .mockResolvedValueOnce(null)
    .mockResolvedValueOnce({ ok: false, imported: null });
  const imported = vi.fn();
  window.addEventListener('ragtime-desktop-chats-imported', imported);
  try {
    render(<DesktopData />);
    fireEvent.click(button('Import chats'));
    await screen.findByText(/imported 2 chats/i);
    expect(imported).toHaveBeenCalledTimes(1);
    fireEvent.click(button('Import chats'));
    await screen.findByText(/cancelled/i);
    fireEvent.click(button('Import chats'));
    await screen.findByRole('alert');
    expect(imported).toHaveBeenCalledTimes(1);
  } finally {
    window.removeEventListener('ragtime-desktop-chats-imported', imported);
  }
});

it('places the password hint under the field, before the backup actions', () => {
  render(<DesktopData />);
  const field = document.getElementById('desktop-backup-password') as HTMLElement;
  const hint = document.getElementById('desktop-password-hint') as HTMLElement;
  const actions = document.getElementById('desktop-backup-actions') as HTMLElement;
  expect(field.compareDocumentPosition(hint) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(hint.compareDocumentPosition(actions) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(button('Restore backup').className).toContain('btn-secondary');
});

it('does not render update controls', () => {
  render(<DesktopData />);
  expect(screen.queryByRole('button', { name: /check for updates/i })).toBeNull();
  expect(document.getElementById('desktop-updates')).toBeNull();
});

const pickerUnavailable = 'Could not open the file window. Restart Ragtime and try again.';

it.each(['Export backup', 'Restore backup', 'Export chats', 'Import chats'])(
  'says when the file window could not open for %s',
  async (name) => {
    native.mockRejectedValueOnce('Could not open the file picker');
    render(<DesktopData />);
    fireEvent.change(screen.getByLabelText('Backup password'), { target: { value: password } });
    fireEvent.click(button(name));
    expect((await screen.findByRole('alert')).textContent).toBe(pickerUnavailable);
  },
);

it.each([
  ['Export backup', 'The backup failed. Check the file and try again.'],
  [
    'Restore backup',
    'Restore failed. Check the backup password and make sure this local profile is empty.',
  ],
  ['Export chats', 'The export failed. Check the file and try again.'],
  ['Import chats', 'The import failed. Check the file and try again.'],
])('keeps the existing message for other failures of %s', async (name, message) => {
  native.mockRejectedValueOnce('Some other native error');
  render(<DesktopData />);
  fireEvent.change(screen.getByLabelText('Backup password'), { target: { value: password } });
  fireEvent.click(button(name));
  expect((await screen.findByRole('alert')).textContent).toBe(message);
});

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

it('reports busy from the start of a transfer until it completes', async () => {
  const pending = deferred<unknown>();
  native.mockReturnValueOnce(pending.promise);
  const onBusyChange = vi.fn();
  render(<DesktopData onBusyChange={onBusyChange} />);
  fireEvent.click(button('Export chats'));
  expect(onBusyChange.mock.calls).toEqual([[true]]);
  expect(button('Import chats').disabled).toBe(true);
  await act(async () => pending.resolve({ ok: true, imported: null }));
  await screen.findByText('Chats exported.');
  expect(onBusyChange.mock.calls).toEqual([[true], [false]]);
  expect(button('Import chats').disabled).toBe(false);
});

it('stays busy and locked after a restore until the app restarts', async () => {
  native.mockResolvedValueOnce({ ok: true, imported: 2 });
  const onBusyChange = vi.fn();
  render(<DesktopData onBusyChange={onBusyChange} />);
  fireEvent.change(screen.getByLabelText('Backup password'), { target: { value: password } });
  fireEvent.click(button('Restore backup'));
  await screen.findByText(/backup restored.*restart/i);
  expect(onBusyChange.mock.calls).toEqual([[true]]);
  expect(button('Export chats').disabled).toBe(true);
  expect(button('Import chats').disabled).toBe(true);
  expect(button('Export backup').disabled).toBe(true);
});

it('blocks every transfer while another task disables it', () => {
  render(<DesktopData disabled />);
  expect(screen.getByLabelText('Backup password').hasAttribute('disabled')).toBe(true);
  expect(button('Export chats').disabled).toBe(true);
  expect(button('Import chats').disabled).toBe(true);
  expect(native).not.toHaveBeenCalled();
});

it('does not release the lock when unmounted mid-transfer, only on completion', async () => {
  const pending = deferred<unknown>();
  native.mockReturnValueOnce(pending.promise);
  const onBusyChange = vi.fn();
  const { unmount } = render(<DesktopData onBusyChange={onBusyChange} />);
  fireEvent.click(button('Export chats'));
  unmount();
  expect(onBusyChange.mock.calls).toEqual([[true]]);
  await act(async () => pending.resolve({ ok: true, imported: null }));
  expect(onBusyChange.mock.calls).toEqual([[true], [false]]);
});
