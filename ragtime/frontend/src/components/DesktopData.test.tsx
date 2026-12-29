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
  expect(button('Check for updates').disabled).toBe(true);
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

it('offers installation only after a successful manual check and reports install failure', async () => {
  native
    .mockRejectedValueOnce(new Error())
    .mockResolvedValueOnce(null)
    .mockResolvedValueOnce({ version: '2.3.4', size: 1234 })
    .mockRejectedValueOnce(new Error());
  render(<DesktopData />);
  const check = button('Check for updates');
  fireEvent.click(check);
  await screen.findByRole('alert');
  fireEvent.click(check);
  await screen.findByText(/no update/i);
  expect(screen.queryByRole('button', { name: /restart/i })).toBeNull();
  fireEvent.click(check);
  await screen.findByText(/2\.3\.4.*1,234 bytes/);
  expect(native.mock.calls).toEqual(Array(3).fill(['desktop_check_update', { launchId }]));
  fireEvent.click(button('Restart now'));
  expect(native).toHaveBeenLastCalledWith('desktop_install_update', { launchId });
  await screen.findByRole('alert');
  expect(check.disabled).toBe(false);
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

it('explains a build without updates instead of suggesting a retry', async () => {
  native
    .mockRejectedValueOnce('This build has no trusted update publisher')
    .mockRejectedValueOnce('The update could not be verified');
  render(<DesktopData />);
  const check = button('Check for updates');
  expect(native).not.toHaveBeenCalled();
  fireEvent.click(check);
  expect(
    await screen.findByText(
      'Updates are unavailable in this build. To get a new version, download Ragtime again from where you got it.',
    ),
  ).toBeTruthy();
  expect(screen.queryByRole('alert')).toBeNull();
  await act(async () => fireEvent.click(check));
  expect((await screen.findByRole('alert')).textContent).toMatch(/try again later/i);
  expect(screen.queryByText(/^Updates are unavailable in this build\./)).toBeNull();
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
