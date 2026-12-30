import { invoke } from '@tauri-apps/api/core';
import { bindDesktopLaunch } from '@/api/desktopTransport';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { DesktopUpdates } from './DesktopUpdates';

vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }));

const native = vi.mocked(invoke);
const button = (name: string | RegExp) => screen.getByRole('button', { name }) as HTMLButtonElement;
const launchId = 'active';

beforeEach(() => bindDesktopLaunch(launchId));
afterEach(() => {
  bindDesktopLaunch(undefined);
  cleanup();
  vi.resetAllMocks();
});

it('offers installation only after a successful manual check and reports install failure', async () => {
  native
    .mockRejectedValueOnce(new Error())
    .mockResolvedValueOnce(null)
    .mockResolvedValueOnce({ version: '2.3.4', size: 1234 })
    .mockRejectedValueOnce(new Error());
  render(<DesktopUpdates checkRequest={0} onAvailable={vi.fn()} />);
  const check = button('Check for updates');
  fireEvent.click(check);
  await screen.findByRole('alert');
  fireEvent.click(check);
  await screen.findByText(/no update/i);
  expect(screen.queryByRole('button', { name: /restart/i })).toBeNull();
  fireEvent.click(check);
  await screen.findByText('Ragtime 2.3.4 is available (1.2 KB).');
  expect(native.mock.calls).toEqual(Array(3).fill(['desktop_check_update', { launchId }]));
  fireEvent.click(button('Restart now'));
  expect(native).toHaveBeenLastCalledWith('desktop_install_update', { launchId });
  await screen.findByRole('alert');
  expect(check.disabled).toBe(false);
});

it('explains a build without updates instead of suggesting a retry', async () => {
  native
    .mockRejectedValueOnce('This build has no trusted update publisher')
    .mockRejectedValueOnce('The update could not be verified');
  render(<DesktopUpdates checkRequest={0} onAvailable={vi.fn()} />);
  const check = button('Check for updates');
  expect(native).not.toHaveBeenCalled();
  fireEvent.click(check);
  expect(
    await screen.findByText(
      'Updates are unavailable in this build. To get a new version, download Ragtime again from where you got it.',
    ),
  ).toBeTruthy();
  expect(screen.queryByRole('alert')).toBeNull();
  fireEvent.click(check);
  expect((await screen.findByRole('alert')).textContent).toMatch(/try again later/i);
  expect(screen.queryByText(/^Updates are unavailable in this build\./)).toBeNull();
});

it('checks only when the native request count increases', async () => {
  native.mockResolvedValue(null);
  const onAvailable = vi.fn();
  const { rerender } = render(<DesktopUpdates checkRequest={0} onAvailable={onAvailable} />);
  expect(native).not.toHaveBeenCalled();
  rerender(<DesktopUpdates checkRequest={1} onAvailable={onAvailable} />);
  await screen.findByText('No update available.');
  expect(native).toHaveBeenCalledTimes(1);
  rerender(<DesktopUpdates checkRequest={1} onAvailable={onAvailable} />);
  expect(native).toHaveBeenCalledTimes(1);
  rerender(<DesktopUpdates checkRequest={2} onAvailable={onAvailable} />);
  await waitFor(() => expect(native).toHaveBeenCalledTimes(2));
});

it('reports the offered version and clears it after a failed install', async () => {
  native.mockResolvedValueOnce({ version: '3.0.0', size: 2048 }).mockRejectedValueOnce(new Error());
  const onAvailable = vi.fn();
  render(<DesktopUpdates checkRequest={0} onAvailable={onAvailable} />);
  fireEvent.click(button('Check for updates'));
  await screen.findByText('Ragtime 3.0.0 is available (2.0 KB).');
  expect(onAvailable).toHaveBeenLastCalledWith('3.0.0');
  fireEvent.click(button('Restart now'));
  await screen.findByRole('alert');
  expect(onAvailable).toHaveBeenLastCalledWith(null);
  expect(screen.queryByRole('button', { name: /restart now/i })).toBeNull();
});

it('does not check while the parent disables updates', async () => {
  native.mockResolvedValue(null);
  const { rerender } = render(<DesktopUpdates checkRequest={0} onAvailable={vi.fn()} disabled />);
  expect(button('Check for updates').disabled).toBe(true);
  rerender(<DesktopUpdates checkRequest={1} onAvailable={vi.fn()} disabled />);
  expect(native).not.toHaveBeenCalled();
  rerender(<DesktopUpdates checkRequest={1} onAvailable={vi.fn()} />);
  expect(native).not.toHaveBeenCalled();
});

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

it('reports check busy from the start until the check completes', async () => {
  const pending = deferred<unknown>();
  native.mockReturnValueOnce(pending.promise);
  const onBusyChange = vi.fn();
  render(<DesktopUpdates checkRequest={0} onAvailable={vi.fn()} onBusyChange={onBusyChange} />);
  fireEvent.click(button('Check for updates'));
  expect(onBusyChange.mock.calls).toEqual([[true]]);
  expect(button('Check for updates').disabled).toBe(true);
  await act(async () => pending.resolve(null));
  await screen.findByText('No update available.');
  expect(onBusyChange.mock.calls).toEqual([[true], [false]]);
});

it('stays busy after a successful install because the app restarts', async () => {
  native.mockResolvedValueOnce({ version: '2.0.0', size: 10 }).mockResolvedValueOnce(undefined);
  const onBusyChange = vi.fn();
  render(<DesktopUpdates checkRequest={0} onAvailable={vi.fn()} onBusyChange={onBusyChange} />);
  fireEvent.click(button('Check for updates'));
  await screen.findByText('Ragtime 2.0.0 is available (10 B).');
  fireEvent.click(button('Restart now'));
  await screen.findByText('Restarting Ragtime…');
  expect(onBusyChange.mock.calls).toEqual([[true], [false], [true]]);
  expect(button('Check for updates').disabled).toBe(true);
});

it('releases the lock after a failed install so the user can check again', async () => {
  native.mockResolvedValueOnce({ version: '2.0.0', size: 10 }).mockRejectedValueOnce(new Error());
  const onBusyChange = vi.fn();
  render(<DesktopUpdates checkRequest={0} onAvailable={vi.fn()} onBusyChange={onBusyChange} />);
  fireEvent.click(button('Check for updates'));
  await screen.findByText('Ragtime 2.0.0 is available (10 B).');
  fireEvent.click(button('Restart now'));
  await screen.findByRole('alert');
  expect(onBusyChange.mock.calls).toEqual([[true], [false], [true], [false]]);
  expect(button('Check for updates').disabled).toBe(false);
});

it('shows a notice instead of checking when a request arrives while disabled', async () => {
  const onBusyChange = vi.fn();
  const { rerender } = render(
    <DesktopUpdates checkRequest={0} onAvailable={vi.fn()} disabled onBusyChange={onBusyChange} />,
  );
  rerender(
    <DesktopUpdates checkRequest={1} onAvailable={vi.fn()} disabled onBusyChange={onBusyChange} />,
  );
  expect(await screen.findByText(/can be checked when the current task finishes/i)).toBeTruthy();
  expect(native).not.toHaveBeenCalled();
  expect(onBusyChange).not.toHaveBeenCalled();
});

it('keeps an offered install locked while another task disables updates', async () => {
  native.mockResolvedValueOnce({ version: '2.0.0', size: 10 });
  const { rerender } = render(<DesktopUpdates checkRequest={0} onAvailable={vi.fn()} />);
  fireEvent.click(button('Check for updates'));
  await screen.findByText('Ragtime 2.0.0 is available (10 B).');
  rerender(<DesktopUpdates checkRequest={0} onAvailable={vi.fn()} disabled />);
  expect(button('Restart now').disabled).toBe(true);
  expect(button('Check for updates').disabled).toBe(true);
});

it('releases the check lock on completion even after unmount', async () => {
  const pending = deferred<unknown>();
  native.mockReturnValueOnce(pending.promise);
  const onBusyChange = vi.fn();
  const { unmount } = render(
    <DesktopUpdates checkRequest={0} onAvailable={vi.fn()} onBusyChange={onBusyChange} />,
  );
  fireEvent.click(button('Check for updates'));
  unmount();
  expect(onBusyChange.mock.calls).toEqual([[true]]);
  await act(async () => pending.resolve(null));
  expect(onBusyChange.mock.calls).toEqual([[true], [false]]);
});
