import { invoke } from '@tauri-apps/api/core';
import { bindDesktopLaunch } from '@/api/desktopTransport';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { DesktopSupport } from './DesktopSupport';

vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }));

const native = vi.mocked(invoke);
const props = { version: '0.2.0', platform: 'darwin', step: 'ready' };
const button = (name: RegExp) => screen.getByRole('button', { name }) as HTMLButtonElement;

afterEach(() => {
  bindDesktopLaunch(undefined);
  cleanup();
  vi.resetAllMocks();
  vi.unstubAllGlobals();
});

it('opens only the requested folders in Settings and hides rollback there', async () => {
  render(<DesktopSupport {...props} previous="0.1.0" />);
  expect(screen.getByText(/0\.2\.0/)).toBeTruthy();
  expect(screen.queryByRole('button', { name: /previous/i })).toBeNull();
  fireEvent.click(button(/data folder/i));
  await waitFor(() => expect(button(/log folder/i).disabled).toBe(false));
  fireEvent.click(button(/log folder/i));
  await waitFor(() => expect(button(/log folder/i).disabled).toBe(false));
  expect(native.mock.calls).toEqual([
    ['desktop_open_folder', { kind: 'data' }],
    ['desktop_open_folder', { kind: 'logs' }],
  ]);
});

it.each(['integrity', 'key', 'storage', 'upgrade', 'first', 'ordinary', 'service', 'ready'])(
  'copies just the public build, OS and %s step',
  async (step) => {
    const writeText = vi.fn();
    vi.stubGlobal('navigator', { clipboard: { writeText } });
    render(<DesktopSupport {...props} failed step={step} previous="0.1.0" />);
    fireEvent.click(button(/copy details/i));
    await screen.findByRole('status');
    expect(writeText).toHaveBeenCalledWith(`Ragtime Desktop: 0.2.0\nOS: macOS\nStep: ${step}`);
  },
);

it('selects sanitized details for manual copy when the clipboard is unavailable', async () => {
  vi.stubGlobal('navigator', {});
  render(<DesktopSupport version="0.2.0+private" platform="/Users/private" step="--private" />);
  fireEvent.click(button(/copy details/i));
  const field = (await screen.findByRole('textbox')) as HTMLTextAreaElement;
  expect(field.value).not.toContain('private');
  expect(field.selectionEnd - field.selectionStart).toBe(field.value.length);
  expect(document.activeElement).toBe(field);
});

it('offers the original profile only after recovery and allows retry after cancellation', async () => {
  native.mockResolvedValue(false);
  const { rerender } = render(<DesktopSupport {...props} failed />);
  fireEvent.click(screen.getByText(/profile recovery/i));
  expect(screen.queryByRole('button', { name: /previous|original/i })).toBeNull();
  fireEvent.click(button(/empty profile/i));
  await waitFor(() => expect(button(/empty profile/i).disabled).toBe(false));
  expect(native).toHaveBeenCalledWith('desktop_switch_profile', { action: 'empty' });
  expect(screen.queryByRole('alert')).toBeNull();
  bindDesktopLaunch('active');
  rerender(<DesktopSupport {...props} recovered />);
  fireEvent.click(button(/original profile/i));
  await waitFor(() => expect(button(/original profile/i).disabled).toBe(false));
  expect(native).toHaveBeenCalledWith('desktop_switch_profile', {
    action: 'original',
    launchId: 'active',
  });
});

it('can reopen a retained recovery profile from the original profile', async () => {
  const id = 'ce9d183a'.repeat(4);
  bindDesktopLaunch('active');
  native.mockResolvedValue(false);
  render(<DesktopSupport {...props} recoveries={[id]} />);
  fireEvent.click(screen.getByText(/profile recovery/i));
  fireEvent.click(button(/recovery profile ce9d183a/i));
  expect(native).toHaveBeenCalledWith('desktop_switch_profile', {
    action: `resume:${id}`,
    launchId: 'active',
  });
  await waitFor(() => expect(button(/recovery profile ce9d183a/i).disabled).toBe(false));
});

it('blocks concurrent recovery and never displays a native error', async () => {
  native.mockRejectedValueOnce(new Error('/Users/private'));
  render(<DesktopSupport {...props} failed previous="0.1.0" />);
  fireEvent.click(screen.getByText(/profile recovery/i));
  fireEvent.click(button(/previous version.*0\.1\.0/i));
  fireEvent.click(button(/empty profile/i));
  expect(native.mock.calls).toEqual([['desktop_install_previous', { version: '0.1.0' }]]);
  await screen.findByRole('alert');
  expect(document.body.textContent).not.toContain('private');
  expect(button(/empty profile/i).disabled).toBe(false);
});

it('describes closing the window as quitting on Linux, without the tray', () => {
  render(<DesktopSupport {...props} platform="linux" />);
  expect(screen.getByText('Keyboard shortcuts')).toBeTruthy();
  expect(screen.queryByText(/tray/i)).toBeNull();
  expect(screen.getByText('Closing the window quits Ragtime.')).toBeTruthy();
});

it.each(['darwin', 'win32'])('keeps the tray help on %s', (platform) => {
  render(<DesktopSupport {...props} platform={platform} />);
  expect(screen.getByText('Keyboard shortcuts and tray')).toBeTruthy();
  expect(screen.getByText(/With the system tray enabled, closing the window/)).toBeTruthy();
  expect(screen.queryByText('Closing the window quits Ragtime.')).toBeNull();
});
