import { invoke } from '@tauri-apps/api/core';
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { DesktopStartup, useDesktopStartup } from './DesktopStartup';

vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }));

const native = vi.mocked(invoke);
const checkbox = (name: RegExp) => screen.getByRole('checkbox', { name }) as HTMLInputElement;
const commands = () => native.mock.calls.map(([command, args]) => [command, args]);

function Harness({ platform, launchId }: { platform?: string; launchId?: string }) {
  const startup = useDesktopStartup(platform, launchId);
  return <DesktopStartup startup={startup} />;
}

function nativeWith(status: { at_login: boolean; hidden: boolean }) {
  native.mockImplementation(async (command: string) => {
    if (command === 'desktop_startup_status') return status;
    throw new Error(`unexpected ${command}`);
  });
}

function memoryStorage(): Storage {
  const values = new Map<string, string>();
  return {
    get length() {
      return values.size;
    },
    clear: () => values.clear(),
    getItem: (key: string) => values.get(key) ?? null,
    key: (index: number) => [...values.keys()][index] ?? null,
    removeItem: (key: string) => void values.delete(key),
    setItem: (key: string, value: string) => void values.set(key, String(value)),
  };
}

beforeEach(() => {
  vi.stubGlobal('localStorage', memoryStorage());
  localStorage.clear();
});

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
  vi.unstubAllGlobals();
});

describe('DesktopStartup on macOS and Windows', () => {
  it('restores the saved tray only after startup status, and locks controls until confirmed', async () => {
    localStorage.setItem('desktop-tray', 'true');
    let finish!: () => void;
    native.mockImplementation((command: string) => {
      if (command === 'desktop_startup_status')
        return Promise.resolve({ at_login: false, hidden: false });
      if (command === 'desktop_tray')
        return new Promise((resolve) => {
          finish = () => resolve(null);
        });
      throw new Error(`unexpected ${command}`);
    });
    render(<Harness platform="macos" />);
    await waitFor(() => expect(native).toHaveBeenCalledWith('desktop_tray', { enabled: true }));
    expect(checkbox(/Show tray icon/).disabled).toBe(true);
    expect(checkbox(/Show tray icon/).checked).toBe(false);
    await act(async () => finish());
    expect(checkbox(/Show tray icon/).checked).toBe(true);
    expect(checkbox(/Show tray icon/).disabled).toBe(false);
    expect(commands()).toEqual([
      ['desktop_startup_status', undefined],
      ['desktop_tray', { enabled: true }],
    ]);
  });

  it('ignores an obsolete launch status before it can restore the tray', async () => {
    localStorage.setItem('desktop-tray', 'true');
    let finish!: (value: { at_login: boolean; hidden: boolean }) => void;
    native.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          finish = resolve;
        }),
    );
    native.mockImplementation(async (command: string) => {
      if (command === 'desktop_startup_status') return { at_login: true, hidden: true };
      throw new Error(`unexpected ${command}`);
    });
    const view = render(<Harness platform="macos" launchId="old" />);
    view.rerender(<Harness platform="macos" launchId="new" />);
    await waitFor(() => expect(checkbox(/Start hidden in the tray/).checked).toBe(true));
    await act(async () => finish({ at_login: false, hidden: false }));
    expect(native).not.toHaveBeenCalledWith('desktop_tray', expect.anything());
    expect(checkbox(/Show tray icon/).checked).toBe(true);
  });

  it('ignores a failed restore from a retired launch after hidden startup', async () => {
    localStorage.setItem('desktop-tray', 'true');
    let rejectRestore!: (error: Error) => void;
    let reads = 0;
    native.mockImplementation((command: string) => {
      if (command === 'desktop_startup_status') {
        reads += 1;
        return Promise.resolve({ at_login: true, hidden: reads > 1 });
      }
      if (command === 'desktop_tray') {
        return new Promise((_resolve, reject) => {
          rejectRestore = reject;
        });
      }
      throw new Error(`unexpected ${command}`);
    });
    const view = render(<Harness platform="macos" launchId="old" />);
    await waitFor(() => expect(native).toHaveBeenCalledWith('desktop_tray', { enabled: true }));
    view.rerender(<Harness platform="macos" launchId="new" />);
    await waitFor(() => expect(checkbox(/Start hidden in the tray/).checked).toBe(true));
    await act(async () => rejectRestore(new Error('old failure')));
    expect(screen.queryByRole('alert')).toBeNull();
    expect(localStorage.getItem('desktop-tray')).toBe('true');
    expect(checkbox(/Show tray icon/).checked).toBe(true);
    expect(native).not.toHaveBeenCalledWith('desktop_tray', { enabled: false });
  });

  it('reconciles hidden startup with the tray before any tray call', async () => {
    localStorage.setItem('desktop-tray', 'false');
    nativeWith({ at_login: true, hidden: true });

    render(<Harness platform="macos" />);

    await waitFor(() => expect(checkbox(/Start hidden in the tray/).checked).toBe(true));
    expect(checkbox(/Show tray icon/).checked).toBe(true);
    expect(localStorage.getItem('desktop-tray')).toBe('true');
    expect(commands()).toEqual([['desktop_startup_status', undefined]]);
  });

  it('clears hidden startup before turning the tray off', async () => {
    localStorage.setItem('desktop-tray', 'true');
    nativeWith({ at_login: true, hidden: true });
    native.mockImplementation(async (command: string, args?: unknown) => {
      if (command === 'desktop_startup_status') return { at_login: true, hidden: true };
      if (command === 'desktop_set_startup') return (args as { preferences: unknown }).preferences;
      if (command === 'desktop_tray') return null;
      throw new Error(`unexpected ${command}`);
    });

    render(<Harness platform="windows" />);
    await waitFor(() => expect(checkbox(/Show tray icon/).disabled).toBe(false));
    fireEvent.click(checkbox(/Show tray icon/));

    await waitFor(() => expect(checkbox(/Show tray icon/).checked).toBe(false));
    expect(commands()).toEqual([
      ['desktop_startup_status', undefined],
      ['desktop_set_startup', { preferences: { at_login: true, hidden: false } }],
      ['desktop_tray', { enabled: false }],
    ]);
    expect(checkbox(/Start hidden in the tray/).checked).toBe(false);
    expect(localStorage.getItem('desktop-tray')).toBe('false');
  });

  it('keeps the confirmed login value when the native write fails', async () => {
    nativeWith({ at_login: true, hidden: false });
    native.mockImplementation(async (command: string) => {
      if (command === 'desktop_startup_status') return { at_login: true, hidden: false };
      throw 'Login item denied';
    });

    render(<Harness platform="macos" />);
    await waitFor(() => expect(checkbox(/Start Ragtime at sign-in/).disabled).toBe(false));
    fireEvent.click(checkbox(/Start Ragtime at sign-in/));

    expect((await screen.findByRole('alert')).textContent).toBe('Login item denied');
    expect(checkbox(/Start Ragtime at sign-in/).checked).toBe(true);
    expect(checkbox(/Start Ragtime at sign-in/).disabled).toBe(false);
  });

  it('re-reads native state after a partial tray failure', async () => {
    localStorage.setItem('desktop-tray', 'true');
    let statusReads = 0;
    native.mockImplementation(async (command: string, args?: unknown) => {
      if (command === 'desktop_startup_status') {
        statusReads += 1;
        return { at_login: true, hidden: statusReads === 1 };
      }
      if (command === 'desktop_set_startup') return (args as { preferences: unknown }).preferences;
      if (command === 'desktop_tray') throw new Error('tray gone');
      throw new Error(`unexpected ${command}`);
    });

    render(<Harness platform="macos" />);
    await waitFor(() => expect(checkbox(/Start hidden in the tray/).checked).toBe(true));
    fireEvent.click(checkbox(/Show tray icon/));

    expect((await screen.findByRole('alert')).textContent).toBe('tray gone');
    await waitFor(() => expect(checkbox(/Start hidden in the tray/).checked).toBe(false));
    expect(statusReads).toBe(2);
    expect(checkbox(/Show tray icon/).checked).toBe(true);
    expect(localStorage.getItem('desktop-tray')).toBe('true');
  });

  it('disables controls while a change is pending and enables hidden startup with login', async () => {
    nativeWith({ at_login: false, hidden: false });
    let finish!: () => void;
    native.mockImplementation((command: string, args?: unknown) => {
      if (command === 'desktop_startup_status') {
        return Promise.resolve({ at_login: false, hidden: false });
      }
      if (command === 'desktop_set_startup') {
        return new Promise((resolve) => {
          finish = () => resolve((args as { preferences: unknown }).preferences);
        });
      }
      return Promise.reject(new Error(`unexpected ${command}`));
    });

    render(<Harness platform="macos" />);
    await waitFor(() => expect(checkbox(/Start Ragtime at sign-in/).disabled).toBe(false));
    expect(checkbox(/Start hidden in the tray/).disabled).toBe(true);

    fireEvent.click(checkbox(/Start Ragtime at sign-in/));
    await waitFor(() => expect(checkbox(/Start Ragtime at sign-in/).disabled).toBe(true));
    expect(checkbox(/Show tray icon/).disabled).toBe(true);

    finish();
    await waitFor(() => expect(checkbox(/Start Ragtime at sign-in/).checked).toBe(true));
    fireEvent.click(checkbox(/Start hidden in the tray/));
    await waitFor(() => expect(checkbox(/Start hidden in the tray/).disabled).toBe(true));
    finish();
    await waitFor(() => expect(checkbox(/Start hidden in the tray/).checked).toBe(true));
    expect(checkbox(/Show tray icon/).checked).toBe(true);
    expect(localStorage.getItem('desktop-tray')).toBe('true');
  });

  it('explains why hidden startup is disabled while login is off', async () => {
    nativeWith({ at_login: false, hidden: false });

    render(<Harness platform="macos" />);

    await waitFor(() => expect(checkbox(/Start Ragtime at sign-in/).disabled).toBe(false));
    const hidden = checkbox(/Start hidden in the tray/);
    const help = screen.getByText('Turn on Start Ragtime at sign-in to start hidden.');
    expect(hidden.disabled).toBe(true);
    expect(help.tagName).toBe('P');
    expect(help.className).toBe('muted');
    expect(hidden.getAttribute('aria-describedby')).toBe(help.id);
  });

  it('omits the hidden-startup explanation once login is on', async () => {
    nativeWith({ at_login: true, hidden: false });

    render(<Harness platform="macos" />);

    await waitFor(() => expect(checkbox(/Start hidden in the tray/).disabled).toBe(false));
    expect(screen.queryByText('Turn on Start Ragtime at sign-in to start hidden.')).toBeNull();
    expect(checkbox(/Start hidden in the tray/).hasAttribute('aria-describedby')).toBe(false);
  });
});

describe('DesktopStartup on Linux', () => {
  it('offers login changes without tray or hidden startup', async () => {
    localStorage.setItem('desktop-tray', 'true');
    nativeWith({ at_login: false, hidden: false });
    native.mockImplementation(async (command: string, args?: unknown) => {
      if (command === 'desktop_startup_status') return { at_login: false, hidden: false };
      if (command === 'desktop_set_startup') return (args as { preferences: unknown }).preferences;
      throw new Error(`unexpected ${command}`);
    });

    render(<Harness platform="linux" />);
    await waitFor(() => expect(checkbox(/Start Ragtime at sign-in/).disabled).toBe(false));
    expect(screen.queryByRole('checkbox', { name: /tray icon/ })).toBeNull();
    expect(screen.queryByRole('checkbox', { name: /hidden in the tray/ })).toBeNull();
    expect(screen.getByText(/Hidden startup needs a tray icon/).className).toBe('muted');

    fireEvent.click(checkbox(/Start Ragtime at sign-in/));

    await waitFor(() => expect(checkbox(/Start Ragtime at sign-in/).checked).toBe(true));
    expect(commands()).toEqual([
      ['desktop_startup_status', undefined],
      ['desktop_set_startup', { preferences: { at_login: true, hidden: false } }],
    ]);
    expect(localStorage.getItem('desktop-tray')).toBe('true');
  });
});
