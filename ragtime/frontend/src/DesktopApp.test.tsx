import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { invoke } from '@tauri-apps/api/core';
import { api, apiFetch } from '@/api/client';
import { DesktopApp } from './DesktopApp';
import { StrictMode } from 'react';
// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { readFileSync } from 'node:fs';
// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { cwd } from 'node:process';
// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { join } from 'node:path';

vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn(), isTauri: () => true }));
vi.mock('@tauri-apps/api/window', () => ({
  getCurrentWindow: () => ({
    minimize: minimizeWindow,
    toggleMaximize: maximizeWindow,
    isFullscreen: async () => false,
    onResized: async () => () => {},
  }),
}));
const { minimizeWindow, maximizeWindow } = vi.hoisted(() => ({
  minimizeWindow: vi.fn().mockResolvedValue(undefined),
  maximizeWindow: vi.fn().mockResolvedValue(undefined),
}));
vi.mock('@/api/client', () => ({ api: { getCurrentUser: vi.fn() }, apiFetch: vi.fn() }));
vi.mock('@/auth/sessionLifecycle', () => ({
  sessionLifecycle: { adoptSession: vi.fn(), capture: vi.fn() },
}));
vi.mock('@/contexts/AvailableModelsContext', () => ({
  AvailableModelsProvider: ({ children }: { children: React.ReactNode }) => children,
  useAvailableModels: () => ({ refresh: vi.fn() }),
}));
vi.mock('@/components/ChatPanel', () => ({
  ChatPanel: ({
    desktopReconnecting,
    desktopRouteActive,
    modelSetup,
    onDesktopProviderError,
  }: {
    desktopReconnecting: boolean;
    desktopRouteActive?: boolean;
    modelSetup?: React.ReactNode;
    onDesktopProviderError: (kind: string) => void;
  }) => (
    <section
      id="chat-workbench-panel"
      aria-busy={desktopReconnecting}
      data-route-active={String(desktopRouteActive)}
    >
      <input aria-label="Draft" />
      <a href="https://manual.example/help">Help</a>
      {modelSetup}
      <button onClick={() => onDesktopProviderError('credentials')}>Reject key</button>
      <button onClick={() => onDesktopProviderError('rate_limited')}>Throttle</button>
      <button onClick={() => onDesktopProviderError('quota')}>Out of credit</button>
    </section>
  ),
}));

const native = vi.mocked(invoke);
const grant = { mode: 'upgrade', launch_id: 'candidate', pending: true, locked: [] };
const status = {
  state: 'ready',
  version: '1.0.0',
  platform: 'macos',
  activity: { ...grant, mode: 'ordinary', pending: false },
};

it('keeps Windows window controls usable during startup', async () => {
  fixture();
  vi.stubGlobal('navigator', { ...navigator, userAgent: 'Windows NT 10.0' });
  let enable!: () => void;
  const enabling = new Promise<void>((resolve) => {
    enable = resolve;
  });
  native.mockImplementation((name) =>
    name === 'desktop_enable_window_chrome' ? enabling : new Promise(() => {}),
  );
  render(
    <StrictMode>
      <DesktopApp />
    </StrictMode>,
  );
  expect(screen.queryByRole('button', { name: 'Minimize' })).toBeNull();
  await act(async () => enable());
  expect(
    native.mock.calls.filter(([name]) => name === 'desktop_enable_window_chrome'),
  ).toHaveLength(1);
  for (const name of ['Minimize', 'Maximize or restore', 'Close']) {
    expect(
      screen.getByRole('button', { name }).querySelector('svg[aria-hidden="true"]'),
    ).toBeTruthy();
  }
  fireEvent.click(screen.getByRole('button', { name: 'Minimize' }));
  fireEvent.click(screen.getByRole('button', { name: 'Maximize or restore' }));
  fireEvent.click(screen.getByRole('button', { name: 'Close' }));
  expect(minimizeWindow).toHaveBeenCalled();
  expect(maximizeWindow).toHaveBeenCalled();
  expect(native).toHaveBeenCalledWith('desktop_close');
});

it('keeps desktop modal and compact layout contracts', () => {
  fixture();
  const css = readFileSync(join(cwd(), 'src/styles/desktop.css'), 'utf8');
  expect(css).toMatch(
    /body:has\(#desktop-shell\[data-custom-chrome='true'\]\)\s*\{[^}]*--desktop-titlebar-height:\s*35px/s,
  );
  expect(css).toMatch(
    /body:has\(#desktop-shell\[data-custom-chrome='true'\]\) \.modal-overlay,\s*body:has\(#desktop-shell\[data-custom-chrome='true'\]\) \.image-modal-overlay\s*\{[^}]*top:\s*var\(--desktop-titlebar-height\)/s,
  );
  expect(css).not.toMatch(/\.image-modal-overlay\s*\{[^}]*z-index:\s*var\(--z-modal\)/s);
  expect(css).toMatch(
    /body:has\(\s*\.modal-overlay,\s*\.image-modal-overlay,\s*\[role='dialog'\]\[aria-modal='true'\]:not\(#chat-workbench-sidebar\),\s*\[role='alertdialog'\]\[aria-modal='true'\]\s*\)\s*#desktop-shell\s*#workbench-topnav\s*\{[^}]*z-index:\s*calc\(var\(--z-modal\) - 1\)/s,
  );
  expect(css).not.toMatch(/\.chat-composer-footer\s*\{[^}]*flex-wrap:\s*nowrap/s);
  const finePointer = css.split('@media (max-width: 768px) and (not (pointer: coarse))')[1];
  expect(finePointer).toBeDefined();
  expect(finePointer).toMatch(/#workbench-topnav[\s\S]*min-height:\s*28px/);
  expect(finePointer).toMatch(/#chat-workbench-composer[\s\S]*height:\s*30px/);
  const switcher = css.match(/#desktop-view-switcher\s*\{[^}]*appearance:\s*auto;[^}]*\}/s)?.[0];
  expect(switcher).toContain('padding-inline: var(--space-xs);');
  expect(switcher).toContain('min-width: calc(4ch + 28px);');
  expect(switcher).not.toContain('1.75rem');
  expect(css).toMatch(
    /@media \(max-width: 260px\)\s*\{\s*#desktop-workbench #chat-workbench-header \.chat-header-title-row\s*\{[^}]*clip-path:\s*inset\(50%\)/s,
  );
});

it('keeps the native Windows frame when custom chrome activation fails', async () => {
  fixture();
  vi.stubGlobal('navigator', { ...navigator, userAgent: 'Windows NT 10.0' });
  native.mockImplementation((name) =>
    name === 'desktop_enable_window_chrome'
      ? Promise.reject(new Error('unavailable'))
      : new Promise(() => {}),
  );
  render(<DesktopApp />);
  await waitFor(() => expect(native).toHaveBeenCalledWith('desktop_enable_window_chrome'));
  expect(screen.queryByRole('button', { name: 'Minimize' })).toBeNull();
  expect(document.getElementById('desktop-shell')?.getAttribute('data-custom-chrome')).toBe(
    'false',
  );
});

it('switches the active view using the compact view selector', async () => {
  fixture();
  native.mockImplementation(async (name) => (name === 'desktop_status' ? status : undefined));
  render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  fireEvent.change(screen.getByLabelText('Current view'), { target: { value: 'settings' } });
  expect(document.getElementById('workbench-chat-route')?.hasAttribute('hidden')).toBe(true);
  expect(document.getElementById('workbench-settings-route')).toBeTruthy();
});

function fixture(tray: string | null = null) {
  vi.stubGlobal('localStorage', {
    getItem: vi.fn((key: string) => (key === 'desktop-tray' ? tray : null)),
    setItem: vi.fn(),
    removeItem: vi.fn(),
    clear: vi.fn(),
  });
  vi.mocked(api.getCurrentUser).mockResolvedValue({ id: 'owner' } as Awaited<
    ReturnType<typeof api.getCurrentUser>
  >);
  vi.mocked(apiFetch).mockImplementation(async (path) =>
    Response.json(
      path === '/desktop/profile'
        ? {
            version: 1,
            platform: 'darwin',
            views: ['chat', 'settings'],
            capabilities: ['chat'],
            providers: ['ollama'],
            toolModes: [],
            notices: [],
            defaults: { themePack: 'modern', webglBackground: false },
          }
        : { configured: false },
    ),
  );
}

afterEach(() => {
  cleanup();
  localStorage.clear();
  vi.restoreAllMocks();
  vi.resetAllMocks();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

it('keeps an accessible pending status and resumes monitoring after a slow activation', async () => {
  fixture();
  vi.useFakeTimers();
  let finish!: () => void;
  const confirmation = new Promise<void>((resolve) => {
    finish = resolve;
  });
  let checks = 0;
  native.mockImplementation(async (name) => {
    if (name === 'desktop_status') {
      checks += 1;
      return { ...status, activity: { ...grant, pending: checks <= 2 } };
    }
    if (name === 'desktop_ui_ready') return confirmation;
  });
  await act(async () => {
    render(<DesktopApp />);
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(5000);
  });
  expect(
    screen.getAllByRole('status').some((element) => !element.closest('#desktop-workbench')),
  ).toBe(true);
  await act(async () => {
    finish();
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(4500);
  });
  expect(checks).toBeGreaterThan(2);
});

it('waits for a mounted workbench and a paint before acknowledging that exact launch', async () => {
  fixture();
  const frames: FrameRequestCallback[] = [];
  vi.stubGlobal('requestAnimationFrame', (fn: FrameRequestCallback) => frames.push(fn));
  native.mockImplementation(async (name) =>
    name === 'desktop_status' ? { ...status, activity: grant } : undefined,
  );
  render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  expect(native).not.toHaveBeenCalledWith('desktop_ui_ready', expect.anything());
  await act(async () => {
    frames.shift()?.(0);
  });
  expect(native).not.toHaveBeenCalledWith('desktop_ui_ready', expect.anything());
  await act(async () => {
    frames.shift()?.(16);
  });
  expect(native).toHaveBeenCalledWith('desktop_ui_ready', { launchId: 'candidate' });
});

it.each(['original', 'replacement'])(
  'recovers after a reversible close into %s exactly once',
  async (next) => {
    fixture();
    vi.useFakeTimers();
    const running = (id: string) => ({
      ...status,
      activity: { ...grant, launch_id: id, mode: 'ordinary', pending: false },
    });
    let reply: unknown = running('original');
    native.mockImplementation(async () => reply);
    await act(async () => {
      render(<DesktopApp />);
    });
    expect(api.getCurrentUser).toHaveBeenCalledTimes(1);
    const draft = screen.getByLabelText('Draft') as HTMLInputElement;
    fireEvent.change(draft, { target: { value: 'Keep this unsent' } });
    reply = { state: 'closing' };
    await act(async () => {
      await vi.advanceTimersByTimeAsync(4000);
    });
    expect(screen.queryByRole('textbox', { name: 'Draft' })).toBeNull();
    reply = running(next);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(10000);
    });
    expect(screen.getByRole('textbox', { name: 'Draft' })).toBe(draft);
    expect(draft.value).toBe('Keep this unsent');
    expect(api.getCurrentUser).toHaveBeenCalledTimes(2);
    expect(native.mock.calls.every(([command]) => command === 'desktop_status')).toBe(true);
  },
);

it('keeps an unsaved draft through closing, failed restart and explicit retry', async () => {
  fixture();
  vi.useFakeTimers();
  let reply: unknown = status;
  native.mockImplementation(async (command) => (command === 'desktop_status' ? reply : undefined));
  await act(async () => {
    render(<DesktopApp />);
  });
  const draft = screen.getByLabelText('Draft') as HTMLInputElement;
  fireEvent.change(draft, { target: { value: 'Unsent and not persisted' } });
  reply = { state: 'closing' };
  await act(async () => {
    await vi.advanceTimersByTimeAsync(4000);
  });
  reply = { state: 'error', error: 'Could not reopen' };
  await act(async () => {
    await vi.advanceTimersByTimeAsync(1100);
  });
  const retry = screen.getByRole('button', { name: 'Try again' });
  expect(document.activeElement).toBe(retry);
  expect(screen.queryByRole('textbox')).toBeNull();
  reply = status;
  await act(async () => {
    fireEvent.click(retry);
  });
  expect(screen.getByRole('textbox')).toBe(draft);
  expect(draft.value).toBe('Unsent and not persisted');
  expect(native.mock.calls.filter(([command]) => command === 'desktop_retry')).toHaveLength(1);
});

it('withdraws chat drawer capability while the workbench settles and restores it after', async () => {
  fixture();
  vi.useFakeTimers();
  let reply: unknown = status;
  native.mockImplementation(async (command) => (command === 'desktop_status' ? reply : undefined));
  await act(async () => {
    render(<DesktopApp />);
  });
  const panel = document.getElementById('chat-workbench-panel') as HTMLElement;
  expect(panel.dataset.routeActive).toBe('true');
  const draft = screen.getByLabelText('Draft') as HTMLInputElement;
  fireEvent.change(draft, { target: { value: 'Still unsent while settling' } });
  reply = { state: 'settling', step: 'service' };
  await act(async () => {
    await vi.advanceTimersByTimeAsync(4000);
  });
  expect(document.getElementById('desktop-workbench')?.style.display).toBe('none');
  expect(panel.dataset.routeActive).toBe('false');
  expect(draft.value).toBe('Still unsent while settling');
  reply = status;
  await act(async () => {
    await vi.advanceTimersByTimeAsync(4000);
  });
  expect(panel.dataset.routeActive).toBe('true');
  expect(screen.getByLabelText('Draft')).toBe(draft);
  expect(draft.value).toBe('Still unsent while settling');
});

it('detects a replacement that completed between polls and discards the prior owner', async () => {
  fixture();
  vi.useFakeTimers();
  let id = 'first';
  native.mockImplementation(async () => ({
    ...status,
    activity: { ...grant, launch_id: id, pending: false },
  }));
  await act(async () => {
    render(<DesktopApp />);
  });
  const old = screen.getByLabelText('Draft');
  id = 'next';
  vi.mocked(api.getCurrentUser).mockResolvedValue({ id: 'replacement-owner' } as Awaited<
    ReturnType<typeof api.getCurrentUser>
  >);
  await act(async () => {
    await vi.advanceTimersByTimeAsync(8500);
  });
  expect(api.getCurrentUser).toHaveBeenCalledTimes(2);
  expect(screen.getByLabelText('Draft')).not.toBe(old);
});

it('discards replies to an obsolete bootstrap before mounting a new owner', async () => {
  fixture();
  vi.useFakeTimers();
  let id = 'prior';
  let finish!: (owner: Awaited<ReturnType<typeof api.getCurrentUser>>) => void;
  vi.mocked(api.getCurrentUser).mockImplementationOnce(
    () =>
      new Promise((resolve) => {
        finish = resolve;
      }),
  );
  native.mockImplementation(async () => ({
    ...status,
    activity: { ...grant, pending: false, launch_id: id },
  }));
  await act(async () => {
    render(<DesktopApp />);
  });
  id = 'next';
  await act(async () => {
    finish({ id: 'obsolete' } as Awaited<ReturnType<typeof api.getCurrentUser>>);
  });
  expect(screen.queryByLabelText('Draft')).toBeNull();
  await act(async () => {
    await vi.advanceTimersByTimeAsync(5000);
  });
  expect(api.getCurrentUser).toHaveBeenCalledTimes(2);
  expect(screen.getByLabelText('Draft')).toBeTruthy();
});

it('allows a bounded status recheck while the copy is still owned, then a controlled retry', async () => {
  fixture();
  let reply: unknown = { state: 'settling' };
  native.mockImplementation(async (cmd) => (cmd === 'desktop_status' ? reply : undefined));
  render(<DesktopApp />);
  const recheck = await screen.findByRole('button', { name: 'Recheck status' });
  fireEvent.click(recheck);
  await waitFor(() => expect(native).toHaveBeenCalledTimes(2));
  expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull();
  reply = { state: 'copy-stopped', error: 'Upgrade preparation stopped.' };
  fireEvent.click(recheck);
  const retry = await screen.findByRole('button', { name: 'Try again' });
  reply = status;
  fireEvent.click(retry);
  await screen.findByLabelText('Draft');
  expect(native.mock.calls.filter(([cmd]) => cmd === 'desktop_retry')).toHaveLength(1);
  expect(native.mock.calls.some(([cmd]) => cmd === 'desktop_install_update')).toBe(false);
});

it('does not acknowledge a failed bootstrap and offers recovery for the failed candidate', async () => {
  fixture();
  vi.mocked(apiFetch).mockRejectedValue(new Error('unavailable'));
  native.mockImplementation(async (name) =>
    name === 'desktop_status' ? { ...status, activity: grant } : undefined,
  );
  render(<DesktopApp />);
  await screen.findByRole('button', { name: 'Try again' });
  expect(native).not.toHaveBeenCalledWith('desktop_ui_ready', expect.anything());
  expect(native).toHaveBeenCalledWith('desktop_start_failed', { launchId: 'candidate' });
});

it('never claims a successful restore for an interrupted transfer requiring restart', async () => {
  fixture();
  native.mockResolvedValue({ ...status, activity: { ...grant, restart: true } });
  render(<DesktopApp />);
  await screen.findByRole('button', { name: 'Restart Ragtime' });
  expect(screen.queryByText(/backup restored/i)).toBeNull();
});

it('targets the verified ordinary live service for recovery and a manual restart', async () => {
  fixture();
  vi.mocked(api.getCurrentUser).mockRejectedValueOnce(new Error('bootstrap unavailable'));
  let launch = 'live';
  native.mockImplementation(async (command) => {
    if (command === 'desktop_status')
      return { ...status, activity: { ...status.activity, launch_id: launch } };
    if (command === 'desktop_switch_profile') return false;
    if (command === 'desktop_retry') launch = 'replacement';
  });
  render(<DesktopApp />);
  const retry = await screen.findByRole('button', { name: 'Try again' });
  fireEvent.click(screen.getByText(/Profile recovery/i));
  fireEvent.click(screen.getByRole('button', { name: 'Create empty profile' }));
  await waitFor(() =>
    expect(native).toHaveBeenCalledWith('desktop_switch_profile', {
      action: 'empty',
      launchId: 'live',
    }),
  );
  fireEvent.click(retry);
  await screen.findByLabelText('Draft');
  expect(native).toHaveBeenCalledWith('desktop_retry', { launchId: 'live' });
  expect(api.getCurrentUser).toHaveBeenCalledTimes(2);
});

it('retires the failed activation before shutdown even when focus arrives during failure', async () => {
  fixture();
  vi.useFakeTimers();
  let reply: unknown = { ...status, activity: grant };
  let finish!: () => void;
  native.mockImplementation(async (command) => {
    if (command === 'desktop_status') return reply;
    if (command === 'desktop_ui_ready') throw new Error('rejected');
    if (command === 'desktop_start_failed') {
      reply = { state: 'error' };
      return new Promise<void>((resolve) => {
        finish = resolve;
      });
    }
  });
  await act(async () => {
    render(<DesktopApp />);
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(100);
  });
  await act(async () => {
    window.dispatchEvent(new Event('focus'));
    await vi.advanceTimersByTimeAsync(9000);
  });
  await act(async () => {
    finish();
  });
  await act(async () => {
    window.dispatchEvent(new Event('focus'));
    await vi.advanceTimersByTimeAsync(5000);
  });
  expect(native.mock.calls.filter(([name]) => name === 'desktop_retry')).toHaveLength(0);
  reply = status;
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
  });
  expect(screen.getByLabelText('Draft')).toBeTruthy();
  expect(native.mock.calls.filter(([name]) => name === 'desktop_retry')).toHaveLength(1);
});

it.each(['same', 'reaped', 'replacement', 'settling', 'unavailable'])(
  'reconciles a rejected live profile switch: %s',
  async (outcome) => {
    fixture();
    vi.useFakeTimers();
    vi.mocked(api.getCurrentUser).mockRejectedValueOnce(new Error('bootstrap failed'));
    const replacement = { ...status, activity: { ...status.activity, launch_id: 'replacement' } };
    let reply: unknown = status;
    let rechecking = false;
    let checks = 0;
    native.mockImplementation(async (command) => {
      if (command === 'desktop_status') {
        if (rechecking && ++checks === 1 && outcome === 'unavailable')
          throw new Error('transition');
        return reply;
      }
      if (command === 'desktop_switch_profile') {
        rechecking = true;
        if (outcome === 'reaped')
          reply = {
            state: 'error',
            failed_launch_id: null,
            previous: '0.1.0',
            error: 'Upgrade stopped',
          };
        if (outcome === 'replacement' || outcome === 'unavailable') reply = replacement;
        if (outcome === 'settling') reply = { state: 'settling', step: 'service' };
        throw new Error('selection failed');
      }
      if (command === 'desktop_retry') reply = replacement;
    });
    await act(async () => {
      render(<DesktopApp />);
    });
    fireEvent.click(screen.getByText(/profile recovery/i));
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Create empty profile' }));
    });
    expect(checks).toBeGreaterThan(0);
    if (outcome === 'settling') {
      expect(screen.getByRole('button', { name: 'Recheck status' })).toBeTruthy();
      reply = replacement;
    }
    await act(async () => {
      await vi.advanceTimersByTimeAsync(9200);
    });
    expect(native.mock.calls.filter(([cmd]) => cmd === 'desktop_switch_profile')).toHaveLength(1);
    expect(native.mock.calls.some(([cmd]) => cmd === 'desktop_retry')).toBe(false);
    if (outcome === 'same' || outcome === 'reaped') {
      if (outcome === 'reaped')
        expect(screen.getByRole('button', { name: /previous version.*0.1.0/i })).toBeTruthy();
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
      });
      expect(native.mock.calls.filter(([cmd]) => cmd === 'desktop_retry')).toEqual(
        outcome === 'same' ? [['desktop_retry', { launchId: 'candidate' }]] : [['desktop_retry']],
      );
    }
    expect(screen.getByRole('textbox', { name: 'Draft' })).toBeTruthy();
    expect(api.getCurrentUser).toHaveBeenCalledTimes(2);
  },
);

it('ignores a failed-switch status that completes after a newer explicit retry', async () => {
  fixture();
  vi.mocked(api.getCurrentUser).mockRejectedValueOnce(new Error('bootstrap failed'));
  let inFlight = false;
  let finish!: (next: unknown) => void;
  native.mockImplementation(async (command) => {
    if (command === 'desktop_switch_profile') {
      inFlight = true;
      throw new Error('rejected');
    }
    if (command === 'desktop_retry') inFlight = false;
    if (command === 'desktop_status' && inFlight)
      return new Promise((resolve) => {
        finish = resolve;
      });
    return status;
  });
  render(<DesktopApp />);
  const retry = await screen.findByRole('button', { name: 'Try again' });
  fireEvent.click(screen.getByText(/profile recovery/i));
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Create empty profile' }));
  });
  expect(finish).toBeTypeOf('function');
  await act(async () => {
    fireEvent.click(retry);
  });
  const draft = screen.getByRole('textbox', { name: 'Draft' });
  await act(async () => {
    finish({ state: 'error', error: 'stale' });
  });
  expect(screen.getByRole('textbox', { name: 'Draft' })).toBe(draft);
  expect(screen.queryByRole('alert')).toBeNull();
  expect(api.getCurrentUser).toHaveBeenCalledTimes(2);
});

it.each([
  ['busy', 1],
  ['service', 0],
  ['copy', 0],
] as const)(
  'waits out %s contention without spending a different operation’s retry',
  async (step, expected) => {
    fixture();
    vi.useFakeTimers();
    let reply: unknown = status;
    native.mockImplementation(async (command) => {
      if (command === 'desktop_status') return reply;
      if (command === 'desktop_retry')
        reply = { ...status, activity: { ...status.activity, launch_id: 'new' } };
    });
    await act(async () => {
      render(<DesktopApp />);
    });
    reply = { state: 'settling', step };
    await act(async () => {
      await vi.advanceTimersByTimeAsync(8000);
    });
    expect(native.mock.calls.some(([name]) => name === 'desktop_retry')).toBe(false);
    reply = { state: 'error' };
    await act(async () => {
      await vi.advanceTimersByTimeAsync(9500);
    });
    expect(native.mock.calls.filter(([name]) => name === 'desktop_retry')).toHaveLength(expected);
    if (expected) expect(screen.getByRole('textbox')).toBeTruthy();
    else expect(screen.getByRole('button', { name: 'Try again' })).toBeTruthy();
  },
);

it.each([
  ['anthropic', 'Reject key', /Anthropic.*API key/, 'desktop-provider-key'],
  ['anthropic', 'Throttle', /Anthropic.*minute/, 'desktop-provider-options'],
  ['openai_compatible', 'Throttle', /^Your server.*minute/, 'desktop-provider-options'],
  [
    'openai_compatible',
    'Out of credit',
    /Add credit with that service/,
    'desktop-provider-options',
  ],
] as const)(
  'routes %s failure %s to the right action and Settings field',
  async (provider, action, message, target) => {
    fixture();
    native.mockResolvedValue(status);
    const previous = vi.mocked(apiFetch).getMockImplementation()!;
    vi.mocked(apiFetch).mockImplementation(async (path, ...args) =>
      path === '/desktop/provider'
        ? Response.json({
            configured: true,
            provider,
            model: 'claude',
            base_url: provider === 'anthropic' ? null : 'https://example.org/v1',
            has_key: true,
          })
        : previous(path, ...args),
    );
    render(<DesktopApp />);
    fireEvent.click(await screen.findByRole('button', { name: action }));
    expect(screen.getByRole('alert').textContent).toMatch(message);
    fireEvent.click(screen.getByRole('button', { name: 'AI provider settings' }));
    await waitFor(() => expect(document.activeElement?.closest(`#${target}`)).toBeTruthy());
  },
);

it('shows the selected display name after connecting rather than a raw model identifier', async () => {
  fixture();
  native.mockResolvedValue(status);
  const previous = vi.mocked(apiFetch).getMockImplementation()!;
  vi.mocked(apiFetch).mockImplementation(async (path, ...args) => {
    if (path === '/desktop/provider/test')
      return Response.json({
        models: [{ id: 'hosted-v1', name: 'Chat Model', context_limit: 8192 }],
      });
    if (path === '/desktop/provider' && args[0]?.method === 'PUT')
      return Response.json({
        configured: true,
        provider: 'openai',
        model: 'hosted-v1',
        base_url: null,
        has_key: true,
      });
    return previous(path, ...args);
  });
  render(<DesktopApp />);
  fireEvent.change(await screen.findByLabelText('API key'), { target: { value: 'synthetic' } });
  fireEvent.click(screen.getByRole('button', { name: 'Show models' }));
  fireEvent.click(await screen.findByRole('button', { name: 'Save' }));
  await waitFor(() => expect(screen.getByRole('status').textContent).toContain('Chat Model'));
  fireEvent.click(screen.getByRole('button', { name: 'Ready' }));
  expect(document.getElementById('desktop-status-popover')?.textContent).toContain('Chat Model');
  expect(document.getElementById('desktop-status-popover')?.textContent).not.toContain('Address:');
});

it('does not discard an unconfigured recovery model during bootstrap', async () => {
  fixture();
  native.mockResolvedValue(status);
  const previous = vi.mocked(apiFetch).getMockImplementation()!;
  vi.mocked(apiFetch).mockImplementation(async (path, ...args) =>
    path === '/desktop/provider'
      ? Response.json({
          configured: false,
          provider: 'openai',
          model: 'old-model',
          base_url: null,
          needs: 'openai_key',
        })
      : previous(path, ...args),
  );
  render(<DesktopApp />);
  const reason = await screen.findByText(/old-model/);
  expect(document.activeElement).toBe(screen.getByLabelText('API key'));
  expect(document.activeElement?.getAttribute('aria-describedby')).toBe(reason.id);
  expect(screen.queryByRole('alert')).toBeNull();
  expect(document.getElementById('desktop-notice-slot')).toBeNull();
  expect(screen.getByText('Needs key')).toBeDefined();
});

it('opens a replacement in Settings with only its newly bootstrapped endpoint', async () => {
  fixture();
  let name = 'old';
  const previous = vi.mocked(apiFetch).getMockImplementation()!;
  vi.mocked(apiFetch).mockImplementation(async (path, ...args) =>
    path === '/desktop/provider'
      ? Response.json({
          configured: true,
          provider: 'openai_compatible',
          base_url: `https://${name}.invalid/v1`,
          model: name,
        })
      : previous(path, ...args),
  );
  native.mockImplementation(async () => ({
    ...status,
    activity: { ...status.activity, launch_id: name },
  }));
  render(<DesktopApp />);
  fireEvent.click(await screen.findByRole('button', { name: 'Settings' }));
  fireEvent.change(screen.getByLabelText(/^API key/), {
    target: { value: 'discard-before-rebinding' },
  });
  name = 'replacement';
  await act(async () => {
    window.dispatchEvent(new Event('focus'));
  });
  expect((screen.getByLabelText('Server address') as HTMLInputElement).value).toBe(
    'https://replacement.invalid/v1',
  );
  expect((screen.getByLabelText(/^API key/) as HTMLInputElement).value).toBe('');
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Show models' }));
  });
  const tested = vi
    .mocked(apiFetch)
    .mock.calls.filter(([path]) => path === '/desktop/provider/test');
  expect(tested).toHaveLength(1);
  expect(JSON.parse(String(tested[0][1]?.body))).toEqual({
    provider: 'openai_compatible',
    base_url: 'https://replacement.invalid/v1',
  });
});

it.each([null, 'unrelated'])(
  'does not restart after a missed deliberate stop or stale death (%s)',
  async (failed_launch_id) => {
    fixture();
    vi.useFakeTimers();
    let reply: unknown = status;
    native.mockImplementation(async (command) =>
      command === 'desktop_status' ? reply : undefined,
    );
    await act(async () => {
      render(<DesktopApp />);
    });
    reply = { state: 'error', failed_launch_id };
    await act(async () => {
      await vi.advanceTimersByTimeAsync(9000);
    });
    expect(native.mock.calls.filter(([cmd]) => cmd === 'desktop_retry')).toHaveLength(0);
    expect(screen.getByRole('button', { name: 'Try again' })).toBeTruthy();
  },
);

it('rechecks a busy retry race and restarts only the launch that died', async () => {
  fixture();
  vi.useFakeTimers();
  let reply: unknown = status;
  let busy = true;
  let restarts = 0;
  native.mockImplementation(async (command, args) => {
    if (command === 'desktop_status') return reply;
    if (command === 'desktop_retry') {
      if (busy) throw 'Finish the current operation and try again.';
      if ((args as { failedLaunchId: string }).failedLaunchId !== 'candidate')
        throw new Error('Wrong identity');
      restarts += 1;
      reply = { ...status, activity: { ...status.activity, launch_id: 'replacement' } };
    }
  });
  await act(async () => {
    render(<DesktopApp />);
  });
  reply = { state: 'error', failed_launch_id: 'candidate' };
  await act(async () => {
    await vi.advanceTimersByTimeAsync(4100);
  });
  expect(restarts).toBe(0);
  busy = false;
  await act(async () => {
    await vi.advanceTimersByTimeAsync(9500);
  });
  expect(restarts).toBe(1);
  expect(screen.getByRole('textbox')).toBeTruthy();
});

it('keeps the composer mounted during a single reconnect and uses native HTTPS handoff', async () => {
  fixture();
  let release!: () => void;
  const retry = new Promise<void>((resolve) => {
    release = resolve;
  });
  let alive = true;
  native.mockImplementation(async (name) => {
    if (name === 'desktop_status') return alive ? status : { state: 'error' };
    if (name === 'desktop_retry') return retry;
  });
  render(<DesktopApp />);
  const draft = await screen.findByLabelText('Draft');
  fireEvent.click(screen.getByRole('link', { name: 'Help' }));
  expect(native).toHaveBeenCalledWith('desktop_open_link', { url: 'https://manual.example/help' });
  alive = false;
  act(() => {
    window.dispatchEvent(new Event('focus'));
  });
  await waitFor(() =>
    expect(native).toHaveBeenCalledWith('desktop_retry', { failedLaunchId: 'candidate' }),
  );
  expect(screen.getByLabelText('Draft')).toBe(draft);
  expect(draft.closest('section')?.getAttribute('aria-busy')).toBe('true');
  alive = true;
  await act(async () => {
    release();
  });
  await waitFor(() =>
    expect(screen.getByLabelText('Draft').closest('section')?.getAttribute('aria-busy')).toBe(
      'false',
    ),
  );
  expect(screen.getByLabelText('Draft')).toBe(draft);
});

async function openSettings(platform: string | undefined, tray: string | null = null) {
  fixture(tray);
  native.mockImplementation(async (command) =>
    command === 'desktop_status' ? { ...status, platform } : undefined,
  );
  render(<DesktopApp />);
  fireEvent.click(await screen.findByRole('button', { name: 'Settings' }));
}

it('hides the tray switch on Linux and never asks the shell for a tray', async () => {
  await openSettings('linux');
  await waitFor(() => expect(localStorage.removeItem).toHaveBeenCalledWith('desktop-tray'));
  expect(screen.queryByLabelText(/system tray/i)).toBeNull();
  expect(screen.getByRole('heading', { name: 'Appearance' })).toBeTruthy();
  expect(native.mock.calls.some(([command]) => command === 'desktop_tray')).toBe(false);
});

it('removes a stored tray choice on Linux quietly, with no notice', async () => {
  await openSettings('linux', 'true');
  await waitFor(() => expect(localStorage.removeItem).toHaveBeenCalledWith('desktop-tray'));
  expect(native.mock.calls.some(([command]) => command === 'desktop_tray')).toBe(false);
  expect(screen.queryByText('The system tray is unavailable.')).toBeNull();
  expect(localStorage.setItem).not.toHaveBeenCalledWith('desktop-tray', expect.anything());
});

it('leaves the stored tray choice and the shell alone until the platform is known', async () => {
  await openSettings(undefined, 'true');
  expect(screen.queryByLabelText(/system tray/i)).toBeNull();
  expect(native.mock.calls.some(([command]) => command === 'desktop_tray')).toBe(false);
  expect(localStorage.removeItem).not.toHaveBeenCalledWith('desktop-tray');
});

it.each(['macos', 'windows'])(
  'keeps the tray switch on %s and switches the tray on from the stored choice',
  async (platform) => {
    await openSettings(platform, 'true');
    const tray = (await screen.findByLabelText(/system tray/i)) as HTMLInputElement;
    expect(tray.checked).toBe(true);
    await waitFor(() => expect(native).toHaveBeenCalledWith('desktop_tray', { enabled: true }));
    expect(localStorage.removeItem).not.toHaveBeenCalledWith('desktop-tray');
  },
);

it('shows the tray notice on macOS when the shell cannot provide a tray', async () => {
  fixture('true');
  native.mockImplementation(async (command) => {
    if (command === 'desktop_status') return status;
    if (command === 'desktop_tray') throw new Error('unavailable');
  });
  render(<DesktopApp />);
  fireEvent.click(await screen.findByRole('button', { name: 'Settings' }));
  expect(await screen.findByText('The system tray is unavailable.')).toBeTruthy();
  expect((screen.getByLabelText(/system tray/i) as HTMLInputElement).checked).toBe(false);
  expect(localStorage.removeItem).toHaveBeenCalledWith('desktop-tray');
});
