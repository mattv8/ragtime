import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { apiFetch } from '@/api/client';
import { invoke } from '@tauri-apps/api/core';
import { DesktopProviderSignIn, type DesktopSignInProvider } from './DesktopProviderSignIn';
import { DesktopModelSetup } from '../DesktopModelSetup';

vi.mock('@/api/client', () => ({ apiFetch: vi.fn() }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }));

const request = vi.mocked(apiFetch);
const open = vi.mocked(invoke);

type Handler = (init?: RequestInit) => Response | Promise<Response>;
type Routes = Record<string, Handler>;

/** Mock backend keyed by `METHOD /path`. Unlisted calls fail the test. */
function mockBackend(routes: Routes) {
  request.mockImplementation((url: string, init?: RequestInit) => {
    const key = `${init?.method ?? 'GET'} ${url}`;
    const handler = routes[key];
    if (!handler) {
      return Promise.reject(new Error(`unexpected request ${key}`));
    }
    return Promise.resolve(handler(init));
  });
}

/** Requests made so far, as `METHOD /path`, optionally filtered by prefix. */
function calls(prefix = ''): string[] {
  return request.mock.calls
    .map(([url, init]) => `${(init as RequestInit | undefined)?.method ?? 'GET'} ${url}`)
    .filter((key) => key.startsWith(prefix));
}

/** Last JSON body sent for a `METHOD /path` key. */
function lastBody(key: string): unknown {
  const bodies = bodiesOf(key);
  return bodies[bodies.length - 1];
}

function bodiesOf(key: string): unknown[] {
  return request.mock.calls
    .filter(([url, init]) => `${(init as RequestInit | undefined)?.method ?? 'GET'} ${url}` === key)
    .map(([, init]) => {
      const body = (init as RequestInit | undefined)?.body;
      return body ? JSON.parse(String(body)) : undefined;
    });
}

const json = (body: unknown, status = 200) => Response.json(body, { status });

const DEVICE_START = {
  success: true,
  request_id: 'req-1',
  verification_uri: 'https://github.com/login/device',
  verification_uri_complete: 'https://github.com/login/device?user_code=ABCD-1234',
  user_code: 'ABCD-1234',
  interval: 5,
  expires_in: 60,
  deployment_type: 'github.com',
  enterprise_url: null,
};

const CLAUDE_START = {
  success: true,
  request_id: 'claude-1',
  authorization_url: 'https://claude.ai/oauth/authorize?state=abc',
  state: 'abc',
  expires_in: 120,
  message: 'Open the authorization page.',
};

beforeEach(() => {
  // Fully manual clock: `shouldAdvanceTime` let wall-clock ticks move the fake clock during a test.
  vi.useFakeTimers();
  request.mockReset();
  open.mockReset();
  open.mockResolvedValue(undefined);
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

async function flush() {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(0);
  });
}

async function advance(ms: number) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
}

function renderSignIn(provider: DesktopSignInProvider, onConnected = vi.fn()) {
  const view = render(<DesktopProviderSignIn provider={provider} onConnected={onConnected} />);
  return { ...view, onConnected };
}

describe('hidden disconnect controls', () => {
  it.each(['github_copilot', 'claude_code'] as const)(
    'hides disconnect for %s',
    async (provider) => {
      mockBackend({
        [`GET /desktop/provider-auth/${provider}/status`]: () =>
          json({ connected: true, installed: true, executable: 'claude' }),
      });
      render(<DesktopProviderSignIn provider={provider} hideDisconnect />);
      await flush();
      expect(screen.queryByRole('button', { name: 'Disconnect' })).toBeNull();
    },
  );
});

describe('DesktopModelSetup with real sign-in', () => {
  const discovery = () => json({ models: [{ id: 'one', name: 'Model One', context_limit: 8192 }] });

  it('ignores Claude completion status after switching away and back', async () => {
    let resolveStatus!: (response: Response) => void;
    const status = new Promise<Response>((resolve) => {
      resolveStatus = resolve;
    });
    let count = 0;
    mockBackend({
      'GET /desktop/provider-auth/claude_code/status': () => {
        count += 1;
        if (count === 2) return status;
        return json({ connected: count > 2, installed: true });
      },
      'POST /desktop/provider-auth/claude_code/start': () => json(CLAUDE_START),
      'POST /desktop/provider-auth/claude_code/complete': () => json({ status: 'connected' }),
      'POST /desktop/provider/test': discovery,
    });
    render(
      <DesktopModelSetup
        initial={{ provider: 'claude_code', base_url: null }}
        onConnected={vi.fn()}
      />,
    );
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();
    fireEvent.change(screen.getByLabelText('Authorization code'), { target: { value: 'code' } });
    fireEvent.click(screen.getByRole('button', { name: 'Submit code' }));
    await flush();
    fireEvent.click(document.getElementById('desktop-setup-step-provider-trigger')!);
    fireEvent.change(document.getElementById('desktop-provider-select')!, {
      target: { value: 'ollama' },
    });
    fireEvent.click(document.getElementById('desktop-setup-step-provider-trigger')!);
    fireEvent.change(document.getElementById('desktop-provider-select')!, {
      target: { value: 'claude_code' },
    });
    await flush();
    await act(async () => {
      resolveStatus(json({ connected: true, installed: true }));
    });
    await flush();
    expect(calls('POST /desktop/provider/test')).toHaveLength(0);
  });

  it('does not let an old cancel resync clear a successful retry', async () => {
    let resolveStatus!: (response: Response) => void;
    const status = new Promise<Response>((resolve) => {
      resolveStatus = resolve;
    });
    let count = 0;
    mockBackend({
      'GET /desktop/provider-auth/github_copilot/status': () =>
        ++count === 1 ? json({ connected: false }) : status,
      'POST /desktop/provider-auth/github_copilot/start': () => json(DEVICE_START),
      'POST /desktop/provider-auth/github_copilot/cancel': () =>
        json({ status: 'cancelled', outcome: 'won' }),
      'POST /desktop/provider-auth/github_copilot/poll': () => json({ status: 'connected' }),
      'POST /desktop/provider/test': discovery,
    });
    render(
      <DesktopModelSetup
        initial={{ provider: 'github_copilot', base_url: null }}
        onConnected={vi.fn()}
      />,
    );
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();
    await advance(5000);
    expect(screen.getByLabelText('Default model')).toBeTruthy();
    const signal = request.mock.calls.find(([url]) => url === '/desktop/provider/test')?.[1]
      ?.signal as AbortSignal;
    await act(async () => {
      resolveStatus(json({ connected: false }));
    });
    await flush();
    expect(signal.aborted).toBe(false);
    expect(screen.getByText('GitHub Copilot Model One')).toBeTruthy();
  });

  it('discovers exactly once when cancellation is too late', async () => {
    mockBackend({
      'GET /desktop/provider-auth/github_copilot/status': () => json({ connected: false }),
      'POST /desktop/provider-auth/github_copilot/start': () => json(DEVICE_START),
      'POST /desktop/provider-auth/github_copilot/cancel': () =>
        json({ status: 'connected', outcome: 'too_late' }),
      'POST /desktop/provider/test': discovery,
    });
    render(
      <DesktopModelSetup
        initial={{ provider: 'github_copilot', base_url: null }}
        onConnected={vi.fn()}
      />,
    );
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    await flush();
    expect(calls('POST /desktop/provider/test')).toHaveLength(1);
    expect(screen.getByLabelText('Default model')).toBeTruthy();
  });
});

describe('DesktopProviderSignIn: device providers', () => {
  it('shows the stored connection state on mount without signalling connected', async () => {
    mockBackend({
      'GET /desktop/provider-auth/github_copilot/status': () =>
        json({ connected: true, base_url: 'https://api.githubcopilot.com' }),
    });

    const { onConnected } = renderSignIn('github_copilot');
    await flush();

    expect(screen.getByText('GitHub Copilot is connected.')).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Reauthorize' }).className).toContain(
      'btn-secondary',
    );
    expect(onConnected).not.toHaveBeenCalled();
    expect(calls('POST')).toEqual([]);
  });

  it('starts sign-in, shows the code and opens the verification address in the system browser', async () => {
    mockBackend({
      'GET /desktop/provider-auth/github_copilot/status': () => json({ connected: false }),
      'POST /desktop/provider-auth/github_copilot/start': () => json(DEVICE_START),
      'POST /desktop/provider-auth/github_copilot/poll': () =>
        json({ success: true, status: 'pending', message: '' }),
    });

    renderSignIn('github_copilot');
    await flush();
    expect(screen.getByRole('button', { name: 'Authorize' }).className).not.toContain(
      'btn-secondary',
    );
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();

    expect(screen.getByText('ABCD-1234')).toBeTruthy();
    expect(screen.getByRole('status').textContent).toContain('Waiting for authorization');
    fireEvent.click(screen.getByRole('button', { name: 'Open GitHub Copilot authorization' }));
    await flush();
    expect(open).toHaveBeenCalledWith('desktop_open_link', {
      url: DEVICE_START.verification_uri_complete,
    });
  });

  it('keeps polling at the server-advised cadence and reports connected once', async () => {
    const polls = [
      json({ success: true, status: 'pending', message: '', retry_after_seconds: 7 }),
      json({ success: true, status: 'connected', message: 'Connected' }),
    ];
    mockBackend({
      'GET /desktop/provider-auth/github_copilot/status': () => json({ connected: false }),
      'POST /desktop/provider-auth/github_copilot/start': () => json(DEVICE_START),
      'POST /desktop/provider-auth/github_copilot/poll': () => polls.shift() ?? json({}),
    });

    const { onConnected } = renderSignIn('github_copilot');
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();

    await advance(5_000);
    expect(calls('POST /desktop/provider-auth/github_copilot/poll')).toHaveLength(1);
    await advance(6_999);
    expect(calls('POST /desktop/provider-auth/github_copilot/poll')).toHaveLength(1);
    await advance(1);
    await flush();

    expect(calls('POST /desktop/provider-auth/github_copilot/poll')).toHaveLength(2);
    expect(bodiesOf('POST /desktop/provider-auth/github_copilot/poll')).toEqual([
      { request_id: 'req-1' },
      { request_id: 'req-1' },
    ]);
    expect(onConnected).toHaveBeenCalledTimes(1);
    expect(screen.getByText('GitHub Copilot is connected.')).toBeTruthy();
    expect(calls('POST /desktop/provider-auth/github_copilot/cancel')).toEqual([]);
  });

  it('cancels the server request and stops polling when the user cancels', async () => {
    mockBackend({
      'GET /desktop/provider-auth/openai_codex/status': () => json({ connected: false }),
      'POST /desktop/provider-auth/openai_codex/start': () =>
        json({ ...DEVICE_START, request_id: 'codex-1', user_code: 'CODE-9' }),
      'POST /desktop/provider-auth/openai_codex/poll': () =>
        json({ success: true, status: 'pending', message: '' }),
      'POST /desktop/provider-auth/openai_codex/cancel': () =>
        json({ success: true, status: 'cancelled', outcome: 'won', message: 'Sign-in cancelled.' }),
    });

    renderSignIn('openai_codex');
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    await flush();

    expect(lastBody('POST /desktop/provider-auth/openai_codex/cancel')).toEqual({
      request_id: 'codex-1',
    });
    expect(screen.queryByText('CODE-9')).toBeNull();
    const pollsBefore = calls('POST /desktop/provider-auth/openai_codex/poll').length;
    await advance(30_000);
    expect(calls('POST /desktop/provider-auth/openai_codex/poll')).toHaveLength(pollsBefore);
    expect(screen.getByRole('button', { name: 'Authorize' })).toBeTruthy();
  });

  it('expires locally, cancels the request and offers a manual retry', async () => {
    mockBackend({
      'GET /desktop/provider-auth/github_copilot/status': () => json({ connected: false }),
      'POST /desktop/provider-auth/github_copilot/start': () => json(DEVICE_START),
      'POST /desktop/provider-auth/github_copilot/poll': () =>
        json({ success: true, status: 'pending', message: '' }),
      'POST /desktop/provider-auth/github_copilot/cancel': () => json({ success: true }),
    });

    renderSignIn('github_copilot');
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();
    await advance(60_000);
    await flush();

    expect(screen.getByRole('alert').textContent).toContain('expired');
    expect(lastBody('POST /desktop/provider-auth/github_copilot/cancel')).toEqual({
      request_id: 'req-1',
    });
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
    await flush();
    expect(calls('POST /desktop/provider-auth/github_copilot/start')).toHaveLength(2);
  });

  it('cancels the open request when the provider changes and loads the new provider status', async () => {
    mockBackend({
      'GET /desktop/provider-auth/github_copilot/status': () => json({ connected: false }),
      'POST /desktop/provider-auth/github_copilot/start': () => json(DEVICE_START),
      'POST /desktop/provider-auth/github_copilot/poll': () =>
        json({ success: true, status: 'pending', message: '' }),
      'POST /desktop/provider-auth/github_copilot/cancel': () => json({ success: true }),
      'GET /desktop/provider-auth/openai_codex/status': () => json({ connected: true }),
    });

    const { rerender, onConnected } = renderSignIn('github_copilot');
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();

    rerender(<DesktopProviderSignIn provider="openai_codex" onConnected={onConnected} />);
    await flush();

    expect(lastBody('POST /desktop/provider-auth/github_copilot/cancel')).toEqual({
      request_id: 'req-1',
    });
    expect(calls('GET /desktop/provider-auth/openai_codex/status')).toHaveLength(1);
    expect(screen.getByText('OpenAI Codex is connected.')).toBeTruthy();
    expect(onConnected).not.toHaveBeenCalled();
  });

  it('cancels a start response that arrives after the panel unmounted', async () => {
    let finishStart!: (response: Response) => void;
    mockBackend({
      'GET /desktop/provider-auth/github_copilot/status': () => json({ connected: false }),
      'POST /desktop/provider-auth/github_copilot/start': () =>
        new Promise<Response>((resolve) => {
          finishStart = resolve;
        }),
      'POST /desktop/provider-auth/github_copilot/cancel': () => json({ success: true }),
    });

    const { unmount } = renderSignIn('github_copilot');
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();
    unmount();
    await act(async () => {
      finishStart(json(DEVICE_START));
    });
    await flush();

    expect(lastBody('POST /desktop/provider-auth/github_copilot/cancel')).toEqual({
      request_id: 'req-1',
    });
    expect(calls('POST /desktop/provider-auth/github_copilot/poll')).toEqual([]);
  });

  it('cancels the request on unmount while waiting', async () => {
    mockBackend({
      'GET /desktop/provider-auth/github_copilot/status': () => json({ connected: false }),
      'POST /desktop/provider-auth/github_copilot/start': () => json(DEVICE_START),
      'POST /desktop/provider-auth/github_copilot/poll': () =>
        json({ success: true, status: 'pending', message: '' }),
      'POST /desktop/provider-auth/github_copilot/cancel': () => json({ success: true }),
    });

    const { unmount } = renderSignIn('github_copilot');
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();
    unmount();
    await flush();

    expect(lastBody('POST /desktop/provider-auth/github_copilot/cancel')).toEqual({
      request_id: 'req-1',
    });
  });

  it('refuses an authorization address that is not HTTPS and cancels that request', async () => {
    mockBackend({
      'GET /desktop/provider-auth/github_copilot/status': () => json({ connected: false }),
      'POST /desktop/provider-auth/github_copilot/start': () =>
        json({ ...DEVICE_START, verification_uri: 'http://github.com/login/device' }),
      'POST /desktop/provider-auth/github_copilot/cancel': () => json({ success: true }),
    });

    renderSignIn('github_copilot');
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();

    expect(screen.getByRole('alert').textContent).toContain('unexpected authorization address');
    expect(open).not.toHaveBeenCalled();
    expect(lastBody('POST /desktop/provider-auth/github_copilot/cancel')).toEqual({
      request_id: 'req-1',
    });
  });

  it('reports a failed poll with a manual retry and cancels the request', async () => {
    mockBackend({
      'GET /desktop/provider-auth/github_copilot/status': () => json({ connected: false }),
      'POST /desktop/provider-auth/github_copilot/start': () => json(DEVICE_START),
      'POST /desktop/provider-auth/github_copilot/poll': () => json({}, 500),
      'POST /desktop/provider-auth/github_copilot/cancel': () => json({ success: true }),
    });

    renderSignIn('github_copilot');
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();
    await advance(5_000);
    await flush();

    expect(screen.getByRole('alert').textContent).toContain('Request failed');
    expect(lastBody('POST /desktop/provider-auth/github_copilot/cancel')).toEqual({
      request_id: 'req-1',
    });
    expect(screen.getByRole('button', { name: 'Try again' })).toBeTruthy();
  });

  it('keeps Try again secondary when a reauthorization fails on a connected provider', async () => {
    mockBackend({
      'GET /desktop/provider-auth/github_copilot/status': () =>
        json({ connected: true, base_url: 'https://api.githubcopilot.com' }),
      'POST /desktop/provider-auth/github_copilot/start': () => json(DEVICE_START),
      'POST /desktop/provider-auth/github_copilot/poll': () => json({}, 500),
      'POST /desktop/provider-auth/github_copilot/cancel': () => json({ success: true }),
    });

    renderSignIn('github_copilot');
    await flush();
    expect(screen.getByRole('button', { name: 'Reauthorize' }).className).toContain(
      'btn-secondary',
    );
    fireEvent.click(screen.getByRole('button', { name: 'Reauthorize' }));
    await flush();
    await advance(5_000);
    await flush();

    expect(screen.getByRole('alert').textContent).toContain('Request failed');
    const tryAgain = screen.getByRole('button', { name: 'Try again' });
    expect(tryAgain.className).toContain('btn-secondary');
    expect(tryAgain.className).not.toMatch(/(^|\s)btn-primary(\s|$)/);
  });
});

describe('DesktopProviderSignIn: Claude Code', () => {
  const EXEC = '/desktop/provider-auth/claude_code/executable';

  it('requires an absolute path and explicit confirmation before saving an executable', async () => {
    mockBackend({
      'GET /desktop/provider-auth/claude_code/status': () =>
        json({ connected: false, installed: false, error: 'Choose the executable first.' }),
      [`PUT ${EXEC}`]: () =>
        json({ connected: false, installed: true, command: '/opt/claude', version: '2.1.300' }),
    });

    renderSignIn('claude_code');
    await flush();

    expect(screen.getByText('Choose the executable first.')).toBeTruthy();
    const save = () => screen.getByRole('button', { name: 'Save executable' }) as HTMLButtonElement;
    expect(save().disabled).toBe(true);
    expect(save().className).not.toContain('btn-secondary');

    fireEvent.change(screen.getByLabelText('Executable path'), { target: { value: 'claude' } });
    fireEvent.click(screen.getByRole('checkbox'));
    expect(save().disabled).toBe(true);

    fireEvent.change(screen.getByLabelText('Executable path'), {
      target: { value: '/opt/claude' },
    });
    expect(save().disabled).toBe(false);
    fireEvent.click(save());
    await flush();

    expect(bodiesOf(`PUT ${EXEC}`)).toEqual([{ path: '/opt/claude' }]);
    expect(screen.getByText(/Using \/opt\/claude/)).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Authorize' })).toBeTruthy();
  });

  it('keeps one filled primary button per state: secondary Reauthorize and Save executable when connected', async () => {
    mockBackend({
      'GET /desktop/provider-auth/claude_code/status': () =>
        json({ connected: true, installed: true, command: '/opt/claude' }),
    });

    renderSignIn('claude_code');
    await flush();
    expect(screen.getByRole('button', { name: 'Reauthorize' }).className).toContain(
      'btn-secondary',
    );

    fireEvent.click(screen.getByRole('button', { name: 'Change executable' }));
    await flush();
    expect(screen.getByRole('button', { name: 'Save executable' }).className).toContain(
      'btn-secondary',
    );
  });

  it('keeps Authorize primary when Claude Code is disconnected', async () => {
    mockBackend({
      'GET /desktop/provider-auth/claude_code/status': () =>
        json({ connected: false, installed: true, command: '/opt/claude' }),
    });

    renderSignIn('claude_code');
    await flush();
    const authorize = screen.getByRole('button', { name: 'Authorize' });
    expect(authorize.className).toContain('btn');
    expect(authorize.className).not.toContain('btn-secondary');
  });

  it('never starts a sign-in on its own and shows the approved executable', async () => {
    mockBackend({
      'GET /desktop/provider-auth/claude_code/status': () =>
        json({ connected: false, installed: true, command: '/opt/claude' }),
    });

    renderSignIn('claude_code');
    await flush();
    await advance(30_000);

    expect(screen.getByText(/Using \/opt\/claude/)).toBeTruthy();
    expect(calls('POST')).toEqual([]);
  });

  it('opens the browser sign-in, accepts a pasted code and reports connected once', async () => {
    mockBackend({
      'GET /desktop/provider-auth/claude_code/status': () =>
        json({ connected: false, installed: true, command: '/opt/claude' }),
      'POST /desktop/provider-auth/claude_code/start': () => json(CLAUDE_START),
      'POST /desktop/provider-auth/claude_code/complete': () =>
        json({ success: true, status: 'connected', message: 'Connected' }),
    });

    const { onConnected } = renderSignIn('claude_code');
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();

    expect(open).toHaveBeenCalledWith('desktop_open_link', { url: CLAUDE_START.authorization_url });
    fireEvent.change(screen.getByLabelText('Authorization code'), {
      target: { value: '  paste-code  ' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Submit code' }));
    await flush();

    expect(bodiesOf('POST /desktop/provider-auth/claude_code/complete')).toEqual([
      { request_id: 'claude-1', code: 'paste-code' },
    ]);
    expect(onConnected).toHaveBeenCalledTimes(1);
    expect(calls('POST /desktop/provider-auth/claude_code/cancel')).toEqual([]);
  });

  it('hides the paste step and shows a checking message while the post-connect status is pending', async () => {
    let resolveStatus!: (response: Response) => void;
    let statusCount = 0;
    mockBackend({
      'GET /desktop/provider-auth/claude_code/status': () => {
        statusCount += 1;
        if (statusCount === 1) {
          return json({ connected: false, installed: true, command: '/opt/claude' });
        }
        return new Promise<Response>((resolve) => {
          resolveStatus = resolve;
        });
      },
      'POST /desktop/provider-auth/claude_code/start': () => json(CLAUDE_START),
      'POST /desktop/provider-auth/claude_code/complete': () =>
        json({ success: true, status: 'connected', message: 'Connected' }),
    });

    const { onConnected } = renderSignIn('claude_code');
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();
    fireEvent.change(screen.getByLabelText('Authorization code'), { target: { value: 'code' } });
    fireEvent.click(screen.getByRole('button', { name: 'Submit code' }));
    await flush();

    expect(document.getElementById('desktop-claude-code-auth-panel')).toBeNull();
    expect(screen.queryByRole('button', { name: 'Cancel' })).toBeNull();
    expect(screen.getByText('Checking Claude Code sign-in…')).toBeTruthy();
    expect(onConnected).not.toHaveBeenCalled();

    await act(async () => {
      resolveStatus(json({ connected: true, installed: true, command: '/usr/local/bin/claude' }));
    });
    await flush();

    expect(screen.queryByText('Checking Claude Code sign-in…')).toBeNull();
    expect(screen.getByRole('button', { name: 'Reauthorize' })).toBeTruthy();
    expect(onConnected).toHaveBeenCalledTimes(1);
    expect(calls('GET /desktop/provider-auth/claude_code/status')).toHaveLength(2);
    expect(calls('POST /desktop/provider-auth/claude_code/cancel')).toEqual([]);
  });

  it('cancels the pending sign-in from the paste step', async () => {
    mockBackend({
      'GET /desktop/provider-auth/claude_code/status': () =>
        json({ connected: false, installed: true, command: '/opt/claude' }),
      'POST /desktop/provider-auth/claude_code/start': () => json(CLAUDE_START),
      'POST /desktop/provider-auth/claude_code/cancel': () =>
        json({ success: true, status: 'failed', message: 'Claude Code authorization cancelled.' }),
    });

    renderSignIn('claude_code');
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    await flush();

    expect(lastBody('POST /desktop/provider-auth/claude_code/cancel')).toEqual({
      request_id: 'claude-1',
    });
    expect(screen.queryByLabelText('Authorization code')).toBeNull();
    expect(screen.getByRole('button', { name: 'Authorize' })).toBeTruthy();
  });

  it('shows the backend setup message when start is refused', async () => {
    mockBackend({
      'GET /desktop/provider-auth/claude_code/status': () =>
        json({ connected: false, installed: true, command: '/opt/claude' }),
      'POST /desktop/provider-auth/claude_code/start': () =>
        json(
          {
            detail:
              'Claude Code sign-in could not start. Check the Claude Code executable and try again.',
          },
          409,
        ),
    });

    renderSignIn('claude_code');
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();

    expect(screen.getByRole('alert').textContent).toContain('could not start');
    expect(open).not.toHaveBeenCalled();
    expect(screen.getByRole('button', { name: 'Try again' })).toBeTruthy();
  });

  it('expires the browser step locally and cancels the request', async () => {
    mockBackend({
      'GET /desktop/provider-auth/claude_code/status': () =>
        json({ connected: false, installed: true, command: '/opt/claude' }),
      'POST /desktop/provider-auth/claude_code/start': () =>
        json({ ...CLAUDE_START, expires_in: 30 }),
      'POST /desktop/provider-auth/claude_code/cancel': () => json({ success: true }),
    });

    renderSignIn('claude_code');
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();
    await advance(30_000);
    await flush();

    expect(screen.getByRole('alert').textContent).toContain('expired');
    expect(lastBody('POST /desktop/provider-auth/claude_code/cancel')).toEqual({
      request_id: 'claude-1',
    });
  });

  it('cancels a pending browser sign-in on unmount', async () => {
    mockBackend({
      'GET /desktop/provider-auth/claude_code/status': () =>
        json({ connected: false, installed: true, command: '/opt/claude' }),
      'POST /desktop/provider-auth/claude_code/start': () => json(CLAUDE_START),
      'POST /desktop/provider-auth/claude_code/cancel': () => json({ success: true }),
    });

    const { unmount } = renderSignIn('claude_code');
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();
    unmount();
    await flush();

    expect(lastBody('POST /desktop/provider-auth/claude_code/cancel')).toEqual({
      request_id: 'claude-1',
    });
  });

  it('shows the refused message when the executable is rejected', async () => {
    mockBackend({
      'GET /desktop/provider-auth/claude_code/status': () =>
        json({ connected: false, installed: false, error: null }),
      [`PUT ${EXEC}`]: () => json({ detail: 'Choose a regular executable file.' }, 400),
    });

    renderSignIn('claude_code');
    await flush();
    fireEvent.change(screen.getByLabelText('Executable path'), { target: { value: '/tmp/nope' } });
    fireEvent.click(screen.getByRole('checkbox'));
    fireEvent.click(screen.getByRole('button', { name: 'Save executable' }));
    await flush();

    expect(screen.getByRole('alert').textContent).toContain('Choose a regular executable file.');
    expect(screen.getByRole('button', { name: 'Save executable' })).toBeTruthy();
  });
});

describe('DesktopProviderSignIn: readiness reporting', () => {
  it('reports not-ready on the initial device status, then ready on completion only once', async () => {
    const polls = [json({ success: true, status: 'connected', message: 'Connected' })];
    mockBackend({
      'GET /desktop/provider-auth/github_copilot/status': () => json({ connected: false }),
      'POST /desktop/provider-auth/github_copilot/start': () => json(DEVICE_START),
      'POST /desktop/provider-auth/github_copilot/poll': () => polls.shift() ?? json({}),
    });
    const onReadinessChange = vi.fn();
    render(
      <DesktopProviderSignIn provider="github_copilot" onReadinessChange={onReadinessChange} />,
    );
    await flush();
    expect(onReadinessChange).toHaveBeenLastCalledWith({
      provider: 'github_copilot',
      ready: false,
    });

    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();
    await advance(DEVICE_START.interval * 1000);
    await flush();

    expect(onReadinessChange.mock.calls).toEqual([
      [{ provider: 'github_copilot', ready: false }],
      [{ provider: 'github_copilot', ready: true }],
    ]);
  });

  it('reports ready on the initial status when the device provider is already connected', async () => {
    mockBackend({
      'GET /desktop/provider-auth/openai_codex/status': () => json({ connected: true }),
    });
    const onReadinessChange = vi.fn();
    render(<DesktopProviderSignIn provider="openai_codex" onReadinessChange={onReadinessChange} />);
    await flush();
    expect(onReadinessChange.mock.calls).toEqual([[{ provider: 'openai_codex', ready: true }]]);
  });

  it('requires both connected and installed for Claude Code readiness', async () => {
    mockBackend({
      'GET /desktop/provider-auth/claude_code/status': () =>
        json({ connected: true, installed: false }),
    });
    const onReadinessChange = vi.fn();
    render(<DesktopProviderSignIn provider="claude_code" onReadinessChange={onReadinessChange} />);
    await flush();
    expect(onReadinessChange.mock.calls).toEqual([[{ provider: 'claude_code', ready: false }]]);
  });

  it('reports the new readiness after a Claude executable change', async () => {
    mockBackend({
      'GET /desktop/provider-auth/claude_code/status': () =>
        json({ connected: false, installed: false, error: 'Choose the executable first.' }),
      'PUT /desktop/provider-auth/claude_code/executable': () =>
        json({ connected: true, installed: true, command: '/opt/claude' }),
    });
    const onReadinessChange = vi.fn();
    render(<DesktopProviderSignIn provider="claude_code" onReadinessChange={onReadinessChange} />);
    await flush();
    fireEvent.change(screen.getByLabelText('Executable path'), {
      target: { value: '/opt/claude' },
    });
    fireEvent.click(screen.getByRole('checkbox'));
    fireEvent.click(screen.getByRole('button', { name: 'Save executable' }));
    await flush();

    expect(onReadinessChange.mock.calls).toEqual([
      [{ provider: 'claude_code', ready: false }],
      [{ provider: 'claude_code', ready: true }],
    ]);
  });

  it('reports ready after a Claude sign-in completes, from the refreshed status', async () => {
    const statuses = [
      json({ connected: false, installed: true, command: '/opt/claude' }),
      json({ connected: true, installed: true, command: '/opt/claude' }),
    ];
    mockBackend({
      'GET /desktop/provider-auth/claude_code/status': () => statuses.shift() ?? json({}),
      'POST /desktop/provider-auth/claude_code/start': () => json(CLAUDE_START),
      'POST /desktop/provider-auth/claude_code/complete': () =>
        json({ success: true, status: 'connected', message: 'Connected' }),
    });
    const onReadinessChange = vi.fn();
    render(<DesktopProviderSignIn provider="claude_code" onReadinessChange={onReadinessChange} />);
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();
    fireEvent.change(screen.getByLabelText('Authorization code'), { target: { value: 'code' } });
    fireEvent.click(screen.getByRole('button', { name: 'Submit code' }));
    await flush();

    expect(calls('GET /desktop/provider-auth/claude_code/status')).toHaveLength(2);
    expect(onReadinessChange.mock.calls).toEqual([
      [{ provider: 'claude_code', ready: false }],
      [{ provider: 'claude_code', ready: true }],
    ]);
  });

  it('reports not-ready when the status cannot be loaded', async () => {
    mockBackend({
      'GET /desktop/provider-auth/github_copilot/status': () => json({}, 500),
    });
    const onReadinessChange = vi.fn();
    render(
      <DesktopProviderSignIn provider="github_copilot" onReadinessChange={onReadinessChange} />,
    );
    await flush();
    expect(onReadinessChange.mock.calls).toEqual([[{ provider: 'github_copilot', ready: false }]]);
  });

  it('does not refetch status when the parent passes a new callback identity', async () => {
    mockBackend({
      'GET /desktop/provider-auth/openai_codex/status': () => json({ connected: true }),
    });
    const first = vi.fn();
    const { rerender } = render(
      <DesktopProviderSignIn provider="openai_codex" onReadinessChange={first} />,
    );
    await flush();
    const second = vi.fn();
    rerender(<DesktopProviderSignIn provider="openai_codex" onReadinessChange={second} />);
    await flush();

    expect(calls('GET /desktop/provider-auth/openai_codex/status')).toHaveLength(1);
    expect(first.mock.calls).toEqual([[{ provider: 'openai_codex', ready: true }]]);
  });

  it('drops a status that arrives after the panel unmounted', async () => {
    let finishStatus!: (response: Response) => void;
    mockBackend({
      'GET /desktop/provider-auth/github_copilot/status': () =>
        new Promise<Response>((resolve) => {
          finishStatus = resolve;
        }),
    });
    const onReadinessChange = vi.fn();
    const { unmount } = render(
      <DesktopProviderSignIn provider="github_copilot" onReadinessChange={onReadinessChange} />,
    );
    unmount();
    await act(async () => {
      finishStatus(json({ connected: true }));
    });
    await flush();

    expect(onReadinessChange).not.toHaveBeenCalled();
  });
});

describe('DesktopProviderSignIn: authorization prompt reporting', () => {
  it('reports the device-code prompt open while waiting and closed after cancel', async () => {
    mockBackend({
      'GET /desktop/provider-auth/github_copilot/status': () => json({ connected: false }),
      'POST /desktop/provider-auth/github_copilot/start': () => json(DEVICE_START),
      'POST /desktop/provider-auth/github_copilot/poll': () =>
        json({ success: true, status: 'pending', message: '' }),
      'POST /desktop/provider-auth/github_copilot/cancel': () =>
        json({ success: true, outcome: 'won' }),
    });
    const onAuthPromptChange = vi.fn();
    render(
      <DesktopProviderSignIn provider="github_copilot" onAuthPromptChange={onAuthPromptChange} />,
    );
    await flush();
    expect(onAuthPromptChange.mock.calls).toEqual([[false]]);

    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();
    expect(onAuthPromptChange).toHaveBeenLastCalledWith(true);

    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    await flush();
    expect(onAuthPromptChange).toHaveBeenLastCalledWith(false);
  });

  it('reports the pasted-code prompt open for Claude Code and closed after cancel', async () => {
    mockBackend({
      'GET /desktop/provider-auth/claude_code/status': () =>
        json({ connected: false, installed: true, command: '/opt/claude' }),
      'POST /desktop/provider-auth/claude_code/start': () => json(CLAUDE_START),
      'POST /desktop/provider-auth/claude_code/cancel': () => json({ success: true }),
    });
    const onAuthPromptChange = vi.fn();
    render(
      <DesktopProviderSignIn provider="claude_code" onAuthPromptChange={onAuthPromptChange} />,
    );
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();
    expect(onAuthPromptChange).toHaveBeenLastCalledWith(true);

    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    await flush();
    expect(onAuthPromptChange).toHaveBeenLastCalledWith(false);
    expect(onAuthPromptChange.mock.calls).toEqual([[false], [true], [false]]);
  });

  it('reports the prompt closed when the sign-in panel unmounts mid-prompt', async () => {
    mockBackend({
      'GET /desktop/provider-auth/claude_code/status': () =>
        json({ connected: false, installed: true, command: '/opt/claude' }),
      'POST /desktop/provider-auth/claude_code/start': () => json(CLAUDE_START),
      'POST /desktop/provider-auth/claude_code/cancel': () => json({ success: true }),
    });
    const onAuthPromptChange = vi.fn();
    const view = render(
      <DesktopProviderSignIn provider="claude_code" onAuthPromptChange={onAuthPromptChange} />,
    );
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();
    view.unmount();

    expect(onAuthPromptChange).toHaveBeenLastCalledWith(false);
  });
});

describe('DesktopProviderSignIn: cancel outcomes', () => {
  /** A cancel reply the test controls, so the UI can be observed while it is paused. */
  function gate() {
    let resolve!: (response: Response) => void;
    let reject!: (error: unknown) => void;
    const promise = new Promise<Response>((done, fail) => {
      resolve = done;
      reject = fail;
    });
    return { promise, resolve, reject };
  }

  const CANCEL = '/desktop/provider-auth/github_copilot/cancel';

  /** Starts a Copilot sign-in with a pending poll and a cancel reply the test resolves. */
  async function startWithPausedCancel(cancelReply: () => Response | Promise<Response>) {
    const reply = gate();
    mockBackend({
      'GET /desktop/provider-auth/github_copilot/status': () => json({ connected: false }),
      'POST /desktop/provider-auth/github_copilot/start': () => json(DEVICE_START),
      'POST /desktop/provider-auth/github_copilot/poll': () =>
        json({ success: true, status: 'pending', message: '' }),
      'POST /desktop/provider-auth/github_copilot/cancel': () => reply.promise,
    });
    const onConnected = vi.fn();
    const onReadinessChange = vi.fn();
    const view = render(
      <DesktopProviderSignIn
        provider="github_copilot"
        onConnected={onConnected}
        onReadinessChange={onReadinessChange}
      />,
    );
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    await flush();
    return {
      ...view,
      onConnected,
      onReadinessChange,
      finishCancel: async () => {
        try {
          reply.resolve(await cancelReply());
        } catch (error) {
          reply.reject(error);
        }
        await flush();
      },
    };
  }

  it('shows cancelling, stops polling and claims nothing while the cancel reply is paused', async () => {
    const { finishCancel, onConnected } = await startWithPausedCancel(() =>
      json({ success: true, status: 'cancelled', outcome: 'won', message: '' }),
    );

    expect(calls('POST ' + CANCEL)).toHaveLength(1);
    expect(screen.getByRole('status').textContent).toContain('Cancelling GitHub Copilot sign-in');
    expect(screen.queryByText(/cancelled/i)).toBeNull();
    expect(screen.queryByRole('button', { name: 'Authorize' })).toBeNull();
    const pollsBefore = calls('POST /desktop/provider-auth/github_copilot/poll').length;
    await advance(30_000);
    expect(calls('POST /desktop/provider-auth/github_copilot/poll')).toHaveLength(pollsBefore);
    expect(onConnected).not.toHaveBeenCalled();

    await finishCancel();
  });

  it('reports a cancel that won, then resyncs stored status', async () => {
    const { finishCancel, onConnected, onReadinessChange } = await startWithPausedCancel(() =>
      json({ success: true, status: 'cancelled', outcome: 'won', message: '' }),
    );

    await finishCancel();

    expect(screen.getByRole('alert').textContent).toBe('Sign-in cancelled.');
    expect(screen.getByRole('button', { name: 'Authorize' })).toBeTruthy();
    expect(calls('GET /desktop/provider-auth/github_copilot/status')).toHaveLength(2);
    expect(onConnected).not.toHaveBeenCalled();
    expect(onReadinessChange).toHaveBeenLastCalledWith({
      provider: 'github_copilot',
      ready: false,
    });
  });

  it('reports a sign-in that completed before the cancel as connected, never as cancelled', async () => {
    const { finishCancel, onConnected, onReadinessChange } = await startWithPausedCancel(() =>
      json({ success: true, status: 'connected', outcome: 'too_late', message: 'Connected' }),
    );

    await finishCancel();

    expect(screen.queryByText(/cancelled/i)).toBeNull();
    expect(screen.queryByRole('alert')).toBeNull();
    expect(screen.getByText('GitHub Copilot is connected.')).toBeTruthy();
    expect(onConnected).toHaveBeenCalledTimes(1);
    expect(onReadinessChange).toHaveBeenLastCalledWith({ provider: 'github_copilot', ready: true });
    expect(calls('GET /desktop/provider-auth/github_copilot/status')).toHaveLength(1);
  });

  it('says the sign-in had already ended and resyncs, without claiming success', async () => {
    const { finishCancel, onConnected } = await startWithPausedCancel(() =>
      json({ success: true, status: 'cancelled', outcome: 'already_ended', message: '' }),
    );

    await finishCancel();

    expect(screen.getByRole('alert').textContent).toContain('already ended');
    expect(screen.getByRole('button', { name: 'Authorize' })).toBeTruthy();
    expect(onConnected).not.toHaveBeenCalled();
    expect(calls('GET /desktop/provider-auth/github_copilot/status')).toHaveLength(2);
  });

  it('never claims a cancel when the reply fails, and resyncs stored status', async () => {
    const { finishCancel, onConnected } = await startWithPausedCancel(() =>
      Promise.reject(new Error('offline')),
    );

    await finishCancel();

    const alert = screen.getByRole('alert').textContent ?? '';
    expect(alert).toContain('Could not confirm cancellation');
    expect(alert).not.toContain('Sign-in cancelled');
    expect(onConnected).not.toHaveBeenCalled();
    expect(calls('GET /desktop/provider-auth/github_copilot/status')).toHaveLength(2);
  });

  it('drops a paused cancel reply after unmount: no state, no callback, no resync', async () => {
    const { unmount, finishCancel, onConnected, onReadinessChange } = await startWithPausedCancel(
      () => json({ success: true, status: 'connected', outcome: 'too_late', message: 'Connected' }),
    );
    const reportsBeforeUnmount = onReadinessChange.mock.calls.length;

    unmount();
    await finishCancel();

    expect(calls('POST ' + CANCEL)).toHaveLength(1);
    expect(onConnected).not.toHaveBeenCalled();
    expect(onReadinessChange).toHaveBeenCalledTimes(reportsBeforeUnmount);
    expect(calls('GET /desktop/provider-auth/github_copilot/status')).toHaveLength(1);
  });

  it('does not apply a paused reply to a provider the user has switched to', async () => {
    const reply = gate();
    mockBackend({
      'GET /desktop/provider-auth/github_copilot/status': () => json({ connected: false }),
      'POST /desktop/provider-auth/github_copilot/start': () => json(DEVICE_START),
      'POST /desktop/provider-auth/github_copilot/poll': () =>
        json({ success: true, status: 'pending', message: '' }),
      'POST /desktop/provider-auth/github_copilot/cancel': () => reply.promise,
      'GET /desktop/provider-auth/openai_codex/status': () => json({ connected: false }),
    });
    const copilotConnected = vi.fn();
    const codexConnected = vi.fn();
    const { rerender } = render(
      <DesktopProviderSignIn provider="github_copilot" onConnected={copilotConnected} />,
    );
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    await flush();

    rerender(<DesktopProviderSignIn provider="openai_codex" onConnected={codexConnected} />);
    await flush();
    await act(async () => {
      reply.resolve(json({ success: true, status: 'connected', outcome: 'too_late', message: '' }));
    });
    await flush();

    expect(copilotConnected).not.toHaveBeenCalled();
    expect(codexConnected).not.toHaveBeenCalled();
    expect(screen.getByText('OpenAI Codex is not connected.')).toBeTruthy();
    expect(screen.queryByText(/GitHub Copilot is connected/)).toBeNull();
  });

  it('reports a completed sign-in at expiry as connected instead of expired', async () => {
    mockBackend({
      'GET /desktop/provider-auth/github_copilot/status': () => json({ connected: false }),
      'POST /desktop/provider-auth/github_copilot/start': () => json(DEVICE_START),
      'POST /desktop/provider-auth/github_copilot/poll': () =>
        json({ success: true, status: 'pending', message: '' }),
      'POST /desktop/provider-auth/github_copilot/cancel': () =>
        json({ success: true, status: 'connected', outcome: 'too_late', message: 'Connected' }),
    });
    const onConnected = vi.fn();
    render(<DesktopProviderSignIn provider="github_copilot" onConnected={onConnected} />);
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();
    await advance(DEVICE_START.expires_in * 1000);
    await flush();

    expect(screen.queryByRole('alert')).toBeNull();
    expect(screen.getByText('GitHub Copilot is connected.')).toBeTruthy();
    expect(onConnected).toHaveBeenCalledTimes(1);
  });
});

describe('DesktopProviderSignIn: disconnect', () => {
  const DELETE_COPILOT = 'DELETE /desktop/provider/github_copilot';
  const DELETE_CLAUDE = 'DELETE /desktop/provider/claude_code';
  const CLAUDE_STATUS = 'GET /desktop/provider-auth/claude_code/status';
  const CLAUDE_COMPLETE = '/desktop/provider-auth/claude_code/complete';

  it('disconnects a device provider, reports not ready and calls onDisconnected once', async () => {
    mockBackend({
      'GET /desktop/provider-auth/github_copilot/status': () => json({ connected: true }),
      [DELETE_COPILOT]: () => json({ success: true }),
    });
    const onDisconnected = vi.fn();
    const onReadinessChange = vi.fn();
    render(
      <DesktopProviderSignIn
        provider="github_copilot"
        onDisconnected={onDisconnected}
        onReadinessChange={onReadinessChange}
      />,
    );
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Disconnect' }));
    fireEvent.click(screen.getByRole('button', { name: 'Confirm disconnect' }));
    await flush();

    expect(request).toHaveBeenLastCalledWith('/desktop/provider/github_copilot', {
      method: 'DELETE',
    });
    expect(screen.getByText('GitHub Copilot is not connected.')).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Authorize' })).toBeTruthy();
    expect(onReadinessChange).toHaveBeenLastCalledWith({
      provider: 'github_copilot',
      ready: false,
    });
    expect(onDisconnected).toHaveBeenCalledTimes(1);
    expect(calls(DELETE_COPILOT)).toHaveLength(1);
  });

  it('keeps the connected state and says so when a device disconnect fails', async () => {
    mockBackend({
      'GET /desktop/provider-auth/github_copilot/status': () => json({ connected: true }),
      [DELETE_COPILOT]: () => json({ detail: 'raw server text' }, 500),
    });
    const onDisconnected = vi.fn();
    const onReadinessChange = vi.fn();
    render(
      <DesktopProviderSignIn
        provider="github_copilot"
        onDisconnected={onDisconnected}
        onReadinessChange={onReadinessChange}
      />,
    );
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Disconnect' }));
    fireEvent.click(screen.getByRole('button', { name: 'Confirm disconnect' }));
    await flush();

    expect(screen.getByRole('alert').textContent).toBe(
      'GitHub Copilot could not be disconnected. Try again.',
    );
    expect(screen.queryByText(/raw server text/)).toBeNull();
    expect(screen.getByText('GitHub Copilot is connected.')).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Disconnect' })).toBeTruthy();
    expect(onDisconnected).not.toHaveBeenCalled();
    expect(onReadinessChange).toHaveBeenLastCalledWith({
      provider: 'github_copilot',
      ready: true,
    });
  });

  it('disconnects Claude Code, reports not ready and calls onDisconnected once', async () => {
    mockBackend({
      [CLAUDE_STATUS]: () => json({ connected: true, installed: true, command: '/opt/claude' }),
      [DELETE_CLAUDE]: () => json({ success: true }),
    });
    const onDisconnected = vi.fn();
    const onReadinessChange = vi.fn();
    render(
      <DesktopProviderSignIn
        provider="claude_code"
        onDisconnected={onDisconnected}
        onReadinessChange={onReadinessChange}
      />,
    );
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Disconnect' }));
    fireEvent.click(screen.getByRole('button', { name: 'Confirm disconnect' }));
    await flush();

    expect(request).toHaveBeenLastCalledWith('/desktop/provider/claude_code', {
      method: 'DELETE',
    });
    expect(screen.getByRole('button', { name: 'Authorize' })).toBeTruthy();
    expect(onReadinessChange).toHaveBeenLastCalledWith({ provider: 'claude_code', ready: false });
    expect(onDisconnected).toHaveBeenCalledTimes(1);
  });

  it('keeps Claude Code connected and says so when its disconnect fails', async () => {
    mockBackend({
      [CLAUDE_STATUS]: () => json({ connected: true, installed: true, command: '/opt/claude' }),
      [DELETE_CLAUDE]: () => json({ detail: 'raw server text' }, 500),
    });
    const onDisconnected = vi.fn();
    const onReadinessChange = vi.fn();
    render(
      <DesktopProviderSignIn
        provider="claude_code"
        onDisconnected={onDisconnected}
        onReadinessChange={onReadinessChange}
      />,
    );
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Disconnect' }));
    fireEvent.click(screen.getByRole('button', { name: 'Confirm disconnect' }));
    await flush();

    expect(screen.getByRole('alert').textContent).toBe(
      'Claude Code could not be disconnected. Try again.',
    );
    expect(screen.getByRole('button', { name: 'Disconnect' })).toBeTruthy();
    expect(onDisconnected).not.toHaveBeenCalled();
    expect(onReadinessChange).toHaveBeenLastCalledWith({ provider: 'claude_code', ready: true });
  });

  it('reports a partial Claude Code disconnect as disconnected with its explicit message', async () => {
    mockBackend({
      [CLAUDE_STATUS]: () => json({ connected: true, installed: true, command: '/opt/claude' }),
      [DELETE_CLAUDE]: () =>
        json(
          {
            detail: {
              code: 'disconnect_partial',
              message: 'Credential file remains in /profiles/a.',
            },
          },
          500,
        ),
    });
    const onDisconnected = vi.fn();
    const onReadinessChange = vi.fn();
    render(
      <DesktopProviderSignIn
        provider="claude_code"
        onDisconnected={onDisconnected}
        onReadinessChange={onReadinessChange}
      />,
    );
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Disconnect' }));
    fireEvent.click(screen.getByRole('button', { name: 'Confirm disconnect' }));
    await flush();

    expect(screen.getByRole('alert').textContent).toBe('Credential file remains in /profiles/a.');
    expect(screen.getByRole('button', { name: 'Authorize' })).toBeTruthy();
    expect(onReadinessChange).toHaveBeenLastCalledWith({ provider: 'claude_code', ready: false });
    expect(onDisconnected).toHaveBeenCalledTimes(1);
  });

  it('calls onDisconnected for a partial Claude Code disconnect after unmount without warnings', async () => {
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => {});
    let resolveDelete!: (response: Response) => void;
    mockBackend({
      [CLAUDE_STATUS]: () => json({ connected: true, installed: true, command: '/opt/claude' }),
      [DELETE_CLAUDE]: () =>
        new Promise<Response>((resolve) => {
          resolveDelete = resolve;
        }),
    });
    const onDisconnected = vi.fn();
    const view = render(
      <DesktopProviderSignIn provider="claude_code" onDisconnected={onDisconnected} />,
    );
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Disconnect' }));
    fireEvent.click(screen.getByRole('button', { name: 'Confirm disconnect' }));
    view.unmount();
    await act(async () => {
      resolveDelete(
        json({ detail: { code: 'disconnect_partial', message: 'Credential file remains.' } }, 500),
      );
    });
    await flush();

    expect(onDisconnected).toHaveBeenCalledTimes(1);
    expect(consoleError).not.toHaveBeenCalled();
    consoleError.mockRestore();
  });

  it('reports connected, not cancelled, when Claude Code cancel finds the code already accepted', async () => {
    let statusReads = 0;
    let finishCompletion!: (response: Response) => void;
    mockBackend({
      [CLAUDE_STATUS]: () => {
        statusReads += 1;
        return json({
          connected: statusReads > 1,
          installed: true,
          command: '/opt/claude',
        });
      },
      'POST /desktop/provider-auth/claude_code/start': () => json(CLAUDE_START),
      [`POST ${CLAUDE_COMPLETE}`]: () =>
        new Promise<Response>((resolve) => {
          finishCompletion = resolve;
        }),
      'POST /desktop/provider-auth/claude_code/cancel': () =>
        json({ success: true, status: 'connected', message: 'Connected' }),
    });
    const onConnected = vi.fn();
    const onReadinessChange = vi.fn();
    render(
      <DesktopProviderSignIn
        provider="claude_code"
        onConnected={onConnected}
        onReadinessChange={onReadinessChange}
      />,
    );
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();
    fireEvent.change(screen.getByLabelText('Authorization code'), {
      target: { value: 'paste-code' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Submit code' }));
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    await flush();

    expect(lastBody('POST /desktop/provider-auth/claude_code/cancel')).toEqual({
      request_id: 'claude-1',
    });
    expect(screen.queryByText(/cancelled/i)).toBeNull();
    expect(screen.queryByRole('alert')).toBeNull();
    expect(screen.getByText(/Claude Code is connected/)).toBeTruthy();
    expect(onConnected).toHaveBeenCalledTimes(1);
    expect(onReadinessChange).toHaveBeenLastCalledWith({ provider: 'claude_code', ready: true });

    await act(async () => {
      finishCompletion(json({ success: true, status: 'connected', message: 'Connected' }));
    });
    await flush();
    expect(onConnected).toHaveBeenCalledTimes(1);
    expect(bodiesOf(`POST ${CLAUDE_COMPLETE}`)).toEqual([
      { request_id: 'claude-1', code: 'paste-code' },
    ]);
  });
});

describe('DesktopProviderSignIn: inline disconnect confirmation and focus', () => {
  it('confirms a device disconnect with a danger button, focuses Cancel, and returns focus on cancel', async () => {
    mockBackend({
      'GET /desktop/provider-auth/github_copilot/status': () => json({ connected: true }),
    });
    renderSignIn('github_copilot');
    await flush();

    fireEvent.click(screen.getByRole('button', { name: 'Disconnect' }));
    const confirm = screen.getByRole('button', { name: 'Confirm disconnect' });
    expect(confirm.className).toContain('btn-danger');
    expect(confirm.getAttribute('aria-describedby')).toBe(
      screen.getByText('Disconnect GitHub Copilot?').id,
    );
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Cancel' }));
    expect(calls('DELETE')).toEqual([]);

    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Disconnect' }));
    expect(calls('DELETE')).toEqual([]);
  });

  it('returns focus to Authorize after a device disconnect succeeds', async () => {
    mockBackend({
      'GET /desktop/provider-auth/github_copilot/status': () => json({ connected: true }),
      'DELETE /desktop/provider/github_copilot': () => json({ success: true }),
    });
    renderSignIn('github_copilot');
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Disconnect' }));
    fireEvent.click(screen.getByRole('button', { name: 'Confirm disconnect' }));
    await flush();

    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Authorize' }));
  });

  it('returns focus to Disconnect when a Claude Code disconnect fails', async () => {
    mockBackend({
      'GET /desktop/provider-auth/claude_code/status': () =>
        json({ connected: true, installed: true, command: '/opt/claude' }),
      'DELETE /desktop/provider/claude_code': () => json({ detail: 'raw server text' }, 500),
    });
    renderSignIn('claude_code');
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Disconnect' }));
    fireEvent.click(screen.getByRole('button', { name: 'Confirm disconnect' }));
    await flush();

    expect(screen.getByRole('alert').textContent).toBe(
      'Claude Code could not be disconnected. Try again.',
    );
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Disconnect' }));
  });

  it('gives the Claude executable panel a section id, a heading and unstyled inline markup', async () => {
    mockBackend({
      'GET /desktop/provider-auth/claude_code/status': () =>
        json({ connected: false, installed: false, error: null }),
    });
    renderSignIn('claude_code');
    await flush();

    const panel = document.getElementById('desktop-claude-executable-panel') as HTMLElement;
    expect(panel.tagName).toBe('SECTION');
    expect(
      within(panel).getByRole('heading', { level: 4, name: 'Claude Code executable' }),
    ).toBeTruthy();
    expect(screen.getByLabelText('Executable path').className).toContain(
      'desktop-claude-executable-input',
    );
    expect(panel.querySelectorAll('[style]')).toHaveLength(0);
  });

  it('uses sentence case for the Claude authorization panel', async () => {
    mockBackend({
      'GET /desktop/provider-auth/claude_code/status': () =>
        json({ connected: false, installed: true, command: '/opt/claude' }),
      'POST /desktop/provider-auth/claude_code/start': () => json(CLAUDE_START),
    });
    renderSignIn('claude_code');
    await flush();
    fireEvent.click(screen.getByRole('button', { name: 'Authorize' }));
    await flush();

    expect(screen.getByText('Claude Code authorization')).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Reopen Claude authorization' })).toBeTruthy();
  });
});
