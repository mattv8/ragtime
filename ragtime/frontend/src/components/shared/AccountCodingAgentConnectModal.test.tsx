import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { useState } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AccountCodingAgentConnectModal } from './AccountCodingAgentConnectModal';
import { apiFetch, isResponseAuthContextCurrent } from '@/api/client';
import { createSessionLifecycle, sessionLifecycle } from '@/auth/sessionLifecycle';

const lifecycleHolder = vi.hoisted(() => ({
  current: null as import('@/auth/sessionLifecycle').SessionLifecycle | null,
}));
vi.mock('@/auth/sessionLifecycle', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/auth/sessionLifecycle')>();
  return {
    ...actual,
    sessionLifecycle: new Proxy({} as import('@/auth/sessionLifecycle').SessionLifecycle, {
      get: (_, key) => {
        const lifecycle = lifecycleHolder.current!;
        const value = Reflect.get(lifecycle, key);
        return typeof value === 'function' ? value.bind(lifecycle) : value;
      },
    }),
  };
});

vi.mock('@/api/client', () => ({
  apiFetch: vi.fn(),
  isResponseAuthContextCurrent: vi.fn(() => true),
}));

const apiMock = vi.hoisted(() => ({
  listWorkspaceDevelopmentCredentials: vi.fn(),
  createWorkspaceDevelopmentCredential: vi.fn(),
  rotateWorkspaceDevelopmentCredential: vi.fn(),
}));

vi.mock('@/api', () => ({ api: apiMock }));

function makeManifest(overrides: Partial<ReturnType<typeof defaultManifest>> = {}) {
  return { ...defaultManifest(), ...overrides };
}

function defaultManifest() {
  return {
    client: 'opencode',
    skills_revision: 'abc',
    skill_count: 1,
    bytes: 3,
    filename: 'pack.zip',
    install_dir: '~/skills',
    windows_install_dir: 'windows',
    reload: 'Restart.',
  };
}

function manifestResponse(manifest = makeManifest()): Response {
  return { ok: true, json: async () => manifest } as Response;
}

function failure(status: number): Response {
  return { ok: false, status } as Response;
}

async function openSkillPack(user: ReturnType<typeof userEvent.setup>) {
  const result = render(
    <AccountCodingAgentConnectModal isOpen onClose={vi.fn()} mcpUrl="https://example.test/mcp" />,
  );
  await user.click(screen.getByRole('button', { name: /Optional: Ragtime skills/ }));
  return result;
}

function AccountCodingAgentConnectModalHarness() {
  const [isOpen, setIsOpen] = useState(false);

  return (
    <>
      <button type="button" onClick={() => setIsOpen(true)}>
        Open account setup
      </button>
      <AccountCodingAgentConnectModal
        isOpen={isOpen}
        onClose={() => setIsOpen(false)}
        mcpUrl="https://ragtime.example.test/mcp"
      />
    </>
  );
}

describe('AccountCodingAgentConnectModal', () => {
  beforeEach(() => {
    lifecycleHolder.current = createSessionLifecycle();
    vi.clearAllMocks();
    vi.mocked(apiFetch).mockReset();
    vi.mocked(isResponseAuthContextCurrent).mockReset().mockReturnValue(true);
  });
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('reloads an interrupted manifest after an authenticated session renewal', async () => {
    const user = userEvent.setup();
    sessionLifecycle.adoptSession(sessionLifecycle.capture('session'), 'renewal-test');
    let resolveOld!: (response: Response) => void;
    vi.mocked(apiFetch)
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveOld = resolve;
          }),
      )
      .mockResolvedValueOnce(
        manifestResponse(makeManifest({ skills_revision: 'new', filename: 'new.zip' })),
      );
    await openSkillPack(user);
    act(() => {
      sessionLifecycle.renewSession(sessionLifecycle.capture('session'), 'renewal-test');
    });
    expect((await screen.findAllByText('new.zip')).length).toBeGreaterThan(0);
    resolveOld(failure(500));
  });

  it('disables every format after an account-wide denial', async () => {
    const user = userEvent.setup();
    vi.mocked(apiFetch).mockResolvedValue(failure(403));
    await openSkillPack(user);
    await screen.findByText(/Skill downloads aren't available for your account/);
    const codex = screen.getByRole('button', { name: 'Codex' });
    expect(codex.getAttribute('aria-disabled')).toBe('true');
    await user.click(codex);
    expect(apiFetch).toHaveBeenCalledTimes(1);
  });

  it('allows manifest requests again after the account session renews', async () => {
    const user = userEvent.setup();
    sessionLifecycle.adoptSession(sessionLifecycle.capture('session'), 'user');
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(failure(403))
      .mockResolvedValueOnce(manifestResponse());
    await openSkillPack(user);
    await screen.findByText(/Skill downloads aren't available for your account/);
    act(() => {
      sessionLifecycle.renewSession(sessionLifecycle.capture('session'), 'user');
    });
    expect(await screen.findByRole('button', { name: 'Download OpenCode skills' })).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Codex' }).getAttribute('aria-disabled')).toBeNull();
  });

  it('announces an interrupted download when an authenticated session renews', async () => {
    const user = userEvent.setup();
    sessionLifecycle.adoptSession(sessionLifecycle.capture('session'), 'user');
    const manifest = makeManifest();
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(manifestResponse(manifest))
      .mockImplementationOnce(() => new Promise(() => {}))
      .mockResolvedValueOnce(manifestResponse(manifest));
    await openSkillPack(user);
    await user.click(await screen.findByRole('button', { name: 'Download OpenCode skills' }));
    expect(
      screen
        .getByRole('button', { name: 'Preparing download…' })
        .querySelector('.userspace-toolbar-live-spinner'),
    ).toBeTruthy();
    expect(document.querySelector('[data-skill-pack-status="downloading"]')?.textContent).toContain(
      'Preparing download',
    );
    act(() => {
      sessionLifecycle.renewSession(sessionLifecycle.capture('session'), 'user');
    });
    await waitFor(() =>
      expect(document.querySelector('[data-skill-pack-status="interrupted"]')).toBeTruthy(),
    );
  });

  it('announces loading and exposes the disclosure name and description', async () => {
    const user = userEvent.setup();
    vi.mocked(apiFetch).mockImplementation(() => new Promise(() => {}));
    render(
      <AccountCodingAgentConnectModal isOpen onClose={vi.fn()} mcpUrl="https://example.test/mcp" />,
    );
    const toggle = screen.getByRole('button', { name: 'Optional: Ragtime skills for CLI agents' });
    expect(toggle.getAttribute('aria-describedby')).toBe('userspace-account-agent-skill-pack-hint');
    expect(
      screen.getByRole('heading', { level: 4, name: 'Optional: Ragtime skills for CLI agents' }),
    ).toBeTruthy();
    await user.click(toggle);
    expect(document.querySelector('[data-skill-pack-status="loading"]')?.textContent).toContain(
      'Loading OpenCode skill pack details',
    );
  });

  it('shows an error when silent refresh fails without a cached manifest', async () => {
    const user = userEvent.setup();
    sessionLifecycle.adoptSession(sessionLifecycle.capture('session'), 'user');
    vi.mocked(apiFetch)
      .mockImplementationOnce(() => new Promise(() => {}))
      .mockResolvedValueOnce(failure(500));
    await openSkillPack(user);
    act(() => {
      sessionLifecycle.renewSession(sessionLifecycle.capture('session'), 'user');
    });
    expect(await screen.findByRole('alert')).toBeTruthy();
  });

  it('keeps a cached manifest usable when silent refresh fails', async () => {
    const user = userEvent.setup();
    sessionLifecycle.adoptSession(sessionLifecycle.capture('session'), 'user');
    let resolveRefresh!: (response: Response) => void;
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(manifestResponse())
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveRefresh = resolve;
          }),
      );
    await openSkillPack(user);
    const download = await screen.findByRole('button', { name: 'Download OpenCode skills' });
    act(() => {
      sessionLifecycle.renewSession(sessionLifecycle.capture('session'), 'user');
    });
    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(2));
    await act(async () => {
      resolveRefresh(failure(500));
    });
    expect(download.getAttribute('aria-disabled')).toBe('false');
    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('loads the manifest on first opening after a closed session renewal', async () => {
    const user = userEvent.setup();
    sessionLifecycle.adoptSession(sessionLifecycle.capture('session'), 'user');
    vi.mocked(apiFetch).mockResolvedValue(manifestResponse());
    render(
      <AccountCodingAgentConnectModal isOpen onClose={vi.fn()} mcpUrl="https://example.test/mcp" />,
    );
    act(() => {
      sessionLifecycle.renewSession(sessionLifecycle.capture('session'), 'user');
    });
    expect(apiFetch).not.toHaveBeenCalled();
    await user.click(screen.getByRole('button', { name: /Optional: Ragtime skills/ }));
    expect(await screen.findByRole('button', { name: 'Download OpenCode skills' })).toBeTruthy();
  });

  it('shows the session error without making more requests after expiry', async () => {
    const user = userEvent.setup();
    sessionLifecycle.adoptSession(sessionLifecycle.capture('session'), 'user');
    vi.mocked(apiFetch).mockImplementation(() => new Promise(() => {}));
    await openSkillPack(user);
    act(() => {
      sessionLifecycle.expire(sessionLifecycle.capture('session'));
    });
    expect(screen.getByText('Your Ragtime session expired.')).toBeTruthy();
    const retry = screen.getByRole('button', { name: 'Retry' });
    expect(retry.getAttribute('aria-disabled')).toBe('true');
    await user.click(retry);
    await user.click(screen.getByRole('button', { name: 'Codex' }));
    expect(apiFetch).toHaveBeenCalledTimes(1);
  });

  it('does not let an obsolete failure steal focus from a newer successful retry', async () => {
    const user = userEvent.setup();
    sessionLifecycle.adoptSession(sessionLifecycle.capture('session'), 'user');
    let rejectOld!: (error: Error) => void;
    let resolveRetry!: (response: Response) => void;
    vi.mocked(apiFetch)
      .mockImplementationOnce(
        () =>
          new Promise((_, reject) => {
            rejectOld = reject;
          }),
      )
      .mockResolvedValueOnce(failure(500))
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveRetry = resolve;
          }),
      );
    await openSkillPack(user);
    act(() => {
      sessionLifecycle.renewSession(sessionLifecycle.capture('session'), 'user');
    });
    await screen.findByRole('alert');
    await user.click(screen.getByRole('button', { name: 'Retry' }));
    expect(document.querySelector('[data-skill-pack-status="retrying"]')?.textContent).toContain(
      'Retrying OpenCode',
    );
    await act(async () => {
      resolveRetry(manifestResponse());
      await Promise.resolve();
      await Promise.resolve();
      rejectOld(new Error('obsolete'));
    });
    await waitFor(() =>
      expect(document.activeElement).toBe(
        screen.getByRole('button', { name: 'Download OpenCode skills' }),
      ),
    );
  });

  it('clears pending focus when a download retry fails', async () => {
    const user = userEvent.setup();
    const manifest = makeManifest();
    let resolveDownload!: (response: Response) => void;
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(manifestResponse(manifest))
      .mockResolvedValueOnce(failure(500))
      .mockResolvedValueOnce(failure(500))
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveDownload = resolve;
          }),
      );
    class TestURL extends URL {
      static createObjectURL = vi.fn(() => 'blob:test');
      static revokeObjectURL = vi.fn();
    }
    vi.stubGlobal('URL', TestURL);
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
    await openSkillPack(user);
    await user.click(await screen.findByRole('button', { name: 'Download OpenCode skills' }));
    await user.click(await screen.findByRole('button', { name: 'Retry download' }));
    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(3));
    expect(screen.getByRole('alert')).toBeTruthy();
    await user.click(screen.getByRole('button', { name: 'Download OpenCode skills' }));
    const toggle = screen.getByRole('button', { name: /Optional: Ragtime skills/ });
    toggle.focus();
    await act(async () => {
      resolveDownload({
        ok: true,
        headers: new Headers({ 'X-Ragtime-Guidance-Revision': 'abc' }),
        blob: async () => new Blob(['zip']),
      } as Response);
    });
    expect(screen.getByRole('button', { name: 'Download again' })).toBeTruthy();
    expect(document.activeElement).toBe(toggle);
  });

  it('announces a retrying download while retaining the retry control', async () => {
    const user = userEvent.setup();
    const manifest = makeManifest();
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(manifestResponse(manifest))
      .mockResolvedValueOnce(failure(500))
      .mockImplementationOnce(() => new Promise(() => {}));
    await openSkillPack(user);
    await user.click(await screen.findByRole('button', { name: 'Download OpenCode skills' }));
    await user.click(await screen.findByRole('button', { name: 'Retry download' }));
    expect(document.querySelector('[data-skill-pack-status="retrying"]')?.textContent).toContain(
      'Retrying download',
    );
    expect(screen.getByRole('button', { name: 'Retrying…' }).getAttribute('aria-disabled')).toBe(
      'true',
    );
  });

  it('loads skill details lazily and keeps the format independent of connector tabs', async () => {
    const user = userEvent.setup();
    vi.mocked(apiFetch).mockResolvedValue(
      manifestResponse(
        makeManifest({
          skills_revision: 'abc123',
          skill_count: 3,
          bytes: 1024,
          filename: 'ragtime-skills-opencode-abc123.zip',
          install_dir: '~/.config/opencode/skills',
          windows_install_dir: '%USERPROFILE%\\.config\\opencode\\skills',
          reload: 'Restart OpenCode.',
        }),
      ),
    );
    render(
      <AccountCodingAgentConnectModal isOpen onClose={vi.fn()} mcpUrl="https://example.test/mcp" />,
    );
    expect(apiFetch).not.toHaveBeenCalled();
    await user.click(screen.getByRole('button', { name: /Optional: Ragtime skills/ }));
    expect((await screen.findAllByText('~/.config/opencode/skills')).length).toBeGreaterThan(0);
    const steps = document.getElementById('userspace-account-agent-skill-pack-install-steps');
    expect(steps?.textContent).toContain('First move the old ragtime-* folders');
    expect(steps?.textContent).toContain('usually Downloads');
    expect(screen.getByText(/They don't connect it/)).toBeTruthy();
    expect(apiFetch).toHaveBeenCalledWith(
      expect.stringContaining('client=opencode'),
      expect.anything(),
    );
    await user.click(screen.getByRole('tab', { name: 'ChatGPT' }));
    expect(screen.getByRole('button', { name: 'OpenCode', pressed: true })).toBeTruthy();
  });

  it('refreshes a stale revision once before saving the archive', async () => {
    const user = userEvent.setup();
    const manifest = makeManifest({
      skills_revision: 'old',
      filename: 'old.zip',
      install_dir: '~/.config/opencode/skills',
    });
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(manifestResponse(manifest))
      .mockResolvedValueOnce(failure(409))
      .mockResolvedValueOnce(
        manifestResponse({ ...manifest, skills_revision: 'new', filename: 'new.zip' }),
      )
      .mockResolvedValueOnce({
        ok: true,
        headers: new Headers({ 'X-Ragtime-Guidance-Revision': 'new' }),
        blob: async () => new Blob(['zip']),
      } as Response);
    class TestURL extends URL {
      static createObjectURL = vi.fn(() => 'blob:test');
      static revokeObjectURL = vi.fn();
    }
    vi.stubGlobal('URL', TestURL);
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
    await openSkillPack(user);
    await user.click(await screen.findByRole('button', { name: 'Download OpenCode skills' }));
    await waitFor(() => expect(screen.getByText(/Downloaded new.zip/)).toBeTruthy());
    expect(vi.mocked(apiFetch).mock.calls[3][0]).toContain('revision=new');
    expect(click).toHaveBeenCalledOnce();
    vi.unstubAllGlobals();
    click.mockRestore();
  });

  it('keeps focus during a download and removes actions when access is denied', async () => {
    const user = userEvent.setup();
    let resolveDownload!: (response: Response) => void;
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(
        manifestResponse(makeManifest({ install_dir: '~/.config/opencode/skills' })),
      )
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveDownload = resolve;
          }),
      );
    await openSkillPack(user);
    const button = await screen.findByRole('button', { name: 'Download OpenCode skills' });
    await user.click(button);
    expect(document.activeElement).toBe(button);
    expect(button.getAttribute('aria-disabled')).toBe('true');
    await user.click(button);
    expect(apiFetch).toHaveBeenCalledTimes(2);
    resolveDownload(failure(403));
    await screen.findByRole('note');
    expect(screen.queryByRole('button', { name: /Download/ })).toBeNull();
    expect(screen.queryByRole('button', { name: /Retry/ })).toBeNull();
  });

  it('rejects a manifest for a different profile or an unsafe installation path', async () => {
    const user = userEvent.setup();
    vi.mocked(apiFetch).mockResolvedValue(
      manifestResponse(
        makeManifest({
          client: 'codex',
          install_dir: '~/.agents/skills;echo bad',
        }),
      ),
    );
    await openSkillPack(user);
    expect(await screen.findByRole('alert')).toBeTruthy();
    expect(screen.queryByRole('button', { name: /Download/ })).toBeNull();
  });

  it('does not expose a manifest from an obsolete authentication context', async () => {
    const user = userEvent.setup();
    vi.mocked(isResponseAuthContextCurrent).mockReturnValueOnce(false);
    vi.mocked(apiFetch).mockResolvedValue(
      manifestResponse(
        makeManifest({
          install_dir: '~/.config/opencode/skills',
        }),
      ),
    );
    await openSkillPack(user);
    await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
    expect(screen.queryByRole('button', { name: /Download/ })).toBeNull();
  });

  it.each([
    ['revision', 'wrong', 'zip'],
    ['size', 'abc', 'longer'],
  ])('rejects a download with mismatched %s', async (_kind, revision, content) => {
    const user = userEvent.setup();
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(
        manifestResponse(makeManifest({ install_dir: '~/.config/opencode/skills' })),
      )
      .mockResolvedValueOnce({
        ok: true,
        headers: new Headers({ 'X-Ragtime-Guidance-Revision': revision }),
        blob: async () => new Blob([content]),
      } as Response);
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
    await openSkillPack(user);
    await user.click(await screen.findByRole('button', { name: 'Download OpenCode skills' }));
    expect(await screen.findByRole('alert')).toBeTruthy();
    expect(click).not.toHaveBeenCalled();
    click.mockRestore();
  });

  it('aborts a pending request when the modal closes', async () => {
    const user = userEvent.setup();
    vi.mocked(apiFetch).mockImplementationOnce(() => new Promise(() => {}));
    const { unmount } = await openSkillPack(user);
    const signal = vi.mocked(apiFetch).mock.calls[0][1]?.signal;
    expect(signal?.aborted).toBe(false);
    unmount();
    expect(signal?.aborted).toBe(true);
  });

  it('caches each profile while switching between formats', async () => {
    const user = userEvent.setup();
    vi.mocked(apiFetch).mockImplementation(async (url) => {
      const id = new URLSearchParams(String(url).split('?')[1]).get('client');
      return {
        ok: true,
        json: async () => ({
          client: id,
          skills_revision: 'abc',
          skill_count: 1,
          bytes: 3,
          filename: 'pack.zip',
          install_dir: '~/.agents/skills',
          windows_install_dir: 'windows',
          reload: 'Restart.',
        }),
      } as Response;
    });
    await openSkillPack(user);
    await screen.findByRole('button', { name: 'Download OpenCode skills' });
    await user.click(screen.getByRole('button', { name: 'Codex' }));
    await screen.findByRole('button', { name: 'Download Codex skills' });
    await user.click(screen.getByRole('button', { name: 'OpenCode' }));
    expect(screen.getByRole('button', { name: 'Download OpenCode skills' })).toBeTruthy();
    expect(apiFetch).toHaveBeenCalledTimes(2);
  });

  it('clears success on a new failed download and restores focus after retry', async () => {
    const user = userEvent.setup();
    const manifest = makeManifest({
      install_dir: '~/.config/opencode/skills',
    });
    const archive = () =>
      ({
        ok: true,
        headers: new Headers({ 'X-Ragtime-Guidance-Revision': 'abc' }),
        blob: async () => new Blob(['zip']),
      }) as Response;
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(manifestResponse(manifest))
      .mockResolvedValueOnce(archive())
      .mockResolvedValueOnce(failure(500))
      .mockResolvedValueOnce(archive());
    class TestURL extends URL {
      static createObjectURL = vi.fn(() => 'blob:test');
      static revokeObjectURL = vi.fn();
    }
    vi.stubGlobal('URL', TestURL);
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
    await openSkillPack(user);
    await user.click(await screen.findByRole('button', { name: 'Download OpenCode skills' }));
    await screen.findByText(/Downloaded pack.zip/);
    const status = document.querySelector('[data-skill-pack-status="downloaded"]')!;
    expect(status.querySelector('svg')).toBeTruthy();
    const action = document.querySelector('.coding-agent-skill-pack-action')!;
    const steps = document.getElementById('userspace-account-agent-skill-pack-install-steps')!;
    expect(action.compareDocumentPosition(status) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(status.compareDocumentPosition(steps) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    const toggle = screen.getByRole('button', { name: /Optional: Ragtime skills/ });
    await user.click(toggle);
    expect(document.getElementById('userspace-account-agent-skill-pack-status')).toBe(status);
    await user.click(toggle);
    expect(document.getElementById('userspace-account-agent-skill-pack-status')).toBe(status);
    await user.click(screen.getByRole('button', { name: 'Download again' }));
    expect(await screen.findByRole('alert')).toBeTruthy();
    expect(screen.queryByText(/Downloaded pack.zip/)).toBeNull();
    await user.click(screen.getByRole('button', { name: 'Retry download' }));
    const button = await screen.findByRole('button', { name: 'Download again' });
    await waitFor(() => expect(document.activeElement).toBe(button));
  });

  it('shows account OAuth guides and the fixed read-only discovery prompt without API calls', async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    render(
      <AccountCodingAgentConnectModal
        isOpen
        onClose={onClose}
        mcpUrl="https://ragtime.example.test/mcp"
      />,
    );

    expect(screen.getByRole('dialog', { name: 'Connect your account agent' })).toBeTruthy();
    expect(
      screen.getByText(/Call workspace_development_workspaces to list workspaces I can access/),
    ).toBeTruthy();
    await user.click(screen.getByRole('tab', { name: 'ChatGPT' }));
    await user.click(screen.getByRole('tab', { name: 'OpenCode V2' }));
    expect(screen.getByText(/opencode mcp add ragtime --global --url/)).toBeTruthy();
    await user.keyboard('{Escape}');
    expect(onClose).toHaveBeenCalledOnce();
    expect(Object.values(apiMock).every((request) => request.mock.calls.length === 0)).toBe(true);
  });

  it('does not register document handling or call APIs while closed', () => {
    const addEventListener = vi.spyOn(document, 'addEventListener');
    render(
      <AccountCodingAgentConnectModal
        isOpen={false}
        onClose={vi.fn()}
        mcpUrl="https://ragtime.example.test/mcp"
      />,
    );

    expect(addEventListener).not.toHaveBeenCalledWith('keydown', expect.any(Function));
    expect(Object.values(apiMock).every((request) => request.mock.calls.length === 0)).toBe(true);
    addEventListener.mockRestore();
  });

  it('closes from its backdrop but not its content and restores trigger focus', async () => {
    const user = userEvent.setup();
    render(<AccountCodingAgentConnectModalHarness />);
    const trigger = screen.getByRole('button', { name: 'Open account setup' });

    await user.click(trigger);
    await user.click(screen.getByRole('dialog', { name: 'Connect your account agent' }));
    expect(screen.getByRole('dialog', { name: 'Connect your account agent' })).toBeTruthy();

    fireEvent.click(
      document.querySelector('[data-userspace-modal="account-coding-agent-connect"]')!,
    );

    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull());
    expect(document.activeElement).toBe(trigger);
  });

  it('keeps tab focus inside visible panels after every OAuth tab has been visited', async () => {
    const user = userEvent.setup();
    render(
      <AccountCodingAgentConnectModal
        isOpen
        onClose={vi.fn()}
        mcpUrl="https://ragtime.example.test/mcp"
      />,
    );

    await user.click(screen.getByRole('tab', { name: 'ChatGPT' }));
    await user.click(screen.getByRole('tab', { name: 'OpenCode V2' }));
    const connectionCopy = screen.getByRole('button', {
      name: 'Copy OpenCode OAuth connection command',
    });
    connectionCopy.focus();
    await user.keyboard('{Tab}');

    expect(document.activeElement).toBe(
      screen.getByRole('button', { name: 'Copy read-only discovery prompt' }),
    );
    expect(Object.values(apiMock).every((request) => request.mock.calls.length === 0)).toBe(true);
  });
});
