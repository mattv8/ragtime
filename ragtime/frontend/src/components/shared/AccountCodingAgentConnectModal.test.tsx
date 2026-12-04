import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { useState } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AccountCodingAgentConnectModal } from './AccountCodingAgentConnectModal';
import { apiFetch, isResponseAuthContextCurrent } from '@/api/client';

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
    vi.clearAllMocks();
    vi.mocked(apiFetch).mockReset();
    vi.mocked(isResponseAuthContextCurrent).mockReset().mockReturnValue(true);
  });
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('loads skill details lazily and keeps the format independent of connector tabs', async () => {
    const user = userEvent.setup();
    vi.mocked(apiFetch).mockResolvedValue({
      ok: true,
      json: async () => ({
        client: 'opencode',
        skills_revision: 'abc123',
        skill_count: 3,
        bytes: 1024,
        filename: 'ragtime-skills-opencode-abc123.zip',
        install_dir: '~/.config/opencode/skills',
        windows_install_dir: '%USERPROFILE%\\.config\\opencode\\skills',
        reload: 'Restart OpenCode.',
      }),
    } as Response);
    render(
      <AccountCodingAgentConnectModal isOpen onClose={vi.fn()} mcpUrl="https://example.test/mcp" />,
    );
    expect(apiFetch).not.toHaveBeenCalled();
    await user.click(screen.getByRole('button', { name: /Optional: Ragtime skills/ }));
    expect(await screen.findByText('~/.config/opencode/skills')).toBeTruthy();
    expect(apiFetch).toHaveBeenCalledWith(
      expect.stringContaining('client=opencode'),
      expect.anything(),
    );
    await user.click(screen.getByRole('tab', { name: 'ChatGPT' }));
    expect(screen.getByRole('button', { name: 'OpenCode', pressed: true })).toBeTruthy();
  });

  it('refreshes a stale revision once before saving the archive', async () => {
    const user = userEvent.setup();
    const manifest = {
      client: 'opencode',
      skills_revision: 'old',
      skill_count: 1,
      bytes: 3,
      filename: 'old.zip',
      install_dir: '~/.config/opencode/skills',
      windows_install_dir: 'windows',
      reload: 'Restart.',
    };
    vi.mocked(apiFetch)
      .mockResolvedValueOnce({ ok: true, json: async () => manifest } as Response)
      .mockResolvedValueOnce({ ok: false, status: 409 } as Response)
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({ ...manifest, skills_revision: 'new', filename: 'new.zip' }),
      } as Response)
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
    render(
      <AccountCodingAgentConnectModal isOpen onClose={vi.fn()} mcpUrl="https://example.test/mcp" />,
    );
    await user.click(screen.getByRole('button', { name: /Optional: Ragtime skills/ }));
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
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          client: 'opencode',
          skills_revision: 'abc',
          skill_count: 1,
          bytes: 3,
          filename: 'pack.zip',
          install_dir: '~/.config/opencode/skills',
          windows_install_dir: 'windows',
          reload: 'Restart.',
        }),
      } as Response)
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            resolveDownload = resolve;
          }),
      );
    render(
      <AccountCodingAgentConnectModal isOpen onClose={vi.fn()} mcpUrl="https://example.test/mcp" />,
    );
    await user.click(screen.getByRole('button', { name: /Optional: Ragtime skills/ }));
    const button = await screen.findByRole('button', { name: 'Download OpenCode skills' });
    await user.click(button);
    expect(document.activeElement).toBe(button);
    expect(button.getAttribute('aria-disabled')).toBe('true');
    await user.click(button);
    expect(apiFetch).toHaveBeenCalledTimes(2);
    resolveDownload({ ok: false, status: 403 } as Response);
    await screen.findByRole('note');
    expect(screen.queryByRole('button', { name: /Download/ })).toBeNull();
    expect(screen.queryByRole('button', { name: /Retry/ })).toBeNull();
  });

  it('rejects a manifest for a different profile or an unsafe installation path', async () => {
    const user = userEvent.setup();
    vi.mocked(apiFetch).mockResolvedValue({
      ok: true,
      json: async () => ({
        client: 'codex',
        skills_revision: 'abc',
        skill_count: 1,
        bytes: 3,
        filename: 'pack.zip',
        install_dir: '~/.agents/skills;echo bad',
        windows_install_dir: 'windows',
        reload: 'Restart.',
      }),
    } as Response);
    render(
      <AccountCodingAgentConnectModal isOpen onClose={vi.fn()} mcpUrl="https://example.test/mcp" />,
    );
    await user.click(screen.getByRole('button', { name: /Optional: Ragtime skills/ }));
    expect(await screen.findByRole('alert')).toBeTruthy();
    expect(screen.queryByRole('button', { name: /Download/ })).toBeNull();
  });

  it('does not expose a manifest from an obsolete authentication context', async () => {
    const user = userEvent.setup();
    vi.mocked(isResponseAuthContextCurrent).mockReturnValueOnce(false);
    vi.mocked(apiFetch).mockResolvedValue({
      ok: true,
      json: async () => ({
        client: 'opencode',
        skills_revision: 'abc',
        skill_count: 1,
        bytes: 3,
        filename: 'pack.zip',
        install_dir: '~/.config/opencode/skills',
        windows_install_dir: 'windows',
        reload: 'Restart.',
      }),
    } as Response);
    render(
      <AccountCodingAgentConnectModal isOpen onClose={vi.fn()} mcpUrl="https://example.test/mcp" />,
    );
    await user.click(screen.getByRole('button', { name: /Optional: Ragtime skills/ }));
    await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
    expect(screen.queryByRole('button', { name: /Download/ })).toBeNull();
  });

  it.each([
    ['revision', 'wrong', 'zip'],
    ['size', 'abc', 'longer'],
  ])('rejects a download with mismatched %s', async (_kind, revision, content) => {
    const user = userEvent.setup();
    vi.mocked(apiFetch)
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          client: 'opencode',
          skills_revision: 'abc',
          skill_count: 1,
          bytes: 3,
          filename: 'pack.zip',
          install_dir: '~/.config/opencode/skills',
          windows_install_dir: 'windows',
          reload: 'Restart.',
        }),
      } as Response)
      .mockResolvedValueOnce({
        ok: true,
        headers: new Headers({ 'X-Ragtime-Guidance-Revision': revision }),
        blob: async () => new Blob([content]),
      } as Response);
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
    render(
      <AccountCodingAgentConnectModal isOpen onClose={vi.fn()} mcpUrl="https://example.test/mcp" />,
    );
    await user.click(screen.getByRole('button', { name: /Optional: Ragtime skills/ }));
    await user.click(await screen.findByRole('button', { name: 'Download OpenCode skills' }));
    expect(await screen.findByRole('alert')).toBeTruthy();
    expect(click).not.toHaveBeenCalled();
    click.mockRestore();
  });

  it('aborts a pending request when the modal closes', async () => {
    const user = userEvent.setup();
    vi.mocked(apiFetch).mockImplementationOnce(() => new Promise(() => {}));
    const { unmount } = render(
      <AccountCodingAgentConnectModal isOpen onClose={vi.fn()} mcpUrl="https://example.test/mcp" />,
    );
    await user.click(screen.getByRole('button', { name: /Optional: Ragtime skills/ }));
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
    render(
      <AccountCodingAgentConnectModal isOpen onClose={vi.fn()} mcpUrl="https://example.test/mcp" />,
    );
    await user.click(screen.getByRole('button', { name: /Optional: Ragtime skills/ }));
    await screen.findByRole('button', { name: 'Download OpenCode skills' });
    await user.click(screen.getByRole('button', { name: 'Codex' }));
    await screen.findByRole('button', { name: 'Download Codex skills' });
    await user.click(screen.getByRole('button', { name: 'OpenCode' }));
    expect(screen.getByRole('button', { name: 'Download OpenCode skills' })).toBeTruthy();
    expect(apiFetch).toHaveBeenCalledTimes(2);
  });

  it('clears success on a new failed download and restores focus after retry', async () => {
    const user = userEvent.setup();
    const manifest = {
      client: 'opencode',
      skills_revision: 'abc',
      skill_count: 1,
      bytes: 3,
      filename: 'pack.zip',
      install_dir: '~/.config/opencode/skills',
      windows_install_dir: 'windows',
      reload: 'Restart.',
    };
    const archive = () =>
      ({
        ok: true,
        headers: new Headers({ 'X-Ragtime-Guidance-Revision': 'abc' }),
        blob: async () => new Blob(['zip']),
      }) as Response;
    vi.mocked(apiFetch)
      .mockResolvedValueOnce({ ok: true, json: async () => manifest } as Response)
      .mockResolvedValueOnce(archive())
      .mockResolvedValueOnce({ ok: false, status: 500 } as Response)
      .mockResolvedValueOnce(archive());
    class TestURL extends URL {
      static createObjectURL = vi.fn(() => 'blob:test');
      static revokeObjectURL = vi.fn();
    }
    vi.stubGlobal('URL', TestURL);
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
    render(
      <AccountCodingAgentConnectModal isOpen onClose={vi.fn()} mcpUrl="https://example.test/mcp" />,
    );
    await user.click(screen.getByRole('button', { name: /Optional: Ragtime skills/ }));
    await user.click(await screen.findByRole('button', { name: 'Download OpenCode skills' }));
    await screen.findByText(/Downloaded pack.zip/);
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
