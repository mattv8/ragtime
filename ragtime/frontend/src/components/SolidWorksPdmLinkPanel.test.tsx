import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { useState } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { SolidworksPdmLinkConfig } from '../api/solidworks';
import type { ToolConfig } from '../types/api';
import { SolidWorksPdmLinkPanel } from './SolidWorksPdmLinkPanel';

const api = vi.hoisted(() => ({
  listToolConfigs: vi.fn(),
  getPdmIndexStatus: vi.fn(),
  triggerPdmIndex: vi.fn(),
  toggleToolConfig: vi.fn(),
  discoverPdmSchema: vi.fn(),
  createToolConfig: vi.fn(),
  updateToolAccessPolicy: vi.fn(),
}));
vi.mock('../api/client', () => ({ api }));
const solidworksApi = vi.hoisted(() => ({
  checkPdmRights: vi.fn(),
  checkPdmFileAccess: vi.fn(),
  createPdmSandbox: vi.fn(),
  listPdmFolders: vi.fn(),
}));
vi.mock('../api/solidworks', () => ({ solidworksApi }));
vi.mock('./SolidWorksPdmAccessGrant', () => ({
  SolidWorksPdmAccessGrant: ({
    onClose,
    hostKeyPinned,
  }: {
    onClose: (applied: boolean) => void;
    hostKeyPinned: boolean | null;
  }) => (
    <div role="dialog" data-host-key-pinned={String(hostKeyPinned)}>
      <button onClick={() => onClose(false)}>Cancel fix</button>
      <button onClick={() => onClose(true)}>Apply fix</button>
    </div>
  ),
}));

function tool(id: string, database = id): ToolConfig {
  return {
    id,
    name: `PDM ${database}`,
    tool_type: 'solidworks_pdm',
    enabled: true,
    connection_config: { database },
  } as ToolConfig;
}
const link = (id: string): SolidworksPdmLinkConfig => ({
  pdm_tool_id: id,
  allow_write: false,
  approved_folders: [],
});
const readyStatus = { document_count: 1, last_indexed: '2026-01-01', current_job: null };
function Harness({
  initial = [],
  hostStatus = null,
  toolId = 'sw',
  onAccessMapChange,
  onRightsMapChange,
  onTargetsChange,
}: {
  initial?: SolidworksPdmLinkConfig[];
  hostStatus?: import('../api/solidworks').SolidworksHostStatus | null;
  toolId?: string | null;
  onAccessMapChange?: import('./SolidWorksPdmLinkPanel').SolidWorksPdmLinkPanelProps['onAccessMapChange'];
  onRightsMapChange?: import('./SolidWorksPdmLinkPanel').SolidWorksPdmLinkPanelProps['onRightsMapChange'];
  onTargetsChange?: import('./SolidWorksPdmLinkPanel').SolidWorksPdmLinkPanelProps['onTargetsChange'];
}) {
  const [links, setLinks] = useState(initial);
  return (
    <SolidWorksPdmLinkPanel
      toolId={toolId}
      hostStatus={hostStatus}
      links={links}
      onLinksChange={setLinks}
      onAccessMapChange={onAccessMapChange}
      onRightsMapChange={onRightsMapChange}
      onTargetsChange={onTargetsChange}
    />
  );
}
beforeEach(() => {
  api.listToolConfigs.mockResolvedValue([]);
  api.getPdmIndexStatus.mockResolvedValue(readyStatus);
});
afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

const host = {
  running: true,
  pdm: {
    client_installed: true,
    client_version: '2024',
    views: ['Alpha', 'Beta', 'Gamma', 'Delta'].map((vault) => ({
      vault,
      root: `C:\\${vault}`,
      logged_in: true,
      user: 'windows.user',
    })),
  },
} as import('../api/solidworks').SolidworksHostStatus;

function element(id: string): HTMLElement {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Missing element ${id}`);
  return node;
}

beforeEach(() => {
  solidworksApi.checkPdmFileAccess.mockResolvedValue({
    checked: true,
    user: 'windows.user',
    folders: [],
    summary: { total: 0, readable: 0, denied: 0, unknown: 0 },
    error: { code: 'no_index', message: 'No indexed files' },
  });
  solidworksApi.checkPdmRights.mockImplementation(async (_id, request: { folders: string[] }) => ({
    checked: true,
    user: 'windows.user',
    error: null,
    root: {
      path: '\\',
      checked: true,
      exists: true,
      rights: { read: true, add_files: false, check_out: false, add_folders: false },
      write_ready: false,
    },
    folders: request.folders.map((path) => ({
      path,
      checked: true,
      exists: true,
      rights: { read: true, add_files: false, check_out: false, add_folders: false },
      write_ready: false,
    })),
  }));
  solidworksApi.listPdmFolders.mockResolvedValue({
    items: [],
    offset: 0,
    next_offset: null,
    total: 0,
    snapshot: null,
    error: null,
  });
});

describe('multi-vault panel integration', () => {
  it('shows the folder-rights caveat alongside a fix for denied files', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha')]);
    solidworksApi.checkPdmRights.mockResolvedValue({
      checked: true,
      user: 'windows.user',
      error: null,
      root: {
        path: '\\',
        checked: true,
        exists: true,
        rights: { read: true, add_files: true, check_out: true, add_folders: false },
        write_ready: true,
      },
      folders: [],
    });
    solidworksApi.checkPdmFileAccess.mockResolvedValue({
      checked: true,
      user: 'windows.user',
      folders: [{ folder: '\\Secret', status: 'denied', samples: 1, denied: 1 }],
      summary: { total: 1, readable: 0, denied: 1, unknown: 0 },
      error: null,
    });
    render(<Harness initial={[link('a')]} hostStatus={host} />);
    await waitFor(() =>
      expect(element('solidworks-pdm-write-check-a').textContent).toContain('Folder rights OK'),
    );
    await waitFor(() => expect(element('solidworks-pdm-fix-access-a')).toBeTruthy());
    const guidance = element('solidworks-pdm-write-guide-a');
    expect(guidance.textContent).toBe('Workflow-state permissions were not checked.');
    expect(element('solidworks-pdm-fix-guide-a').textContent).toContain('Use Fix access');
    expect(
      element('solidworks-pdm-rights-recheck-a').getAttribute('aria-describedby')?.split(' '),
    ).toContain(guidance.id);
  });

  it('returns focus to Check again after applying a write-only fix', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha')]);
    render(<Harness initial={[{ ...link('a'), allow_write: true }]} hostStatus={host} />);
    await waitFor(() =>
      expect(element('solidworks-pdm-fix-access-a').getAttribute('aria-disabled')).toBeNull(),
    );
    fireEvent.click(element('solidworks-pdm-fix-access-a'));
    fireEvent.click(screen.getByText('Apply fix'));
    await waitFor(() =>
      expect(document.activeElement).toBe(element('solidworks-pdm-rights-recheck-a')),
    );
  });

  it('offers a fix for denied files, returns focus, and rechecks all access after apply', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha')]);
    solidworksApi.checkPdmFileAccess.mockResolvedValue({
      checked: true,
      user: 'windows.user',
      folders: [{ folder: '\\Secret', status: 'denied', samples: 1, denied: 1 }],
      summary: { total: 1, readable: 0, denied: 1, unknown: 0 },
      host_key_pinned: false,
      error: null,
    });
    render(<Harness initial={[link('a')]} hostStatus={host} />);
    await waitFor(() =>
      expect(element('solidworks-pdm-file-access-a').textContent).toContain("Can't see"),
    );
    const fix = element('solidworks-pdm-fix-access-a');
    expect(element('solidworks-pdm-login-box-a').querySelectorAll('.sw-access-guide')).toHaveLength(
      1,
    );
    expect(fix.getAttribute('aria-describedby')).toBe('solidworks-pdm-fix-guide-a');
    fireEvent.click(fix);
    expect(screen.getByRole('dialog').getAttribute('data-host-key-pinned')).toBe('false');
    fireEvent.click(screen.getByText('Cancel fix'));
    await waitFor(() => expect(document.activeElement).toBe(fix));
    solidworksApi.checkPdmRights.mockClear();
    solidworksApi.listPdmFolders.mockClear();
    solidworksApi.checkPdmFileAccess.mockClear();
    fireEvent.click(element('solidworks-pdm-rights-recheck-a'));
    await waitFor(() => expect(solidworksApi.checkPdmFileAccess).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(solidworksApi.listPdmFolders).toHaveBeenCalled());
    expect(solidworksApi.checkPdmRights).toHaveBeenCalled();
    await waitFor(() => expect(fix.getAttribute('aria-disabled')).toBeNull());
    solidworksApi.checkPdmRights.mockClear();
    solidworksApi.listPdmFolders.mockClear();
    solidworksApi.checkPdmFileAccess.mockClear();
    fireEvent.click(fix);
    fireEvent.click(screen.getByText('Apply fix'));
    await waitFor(() => expect(solidworksApi.checkPdmFileAccess).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(solidworksApi.listPdmFolders).toHaveBeenCalled());
    expect(solidworksApi.checkPdmRights).toHaveBeenCalled();
  });

  it('lets a newer login failure supersede a successful rights result and blocks Refresh', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha')]);
    const { rerender } = render(<Harness initial={[link('a')]} hostStatus={host} />);
    await screen.findByText('Logged in as windows.user');
    const newer = {
      ...host,
      pdm: {
        ...host.pdm!,
        views: host.pdm!.views.map((view) =>
          view.vault === 'Alpha' ? { ...view, logged_in: false } : view,
        ),
        linked_vaults: [
          {
            pdm_tool_id: 'a',
            vault: 'Alpha',
            root: 'C:\\Alpha',
            logged_in: false,
            user: null,
            writes_enabled: false,
            approved_folders: [],
            problem: 'login_failed' as const,
          },
        ],
      },
    };
    rerender(<Harness initial={[link('a')]} hostStatus={newer} />);
    await screen.findByText('Not logged in to Alpha');
    solidworksApi.checkPdmRights.mockClear();
    solidworksApi.listPdmFolders.mockClear();
    fireEvent.click(element('solidworks-pdm-refresh'));
    await waitFor(() => expect(api.listToolConfigs).toHaveBeenCalledTimes(2));
    expect(solidworksApi.checkPdmRights).not.toHaveBeenCalled();
    expect(solidworksApi.listPdmFolders).not.toHaveBeenCalled();
    fireEvent.click(element('solidworks-pdm-rights-recheck-a'));
    await screen.findByText('Logged in as windows.user');
  });

  it('refreshes ready, unchecked and failed vaults with the selected vault first', async () => {
    api.listToolConfigs.mockResolvedValue([
      tool('a', 'Alpha'),
      tool('b', 'Beta'),
      tool('c', 'Gamma'),
    ]);
    const state = {
      ...host,
      pdm: {
        ...host.pdm!,
        views: host.pdm!.views.map((view) =>
          ['Alpha', 'Gamma'].includes(view.vault) ? { ...view, logged_in: false } : view,
        ),
        linked_vaults: [
          {
            pdm_tool_id: 'a',
            vault: 'Alpha',
            root: 'C:\\Alpha',
            logged_in: false,
            user: null,
            writes_enabled: false,
            approved_folders: [],
            problem: 'not_checked' as const,
          },
          {
            pdm_tool_id: 'c',
            vault: 'Gamma',
            root: 'C:\\Gamma',
            logged_in: false,
            user: null,
            writes_enabled: false,
            approved_folders: [],
            problem: 'error' as const,
          },
        ],
      },
    };
    render(<Harness initial={[link('a'), link('b'), link('c')]} hostStatus={state} />);
    await screen.findByRole('tablist');
    fireEvent.click(element('solidworks-pdm-vault-tab-b'));
    await screen.findByText('Logged in as windows.user');
    await waitFor(() => expect(solidworksApi.listPdmFolders).toHaveBeenCalled());
    solidworksApi.checkPdmRights.mockClear();
    solidworksApi.listPdmFolders.mockClear();
    fireEvent.click(element('solidworks-pdm-refresh'));
    await waitFor(() =>
      expect(solidworksApi.checkPdmRights.mock.calls.map((call) => call[1].pdm_tool_id)).toEqual([
        'b',
        'a',
        'c',
      ]),
    );
    await waitFor(() =>
      expect(solidworksApi.listPdmFolders.mock.calls.map((call) => call[1].pdm_tool_id)).toEqual(
        expect.arrayContaining(['a', 'b', 'c']),
      ),
    );
    expect(solidworksApi.listPdmFolders.mock.calls[0][1].pdm_tool_id).toBe('b');
  });
  it('emits access maps keyed by linked vault', async () => {
    const onAccessMapChange = vi.fn();
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha')]);
    render(
      <Harness initial={[link('a')]} hostStatus={host} onAccessMapChange={onAccessMapChange} />,
    );
    await waitFor(() =>
      expect(onAccessMapChange).toHaveBeenCalledWith(
        expect.objectContaining({
          a: expect.objectContaining({ access: 'ready', writeCheck: expect.any(Object) }),
        }),
      ),
    );
    fireEvent.click(element('solidworks-pdm-unlink-a'));
    await waitFor(() => expect(onAccessMapChange).toHaveBeenLastCalledWith({}));
  });

  it.each([
    ['not_checked', 'Login not checked yet', 'Not checked'],
    ['error', "Couldn't check the login", 'Check failed'],
  ] as const)('shows %s status and offers a manual check', async (problem, text, label) => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha'), tool('b', 'Beta')]);
    const offline = {
      ...host,
      pdm: {
        ...host.pdm!,
        views: host.pdm!.views.map((view) => ({ ...view, logged_in: false })),
        linked_vaults: [
          {
            pdm_tool_id: 'a',
            vault: 'Alpha',
            root: 'C:\\Alpha',
            logged_in: false,
            user: null,
            writes_enabled: false,
            approved_folders: [],
            problem,
          },
        ],
      },
    };
    render(<Harness initial={[link('a'), link('b')]} hostStatus={offline} />);
    await waitFor(() => expect(element('solidworks-pdm-login-box-a').textContent).toContain(text));
    expect(element('solidworks-pdm-vault-tab-a').textContent).toContain(label);
    if (problem === 'not_checked')
      expect(element('solidworks-pdm-vault-tab-a').getAttribute('data-tone')).toBe('muted');
    expect(element('solidworks-pdm-rights-recheck-a')).toBeTruthy();
  });

  it('shows backoff guidance and does not retry login failures on Refresh', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha'), tool('b', 'Beta')]);
    const offline = {
      ...host,
      pdm: {
        ...host.pdm!,
        views: host.pdm!.views.map((view) =>
          view.vault === 'Alpha' ? { ...view, logged_in: false } : view,
        ),
        linked_vaults: [
          {
            pdm_tool_id: 'a',
            vault: 'Alpha',
            root: 'C:\\Alpha',
            logged_in: false,
            user: null,
            writes_enabled: false,
            approved_folders: [],
            problem: 'login_failed' as const,
            backoff: true,
          },
        ],
      },
    };
    render(<Harness initial={[link('a'), link('b')]} hostStatus={offline} />);
    await screen.findByText(/Automatic checks are paused/);
    expect(screen.getByRole('button', { name: 'About vault login' })).toBeTruthy();
    await waitFor(() => expect(solidworksApi.checkPdmRights).toHaveBeenCalled());
    solidworksApi.checkPdmRights.mockClear();
    fireEvent.click(element('solidworks-pdm-refresh'));
    await waitFor(() => expect(solidworksApi.checkPdmRights).toHaveBeenCalled());
    expect(
      solidworksApi.checkPdmRights.mock.calls.every((call) => call[1].pdm_tool_id !== 'a'),
    ).toBe(true);
  });

  it('keeps Check again focused while the manual request is pending', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha')]);
    solidworksApi.checkPdmRights.mockImplementation(() => new Promise(() => {}));
    const offline = {
      ...host,
      pdm: { ...host.pdm!, views: host.pdm!.views.map((view) => ({ ...view, logged_in: false })) },
    };
    render(<Harness initial={[link('a')]} hostStatus={offline} />);
    await screen.findByText('Not logged in to Alpha');
    const button = element('solidworks-pdm-rights-recheck-a');
    button.focus();
    fireEvent.click(button);
    await waitFor(() => expect(button.getAttribute('aria-disabled')).toBe('true'));
    expect(document.activeElement).toBe(button);
    fireEvent.click(button);
    expect(solidworksApi.checkPdmRights).toHaveBeenCalledTimes(1);
  });

  it('shows read failure before write access and blocks enabling changes', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha')]);
    solidworksApi.checkPdmRights.mockResolvedValue({
      checked: true,
      user: 'windows.user',
      error: null,
      root: {
        path: '\\',
        checked: true,
        exists: true,
        rights: { read: false, add_files: true, check_out: true, add_folders: true },
        write_ready: false,
      },
      folders: [],
    });
    render(<Harness initial={[link('a')]} hostStatus={host} />);
    await screen.findByText('Cannot read the vault');
    const checks = element('solidworks-pdm-login-box-a').querySelectorAll('[data-sw-check]');
    expect(Array.from(checks).map((item) => item.getAttribute('data-sw-check'))).toEqual([
      'login',
      'vault-rights',
      'file-access',
    ]);
    expect(element('solidworks-pdm-fix-guide-a').textContent).toContain('Read file contents');
    expect(element('solidworks-pdm-fix-access-a')).toBeTruthy();
    expect(document.getElementById('solidworks-pdm-read-guide-a')).toBeNull();
    expect(document.getElementById('solidworks-pdm-write-guide-a')).toBeNull();
    expect(element('solidworks-allow-changes-reason-a').textContent).toContain(
      'can read the vault',
    );
  });

  it('uses one identified agent notice and renders its popover without nesting warnings', async () => {
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => {});
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha')]);
    const unreachable = {
      ...host,
      running: false,
      error: { code: 'ssh_unreachable', message: 'offline' },
    };
    const { rerender } = render(<Harness initial={[link('a')]} hostStatus={unreachable} />);
    await screen.findByText("Ragtime can't reach the agent computer.");
    expect(element('solidworks-pdm-agent-notice').getAttribute('data-sw-agent-notice')).toBe(
      'ssh_unreachable',
    );
    expect(
      element('solidworks-pdm-link-panel').querySelector('.sw-panel-header .sw-pill')?.textContent,
    ).toContain('Agent unreachable');
    expect(consoleError.mock.calls.flat().join(' ')).not.toContain('validateDOMNesting');
    rerender(
      <Harness
        initial={[link('a')]}
        hostStatus={{ ...host, pdm: { ...host.pdm!, client_installed: false } }}
      />,
    );
    expect(element('solidworks-pdm-agent-notice').getAttribute('data-sw-agent-notice')).toBe(
      'client_missing',
    );
    expect(
      element('solidworks-pdm-link-panel').querySelector('.sw-panel-header .sw-pill')?.textContent,
    ).not.toContain('Agent unavailable');
    consoleError.mockRestore();
  });

  it.each([
    ['ssh_auth_failed', 'Agent unreachable'],
    ['host_not_running', 'Agent not running'],
    ['no_interactive_session', 'No Windows session'],
    ['unexpected', 'Agent unavailable'],
  ])('uses the aggregate label for %s', async (code, label) => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha')]);
    render(
      <Harness
        initial={[link('a')]}
        hostStatus={{ ...host, running: false, error: { code, message: 'error' } }}
      />,
    );
    await waitFor(() =>
      expect(
        element('solidworks-pdm-link-panel').querySelector('.sw-panel-header .sw-pill')
          ?.textContent,
      ).toContain(label),
    );
  });

  it('offers setup without an add bar when no tools exist', async () => {
    render(<Harness />);
    await waitFor(() =>
      expect(element('solidworks-pdm-empty').textContent).toContain(
        'No PDM tools yet. Linking one is optional.',
      ),
    );
    expect(screen.getByRole('button', { name: 'Set up a search index' })).toBeTruthy();
    expect(document.getElementById('solidworks-pdm-add-bar')).toBeNull();
  });

  it('offers at most three machine suggestions with the add bar', async () => {
    api.listToolConfigs.mockResolvedValue(
      ['Alpha', 'Beta', 'Gamma', 'Delta'].map((name) => tool(name, name)),
    );
    render(<Harness hostStatus={host} />);
    await screen.findByLabelText('Link a vault');
    expect(screen.getByText('Found on this machine:')).toBeTruthy();
    expect(document.querySelectorAll('[data-sw-suggestion]')).toHaveLength(3);
  });

  it('shows both identities and detail pills for one vault', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha')]);
    render(<Harness initial={[link('a')]} hostStatus={host} />);
    await screen.findByRole('heading', { name: 'Alpha' });
    expect(screen.queryByRole('tablist')).toBeNull();
    const detail = element('solidworks-pdm-vault-detail-a');
    expect(detail.querySelector('[data-sw-pill="state"]')).toBeTruthy();
    expect(detail.querySelector('[data-sw-pill="changes"]')?.textContent).toBe('Changes off');
    for (const pill of detail.querySelectorAll('.sw-panel-header .sw-pill')) {
      expect(pill.querySelector('svg, .rc-polling-indicator')).toBeTruthy();
    }
    expect(detail.textContent).toContain('Read-only SQL');
    expect(detail.textContent).toContain('SQL user');
    expect(detail.textContent).toContain('Windows account');
    await waitFor(() => expect(detail.textContent).toContain('Logged in as windows.user'));
    expect(detail.textContent).toContain('Logged in as windows.user');
  });

  it('switches mounted details, preserves folder drafts and disables duplicate databases', async () => {
    api.listToolConfigs.mockResolvedValue([
      tool('a', 'Alpha'),
      tool('b', 'Beta'),
      tool('c', 'alpha'),
    ]);
    render(
      <Harness initial={[{ ...link('a'), allow_write: true }, link('b')]} hostStatus={host} />,
    );
    const list = await screen.findByRole('tablist');
    expect(within(list).getAllByRole('tab')).toHaveLength(2);
    const first = element('solidworks-pdm-vault-detail-a');
    const input = element('solidworks-pdm-folder-input-a') as HTMLInputElement;
    fireEvent.change(input, { target: { value: '\\Draft' } });
    expect(
      (
        screen.getByRole('option', {
          name: 'PDM alpha (vault alpha already linked)',
        }) as HTMLOptionElement
      ).disabled,
    ).toBe(true);
    fireEvent.click(element('solidworks-pdm-vault-tab-b'));
    expect(first.hasAttribute('hidden')).toBe(true);
    expect(element('solidworks-pdm-vault-detail-b').hasAttribute('hidden')).toBe(false);
    fireEvent.click(element('solidworks-pdm-vault-tab-a'));
    expect(input.value).toBe('\\Draft');
    await waitFor(() =>
      expect(element('solidworks-pdm-link-panel').textContent).toContain('1 needs attention'),
    );
  });

  it('uses roving keyboard navigation with automatic activation', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha'), tool('b', 'Beta')]);
    render(<Harness initial={[link('a'), link('b')]} hostStatus={host} />);
    await screen.findByRole('tablist');
    const a = element('solidworks-pdm-vault-tab-a');
    const b = element('solidworks-pdm-vault-tab-b');
    a.focus();
    fireEvent.keyDown(a, { key: 'ArrowLeft' });
    expect(document.activeElement).toBe(b);
    expect(b.getAttribute('aria-selected')).toBe('true');
    expect(a.tabIndex).toBe(-1);
    fireEvent.keyDown(b, { key: 'Home' });
    expect(document.activeElement).toBe(a);
    fireEvent.keyDown(a, { key: 'End' });
    expect(document.activeElement).toBe(b);
  });

  it.each([
    ['login_failed', 'Not logged in to Alpha'],
    ['busy', 'PDM may be waiting for a login'],
    ['timeout', "PDM didn't answer in time"],
  ] as const)('shows %s for the matching linked vault and can recheck', async (problem, text) => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha'), tool('b', 'Beta')]);
    const offline = {
      ...host,
      pdm: {
        ...host.pdm!,
        views: host.pdm!.views.map((view) => ({ ...view, logged_in: false })),
        linked_vaults: [
          {
            pdm_tool_id: 'a',
            vault: 'Alpha',
            root: 'C:\\Alpha',
            logged_in: false,
            user: null,
            writes_enabled: false,
            approved_folders: [],
            problem,
          },
        ],
      },
    };
    render(<Harness initial={[link('a'), link('b')]} hostStatus={offline} />);
    await screen.findByText(text);
    expect(element('solidworks-pdm-access-guide-a').getAttribute('data-sw-access-state')).toBe(
      problem === 'busy' ? 'pdm_busy' : problem === 'timeout' ? 'pdm_timeout' : problem,
    );
    expect(element('solidworks-pdm-vault-detail-b').textContent).not.toContain(text);
    expect(document.body.textContent).not.toContain('Start the SolidWorks agent and log in');
    expect(solidworksApi.checkPdmRights).not.toHaveBeenCalled();
    expect(solidworksApi.listPdmFolders).not.toHaveBeenCalled();
    fireEvent.click(element('solidworks-pdm-rights-recheck-a'));
    await waitFor(() =>
      expect(element('solidworks-pdm-vault-detail-a').textContent).toContain(
        'Logged in as windows.user',
      ),
    );
  });

  it('reports indexing progress including unchanged documents', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha')]);
    api.getPdmIndexStatus.mockResolvedValue({
      ...readyStatus,
      current_job: {
        status: 'indexing',
        total_documents: 100,
        processed_documents: 20,
        skipped_documents: 10,
      },
    });
    render(<Harness initial={[link('a')]} hostStatus={host} />);
    const bar = await screen.findByRole('progressbar');
    expect(bar.getAttribute('aria-valuenow')).toBe('30');
    expect(bar.getAttribute('aria-valuemax')).toBe('100');
    expect(element('solidworks-pdm-index-progress-a').textContent).toContain('10 unchanged');
    expect(
      element('solidworks-pdm-index-box-a').querySelector('[data-sw-check="index"]'),
    ).toBeNull();
  });

  it('keeps a manually promoted login ready when approved folders change', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha')]);
    solidworksApi.checkPdmRights.mockImplementation(
      async (_id, request: { folders: string[] }) => ({
        checked: true,
        user: 'windows.user',
        error: null,
        root: {
          path: '\\',
          checked: true,
          exists: true,
          rights: { read: true, add_files: true, check_out: true, add_folders: true },
          write_ready: true,
        },
        folders: request.folders.map((path) => ({
          path,
          checked: true,
          exists: true,
          rights: { read: true, add_files: true, check_out: true, add_folders: true },
          write_ready: true,
        })),
      }),
    );
    const offline = {
      ...host,
      pdm: {
        ...host.pdm!,
        views: host.pdm!.views.map((view) => ({ ...view, logged_in: false })),
        linked_vaults: [
          {
            pdm_tool_id: 'a',
            vault: 'Alpha',
            root: 'C:\\Alpha',
            logged_in: false,
            user: null,
            writes_enabled: false,
            approved_folders: [],
            problem: 'login_failed' as const,
          },
        ],
      },
    };
    render(<Harness initial={[{ ...link('a'), allow_write: true }]} hostStatus={offline} />);
    await screen.findByText('Not logged in to Alpha');
    fireEvent.click(element('solidworks-pdm-rights-recheck-a'));
    await screen.findByText('Logged in as windows.user');
    fireEvent.change(element('solidworks-pdm-folder-input-a'), { target: { value: '\\Work' } });
    fireEvent.click(screen.getByRole('button', { name: 'Add folder' }));
    expect(await screen.findByRole('button', { name: 'Create sandbox folder…' })).toBeTruthy();
    expect(element('solidworks-pdm-vault-detail-a').textContent).toContain(
      'Logged in as windows.user',
    );
    await waitFor(() => expect(solidworksApi.checkPdmRights.mock.calls.length).toBeGreaterThan(1));
    expect(element('solidworks-pdm-vault-detail-a').textContent).toContain(
      'Logged in as windows.user',
    );
    expect(screen.getByRole('button', { name: 'Create sandbox folder…' })).toBeTruthy();
  });

  it('requires saving the connection before allowing changes', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha')]);
    render(<Harness initial={[link('a')]} hostStatus={host} toolId={null} />);
    await screen.findByText('Available after you save the connection.');
    expect(element('solidworks-pdm-login-box-a').textContent).toContain('Login not checked');
    expect(document.getElementById('solidworks-pdm-rights-recheck-a')).toBeNull();
    const input = element('solidworks-allow-changes-a') as HTMLInputElement;
    expect(document.getElementById('solidworks-pdm-write-check-a')).toBeNull();
    expect(input.getAttribute('aria-disabled')).toBe('true');
    fireEvent.click(input);
    expect(input.checked).toBe(false);
  });

  it('waits for rights before showing login or probing write access', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha')]);
    let finish!: (value: unknown) => void;
    solidworksApi.checkPdmRights.mockImplementation(
      () =>
        new Promise((resolve) => {
          finish = resolve;
        }),
    );
    render(<Harness initial={[link('a')]} hostStatus={host} />);
    await waitFor(() => expect(solidworksApi.checkPdmRights).toHaveBeenCalled());
    expect(element('solidworks-pdm-vault-detail-a').textContent).toContain(
      'Checking login to Alpha',
    );
    expect(element('solidworks-pdm-vault-detail-a').textContent).not.toContain('Logged in as');
    expect(solidworksApi.listPdmFolders).not.toHaveBeenCalled();
    finish({
      checked: true,
      user: 'windows.user',
      error: null,
      root: {
        path: '\\',
        checked: true,
        exists: true,
        rights: { read: true, add_files: true, check_out: true, add_folders: true },
        write_ready: true,
      },
      folders: [],
    });
    await screen.findByText('Logged in as windows.user');
    expect(solidworksApi.listPdmFolders).not.toHaveBeenCalled();
  });

  it('renders six tabs and immediately unlinks a read-only vault', async () => {
    const tools = Array.from({ length: 6 }, (_, index) => tool(String(index)));
    api.listToolConfigs.mockResolvedValue(tools);
    render(<Harness initial={tools.map((item) => link(item.id))} />);
    expect((await screen.findByRole('tablist')).className).toContain('sw-vault-tabs');
    fireEvent.click(element('solidworks-pdm-unlink-0'));
    await waitFor(() =>
      expect(document.getElementById('solidworks-pdm-vault-detail-0')).toBeNull(),
    );
    expect(element('solidworks-pdm-vault-tab-1').getAttribute('aria-selected')).toBe('true');
  });

  it.each([
    { allow_write: true, approved_folders: [] },
    { allow_write: false, approved_folders: ['\\Work'] },
  ])('confirms unlink with protected settings %#', async (settings) => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha')]);
    render(<Harness initial={[{ ...link('a'), ...settings }]} />);
    await screen.findByRole('heading', { name: 'Alpha' });
    fireEvent.click(element('solidworks-pdm-unlink-a'));
    expect(document.activeElement).toBe(element('solidworks-pdm-unlink-cancel-a'));
    expect(element('solidworks-pdm-unlink-confirm-a').className).toContain('btn-danger');
    expect(
      screen.getByRole('group', { name: 'Unlink Alpha? Its approved folders are cleared.' }),
    ).toBeTruthy();
    fireEvent.keyDown(element('solidworks-pdm-unlink-cancel-a'), { key: 'Escape' });
    expect(document.getElementById('solidworks-pdm-unlink-confirm-a')).toBeNull();
    fireEvent.click(element('solidworks-pdm-unlink-a'));
    fireEvent.click(element('solidworks-pdm-unlink-confirm-a'));
    expect(document.getElementById('solidworks-pdm-vault-detail-a')).toBeNull();
  });

  it('blocks enabling changes without verified write access and allows disabling', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha'), tool('b', 'Beta')]);
    render(
      <Harness
        initial={[link('a'), { ...link('b'), allow_write: true, approved_folders: ['\\Work'] }]}
        hostStatus={host}
      />,
    );
    await screen.findByRole('tablist');
    fireEvent.click(element('solidworks-pdm-vault-tab-b'));
    await waitFor(() =>
      expect(element('solidworks-pdm-rights-missing-write-b').textContent).toContain(
        'windows.user',
      ),
    );
    const count = solidworksApi.checkPdmRights.mock.calls.length;
    fireEvent.click(
      within(element('solidworks-pdm-vault-detail-b')).getByRole('button', {
        name: 'Check again',
      }),
    );
    await waitFor(() =>
      expect(solidworksApi.checkPdmRights.mock.calls.length).toBeGreaterThan(count),
    );
    expect((element('solidworks-allow-changes-b') as HTMLInputElement).checked).toBe(true);
    fireEvent.click(element('solidworks-allow-changes-b'));
    await waitFor(() =>
      expect(element('solidworks-allow-changes-b').getAttribute('aria-disabled')).toBe('true'),
    );
    fireEvent.click(element('solidworks-allow-changes-b'));
    expect((element('solidworks-allow-changes-b') as HTMLInputElement).checked).toBe(false);
    expect(element('solidworks-allow-changes-reason-b').textContent).toContain('Available');
  });

  it('hides the sandbox until changes, a folder and write access are available', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha'), tool('b', 'Beta')]);
    solidworksApi.createPdmSandbox.mockResolvedValue({
      folder: '\\Parent\\Sandbox',
      covered: false,
      approved_folders: ['\\Parent\\Sandbox'],
      allow_write: true,
      scripts_enabled: false,
    });
    render(
      <Harness
        initial={[link('a'), { ...link('b'), allow_write: true, approved_folders: ['\\Parent'] }]}
        hostStatus={host}
      />,
    );
    await screen.findByRole('tablist');
    expect(document.getElementById('solidworks-pdm-sandbox-open-a')).toBeNull();
    expect(document.getElementById('solidworks-pdm-sandbox-open-b')).toBeNull();
  });

  it('offers approved folders as sandbox parents after write verification', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha')]);
    solidworksApi.checkPdmRights.mockImplementation(
      async (_id, request: { folders: string[] }) => ({
        checked: true,
        user: 'windows.user',
        error: null,
        root: {
          path: '\\',
          checked: true,
          exists: true,
          rights: { read: true, add_files: true, check_out: true, add_folders: true },
          write_ready: true,
        },
        folders: request.folders.map((path) => ({
          path,
          checked: true,
          exists: true,
          rights: { read: true, add_files: true, check_out: true, add_folders: true },
          write_ready: true,
        })),
      }),
    );
    render(
      <Harness
        initial={[{ ...link('a'), allow_write: true, approved_folders: ['\\Parts', '\\Projects'] }]}
        hostStatus={host}
      />,
    );
    fireEvent.click(await screen.findByRole('button', { name: 'Create sandbox folder…' }));
    expect(element('solidworks-pdm-sandbox-parents-a').textContent).toContain('\\Parts');
    expect(element('solidworks-pdm-sandbox-parents-a').textContent).toContain('\\Projects');
  });

  it('shows an agent notice only once across vaults', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha'), tool('b', 'Beta')]);
    render(
      <Harness
        initial={[link('a'), link('b')]}
        hostStatus={{ ...host, running: false, error: { code: 'host_not_running', message: '' } }}
      />,
    );
    await screen.findByTestId('solidworks-pdm-link-panel');
    const notices = document.querySelectorAll('[data-sw-agent-notice="host_not_running"]');
    expect(notices).toHaveLength(1);
    expect(notices[0].textContent).toMatch(/start it.*SolidWorks step/i);
  });

  it('publishes pending index status until the first request settles', async () => {
    let finish!: (value: typeof readyStatus) => void;
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha')]);
    api.getPdmIndexStatus.mockReturnValue(
      new Promise((resolve) => {
        finish = resolve;
      }),
    );
    const onTargetsChange = vi.fn();
    render(<Harness initial={[link('a')]} onTargetsChange={onTargetsChange} />);
    await waitFor(() =>
      expect(onTargetsChange).toHaveBeenLastCalledWith({
        a: { tool: tool('a', 'Alpha'), status: null, indexStatusPending: true },
      }),
    );
    await act(async () => finish(readyStatus));
    await waitFor(() =>
      expect(onTargetsChange).toHaveBeenLastCalledWith({
        a: { tool: tool('a', 'Alpha'), status: readyStatus },
      }),
    );
  });

  it('treats a failed initial index request as settled', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha')]);
    api.getPdmIndexStatus.mockRejectedValue(new Error('index unavailable'));
    const onTargetsChange = vi.fn();
    render(<Harness initial={[link('a')]} onTargetsChange={onTargetsChange} />);
    await waitFor(() =>
      expect(onTargetsChange).toHaveBeenLastCalledWith({
        a: { tool: tool('a', 'Alpha'), status: null },
      }),
    );
  });

  it('omits reports while the linked tool list is pending or missing', async () => {
    let finish!: (value: ToolConfig[]) => void;
    api.listToolConfigs.mockReturnValue(
      new Promise((resolve) => {
        finish = resolve;
      }),
    );
    const onRightsMapChange = vi.fn();
    const onAccessMapChange = vi.fn();
    render(
      <Harness
        initial={[link('a')]}
        hostStatus={host}
        onRightsMapChange={onRightsMapChange}
        onAccessMapChange={onAccessMapChange}
      />,
    );
    expect(onRightsMapChange).toHaveBeenLastCalledWith({});
    expect(onAccessMapChange).toHaveBeenLastCalledWith({});
    await act(async () => finish([]));
    expect(onRightsMapChange).toHaveBeenLastCalledWith({});
    expect(onAccessMapChange).toHaveBeenLastCalledWith({});
  });

  it('does not publish a placeholder report after the tool list resolves', async () => {
    let finish!: (value: ToolConfig[]) => void;
    api.listToolConfigs.mockReturnValue(
      new Promise((resolve) => {
        finish = resolve;
      }),
    );
    solidworksApi.checkPdmRights.mockReturnValue(new Promise(() => {}));
    const onAccessMapChange = vi.fn();
    const onRightsMapChange = vi.fn();
    render(
      <Harness
        initial={[link('a')]}
        hostStatus={host}
        onRightsMapChange={onRightsMapChange}
        onAccessMapChange={onAccessMapChange}
      />,
    );
    await act(async () => finish([tool('a', 'Alpha')]));
    await waitFor(() => expect(solidworksApi.checkPdmRights).toHaveBeenCalled());
    expect(onRightsMapChange.mock.calls.every(([map]) => !('a' in map))).toBe(true);
    expect(onAccessMapChange.mock.calls.every(([map]) => !('a' in map))).toBe(true);
  });

  it('publishes settled ready access with idle write when no probe is possible', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha')]);
    const onAccessMapChange = vi.fn();
    render(
      <Harness
        initial={[link('a')]}
        toolId={null}
        hostStatus={host}
        onAccessMapChange={onAccessMapChange}
      />,
    );
    await waitFor(() =>
      expect(onAccessMapChange).toHaveBeenLastCalledWith({
        a: expect.objectContaining({
          access: 'ready',
          writeCheck: expect.objectContaining({ status: 'idle' }),
        }),
      }),
    );
  });

  it('waits for the write probe before publishing access', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha')]);
    let finish!: (value: object) => void;
    solidworksApi.listPdmFolders.mockReturnValue(
      new Promise((resolve) => {
        finish = resolve;
      }),
    );
    const onRightsMapChange = vi.fn();
    const onAccessMapChange = vi.fn();
    render(
      <Harness
        initial={[link('a')]}
        hostStatus={host}
        onRightsMapChange={onRightsMapChange}
        onAccessMapChange={onAccessMapChange}
      />,
    );
    await waitFor(() => expect(solidworksApi.listPdmFolders).toHaveBeenCalled());
    await waitFor(() =>
      expect(onRightsMapChange).toHaveBeenLastCalledWith(
        expect.objectContaining({ a: expect.any(Object) }),
      ),
    );
    expect(onAccessMapChange).toHaveBeenLastCalledWith({});
    await act(async () =>
      finish({ items: [], offset: 0, next_offset: null, total: 0, snapshot: null, error: null }),
    );
    await waitFor(() =>
      expect(onAccessMapChange).toHaveBeenLastCalledWith(
        expect.objectContaining({
          a: expect.objectContaining({
            access: 'ready',
            writeCheck: expect.objectContaining({ status: 'none' }),
          }),
        }),
      ),
    );
  });

  it('omits unsettled vault reports and publishes a failed access after a rights error', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha'), tool('b', 'Beta')]);
    let reject!: (reason: Error) => void;
    solidworksApi.checkPdmRights.mockReturnValue(
      new Promise((_, fail) => {
        reject = fail;
      }),
    );
    const onAccessMapChange = vi.fn();
    const onRightsMapChange = vi.fn();
    render(
      <Harness
        initial={[link('a'), link('b')]}
        hostStatus={host}
        onAccessMapChange={onAccessMapChange}
        onRightsMapChange={onRightsMapChange}
      />,
    );
    await waitFor(() => expect(solidworksApi.checkPdmRights).toHaveBeenCalled());
    expect(onAccessMapChange).toHaveBeenLastCalledWith({});
    expect(onRightsMapChange).toHaveBeenLastCalledWith({});
    await act(async () => reject(new Error('probe failed')));
    await waitFor(() =>
      expect(onAccessMapChange).toHaveBeenLastCalledWith(
        expect.objectContaining({
          a: expect.objectContaining({
            access: 'check_failed',
            writeCheck: expect.objectContaining({ status: 'idle' }),
          }),
        }),
      ),
    );
  });

  it('guards a linked database and links an existing unlinked tool from the real setup form', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha'), tool('b', 'Beta')]);
    render(<Harness initial={[link('a')]} />);
    fireEvent.click(await screen.findByRole('button', { name: 'Set up a new search index' }));
    const database = screen.getByLabelText('Vault database');
    fireEvent.change(database, { target: { value: 'alpha' } });
    expect(element('solidworks-pdm-setup-database-error').textContent).toContain('already linked');
    expect(
      (screen.getByRole('button', { name: 'Connect and start indexing' }) as HTMLButtonElement)
        .disabled,
    ).toBe(true);
    fireEvent.change(database, { target: { value: 'Beta' } });
    fireEvent.click(screen.getByRole('button', { name: 'Link PDM Beta' }));
    expect(await screen.findByRole('tablist')).toBeTruthy();
    expect(element('solidworks-pdm-vault-tab-b').getAttribute('aria-selected')).toBe('true');
  });

  it('creates and selects a new tool through the real setup form', async () => {
    const created = tool('b', 'Beta');
    api.listToolConfigs
      .mockResolvedValueOnce([tool('a', 'Alpha')])
      .mockResolvedValue([tool('a', 'Alpha'), created]);
    api.discoverPdmSchema.mockResolvedValue({ success: true });
    api.createToolConfig.mockResolvedValue(created);
    api.updateToolAccessPolicy.mockResolvedValue({});
    api.triggerPdmIndex.mockResolvedValue({});
    render(<Harness initial={[link('a')]} />);
    fireEvent.click(await screen.findByRole('button', { name: 'Set up a new search index' }));
    for (const [label, value] of [
      ['SQL Server host', 'sql'],
      ['SQL user (read-only)', 'reader'],
      ['SQL password', 'secret'],
      ['Vault database', 'Beta'],
    ]) {
      fireEvent.change(screen.getByLabelText(label), { target: { value } });
    }
    fireEvent.click(screen.getByRole('button', { name: 'Connect and start indexing' }));
    await screen.findByRole('tablist');
    await waitFor(() =>
      expect(element('solidworks-pdm-vault-tab-b').getAttribute('aria-selected')).toBe('true'),
    );
  });

  it('preserves an index-start error after creating and linking a tool', async () => {
    const created = tool('b', 'Beta');
    api.listToolConfigs
      .mockResolvedValueOnce([tool('a', 'Alpha')])
      .mockResolvedValue([tool('a', 'Alpha'), created]);
    api.discoverPdmSchema.mockResolvedValue({ success: true });
    api.createToolConfig.mockResolvedValue(created);
    api.updateToolAccessPolicy.mockResolvedValue({});
    api.triggerPdmIndex.mockRejectedValue(new Error('index offline'));
    render(<Harness initial={[link('a')]} />);
    fireEvent.click(await screen.findByRole('button', { name: 'Set up a new search index' }));
    for (const [label, value] of [
      ['SQL Server host', 'sql'],
      ['SQL user (read-only)', 'reader'],
      ['SQL password', 'secret'],
      ['Vault database', 'Beta'],
    ]) {
      fireEvent.change(screen.getByLabelText(label), { target: { value } });
    }
    fireEvent.click(screen.getByRole('button', { name: 'Connect and start indexing' }));
    expect((await screen.findByRole('alert')).textContent).toContain(
      'Could not start indexing: index offline',
    );
    expect(await screen.findByRole('tablist')).toBeTruthy();
  });

  it('keeps a vault draft mounted while setup is open', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha')]);
    render(<Harness initial={[{ ...link('a'), allow_write: true }]} />);
    fireEvent.click(await screen.findByRole('button', { name: 'Set up a new search index' }));
    const details = element('solidworks-pdm-vault-details');
    expect(details.hasAttribute('hidden')).toBe(true);
    const input = element('solidworks-pdm-folder-input-a') as HTMLInputElement;
    fireEvent.change(input, { target: { value: '\\Draft' } });
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(details.hasAttribute('hidden')).toBe(false);
    expect(element('solidworks-pdm-folder-input-a')).toBe(input);
    expect(input.value).toBe('\\Draft');
  });

  it('disables all linking actions at ten vaults and renders pill icons', async () => {
    const linked = Array.from({ length: 10 }, (_, index) => tool(String(index)));
    api.listToolConfigs.mockResolvedValue([...linked, tool('extra', 'Alpha')]);
    const { container } = render(
      <Harness initial={linked.map((item) => link(item.id))} hostStatus={host} />,
    );
    await screen.findByRole('tablist');
    expect((element('solidworks-pdm-add-select') as HTMLSelectElement).disabled).toBe(true);
    expect(element('solidworks-pdm-add-select').textContent).toContain('Maximum 10 vaults linked');
    for (const id of [
      'solidworks-pdm-add-link',
      'solidworks-pdm-setup-open',
      'solidworks-pdm-suggestion-link-extra',
    ]) {
      expect((element(id) as HTMLButtonElement).disabled).toBe(true);
    }
    for (const pill of container.querySelectorAll('.sw-panel-header > .sw-pill')) {
      expect(pill.querySelector('svg, .rc-polling-indicator')).toBeTruthy();
    }
  });

  it('renders a missing tool with unlink only and a single machine-wide message', async () => {
    render(
      <Harness
        initial={[link('missing')]}
        hostStatus={{ ...host, pdm: { ...host.pdm!, client_installed: false } }}
      />,
    );
    await screen.findByRole('heading', { name: 'Missing PDM tool' });
    const detail = element('solidworks-pdm-vault-detail-missing');
    await waitFor(() => expect(detail.textContent).toContain('not found'));
    expect(within(detail).getByRole('button', { name: /Unlink/ })).toBeTruthy();
    expect(detail.querySelector('[data-sw-box]')).toBeNull();
    const messages = screen.getAllByText("The PDM client isn't installed on the agent computer.");
    expect(messages).toHaveLength(1);
    expect(messages[0].hasAttribute('data-boxed')).toBe(false);
  });

  it('keeps unique ids, unboxed messages and concise visible status copy', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha'), tool('b', 'Beta')]);
    const { container } = render(<Harness initial={[link('a'), link('b')]} hostStatus={host} />);
    await screen.findByRole('tablist');
    const ids = [...container.querySelectorAll('[id]')].map((node) => node.id);
    expect(new Set(ids).size).toBe(ids.length);
    const panel = element('solidworks-pdm-link-panel');
    expect(panel.querySelectorAll('[data-boxed="true"]')).toHaveLength(0);
    const visible = [...panel.querySelectorAll('p, span')].filter(
      (node) => !node.closest('[hidden], [role="alert"], [role="tooltip"], [data-popover]'),
    );
    for (const node of visible) {
      expect((node.textContent ?? '').length).toBeLessThanOrEqual(120);
    }
    for (const node of panel.querySelectorAll('.sw-pill, [data-sw-check]')) {
      if (!node.closest('[hidden]')) expect(node.textContent).not.toMatch(/[·•|]/);
    }
  });
});
