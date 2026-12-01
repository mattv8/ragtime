import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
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
  createPdmSandbox: vi.fn(),
  listPdmFolders: vi.fn(),
}));
vi.mock('../api/solidworks', () => ({ solidworksApi }));
vi.mock('./SolidWorksPdmFolderBrowser', () => ({
  SolidWorksPdmFolderBrowser: ({ onPick }: { onPick: (path: string) => void }) => (
    <button type="button" onClick={() => onPick('\\Parent')}>
      Pick parent
    </button>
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
}: {
  initial?: SolidworksPdmLinkConfig[];
  hostStatus?: import('../api/solidworks').SolidworksHostStatus | null;
}) {
  const [links, setLinks] = useState(initial);
  return (
    <SolidWorksPdmLinkPanel
      toolId="sw"
      hostStatus={hostStatus}
      links={links}
      onLinksChange={setLinks}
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
  solidworksApi.listPdmFolders.mockResolvedValue({ folders: [], total: 0 });
});

describe('multi-vault panel integration', () => {
  it('offers setup without an add bar when no tools exist', async () => {
    render(<Harness />);
    expect(await screen.findByText('No PDM tools yet. Linking one is optional.')).toBeTruthy();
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
    expect(screen.queryByRole('radiogroup')).toBeNull();
    const detail = element('solidworks-pdm-vault-detail-a');
    expect(detail.querySelector('[data-sw-pill="state"]')).toBeTruthy();
    expect(detail.querySelector('[data-sw-pill="changes"]')?.textContent).toBe('Changes off');
    for (const pill of detail.querySelectorAll('.sw-panel-header .sw-pill')) {
      expect(pill.querySelector('svg, .rc-polling-indicator')).toBeTruthy();
    }
    expect(detail.textContent).toContain('Read-only SQL');
    expect(detail.textContent).toContain('SQL user');
    expect(detail.textContent).toContain('Windows PDM login');
    await waitFor(() => expect(detail.textContent).toContain('Can read the vault'));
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
    const list = await screen.findByRole('radiogroup');
    expect(within(list).getAllByRole('radio')).toHaveLength(2);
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
    fireEvent.click(element('solidworks-pdm-vault-select-b'));
    expect(first.hasAttribute('hidden')).toBe(true);
    expect(element('solidworks-pdm-vault-detail-b').hasAttribute('hidden')).toBe(false);
    fireEvent.click(element('solidworks-pdm-vault-select-a'));
    expect(input.value).toBe('\\Draft');
    await waitFor(() =>
      expect(element('solidworks-pdm-link-panel').textContent).toContain('1 needs attention'),
    );
  });

  it('caps six rows and immediately unlinks a read-only vault', async () => {
    const tools = Array.from({ length: 6 }, (_, index) => tool(String(index)));
    api.listToolConfigs.mockResolvedValue(tools);
    render(<Harness initial={tools.map((item) => link(item.id))} />);
    expect((await screen.findByRole('radiogroup')).className).toContain('sw-vault-list--capped');
    fireEvent.click(element('solidworks-pdm-unlink-0'));
    await waitFor(() =>
      expect(document.getElementById('solidworks-pdm-vault-detail-0')).toBeNull(),
    );
    expect((element('solidworks-pdm-vault-select-1') as HTMLInputElement).checked).toBe(true);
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
    fireEvent.keyDown(element('solidworks-pdm-unlink-cancel-a'), { key: 'Escape' });
    expect(document.getElementById('solidworks-pdm-unlink-confirm-a')).toBeNull();
    fireEvent.click(element('solidworks-pdm-unlink-a'));
    fireEvent.click(element('solidworks-pdm-unlink-confirm-a'));
    expect(document.getElementById('solidworks-pdm-vault-detail-a')).toBeNull();
  });

  it('isolates write settings and warns about missing rights without blocking rechecks', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha'), tool('b', 'Beta')]);
    render(
      <Harness
        initial={[link('a'), { ...link('b'), approved_folders: ['\\Work'] }]}
        hostStatus={host}
      />,
    );
    await screen.findByRole('radiogroup');
    fireEvent.click(element('solidworks-pdm-vault-select-b'));
    fireEvent.click(element('solidworks-allow-changes-b'));
    expect((element('solidworks-allow-changes-a') as HTMLInputElement).checked).toBe(false);
    await waitFor(() =>
      expect(element('solidworks-pdm-rights-missing-write-b').textContent).toContain(
        'windows.user',
      ),
    );
    const count = solidworksApi.checkPdmRights.mock.calls.length;
    fireEvent.click(
      within(element('solidworks-pdm-vault-detail-b')).getByRole('button', {
        name: 'Check access again',
      }),
    );
    await waitFor(() =>
      expect(solidworksApi.checkPdmRights.mock.calls.length).toBeGreaterThan(count),
    );
    expect((element('solidworks-allow-changes-b') as HTMLInputElement).checked).toBe(true);
  });

  it('merges a sandbox only into the selected vault', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha'), tool('b', 'Beta')]);
    solidworksApi.createPdmSandbox.mockResolvedValue({
      folder: '\\Parent\\Sandbox',
      covered: false,
      approved_folders: ['\\Parent\\Sandbox'],
      allow_write: true,
      scripts_enabled: false,
    });
    render(<Harness initial={[link('a'), link('b')]} hostStatus={host} />);
    await screen.findByRole('radiogroup');
    fireEvent.click(element('solidworks-pdm-vault-select-b'));
    fireEvent.click(element('solidworks-pdm-sandbox-open-b'));
    fireEvent.click(screen.getByRole('button', { name: 'Pick parent' }));
    fireEvent.click(element('solidworks-pdm-sandbox-create-b'));
    await waitFor(() =>
      expect((element('solidworks-allow-changes-b') as HTMLInputElement).checked).toBe(true),
    );
    expect(element('solidworks-pdm-vault-detail-b').textContent).toContain('\\Parent\\Sandbox');
    expect((element('solidworks-allow-changes-a') as HTMLInputElement).checked).toBe(false);
    expect(element('solidworks-pdm-vault-detail-a').textContent).not.toContain('\\Parent\\Sandbox');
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
    expect(await screen.findByRole('radiogroup')).toBeTruthy();
    expect((element('solidworks-pdm-vault-select-b') as HTMLInputElement).checked).toBe(true);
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
    await screen.findByRole('radiogroup');
    await waitFor(() =>
      expect((element('solidworks-pdm-vault-select-b') as HTMLInputElement).checked).toBe(true),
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
    expect(await screen.findByRole('radiogroup')).toBeTruthy();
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
    await screen.findByRole('radiogroup');
    expect((element('solidworks-pdm-add-select') as HTMLSelectElement).disabled).toBe(true);
    expect(element('solidworks-pdm-add-select').textContent).toContain('Maximum 10 vaults linked');
    for (const id of [
      'solidworks-pdm-add-link',
      'solidworks-pdm-setup-open',
      'solidworks-pdm-suggestion-link-extra',
    ]) {
      expect((element(id) as HTMLButtonElement).disabled).toBe(true);
    }
    for (const pill of container.querySelectorAll(
      '.sw-panel-header > .sw-pill, .sw-vault-row .sw-pill',
    )) {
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
    const messages = screen.getAllByText('The PDM client is not installed on this machine.');
    expect(messages).toHaveLength(1);
    expect(messages[0].hasAttribute('data-boxed')).toBe(false);
  });

  it('keeps unique ids, unboxed messages and concise visible status copy', async () => {
    api.listToolConfigs.mockResolvedValue([tool('a', 'Alpha'), tool('b', 'Beta')]);
    const { container } = render(<Harness initial={[link('a'), link('b')]} hostStatus={host} />);
    await screen.findByRole('radiogroup');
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
