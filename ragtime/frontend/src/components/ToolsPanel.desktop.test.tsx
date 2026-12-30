import {
  fireEvent,
  render,
  renderHook,
  screen,
  waitFor,
  within,
  act,
} from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ToolsPanel } from './ToolsPanel';
import { useUrlSearchFilterState } from './shared/SearchFilterBar';
import {
  apiMock,
  contentProtectionMock,
  setupToolsPanelTest,
  teardownToolsPanelTest,
  ungroupedTool,
} from './ToolsPanel.testSupport';

vi.mock('@/api', async () => ({ api: (await import('./ToolsPanel.testSupport')).apiMock }));
vi.mock('@/api/contentProtection', async () => ({
  ...(await vi.importActual<typeof import('@/api/contentProtection')>('@/api/contentProtection')),
  contentProtectionApi: {
    getConfig: (await import('./ToolsPanel.testSupport')).contentProtectionMock.getConfig,
  },
}));
vi.mock('./ToolWizard', async () => (await import('./ToolsPanel.testSupport')).toolWizardMock);
vi.mock(
  './MountSourceWizard',
  async () => (await import('./ToolsPanel.testSupport')).mountSourceWizardMock,
);
vi.mock(
  './InstructionSkillsDialog',
  async () => (await import('./ToolsPanel.testSupport')).instructionSkillsDialogMock,
);
vi.mock(
  './ToolAccessModal',
  async () => (await import('./ToolsPanel.testSupport')).toolAccessModalMock,
);
vi.mock('./Popover', async () => (await import('./ToolsPanel.testSupport')).popoverMock);
vi.mock(
  './AnimatedCreateButton',
  async () => (await import('./ToolsPanel.testSupport')).animatedCreateButtonMock,
);
vi.mock(
  './DeleteConfirmButton',
  async () => (await import('./ToolsPanel.testSupport')).deleteConfirmButtonMock,
);
vi.mock(
  './shared/Toast',
  async () => (await import('./ToolsPanel.testSupport')).toastComponentsMock,
);
import {
  createDesktopToolsCapabilities,
  DESKTOP_ALLOWED_TOOL_TYPES,
  SERVER_TOOLS_CAPABILITIES,
} from '@/types/toolCapabilities';

describe('tool capabilities', () => {
  it('limits desktop capabilities while preserving all server capabilities', () => {
    const desktop = createDesktopToolsCapabilities({ recipient: 'Example model' });
    expect(desktop.allowedToolTypes).toEqual([
      'postgres',
      'mysql',
      'mssql',
      'http_api',
      'ssh_shell',
      'windows_shell',
      'odoo_shell',
    ]);
    expect(desktop.allowedToolTypes).toEqual(DESKTOP_ALLOWED_TOOL_TYPES);
    expect(desktop.privacyRecipientLabel).toBe('Example model');
    for (const key of Object.keys(SERVER_TOOLS_CAPABILITIES) as (keyof typeof desktop)[]) {
      if (typeof SERVER_TOOLS_CAPABILITIES[key] === 'boolean') {
        expect(SERVER_TOOLS_CAPABILITIES[key]).toBe(true);
        expect(desktop[key]).toBe(false);
      }
    }
    expect(SERVER_TOOLS_CAPABILITIES.allowedToolTypes).toHaveLength(11);
  });
});

describe('desktop ToolsPanel', () => {
  beforeEach(setupToolsPanelTest);
  afterEach(() => {
    teardownToolsPanelTest();
    vi.restoreAllMocks();
  });

  it('omits server-only requests and controls while retaining tool actions', async () => {
    const replaceState = vi.spyOn(window.history, 'replaceState');
    render(<ToolsPanel capabilities={createDesktopToolsCapabilities({ recipient: 'OpenAI' })} />);
    const tool = await screen.findByText('Ungrouped Tool');
    expect(apiMock.listUserspaceMountSources).not.toHaveBeenCalled();
    expect(contentProtectionMock.getConfig).not.toHaveBeenCalled();
    expect(apiMock.subscribeToolHealthEvents).not.toHaveBeenCalled();
    expect(replaceState).not.toHaveBeenCalled();
    expect(document.querySelector('#tools-mount-sources')).toBeNull();
    const connections = document.querySelector('#tools-connections') as HTMLElement;
    expect(within(connections).getByText('Ungrouped Tool')).toBeTruthy();
    expect(within(connections).getByRole('button', { name: /Import/i })).toBeTruthy();
    expect(within(connections).getByRole('button', { name: /Add Tool/i })).toBeTruthy();
    fireEvent.contextMenu(tool);
    const menu = within(screen.getByRole('group', { name: 'Tool actions for Ungrouped Tool' }));
    expect(menu.queryByRole('button', { name: 'Edit Users' })).toBeNull();
    for (const name of ['Test', 'Edit', 'Skills', 'Duplicate', 'Export', 'Delete']) {
      expect(menu.getByRole('button', { name: new RegExp(`^${name}`) })).toBeTruthy();
    }
  });

  it('keeps filter state out of the URL', () => {
    const replaceState = vi.spyOn(window.history, 'replaceState');
    const { result } = renderHook(() => useUrlSearchFilterState('search', { persistInUrl: false }));
    expect(result.current.tags).toEqual([]);
    act(() => result.current.setInput('private search'));
    expect(replaceState).not.toHaveBeenCalled();
  });

  it('notifies after toggling and deleting a tool', async () => {
    const onToolsChanged = vi.fn();
    apiMock.toggleToolConfig.mockResolvedValue({ enabled: false });
    render(
      <ToolsPanel
        capabilities={createDesktopToolsCapabilities({ recipient: 'OpenAI' })}
        onToolsChanged={onToolsChanged}
      />,
    );
    fireEvent.contextMenu(await screen.findByText('Ungrouped Tool'));
    fireEvent.click(screen.getByRole('button', { name: 'Enabled' }));
    await waitFor(() => expect(onToolsChanged).toHaveBeenCalledTimes(1));
    fireEvent.contextMenu(screen.getByText('Ungrouped Tool'));
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));
    fireEvent.click(screen.getByRole('button', { name: 'Delete Tool' }));
    await waitFor(() => expect(apiMock.deleteToolConfig).toHaveBeenCalledWith(ungroupedTool.id));
    expect(onToolsChanged).toHaveBeenCalledTimes(2);
  });
});
