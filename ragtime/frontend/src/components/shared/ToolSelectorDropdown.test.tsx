import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { useMemo, useState } from 'react';
import type { ComponentProps } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('@/api', () => ({ api: {} }));

import {
  ToolSelectorDropdown,
  type ToolSelectorFocusRequest,
  type ToolSelectorStatusBadgeContext,
  type ToolSelectorMenuItem,
  type ToolSelectorStatusBadge,
  type ToolSelectorTool,
} from './ToolSelectorDropdown';
import {
  getEffectiveUserSpaceToolIdSet,
  type UserSpaceToolSelection,
} from '@/utils/userSpaceTools';

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

const groupedTool: ToolSelectorTool = {
  id: 'tool-grouped',
  name: 'Grouped Tool',
  tool_type: 'ssh_shell',
  group_id: 'group-1',
  group_name: 'Alpha Group',
  available: true,
};

const ungroupedTool: ToolSelectorTool = {
  id: 'tool-ungrouped',
  name: 'Ungrouped Tool',
  tool_type: 'postgres',
  available: true,
};

const builtInTool: ToolSelectorTool = {
  id: 'builtin-web-search',
  name: 'Web Search',
  tool_type: 'built-in',
};

const disabledWriteAccessDescription =
  'Ask an admin to enable Allow Write Operations for this tool.';

it.each([
  {
    online: 0,
    offline: 2,
    extra: false,
    direct: false,
    mode: 'custom',
    label: '2/2 selected, 2 unavailable',
    badge: null,
  },
  {
    online: 2,
    offline: 1,
    extra: true,
    direct: false,
    mode: 'custom',
    label: '3/4 selected, 1 unavailable',
    badge: '2',
  },
  {
    online: 2,
    offline: 1,
    extra: false,
    direct: false,
    mode: 'custom',
    label: '3/3 selected, 1 unavailable',
    badge: '2',
  },
  {
    online: 0,
    offline: 1,
    extra: false,
    direct: true,
    mode: 'custom',
    label: '1/1 selected, 1 unavailable',
    badge: null,
  },
  {
    online: 1,
    offline: 1,
    extra: false,
    direct: false,
    mode: 'default_all',
    label: '1/1 selected',
    badge: '1',
  },
  {
    online: 0,
    offline: 0,
    extra: false,
    direct: false,
    mode: 'custom',
    label: '0/0 selected',
    badge: null,
  },
] as const)(
  'counts selected unavailable tools: $label',
  ({ online, offline, extra, direct, mode, label, badge }) => {
    const unselectedGroupOfflineTool: ToolSelectorTool = {
      ...groupedTool,
      id: 'other-group-offline',
      group_id: 'group-2',
      group_name: 'Unselected Group',
      available: false,
    };
    const tools: ToolSelectorTool[] = [
      ...Array.from({ length: online }, (_, index) => ({ ...groupedTool, id: `online-${index}` })),
      ...Array.from({ length: offline }, (_, index) => ({
        ...groupedTool,
        id: `offline-${index}`,
        available: false,
      })),
      unselectedGroupOfflineTool,
      ...(extra ? [ungroupedTool] : []),
    ];
    const { container } = render(
      <ToolSelectorDropdown
        availableTools={tools}
        selectedToolIds={new Set(direct ? ['offline-0'] : [])}
        selectedToolGroupIds={new Set(['group-1'])}
        toolSelectionMode={mode}
        onSelectionChange={vi.fn()}
        title="Conversation Tools"
      />,
    );
    const trigger = screen.getByRole('button', { name: `Conversation Tools (${label})` });
    expect(trigger.getAttribute('title')).toBe(`Conversation Tools (${label})`);
    expect(container.querySelector('.tool-count-badge')?.textContent ?? null).toBe(badge);
  },
);

it('retains and permits unchecking a selected offline tool', async () => {
  const user = userEvent.setup();
  const offline: ToolSelectorTool = {
    id: 'hosted:server:tool:a',
    name: 'Remote',
    tool_type: 'postgres',
    available: false,
    source_label: 'example.com',
    disabled_reason: 'Offline',
  };
  render(
    <ControlledDropdown
      availableTools={[offline, ungroupedTool]}
      builtInTools={[]}
      initialSelection={{ mode: 'custom', toolIds: [offline.id], toolGroupIds: [] }}
    />,
  );
  await user.click(screen.getByRole('button', { name: /1 unavailable/ }));
  const checkbox = screen.getByRole('checkbox', {
    name: 'Remote, from example.com',
  }) as HTMLInputElement;
  expect(checkbox.checked).toBe(true);
  expect(checkbox.disabled).toBe(false);
  await user.click(checkbox);
  expect(checkbox.checked).toBe(false);
  expect(checkbox.disabled).toBe(true);
});

function expectCheckbox(name: string | RegExp, checked: boolean) {
  expect((screen.getByRole('checkbox', { name }) as HTMLInputElement).checked).toBe(checked);
}

function renderDropdownWithDisabledContextMenu(onChange = vi.fn()) {
  render(
    <ControlledDropdown
      builtInTools={[]}
      initialBuiltInToolIds={[]}
      getToolMenuItems={() => [
        {
          label: 'Write access unavailable',
          description: disabledWriteAccessDescription,
          checked: false,
          disabled: true,
          onChange,
        },
      ]}
    />,
  );

  return { onChange };
}

async function openUngroupedToolContextMenu(user: ReturnType<typeof userEvent.setup>) {
  await user.click(screen.getByTitle('Conversation Tools (2/2 selected)'));
  fireEvent.contextMenu(screen.getByText('Ungrouped Tool').closest('.userspace-tool-item')!);
}

interface ControlledDropdownProps {
  availableTools?: ToolSelectorTool[];
  builtInTools?: ToolSelectorTool[];
  initialSelection?: UserSpaceToolSelection;
  initialBuiltInToolIds?: string[];
  focusRequest?: ToolSelectorFocusRequest | null;
  onRequestEnableWorkspaceTool?: (toolId: string) => void;
  getToolMenuItems?: (tool: ToolSelectorTool) => ToolSelectorMenuItem[];
  getToolStatusBadge?: (
    tool: ToolSelectorTool,
    context: ToolSelectorStatusBadgeContext,
  ) => ToolSelectorStatusBadge | null;
  openDirection?: 'down' | 'up';
}

function ControlledDropdown({
  availableTools: availableToolsProp = [groupedTool, ungroupedTool],
  builtInTools = [builtInTool],
  initialSelection = {
    mode: 'default_all',
    toolIds: [],
    toolGroupIds: [],
  },
  initialBuiltInToolIds = [builtInTool.id],
  focusRequest = null,
  onRequestEnableWorkspaceTool,
  getToolMenuItems,
  getToolStatusBadge,
  openDirection,
}: ControlledDropdownProps) {
  const availableTools = useMemo(() => availableToolsProp, [availableToolsProp]);
  const [selection, setSelection] = useState<UserSpaceToolSelection>({
    ...initialSelection,
  });
  const [selectedBuiltInToolIds, setSelectedBuiltInToolIds] = useState(
    () => new Set(initialBuiltInToolIds),
  );
  const effectiveSelectedToolIds = useMemo(
    () => getEffectiveUserSpaceToolIdSet(selection, availableTools),
    [availableTools, selection],
  );

  return (
    <>
      <ToolSelectorDropdown
        availableTools={availableTools}
        selectedToolIds={effectiveSelectedToolIds}
        toolSelectionMode={selection.mode}
        selectedToolGroupIds={new Set(selection.toolGroupIds)}
        onSelectionChange={setSelection}
        builtInTools={builtInTools}
        selectedBuiltInToolIds={selectedBuiltInToolIds}
        onToggleBuiltInTool={(toolId) => {
          setSelectedBuiltInToolIds((previous) => {
            const next = new Set(previous);
            if (next.has(toolId)) {
              next.delete(toolId);
            } else {
              next.add(toolId);
            }
            return next;
          });
        }}
        onBulkBuiltInToggle={(selected) => {
          setSelectedBuiltInToolIds(
            selected ? new Set(builtInTools.map((tool) => tool.id)) : new Set(),
          );
        }}
        toolGroups={[{ id: 'group-1', name: 'Alpha Group' }]}
        title="Conversation Tools"
        openDirection={openDirection}
        focusRequest={focusRequest}
        onRequestEnableWorkspaceTool={onRequestEnableWorkspaceTool}
        getToolMenuItems={getToolMenuItems}
        getToolStatusBadge={getToolStatusBadge}
      />
      <output data-testid="selection-state">{JSON.stringify(selection)}</output>
    </>
  );
}

describe('ToolSelectorDropdown bulk selection', () => {
  it.each([
    {
      label: 'deselects configured tools before built-in tools, then reselects all presented tools',
      props: {},
      triggerTitle: 'Conversation Tools (3/3 selected)',
      firstAction: 'Deselect all',
      firstExpected: [
        ['Select all tools in Alpha Group', false],
        [/Ungrouped Tool/, false],
        ['Web Search', true],
      ] as const,
      secondAction: 'Deselect all',
      secondExpected: [['Web Search', false]] as const,
      finalAction: 'Select all',
      finalExpected: [
        ['Select all tools in Alpha Group', true],
        [/Ungrouped Tool/, true],
        ['Web Search', true],
      ] as const,
    },
    {
      label: 'falls back to a two-step cycle when only built-in tools are presented',
      props: { availableTools: [] },
      triggerTitle: 'Conversation Tools (1/1 selected)',
      firstAction: 'Deselect all',
      firstExpected: [['Web Search', false]] as const,
      finalAction: 'Select all',
      finalExpected: [['Web Search', true]] as const,
    },
    {
      label: 'falls back to a two-step cycle when only configured tools are presented',
      props: { builtInTools: [], initialBuiltInToolIds: [] },
      triggerTitle: 'Conversation Tools (2/2 selected)',
      firstAction: 'Deselect all',
      firstExpected: [
        ['Select all tools in Alpha Group', false],
        [/Ungrouped Tool/, false],
      ] as const,
      finalAction: 'Select all',
      finalExpected: [
        ['Select all tools in Alpha Group', true],
        [/Ungrouped Tool/, true],
      ] as const,
    },
    {
      label: 'selects all presented tools from a partial custom selection',
      props: {
        initialSelection: {
          mode: 'custom' as const,
          toolIds: [ungroupedTool.id],
          toolGroupIds: [],
        },
        initialBuiltInToolIds: [],
      },
      triggerTitle: 'Conversation Tools (1/3 selected)',
      firstAction: 'Select all',
      firstExpected: [
        ['Select all tools in Alpha Group', true],
        [/Ungrouped Tool/, true],
        ['Web Search', true],
      ] as const,
    },
  ])(
    '$label',
    async ({
      props,
      triggerTitle,
      firstAction,
      firstExpected,
      secondAction,
      secondExpected,
      finalAction,
      finalExpected,
    }) => {
      const user = userEvent.setup();
      render(<ControlledDropdown {...props} />);

      await user.click(screen.getByTitle(triggerTitle));

      await user.click(screen.getByRole('button', { name: firstAction }));
      firstExpected.forEach(([name, checked]) => expectCheckbox(name, checked));

      if (secondAction && secondExpected) {
        expect(screen.getByRole('button', { name: secondAction })).toBeDefined();
        await user.click(screen.getByRole('button', { name: secondAction }));
        secondExpected.forEach(([name, checked]) => expectCheckbox(name, checked));
      }

      if (finalAction && finalExpected) {
        expect(screen.getByRole('button', { name: finalAction })).toBeDefined();
        await user.click(screen.getByRole('button', { name: finalAction }));
        finalExpected.forEach(([name, checked]) => expectCheckbox(name, checked));
      }
    },
  );

  it('does not preserve out-of-scope hidden tool ids when selecting visible tools', async () => {
    const user = userEvent.setup();
    render(
      <ControlledDropdown
        availableTools={[groupedTool]}
        builtInTools={[]}
        initialBuiltInToolIds={[]}
        initialSelection={{
          mode: 'custom',
          toolIds: ['tool-hidden'],
          toolGroupIds: [],
        }}
      />,
    );

    await user.click(screen.getByTitle('Conversation Tools (0/1 selected)'));
    expect(screen.queryByText('tool-hidden')).toBeNull();

    await user.click(screen.getByRole('button', { name: 'Select all' }));

    expect(screen.getByTestId('selection-state').textContent).toBe(
      JSON.stringify({ mode: 'default_all', toolIds: [], toolGroupIds: [] }),
    );
  });

  it('shows unavailable configured tools with the disabled explanation in the status row only', async () => {
    const user = userEvent.setup();
    render(
      <ControlledDropdown
        availableTools={[
          groupedTool,
          {
            ...ungroupedTool,
            available: false,
            disabled_reason: 'Disabled in Workspace',
          },
        ]}
        builtInTools={[]}
        initialBuiltInToolIds={[]}
      />,
    );

    await user.click(screen.getByTitle('Conversation Tools (1/1 selected)'));

    const disabledCheckbox = screen.getByRole('checkbox', {
      name: /Ungrouped Tool/,
    }) as HTMLInputElement;
    expect(disabledCheckbox.disabled).toBe(true);
    expect(screen.getByText('postgres')).toBeDefined();
    expect(screen.getByText('Disabled in Workspace')).toBeDefined();

    await user.hover(screen.getByText('Ungrouped Tool'));

    expect(screen.queryByRole('tooltip')).toBeNull();
  });

  it('requests the workspace tools menu when the disabled enable link is clicked', async () => {
    const user = userEvent.setup();
    const onRequestEnableWorkspaceTool = vi.fn();
    render(
      <ControlledDropdown
        availableTools={[
          groupedTool,
          {
            ...ungroupedTool,
            available: false,
            disabled_reason: 'Disabled in Workspace',
          },
        ]}
        builtInTools={[]}
        initialBuiltInToolIds={[]}
        onRequestEnableWorkspaceTool={onRequestEnableWorkspaceTool}
      />,
    );

    await user.click(screen.getByTitle('Conversation Tools (1/1 selected)'));
    await user.click(
      screen.getByRole('button', { name: 'Enable Ungrouped Tool in Workspace Tools' }),
    );

    expect(onRequestEnableWorkspaceTool).toHaveBeenCalledWith(ungroupedTool.id);
  });

  it('opens the menu and highlights a requested workspace tool', async () => {
    const user = userEvent.setup();
    const { rerender } = render(
      <ControlledDropdown builtInTools={[]} initialBuiltInToolIds={[]} />,
    );

    expect(screen.queryByText('Grouped Tool')).toBeNull();

    rerender(
      <ControlledDropdown
        builtInTools={[]}
        initialBuiltInToolIds={[]}
        focusRequest={{ toolId: groupedTool.id, requestId: 1 }}
      />,
    );

    const row = screen.getByText('Grouped Tool').closest('.userspace-tool-item');
    await waitFor(() => expect(row?.classList.contains('highlight-setting')).toBe(true));

    await user.click(screen.getByTitle('Conversation Tools (2/2 selected)'));
    expect(screen.queryByText('Grouped Tool')).toBeNull();
  });

  it('clears search before highlighting a requested workspace tool', async () => {
    const user = userEvent.setup();
    const { rerender } = render(
      <ControlledDropdown builtInTools={[]} initialBuiltInToolIds={[]} />,
    );

    await user.click(screen.getByTitle('Conversation Tools (2/2 selected)'));
    await user.type(screen.getByRole('textbox', { name: 'Filter tools' }), 'Ungrouped');
    expect(screen.queryByText('Grouped Tool')).toBeNull();

    rerender(
      <ControlledDropdown
        builtInTools={[]}
        initialBuiltInToolIds={[]}
        focusRequest={{ toolId: groupedTool.id, requestId: 1 }}
      />,
    );

    const row = await screen.findByText('Grouped Tool');
    await waitFor(() =>
      expect(row.closest('.userspace-tool-item')?.classList.contains('highlight-setting')).toBe(
        true,
      ),
    );
  });

  it('allows outside clicks to close a focused menu before the target row is processed', async () => {
    const user = userEvent.setup();
    const { rerender } = render(
      <>
        <ControlledDropdown builtInTools={[]} initialBuiltInToolIds={[]} />
        <button type="button">Outside target</button>
      </>,
    );

    await user.click(screen.getByTitle('Conversation Tools (2/2 selected)'));
    await user.type(screen.getByRole('textbox', { name: 'Filter tools' }), 'Ungrouped');

    rerender(
      <>
        <ControlledDropdown
          builtInTools={[]}
          initialBuiltInToolIds={[]}
          focusRequest={{ toolId: groupedTool.id, requestId: 1 }}
        />
        <button type="button">Outside target</button>
      </>,
    );

    await user.click(screen.getByRole('button', { name: 'Outside target' }));

    await waitFor(() => expect(screen.queryByText('Conversation Tools')).toBeNull());
  });

  it('places the access badge in the same title row as the tool name', async () => {
    const user = userEvent.setup();
    render(
      <ControlledDropdown
        availableTools={[{ ...ungroupedTool, allow_write: true }]}
        builtInTools={[]}
        initialBuiltInToolIds={[]}
      />,
    );

    await user.click(screen.getByTitle('Conversation Tools (1/1 selected)'));

    const titleRow = screen.getByText('Ungrouped Tool').closest('.userspace-tool-item-title-row');
    expect(titleRow).not.toBeNull();
    expect(titleRow?.textContent).toContain('Write');
  });

  it.each([
    {
      label: 'renders a workspace-scope write badge without the global icon',
      props: {
        availableTools: [{ ...ungroupedTool, allow_write: true }],
        builtInTools: [],
        initialBuiltInToolIds: [],
        getToolStatusBadge: () => ({
          label: 'Write',
          tone: 'write' as const,
          scope: 'workspace' as const,
          title: 'Write access enabled for this workspace',
        }),
      },
      triggerTitle: 'Conversation Tools (1/1 selected)',
      expectedTitle: 'Write access enabled for this workspace',
      expectedLabel: 'Write',
      expectWorkspaceClass: true,
      expectIcon: false,
    },
    {
      label: 'renders a read-only status badge label from getToolStatusBadge',
      props: {
        availableTools: [ungroupedTool],
        builtInTools: [],
        initialBuiltInToolIds: [],
        getToolStatusBadge: () => ({
          label: 'Read only',
          tone: 'read' as const,
          title: 'Write access unavailable',
        }),
      },
      triggerTitle: 'Conversation Tools (1/1 selected)',
      expectedTitle: 'Write access unavailable',
      expectedLabel: 'Read only',
      expectWorkspaceClass: false,
      expectIcon: false,
    },
    {
      label: 'omits status badges when getToolStatusBadge returns null',
      props: {
        availableTools: [ungroupedTool],
        builtInTools: [],
        initialBuiltInToolIds: [],
        getToolStatusBadge: () => null,
      },
      triggerTitle: 'Conversation Tools (1/1 selected)',
      expectedLabel: null,
    },
  ])(
    '$label',
    async ({
      props,
      triggerTitle,
      expectedTitle,
      expectedLabel,
      expectWorkspaceClass,
      expectIcon,
    }) => {
      const user = userEvent.setup();
      render(<ControlledDropdown {...props} />);

      await user.click(screen.getByTitle(triggerTitle));

      const titleRow = screen.getByText('Ungrouped Tool').closest('.userspace-tool-item-title-row');
      if (expectedLabel === null) {
        expect(titleRow?.querySelector('.userspace-tool-status-badge')).toBeNull();
        expect(titleRow?.textContent).toBe('Ungrouped Tool');
        return;
      }

      expect(titleRow?.textContent).toContain(expectedLabel);
      const badge = screen.getByTitle(expectedTitle!);
      expect(badge.classList.contains('userspace-tool-status-badge-workspace')).toBe(
        expectWorkspaceClass,
      );
      if (expectIcon) {
        expect(badge.querySelector('svg')).not.toBeNull();
      } else {
        expect(badge.querySelector('svg')).toBeNull();
      }
    },
  );

  it('lets status badges depend on selected workspace tool state', async () => {
    const user = userEvent.setup();
    const otherTool: ToolSelectorTool = {
      id: 'tool-other',
      name: 'Other Tool',
      tool_type: 'postgres',
      available: true,
    };
    render(
      <ControlledDropdown
        availableTools={[ungroupedTool, otherTool]}
        initialSelection={{ mode: 'custom', toolIds: [ungroupedTool.id], toolGroupIds: [] }}
        builtInTools={[]}
        initialBuiltInToolIds={[]}
        getToolStatusBadge={(_tool, context) =>
          context.selected
            ? {
                label: 'WORKSPACE READ',
                tone: 'read',
                scope: 'workspace',
                title: 'Selected for this workspace with read access',
              }
            : null
        }
      />,
    );

    await user.click(screen.getByTitle('Conversation Tools (1/2 selected)'));

    const selectedTitleRow = screen
      .getByText('Ungrouped Tool')
      .closest('.userspace-tool-item-title-row');
    const unselectedTitleRow = screen
      .getByText('Other Tool')
      .closest('.userspace-tool-item-title-row');
    expect(selectedTitleRow?.textContent).toContain('WORKSPACE READ');
    expect(unselectedTitleRow?.querySelector('.userspace-tool-status-badge')).toBeNull();
  });

  it('omits status badges for unavailable workspace tools', async () => {
    const user = userEvent.setup();
    render(
      <ControlledDropdown
        availableTools={[
          { ...ungroupedTool, available: false, disabled_reason: 'No recent heartbeat' },
        ]}
        initialSelection={{ mode: 'custom', toolIds: [ungroupedTool.id], toolGroupIds: [] }}
        builtInTools={[]}
        initialBuiltInToolIds={[]}
        getToolStatusBadge={(_tool, context) =>
          context.available
            ? {
                label: 'WORKSPACE READ',
                tone: 'read',
                scope: 'workspace',
              }
            : null
        }
      />,
    );

    await user.click(screen.getByTitle('Conversation Tools (1/1 selected, 1 unavailable)'));

    const titleRow = screen.getByText('Ungrouped Tool').closest('.userspace-tool-item-title-row');
    expect(titleRow?.querySelector('.userspace-tool-status-badge')).toBeNull();
  });

  it('shows a disabled context-menu item and does not fire onChange when clicked', async () => {
    const user = userEvent.setup();
    const { onChange } = renderDropdownWithDisabledContextMenu();

    await openUngroupedToolContextMenu(user);

    const disabledItem = screen.getByText('Write access unavailable').closest('[role="button"]');
    expect(disabledItem?.classList.contains('disabled')).toBe(true);
    expect(
      (disabledItem?.querySelector('input[type="checkbox"]') as HTMLInputElement | null)?.disabled,
    ).toBe(true);

    await user.click(screen.getByText('Write access unavailable'));

    expect(onChange).not.toHaveBeenCalled();
  });

  it('dismisses the context menu when clicking outside it', async () => {
    const user = userEvent.setup();
    renderDropdownWithDisabledContextMenu();

    await openUngroupedToolContextMenu(user);
    expect(screen.getByText('Write access unavailable')).toBeTruthy();

    await user.click(document.body);

    expect(screen.queryByText('Write access unavailable')).toBeNull();
  });

  it('dismisses the context menu when clicking inside the dropdown but outside the menu', async () => {
    const user = userEvent.setup();
    renderDropdownWithDisabledContextMenu();

    await openUngroupedToolContextMenu(user);
    expect(screen.getByText('Write access unavailable')).toBeTruthy();

    await user.click(screen.getByLabelText('Filter tools'));

    expect(screen.queryByText('Write access unavailable')).toBeNull();
  });

  it('dismisses the context menu when focus leaves the window', async () => {
    const user = userEvent.setup();
    renderDropdownWithDisabledContextMenu();

    await openUngroupedToolContextMenu(user);
    expect(screen.getByText('Write access unavailable')).toBeTruthy();

    fireEvent.blur(window);

    expect(screen.queryByText('Write access unavailable')).toBeNull();
  });

  it('renders a link inside a disabled context-menu description and still lets the link handle clicks', async () => {
    const user = userEvent.setup();
    const onNavigate = vi.fn();
    render(
      <ControlledDropdown
        builtInTools={[]}
        initialBuiltInToolIds={[]}
        getToolMenuItems={(tool) => [
          {
            label: 'Write access unavailable',
            description: (
              <>
                Ask an admin to enable "Allow Write Operations" for this tool in{' '}
                <a
                  href="?view=tools"
                  className="btn-link"
                  onClick={(event) => {
                    event.preventDefault();
                    event.stopPropagation();
                    onNavigate(`tool:${tool.id}`);
                  }}
                >
                  Settings &gt; Tools
                </a>
                .
              </>
            ),
            checked: false,
            disabled: true,
            onChange: vi.fn(),
          },
        ]}
      />,
    );

    await user.click(screen.getByTitle('Conversation Tools (2/2 selected)'));
    fireEvent.contextMenu(screen.getByText('Ungrouped Tool').closest('.userspace-tool-item')!);

    const link = screen.getByRole('link', { name: 'Settings > Tools' });
    await user.click(link);

    expect(onNavigate).toHaveBeenCalledWith('tool:tool-ungrouped');
  });

  it('hints that tools support right-click above the pointer when hovering the open dropdown', async () => {
    vi.useFakeTimers();
    userEvent.setup({ advanceTimers: vi.advanceTimersByTimeAsync });
    render(
      <ControlledDropdown
        getToolMenuItems={() => [
          {
            label: 'Enable write access for this workspace',
            checked: false,
            onChange: vi.fn(),
          },
        ]}
      />,
    );

    fireEvent.click(screen.getByTitle('Conversation Tools (3/3 selected)'));
    const dropdown = document.querySelector('.userspace-tool-dropdown') as HTMLElement;
    dropdown.style.zIndex = '9000';
    fireEvent.mouseEnter(dropdown, { clientX: 300, clientY: 250 });
    fireEvent.mouseMove(dropdown, { clientX: 300, clientY: 250 });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(999);
    });
    expect(document.body.querySelector('.popover')).toBeNull();

    fireEvent.mouseMove(dropdown, { clientX: 302, clientY: 252 });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(999);
    });
    expect(document.body.querySelector('.popover')).toBeNull();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1);
    });

    const popover = document.body.querySelector('.popover') as HTMLElement;
    expect(popover).not.toBeNull();
    expect(popover.style.left).toBe('302px');
    expect(popover.style.top).toBe('236px');
    expect(popover.style.zIndex).toBe('9001');
  });

  it('does not hint at right-click when the menu has no right-click options', async () => {
    const user = userEvent.setup();
    render(<ControlledDropdown />);

    await user.click(screen.getByTitle('Conversation Tools (3/3 selected)'));
    await user.hover(document.querySelector('.userspace-tool-dropdown-surface') as HTMLElement);

    await new Promise((resolve) => setTimeout(resolve, 400));
    expect(document.body.querySelector('.popover')).toBeNull();
  });

  it('does not hint at right-click when hovering the trigger while the menu is open', async () => {
    const user = userEvent.setup();
    render(
      <ControlledDropdown
        getToolMenuItems={() => [
          {
            label: 'Enable write access for this workspace',
            checked: false,
            onChange: vi.fn(),
          },
        ]}
      />,
    );

    await user.click(screen.getByTitle('Conversation Tools (3/3 selected)'));
    await user.hover(screen.getByTitle('Conversation Tools (3/3 selected)'));

    await waitFor(() => expect(document.body.querySelector('.popover')).toBeNull());
  });
});

describe('ToolSelectorDropdown placement', () => {
  function rect(left: number, top: number, width: number, height: number) {
    return {
      x: left,
      y: top,
      left,
      top,
      width,
      height,
      right: left + width,
      bottom: top + height,
      toJSON: () => ({}),
    } as DOMRect;
  }

  function setViewport(width: number, height: number) {
    Object.defineProperty(window, 'innerWidth', { configurable: true, value: width });
    Object.defineProperty(window, 'innerHeight', { configurable: true, value: height });
  }

  it('opens upward and rightward from a trigger near the left edge', () => {
    setViewport(500, 500);
    const rectSpy = vi
      .spyOn(HTMLElement.prototype, 'getBoundingClientRect')
      .mockImplementation(function (this: HTMLElement) {
        return this.classList.contains('userspace-tool-dropdown-surface')
          ? rect(0, 0, 320, 200)
          : rect(12, 300, 30, 30);
      });
    render(<ControlledDropdown openDirection="up" />);

    fireEvent.click(screen.getByTitle('Conversation Tools (3/3 selected)'));

    const dropdown = document.querySelector('.userspace-tool-dropdown') as HTMLElement;
    expect(dropdown.style.left).toBe('12px');
    expect(dropdown.style.top).toBe('100px');
    rectSpy.mockRestore();
  });

  it('keeps the menu right-aligned to a trigger near the right edge', () => {
    setViewport(500, 500);
    const rectSpy = vi
      .spyOn(HTMLElement.prototype, 'getBoundingClientRect')
      .mockImplementation(function (this: HTMLElement) {
        return this.classList.contains('userspace-tool-dropdown-surface')
          ? rect(0, 0, 320, 200)
          : rect(400, 300, 30, 30);
      });
    render(<ControlledDropdown openDirection="up" />);

    fireEvent.click(screen.getByTitle('Conversation Tools (3/3 selected)'));

    const dropdown = document.querySelector('.userspace-tool-dropdown') as HTMLElement;
    expect(dropdown.style.left).toBe('110px');
    expect(Number.parseFloat(dropdown.style.left) + 320).toBe(430);
    rectSpy.mockRestore();
  });
});

describe('ToolSelectorDropdown trigger and surface options', () => {
  function renderStandalone(props: Partial<ComponentProps<typeof ToolSelectorDropdown>> = {}) {
    return render(
      <ToolSelectorDropdown
        availableTools={[]}
        selectedToolIds={new Set()}
        onSelectionChange={vi.fn()}
        title="Conversation Tools"
        {...props}
      />,
    );
  }

  it('focuses the zero-tool dialog and restores trigger focus on Escape', async () => {
    const user = userEvent.setup();
    renderStandalone({ hideTitle: true, triggerId: 'tools-trigger' });
    const trigger = screen.getByRole('button', { name: 'Conversation Tools (0/0 selected)' });
    await user.click(trigger);
    const dialog = screen.getByRole('dialog', { name: 'Conversation Tools' });
    await waitFor(() => expect(document.activeElement).toBe(dialog));
    await user.keyboard('{Escape}');
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(document.activeElement).toBe(trigger);
    expect(trigger.id).toBe('tools-trigger');
  });

  it('closes after a footer action runs', async () => {
    const user = userEvent.setup();
    const action = vi.fn();
    renderStandalone({ footer: <button onClick={action}>Manage tools</button> });
    await user.click(screen.getByRole('button', { name: 'Conversation Tools (0/0 selected)' }));
    await user.click(screen.getByRole('button', { name: 'Manage tools' }));
    expect(action).toHaveBeenCalledOnce();
    expect(screen.queryByRole('dialog')).toBeNull();
  });

  it('closes when the route becomes inactive', () => {
    const props = {
      availableTools: [],
      selectedToolIds: new Set<string>(),
      onSelectionChange: vi.fn(),
    };
    const { rerender } = render(<ToolSelectorDropdown {...props} />);
    fireEvent.click(screen.getByRole('button', { name: 'Tools (0/0 selected)' }));
    rerender(<ToolSelectorDropdown {...props} routeActive={false} />);
    expect(screen.queryByRole('dialog')).toBeNull();
  });

  it('activates an interactive badge without changing selection', async () => {
    const user = userEvent.setup();
    const action = vi.fn();
    const onSelectionChange = vi.fn();
    renderStandalone({
      availableTools: [ungroupedTool],
      selectedToolIds: new Set([ungroupedTool.id]),
      onSelectionChange,
      getToolStatusBadge: () => ({ label: 'Read-only', tone: 'read', onClick: action }),
    });
    await user.click(screen.getByRole('button', { name: 'Conversation Tools (1/1 selected)' }));
    await user.click(screen.getByRole('button', { name: 'Read-only' }));
    expect(action).toHaveBeenCalledOnce();
    expect(onSelectionChange).not.toHaveBeenCalled();
    expectCheckbox('Ungrouped Tool', true);
  });

  it('renders a Wrench trigger with aria state and no count badge at zero', () => {
    renderStandalone();

    const trigger = screen.getByRole('button', { name: 'Conversation Tools (0/0 selected)' });
    expect(trigger.textContent).toBe('');
    expect(trigger.querySelector('.lucide-wrench')).not.toBeNull();
    expect(trigger.querySelector('.tool-count-badge')).toBeNull();
    expect(trigger.getAttribute('type')).toBe('button');
    expect(trigger.getAttribute('aria-expanded')).toBe('false');

    fireEvent.click(trigger);
    expect(trigger.getAttribute('aria-expanded')).toBe('true');
    expect(document.querySelector('.userspace-tool-dropdown-surface')).not.toBeNull();
  });

  it('shows the selected count badge when count is above zero', () => {
    renderStandalone({
      builtInTools: [builtInTool],
      selectedBuiltInToolIds: new Set([builtInTool.id]),
    });

    const trigger = screen.getByRole('button', { name: 'Conversation Tools (1/1 selected)' });
    expect(trigger.querySelector('.lucide-wrench')).not.toBeNull();
    expect(trigger.querySelector('.tool-count-badge')?.textContent).toBe('1');
  });

  it('hides the badge but reports the selection when only unavailable tools are selected', () => {
    const offline = { ...ungroupedTool, available: false, disabled_reason: 'Offline' };
    renderStandalone({
      availableTools: [offline],
      selectedToolIds: new Set([offline.id]),
      toolSelectionMode: 'custom',
    });

    const trigger = screen.getByRole('button', {
      name: 'Conversation Tools (1/1 selected, 1 unavailable)',
    });
    expect(trigger.querySelector('.tool-count-badge')).toBeNull();
    expect(trigger.getAttribute('title')).toBe('Conversation Tools (1/1 selected, 1 unavailable)');
  });

  it('renders subtitle and footer inside the dropdown surface', () => {
    renderStandalone({
      builtInTools: [builtInTool],
      selectedBuiltInToolIds: new Set(),
      subtitle: 'Pick tools for this chat',
      footer: <span>Manage in Tools</span>,
    });

    fireEvent.click(screen.getByRole('button', { name: 'Conversation Tools (0/1 selected)' }));

    const surface = document.querySelector('.userspace-tool-dropdown-surface') as HTMLElement;
    const subtitle = surface.querySelector('[data-tool-selector-subtitle]');
    const footer = surface.querySelector('[data-tool-selector-footer]');
    expect(subtitle?.textContent).toBe('Pick tools for this chat');
    expect(subtitle?.classList.contains('userspace-tool-dropdown-subtitle')).toBe(true);
    expect(footer?.textContent).toBe('Manage in Tools');
    expect(footer?.classList.contains('userspace-tool-dropdown-footer')).toBe(true);
    expect(surface.lastElementChild).toBe(footer);
  });

  it('hides the title row while retaining the dialog name', () => {
    renderStandalone({
      builtInTools: [builtInTool],
      selectedBuiltInToolIds: new Set(),
      hideTitle: true,
      saving: true,
    });

    fireEvent.click(screen.getByRole('button', { name: 'Conversation Tools (0/1 selected)' }));

    expect(document.querySelector('.userspace-tool-bulk-toggle')).toBeNull();
    const dialog = screen.getByRole('dialog', { name: 'Conversation Tools' });
    expect(dialog.getAttribute('aria-label')).toBe('Conversation Tools');
    expect(dialog.hasAttribute('aria-labelledby')).toBe(false);
    expect(dialog.querySelector('.userspace-tool-dropdown-title')).toBeNull();
    expect(dialog.querySelector('h4')).toBeNull();
    expect(dialog.querySelector('.userspace-tool-list')?.getAttribute('aria-busy')).toBe('true');
    expect(screen.queryByText('Saving...')).toBeNull();
    expect(screen.queryByText('Show tool calls')).toBeNull();
  });

  it('keeps the title and saving status by default', () => {
    renderStandalone({ saving: true });
    fireEvent.click(screen.getByRole('button', { name: 'Conversation Tools (0/0 selected)' }));
    const dialog = screen.getByRole('dialog', { name: 'Conversation Tools' });
    expect(dialog.getAttribute('aria-labelledby')).toBeTruthy();
    expect(dialog.querySelector('h4')?.textContent).toBe('Conversation Tools');
    expect(dialog.querySelector('.userspace-tool-bulk-toggle')).not.toBeNull();
    expect(dialog.querySelector('.userspace-tool-list')?.getAttribute('aria-busy')).toBe('true');
    expect(screen.getByText('Saving...')).toBeTruthy();
  });

  it('shows emptyMessage instead of the no-match fallback when nothing is configured', () => {
    renderStandalone({ emptyMessage: 'No tools configured yet.' });

    fireEvent.click(screen.getByRole('button', { name: 'Conversation Tools (0/0 selected)' }));

    const empty = document.querySelector('[data-tool-selector-empty]');
    expect(empty?.textContent).toBe('No tools configured yet.');
    expect(empty?.classList.contains('model-selector-empty')).toBe(true);
    expect(document.querySelector('.userspace-tool-list')?.contains(empty)).toBe(true);
    expect(screen.queryByText(/No tools match/)).toBeNull();
  });

  it('keeps the no-match fallback when emptyMessage is not needed', () => {
    renderStandalone({
      builtInTools: [builtInTool],
      selectedBuiltInToolIds: new Set(),
      emptyMessage: 'No tools configured yet.',
    });

    fireEvent.click(screen.getByRole('button', { name: 'Conversation Tools (0/1 selected)' }));

    expect(document.querySelector('[data-tool-selector-empty]')).toBeNull();
  });
});

describe('ToolSelectorDropdown group and row accessibility', () => {
  function renderStandalone(props: Partial<ComponentProps<typeof ToolSelectorDropdown>> = {}) {
    return render(
      <ToolSelectorDropdown
        availableTools={[]}
        selectedToolIds={new Set()}
        onSelectionChange={vi.fn()}
        title="Conversation Tools"
        {...props}
      />,
    );
  }

  it('names the group toggle by its visible text and the checkbox with its source', async () => {
    const user = userEvent.setup();
    renderStandalone({
      availableTools: [{ ...groupedTool, source_label: 'example.com' }],
      builtInTools: [],
    });

    await user.click(screen.getByRole('button', { name: /Conversation Tools/ }));

    const toggle = screen.getByRole('button', { name: /Alpha Group.*example\.com/ });
    expect(toggle.getAttribute('aria-expanded')).toBe('false');
    const checkbox = screen.getByRole('checkbox', {
      name: 'Select all tools in Alpha Group from example.com',
    });
    expect(checkbox.closest('label')?.classList.contains('tool-group-checkbox-hit')).toBe(true);
    expect(checkbox.closest('.tool-group-header-toggle')).toBeNull();
    expect(toggle.closest('.tool-group-section')?.getAttribute('data-tool-group-id')).toBe(
      'group-1',
    );
  });

  it('describes an unavailable tool checkbox with its visible reason', async () => {
    const user = userEvent.setup();
    render(
      <ControlledDropdown
        availableTools={[
          groupedTool,
          { ...ungroupedTool, available: false, disabled_reason: 'Offline' },
        ]}
        builtInTools={[]}
        initialBuiltInToolIds={[]}
      />,
    );

    await user.click(screen.getByTitle('Conversation Tools (1/1 selected)'));

    const checkbox = screen.getByRole('checkbox', { name: /Ungrouped Tool/ });
    const describedBy = checkbox.getAttribute('aria-describedby');
    expect(describedBy).toBeTruthy();
    expect(document.getElementById(describedBy!)?.textContent).toBe('Offline');
  });

  it('toggles a mixed-availability group without selecting its unavailable member', async () => {
    const user = userEvent.setup();
    const offlineGroupTool: ToolSelectorTool = {
      id: 'tool-grouped-offline',
      name: 'Offline Grouped Tool',
      tool_type: 'ssh_shell',
      group_id: 'group-1',
      group_name: 'Alpha Group',
      available: false,
      disabled_reason: 'Offline',
    };
    render(
      <ControlledDropdown
        availableTools={[groupedTool, offlineGroupTool]}
        builtInTools={[]}
        initialBuiltInToolIds={[]}
      />,
    );

    await user.click(screen.getByTitle('Conversation Tools (1/1 selected)'));
    expectCheckbox('Select all tools in Alpha Group', true);

    await user.click(screen.getByRole('checkbox', { name: 'Select all tools in Alpha Group' }));
    expectCheckbox('Select all tools in Alpha Group', false);
    expect(screen.getByTestId('selection-state').textContent).toBe(
      JSON.stringify({ mode: 'custom', toolIds: [], toolGroupIds: [] }),
    );

    await user.click(screen.getByRole('checkbox', { name: 'Select all tools in Alpha Group' }));
    expectCheckbox('Select all tools in Alpha Group', true);
    expect(screen.getByTestId('selection-state').textContent).toBe(
      JSON.stringify({ mode: 'custom', toolIds: [], toolGroupIds: ['group-1'] }),
    );
  });
});
