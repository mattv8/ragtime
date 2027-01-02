import { act, cleanup, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { useState } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import {
  ToolAccessEditor,
  type ToolAccessGroupOption,
  type ToolAccessPolicy,
  type ToolAccessUserOption,
} from './ToolAccessEditor';

const USER_OPTIONS: ToolAccessUserOption[] = [
  {
    id: 'user-1',
    username: 'alice',
    display_name: 'Alice Admin',
    is_admin: false,
  },
  {
    id: 'user-2',
    username: 'bob',
    display_name: null,
    is_admin: false,
  },
  {
    id: 'user-3',
    username: 'admin',
    display_name: 'Admin User',
    is_admin: true,
  },
];
const STANDARD_USER_OPTIONS = USER_OPTIONS.filter((user) => !user.is_admin);

const GROUP_OPTIONS: ToolAccessGroupOption[] = [
  {
    id: 'group-1',
    key: 'engineering',
    display_name: 'Engineering',
    provider: 'ldap',
    member_count: 4,
  },
  {
    id: 'group-2',
    key: 'orphaned',
    display_name: 'Orphaned Group',
    provider: 'local_managed',
    member_count: 0,
  },
];

const BASE_POLICY: ToolAccessPolicy = {
  tool_id: 'tool-1',
  default_chat_access: 'read',
  default_workspace_access: 'deny',
  users: [],
  groups: [],
};

function Harness({
  initialPolicy = BASE_POLICY,
  userOptions = STANDARD_USER_OPTIONS,
  disabled = false,
  globalWriteEnabled = true,
  supportsWrite = true,
  onCheckUserAccess,
}: {
  initialPolicy?: ToolAccessPolicy;
  userOptions?: ToolAccessUserOption[];
  disabled?: boolean;
  globalWriteEnabled?: boolean;
  supportsWrite?: boolean;
  onCheckUserAccess?: (userId: string) => void;
}) {
  const [policy, setPolicy] = useState(initialPolicy);

  return (
    <ToolAccessEditor
      policy={policy}
      userOptions={userOptions}
      groupOptions={GROUP_OPTIONS}
      disabled={disabled}
      globalWriteEnabled={globalWriteEnabled}
      supportsWrite={supportsWrite}
      onCheckUserAccess={onCheckUserAccess}
      onChange={setPolicy}
    />
  );
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe('ToolAccessEditor', () => {
  it('adds users with no grants on any surface', async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    render(
      <ToolAccessEditor
        policy={BASE_POLICY}
        userOptions={STANDARD_USER_OPTIONS}
        groupOptions={GROUP_OPTIONS}
        onChange={onChange}
      />,
    );

    await user.click(screen.getByRole('button', { name: /browse all/i }));
    await user.click(screen.getByRole('option', { name: 'Add Alice Admin' }));
    expect(onChange).toHaveBeenCalledWith(
      expect.objectContaining({
        users: [
          expect.objectContaining({
            chat_access: null,
            workspace_access: null,
            mcp_access: null,
          }),
        ],
      }),
    );
  });

  it('renders compact defaults without a warning callout by default', () => {
    render(<Harness />);

    expect(screen.getByText('Default')).toBeTruthy();
    expect(screen.queryByRole('alert')).toBeNull();
    expect(screen.queryByText(/admins always have full access/i)).toBeNull();
  });

  it('keeps explicit denies out of the alert role', () => {
    render(
      <ToolAccessEditor
        policy={{
          ...BASE_POLICY,
          default_workspace_access: 'read_write',
          users: [
            {
              principal_id: 'user-1',
              chat_access: 'deny',
              workspace_access: null,
              display_name: 'Alice Admin',
              principal_detail: 'alice',
            },
          ],
        }}
        userOptions={USER_OPTIONS}
        groupOptions={GROUP_OPTIONS}
        globalWriteEnabled={false}
        onChange={() => undefined}
      />,
    );

    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('does not show a write warning when only Read+Write is unavailable', () => {
    render(
      <ToolAccessEditor
        policy={{ ...BASE_POLICY, default_workspace_access: 'read_write' }}
        userOptions={USER_OPTIONS}
        groupOptions={GROUP_OPTIONS}
        globalWriteEnabled={false}
        onChange={() => undefined}
      />,
    );

    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('displays Read as the effective default access when tool writes are disabled', async () => {
    const user = userEvent.setup();
    render(
      <Harness
        globalWriteEnabled={false}
        initialPolicy={{ ...BASE_POLICY, default_chat_access: 'read_write' }}
      />,
    );

    const defaultChatAccess = screen.getByRole('combobox', { name: 'Default chat access' });
    expect(defaultChatAccess.textContent).toBe('Read');
    expect((defaultChatAccess as HTMLButtonElement).value).toBe('read');

    await user.click(defaultChatAccess);
    const options = screen.getByRole('listbox', { name: 'Default chat access options' });
    expect(
      within(options).getByRole('option', { name: 'Read' }).getAttribute('aria-selected'),
    ).toBe('true');
    expect(
      within(options).getByRole('option', { name: 'Read+Write' }).getAttribute('aria-selected'),
    ).toBe('false');
  });

  it('disables Read+Write selections and explains when tool writes are disabled', async () => {
    const user = userEvent.setup();
    const originalGetComputedStyle = window.getComputedStyle.bind(window);
    vi.spyOn(window, 'getComputedStyle').mockImplementation((element) => {
      if (element.parentElement?.classList.contains('tool-access-select-dropdown')) {
        const dropdownStyle = Object.create(
          originalGetComputedStyle(element),
        ) as CSSStyleDeclaration;
        Object.defineProperty(dropdownStyle, 'zIndex', { value: '9100' });
        return dropdownStyle;
      }
      return originalGetComputedStyle(element);
    });

    render(
      <Harness
        globalWriteEnabled={false}
        initialPolicy={{
          ...BASE_POLICY,
          users: [
            {
              principal_id: 'user-1',
              chat_access: 'read',
              workspace_access: 'read',
              display_name: 'Alice Admin',
              principal_detail: '@alice',
            },
          ],
        }}
      />,
    );

    await user.click(screen.getByRole('combobox', { name: 'Alice Admin chat access' }));
    const chatOptions = screen.getByRole('listbox', { name: 'Alice Admin chat access options' });
    const explicitChatOption = within(chatOptions).getByRole('option', { name: 'Read+Write' });
    expect(explicitChatOption.getAttribute('aria-disabled')).toBeNull();

    await user.click(explicitChatOption);
    expect(screen.getByRole('combobox', { name: 'Alice Admin chat access' }).textContent).toBe(
      'Read+Write',
    );

    await user.click(screen.getByRole('combobox', { name: 'Default chat access' }));
    const defaultOptions = screen.getByRole('listbox', { name: 'Default chat access options' });
    const blockedDefaultOption = within(defaultOptions).getByRole('option', { name: 'Read+Write' });
    expect(blockedDefaultOption.getAttribute('aria-disabled')).toBe('true');

    await user.hover(blockedDefaultOption);
    const tooltip = await screen.findByRole('tooltip');
    expect(tooltip.textContent).toContain('would grant everyone write access');
    expect(tooltip.textContent).toContain('Enable Write Access on this tool first');
    expect(tooltip.textContent).toContain(
      'Specific users and groups can still be granted Read+Write below.',
    );
    expect(tooltip.style.zIndex).toBe('9101');
  });

  it('preserves explicit read+write overrides when tool writes are disabled globally', () => {
    render(
      <Harness
        globalWriteEnabled={false}
        initialPolicy={{
          ...BASE_POLICY,
          users: [
            {
              principal_id: 'user-1',
              chat_access: 'read_write',
              workspace_access: 'read_write',
              display_name: 'Alice Admin',
              principal_detail: '@alice',
            },
          ],
        }}
      />,
    );

    expect(screen.getByRole('combobox', { name: 'Alice Admin chat access' }).textContent).toBe(
      'Read+Write',
    );
    expect(screen.getByRole('combobox', { name: 'Alice Admin workspace access' }).textContent).toBe(
      'Read+Write',
    );
  });

  it('opens permission options upward when there is not enough space below the trigger', async () => {
    const user = userEvent.setup();
    const originalInnerHeight = window.innerHeight;
    Object.defineProperty(window, 'innerHeight', { configurable: true, value: 430 });
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue({
      bottom: 353,
      height: 34,
      left: 699,
      right: 816,
      top: 319,
      width: 117,
      x: 699,
      y: 319,
      toJSON: () => ({}),
    } as DOMRect);

    render(<Harness />);
    await user.click(screen.getByRole('combobox', { name: 'Default chat access' }));

    const options = screen.getByRole('listbox', { name: 'Default chat access options' });
    expect(options.style.bottom).toBe('115px');
    expect(options.style.top).toBe('');
    expect(options.style.maxHeight).toBe('288px');

    Object.defineProperty(window, 'innerHeight', {
      configurable: true,
      value: originalInnerHeight,
    });
  });

  it('shows persistent browse affordance and no open listbox by default', () => {
    render(<Harness />);

    const browseButton = screen.getByRole('button', { name: /browse all/i });

    expect(browseButton).toBeTruthy();
    expect((browseButton as HTMLButtonElement).disabled).toBe(false);
    expect(browseButton.getAttribute('aria-expanded')).toBe('false');
    expect(browseButton.getAttribute('aria-controls')).toBeTruthy();
    expect(screen.queryByRole('listbox', { name: /add users and groups/i })).toBeNull();
  });

  it('disables browse when there are no principals left to add', () => {
    render(
      <ToolAccessEditor
        policy={BASE_POLICY}
        userOptions={[]}
        groupOptions={[]}
        onChange={() => undefined}
      />,
    );

    const browseButton = screen.getByRole('button', { name: /browse all/i });
    expect((browseButton as HTMLButtonElement).disabled).toBe(true);
    expect(browseButton.getAttribute('aria-expanded')).toBe('false');
    expect(browseButton.getAttribute('aria-controls')).toBeNull();
  });

  it('opens browse-all candidates for every unselected principal on empty query and closes after add', async () => {
    const user = userEvent.setup();

    render(
      <Harness
        initialPolicy={{
          ...BASE_POLICY,
          users: [
            {
              principal_id: 'user-1',
              chat_access: 'read',
              workspace_access: 'read',
              display_name: 'Alice Admin',
              principal_detail: '@alice',
            },
          ],
        }}
      />,
    );

    const input = screen.getByRole('textbox', { name: /search or add users and groups/i });
    const browseButton = screen.getByRole('button', { name: /browse all/i });

    expect((input as HTMLInputElement).value).toBe('');

    await user.click(browseButton);

    const dropdown = screen.getByRole('listbox', { name: /add users and groups/i });
    expect(browseButton.getAttribute('aria-expanded')).toBe('true');

    const options = within(dropdown).getAllByRole('option');
    expect(options).toHaveLength(3);
    expect(within(dropdown).queryByRole('option', { name: /alice admin/i })).toBeNull();
    expect(within(dropdown).getByRole('option', { name: /bob/i })).toBeTruthy();
    expect(within(dropdown).getByRole('option', { name: /engineering/i })).toBeTruthy();
    expect(within(dropdown).getByRole('option', { name: /orphaned group/i })).toBeTruthy();

    await user.click(within(dropdown).getByRole('option', { name: /bob/i }));

    expect(screen.getByText('bob')).toBeTruthy();
    expect((input as HTMLInputElement).value).toBe('');
    expect(screen.queryByRole('listbox', { name: /add users and groups/i })).toBeNull();
    expect(browseButton.getAttribute('aria-expanded')).toBe('false');
  });

  it('dismisses browse-all candidates when clicking outside the selector', async () => {
    const user = userEvent.setup();
    render(<Harness />);

    await user.click(screen.getByRole('button', { name: /browse all/i }));
    expect(screen.getByRole('listbox', { name: /add users and groups/i })).toBeTruthy();

    await user.click(screen.getByRole('columnheader', { name: 'Who' }));

    expect(screen.queryByRole('listbox', { name: /add users and groups/i })).toBeNull();
    expect(screen.getByRole('button', { name: /browse all/i }).getAttribute('aria-expanded')).toBe(
      'false',
    );
  });

  it('dismisses browse-all candidates when clicking the search input', async () => {
    const user = userEvent.setup();
    render(<Harness />);

    await user.click(screen.getByRole('button', { name: /browse all/i }));
    expect(screen.getByRole('listbox', { name: /add users and groups/i })).toBeTruthy();

    await user.click(screen.getByRole('combobox', { name: /search or add users and groups/i }));

    expect(screen.queryByRole('listbox', { name: /add users and groups/i })).toBeNull();
    expect(screen.getByRole('button', { name: /browse all/i }).getAttribute('aria-expanded')).toBe(
      'false',
    );
  });

  it('adds a principal from the search dropdown with inherited access and clears search', async () => {
    const user = userEvent.setup();

    render(<Harness userOptions={USER_OPTIONS} />);

    const input = screen.getByRole('textbox', { name: /search or add users and groups/i });
    await user.type(input, 'ali');

    const dropdown = screen.getByRole('listbox', { name: /add users and groups/i });
    await user.click(within(dropdown).getByRole('option', { name: /alice admin/i }));

    expect(screen.getByText('Alice Admin')).toBeTruthy();
    expect((input as HTMLInputElement).value).toBe('');
    expect(
      (screen.getByRole('combobox', { name: 'Alice Admin chat access' }) as HTMLSelectElement)
        .value,
    ).toBe('inherit');
    expect(
      (screen.getByRole('combobox', { name: 'Alice Admin workspace access' }) as HTMLSelectElement)
        .value,
    ).toBe('inherit');
    expect(screen.queryByRole('listbox', { name: /add users and groups/i })).toBeNull();
  });

  it('shows a Group badge for group candidates but not user candidates', async () => {
    const user = userEvent.setup();

    render(<Harness />);

    await user.click(screen.getByRole('button', { name: /browse all/i }));

    const dropdown = screen.getByRole('listbox', { name: /add users and groups/i });
    const groupOption = within(dropdown).getByRole('option', { name: /engineering/i });
    const userOption = within(dropdown).getByRole('option', { name: /bob/i });

    expect(within(groupOption).getByText('Group')).toBeTruthy();
    expect(within(userOption).queryByText('Group')).toBeNull();
  });

  it('marks admin candidates as unavailable because they already have full access', async () => {
    const user = userEvent.setup();

    render(<Harness userOptions={USER_OPTIONS} />);

    await user.click(screen.getByRole('button', { name: /browse all/i }));

    const adminOption = screen.getByRole('option', { name: /admin user/i });
    expect(within(adminOption).getByText('Admin')).toBeTruthy();
    expect((adminOption as HTMLButtonElement).disabled).toBe(true);
    const accessTable = screen.getByRole('table', { name: 'Tool access policy editor' });
    expect(within(accessTable).queryByRole('row', { name: /Admin User/ })).toBeNull();

    await user.click(adminOption);
    expect(within(accessTable).queryByRole('row', { name: /Admin User/ })).toBeNull();
  });

  it('uses structured provider and member details for group candidates', async () => {
    const user = userEvent.setup();

    render(<Harness />);

    await user.click(screen.getByRole('button', { name: /browse all/i }));

    const dropdown = screen.getByRole('listbox', { name: /add users and groups/i });
    const ldapGroup = within(dropdown).getByRole('option', { name: /engineering/i });
    const internalGroup = within(dropdown).getByRole('option', { name: /orphaned group/i });

    expect(within(ldapGroup).getByText('LDAP')).toBeTruthy();
    expect(within(ldapGroup).getByText('4 members')).toBeTruthy();
    expect(within(ldapGroup).queryByText(/·/)).toBeNull();
    expect(within(internalGroup).queryByText('LDAP')).toBeNull();
    expect(within(internalGroup).getByText('Internal')).toBeTruthy();
    expect(within(internalGroup).getByText('0 members')).toBeTruthy();
  });

  it('prevents duplicate add candidates once a principal is already present', async () => {
    const user = userEvent.setup();

    render(
      <Harness
        initialPolicy={{
          ...BASE_POLICY,
          users: [
            {
              principal_id: 'user-1',
              chat_access: 'read',
              workspace_access: 'read',
              display_name: 'Alice Admin',
              principal_detail: 'alice',
            },
          ],
        }}
      />,
    );

    await user.type(
      screen.getByRole('textbox', { name: /search or add users and groups/i }),
      'ali',
    );

    expect(screen.queryByRole('option', { name: /alice admin/i })).toBeNull();
    expect(screen.queryByRole('listbox', { name: /add users and groups/i })).toBeNull();
  });

  it('updates chat and workspace selects independently', async () => {
    const user = userEvent.setup();

    render(
      <Harness
        initialPolicy={{
          ...BASE_POLICY,
          users: [
            {
              principal_id: 'user-1',
              chat_access: 'read',
              workspace_access: null,
              display_name: 'Alice Admin',
              principal_detail: '@alice',
            },
          ],
        }}
      />,
    );

    const chatSelect = screen.getByRole('combobox', { name: 'Alice Admin chat access' });
    await user.click(chatSelect);
    await user.click(screen.getByRole('option', { name: 'Deny' }));

    const workspaceSelect = screen.getByRole('combobox', { name: 'Alice Admin workspace access' });
    await user.click(workspaceSelect);
    await user.click(screen.getByRole('option', { name: 'Read+Write' }));

    expect(chatSelect.textContent).toBe('Deny');
    expect(workspaceSelect.textContent).toBe('Read+Write');
  });

  it('keeps a row when both surfaces are set back to inherit', async () => {
    const user = userEvent.setup();

    render(
      <Harness
        initialPolicy={{
          ...BASE_POLICY,
          users: [
            {
              principal_id: 'user-1',
              chat_access: 'read',
              workspace_access: 'deny',
              display_name: 'Alice Admin',
              principal_detail: '@alice',
            },
          ],
        }}
      />,
    );

    await user.click(screen.getByRole('combobox', { name: 'Alice Admin chat access' }));
    await user.click(screen.getByRole('option', { name: 'Inherit' }));
    expect(screen.getByText('Alice Admin')).toBeTruthy();

    await user.click(screen.getByRole('combobox', { name: 'Alice Admin workspace access' }));
    await user.click(screen.getByRole('option', { name: 'Inherit' }));

    expect(screen.getByText('Alice Admin')).toBeTruthy();
  });

  it('filters existing rows by the search query and shows a no matches row', async () => {
    const user = userEvent.setup();

    render(
      <Harness
        initialPolicy={{
          ...BASE_POLICY,
          users: [
            {
              principal_id: 'user-1',
              chat_access: 'read',
              workspace_access: 'read',
              display_name: 'Alice Admin',
              principal_detail: '@alice',
            },
          ],
          groups: [
            {
              principal_id: 'group-1',
              chat_access: null,
              workspace_access: 'read',
              display_name: 'Engineering',
              principal_detail: 'LDAP · 4 members',
            },
          ],
        }}
      />,
    );

    const input = screen.getByRole('textbox', { name: /search or add users and groups/i });
    await user.type(input, 'engine');

    expect(screen.queryByText('Alice Admin')).toBeNull();
    expect(screen.getByText('Engineering')).toBeTruthy();

    await user.clear(input);
    await user.type(input, 'missing');

    expect(screen.getByText(/no matching overrides/i)).toBeTruthy();
    expect(screen.getByText('Default')).toBeTruthy();
  });

  it('removes rows with the remove button', async () => {
    const user = userEvent.setup();

    render(
      <Harness
        initialPolicy={{
          ...BASE_POLICY,
          groups: [
            {
              principal_id: 'group-2',
              chat_access: 'read',
              workspace_access: 'read',
              display_name: 'Orphaned Group',
              principal_detail: 'Internal · 0 members',
              orphaned: true,
            },
          ],
        }}
      />,
    );

    await user.click(screen.getByRole('button', { name: 'Remove Orphaned Group' }));

    expect(screen.queryByText('Orphaned Group')).toBeNull();
  });

  it('shows a Group badge only on saved group rows', () => {
    render(
      <Harness
        initialPolicy={{
          ...BASE_POLICY,
          users: [
            {
              principal_id: 'user-1',
              chat_access: 'read',
              workspace_access: 'read',
              display_name: 'Alice Admin',
              principal_detail: '@alice',
            },
          ],
          groups: [
            {
              principal_id: 'group-1',
              chat_access: 'read',
              workspace_access: 'read',
              display_name: 'Engineering',
              principal_detail: 'LDAP · 4 members',
            },
          ],
        }}
      />,
    );

    const userRow = screen.getByText('Alice Admin').closest('[role="row"]');
    const groupRow = screen.getByText('Engineering').closest('[role="row"]');

    expect(userRow).toBeTruthy();
    expect(groupRow).toBeTruthy();
    expect(within(groupRow as HTMLElement).getByText('Group')).toBeTruthy();
    expect(within(userRow as HTMLElement).queryByText('Group')).toBeNull();
  });

  it('shows admins as automatic locked rows with the access explanation on their controls', async () => {
    const user = userEvent.setup();

    render(<Harness userOptions={USER_OPTIONS} globalWriteEnabled={false} />);

    await user.click(screen.getByRole('button', { name: /admins \(1\)/i }));
    const adminRow = screen.getByText('Admin User').closest('[role="row"]');
    expect(adminRow).toBeTruthy();
    expect(within(adminRow as HTMLElement).getByText('Admin')).toBeTruthy();
    expect(screen.queryByText(/^Admins always have full access\./)).toBeNull();

    const adminChatAccess = within(adminRow as HTMLElement).getByRole('combobox', {
      name: 'Admin User chat access',
    });
    expect(adminChatAccess.textContent).toBe('Read+Write');
    expect(adminChatAccess.getAttribute('aria-disabled')).toBe('true');
    expect(
      (
        within(adminRow as HTMLElement).getByRole('button', {
          name: 'Admin User access is automatic',
        }) as HTMLButtonElement
      ).disabled,
    ).toBe(true);

    await user.hover(adminChatAccess);
    expect(await screen.findByText('Admins always have full access.')).toBeTruthy();
  });

  it('disables search, selects, and remove buttons when disabled', () => {
    render(
      <Harness
        disabled
        initialPolicy={{
          ...BASE_POLICY,
          users: [
            {
              principal_id: 'user-1',
              chat_access: 'read',
              workspace_access: 'read',
              display_name: 'Alice Admin',
              principal_detail: '@alice',
            },
          ],
        }}
      />,
    );

    expect(
      (screen.getByRole('textbox', { name: /search or add users and groups/i }) as HTMLInputElement)
        .disabled,
    ).toBe(true);
    expect(
      (screen.getByRole('combobox', { name: 'Default chat access' }) as HTMLButtonElement).disabled,
    ).toBe(true);
    expect(
      (screen.getByRole('combobox', { name: 'Alice Admin chat access' }) as HTMLButtonElement)
        .disabled,
    ).toBe(true);
    expect(
      (screen.getByRole('button', { name: 'Remove Alice Admin' }) as HTMLButtonElement).disabled,
    ).toBe(true);
    expect(
      (screen.getByRole('button', { name: /browse all/i }) as HTMLButtonElement).disabled,
    ).toBe(true);
  });

  it('renders a disabled default remove button instead of pinned text', () => {
    render(<Harness />);

    expect(screen.queryByText('Pinned')).toBeNull();

    const button = screen.getByRole('button', { name: /default access cannot be removed/i });
    expect((button as HTMLButtonElement).disabled).toBe(true);
    expect(button.getAttribute('title')).toMatch(/cannot be removed/i);
  });

  it('exposes accessible select labels for default and principal rows', () => {
    render(
      <Harness
        initialPolicy={{
          ...BASE_POLICY,
          users: [
            {
              principal_id: 'user-1',
              chat_access: 'read',
              workspace_access: 'read',
              display_name: 'Alice Admin',
              principal_detail: '@alice',
            },
          ],
        }}
      />,
    );

    expect(screen.getByRole('combobox', { name: 'Default chat access' })).toBeTruthy();
    expect(screen.getByRole('combobox', { name: 'Default workspace access' })).toBeTruthy();
    expect(screen.getByRole('combobox', { name: 'Alice Admin chat access' })).toBeTruthy();
    expect(screen.getByRole('combobox', { name: 'Alice Admin workspace access' })).toBeTruthy();
  });

  it('shows an MCP column whose Default is Deny', () => {
    render(<Harness />);

    expect(screen.getByRole('columnheader', { name: 'MCP' })).toBeTruthy();
    expect(screen.getByRole('combobox', { name: 'Default MCP access' }).textContent).toBe('Deny');
  });

  it('offers only Deny and Read when writes are unsupported and shows legacy Read+Write as Read', async () => {
    const user = userEvent.setup();
    render(
      <Harness
        supportsWrite={false}
        initialPolicy={{
          ...BASE_POLICY,
          default_chat_access: 'read_write',
          users: [
            {
              principal_id: 'user-1',
              chat_access: 'read_write',
              workspace_access: null,
              mcp_access: null,
              display_name: 'Alice Admin',
              principal_detail: '@alice',
            },
          ],
        }}
      />,
    );

    const aliceChat = screen.getByRole('combobox', { name: 'Alice Admin chat access' });
    expect(aliceChat.textContent).toBe('Read');
    await user.click(aliceChat);
    const aliceOptions = screen.getByRole('listbox', { name: 'Alice Admin chat access options' });
    expect(
      within(aliceOptions)
        .getAllByRole('option')
        .map((o) => o.textContent),
    ).toEqual(['Inherit', 'Deny', 'Read']);

    await user.keyboard('{Escape}');
    await user.click(screen.getByRole('combobox', { name: 'Default chat access' }));
    const defaultOptions = screen.getByRole('listbox', { name: 'Default chat access options' });
    expect(
      within(defaultOptions)
        .getAllByRole('option')
        .map((o) => o.textContent),
    ).toEqual(['Deny', 'Read']);
  });

  it('shows a locked admin Read+Write level as Read when writes are unsupported', async () => {
    const user = userEvent.setup();
    render(<Harness supportsWrite={false} userOptions={USER_OPTIONS} />);

    await user.click(screen.getByRole('button', { name: /admins \(1\)/i }));
    const adminRow = screen.getByText('Admin User').closest('[role="row"]') as HTMLElement;

    expect(
      within(adminRow).getByRole('combobox', { name: 'Admin User chat access' }).textContent,
    ).toBe('Read');
  });

  it('describes an inherited surface with the level it falls back to', () => {
    render(
      <Harness
        initialPolicy={{
          ...BASE_POLICY,
          default_chat_access: 'read',
          users: [
            {
              principal_id: 'user-1',
              chat_access: null,
              workspace_access: 'deny',
              mcp_access: null,
              display_name: 'Alice Admin',
              principal_detail: '@alice',
            },
          ],
        }}
      />,
    );

    const chatAccess = screen.getByRole('combobox', { name: 'Alice Admin chat access' });
    expect(chatAccess.textContent).toBe('Inherit');
    const hintId = chatAccess.getAttribute('aria-describedby') ?? '';
    expect(document.getElementById(hintId)?.textContent).toBe('Default: Read');
  });

  it('labels a principal whose surfaces all inherit as having no rule yet', () => {
    render(
      <Harness
        initialPolicy={{
          ...BASE_POLICY,
          users: [
            {
              principal_id: 'user-1',
              chat_access: null,
              workspace_access: null,
              mcp_access: null,
              display_name: 'Alice Admin',
              principal_detail: '@alice',
            },
          ],
        }}
      />,
    );

    expect(screen.getByText('No rule yet')).toBeTruthy();
  });

  it.each([
    ['Deny on all surfaces', 'deny'],
    ['Allow Read on all surfaces', 'read'],
  ])('applies "%s" to every surface of a row', async (menuItem, level) => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    render(
      <ToolAccessEditor
        policy={{
          ...BASE_POLICY,
          users: [
            {
              principal_id: 'user-1',
              chat_access: 'read_write',
              workspace_access: null,
              mcp_access: 'read',
              display_name: 'Alice Admin',
              principal_detail: '@alice',
            },
          ],
        }}
        userOptions={STANDARD_USER_OPTIONS}
        groupOptions={GROUP_OPTIONS}
        onChange={onChange}
      />,
    );

    await user.click(screen.getByRole('button', { name: 'More actions for Alice Admin' }));
    await user.click(screen.getByRole('menuitem', { name: menuItem }));

    expect(onChange).toHaveBeenCalledWith(
      expect.objectContaining({
        users: [
          expect.objectContaining({
            chat_access: level,
            workspace_access: level,
            mcp_access: level,
          }),
        ],
      }),
    );
  });

  it('offers Check access on user rows only when a handler is provided', async () => {
    const user = userEvent.setup();
    const onCheckUserAccess = vi.fn();
    render(
      <Harness
        userOptions={STANDARD_USER_OPTIONS}
        onCheckUserAccess={onCheckUserAccess}
        initialPolicy={{
          ...BASE_POLICY,
          users: [
            {
              principal_id: 'user-1',
              chat_access: 'read',
              workspace_access: null,
              mcp_access: null,
              display_name: 'Alice Admin',
              principal_detail: '@alice',
            },
          ],
          groups: [
            {
              principal_id: 'group-1',
              chat_access: 'read',
              workspace_access: null,
              mcp_access: null,
              display_name: 'Engineering',
              principal_detail: 'ldap',
            },
          ],
        }}
      />,
    );

    await user.click(screen.getByRole('button', { name: 'More actions for Alice Admin' }));
    await user.click(screen.getByRole('menuitem', { name: 'Check access' }));
    expect(onCheckUserAccess).toHaveBeenCalledWith('user-1');

    await user.click(screen.getByRole('button', { name: 'More actions for Engineering' }));
    expect(screen.queryByRole('menuitem', { name: 'Check access' })).toBeNull();
  });

  it('closes the row actions menu on Escape without reaching parent key handlers', async () => {
    const user = userEvent.setup();
    const onParentKeyDown = vi.fn();
    render(
      <div onKeyDown={onParentKeyDown}>
        <Harness
          initialPolicy={{
            ...BASE_POLICY,
            users: [
              {
                principal_id: 'user-1',
                chat_access: 'read',
                workspace_access: null,
                mcp_access: null,
                display_name: 'Alice Admin',
                principal_detail: '@alice',
              },
            ],
          }}
        />
      </div>,
    );

    await user.click(screen.getByRole('button', { name: 'More actions for Alice Admin' }));
    expect(screen.getByRole('menu')).toBeTruthy();

    await user.keyboard('{Escape}');

    expect(screen.queryByRole('menu')).toBeNull();
    expect(onParentKeyDown).not.toHaveBeenCalled();
  });

  it('collapses automatic admins into one summary row that expands on demand', async () => {
    const user = userEvent.setup();
    render(<Harness userOptions={USER_OPTIONS} />);

    expect(screen.queryByText('Admin User')).toBeNull();
    const toggle = screen.getByRole('button', { name: /admins \(1\)/i });
    expect(toggle.getAttribute('aria-expanded')).toBe('false');

    await user.click(toggle);

    expect(screen.getByText('Admin User')).toBeTruthy();
    expect(toggle.getAttribute('aria-expanded')).toBe('true');
  });

  it('shows a matching admin row while searching without expanding the summary', async () => {
    const user = userEvent.setup();
    render(<Harness userOptions={USER_OPTIONS} />);

    await user.type(
      screen.getByRole('textbox', { name: /search or add users and groups/i }),
      'admin user',
    );

    const accessTable = screen.getByRole('table', { name: 'Tool access policy editor' });
    expect(within(accessTable).getByText('Admin User')).toBeTruthy();
  });

  it('renders browse candidates in the document body so the modal body cannot clip them', async () => {
    const user = userEvent.setup();
    render(<Harness />);

    await user.click(screen.getByRole('button', { name: /browse all/i }));

    expect(screen.getByRole('listbox', { name: /add users and groups/i }).parentElement).toBe(
      document.body,
    );
  });

  it('moves focus through permission options with arrow, Home and End keys', async () => {
    const user = userEvent.setup();
    render(<Harness />);

    const defaultChat = screen.getByRole('combobox', { name: 'Default chat access' });
    await user.click(defaultChat);
    expect(document.activeElement?.textContent).toBe('Read');

    await user.keyboard('{End}');
    expect(document.activeElement?.textContent).toBe('Read+Write');
    await user.keyboard('{Home}');
    expect(document.activeElement?.textContent).toBe('Deny');
    await user.keyboard('{ArrowDown}');
    expect(document.activeElement?.textContent).toBe('Read');

    await user.keyboard('{Escape}');
    expect(screen.queryByRole('listbox', { name: 'Default chat access options' })).toBeNull();
    expect(document.activeElement).toBe(defaultChat);
  });

  it('moves focus from the browse control into browse candidates', async () => {
    const user = userEvent.setup();
    render(<Harness />);

    await user.click(screen.getByRole('button', { name: /browse all/i }));
    const dropdown = screen.getByRole('listbox', { name: /add users and groups/i });

    await user.keyboard('{ArrowDown}');

    expect(document.activeElement).toBe(within(dropdown).getAllByRole('option')[0]);
  });

  it('closes browse candidates on Escape without reaching parent key handlers', async () => {
    const user = userEvent.setup();
    const onParentKeyDown = vi.fn();
    render(
      <div onKeyDown={onParentKeyDown}>
        <Harness />
      </div>,
    );

    await user.click(screen.getByRole('button', { name: /browse all/i }));
    const dropdown = screen.getByRole('listbox', { name: /add users and groups/i });
    const firstOption = within(dropdown).getAllByRole('option')[0];
    act(() => firstOption.focus());

    await user.keyboard('{Escape}');

    expect(screen.queryByRole('listbox', { name: /add users and groups/i })).toBeNull();
    expect(onParentKeyDown).not.toHaveBeenCalled();
  });

  it('adds the highlighted search result with ArrowDown and Enter instead of creating a filter tag', async () => {
    const user = userEvent.setup();
    render(<Harness />);

    const input = screen.getByRole('textbox', { name: /search or add users and groups/i });
    await user.type(input, 'ali');
    await user.keyboard('{ArrowDown}{Enter}');

    expect(within(screen.getByRole('table')).getByText('Alice Admin')).toBeTruthy();
    expect(screen.queryByRole('button', { name: /remove filter: ali/i })).toBeNull();
    expect((input as HTMLInputElement).value).toBe('');
    expect(screen.queryByRole('listbox', { name: /add users and groups/i })).toBeNull();
  });

  it('closes typed search results on Escape without reaching parent key handlers', async () => {
    const user = userEvent.setup();
    const onParentKeyDown = vi.fn();
    render(
      <div onKeyDown={onParentKeyDown}>
        <Harness />
      </div>,
    );

    const input = screen.getByRole('textbox', { name: /search or add users and groups/i });
    await user.type(input, 'ali');
    expect(screen.getByRole('listbox', { name: /add users and groups/i })).toBeTruthy();
    onParentKeyDown.mockClear();

    await user.keyboard('{Escape}');

    expect(screen.queryByRole('listbox', { name: /add users and groups/i })).toBeNull();
    expect(onParentKeyDown).not.toHaveBeenCalled();
    expect((input as HTMLInputElement).value).toBe('ali');
  });

  it('closes an open access select when Tab moves focus away from it', async () => {
    const user = userEvent.setup();
    render(<Harness />);

    await user.click(screen.getByRole('combobox', { name: 'Default chat access' }));
    expect(screen.getByRole('listbox', { name: 'Default chat access options' })).toBeTruthy();

    await user.keyboard('{Tab}');

    expect(screen.queryByRole('listbox', { name: 'Default chat access options' })).toBeNull();
  });

  it('closes a row actions menu when Tab moves focus away from it', async () => {
    const user = userEvent.setup();
    render(
      <Harness
        initialPolicy={{
          ...BASE_POLICY,
          users: [
            {
              principal_id: 'user-1',
              chat_access: 'read',
              workspace_access: null,
              mcp_access: null,
              display_name: 'Alice Admin',
              principal_detail: '@alice',
            },
          ],
        }}
      />,
    );

    await user.click(screen.getByRole('button', { name: 'More actions for Alice Admin' }));
    expect(screen.getByRole('menu')).toBeTruthy();

    await user.keyboard('{Tab}');

    expect(screen.queryByRole('menu')).toBeNull();
  });

  it('moves focus to the next remaining row when a row is removed', async () => {
    const user = userEvent.setup();
    render(
      <Harness
        initialPolicy={{
          ...BASE_POLICY,
          groups: [
            {
              principal_id: 'group-1',
              chat_access: 'read',
              workspace_access: 'read',
              display_name: 'Engineering',
              principal_detail: 'ldap',
            },
            {
              principal_id: 'group-2',
              chat_access: 'read',
              workspace_access: 'read',
              display_name: 'Orphaned Group',
              principal_detail: 'Internal',
            },
          ],
        }}
      />,
    );

    await user.click(screen.getByRole('button', { name: 'Remove Engineering' }));

    expect(screen.queryByText('Engineering')).toBeNull();
    expect(document.activeElement).toBe(
      screen.getByRole('button', { name: 'Remove Orphaned Group' }),
    );
  });

  it('closes browse candidates on Tab from inside the list and returns focus to the browse control', async () => {
    const user = userEvent.setup();
    render(<Harness />);

    await user.click(screen.getByRole('button', { name: /browse all/i }));
    await user.keyboard('{ArrowDown}');
    expect(screen.getByRole('listbox', { name: /add users and groups/i })).toBeTruthy();

    await user.keyboard('{Tab}');

    expect(screen.queryByRole('listbox', { name: /add users and groups/i })).toBeNull();
    expect(document.activeElement).toBe(screen.getByRole('button', { name: /browse all/i }));
  });

  it('closes browse candidates when Tab leaves the browse control', async () => {
    const user = userEvent.setup();
    render(<Harness />);

    await user.click(screen.getByRole('button', { name: /browse all/i }));
    expect(screen.getByRole('listbox', { name: /add users and groups/i })).toBeTruthy();

    await user.keyboard('{Tab}');

    expect(screen.queryByRole('listbox', { name: /add users and groups/i })).toBeNull();
  });

  it('links the search input to the highlighted candidate as a combobox', async () => {
    const user = userEvent.setup();
    render(<Harness />);

    const input = screen.getByRole('textbox', { name: /search or add users and groups/i });
    await user.type(input, 'e');
    const listbox = screen.getByRole('listbox', { name: /add users and groups/i });
    expect(listbox.getAttribute('data-tool-access-candidates')).not.toBeNull();

    const combobox = screen.getByRole('combobox', { name: /search or add users and groups/i });
    expect(combobox.getAttribute('aria-expanded')).toBe('true');
    expect(combobox.getAttribute('aria-controls')).toBe(listbox.id);
    const firstOption = within(listbox).getByRole('option', { name: 'Add Alice Admin' });
    expect(combobox.getAttribute('aria-activedescendant')).toBe(firstOption.id);

    await user.keyboard('{ArrowDown}');

    const engineeringOption = within(listbox).getByRole('option', { name: 'Add Engineering' });
    expect(combobox.getAttribute('aria-activedescendant')).toBe(engineeringOption.id);
    expect(engineeringOption.getAttribute('aria-selected')).toBe('true');
  });

  it('reopens results when the same search text is typed again after clearing', async () => {
    const user = userEvent.setup();
    render(<Harness />);

    const input = screen.getByRole('textbox', { name: /search or add users and groups/i });
    await user.type(input, 'ali');
    await user.keyboard('{Escape}');
    expect(screen.queryByRole('listbox', { name: /add users and groups/i })).toBeNull();

    await user.clear(input);
    await user.type(input, 'ali');

    expect(screen.getByRole('listbox', { name: /add users and groups/i })).toBeTruthy();
  });

  it('skips disabled admin candidates when moving through the browse list with arrow keys', async () => {
    const user = userEvent.setup();
    render(<Harness userOptions={USER_OPTIONS} />);

    await user.click(screen.getByRole('button', { name: /browse all/i }));
    await user.keyboard('{ArrowDown}{ArrowDown}');
    expect(document.activeElement).toBe(screen.getByRole('option', { name: 'Add bob' }));

    await user.keyboard('{ArrowDown}');

    expect(document.activeElement).toBe(screen.getByRole('option', { name: 'Add Engineering' }));
  });

  it('stores the group provider as structured principal detail when adding a group', async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    render(
      <ToolAccessEditor
        policy={BASE_POLICY}
        userOptions={STANDARD_USER_OPTIONS}
        groupOptions={GROUP_OPTIONS}
        onChange={onChange}
      />,
    );

    await user.click(screen.getByRole('button', { name: /browse all/i }));
    await user.click(screen.getByRole('option', { name: /engineering/i }));

    expect(onChange).toHaveBeenCalledWith(
      expect.objectContaining({
        groups: [
          expect.objectContaining({
            principal_id: 'group-1',
            principal_detail: 'ldap',
            chat_access: null,
            workspace_access: null,
            mcp_access: null,
          }),
        ],
      }),
    );
  });
});
