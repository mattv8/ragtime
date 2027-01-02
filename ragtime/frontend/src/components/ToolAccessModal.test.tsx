import { cleanup, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { ComponentProps } from 'react';

import { ToolAccessModal } from './ToolAccessModal';
import type { ToolAccessPolicy, ToolAccessUserOption } from './ToolAccessEditor';
import type { ContentProtectionConfig } from '@/api/contentProtection';
import type { AccessPolicyPreviewResponse, AccessPolicyPreviewSurfaceResult } from '@/types';

const contentProtectionMock = vi.hoisted(() => ({
  getConfig: vi.fn(),
  updateContentProtectionConfigSlice: vi.fn(),
}));

vi.mock('@/api/contentProtection', async () => ({
  ...(await vi.importActual<typeof import('@/api/contentProtection')>('@/api/contentProtection')),
  contentProtectionApi: { getConfig: contentProtectionMock.getConfig },
  updateContentProtectionConfigSlice: contentProtectionMock.updateContentProtectionConfigSlice,
}));

const POLICY: ToolAccessPolicy = {
  tool_id: 'tool-1',
  default_chat_access: 'read',
  default_workspace_access: 'deny',
  users: [],
  groups: [],
};

const USER: ToolAccessUserOption = {
  id: 'user-1',
  username: 'alice',
  display_name: 'Alice Example',
  is_admin: false,
};

const surfaceResult = (
  overrides: Partial<AccessPolicyPreviewSurfaceResult> = {},
): AccessPolicyPreviewSurfaceResult => ({
  effective_level: 'deny',
  source: 'default',
  default_level: 'read',
  write_disabled_on_tool: false,
  winning_rules: [],
  overridden_rules: [],
  ...overrides,
});

const PREVIEW_RESPONSE: AccessPolicyPreviewResponse = {
  subject_kind: 'user',
  user_id: 'user-1',
  is_admin: false,
  supports_write: true,
  chat: surfaceResult({
    effective_level: 'deny',
    source: 'explicit_deny',
    winning_rules: [
      {
        principal_kind: 'user',
        principal_id: 'user-1',
        display_name: 'Alice Example',
        provider: null,
        level: 'deny',
      },
    ],
    overridden_rules: [
      {
        principal_kind: 'group',
        principal_id: 'group-1',
        display_name: 'Staff',
        provider: 'ldap',
        level: 'read',
      },
    ],
  }),
  workspace: surfaceResult({ effective_level: 'read', source: 'default', default_level: 'read' }),
  mcp: surfaceResult({ effective_level: 'deny', source: 'default', default_level: 'deny' }),
};

const enabledConfig = (): ContentProtectionConfig => ({
  revision: 1,
  enabled: true,
  schema_version: 2,
  share_with_assistant: false,
  classifier: {
    backend: 'jev',
    jev: { transport: 'auto', model: 'jev-latest' },
    llm_model: null,
  },
  strictness: 'strict',
  categories: [],
  access_levels: [],
  group_access_levels: [],
  default_access_level_id: 'standard',
  coverage_mode: 'selected_scopes' as const,
  requirements: [],
  user_overrides: [],
});

function modalProps(
  overrides: Partial<ComponentProps<typeof ToolAccessModal>> = {},
): ComponentProps<typeof ToolAccessModal> {
  return {
    open: true,
    toolName: 'Example Tool',
    policy: POLICY,
    userOptions: [],
    groupOptions: [],
    onChange: () => undefined,
    onSave: () => undefined,
    onClose: () => undefined,
    ...overrides,
  };
}

beforeEach(() => {
  contentProtectionMock.getConfig.mockResolvedValue(null);
});

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe('ToolAccessModal', () => {
  it('renders a lucide close icon with no ascii text and still closes on click', async () => {
    contentProtectionMock.getConfig.mockResolvedValue(null);
    const user = userEvent.setup();
    const onClose = vi.fn();

    render(
      <ToolAccessModal
        open
        toolName="Example Tool"
        policy={POLICY}
        userOptions={[]}
        groupOptions={[]}
        onChange={() => undefined}
        onSave={() => undefined}
        onClose={onClose}
      />,
    );

    const closeButton = screen.getByRole('button', { name: 'Close' });

    expect(closeButton.querySelector('svg.lucide-x')).toBeTruthy();
    expect(closeButton.textContent?.trim()).toBe('');

    await user.click(closeButton);

    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it('saves the tool content protection requirement immediately', async () => {
    const user = userEvent.setup();
    const config: ContentProtectionConfig = {
      revision: 1,
      enabled: true,
      schema_version: 2,
      share_with_assistant: false,
      classifier: {
        backend: 'jev',
        jev: { transport: 'auto', model: 'jev-latest' },
        llm_model: null,
      },
      strictness: 'strict',
      categories: [],
      access_levels: [],
      group_access_levels: [],
      default_access_level_id: 'standard',
      coverage_mode: 'selected_scopes' as const,

      requirements: [],
      user_overrides: [],
    };
    contentProtectionMock.getConfig.mockResolvedValue(config);
    contentProtectionMock.updateContentProtectionConfigSlice.mockImplementation(
      async (mutate: (value: ContentProtectionConfig) => ContentProtectionConfig) => mutate(config),
    );
    const onContentProtectionModeChange = vi.fn();

    render(
      <ToolAccessModal
        open
        toolName="Example Tool"
        policy={POLICY}
        userOptions={[]}
        groupOptions={[]}
        onChange={() => undefined}
        onSave={() => undefined}
        onContentProtectionModeChange={onContentProtectionModeChange}
        onClose={() => undefined}
      />,
    );

    await user.selectOptions(await screen.findByLabelText('Content protection'), 'require');

    expect(contentProtectionMock.updateContentProtectionConfigSlice).toHaveBeenCalledOnce();
    expect(
      contentProtectionMock.updateContentProtectionConfigSlice.mock.calls[0][0](config)
        .requirements,
    ).toEqual([{ scope_kind: 'tool', scope_key: 'tool-1', mode: 'require' }]);
    expect(onContentProtectionModeChange).toHaveBeenCalledWith('tool-1', 'require');
  });

  it('hides content protection controls when protection is disabled', async () => {
    contentProtectionMock.getConfig.mockResolvedValue({
      revision: 1,
      enabled: false,
      schema_version: 2,
      share_with_assistant: false,
      classifier: {
        backend: 'jev',
        jev: { transport: 'auto', model: 'jev-latest' },
        llm_model: null,
      },
      strictness: 'strict',
      categories: [],
      access_levels: [],
      group_access_levels: [],
      default_access_level_id: 'standard',
      coverage_mode: 'all_supported_traffic',

      requirements: [],
      user_overrides: [],
    });

    render(
      <ToolAccessModal
        open
        toolName="Example Tool"
        policy={POLICY}
        userOptions={[]}
        groupOptions={[]}
        onChange={() => undefined}
        onSave={() => undefined}
        onClose={() => undefined}
      />,
    );

    await screen.findByText('Tool Access - Example Tool');
    expect(screen.queryByLabelText('Content protection')).toBeNull();
    expect(contentProtectionMock.updateContentProtectionConfigSlice).not.toHaveBeenCalled();
  });

  it('mounts an Access rules tab and a Check access tab inside a tool access dialog', async () => {
    render(<ToolAccessModal {...modalProps()} />);

    expect(await screen.findByRole('dialog', { name: 'Tool Access - Example Tool' })).toBeTruthy();
    expect(screen.getByRole('tablist', { name: 'Access configuration tabs' })).toBeTruthy();
    expect(screen.getByRole('tab', { name: 'Access rules' })).toBeTruthy();
    expect(screen.getByRole('tab', { name: 'Check access' })).toBeTruthy();
  });

  it('renders nothing while closed', () => {
    render(<ToolAccessModal {...modalProps({ open: false })} />);

    expect(screen.queryByRole('dialog')).toBeNull();
    expect(contentProtectionMock.getConfig).not.toHaveBeenCalled();
  });

  it('uses the index heading and skips content protection for index resources', async () => {
    contentProtectionMock.getConfig.mockResolvedValue(enabledConfig());

    render(<ToolAccessModal {...modalProps({ resourceKind: 'index', toolName: 'Handbook' })} />);

    expect(await screen.findByText('Index Access - Handbook')).toBeTruthy();
    expect(contentProtectionMock.getConfig).not.toHaveBeenCalled();
    expect(screen.queryByLabelText('Content protection')).toBeNull();
  });

  it('omits Read+Write from default options for index resources', async () => {
    const user = userEvent.setup();

    render(<ToolAccessModal {...modalProps({ resourceKind: 'index', toolName: 'Handbook' })} />);

    await user.click(await screen.findByRole('combobox', { name: 'Default chat access' }));
    const listbox = screen.getByRole('listbox', { name: 'Default chat access options' });

    expect(within(listbox).getByRole('option', { name: /Read/ })).toBeTruthy();
    expect(within(listbox).queryByRole('option', { name: /Read\+Write/ })).toBeNull();
  });

  it('shows an inline load error with Retry instead of the editor', async () => {
    const user = userEvent.setup();
    const onRetryLoad = vi.fn();
    const onClose = vi.fn();

    render(
      <ToolAccessModal
        {...modalProps({
          loadError: 'Could not load access.',
          onRetryLoad,
          onClose,
        })}
      />,
    );

    expect((await screen.findByRole('alert')).textContent).toContain('Could not load access.');
    expect(screen.queryByRole('tablist')).toBeNull();
    expect(onClose).not.toHaveBeenCalled();

    await user.click(screen.getByRole('button', { name: 'Retry' }));

    expect(onRetryLoad).toHaveBeenCalledOnce();
    expect(onClose).not.toHaveBeenCalled();
  });

  it('checks access for a selected person and explains the winning rule', async () => {
    const user = userEvent.setup();
    const onPreview = vi.fn().mockResolvedValue(PREVIEW_RESPONSE);

    render(
      <ToolAccessModal
        {...modalProps({
          userOptions: [USER],
          onPreview,
        })}
      />,
    );

    await user.click(await screen.findByRole('tab', { name: 'Check access' }));

    expect(
      screen.getByText('Choose a person to see their access and the rule behind it.'),
    ).toBeTruthy();
    expect(screen.getByText('Includes your unsaved changes.')).toBeTruthy();

    const subject = screen.getByLabelText('Person or credential');
    expect(
      within(subject).getByRole('option', { name: 'Shared MCP credential (no user)' }),
    ).toBeTruthy();
    expect(within(subject).getByRole('option', { name: 'Alice Example (@alice)' })).toBeTruthy();

    await user.selectOptions(subject, 'user:user-1');

    expect(await screen.findByText('Denied by Alice Example (user)')).toBeTruthy();
    expect(screen.getByText('Overrides: Staff (group, LDAP)')).toBeTruthy();
    expect(screen.getByText('No matching rule. Default is Read.')).toBeTruthy();
    expect(onPreview).toHaveBeenCalledWith(
      expect.objectContaining({ subject_kind: 'user', user_id: 'user-1' }),
    );
  });

  it('previews the shared credential without a user id', async () => {
    const user = userEvent.setup();
    const onPreview = vi.fn().mockResolvedValue({
      ...PREVIEW_RESPONSE,
      subject_kind: 'shared_credential',
      user_id: null,
      mcp: surfaceResult({
        effective_level: 'read',
        source: 'shared_credential_default',
        default_level: 'read',
      }),
    });

    render(<ToolAccessModal {...modalProps({ onPreview })} />);

    await user.click(await screen.findByRole('tab', { name: 'Check access' }));
    await user.selectOptions(screen.getByLabelText('Person or credential'), 'shared_credential');

    expect(await screen.findByText(/Shared MCP credential has no user/)).toBeTruthy();
    expect(onPreview).toHaveBeenCalledWith(
      expect.objectContaining({ subject_kind: 'shared_credential', user_id: null }),
    );
  });

  it('shows an inline error with Retry when the preview fails and never guesses a result', async () => {
    const user = userEvent.setup();
    const onPreview = vi
      .fn()
      .mockRejectedValueOnce(new Error('offline'))
      .mockResolvedValueOnce(PREVIEW_RESPONSE);

    render(<ToolAccessModal {...modalProps({ userOptions: [USER], onPreview })} />);

    await user.click(await screen.findByRole('tab', { name: 'Check access' }));
    await user.selectOptions(screen.getByLabelText('Person or credential'), 'user:user-1');

    expect(await screen.findByRole('alert')).toBeTruthy();
    expect(screen.queryByText('Denied by Alice Example (user)')).toBeNull();

    await user.click(screen.getByRole('button', { name: 'Retry' }));

    expect(await screen.findByText('Denied by Alice Example (user)')).toBeTruthy();
    expect(onPreview).toHaveBeenCalledTimes(2);
  });

  it('counts entries without a rule in the footer note', async () => {
    render(
      <ToolAccessModal
        {...modalProps({
          policy: {
            ...POLICY,
            users: [
              {
                principal_id: 'user-2',
                display_name: 'Bob',
                chat_access: null,
                workspace_access: null,
                mcp_access: null,
                orphaned: false,
              },
            ],
          },
        })}
      />,
    );

    expect(await screen.findByText("1 entry has no rule and won't be saved.")).toBeTruthy();
  });

  it('saves only entries with a rule, defaults MCP to deny, and reports failures inline', async () => {
    const user = userEvent.setup();
    const onSave = vi.fn().mockRejectedValue(new Error('Save failed'));
    const keptEntry = {
      principal_id: 'user-1',
      display_name: 'Alice',
      chat_access: 'read' as const,
      workspace_access: null,
      mcp_access: null,
      orphaned: false,
    };

    render(
      <ToolAccessModal
        {...modalProps({
          policy: {
            ...POLICY,
            users: [
              keptEntry,
              {
                principal_id: 'user-2',
                display_name: 'Bob',
                chat_access: null,
                workspace_access: null,
                mcp_access: null,
                orphaned: false,
              },
            ],
          },
          onSave,
        })}
      />,
    );

    await user.click(await screen.findByRole('button', { name: 'Save Access' }));

    expect(onSave).toHaveBeenCalledWith(
      expect.objectContaining({ default_mcp_access: 'deny', users: [keptEntry] }),
    );
    expect((await screen.findByRole('alert')).textContent).toContain('Save failed');
    expect(screen.getByRole('dialog')).toBeTruthy();
  });

  it('asks before discarding unsaved changes and keeps editing on request', async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    const props = modalProps({ onClose });

    const { rerender } = render(<ToolAccessModal {...props} />);
    await screen.findByRole('dialog');

    rerender(<ToolAccessModal {...props} policy={{ ...POLICY, default_chat_access: 'deny' }} />);

    await user.click(screen.getByRole('button', { name: 'Close' }));

    expect(screen.getByText('Discard access changes?')).toBeTruthy();
    expect(onClose).not.toHaveBeenCalled();

    await user.click(screen.getByRole('button', { name: 'Keep editing' }));

    expect(screen.queryByText('Discard access changes?')).toBeNull();
    expect(onClose).not.toHaveBeenCalled();

    await user.click(screen.getByRole('button', { name: 'Close' }));
    await user.click(screen.getByRole('button', { name: 'Discard changes' }));

    expect(onClose).toHaveBeenCalledOnce();
  });

  it('returns focus to the close control when the discard prompt is kept or dismissed', async () => {
    const user = userEvent.setup();
    const props = modalProps({ onClose: vi.fn() });

    const { rerender } = render(<ToolAccessModal {...props} />);
    await screen.findByRole('dialog');
    rerender(<ToolAccessModal {...props} policy={{ ...POLICY, default_chat_access: 'deny' }} />);
    const closeButton = screen.getByRole('button', { name: 'Close' });

    await user.click(closeButton);
    await user.click(screen.getByRole('button', { name: 'Keep editing' }));
    await waitFor(() => expect(document.activeElement).toBe(closeButton));

    await user.click(closeButton);
    expect(screen.getByText('Discard access changes?')).toBeTruthy();
    await user.keyboard('{Escape}');
    await waitFor(() => expect(document.activeElement).toBe(closeButton));
  });

  it('closes immediately on Escape when nothing has changed', async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();

    render(<ToolAccessModal {...modalProps({ onClose })} />);
    await screen.findByRole('dialog');

    await user.keyboard('{Escape}');

    expect(onClose).toHaveBeenCalledOnce();
  });

  it('clears the previous person result as soon as another person is selected', async () => {
    const user = userEvent.setup();
    const bob: ToolAccessUserOption = {
      id: 'user-2',
      username: 'bob',
      display_name: 'Bob Example',
      is_admin: false,
    };
    const onPreview = vi
      .fn()
      .mockResolvedValueOnce(PREVIEW_RESPONSE)
      .mockReturnValueOnce(new Promise<AccessPolicyPreviewResponse>(() => undefined));

    render(<ToolAccessModal {...modalProps({ userOptions: [USER, bob], onPreview })} />);

    await user.click(await screen.findByRole('tab', { name: 'Check access' }));
    const subject = screen.getByLabelText('Person or credential');
    await user.selectOptions(subject, 'user:user-1');
    expect(await screen.findByText('Denied by Alice Example (user)')).toBeTruthy();

    await user.selectOptions(subject, 'user:user-2');

    expect(screen.queryByText('Denied by Alice Example (user)')).toBeNull();
    expect(screen.getByRole('status').textContent).toBeTruthy();
  });

  it('moves focus to the person selector when Check access is chosen from the rules', async () => {
    const user = userEvent.setup();
    render(
      <ToolAccessModal
        {...modalProps({
          userOptions: [USER],
          policy: {
            ...POLICY,
            users: [
              {
                principal_id: 'user-1',
                display_name: 'Alice Example',
                chat_access: 'read',
                workspace_access: null,
                mcp_access: null,
                orphaned: false,
              },
            ],
          },
        })}
      />,
    );

    await user.click(await screen.findByRole('button', { name: 'More actions for Alice Example' }));
    await user.click(screen.getByRole('menuitem', { name: 'Check access' }));

    const subject = await screen.findByLabelText('Person or credential');
    await waitFor(() => expect(document.activeElement).toBe(subject));
  });

  it('dismisses the discard prompt on Escape without closing the modal', async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    const props = modalProps({ onClose });

    const { rerender } = render(<ToolAccessModal {...props} />);
    await screen.findByRole('dialog');
    rerender(<ToolAccessModal {...props} policy={{ ...POLICY, default_chat_access: 'deny' }} />);
    await user.click(screen.getByRole('button', { name: 'Close' }));
    expect(screen.getByText('Discard access changes?')).toBeTruthy();

    await user.keyboard('{Escape}');

    expect(screen.queryByText('Discard access changes?')).toBeNull();
    expect(screen.getByRole('dialog')).toBeTruthy();
    expect(onClose).not.toHaveBeenCalled();
  });

  it('keeps the modal open and its dismiss controls disabled while saving', async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();

    render(<ToolAccessModal {...modalProps({ onClose, saving: true })} />);
    await screen.findByRole('dialog');

    expect((screen.getByRole('button', { name: 'Close' }) as HTMLButtonElement).disabled).toBe(
      true,
    );
    expect((screen.getByRole('button', { name: 'Cancel' }) as HTMLButtonElement).disabled).toBe(
      true,
    );

    await user.keyboard('{Escape}');

    expect(onClose).not.toHaveBeenCalled();
    expect(screen.getByRole('dialog')).toBeTruthy();
  });
});
