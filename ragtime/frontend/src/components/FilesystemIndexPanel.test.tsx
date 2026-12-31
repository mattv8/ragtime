import { act, cleanup, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { FilesystemIndexPanel } from './FilesystemIndexPanel';
import { deferred } from '@/testHelpers/deferred';
import type {
  AccessPolicyPreviewResponse,
  AccessPolicyPreviewSurfaceResult,
  AuthGroup,
  FilesystemIndexJob,
  FilesystemIndexStats,
  ToolConfig,
  ToolAccessPolicy,
  User,
} from '@/types';

const apiMock = vi.hoisted(() => ({
  listToolConfigs: vi.fn(),
  getFilesystemJobs: vi.fn(),
  getFilesystemStats: vi.fn(),
  getToolAccessPolicy: vi.fn(),
  updateToolAccessPolicy: vi.fn(),
  previewToolAccessPolicy: vi.fn(),
  listUsers: vi.fn(),
  listAuthGroups: vi.fn(),
  previewIndexAccessPolicy: vi.fn(),
  updateIndexAccessPolicy: vi.fn(),
}));

const contentProtectionMock = vi.hoisted(() => ({
  getConfig: vi.fn(),
  updateContentProtectionConfigSlice: vi.fn(),
}));

vi.mock('@/api', () => ({ api: apiMock }));

vi.mock('@/api/contentProtection', async () => ({
  ...(await vi.importActual<typeof import('@/api/contentProtection')>('@/api/contentProtection')),
  contentProtectionApi: { getConfig: contentProtectionMock.getConfig },
  updateContentProtectionConfigSlice: contentProtectionMock.updateContentProtectionConfigSlice,
}));

const TOOL_ID = 'tool-docs';
const TOOL_NAME = 'Docs Index';

function filesystemTool(overrides: Partial<ToolConfig> = {}): ToolConfig {
  return {
    id: TOOL_ID,
    name: TOOL_NAME,
    description: 'Handbook files',
    tool_type: 'filesystem_indexer',
    enabled: true,
    allow_write: false,
    access_summary: 'admins_only',
    connection_config: {
      base_path: '/mnt/docs',
      index_name: 'docs',
      vector_store_type: 'pgvector',
    },
    ...overrides,
  } as unknown as ToolConfig;
}

function accessPolicy(overrides: Partial<ToolAccessPolicy> = {}): ToolAccessPolicy {
  return {
    tool_id: TOOL_ID,
    default_chat_access: 'deny',
    default_workspace_access: 'deny',
    default_mcp_access: 'deny',
    users: [],
    groups: [],
    ...overrides,
  };
}

const USER = {
  id: 'user-1',
  username: 'alice',
  display_name: 'Alice Example',
  role: 'user',
} as unknown as User;

const surface = (
  overrides: Partial<AccessPolicyPreviewSurfaceResult> = {},
): AccessPolicyPreviewSurfaceResult => ({
  effective_level: 'read',
  source: 'default',
  default_level: 'deny',
  write_disabled_on_tool: false,
  winning_rules: [],
  overridden_rules: [],
  ...overrides,
});

const PREVIEW_RESPONSE: AccessPolicyPreviewResponse = {
  subject_kind: 'user',
  user_id: 'user-1',
  is_admin: false,
  supports_write: false,
  chat: surface(),
  workspace: surface({ effective_level: 'deny' }),
  mcp: surface({ effective_level: 'deny' }),
};

function activeIndexingJob(): FilesystemIndexJob {
  return {
    id: 'job-1',
    tool_config_id: TOOL_ID,
    status: 'indexing',
    index_name: 'docs',
    progress_percent: 10,
    total_files: 10,
    processed_files: 1,
    skipped_files: 0,
    total_chunks: 0,
    processed_chunks: 0,
    error_message: null,
    cancel_requested: false,
    files_scanned: 0,
    dirs_scanned: 0,
    current_directory: null,
    created_at: new Date(0).toISOString(),
  } as unknown as FilesystemIndexJob;
}

const EMPTY_STATS = {
  embedding_count: 0,
  file_count: 0,
  vector_store_type: 'pgvector',
} as unknown as FilesystemIndexStats;

function renderPanel(props: { allowUserAccessControl?: boolean } = {}) {
  return render(<FilesystemIndexPanel {...props} />);
}

function cardElement(container: HTMLElement) {
  const card = container.querySelector<HTMLElement>(`#filesystem-index-${TOOL_ID}`);
  if (!card) throw new Error('filesystem index card not found');
  return card;
}

async function openAccessDialog(user: ReturnType<typeof userEvent.setup>) {
  await user.click(await screen.findByRole('button', { name: `Access for ${TOOL_NAME}` }));
  return screen.findByRole('dialog', { name: `Index Access - ${TOOL_NAME}` });
}

describe('FilesystemIndexPanel access control', () => {
  beforeEach(() => {
    apiMock.listToolConfigs.mockResolvedValue([filesystemTool()]);
    apiMock.getFilesystemJobs.mockResolvedValue([]);
    apiMock.getFilesystemStats.mockResolvedValue(EMPTY_STATS);
    apiMock.getToolAccessPolicy.mockResolvedValue(accessPolicy());
    apiMock.updateToolAccessPolicy.mockImplementation(
      async (_toolId: string, policy: ToolAccessPolicy) => policy,
    );
    apiMock.previewToolAccessPolicy.mockResolvedValue(PREVIEW_RESPONSE);
    apiMock.listUsers.mockResolvedValue([USER]);
    apiMock.listAuthGroups.mockResolvedValue([] as AuthGroup[]);
    contentProtectionMock.getConfig.mockResolvedValue({
      enabled: false,
      requirements: [],
      coverage_mode: 'all_supported_traffic',
    });
  });

  afterEach(() => {
    cleanup();
    vi.clearAllMocks();
  });

  describe('card hooks and entry points', () => {
    it('gives each filesystem card a stable id and data hook', async () => {
      const { container } = renderPanel();

      await screen.findByText(TOOL_NAME);
      const card = cardElement(container);

      expect(card.getAttribute('data-index-kind')).toBe('filesystem');
    });

    it('shows the neutral access summary pill with the saved summary', async () => {
      apiMock.listToolConfigs.mockResolvedValue([filesystemTool({ access_summary: 'everyone' })]);
      const { container } = renderPanel();

      await screen.findByText(TOOL_NAME);

      expect(within(cardElement(container)).getByText('Access: Everyone')).toBeTruthy();
    });

    it('defaults the access pill to admins only when no summary is provided', async () => {
      apiMock.listToolConfigs.mockResolvedValue([filesystemTool({ access_summary: undefined })]);
      const { container } = renderPanel();

      await screen.findByText(TOOL_NAME);

      expect(within(cardElement(container)).getByText('Access: Admins only')).toBeTruthy();
    });

    it('renders an Access button placed after Edit and before Download or Re-Index', async () => {
      apiMock.getFilesystemStats.mockResolvedValue({
        ...EMPTY_STATS,
        embedding_count: 3,
        file_count: 1,
        vector_store_type: 'faiss',
      } as unknown as FilesystemIndexStats);
      renderPanel();

      await screen.findByText(TOOL_NAME);
      await screen.findByRole('button', { name: /download/i });
      const buttons = screen
        .getAllByRole('button')
        .map((button) => button.textContent?.trim() ?? '');
      const accessIndex = buttons.indexOf('Access');

      expect(accessIndex).toBeGreaterThan(-1);
      expect(buttons[accessIndex - 1]).toBe('Edit');
      expect(buttons[accessIndex + 1]).toBe('Download');
    });

    it('keeps the Access button enabled while the index is actively indexing', async () => {
      apiMock.getFilesystemJobs.mockResolvedValue([activeIndexingJob()]);
      renderPanel();

      const access = await screen.findByRole('button', { name: `Access for ${TOOL_NAME}` });

      expect((access as HTMLButtonElement).disabled).toBe(false);
    });

    it('hides the access pill and Access button when user access control is disabled', async () => {
      const { container } = renderPanel({ allowUserAccessControl: false });

      await screen.findByText(TOOL_NAME);

      expect(screen.queryByRole('button', { name: `Access for ${TOOL_NAME}` })).toBeNull();
      expect(within(cardElement(container)).queryByText(/^Access:/)).toBeNull();
    });
  });

  describe('access dialog', () => {
    it('loads the tool access policy, users, and groups for the tool', async () => {
      const user = userEvent.setup();
      renderPanel();

      await openAccessDialog(user);

      expect(apiMock.getToolAccessPolicy).toHaveBeenCalledWith(TOOL_ID);
      expect(apiMock.listUsers).toHaveBeenCalled();
      expect(apiMock.listAuthGroups).toHaveBeenCalled();
    });

    it('uses read-only capability: no Read+Write option and legacy read_write clamped', async () => {
      const user = userEvent.setup();
      apiMock.getToolAccessPolicy.mockResolvedValue(
        accessPolicy({ default_chat_access: 'read_write' }),
      );
      renderPanel();

      const dialog = await openAccessDialog(user);
      await user.click(within(dialog).getByRole('combobox', { name: 'Default chat access' }));
      const listbox = screen.getByRole('listbox', { name: 'Default chat access options' });

      expect(within(listbox).queryByRole('option', { name: /Read\+Write/ })).toBeNull();
      expect(within(listbox).getByRole('option', { name: /Read/ })).toBeTruthy();
    });

    it('runs Check access through the tool preview endpoint', async () => {
      const user = userEvent.setup();
      renderPanel();

      const dialog = await openAccessDialog(user);
      await user.click(within(dialog).getByRole('tab', { name: 'Check access' }));
      await user.selectOptions(
        within(dialog).getByLabelText('Person or credential'),
        'user:user-1',
      );

      await waitFor(() =>
        expect(apiMock.previewToolAccessPolicy).toHaveBeenCalledWith(
          TOOL_ID,
          expect.objectContaining({ subject_kind: 'user', user_id: 'user-1' }),
        ),
      );
      expect(apiMock.previewIndexAccessPolicy).not.toHaveBeenCalled();
    });

    it('saves through the tool policy endpoint and updates the card summary pill', async () => {
      const user = userEvent.setup();
      const { container } = renderPanel();
      apiMock.updateToolAccessPolicy.mockResolvedValue(
        accessPolicy({ default_chat_access: 'read' }),
      );

      const dialog = await openAccessDialog(user);
      await user.click(within(dialog).getByRole('button', { name: 'Save Access' }));

      await waitFor(() =>
        expect(apiMock.updateToolAccessPolicy).toHaveBeenCalledWith(
          TOOL_ID,
          expect.objectContaining({ default_chat_access: 'deny', users: [], groups: [] }),
        ),
      );
      await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull());
      expect(within(cardElement(container)).getByText('Access: Custom')).toBeTruthy();
    });

    it('keeps the dialog open with inline Retry when the policy fails to load', async () => {
      const user = userEvent.setup();
      apiMock.getToolAccessPolicy
        .mockRejectedValueOnce(new Error('Policy load failed'))
        .mockResolvedValueOnce(accessPolicy());
      renderPanel();

      const dialog = await openAccessDialog(user);
      const alert = await within(dialog).findByRole('alert');

      expect(alert.textContent).toContain('Policy load failed');

      await user.click(within(dialog).getByRole('button', { name: 'Retry' }));

      await waitFor(() => expect(apiMock.getToolAccessPolicy).toHaveBeenCalledTimes(2));
      await within(dialog).findByRole('button', { name: 'Save Access' });
    });

    it('keeps the draft open with a save error and leaves the card summary unchanged', async () => {
      const user = userEvent.setup();
      const { container } = renderPanel();
      apiMock.updateToolAccessPolicy.mockRejectedValue(new Error('Save failed'));

      const dialog = await openAccessDialog(user);
      await user.click(within(dialog).getByRole('button', { name: 'Save Access' }));

      const alert = await within(dialog).findByRole('alert');
      expect(alert.textContent).toContain('Save failed');
      expect(screen.getByRole('dialog', { name: `Index Access - ${TOOL_NAME}` })).toBeTruthy();
      expect(within(cardElement(container)).getByText('Access: Admins only')).toBeTruthy();
    });

    it('ignores a stale policy response from a previously closed index', async () => {
      const user = userEvent.setup();
      const ARCHIVE_ID = 'tool-archive';
      const ARCHIVE_NAME = 'Archive Index';
      apiMock.listToolConfigs.mockResolvedValue([
        filesystemTool(),
        filesystemTool({ id: ARCHIVE_ID, name: ARCHIVE_NAME }),
      ]);
      const stalePolicy = deferred<ToolAccessPolicy>();
      apiMock.getToolAccessPolicy
        .mockImplementationOnce(() => stalePolicy.promise)
        .mockResolvedValueOnce(accessPolicy({ tool_id: ARCHIVE_ID, default_chat_access: 'read' }));
      renderPanel();

      await user.click(await screen.findByRole('button', { name: `Access for ${TOOL_NAME}` }));
      const docsDialog = await screen.findByRole('dialog', { name: `Index Access - ${TOOL_NAME}` });
      await user.click(within(docsDialog).getByRole('button', { name: 'Close' }));
      await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull());

      await user.click(screen.getByRole('button', { name: `Access for ${ARCHIVE_NAME}` }));
      const archiveDialog = await screen.findByRole('dialog', {
        name: `Index Access - ${ARCHIVE_NAME}`,
      });
      await waitFor(() => expect(apiMock.getToolAccessPolicy).toHaveBeenCalledTimes(2));

      await act(async () => {
        stalePolicy.resolve(accessPolicy({ default_chat_access: 'deny' }));
      });

      await user.click(within(archiveDialog).getByRole('button', { name: 'Save Access' }));

      await waitFor(() =>
        expect(apiMock.updateToolAccessPolicy).toHaveBeenCalledWith(
          ARCHIVE_ID,
          expect.objectContaining({ default_chat_access: 'read' }),
        ),
      );
      expect(apiMock.updateToolAccessPolicy).not.toHaveBeenCalledWith(TOOL_ID, expect.anything());
    });
  });
});
