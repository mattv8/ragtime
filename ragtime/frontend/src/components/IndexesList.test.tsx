import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { IndexesList } from './IndexesList';
import type { ImportFaissIndexResponse, IndexInfo, IndexJob, ToolAccessPolicy } from '@/types';
import { deferred } from '@/testHelpers/deferred';

const apiMock = vi.hoisted(() => ({
  getSettings: vi.fn(),
  getHealth: vi.fn(),
  checkRepoVisibility: vi.fn(),
  fetchBranches: vi.fn(),
  reindexFromGit: vi.fn(),
  getIndexAccessPolicy: vi.fn(),
  updateIndexAccessPolicy: vi.fn(),
  previewIndexAccessPolicy: vi.fn(),
  listUsers: vi.fn(),
  listAuthGroups: vi.fn(),
}));

const gitWizardPropsMock = vi.hoisted(() => ({
  current: null as null | Record<string, unknown>,
}));
const uploadFormPropsMock = vi.hoisted(() => ({
  current: null as null | Record<string, unknown>,
}));
const importFaissPropsMock = vi.hoisted(() => ({
  current: null as null | Record<string, unknown>,
}));

vi.mock('@/api', () => ({ api: apiMock }));

vi.mock('./GitIndexWizard', () => ({
  GitIndexWizard: (props: Record<string, unknown>) => {
    gitWizardPropsMock.current = props;
    return (
      <button type="button" onClick={() => (props.onJobCreated as (() => void) | undefined)?.()}>
        trigger git job
      </button>
    );
  },
}));

vi.mock('./UploadForm', () => ({
  UploadForm: (props: Record<string, unknown>) => {
    uploadFormPropsMock.current = props;
    return (
      <button type="button" onClick={() => (props.onJobCreated as (() => void) | undefined)?.()}>
        trigger upload job
      </button>
    );
  },
}));

vi.mock('./ImportFaissForm', () => ({
  ImportFaissForm: (props: Record<string, unknown>) => {
    importFaissPropsMock.current = props;
    return (
      <>
        <button
          type="button"
          onClick={() =>
            (props.onImported as ((result: ImportFaissIndexResponse) => void) | undefined)?.({
              loaded: false,
            } as ImportFaissIndexResponse)
          }
        >
          trigger partial import
        </button>
        <button
          type="button"
          onClick={() =>
            (props.onImported as ((result: ImportFaissIndexResponse) => void) | undefined)?.({
              loaded: true,
            } as ImportFaissIndexResponse)
          }
        >
          trigger loaded import
        </button>
      </>
    );
  },
}));

vi.mock('./IndexCard', () => ({
  IndexCard: (props: Record<string, unknown>) => (
    <div
      data-testid={`index-card-${String(props.title)}`}
      id={props.id as string | undefined}
      {...(props.dataAttributes as Record<string, string> | undefined)}
    >
      <div>{String(props.title)}</div>
      <input
        type="checkbox"
        aria-label={`${String(props.title)} toggle`}
        checked={Boolean(props.enabled)}
        disabled={Boolean(props.toggleDisabled)}
        readOnly
      />
      <div>
        {(props.onEditTitle as (() => void) | undefined) ? 'title editable' : 'title locked'}
      </div>
      <div>
        {(props.onEditDescription as (() => void) | undefined)
          ? 'description editable'
          : 'description locked'}
      </div>
      <div>{props.actions as React.ReactNode}</div>
      <div>{props.metaPills as React.ReactNode}</div>
    </div>
  ),
}));

vi.mock('./DeleteConfirmButton', () => ({
  DeleteConfirmButton: ({ title }: Record<string, unknown>) => <button>{String(title)}</button>,
}));

vi.mock('./AnimatedCreateButton', () => ({
  AnimatedCreateButton: ({ isExpanded, onClick, label }: Record<string, unknown>) => (
    <button type="button" onClick={onClick as () => void}>
      {String(label)} {isExpanded ? 'close' : 'open'}
    </button>
  ),
}));

vi.mock('./IndexingPill', () => ({
  IndexingPill: ({ activeJob }: Record<string, unknown>) =>
    activeJob ? <span>{`IndexingPill:${String((activeJob as IndexJob).phase)}`}</span> : null,
}));

function makeIndex(overrides: Partial<IndexInfo> = {}): IndexInfo {
  return {
    name: 'repo',
    display_name: 'Repo',
    path: '/tmp/repo',
    size_mb: 12,
    document_count: 4,
    chunk_count: 9,
    description: 'Indexed repository',
    enabled: true,
    search_weight: 1,
    source_type: 'git',
    source: 'https://github.com/example/repo.git',
    git_branch: 'main',
    has_stored_token: false,
    config_snapshot: null,
    created_at: '2026-07-15T00:00:00Z',
    last_modified: '2026-07-15T00:00:00Z',
    git_repo_size_mb: null,
    has_git_history: false,
    ...overrides,
  };
}

function makeJob(overrides: Partial<IndexJob> = {}): IndexJob {
  return {
    id: 'job-1',
    name: 'repo',
    status: 'processing',
    phase: 'chunking',
    progress_percent: 40,
    total_files: 10,
    processed_files: 10,
    total_chunks: 24,
    processed_chunks: 3,
    error_message: null,
    created_at: '2026-07-15T00:00:00Z',
    started_at: '2026-07-15T00:00:05Z',
    completed_at: null,
    ...overrides,
  };
}

function makeAccessPolicy(overrides: Partial<ToolAccessPolicy> = {}): ToolAccessPolicy {
  return {
    tool_id: 'repo',
    default_chat_access: 'deny',
    default_workspace_access: 'deny',
    default_mcp_access: 'deny',
    users: [],
    groups: [],
    ...overrides,
  };
}

beforeEach(() => {
  apiMock.getSettings.mockResolvedValue({
    settings: {
      archive_max_total_size_bytes: null,
      archive_max_file_count: null,
    },
  });
  apiMock.getHealth.mockResolvedValue({ index_details: [] });
  apiMock.checkRepoVisibility.mockResolvedValue({
    visibility: 'public',
    has_stored_token: false,
    needs_token: false,
    message: '',
  });
  apiMock.fetchBranches.mockResolvedValue({ branches: ['main'], error: null, needs_token: false });
  apiMock.reindexFromGit.mockResolvedValue(makeJob());
  apiMock.getIndexAccessPolicy.mockResolvedValue(makeAccessPolicy());
  apiMock.updateIndexAccessPolicy.mockImplementation(
    async (_name: string, policy: ToolAccessPolicy) => policy,
  );
  apiMock.previewIndexAccessPolicy.mockResolvedValue({ surfaces: [] });
  apiMock.listUsers.mockResolvedValue([]);
  apiMock.listAuthGroups.mockResolvedValue([]);
});

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
  gitWizardPropsMock.current = null;
  uploadFormPropsMock.current = null;
  importFaissPropsMock.current = null;
});

describe('IndexesList create wizard handlers', () => {
  it('keeps the git wizard open for git jobs and closes for upload jobs', async () => {
    const user = userEvent.setup();
    const onJobCreated = vi.fn();

    render(
      <IndexesList
        indexes={[]}
        jobs={[]}
        loading={false}
        error={null}
        onDelete={vi.fn()}
        onJobCreated={onJobCreated}
      />,
    );

    await user.click(screen.getByRole('button', { name: /Add Document Index open/i }));
    await user.click(screen.getByRole('button', { name: 'trigger git job' }));

    expect(onJobCreated).toHaveBeenCalledTimes(1);
    expect(screen.getByRole('button', { name: 'trigger git job' })).not.toBeNull();

    await user.click(screen.getByRole('button', { name: 'Upload Archive' }));
    await user.click(screen.getByRole('button', { name: 'trigger upload job' }));

    expect(onJobCreated).toHaveBeenCalledTimes(2);
    expect(screen.queryByRole('button', { name: 'trigger upload job' })).toBeNull();

    await user.click(screen.getByRole('button', { name: /Add Document Index open/i }));
    await user.click(screen.getByRole('button', { name: 'Import FAISS' }));
    await user.click(screen.getByRole('button', { name: 'trigger loaded import' }));

    expect(onJobCreated).toHaveBeenCalledTimes(3);
    expect(screen.queryByRole('button', { name: 'trigger loaded import' })).toBeNull();
  });

  it('keeps the import form open after a saved but unloaded import while refreshing the list', async () => {
    const user = userEvent.setup();
    const onJobCreated = vi.fn();

    render(
      <IndexesList
        indexes={[]}
        jobs={[]}
        loading={false}
        error={null}
        onDelete={vi.fn()}
        onJobCreated={onJobCreated}
      />,
    );

    await user.click(screen.getByRole('button', { name: /Add Document Index open/i }));
    await user.click(screen.getByRole('button', { name: 'Import FAISS' }));
    await user.click(screen.getByRole('button', { name: 'trigger partial import' }));

    expect(onJobCreated).toHaveBeenCalledTimes(1);
    expect(screen.getByRole('button', { name: 'trigger partial import' })).toBeTruthy();
  });
});

describe('IndexesList active and terminal git card controls', () => {
  it('locks active git cards to edit-only controls while indexing', async () => {
    const user = userEvent.setup();

    render(
      <IndexesList
        indexes={[makeIndex()]}
        jobs={[makeJob()]}
        loading={false}
        error={null}
        onDelete={vi.fn()}
        aggregateSearch={false}
      />,
    );

    expect(screen.getByRole('button', { name: 'Edit' })).toBeTruthy();
    expect(screen.queryByRole('button', { name: 'Download' })).toBeNull();
    expect(screen.queryByRole('button', { name: 'Pull & Re-index' })).toBeNull();
    expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull();
    expect(screen.queryByRole('button', { name: 'Delete index' })).toBeNull();
    expect((screen.getByLabelText('Repo toggle') as HTMLInputElement).disabled).toBe(true);
    expect(screen.getByText('title locked')).toBeTruthy();
    expect(screen.getByText('description locked')).toBeTruthy();
    expect(screen.getByText('IndexingPill:chunking')).toBeTruthy();

    await user.click(screen.getByText('Weight: 1.0'));
    expect(screen.queryByText('Search Weight: repo')).toBeNull();
  });

  it('restores retry and incomplete state for failed git cards', () => {
    render(
      <IndexesList
        indexes={[makeIndex()]}
        jobs={[
          makeJob({ status: 'failed', phase: 'failed', completed_at: '2026-07-15T00:01:00Z' }),
        ]}
        loading={false}
        error={null}
        onDelete={vi.fn()}
        aggregateSearch={false}
      />,
    );

    expect(screen.getByText('Incomplete')).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Retry' })).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Delete index' })).toBeTruthy();
    expect((screen.getByLabelText('Repo toggle') as HTMLInputElement).disabled).toBe(false);
    expect(screen.getByText('title editable')).toBeTruthy();
    expect(screen.getByText('description editable')).toBeTruthy();
  });

  it('restores normal actions and edits after git indexing completes', async () => {
    const user = userEvent.setup();

    render(
      <IndexesList
        indexes={[makeIndex()]}
        jobs={[
          makeJob({
            status: 'completed',
            phase: 'completed',
            progress_percent: 100,
            processed_chunks: 24,
            completed_at: '2026-07-15T00:01:00Z',
          }),
        ]}
        loading={false}
        error={null}
        onDelete={vi.fn()}
        aggregateSearch={false}
      />,
    );

    expect(screen.getByRole('button', { name: 'Edit' })).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Download' })).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Pull & Re-index' })).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Delete index' })).toBeTruthy();
    expect((screen.getByLabelText('Repo toggle') as HTMLInputElement).disabled).toBe(false);
    expect(screen.getByText('title editable')).toBeTruthy();
    expect(screen.getByText('description editable')).toBeTruthy();

    await user.click(screen.getByText('Weight: 1.0'));
    expect(screen.getByText('Search Weight: repo')).toBeTruthy();
  });
});

describe('IndexesList broken index recovery controls', () => {
  it('shows Recover instead of Download for a broken upload index', async () => {
    apiMock.getHealth.mockResolvedValue({
      index_details: [{ name: 'repo', status: 'error', error: 'Index files missing' }],
    });

    render(
      <IndexesList
        indexes={[makeIndex({ source_type: 'upload', source: 'archive.zip', git_branch: null })]}
        jobs={[]}
        loading={false}
        error={null}
        onDelete={vi.fn()}
      />,
    );

    expect(await screen.findByRole('button', { name: 'Recover' })).toBeTruthy();
    expect(screen.queryByRole('button', { name: 'Download' })).toBeNull();
  });

  it('opens the upload wizard prefilled with the broken index name on Recover', async () => {
    const user = userEvent.setup();
    apiMock.getHealth.mockResolvedValue({
      index_details: [{ name: 'repo', status: 'error', error: 'Index files missing' }],
    });

    render(
      <IndexesList
        indexes={[makeIndex({ source_type: 'upload', source: 'archive.zip', git_branch: null })]}
        jobs={[]}
        loading={false}
        error={null}
        onDelete={vi.fn()}
      />,
    );

    await user.click(await screen.findByRole('button', { name: 'Recover' }));

    expect(screen.getByRole('button', { name: 'trigger upload job' })).toBeTruthy();
    expect(uploadFormPropsMock.current?.initialName).toBe('repo');
  });

  it('opens a fresh create wizard on the Git Repository tab after closing Recover', async () => {
    const user = userEvent.setup();
    apiMock.getHealth.mockResolvedValue({
      index_details: [{ name: 'repo', status: 'error', error: 'Index files missing' }],
    });

    render(
      <IndexesList
        indexes={[makeIndex({ source_type: 'upload', source: 'archive.zip', git_branch: null })]}
        jobs={[]}
        loading={false}
        error={null}
        onDelete={vi.fn()}
      />,
    );

    await user.click(await screen.findByRole('button', { name: 'Recover' }));
    expect(screen.getByRole('button', { name: 'trigger upload job' })).toBeTruthy();

    await user.click(screen.getByRole('button', { name: /Add Document Index close/i }));
    await user.click(screen.getByRole('button', { name: /Add Document Index open/i }));

    expect(screen.getByRole('button', { name: 'trigger git job' })).toBeTruthy();
    expect(screen.queryByRole('button', { name: 'trigger upload job' })).toBeNull();
  });

  it('keeps Pull & Re-index and hides Download for a broken git index', async () => {
    apiMock.getHealth.mockResolvedValue({
      index_details: [{ name: 'repo', status: 'error', error: 'Index files missing' }],
    });

    render(
      <IndexesList
        indexes={[makeIndex()]}
        jobs={[]}
        loading={false}
        error={null}
        onDelete={vi.fn()}
      />,
    );

    await screen.findByTestId('index-card-Repo');
    expect(screen.getByRole('button', { name: 'Pull & Re-index' })).toBeTruthy();
    expect(screen.queryByRole('button', { name: 'Download' })).toBeNull();
  });
});

const completedJob = makeJob({
  status: 'completed',
  phase: 'completed',
  progress_percent: 100,
  processed_chunks: 24,
  completed_at: '2026-07-15T00:01:00Z',
});

describe('IndexesList document index access controls', () => {
  it('stamps document index cards with a stable id and kind hook', () => {
    const { container } = render(
      <IndexesList
        indexes={[makeIndex()]}
        jobs={[]}
        loading={false}
        error={null}
        onDelete={vi.fn()}
      />,
    );

    const card = container.querySelector('#document-index-repo');
    expect(card?.getAttribute('data-index-kind')).toBe('document');
  });

  it('shows a neutral access summary pill and an Access button before Download', () => {
    render(
      <IndexesList
        indexes={[makeIndex({ access_summary: 'custom' })]}
        jobs={[completedJob]}
        loading={false}
        error={null}
        onDelete={vi.fn()}
        aggregateSearch={false}
      />,
    );

    const pill = screen.getByText('Access: Custom');
    expect(pill.tagName).toBe('SPAN');
    expect(pill.closest('button')).toBeNull();

    const access = screen.getByRole('button', { name: 'Access for Repo' });
    expect(access.getAttribute('data-access-resource')).toBe('repo');
    expect(access.className).toContain('btn-secondary');
    const download = screen.getByRole('button', { name: 'Download' });
    expect(
      access.compareDocumentPosition(download) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
  });

  it('defaults the summary pill to Admins only when no summary is provided', () => {
    render(
      <IndexesList
        indexes={[makeIndex()]}
        jobs={[]}
        loading={false}
        error={null}
        onDelete={vi.fn()}
      />,
    );

    expect(screen.getByText('Access: Admins only')).toBeTruthy();
  });

  it('keeps Access enabled while git indexing is active', () => {
    render(
      <IndexesList
        indexes={[makeIndex()]}
        jobs={[makeJob()]}
        loading={false}
        error={null}
        onDelete={vi.fn()}
        aggregateSearch={false}
      />,
    );

    expect(
      (screen.getByRole('button', { name: 'Access for Repo' }) as HTMLButtonElement).disabled,
    ).toBe(false);
  });

  it('hides access pills and buttons when user access control is disabled', () => {
    render(
      <IndexesList
        indexes={[makeIndex({ access_summary: 'everyone' })]}
        jobs={[completedJob]}
        loading={false}
        error={null}
        onDelete={vi.fn()}
        aggregateSearch={false}
        allowUserAccessControl={false}
      />,
    );

    expect(screen.queryByRole('button', { name: 'Access for Repo' })).toBeNull();
    expect(screen.queryByText(/^Access:/)).toBeNull();
    expect(screen.getByRole('button', { name: 'Download' })).toBeTruthy();
  });

  it('opens a read-only access modal, loads the policy, and saves it', async () => {
    const user = userEvent.setup();
    apiMock.updateIndexAccessPolicy.mockResolvedValueOnce(
      makeAccessPolicy({
        default_chat_access: 'read',
        default_workspace_access: 'read',
        default_mcp_access: 'read',
      }),
    );

    render(
      <IndexesList
        indexes={[makeIndex()]}
        jobs={[completedJob]}
        loading={false}
        error={null}
        onDelete={vi.fn()}
        aggregateSearch={false}
      />,
    );

    await user.click(screen.getByRole('button', { name: 'Access for Repo' }));

    expect(await screen.findByText('Index Access - Repo')).toBeTruthy();
    expect(apiMock.getIndexAccessPolicy).toHaveBeenCalledWith('repo');
    expect(apiMock.listUsers).toHaveBeenCalled();
    expect(apiMock.listAuthGroups).toHaveBeenCalled();
    expect(screen.queryByText('Read+Write')).toBeNull();

    await user.click(screen.getByRole('button', { name: 'Save Access' }));

    await waitFor(() =>
      expect(apiMock.updateIndexAccessPolicy).toHaveBeenCalledWith(
        'repo',
        expect.objectContaining({ tool_id: 'repo', default_chat_access: 'deny' }),
      ),
    );
    await waitFor(() => expect(screen.queryByText('Index Access - Repo')).toBeNull());
    expect(screen.getByText('Access: Everyone')).toBeTruthy();
    expect(screen.queryByText('Access: Admins only')).toBeNull();
  });

  it('keeps the modal open with an inline retry when loading the policy fails', async () => {
    const user = userEvent.setup();
    apiMock.getIndexAccessPolicy.mockRejectedValueOnce(new Error('Policy unavailable'));

    render(
      <IndexesList
        indexes={[makeIndex()]}
        jobs={[completedJob]}
        loading={false}
        error={null}
        onDelete={vi.fn()}
        aggregateSearch={false}
      />,
    );

    await user.click(screen.getByRole('button', { name: 'Access for Repo' }));
    expect(await screen.findByText('Policy unavailable')).toBeTruthy();

    await user.click(screen.getByRole('button', { name: 'Retry' }));

    expect(await screen.findByText('Index Access - Repo')).toBeTruthy();
    expect(apiMock.getIndexAccessPolicy).toHaveBeenCalledTimes(2);
  });

  it('keeps the modal open and shows the save error when saving fails', async () => {
    const user = userEvent.setup();
    apiMock.updateIndexAccessPolicy.mockRejectedValueOnce(new Error('Save exploded'));

    render(
      <IndexesList
        indexes={[makeIndex()]}
        jobs={[completedJob]}
        loading={false}
        error={null}
        onDelete={vi.fn()}
        aggregateSearch={false}
      />,
    );

    await user.click(screen.getByRole('button', { name: 'Access for Repo' }));
    await screen.findByText('Index Access - Repo');
    await user.click(screen.getByRole('button', { name: 'Save Access' }));

    expect(await screen.findByText('Save exploded')).toBeTruthy();
    expect(screen.getByText('Index Access - Repo')).toBeTruthy();
    expect(screen.getByText('Access: Admins only')).toBeTruthy();
  });

  it('ignores a stale policy response from a previously closed index', async () => {
    const user = userEvent.setup();
    const stalePolicy = deferred<ToolAccessPolicy>();
    apiMock.getIndexAccessPolicy
      .mockImplementationOnce(() => stalePolicy.promise)
      .mockResolvedValueOnce(makeAccessPolicy({ tool_id: 'other', default_chat_access: 'read' }));

    render(
      <IndexesList
        indexes={[makeIndex(), makeIndex({ name: 'other', display_name: 'Other' })]}
        jobs={[completedJob]}
        loading={false}
        error={null}
        onDelete={vi.fn()}
        aggregateSearch={false}
      />,
    );

    await user.click(screen.getByRole('button', { name: 'Access for Repo' }));
    const repoDialog = await screen.findByRole('dialog', { name: 'Index Access - Repo' });
    await user.click(within(repoDialog).getByRole('button', { name: 'Close' }));
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull());

    await user.click(screen.getByRole('button', { name: 'Access for Other' }));
    const otherDialog = await screen.findByRole('dialog', { name: 'Index Access - Other' });
    await waitFor(() => expect(apiMock.getIndexAccessPolicy).toHaveBeenCalledTimes(2));

    await act(async () => {
      stalePolicy.resolve(makeAccessPolicy({ default_chat_access: 'deny' }));
    });

    await user.click(within(otherDialog).getByRole('button', { name: 'Save Access' }));

    await waitFor(() =>
      expect(apiMock.updateIndexAccessPolicy).toHaveBeenCalledWith(
        'other',
        expect.objectContaining({ tool_id: 'other', default_chat_access: 'read' }),
      ),
    );
    expect(apiMock.updateIndexAccessPolicy).not.toHaveBeenCalledWith('repo', expect.anything());
  });
});

describe('IndexesList Git credential recovery', () => {
  it('does not show a replacement token while initial visibility is pending', async () => {
    const visibility = deferred<{
      visibility: 'private';
      has_stored_token: boolean;
      needs_token: boolean;
      message: string;
    }>();
    apiMock.checkRepoVisibility.mockImplementationOnce(() => visibility.promise);
    const user = userEvent.setup();
    render(
      <IndexesList
        indexes={[makeIndex()]}
        jobs={[]}
        loading={false}
        error={null}
        onDelete={vi.fn()}
      />,
    );

    await user.click(screen.getByRole('button', { name: 'Pull & Re-index' }));
    expect(screen.getByText('Checking repository access...')).toBeTruthy();
    expect(screen.queryByLabelText(/Git token/i)).toBeNull();
    visibility.resolve({
      visibility: 'private',
      has_stored_token: false,
      needs_token: true,
      message: '',
    });
    expect(await screen.findByLabelText(/Personal access token/i)).toBeTruthy();
  });

  it('keeps a 403 reindex authentication failure in the modal and exposes a checked replacement token', async () => {
    apiMock.checkRepoVisibility.mockResolvedValueOnce({
      visibility: 'private',
      has_stored_token: true,
      needs_token: false,
      message: '',
    });
    apiMock.reindexFromGit.mockRejectedValueOnce(
      new Error('HTTP 403 Write access to repository not granted'),
    );
    const user = userEvent.setup();
    render(
      <IndexesList
        indexes={[makeIndex({ has_stored_token: true })]}
        jobs={[]}
        loading={false}
        error={null}
        onDelete={vi.fn()}
      />,
    );

    await user.click(screen.getByRole('button', { name: 'Pull & Re-index' }));
    await user.click(await screen.findByRole('button', { name: 'Re-index' }));
    expect(await screen.findByText(/provide and check a replacement token/i)).toBeTruthy();
    const token = screen.getByLabelText(/Personal access token/i);
    await user.type(token, 'replacement');
    fireEvent.blur(token);
    await waitFor(() =>
      expect(apiMock.fetchBranches).toHaveBeenCalledWith({
        git_url: 'https://github.com/example/repo.git',
        git_token: 'replacement',
        index_name: 'repo',
      }),
    );
  });
});
