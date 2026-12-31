import { StrictMode } from 'react';
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { DesktopRequestError, type DesktopIndexSource } from '@/api/desktopIndexer';
import type { GitWebhookConfig, GitWebhookEnableResponse, IndexInfo } from '@/types';
import { deferred } from '@/testHelpers/deferred';
import {
  createGitWebhookConfig,
  createGitWebhookEnableResponse,
} from '@/testHelpers/gitWebhookFixtures';

import { GitIndexWizard } from './GitIndexWizard';

const apiMock = vi.hoisted(() => ({
  getSettings: vi.fn(),
  listJobs: vi.fn(),
  checkRepoVisibility: vi.fn(),
  fetchBranches: vi.fn(),
  analyzeRepository: vi.fn(),
  indexFromGit: vi.fn(),
  getJob: vi.fn(),
  cancelJob: vi.fn(),
  getIndexWebhook: vi.fn(),
  enableIndexWebhook: vi.fn(),
  pauseIndexWebhook: vi.fn(),
  resumeIndexWebhook: vi.fn(),
  rotateIndexWebhookSecret: vi.fn(),
  disableIndexWebhook: vi.fn(),
  reindexFromGit: vi.fn(),
  renameIndex: vi.fn(),
  updateIndexDescription: vi.fn(),
  updateIndexConfig: vi.fn(),
  getVisionModels: vi.fn(),
}));

vi.mock('@/api', () => ({ api: apiMock }));

vi.mock('./AnalysisStats', () => ({
  AnalysisStats: () => <div>analysis stats</div>,
}));

vi.mock('./FileTypeStatsTable', () => ({
  FileTypeStatsTable: () => <div>file type stats</div>,
}));

vi.mock('./SuggestedExclusionsBanner', () => ({
  SuggestedExclusionsBanner: () => null,
}));

vi.mock('./WarningsBanner', () => ({
  WarningsBanner: () => null,
}));

vi.mock('./GitWebhookSettings', () => ({
  GitWebhookSettings: ({
    config,
    revealedSecret,
    disabled,
    onRotate,
    onPause,
    onResume,
  }: {
    config: GitWebhookConfig;
    revealedSecret: string | null;
    disabled: boolean;
    onRotate: () => void;
    onPause: () => void;
    onResume: () => void;
  }) => (
    <div data-testid="git-webhook-settings-mock">
      <div>{`webhook:${config.provider}:${config.branch}:${config.enabled ? 'enabled' : 'disabled'}:${config.paused ? 'paused' : 'active'}`}</div>
      {revealedSecret && <div>{revealedSecret}</div>}
      {config.enabled && (
        <>
          <button type="button" onClick={onRotate} disabled={disabled}>
            Rotate secret
          </button>
          {config.paused ? (
            <button type="button" onClick={onResume} disabled={disabled}>
              Resume webhook
            </button>
          ) : (
            <button type="button" onClick={onPause} disabled={disabled}>
              Pause webhook
            </button>
          )}
        </>
      )}
    </div>
  ),
}));

const analysisResult = {
  estimated_documents: 12,
  estimated_chunks: 24,
  warnings: [],
  file_type_stats: [],
  suggested_exclusions: [],
  commit_history: null,
};

const startingJob = {
  id: 'job-1',
  name: 'repo',
  status: 'processing',
  phase: 'cloning',
  progress_percent: 0,
  clone_progress: 0.1,
  total_files: 10,
  processed_files: 0,
  total_chunks: 0,
  processed_chunks: 0,
  error_message: null,
  created_at: '2026-07-15T00:00:00Z',
  started_at: '2026-07-15T00:00:01Z',
  completed_at: null,
};

const existingGitIndex: IndexInfo = {
  name: 'repo',
  display_name: 'Repo',
  path: '/indexes/repo',
  size_mb: 1,
  document_count: 10,
  chunk_count: 20,
  description: '',
  enabled: true,
  search_weight: 1,
  source_type: 'git',
  source: 'https://github.com/example/repo.git',
  git_branch: 'main',
  has_stored_token: false,
  config_snapshot: {
    file_patterns: ['**/*'],
    exclude_patterns: [],
    chunk_size: 1000,
    chunk_overlap: 200,
    max_file_size_kb: 500,
    ocr_mode: 'disabled',
    ocr_provider: null,
    ocr_vision_model: '',
    git_clone_timeout_minutes: 5,
    git_history_depth: 1,
    reindex_interval_hours: 0,
    reindex_start_minute: null,
    reindex_timezone: null,
  },
  created_at: '2026-07-15T00:00:00Z',
  last_modified: '2026-07-15T00:00:00Z',
  git_repo_size_mb: 1,
  has_git_history: true,
  vector_store_type: 'faiss',
};

const secondGitIndex: IndexInfo = {
  ...existingGitIndex,
  name: 'repo-two',
  display_name: 'Repo Two',
  source: 'https://github.com/example/repo-two.git',
};

const disabledWebhookConfig = () => createGitWebhookConfig();
const enabledWebhookConfig = () =>
  createGitWebhookConfig({
    enabled: true,
    webhook_url: 'https://ragtime.example/webhooks/git/repo',
    created_at: '2026-07-16T12:00:00Z',
  });
const enabledWebhookWithSecret = () =>
  createGitWebhookEnableResponse({
    webhook_url: 'https://ragtime.example/webhooks/git/repo',
    created_at: '2026-07-16T12:00:00Z',
  });

const actionButtons = () => document.querySelector('[data-wizard-actions]') as HTMLElement;

const editSourceFixture = (overrides: Partial<DesktopIndexSource> = {}): DesktopIndexSource => ({
  id: 'source-1',
  source_kind: 'git',
  label: 'Repo',
  state: 'ready',
  processed: 0,
  skipped: 0,
  url: 'https://example.com/a/repo.git',
  branch: 'main',
  commit_sha: 'abcdef1234',
  search_mode: 'hybrid',
  include_code: true,
  file_patterns: ['**/*'],
  exclude_patterns: [],
  requires_token: false,
  ...overrides,
});

const editAdapter = (overrides: Record<string, unknown> = {}) => ({
  gitAvailable: true,
  fetchBranches: vi.fn(),
  analyzeDraft: vi.fn(),
  startDraft: vi.fn(),
  editSource: editSourceFixture(),
  analyzeSource: vi.fn().mockResolvedValue({
    ...analysisResult,
    label: 'Repo',
    review_token: 'review',
    chunk_limit: 8192,
    over_limit: false,
  }),
  saveSource: vi.fn().mockResolvedValue({ id: 'source-1' }),
  onBusyChange: vi.fn(),
  ...overrides,
});

async function completeAnalysis() {
  fireEvent.change(
    screen.getByPlaceholderText(
      'https://github.com/user/repo.git or https://your-git-server.com/user/repo.git',
    ),
    { target: { value: 'https://github.com/example/repo.git' } },
  );
  fireEvent.click(screen.getByRole('button', { name: 'Analyze Repository' }));
  await waitFor(() => expect(screen.getByRole('button', { name: 'Start Indexing' })).toBeDefined());
}

beforeEach(() => {
  apiMock.getSettings.mockResolvedValue({
    settings: { search_mode: 'hybrid', embedding_provider: 'builtin' },
  });
  apiMock.listJobs.mockResolvedValue([]);
  apiMock.checkRepoVisibility.mockResolvedValue({
    visibility: 'public',
    has_stored_token: false,
    needs_token: false,
    message: '',
  });
  apiMock.fetchBranches.mockResolvedValue({ branches: ['main'] });
  apiMock.analyzeRepository.mockResolvedValue(analysisResult);
  apiMock.indexFromGit.mockResolvedValue(startingJob);
  apiMock.getJob.mockResolvedValue({
    ...startingJob,
    clone_progress: 0.2,
  });
  apiMock.getIndexWebhook.mockResolvedValue(disabledWebhookConfig());
  apiMock.enableIndexWebhook.mockResolvedValue(enabledWebhookWithSecret());
  apiMock.pauseIndexWebhook.mockResolvedValue(
    createGitWebhookConfig({ ...enabledWebhookConfig(), paused: true }),
  );
  apiMock.resumeIndexWebhook.mockResolvedValue(enabledWebhookConfig());
  apiMock.rotateIndexWebhookSecret.mockResolvedValue(
    createGitWebhookEnableResponse({
      ...enabledWebhookConfig(),
      secret: 'rotated-secret',
    }),
  );
  apiMock.disableIndexWebhook.mockResolvedValue(undefined);
  apiMock.reindexFromGit.mockResolvedValue(startingJob);
  apiMock.renameIndex.mockResolvedValue({ new_name: 'repo', display_name: 'Repo' });
  apiMock.updateIndexDescription.mockResolvedValue(undefined);
  apiMock.updateIndexConfig.mockResolvedValue({
    config_snapshot: existingGitIndex.config_snapshot,
  });
});

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
  vi.useRealTimers();
});

describe('GitIndexWizard', () => {
  it('prevents cancellation while starting a desktop index', async () => {
    const request = deferred<{ id: string }>();
    const onCancel = vi.fn();
    const adapter = {
      gitAvailable: true,
      fetchBranches: vi.fn(),
      analyzeDraft: vi.fn().mockResolvedValue({
        ...analysisResult,
        draft_id: 'draft',
        review_token: 'review',
        over_limit: false,
      }),
      startDraft: vi.fn().mockReturnValue(request.promise),
      onBusyChange: vi.fn(),
    };
    render(<GitIndexWizard desktopAdapter={adapter} onCancel={onCancel} />);
    fireEvent.change(screen.getByLabelText('Git URL'), {
      target: { value: 'https://example.com/a/b' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Analyze Repository' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Start Indexing' }));
    expect((screen.getByRole('button', { name: 'Cancel' }) as HTMLButtonElement).disabled).toBe(
      true,
    );
    fireEvent.keyDown(screen.getByRole('heading'), { key: 'Escape' });
    expect(onCancel).not.toHaveBeenCalled();
    expect(adapter.onBusyChange).toHaveBeenCalledWith(true);
    await act(async () => request.resolve({ id: 'source' }));
    expect(adapter.onBusyChange).toHaveBeenLastCalledWith(false);
  });
  it('uses only the desktop adapter and invalidates review when options change', async () => {
    const adapter = {
      gitAvailable: true,
      fetchBranches: vi
        .fn()
        .mockResolvedValue({ branches: ['main'], default_branch: 'main', visibility: 'public' }),
      analyzeDraft: vi.fn().mockResolvedValue({
        ...analysisResult,
        draft_id: 'draft',
        review_token: 'review',
        over_limit: false,
      }),
      startDraft: vi.fn().mockResolvedValue({ id: 'source' }),
      discardDraft: vi.fn().mockResolvedValue({ ok: true }),
    };
    const onJobCreated = vi.fn();
    render(<GitIndexWizard desktopAdapter={adapter} onJobCreated={onJobCreated} />);
    fireEvent.change(screen.getByLabelText('Git URL'), {
      target: { value: 'https://example.com/a/b' },
    });
    expect(adapter.fetchBranches).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Load branches' }));
    await waitFor(() => expect(adapter.fetchBranches).toHaveBeenCalledTimes(1));
    fireEvent.click(screen.getByRole('button', { name: 'Analyze Repository' }));
    const start = (await screen.findByRole('button', {
      name: 'Start Indexing',
    })) as HTMLButtonElement;
    expect(adapter.analyzeDraft.mock.calls[0][0]).toEqual(
      expect.objectContaining({ search_mode: 'hybrid', include_code: true }),
    );
    fireEvent.click(screen.getByLabelText('Include code files'));
    expect(start.disabled).toBe(true);
    fireEvent.click(within(actionButtons()).getByRole('button', { name: 'Re-analyze' }));
    await waitFor(() => expect(start.disabled).toBe(false));
    fireEvent.click(screen.getByText('Advanced Options'));
    fireEvent.change(screen.getByLabelText('Exclude Patterns'), {
      target: { value: '**/build/**' },
    });
    expect(start.disabled).toBe(true);
    fireEvent.click(within(actionButtons()).getByRole('button', { name: 'Re-analyze' }));
    await waitFor(() => expect(start.disabled).toBe(false));
    fireEvent.click(start);
    await waitFor(() => expect(onJobCreated).toHaveBeenCalledTimes(1));
    expect(adapter.startDraft).toHaveBeenCalled();
    for (const mock of Object.values(apiMock)) expect(mock).not.toHaveBeenCalled();
  });

  it('offers cancellation when desktop Git is unavailable', () => {
    const onCancel = vi.fn();
    const adapter = {
      gitAvailable: false,
      fetchBranches: vi.fn(),
      analyzeDraft: vi.fn(),
      startDraft: vi.fn(),
    };
    render(<GitIndexWizard desktopAdapter={adapter} onCancel={onCancel} />);
    expect(screen.getByRole('alert').textContent).toMatch(/Git.*not installed/i);
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(onCancel).toHaveBeenCalled();
  });

  it('blocks an over-limit review and discards it on cancel', async () => {
    const adapter = {
      gitAvailable: true,
      fetchBranches: vi.fn(),
      analyzeDraft: vi.fn().mockResolvedValue({
        ...analysisResult,
        draft_id: 'draft',
        review_token: 'review',
        over_limit: true,
      }),
      startDraft: vi.fn(),
      discardDraft: vi.fn().mockResolvedValue({ ok: true }),
    };
    render(<GitIndexWizard desktopAdapter={adapter} />);
    fireEvent.change(screen.getByLabelText('Git URL'), {
      target: { value: 'https://example.com/a/b' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Analyze Repository' }));
    const start = (await screen.findByRole('button', {
      name: 'Start Indexing',
    })) as HTMLButtonElement;
    expect(start.disabled).toBe(true);
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(adapter.discardDraft).toHaveBeenCalledWith('draft');
    expect(adapter.startDraft).not.toHaveBeenCalled();
  });

  it('links an over-limit review message to the disabled Start Indexing button', async () => {
    const adapter = {
      gitAvailable: true,
      fetchBranches: vi.fn(),
      analyzeDraft: vi.fn().mockResolvedValue({
        ...analysisResult,
        draft_id: 'draft',
        review_token: 'review',
        over_limit: true,
      }),
      startDraft: vi.fn(),
    };
    render(<GitIndexWizard desktopAdapter={adapter} />);
    fireEvent.change(screen.getByLabelText('Git URL'), {
      target: { value: 'https://example.com/a/b' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Analyze Repository' }));
    const start = await screen.findByRole('button', { name: 'Start Indexing' });
    expect(start.getAttribute('aria-describedby')).toBe('desktop-git-over-limit');
    expect(screen.getByRole('alert').textContent).toMatch(/8,192-chunk limit/);
  });

  it('names the review, offers Back to edit inputs, and cancels from Escape', async () => {
    const onCancel = vi.fn();
    const adapter = {
      gitAvailable: true,
      fetchBranches: vi.fn(),
      analyzeDraft: vi.fn().mockResolvedValue({
        ...analysisResult,
        label: 'example/repo',
        branch: 'main',
        commit_sha: 'abcdef1234',
        draft_id: 'draft',
        review_token: 'review',
        over_limit: false,
      }),
      startDraft: vi.fn(),
      discardDraft: vi.fn().mockResolvedValue({ ok: true }),
    };
    render(<GitIndexWizard desktopAdapter={adapter} onCancel={onCancel} />);
    fireEvent.change(screen.getByLabelText('Git URL'), {
      target: { value: 'https://example.com/a/b' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Analyze Repository' }));
    await screen.findByRole('button', { name: 'Start Indexing' });
    expect(
      screen.getByRole('heading', { name: 'Analysis Results for: example/repo' }),
    ).toBeTruthy();
    expect(screen.getByText('main').className).toContain('meta-pill');
    expect(screen.getByText('abcdef1').className).toContain('meta-pill');
    fireEvent.click(screen.getByRole('button', { name: 'Back' }));
    expect(screen.getByRole('heading', { name: 'Add Git repository' })).toBeTruthy();
    expect(screen.queryByRole('button', { name: 'Start Indexing' })).toBeNull();
    fireEvent.keyDown(screen.getByRole('heading', { name: 'Add Git repository' }), {
      key: 'Escape',
    });
    expect(onCancel).toHaveBeenCalledTimes(1);
  });
  it('pre-populates Desktop edit mode from the saved source', () => {
    const adapter = editAdapter({
      editSource: editSourceFixture({
        branch: 'dev',
        search_mode: 'text',
        include_code: false,
        file_patterns: ['**/*.ts'],
        exclude_patterns: ['dist/**'],
      }),
    });
    render(<GitIndexWizard desktopAdapter={adapter} />);
    expect(screen.getByRole('heading', { name: 'Edit Repo' })).toBeTruthy();
    expect(screen.queryByLabelText('Git URL')).toBeNull();
    expect((screen.getByLabelText('Branch') as HTMLInputElement).value).toBe('dev');
    expect(
      (screen.getByLabelText('File Patterns (comma-separated)') as HTMLInputElement).value,
    ).toBe('**/*.ts');
    expect((screen.getByLabelText('Exclude Patterns') as HTMLInputElement).value).toBe('dist/**');
    expect((screen.getByLabelText('Include code files') as HTMLInputElement).checked).toBe(false);
    expect(screen.getByText('https://example.com/a/repo.git').className).toContain('meta-pill');
    expect(screen.getByText('abcdef1').className).toContain('meta-pill');
  });

  it('re-analyzes an existing Desktop source offline and saves the edited options', async () => {
    const onConfigSaved = vi.fn();
    const adapter = editAdapter();
    render(<GitIndexWizard desktopAdapter={adapter} onConfigSaved={onConfigSaved} />);
    fireEvent.click(within(actionButtons()).getByRole('button', { name: 'Re-analyze' }));
    await waitFor(() => expect(adapter.analyzeSource).toHaveBeenCalledTimes(1));
    expect(adapter.analyzeSource).toHaveBeenCalledWith(
      'source-1',
      expect.objectContaining({ search_mode: 'hybrid', include_code: true }),
    );
    const save = screen.getByRole('button', { name: 'Save & rescan' }) as HTMLButtonElement;
    await waitFor(() => expect(save.disabled).toBe(false));
    fireEvent.click(screen.getByText('Advanced Options'));
    fireEvent.change(screen.getByLabelText('Exclude Patterns'), {
      target: { value: 'dist/**' },
    });
    fireEvent.click(save);
    await waitFor(() => expect(onConfigSaved).toHaveBeenCalledTimes(1));
    expect(adapter.saveSource).toHaveBeenCalledWith(
      'source-1',
      expect.objectContaining({
        file_patterns: ['**/*'],
        exclude_patterns: ['dist/**'],
        branch: 'main',
      }),
    );
    expect(adapter.saveSource.mock.calls[0][1]).not.toHaveProperty('git_token');
    for (const mock of Object.values(apiMock)) expect(mock).not.toHaveBeenCalled();
  });

  it('asks for a token when a Desktop source needs one and recovers from a rejected token', async () => {
    const onConfigSaved = vi.fn();
    const adapter = editAdapter({
      editSource: editSourceFixture({ requires_token: true }),
      saveSource: vi
        .fn()
        .mockRejectedValueOnce(new DesktopRequestError('Unauthorized', 401))
        .mockResolvedValueOnce({ id: 'source-1' }),
    });
    render(<GitIndexWizard desktopAdapter={adapter} onConfigSaved={onConfigSaved} />);
    expect(
      (screen.getByRole('button', { name: 'Save & rescan' }) as HTMLButtonElement).disabled,
    ).toBe(true);
    fireEvent.change(screen.getByLabelText('Personal access token'), {
      target: { value: 'ghp_bad' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Save & rescan' }));
    expect((await screen.findByRole('alert')).textContent).toBe(
      "That token didn't work. Check that it can read this repository.",
    );
    expect(adapter.saveSource).toHaveBeenCalledWith(
      'source-1',
      expect.objectContaining({ git_token: 'ghp_bad' }),
    );
    expect((screen.getByLabelText('Personal access token') as HTMLInputElement).value).toBe('');
    expect(
      (screen.getByRole('button', { name: 'Save & rescan' }) as HTMLButtonElement).disabled,
    ).toBe(true);
    fireEvent.change(screen.getByLabelText('Personal access token'), {
      target: { value: 'ghp_good' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Save & rescan' }));
    await waitFor(() => expect(onConfigSaved).toHaveBeenCalledTimes(1));
    expect(adapter.saveSource).toHaveBeenLastCalledWith(
      'source-1',
      expect.objectContaining({ git_token: 'ghp_good' }),
    );
  });

  it('asks for a token with a prompt when a Desktop source is refused without one', async () => {
    const adapter = editAdapter({
      saveSource: vi.fn().mockRejectedValueOnce(new DesktopRequestError('Forbidden', 403)),
    });
    render(<GitIndexWizard desktopAdapter={adapter} onConfigSaved={vi.fn()} />);
    fireEvent.click(screen.getByRole('button', { name: 'Save & rescan' }));
    expect((await screen.findByRole('alert')).textContent).toBe(
      'Enter a personal access token to refresh this repository.',
    );
    expect(screen.getByLabelText('Personal access token')).toBeTruthy();
  });

  it('discards an unstarted Desktop draft once when the wizard unmounts, even under StrictMode', async () => {
    const adapter = {
      gitAvailable: true,
      fetchBranches: vi.fn(),
      analyzeDraft: vi.fn().mockResolvedValue({
        ...analysisResult,
        draft_id: 'draft',
        review_token: 'review',
        over_limit: false,
      }),
      startDraft: vi.fn(),
      discardDraft: vi.fn().mockResolvedValue({ ok: true }),
    };
    const { unmount } = render(
      <StrictMode>
        <GitIndexWizard desktopAdapter={adapter} />
      </StrictMode>,
    );
    fireEvent.change(screen.getByLabelText('Git URL'), {
      target: { value: 'https://example.com/a/b' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Analyze Repository' }));
    await screen.findByRole('button', { name: 'Start Indexing' });

    unmount();

    await waitFor(() => expect(adapter.discardDraft).toHaveBeenCalledTimes(1));
    expect(adapter.discardDraft).toHaveBeenCalledWith('draft');
    expect(adapter.startDraft).not.toHaveBeenCalled();
  });

  it('does not discard a Desktop draft twice when cancel already released it', async () => {
    const adapter = {
      gitAvailable: true,
      fetchBranches: vi.fn(),
      analyzeDraft: vi.fn().mockResolvedValue({
        ...analysisResult,
        draft_id: 'draft',
        review_token: 'review',
        over_limit: false,
      }),
      startDraft: vi.fn(),
      discardDraft: vi.fn().mockResolvedValue({ ok: true }),
    };
    const onCancel = vi.fn();
    const { unmount } = render(<GitIndexWizard desktopAdapter={adapter} onCancel={onCancel} />);
    fireEvent.change(screen.getByLabelText('Git URL'), {
      target: { value: 'https://example.com/a/b' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Analyze Repository' }));
    await screen.findByRole('button', { name: 'Start Indexing' });
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));

    unmount();

    await act(async () => {
      await Promise.resolve();
    });
    expect(onCancel).toHaveBeenCalledTimes(1);
    expect(adapter.discardDraft).toHaveBeenCalledTimes(1);
  });

  it('links the Desktop edit over-limit alert to the disabled Save & rescan button', async () => {
    const adapter = editAdapter({
      analyzeSource: vi.fn().mockResolvedValue({
        ...analysisResult,
        label: 'Repo',
        review_token: 'review',
        chunk_limit: 8192,
        over_limit: true,
      }),
    });
    render(<GitIndexWizard desktopAdapter={adapter} />);
    const save = screen.getByRole('button', { name: 'Save & rescan' }) as HTMLButtonElement;

    fireEvent.click(within(actionButtons()).getByRole('button', { name: 'Re-analyze' }));

    const alert = await screen.findByRole('alert');
    expect(alert.id).toBe('desktop-git-edit-over-limit');
    expect(alert.textContent).toMatch(/8,192-chunk limit/);
    expect(save.disabled).toBe(true);
    expect(save.getAttribute('aria-describedby')).toBe('desktop-git-edit-over-limit');
  });

  it('keeps the selected Desktop edit branch when Load branches returns it', async () => {
    const adapter = editAdapter({
      editSource: editSourceFixture({ branch: 'dev' }),
      fetchBranches: vi.fn().mockResolvedValue({
        branches: ['main', 'dev'],
        default_branch: 'main',
        visibility: 'public',
      }),
    });
    render(<GitIndexWizard desktopAdapter={adapter} />);

    fireEvent.click(screen.getByRole('button', { name: 'Load branches' }));

    await waitFor(() => expect(adapter.fetchBranches).toHaveBeenCalledTimes(1));
    await waitFor(() =>
      expect((screen.getByLabelText('Branch') as HTMLSelectElement).value).toBe('dev'),
    );
  });

  it('shows the shared review with depth, advanced options and re-analyze on the web', async () => {
    render(<GitIndexWizard onJobCreated={vi.fn()} />);
    await completeAnalysis();
    expect(screen.getByRole('heading', { name: 'Analysis Results for: repo' })).toBeTruthy();
    expect(screen.getByText('Git History Depth')).toBeTruthy();
    expect(screen.getByText('Advanced Options')).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Re-analyze' })).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Back' })).toBeTruthy();
  });

  it('does not show raw provider diagnostics after a queued rebuild fails', async () => {
    apiMock.getJob.mockResolvedValue({
      ...startingJob,
      status: 'failed',
      phase: 'failed',
      error_message: 'raw provider diagnostic',
    });
    render(<GitIndexWizard editIndex={existingGitIndex} />);
    fireEvent.click(await screen.findByRole('button', { name: 'Change search settings' }));
    fireEvent.click(screen.getByRole('button', { name: 'Rebuild index' }));
    await screen.findByText('Indexing failed');
    expect(screen.queryByText(/raw provider diagnostic/)).toBeNull();
  });

  it('blocks creation until defaults resolve or text is explicitly chosen', async () => {
    const settings = deferred<unknown>();
    apiMock.getSettings.mockReturnValueOnce(settings.promise);
    render(<GitIndexWizard />);
    await completeAnalysis();
    const start = screen.getByRole('button', { name: 'Start Indexing' }) as HTMLButtonElement;
    const mode = screen.getByLabelText('Search mode') as HTMLSelectElement;
    expect(mode.value).toBe('');
    expect(start.disabled).toBe(true);
    fireEvent.change(mode, { target: { value: 'text' } });
    expect(start.disabled).toBe(false);
    await act(async () =>
      settings.resolve({ settings: { search_mode: 'hybrid', embedding_provider: 'openai' } }),
    );
    expect(mode.value).toBe('text');
    fireEvent.click(start);
    expect(apiMock.indexFromGit.mock.calls[0][0].config.search_mode).toBe('text');
  });

  it('guards Pull, Save and rebuild when this repository already has a job', async () => {
    apiMock.listJobs.mockResolvedValueOnce([startingJob]);
    render(<GitIndexWizard editIndex={existingGitIndex} />);
    await waitFor(() => expect(apiMock.getJob).toHaveBeenCalledWith(startingJob.id));
    for (const name of ['Pull now', 'Save Configuration', 'Change search settings']) {
      expect((screen.getByRole('button', { name }) as HTMLButtonElement).disabled).toBe(true);
    }
  });

  it('blocks competing edits and avoids retrying an unconfirmed rebuild', async () => {
    apiMock.reindexFromGit.mockRejectedValueOnce(new Error('raw provider diagnostic'));
    render(<GitIndexWizard editIndex={existingGitIndex} />);
    fireEvent.click(await screen.findByRole('button', { name: 'Change search settings' }));
    const pull = screen.getByRole('button', { name: 'Pull now' }) as HTMLButtonElement;
    expect(pull.disabled).toBe(true);
    expect(
      (screen.getByRole('button', { name: 'Save Configuration' }) as HTMLButtonElement).disabled,
    ).toBe(true);
    fireEvent.click(screen.getByRole('button', { name: 'Rebuild index' }));
    await screen.findByText(/check indexing jobs/i);
    expect(screen.queryByText(/raw provider diagnostic/)).toBeNull();
    expect(screen.queryByRole('button', { name: 'Rebuild index' })).toBeNull();
    expect(pull.disabled).toBe(true);
    expect(apiMock.reindexFromGit).toHaveBeenCalledTimes(1);
  });

  it('keeps a rejected conversion retryable without reporting a queued job', async () => {
    apiMock.reindexFromGit.mockRejectedValueOnce(
      Object.assign(new Error('not queued'), { status: 422 }),
    );
    render(<GitIndexWizard editIndex={existingGitIndex} />);
    fireEvent.click(await screen.findByRole('button', { name: 'Change search settings' }));
    fireEvent.click(screen.getByRole('button', { name: 'Rebuild index' }));
    await screen.findByRole('alert');
    expect(screen.queryByText(/not queued/)).toBeNull();
    const retry = screen.getByRole('button', { name: 'Rebuild index' }) as HTMLButtonElement;
    expect(retry.disabled).toBe(false);
    fireEvent.click(retry);
    await waitFor(() => expect(apiMock.reindexFromGit).toHaveBeenCalledTimes(2));
  });

  it('only converts an existing Git index on deliberate rebuild', async () => {
    render(<GitIndexWizard editIndex={{ ...existingGitIndex, search_mode: 'hybrid' }} />);
    fireEvent.click(await screen.findByRole('button', { name: 'Change search settings' }));
    fireEvent.change(screen.getByLabelText('Search mode'), { target: { value: 'text' } });
    expect(apiMock.reindexFromGit).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Rebuild index' }));
    expect(apiMock.reindexFromGit).toHaveBeenCalledWith('repo', undefined, 'text');
    expect(apiMock.updateIndexConfig).not.toHaveBeenCalled();
  });

  it('submits a text-only Git index without exposing vector controls', async () => {
    apiMock.getSettings.mockResolvedValue({ settings: { search_mode: 'text' } });
    render(<GitIndexWizard />);
    await completeAnalysis();
    expect((screen.getByLabelText('Search mode') as HTMLSelectElement).value).toBe('text');
    expect(screen.queryByLabelText('Vector Store')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Start Indexing' }));
    await waitFor(() => expect(apiMock.indexFromGit).toHaveBeenCalledTimes(1));
    expect(apiMock.indexFromGit.mock.calls[0][0].config.search_mode).toBe('text');
  });

  it('preserves an existing text index even when the new default is hybrid', async () => {
    apiMock.getSettings.mockResolvedValue({ settings: { search_mode: 'hybrid' } });
    render(<GitIndexWizard editIndex={{ ...existingGitIndex, search_mode: 'text' }} />);
    fireEvent.click(await screen.findByRole('button', { name: 'Save Configuration' }));
    await waitFor(() => expect(apiMock.updateIndexConfig).toHaveBeenCalledTimes(1));
    expect(apiMock.updateIndexConfig.mock.calls[0][1].search_mode).toBeUndefined();
    expect(screen.queryByLabelText('Vector Store')).toBeNull();
  });

  it('keeps stored-token recovery controls in edit mode and requires a checked replacement token', async () => {
    const user = userEvent.setup();
    apiMock.checkRepoVisibility.mockResolvedValue({
      visibility: 'private',
      has_stored_token: true,
      needs_token: false,
      message: '',
    });
    render(<GitIndexWizard editIndex={{ ...existingGitIndex, has_stored_token: true }} />);

    await user.click(await screen.findByRole('button', { name: 'Update token' }));
    const token = screen.getByLabelText('Personal access token');
    await user.type(token, 'replacement-token');
    expect(
      (screen.getByRole('button', { name: 'Save Configuration' }) as HTMLButtonElement).disabled,
    ).toBe(true);

    fireEvent.blur(token);
    await waitFor(() =>
      expect(apiMock.fetchBranches).toHaveBeenCalledWith({
        git_url: existingGitIndex.source,
        git_token: 'replacement-token',
        index_name: 'repo',
      }),
    );
    expect(
      (screen.getByRole('button', { name: 'Save Configuration' }) as HTMLButtonElement).disabled,
    ).toBe(false);
  });

  it('returns an authentication-failed Pull now flow to token repair controls', async () => {
    apiMock.reindexFromGit.mockRejectedValue(
      new Error('HTTP 403 Write access to repository not granted'),
    );
    render(<GitIndexWizard editIndex={{ ...existingGitIndex, has_stored_token: true }} />);

    fireEvent.click(await screen.findByRole('button', { name: 'Pull now' }));

    expect(await screen.findByText(/provide and check a replacement token/i)).toBeTruthy();
    expect(screen.getByLabelText('Personal access token *')).toBeTruthy();
  });

  it('does not accept a stale token validation completion after the token changes', async () => {
    const firstCheck = deferred<{ branches: string[]; error: null; needs_token: boolean }>();
    apiMock.fetchBranches.mockImplementationOnce(() => firstCheck.promise);
    const user = userEvent.setup();
    render(<GitIndexWizard editIndex={{ ...existingGitIndex, has_stored_token: true }} />);

    await user.click(await screen.findByRole('button', { name: 'Update token' }));
    const token = screen.getByLabelText('Personal access token');
    await user.type(token, 'first');
    fireEvent.blur(token);
    await user.clear(token);
    await user.type(token, 'second');
    firstCheck.resolve({ branches: ['main'], error: null, needs_token: false });

    await waitFor(() => expect(screen.queryByText('Token can access this repository.')).toBeNull());
    expect(
      (screen.getByRole('button', { name: 'Save Configuration' }) as HTMLButtonElement).disabled,
    ).toBe(true);
  });

  it('keeps a network validation failure distinct from an invalid token', async () => {
    apiMock.fetchBranches
      .mockResolvedValueOnce({ branches: ['main'], error: null, needs_token: false })
      .mockRejectedValueOnce(new Error('network unavailable'));
    const user = userEvent.setup();
    render(<GitIndexWizard editIndex={{ ...existingGitIndex, has_stored_token: true }} />);

    await user.click(await screen.findByRole('button', { name: 'Update token' }));
    const token = screen.getByLabelText('Personal access token');
    await user.type(token, 'replacement');
    fireEvent.blur(token);
    expect(
      await screen.findByText('Token access check could not complete. Try again.'),
    ).toBeTruthy();
    expect(screen.queryByText('This token cannot access this repository.')).toBeNull();
  });

  it('returns an asynchronously failed indexing job with a 403 to token repair', async () => {
    apiMock.getJob.mockResolvedValue({
      ...startingJob,
      status: 'failed',
      phase: 'failed',
      error_message: 'HTTP 403 Write access to repository not granted',
      completed_at: '2026-07-15T00:01:00Z',
    });
    render(<GitIndexWizard />);

    await completeAnalysis();
    fireEvent.click(screen.getByRole('button', { name: 'Start Indexing' }));

    expect(await screen.findByText(/provide and check a replacement token/i)).toBeTruthy();
    expect(screen.getByLabelText('Personal access token *')).toBeTruthy();
  });

  it('notifies immediately after creating the git job and starts polling it', async () => {
    const onJobCreated = vi.fn();

    render(<GitIndexWizard onJobCreated={onJobCreated} />);

    fireEvent.change(
      screen.getByPlaceholderText(
        'https://github.com/user/repo.git or https://your-git-server.com/user/repo.git',
      ),
      { target: { value: 'https://github.com/example/repo.git' } },
    );
    fireEvent.click(screen.getByRole('button', { name: 'Analyze Repository' }));
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Start Indexing' })).toBeDefined(),
    );
    fireEvent.click(screen.getByRole('button', { name: 'Start Indexing' }));

    await waitFor(() => {
      expect(onJobCreated).toHaveBeenCalledTimes(1);
      expect(apiMock.getJob).toHaveBeenCalledWith('job-1');
    });
  });

  it('polls at the configured interval without churn and does not cancel the backend job on unmount', async () => {
    const processingJob = {
      ...startingJob,
      clone_progress: 0.3,
    };
    apiMock.getJob.mockResolvedValue(processingJob);

    const onJobCreated = vi.fn();

    const { unmount } = render(<GitIndexWizard onJobCreated={onJobCreated} />);

    fireEvent.change(
      screen.getByPlaceholderText(
        'https://github.com/user/repo.git or https://your-git-server.com/user/repo.git',
      ),
      { target: { value: 'https://github.com/example/repo.git' } },
    );
    fireEvent.click(screen.getByRole('button', { name: 'Analyze Repository' }));
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Start Indexing' })).toBeDefined(),
    );

    vi.useFakeTimers();
    fireEvent.click(screen.getByRole('button', { name: 'Start Indexing' }));

    await act(async () => {
      await Promise.resolve();
    });

    expect(apiMock.getJob).toHaveBeenCalledTimes(1);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(3100);
    });

    expect(apiMock.getJob.mock.calls.length).toBeLessThanOrEqual(4);

    unmount();

    expect(apiMock.cancelJob).not.toHaveBeenCalled();
    expect(onJobCreated).toHaveBeenCalledTimes(1);
  });

  it('hides informational indexing banners and labels chunking progress as documents', async () => {
    apiMock.indexFromGit.mockResolvedValue({
      ...startingJob,
      phase: 'chunking',
      progress_percent: 40,
      total_files: 10,
      processed_files: 10,
      total_chunks: 24,
      processed_chunks: 3,
    });

    render(<GitIndexWizard onJobCreated={vi.fn()} />);

    fireEvent.change(
      screen.getByPlaceholderText(
        'https://github.com/user/repo.git or https://your-git-server.com/user/repo.git',
      ),
      { target: { value: 'https://github.com/example/repo.git' } },
    );
    fireEvent.click(screen.getByRole('button', { name: 'Analyze Repository' }));
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Start Indexing' })).toBeDefined(),
    );
    fireEvent.click(screen.getByRole('button', { name: 'Start Indexing' }));

    await waitFor(() => {
      expect(screen.queryByText('Cloning repository...')).toBeNull();
      expect(screen.getByText('3/24 documents')).not.toBeNull();
      expect(screen.queryByText('3/10 files')).toBeNull();
    });
  });

  it('shows the persisted scanning phase label from the job payload', async () => {
    apiMock.indexFromGit.mockResolvedValue({
      ...startingJob,
      phase: 'scanning',
      progress_percent: 12,
      total_files: 0,
      processed_files: 0,
      total_chunks: 0,
      processed_chunks: 0,
    });

    render(<GitIndexWizard onJobCreated={vi.fn()} />);

    fireEvent.change(
      screen.getByPlaceholderText(
        'https://github.com/user/repo.git or https://your-git-server.com/user/repo.git',
      ),
      { target: { value: 'https://github.com/example/repo.git' } },
    );
    fireEvent.click(screen.getByRole('button', { name: 'Analyze Repository' }));
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Start Indexing' })).toBeDefined(),
    );
    fireEvent.click(screen.getByRole('button', { name: 'Start Indexing' }));

    await waitFor(() => {
      expect(screen.getAllByText('Scanning files').length).toBeGreaterThan(0);
      expect(screen.getByText('12%')).toBeTruthy();
    });
  });

  it('qualifies a completed indexing result when its job contains warnings', async () => {
    apiMock.getJob.mockResolvedValue({
      ...startingJob,
      status: 'completed',
      phase: 'completed',
      progress_percent: 100,
      total_chunks: 12,
      processed_chunks: 12,
      completed_at: '2026-07-15T00:01:00Z',
      warnings: {
        count: 1,
        items: [{ source: 'manual.pdf', category: 'invalid_output' }],
      },
    });
    render(<GitIndexWizard />);

    await completeAnalysis();
    fireEvent.click(screen.getByRole('button', { name: 'Start Indexing' }));

    expect(await screen.findByText('Indexing completed with warnings')).toBeTruthy();
    expect(screen.getByText('manual.pdf')).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Done' })).toBeTruthy();
    expect(screen.getByRole('status').textContent).toMatch(/\b1 source\b/);
  });

  it('loads webhook configuration in edit mode and reveals a new secret after enable', async () => {
    const user = userEvent.setup();
    apiMock.getIndexWebhook.mockResolvedValue(disabledWebhookConfig());

    render(<GitIndexWizard editIndex={existingGitIndex} />);

    await waitFor(() => {
      expect(apiMock.getIndexWebhook).toHaveBeenCalledWith('repo');
    });

    await user.selectOptions(screen.getByLabelText('Auto Re-index Interval'), 'webhook');

    await waitFor(() => {
      expect(apiMock.enableIndexWebhook).toHaveBeenCalledWith('repo');
    });
    expect(await screen.findByText('secret-once')).toBeTruthy();
  });

  it('rotates the webhook secret in edit mode and refreshes deliveries', async () => {
    apiMock.getIndexWebhook.mockResolvedValue(enabledWebhookConfig());

    render(<GitIndexWizard editIndex={existingGitIndex} />);

    fireEvent.click(await screen.findByRole('button', { name: 'Rotate secret' }));

    await waitFor(() => {
      expect(apiMock.rotateIndexWebhookSecret).toHaveBeenCalledWith('repo');
    });
    expect(await screen.findByText('rotated-secret')).toBeTruthy();
  });

  it('pauses and resumes the webhook in edit mode without leaving webhook cadence', async () => {
    apiMock.getIndexWebhook.mockResolvedValue(enabledWebhookConfig());

    render(<GitIndexWizard editIndex={existingGitIndex} />);

    fireEvent.click(await screen.findByRole('button', { name: 'Pause webhook' }));

    await waitFor(() => {
      expect(apiMock.pauseIndexWebhook).toHaveBeenCalledWith('repo');
    });
    await waitFor(() => {
      expect((screen.getByLabelText('Auto Re-index Interval') as HTMLSelectElement).value).toBe(
        'webhook',
      );
    });
    expect(screen.getByText('webhook:github:main:enabled:paused')).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: 'Resume webhook' }));
    await waitFor(() => {
      expect(apiMock.resumeIndexWebhook).toHaveBeenCalledWith('repo');
    });
    expect(screen.getByText('webhook:github:main:enabled:active')).toBeTruthy();
  });

  it('shows pull now beside cadence for manual, scheduled, active, and paused webhook states', async () => {
    render(<GitIndexWizard editIndex={existingGitIndex} />);

    const scheduledWebhookIndex: IndexInfo = {
      ...existingGitIndex,
      config_snapshot: {
        ...existingGitIndex.config_snapshot!,
        reindex_interval_hours: 24,
        reindex_start_minute: 120,
        reindex_timezone: 'UTC',
      },
    };
    const { rerender, container } = render(<GitIndexWizard editIndex={existingGitIndex} />);

    await within(container).findByRole('button', { name: 'Pull now' });
    expect(within(container).getByRole('button', { name: 'Pull now' })).toBeTruthy();

    rerender(<GitIndexWizard editIndex={scheduledWebhookIndex} />);
    expect(await within(container).findByRole('button', { name: 'Pull now' })).toBeTruthy();

    cleanup();
    apiMock.getIndexWebhook.mockResolvedValue(enabledWebhookConfig());
    const activeRender = render(<GitIndexWizard editIndex={existingGitIndex} />);
    expect(
      await within(activeRender.container).findByRole('button', { name: 'Pull now' }),
    ).toBeTruthy();

    cleanup();
    apiMock.getIndexWebhook.mockResolvedValue(
      createGitWebhookConfig({ ...enabledWebhookConfig(), paused: true }),
    );
    const pausedRender = render(<GitIndexWizard editIndex={existingGitIndex} />);
    expect(
      await within(pausedRender.container).findByRole('button', { name: 'Pull now' }),
    ).toBeTruthy();
  });

  it('pulls now by reusing git reindex and moves to indexing progress', async () => {
    const onJobCreated = vi.fn();
    render(<GitIndexWizard editIndex={existingGitIndex} onJobCreated={onJobCreated} />);

    fireEvent.click(await screen.findByRole('button', { name: 'Pull now' }));

    await waitFor(() => {
      expect(apiMock.reindexFromGit).toHaveBeenCalledWith('repo', undefined);
    });
    expect(onJobCreated).toHaveBeenCalledTimes(1);
    expect((await screen.findAllByText('Cloning repository')).length).toBeGreaterThan(0);
  });

  it('invalidates an in-flight webhook mutation when edit mode switches to a different index', async () => {
    const user = userEvent.setup();
    const enableWebhook = deferred<GitWebhookEnableResponse>();
    apiMock.getIndexWebhook
      .mockResolvedValueOnce(disabledWebhookConfig())
      .mockResolvedValueOnce(
        createGitWebhookConfig({ ...disabledWebhookConfig(), branch: 'develop' }),
      );
    apiMock.enableIndexWebhook.mockImplementationOnce(() => enableWebhook.promise);

    const { rerender } = render(<GitIndexWizard editIndex={existingGitIndex} />);

    await screen.findByRole('combobox', { name: 'Auto Re-index Interval' });
    await user.selectOptions(screen.getByLabelText('Auto Re-index Interval'), 'webhook');

    rerender(<GitIndexWizard editIndex={secondGitIndex} />);
    await waitFor(() => expect(apiMock.getIndexWebhook).toHaveBeenCalledWith('repo-two'));

    enableWebhook.resolve(enabledWebhookWithSecret());
    await act(async () => {
      await Promise.resolve();
    });

    expect(screen.queryByText('secret-once')).toBeNull();
    expect(screen.queryByText('webhook:github:main:enabled')).toBeNull();
    expect(screen.queryByTestId('git-webhook-settings-mock')).toBeNull();
    expect((screen.getByLabelText('Auto Re-index Interval') as HTMLSelectElement).value).toBe('0');
  });

  it('shows an initial webhook load error even when no config is available yet', async () => {
    apiMock.getIndexWebhook.mockRejectedValue(new Error('load failed'));

    render(<GitIndexWizard editIndex={existingGitIndex} />);

    expect(await screen.findByText(/failed to load webhook settings: load failed/i)).toBeTruthy();
  });

  it('saves manual cadence after loading an enabled webhook over a persisted anchored schedule', async () => {
    apiMock.getIndexWebhook.mockResolvedValue(enabledWebhookConfig());

    const scheduledWebhookIndex: IndexInfo = {
      ...existingGitIndex,
      config_snapshot: {
        ...existingGitIndex.config_snapshot!,
        reindex_interval_hours: 24,
        reindex_start_minute: 180,
        reindex_timezone: 'America/Denver',
      },
    };

    const user = userEvent.setup();
    render(<GitIndexWizard editIndex={scheduledWebhookIndex} />);

    await screen.findByText('webhook:github:main:enabled:active');
    await user.click(screen.getByRole('button', { name: 'Save Configuration' }));

    await waitFor(() => {
      expect(apiMock.updateIndexConfig).toHaveBeenCalledWith(
        'repo',
        expect.objectContaining({
          reindex_interval_hours: 0,
          reindex_start_minute: null,
          reindex_timezone: null,
        }),
      );
    });
  });

  it('keeps webhook delivery selected in the create input step before analysis', async () => {
    const user = userEvent.setup();

    render(<GitIndexWizard onJobCreated={vi.fn()} />);

    fireEvent.change(
      screen.getByPlaceholderText(
        'https://github.com/user/repo.git or https://your-git-server.com/user/repo.git',
      ),
      { target: { value: 'https://github.com/example/repo.git' } },
    );

    await user.selectOptions(screen.getByLabelText('Auto Re-index Interval'), 'webhook');

    expect((screen.getByLabelText('Auto Re-index Interval') as HTMLSelectElement).value).toBe(
      'webhook',
    );
  });

  it('selects webhook delivery and enables it after creating a new index', async () => {
    const user = userEvent.setup();
    render(<GitIndexWizard onJobCreated={vi.fn()} />);

    await completeAnalysis();

    await user.selectOptions(screen.getByLabelText('Auto Re-index Interval'), 'webhook');
    fireEvent.click(screen.getByRole('button', { name: 'Start Indexing' }));

    await waitFor(() => expect(apiMock.indexFromGit).toHaveBeenCalled());
    expect(apiMock.indexFromGit.mock.calls[0][0].config.reindex_interval_hours).toBe(0);
    expect(apiMock.indexFromGit.mock.calls[0][0].config.reindex_start_minute).toBeNull();
    expect(apiMock.enableIndexWebhook).toHaveBeenCalledWith('repo');
    expect(await screen.findByText('secret-once')).toBeTruthy();
  });

  it('keeps the indexing job active when webhook setup fails after creation', async () => {
    const user = userEvent.setup();
    apiMock.enableIndexWebhook.mockRejectedValue(new Error('webhook failed'));

    render(<GitIndexWizard onJobCreated={vi.fn()} />);

    await completeAnalysis();

    await user.selectOptions(screen.getByLabelText('Auto Re-index Interval'), 'webhook');
    fireEvent.click(screen.getByRole('button', { name: 'Start Indexing' }));

    await waitFor(() => {
      expect(apiMock.indexFromGit).toHaveBeenCalled();
      expect(apiMock.enableIndexWebhook).toHaveBeenCalledWith('repo');
    });
    expect(await screen.findByText(/webhook failed/i)).toBeTruthy();
    expect(screen.queryByText('Indexing failed')).toBeNull();
    expect(screen.getAllByText('Cloning repository').length).toBeGreaterThan(0);
  });

  it('shows create-mode webhook setup errors without hiding a successful indexing state', async () => {
    const user = userEvent.setup();
    apiMock.enableIndexWebhook.mockRejectedValue(new Error('setup failed'));

    render(<GitIndexWizard onJobCreated={vi.fn()} />);

    await completeAnalysis();
    await user.selectOptions(screen.getByLabelText('Auto Re-index Interval'), 'webhook');
    fireEvent.click(screen.getByRole('button', { name: 'Start Indexing' }));

    expect(await screen.findByText(/webhook setup failed: setup failed/i)).toBeTruthy();
    expect(screen.queryByTestId('git-webhook-settings-mock')).toBeNull();
    expect(screen.queryByText('Indexing failed')).toBeNull();
    expect(screen.getAllByText('Cloning repository').length).toBeGreaterThan(0);
  });

  it('confirms and disables an existing index webhook before selecting manual re-indexing', async () => {
    const user = userEvent.setup();
    apiMock.getIndexWebhook.mockResolvedValue(enabledWebhookConfig());

    render(<GitIndexWizard editIndex={existingGitIndex} />);

    await screen.findByRole('combobox', { name: 'Auto Re-index Interval' });
    await user.selectOptions(screen.getByLabelText('Auto Re-index Interval'), '0');
    await user.click(screen.getByRole('button', { name: 'Disable webhook and continue' }));

    await waitFor(() => expect(apiMock.disableIndexWebhook).toHaveBeenCalledWith('repo'));
    expect((screen.getByLabelText('Auto Re-index Interval') as HTMLSelectElement).value).toBe('0');
  });

  it.each(['public', 'error'] as const)(
    'reopens token repair when a stored credential needs replacement for %s visibility',
    async (visibility) => {
      apiMock.checkRepoVisibility.mockResolvedValue({
        visibility,
        has_stored_token: true,
        needs_token: true,
        message: 'Repository access failed',
      });
      render(<GitIndexWizard editIndex={{ ...existingGitIndex, has_stored_token: true }} />);

      expect(await screen.findByLabelText('Personal access token *')).toBeTruthy();
      expect(
        (screen.getByRole('button', { name: 'Save Configuration' }) as HTMLButtonElement).disabled,
      ).toBe(true);
    },
  );

  it('does not require a PAT to save or pull an SSH-key repository', async () => {
    apiMock.checkRepoVisibility.mockResolvedValue({
      visibility: 'error',
      has_stored_token: false,
      needs_token: false,
      message: 'Could not verify SSH read access',
    });
    render(
      <GitIndexWizard
        editIndex={{ ...existingGitIndex, source: 'git@github.com:example/repo.git' }}
      />,
    );

    const save = await screen.findByRole('button', { name: 'Save Configuration' });
    expect((save as HTMLButtonElement).disabled).toBe(false);
    fireEvent.click(save);
    await waitFor(() =>
      expect(apiMock.updateIndexConfig).toHaveBeenCalledWith('repo', expect.anything()),
    );

    fireEvent.click(screen.getByRole('button', { name: 'Pull now' }));
    await waitFor(() => expect(apiMock.reindexFromGit).toHaveBeenCalledWith('repo', undefined));
  });

  it('does not rename when a pre-rename configuration request fails', async () => {
    apiMock.updateIndexConfig.mockRejectedValue(new Error('config unavailable'));
    render(<GitIndexWizard editIndex={existingGitIndex} />);

    fireEvent.click(await screen.findByRole('button', { name: 'Save Configuration' }));
    await screen.findByText(/config unavailable/i);
    expect(apiMock.renameIndex).not.toHaveBeenCalled();
    expect(apiMock.updateIndexDescription).not.toHaveBeenCalled();
  });

  it('saves a verified replacement and pulls using the saved credential rather than retaining the draft', async () => {
    apiMock.checkRepoVisibility.mockResolvedValue({
      visibility: 'private',
      has_stored_token: true,
      needs_token: true,
      message: 'access rejected',
    });
    render(<GitIndexWizard editIndex={{ ...existingGitIndex, has_stored_token: true }} />);
    const token = await screen.findByLabelText('Personal access token *');
    fireEvent.change(token, { target: { value: 'candidate' } });
    fireEvent.blur(token);
    const save = screen.getByRole('button', { name: 'Save Configuration' }) as HTMLButtonElement;
    await waitFor(() => expect(save.disabled).toBe(false));
    fireEvent.click(save);
    await screen.findByRole('button', { name: 'Update token' });
    expect(apiMock.updateIndexConfig).toHaveBeenCalledWith(
      'repo',
      expect.objectContaining({ git_token: 'candidate' }),
    );
    expect(screen.queryByLabelText(/Personal access token/)).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Pull now' }));
    await waitFor(() => expect(apiMock.reindexFromGit).toHaveBeenCalledWith('repo', undefined));
  });

  it.each(['job', 'request'])(
    'requires a fresh check when a previously verified candidate is rejected by the pull %s',
    async (failurePath) => {
      apiMock.checkRepoVisibility.mockResolvedValue({
        visibility: 'private',
        has_stored_token: true,
        needs_token: false,
        message: '',
      });
      apiMock.getJob.mockResolvedValue({
        ...startingJob,
        status: 'failed',
        phase: 'failed',
        error_message: 'Git fetch failed: Authentication failed',
      });
      if (failurePath === 'request') {
        apiMock.reindexFromGit.mockRejectedValue(new Error('Authentication failed'));
      }
      render(<GitIndexWizard editIndex={{ ...existingGitIndex, has_stored_token: true }} />);
      fireEvent.click(await screen.findByRole('button', { name: 'Update token' }));
      const token = screen.getByLabelText(/Personal access token/);
      fireEvent.change(token, { target: { value: 'candidate' } });
      fireEvent.blur(token);
      const pull = screen.getByRole('button', { name: 'Pull now' }) as HTMLButtonElement;
      await waitFor(() => expect(pull.disabled).toBe(false));
      fireEvent.click(pull);
      await screen.findByLabelText('Personal access token *');
      expect(
        (screen.getByRole('button', { name: 'Save Configuration' }) as HTMLButtonElement).disabled,
      ).toBe(true);
      fireEvent.blur(screen.getByLabelText('Personal access token *'));
      await waitFor(() =>
        expect(
          (screen.getByRole('button', { name: 'Save Configuration' }) as HTMLButtonElement)
            .disabled,
        ).toBe(false),
      );
    },
  );
});
