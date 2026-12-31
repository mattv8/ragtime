import { invoke } from '@tauri-apps/api/core';
import { bindDesktopLaunch } from '@/api/desktopTransport';
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { StrictMode } from 'react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { DesktopFolders } from './DesktopFolders';

const { request, gitRequest } = vi.hoisted(() => ({ request: vi.fn(), gitRequest: vi.fn() }));
vi.mock('@/api/client', () => ({
  apiFetch: async (url: string, options?: RequestInit) => {
    const response: Response =
      url === '/desktop/git' ? await gitRequest(url, options) : await request(url, options);
    if (response.ok && !(await response.clone().text())) return Response.json(null);
    return response;
  },
}));
vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }));

const folder = {
  id: 'abc',
  label: 'Notes',
  state: 'ready',
  processed: 2,
  skipped: 1,
};
const repository = {
  id: 'repo',
  label: 'Repository',
  state: 'ready',
  processed: 1,
  skipped: 0,
  source_kind: 'git',
  branch: 'main',
  search_mode: 'text',
  include_code: true,
  file_patterns: [],
  exclude_patterns: [],
};
const hit = {
  grant_id: 'abc',
  path: 'draft.txt',
  ordinal: 0,
  content: 'excerpt',
  score: 1,
};
const reselectError =
  "Ragtime can't confirm that this is the same folder. Select it again to keep using its index.";
const reselect = { ...folder, state: 'reselect', error: reselectError };
const pickerUnavailable = 'Could not open the file window. Restart Ragtime and try again.';
const click = (name: RegExp) => fireEvent.click(screen.getByRole('button', { name }));
const draftReview = {
  review_token: 'review',
  label: 'Notes',
  chunk_limit: 8192,
  over_limit: false,
  total_files: 2,
  total_size_mb: 1,
  estimated_chunks: 2,
  estimated_index_size_mb: 1,
  warnings: [],
  suggested_exclusions: [],
  file_type_stats: [],
};

beforeEach(() => {
  bindDesktopLaunch('active');
  gitRequest.mockImplementation(() => Response.json({ git_available: false, sources: [] }));
});
afterEach(() => {
  bindDesktopLaunch(undefined);
  cleanup();
  vi.useRealTimers();
  vi.resetAllMocks();
});

it('renders Git and local folder cards directly under the route with per-card search', async () => {
  request.mockImplementation(() => Response.json([folder]));
  const onOpenTools = vi.fn();
  const { container } = render(
    <div id="workbench-indexer-route">
      <DesktopFolders onOpenTools={onOpenTools} />
    </div>,
  );
  await screen.findByRole('button', { name: 'Re-Index Notes' });
  expect(
    container.querySelector('#workbench-indexer-route > #desktop-git-sources.card'),
  ).toBeTruthy();
  expect(
    container.querySelector(
      '#workbench-indexer-route > #desktop-local-folders.card.filesystem-index-panel',
    ),
  ).toBeTruthy();
  expect(container.querySelector('#desktop-folder-search')).toBeNull();
  expect(screen.queryByRole('searchbox')).toBeNull();
  expect(screen.getByRole('heading', { name: 'Git Repositories' })).toBeTruthy();
  expect(screen.getByRole('heading', { name: 'Local Folders' })).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: 'Search Notes' }));
  expect(screen.getByRole('dialog').id).toBe('desktop-source-search-dialog');
  fireEvent.click(screen.getByRole('button', { name: 'Tools' }));
  expect(onOpenTools).toHaveBeenCalledOnce();
});

it('toggles each section create button between open and close', async () => {
  const user = userEvent.setup();
  request.mockImplementation(() => Response.json([]));
  gitRequest.mockImplementation(() => Response.json({ git_available: true, sources: [] }));
  render(<DesktopFolders />);
  await screen.findByText('No local folders configured yet.');
  await screen.findByText('No Git repositories configured yet.');
  await user.click(screen.getByRole('button', { name: 'Add Git Repository' }));
  expect(screen.getByLabelText('Git URL')).toBeTruthy();
  await user.click(screen.getByRole('button', { name: 'Close Add Git Repository' }));
  expect(screen.queryByLabelText('Git URL')).toBeNull();
  expect(screen.getByText('No Git repositories configured yet.')).toBeTruthy();
});

it('lists git sources and retries authentication with an in-memory token', async () => {
  let refreshes = 0;
  request.mockImplementation(async (url) => {
    if (url === '/desktop/folders') return Response.json([]);
    if (url === '/desktop/git/repo/refresh') {
      refreshes++;
      return refreshes === 1
        ? Response.json({ detail: 'Unauthorized' }, { status: 401 })
        : Response.json({ id: 'repo' });
    }
    throw new Error(`Unexpected request ${url}`);
  });
  gitRequest.mockImplementation(() =>
    Response.json({ git_available: true, sources: [repository] }),
  );
  render(<DesktopFolders />);
  fireEvent.click(await screen.findByRole('button', { name: 'Pull and re-index Repository' }));
  fireEvent.change(await screen.findByLabelText('Personal access token'), {
    target: { value: 'secret' },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Fetch with token' }));
  await vi.waitFor(() =>
    expect(request).toHaveBeenCalledWith(
      '/desktop/git/repo/refresh',
      expect.objectContaining({ body: JSON.stringify({ git_token: 'secret' }) }),
    ),
  );
});

it('keeps known Git sources when refresh fails and retries without claiming Git is missing', async () => {
  request.mockImplementation(async (url) => {
    if (url === '/desktop/folders') return Response.json([]);
    if (url === '/desktop/git/repo/refresh') return Response.json({ id: 'repo' });
    throw new Error(`Unexpected request ${url}`);
  });
  gitRequest
    .mockImplementationOnce(() => Response.json({ git_available: true, sources: [repository] }))
    .mockRejectedValueOnce(new Error('offline'))
    .mockImplementation(() => Response.json({ git_available: true, sources: [repository] }));
  render(<DesktopFolders />);
  fireEvent.click(await screen.findByRole('button', { name: 'Pull and re-index Repository' }));
  expect(await screen.findByText('Could not refresh Git repositories.')).toBeTruthy();
  expect(screen.getByRole('button', { name: 'Pull and re-index Repository' })).toBeTruthy();
  expect(screen.getByRole('button', { name: 'Add Git Repository' })).toBeTruthy();
  expect(
    (screen.getByRole('button', { name: 'Add Git Repository' }) as HTMLButtonElement).disabled,
  ).toBe(false);
  fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
  await vi.waitFor(() =>
    expect(screen.queryByText('Could not refresh Git repositories.')).toBeNull(),
  );
});

it('disables Add Git Repository when Git is missing while keeping existing repositories', async () => {
  request.mockImplementation(async (url) => {
    if (url === '/desktop/folders') return Response.json([]);
    throw new Error(`Unexpected request ${url}`);
  });
  gitRequest.mockImplementation(() =>
    Response.json({ git_available: false, sources: [repository] }),
  );
  render(<DesktopFolders />);
  expect(await screen.findByRole('button', { name: 'Pull and re-index Repository' })).toBeTruthy();
  const add = screen.getByRole('button', { name: 'Add Git Repository' }) as HTMLButtonElement;
  expect(add.disabled).toBe(true);
  expect(add.getAttribute('aria-describedby')).toBe('desktop-git-missing-notice');
  expect(document.getElementById('desktop-git-missing-notice')?.textContent).toContain(
    'Git 2.31 or later is not installed',
  );
});

it('allows the Git wizard while availability is still unknown', async () => {
  request.mockImplementation(() => Response.json([]));
  gitRequest.mockReturnValue(new Promise(() => {}));
  render(<DesktopFolders />);
  fireEvent.click(screen.getByRole('button', { name: 'Add Git Repository' }));
  expect(screen.getByLabelText('Git URL')).toBeTruthy();
  expect(screen.queryByText(/Git is not installed/)).toBeNull();
});

it('discards an open folder draft on unmount and focuses its heading', async () => {
  request.mockImplementation(async (url) => {
    if (url === '/desktop/folders') return Response.json([]);
    if (url === '/desktop/indexer/drafts/draft/analyze') return new Promise(() => {});
    if (url === '/desktop/indexer/drafts/draft') return Response.json({ ok: true });
    throw new Error(`Unexpected request ${url}`);
  });
  vi.mocked(invoke).mockResolvedValueOnce({ draft_id: 'draft', label: 'Notes' });
  const { unmount } = render(<DesktopFolders />);
  fireEvent.click(screen.getByRole('button', { name: 'Add Local Folder' }));
  const heading = await screen.findByRole('heading', { name: 'Checking Notes…' });
  expect(document.activeElement).toBe(heading);
  expect(screen.getByRole('button', { name: 'Close Add Local Folder' })).toBeTruthy();
  unmount();
  await vi.waitFor(() =>
    expect(request).toHaveBeenCalledWith(
      '/desktop/indexer/drafts/draft',
      expect.objectContaining({ method: 'DELETE' }),
    ),
  );
});

it('reviews a folder draft before starting indexing', async () => {
  const result = { ...draftReview, warnings: ['Network folder'] };
  request.mockImplementation(async (url) => {
    if (url === '/desktop/folders') return Response.json([]);
    if (url === '/desktop/indexer/drafts/draft/analyze') return Response.json(result);
    if (url === '/desktop/indexer/drafts/draft/start') return Response.json({ id: 'abc' });
    throw new Error(`Unexpected request ${url}`);
  });
  vi.mocked(invoke).mockResolvedValueOnce({ draft_id: 'draft', label: 'Notes' });
  render(<DesktopFolders />);
  fireEvent.click(screen.getByRole('button', { name: 'Add Local Folder' }));
  expect(await screen.findByRole('heading', { name: 'Analysis Results for: Notes' })).toBeTruthy();
  expect(screen.getByText('Network folder')).toBeTruthy();
  fireEvent.click(screen.getByLabelText('Include code files'));
  const start = screen.getByRole('button', { name: 'Start Indexing' }) as HTMLButtonElement;
  expect(start.disabled).toBe(true);
  fireEvent.click(screen.getAllByRole('button', { name: 'Re-analyze' })[0]);
  await vi.waitFor(() => expect(start.disabled).toBe(false));
  fireEvent.click(start);
  await vi.waitFor(() =>
    expect(request).toHaveBeenCalledWith(
      '/desktop/indexer/drafts/draft/start',
      expect.objectContaining({ method: 'POST' }),
    ),
  );
  await vi.waitFor(() =>
    expect(
      (screen.getByRole('button', { name: 'Add Local Folder' }) as HTMLButtonElement).disabled,
    ).toBe(false),
  );
});

it('discards a draft while analysis is pending and ignores the late response', async () => {
  let finish!: (response: Response) => void;
  request.mockImplementation(async (url) => {
    if (url === '/desktop/folders') return Response.json([]);
    if (url === '/desktop/indexer/drafts/draft/analyze')
      return new Promise<Response>((resolve) => {
        finish = resolve;
      });
    if (url === '/desktop/indexer/drafts/draft') return Response.json({ ok: true });
    throw new Error(`Unexpected request ${url}`);
  });
  vi.mocked(invoke).mockResolvedValueOnce({ draft_id: 'draft', label: 'Notes' });
  render(<DesktopFolders />);
  fireEvent.click(screen.getByRole('button', { name: 'Add Local Folder' }));
  await screen.findByText('Checking Notes…');
  fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
  await act(async () => finish(Response.json(draftReview)));
  expect(screen.queryByText('Analysis Results for: Notes')).toBeNull();
  expect(screen.getByRole('button', { name: 'Add Local Folder' })).toBeTruthy();
  expect(request).toHaveBeenCalledWith(
    '/desktop/indexer/drafts/draft',
    expect.objectContaining({ method: 'DELETE' }),
  );
});

it('applies suggested exclusions and requires a new review while blocking over-limit drafts', async () => {
  const analysis = {
    ...draftReview,
    over_limit: true,
    warnings: ['Network folder', 'Large folder'],
    suggested_exclusions: ['node_modules/**'],
  };
  request.mockImplementation(async (url) => {
    if (url === '/desktop/folders') return Response.json([]);
    if (url === '/desktop/indexer/drafts/draft/analyze') return Response.json(analysis);
    throw new Error(`Unexpected request ${url}`);
  });
  vi.mocked(invoke).mockResolvedValueOnce({ draft_id: 'draft', label: 'Notes' });
  render(<DesktopFolders />);
  fireEvent.click(screen.getByRole('button', { name: 'Add Local Folder' }));
  expect(await screen.findByText('Network folder')).toBeTruthy();
  expect(screen.getByText('Large folder')).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: /Apply All/i }));
  expect(
    (screen.getByRole('button', { name: 'Start Indexing' }) as HTMLButtonElement).disabled,
  ).toBe(true);
  fireEvent.click(screen.getAllByRole('button', { name: 'Re-analyze' })[0]);
  await vi.waitFor(() =>
    expect(request).toHaveBeenLastCalledWith(
      '/desktop/indexer/drafts/draft/analyze',
      expect.objectContaining({
        body: expect.stringContaining('"exclude_patterns":["node_modules/**"]'),
      }),
    ),
  );
  expect(
    (screen.getByRole('button', { name: 'Start Indexing' }) as HTMLButtonElement).disabled,
  ).toBe(true);
});

it('starts a git wizard and announces the changed selection', async () => {
  gitRequest.mockImplementation(() => Response.json({ git_available: true, sources: [] }));
  request.mockImplementation(async (url) => {
    if (url === '/desktop/folders') return Response.json([]);
    if (url === '/desktop/indexer/git-drafts/analyze')
      return Response.json({ ...draftReview, draft_id: 'gitdraft' });
    if (url === '/desktop/indexer/git-drafts/gitdraft/start') return Response.json({ id: 'repo' });
    throw new Error(`Unexpected request ${url}`);
  });
  const changed = vi.fn();
  window.addEventListener('ragtime-desktop-tools-changed', changed);
  try {
    render(<DesktopFolders />);
    await screen.findByText('No Git repositories configured yet.');
    fireEvent.click(screen.getByRole('button', { name: 'Add Git Repository' }));
    fireEvent.change(screen.getByLabelText('Git URL'), {
      target: { value: 'https://example.com/repo.git' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Analyze Repository' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Start Indexing' }));
    await vi.waitFor(() => expect(changed).toHaveBeenCalledOnce());
    expect(screen.queryByLabelText('Git URL')).toBeNull();
  } finally {
    window.removeEventListener('ragtime-desktop-tools-changed', changed);
  }
});

it('edits a Git repository from its card and returns on cancel', async () => {
  const user = userEvent.setup();
  gitRequest.mockImplementation(() =>
    Response.json({ git_available: true, sources: [repository] }),
  );
  request.mockImplementation(async (url) => {
    if (url === '/desktop/folders') return Response.json([]);
    throw new Error(`Unexpected request ${url}`);
  });
  render(<DesktopFolders />);
  await user.click(await screen.findByRole('button', { name: 'Edit Repository' }));
  expect(screen.getByRole('heading', { name: 'Edit Repository' })).toBeTruthy();
  expect(screen.getByRole('button', { name: 'Close Edit Repository' })).toBeTruthy();
  expect(screen.queryByRole('button', { name: 'Pull and re-index Repository' })).toBeNull();
  await user.click(screen.getByRole('button', { name: 'Cancel' }));
  expect(await screen.findByRole('button', { name: 'Pull and re-index Repository' })).toBeTruthy();
});

it('removes a Git repository after the inline confirmation', async () => {
  const user = userEvent.setup();
  gitRequest
    .mockImplementationOnce(() => Response.json({ git_available: true, sources: [repository] }))
    .mockImplementation(() => Response.json({ git_available: true, sources: [] }));
  request.mockImplementation(async (url) => {
    if (url === '/desktop/folders') return Response.json([]);
    if (url === '/desktop/git/repo') return new Response();
    throw new Error(`Unexpected request ${url}`);
  });
  render(<DesktopFolders />);
  await user.click(await screen.findByRole('button', { name: 'Remove Repository' }));
  expect(screen.getByText(/not the remote repository/i)).toBeTruthy();
  await user.click(screen.getByRole('button', { name: 'Remove repository' }));
  expect(request).toHaveBeenCalledWith(
    '/desktop/git/repo',
    expect.objectContaining({ method: 'DELETE' }),
  );
  await screen.findByText('No Git repositories configured yet.');
});

it('reviews a selected draft and does not reload on picker cancellation', async () => {
  const user = userEvent.setup();
  request
    .mockResolvedValueOnce(Response.json([]))
    .mockResolvedValueOnce(Response.json(draftReview))
    .mockResolvedValueOnce(Response.json({ id: 'abc' }))
    .mockResolvedValueOnce(Response.json([folder]));
  vi.mocked(invoke)
    .mockResolvedValueOnce(null)
    .mockResolvedValueOnce({ draft_id: 'draft', label: 'Notes' });
  render(<DesktopFolders />);
  const add = await screen.findByRole('button', { name: 'Add Local Folder' });
  await user.click(add);
  expect(invoke).toHaveBeenCalledWith('desktop_pick_folder_draft', { launchId: 'active' });
  expect(request).toHaveBeenCalledTimes(1);
  await user.click(add);
  await user.click(await screen.findByRole('button', { name: 'Start Indexing' }));
  await screen.findByRole('button', { name: 'Remove Notes' });
});

it('edits a local folder from its card and saves with an explicit rescan', async () => {
  const user = userEvent.setup();
  request
    .mockResolvedValueOnce(
      Response.json([{ ...folder, search_mode: 'hybrid', include_code: true }]),
    )
    .mockResolvedValueOnce(new Response())
    .mockResolvedValueOnce(Response.json([{ ...folder, search_mode: 'text' }]));
  render(<DesktopFolders />);
  await user.click(await screen.findByRole('button', { name: 'Edit Notes' }));
  expect(screen.getByRole('heading', { name: 'Edit Notes' })).toBeTruthy();
  const mode = screen.getByLabelText('Search mode') as HTMLSelectElement;
  expect(mode.value).toBe('hybrid');
  await user.selectOptions(mode, 'text');
  await user.click(screen.getByLabelText('Include code files'));
  expect(request).toHaveBeenCalledTimes(1);
  await user.click(screen.getByRole('button', { name: 'Save & rescan' }));
  expect(request).toHaveBeenCalledWith(
    '/desktop/folders/abc/scan',
    expect.objectContaining({
      method: 'POST',
      body: JSON.stringify({
        search_mode: 'text',
        include_code: false,
        file_patterns: [],
        exclude_patterns: [],
      }),
    }),
  );
  await screen.findByRole('button', { name: 'Re-Index Notes' });
});

it('polls once per second during a scan and stops after cancellation', async () => {
  vi.useFakeTimers();
  const scanning = { ...folder, state: 'scanning', total: 5 };
  request
    .mockResolvedValueOnce(Response.json([folder]))
    .mockResolvedValueOnce(new Response())
    .mockResolvedValueOnce(Response.json([scanning]))
    .mockResolvedValueOnce(Response.json([{ ...scanning, processed: 3 }]))
    .mockResolvedValueOnce(new Response())
    .mockResolvedValueOnce(Response.json([folder]));
  await act(async () => {
    render(<DesktopFolders />);
  });
  await act(async () => {
    click(/Re-Index Notes/);
  });
  expect(request).toHaveBeenCalledWith('/desktop/folders/abc/scan', {
    method: 'POST',
  });
  await act(() => vi.advanceTimersByTimeAsync(999));
  expect(request).toHaveBeenCalledTimes(3);
  await act(() => vi.advanceTimersByTimeAsync(1));
  expect(screen.getByText(/3 of 5/)).toBeTruthy();
  await act(async () => {
    click(/Cancel scan/);
  });
  expect(request).toHaveBeenCalledWith('/desktop/folders/abc/cancel', {
    method: 'POST',
  });
  await act(() => vi.advanceTimersByTimeAsync(3000));
  expect(request).toHaveBeenCalledTimes(6);
});

it('searches one source from its card and previews a match, closing with Escape', async () => {
  const user = userEvent.setup();
  request
    .mockResolvedValueOnce(Response.json([folder]))
    .mockResolvedValueOnce(Response.json([hit]))
    .mockResolvedValueOnce(Response.json({ content: '<img src=x>' }));
  render(<DesktopFolders />);
  const trigger = await screen.findByRole('button', { name: 'Search Notes' });
  await user.click(trigger);
  const dialog = await screen.findByRole('dialog');
  expect(dialog.id).toBe('desktop-source-search-dialog');
  expect(
    (within(dialog).getByRole('combobox', { name: 'Source' }) as HTMLSelectElement).value,
  ).toBe('folder:abc');
  await user.type(within(dialog).getByRole('searchbox', { name: 'Search files' }), 'draft{Enter}');
  expect(request).toHaveBeenCalledWith(
    '/desktop/folders/search',
    expect.objectContaining({
      method: 'POST',
      body: JSON.stringify({ query: 'draft', grant_id: 'abc' }),
    }),
  );
  await user.click(await within(dialog).findByRole('button', { name: /draft.txt/ }));
  expect(await within(dialog).findByText('<img src=x>')).toBeTruthy();
  expect(request).toHaveBeenCalledWith(
    '/desktop/folders/preview',
    expect.objectContaining({
      method: 'POST',
      body: JSON.stringify({ path: 'draft.txt', grant_id: 'abc' }),
    }),
  );
  await user.keyboard('{Escape}');
  expect(screen.queryByRole('dialog')).toBeNull();
  await vi.waitFor(() => expect(document.activeElement).toBe(trigger));
});

it('ignores a late preview after the search dialog closes', async () => {
  const user = userEvent.setup();
  let finish!: (response: Response) => void;
  const pending = new Promise<Response>((resolve) => {
    finish = resolve;
  });
  request
    .mockResolvedValueOnce(Response.json([folder]))
    .mockResolvedValueOnce(Response.json([hit]))
    .mockReturnValueOnce(pending)
    .mockResolvedValueOnce(Response.json(draftReview))
    .mockResolvedValueOnce(Response.json({ id: 'abc' }))
    .mockResolvedValueOnce(Response.json([folder]));
  vi.mocked(invoke).mockResolvedValueOnce({ draft_id: 'draft', label: 'Notes' });
  render(<DesktopFolders />);
  await user.click(await screen.findByRole('button', { name: 'Search Notes' }));
  const dialog = await screen.findByRole('dialog');
  await user.type(within(dialog).getByRole('searchbox'), 'draft{Enter}');
  await user.click(await within(dialog).findByRole('button', { name: /draft.txt/ }));
  await user.keyboard('{Escape}');
  await user.click(screen.getByRole('button', { name: 'Add Local Folder' }));
  await user.click(await screen.findByRole('button', { name: 'Start Indexing' }));
  await act(async () => finish(Response.json({ content: 'late preview' })));
  expect(screen.queryByText('late preview')).toBeNull();
  expect(screen.queryByText('excerpt')).toBeNull();
});

it('ignores a late search after the dialog closes and a draft starts', async () => {
  const user = userEvent.setup();
  let finish!: (response: Response) => void;
  const pending = new Promise<Response>((resolve) => {
    finish = resolve;
  });
  request
    .mockResolvedValueOnce(Response.json([folder]))
    .mockReturnValueOnce(pending)
    .mockResolvedValueOnce(Response.json(draftReview))
    .mockResolvedValueOnce(Response.json({ id: 'abc' }))
    .mockResolvedValueOnce(Response.json([folder]));
  vi.mocked(invoke).mockResolvedValueOnce({ draft_id: 'draft', label: 'Notes' });
  render(<DesktopFolders />);
  await user.click(await screen.findByRole('button', { name: 'Search Notes' }));
  const dialog = await screen.findByRole('dialog');
  await user.type(within(dialog).getByRole('searchbox'), 'draft{Enter}');
  await user.keyboard('{Escape}');
  await user.click(screen.getByRole('button', { name: 'Add Local Folder' }));
  await user.click(await screen.findByRole('button', { name: 'Start Indexing' }));
  await act(async () => finish(Response.json([hit])));
  expect(screen.queryByText('excerpt')).toBeNull();
});

it('clears search results and preview when polling discovers a source must be selected again', async () => {
  vi.useFakeTimers();
  const scanning = { ...folder, state: 'scanning' };
  request
    .mockResolvedValueOnce(Response.json([scanning]))
    .mockResolvedValueOnce(Response.json([hit]))
    .mockResolvedValueOnce(Response.json({ content: 'preview content' }))
    .mockResolvedValueOnce(Response.json([reselect]));
  await act(async () => {
    render(<DesktopFolders />);
  });
  fireEvent.click(screen.getByRole('button', { name: 'Search Notes' }));
  const dialog = screen.getByRole('dialog');
  fireEvent.change(within(dialog).getByRole('searchbox'), { target: { value: 'draft' } });
  await act(async () => {
    fireEvent.submit(within(dialog).getByRole('search'));
  });
  await act(async () => {
    fireEvent.click(within(dialog).getByRole('button', { name: /draft.txt/ }));
  });
  expect(within(dialog).getByText('preview content')).toBeTruthy();
  await act(() => vi.advanceTimersByTimeAsync(1000));
  expect(screen.queryByText('excerpt')).toBeNull();
  expect(screen.queryByText('preview content')).toBeNull();
});

it('lists a source that must be selected again as unavailable in the search scope', async () => {
  const user = userEvent.setup();
  const stale = { ...folder, id: 'old', label: 'Old', state: 'reselect', error: reselectError };
  request.mockResolvedValueOnce(Response.json([folder, stale]));
  render(<DesktopFolders />);
  await user.click(await screen.findByRole('button', { name: 'Search Notes' }));
  const dialog = await screen.findByRole('dialog');
  const option = within(dialog).getByRole('option', { name: 'Old (select again)' });
  expect((option as HTMLOptionElement).disabled).toBe(true);
  expect(
    (within(dialog).getByRole('combobox', { name: 'Source' }) as HTMLSelectElement).value,
  ).toBe('folder:abc');
});

it('removes a local folder after inline confirmation and keeps it when cancelled', async () => {
  const user = userEvent.setup();
  request
    .mockResolvedValueOnce(Response.json([folder]))
    .mockResolvedValueOnce(new Response())
    .mockResolvedValueOnce(Response.json([]));
  render(<DesktopFolders />);
  await user.click(await screen.findByRole('button', { name: 'Remove Notes' }));
  expect(screen.getByText(/past messages.*backups/i)).toBeTruthy();
  await user.click(screen.getByRole('button', { name: 'Keep folder' }));
  expect(request).toHaveBeenCalledTimes(1);
  await user.click(screen.getByRole('button', { name: 'Remove Notes' }));
  await user.click(screen.getByRole('button', { name: 'Remove folder' }));
  expect(request).toHaveBeenCalledWith('/desktop/folders/abc', {
    method: 'DELETE',
  });
  await screen.findByText('No local folders configured yet.');
});

it('lets keyboard users dismiss removal from the trigger without revoking access', async () => {
  const user = userEvent.setup();
  request.mockResolvedValueOnce(Response.json([folder]));
  render(<DesktopFolders />);
  const remove = await screen.findByRole('button', { name: 'Remove Notes' });
  remove.focus();
  await user.keyboard('{Enter}');
  expect(screen.getByRole('button', { name: 'Remove folder' })).toBeTruthy();
  await user.keyboard('{Escape}');
  expect(screen.queryByRole('button', { name: 'Remove folder' })).toBeNull();
  expect(document.activeElement).toBe(remove);
  await user.keyboard('{Enter}{Enter}');
  expect(screen.queryByRole('button', { name: 'Remove folder' })).toBeNull();
  expect(request).toHaveBeenCalledTimes(1);
});

it('offers recovery for a failed folder list and reports unsuccessful searches', async () => {
  const user = userEvent.setup();
  request
    .mockResolvedValueOnce(new Response(null, { status: 503 }))
    .mockResolvedValueOnce(Response.json([folder]))
    .mockResolvedValueOnce(new Response(null, { status: 403 }));
  render(<DesktopFolders />);
  expect(await screen.findByText('Could not refresh local folders.')).toBeTruthy();
  click(/Retry/);
  await user.click(await screen.findByRole('button', { name: 'Search Notes' }));
  const dialog = await screen.findByRole('dialog');
  await user.type(within(dialog).getByRole('searchbox'), 'query{Enter}');
  expect(request.mock.calls[2][1]?.body).toBe(JSON.stringify({ query: 'query', grant_id: 'abc' }));
  expect((await within(dialog).findByRole('alert')).textContent).toBe(
    'Search failed. Check the source status and try again.',
  );
});

it('keeps a folder that must be selected again and links its button to the server error', async () => {
  request.mockResolvedValueOnce(Response.json([reselect]));
  render(<DesktopFolders />);
  const select = await screen.findByRole('button', {
    name: 'Select again: Notes',
  });
  const describedBy = select.getAttribute('aria-describedby') ?? '';
  expect(document.getElementById(describedBy)?.textContent).toBe(reselectError);
  expect(screen.queryByText(/processed/)).toBeNull();
  expect(screen.queryByRole('button', { name: 'Re-Index Notes' })).toBeNull();
  expect(screen.queryByRole('button', { name: 'Search Notes' })).toBeNull();
  expect(screen.queryByRole('button', { name: 'Edit Notes' })).toBeNull();
  expect(screen.getByRole('button', { name: 'Remove Notes' })).toBeTruthy();
  expect(screen.queryByRole('alert')).toBeNull();
});

it('selects a folder again through the native picker and reloads without starting a scan', async () => {
  const user = userEvent.setup();
  request
    .mockResolvedValueOnce(Response.json([reselect]))
    .mockResolvedValueOnce(Response.json([folder]));
  vi.mocked(invoke).mockResolvedValueOnce(true);
  render(<DesktopFolders />);
  await user.click(await screen.findByRole('button', { name: 'Select again: Notes' }));
  expect(invoke).toHaveBeenCalledWith('desktop_pick_folder', {
    launchId: 'active',
  });
  const rescan = await screen.findByRole('button', { name: 'Re-Index Notes' });
  expect((await screen.findByText('Folder list updated.')).getAttribute('role')).toBe('status');
  expect(request.mock.calls.map(([url]) => url)).toEqual(['/desktop/folders', '/desktop/folders']);
  expect(document.activeElement).toBe(rescan);
});

it('leaves a folder unchanged when the picker is cancelled or selection fails', async () => {
  const user = userEvent.setup();
  request.mockResolvedValueOnce(Response.json([reselect]));
  vi.mocked(invoke).mockResolvedValueOnce(false).mockRejectedValueOnce(new Error('denied'));
  render(<DesktopFolders />);
  const select = await screen.findByRole('button', {
    name: 'Select again: Notes',
  });
  await user.click(select);
  expect(request).toHaveBeenCalledTimes(1);
  expect(screen.queryByRole('alert')).toBeNull();
  expect(document.activeElement).toBe(select);
  await user.click(select);
  expect((await screen.findByRole('alert')).textContent).toBe(
    'Could not select Notes again. Check access and try again.',
  );
  expect(document.activeElement).toBe(select);
  expect(request).toHaveBeenCalledTimes(1);
});

it.each([
  {
    next: [reselect, { ...folder, id: 'new', label: 'Other' }],
    role: 'status',
    message: 'Folder list updated.',
  },
  {
    next: [reselect],
    role: 'status',
    message: 'Folder list updated.',
  },
])('reports an unresolved selection and restores focus', async ({ next, role, message }) => {
  request
    .mockResolvedValueOnce(Response.json([reselect]))
    .mockResolvedValueOnce(Response.json(next));
  vi.mocked(invoke).mockResolvedValueOnce(true);
  render(<DesktopFolders />);
  await userEvent.setup().click(await screen.findByRole('button', { name: 'Select again: Notes' }));
  expect((await screen.findByText(message)).getAttribute('role')).toBe(role);
  expect(document.activeElement?.id).toBe('desktop-folder-action-abc');
});

it('uses the fallback reason and retains removal and other state errors', async () => {
  const user = userEvent.setup();
  const unavailable = { ...reselect, error: '' };
  const failed = {
    ...folder,
    id: 'bad',
    label: 'Bad',
    state: 'error',
    error: 'Scan failed',
  };
  request.mockResolvedValueOnce(Response.json([unavailable, failed]));
  render(<DesktopFolders />);
  const select = await screen.findByRole('button', {
    name: 'Select again: Notes',
  });
  expect(document.getElementById(select.getAttribute('aria-describedby')!)?.textContent).toBe(
    reselectError,
  );
  expect(screen.getByRole('alert').textContent).toBe('Scan failed');
  expect(screen.getByRole('button', { name: 'Re-Index Bad' })).toBeTruthy();
  await user.click(screen.getByRole('button', { name: 'Remove Notes' }));
  request.mockResolvedValueOnce(new Response()).mockResolvedValueOnce(Response.json([failed]));
  await user.click(screen.getByRole('button', { name: 'Remove folder' }));
  expect(request).toHaveBeenCalledWith('/desktop/folders/abc', {
    method: 'DELETE',
  });
});

it('keeps a mounted action status live region as its message changes', async () => {
  request
    .mockResolvedValueOnce(Response.json([reselect]))
    .mockResolvedValueOnce(Response.json([folder]));
  vi.mocked(invoke).mockResolvedValueOnce(true);
  render(<DesktopFolders />);
  const status = document.getElementById('desktop-folder-action-status');
  expect(status?.getAttribute('role')).toBe('status');
  expect(status?.textContent).toBe('');
  await userEvent.setup().click(await screen.findByRole('button', { name: 'Select again: Notes' }));
  expect(document.getElementById('desktop-folder-action-status')).toBe(status);
  expect(status?.textContent).toBe('Folder list updated.');
});

it('offers list retry when the picker succeeds but refreshing fails', async () => {
  request
    .mockResolvedValueOnce(Response.json([reselect]))
    .mockResolvedValueOnce(new Response(null, { status: 503 }))
    .mockResolvedValueOnce(Response.json([folder]));
  vi.mocked(invoke).mockResolvedValueOnce(true);
  const user = userEvent.setup();
  render(<DesktopFolders />);
  await user.click(await screen.findByRole('button', { name: 'Select again: Notes' }));
  expect((await screen.findByRole('alert')).textContent).toContain(
    'Could not refresh local folders',
  );
  expect(screen.queryByText(/Could not select/)).toBeNull();
  await user.click(screen.getByRole('button', { name: 'Retry' }));
  await screen.findByRole('button', { name: 'Re-Index Notes' });
});

it('ignores an older in-flight poll after a successful selection', async () => {
  vi.useFakeTimers();
  let finish!: (response: Response) => void;
  const pending = new Promise<Response>((resolve) => {
    finish = resolve;
  });
  const scanning = {
    ...folder,
    id: 'other',
    label: 'Other',
    state: 'scanning',
  };
  request
    .mockResolvedValueOnce(Response.json([reselect, scanning]))
    .mockReturnValueOnce(pending)
    .mockResolvedValueOnce(Response.json([folder]));
  vi.mocked(invoke).mockResolvedValueOnce(true);
  await act(async () => {
    render(<DesktopFolders />);
  });
  await act(() => vi.advanceTimersByTimeAsync(1000));
  await act(async () => {
    click(/Select again: Notes/);
  });
  expect(screen.getByRole('button', { name: 'Re-Index Notes' })).toBeTruthy();
  await act(async () => {
    finish(Response.json([reselect, scanning]));
  });
  expect(screen.getByRole('button', { name: 'Re-Index Notes' })).toBeTruthy();
});

it('does not steal focus when the user moves it while the picker is open', async () => {
  let finish!: (chosen: boolean) => void;
  vi.mocked(invoke).mockReturnValueOnce(
    new Promise((resolve) => {
      finish = resolve;
    }),
  );
  request
    .mockResolvedValueOnce(Response.json([reselect]))
    .mockResolvedValueOnce(Response.json([folder]));
  const user = userEvent.setup();
  render(<DesktopFolders onOpenTools={vi.fn()} />);
  await user.click(await screen.findByRole('button', { name: 'Select again: Notes' }));
  const tools = screen.getByRole('button', { name: 'Tools' });
  tools.focus();
  await act(async () => finish(true));
  expect(document.activeElement).toBe(tools);
});

it('focuses Add Local Folder when the picker row disappears and focus was lost', async () => {
  request.mockResolvedValueOnce(Response.json([reselect])).mockResolvedValueOnce(Response.json([]));
  vi.mocked(invoke).mockResolvedValueOnce(true);
  render(<DesktopFolders />);
  await userEvent.setup().click(await screen.findByRole('button', { name: 'Select again: Notes' }));
  await vi.waitFor(() =>
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Add Local Folder' })),
  );
});

it('restores Add Local Folder after picker cancellation when focus is lost', async () => {
  let finish!: (chosen: boolean) => void;
  vi.mocked(invoke).mockReturnValueOnce(
    new Promise((resolve) => {
      finish = resolve;
    }),
  );
  request.mockResolvedValueOnce(Response.json([folder]));
  const user = userEvent.setup();
  render(<DesktopFolders />);
  const add = await screen.findByRole('button', { name: 'Add Local Folder' });
  await user.click(add);
  add.blur();
  await act(async () => finish(false));
  expect(document.activeElement).toBe(add);
});

it('says when the file window could not open while adding a folder', async () => {
  const user = userEvent.setup();
  request.mockResolvedValueOnce(Response.json([folder]));
  vi.mocked(invoke).mockRejectedValueOnce('Could not open the file picker');
  render(<DesktopFolders />);
  await user.click(await screen.findByRole('button', { name: 'Add Local Folder' }));
  expect((await screen.findByRole('alert')).textContent).toBe(pickerUnavailable);
});

it('surfaces a specific folder draft picker error', async () => {
  request.mockResolvedValue(Response.json([folder]));
  vi.mocked(invoke).mockRejectedValueOnce(new Error('Network drives cannot be pinned safely.'));
  render(<DesktopFolders />);
  await userEvent.setup().click(await screen.findByRole('button', { name: 'Add Local Folder' }));
  expect((await screen.findByRole('alert')).textContent).toBe(
    'Network drives cannot be pinned safely.',
  );
});

it('shows a plain string picker rejection as the message and stays quiet on cancel', async () => {
  const user = userEvent.setup();
  request.mockResolvedValueOnce(Response.json([folder]));
  vi.mocked(invoke).mockResolvedValueOnce(false).mockRejectedValueOnce('Some other native error');
  render(<DesktopFolders />);
  const add = await screen.findByRole('button', { name: 'Add Local Folder' });
  await user.click(add);
  expect(screen.queryByRole('alert')).toBeNull();
  await user.click(add);
  expect((await screen.findByRole('alert')).textContent).toBe('Some other native error');
});

it('renders a plain string rejection from Tauri as the exact alert message', async () => {
  const message =
    'Network drives cannot be pinned safely on Windows. Copy the files you need to a local folder, or index a Git repository.';
  request.mockResolvedValueOnce(Response.json([folder]));
  vi.mocked(invoke).mockRejectedValueOnce(message);
  render(<DesktopFolders />);
  await userEvent.setup().click(await screen.findByRole('button', { name: 'Add Local Folder' }));
  expect((await screen.findByRole('alert')).textContent).toBe(message);
});

it('uses the generic add message for an empty or multiline string rejection', async () => {
  const user = userEvent.setup();
  request.mockResolvedValueOnce(Response.json([folder]));
  vi.mocked(invoke).mockRejectedValueOnce('line one\nstack trace here');
  render(<DesktopFolders />);
  await user.click(await screen.findByRole('button', { name: 'Add Local Folder' }));
  expect((await screen.findByRole('alert')).textContent).toBe(
    'Could not add the folder. Check access and try again.',
  );
});

it('says when the file window could not open while selecting again', async () => {
  const user = userEvent.setup();
  request.mockResolvedValueOnce(Response.json([reselect]));
  vi.mocked(invoke).mockRejectedValueOnce('Could not open the file picker');
  render(<DesktopFolders />);
  await user.click(await screen.findByRole('button', { name: 'Select again: Notes' }));
  expect((await screen.findByRole('alert')).textContent).toBe(pickerUnavailable);
  expect(request).toHaveBeenCalledTimes(1);
});

it('keeps a newer Retry result when an older refresh after selecting arrives late', async () => {
  const user = userEvent.setup();
  let finishRefresh: (response: Response) => void = () => {};
  request
    .mockResolvedValueOnce(Response.json([reselect]))
    .mockResolvedValueOnce(new Response(null, { status: 503 }))
    .mockReturnValueOnce(new Promise((resolve) => (finishRefresh = resolve)))
    .mockResolvedValueOnce(Response.json([folder]));
  vi.mocked(invoke).mockResolvedValue(true);
  render(<DesktopFolders />);
  await user.click(await screen.findByRole('button', { name: 'Select again: Notes' }));
  const retry = await screen.findByRole('button', { name: 'Retry' });
  await user.click(screen.getByRole('button', { name: 'Select again: Notes' }));
  await user.click(retry);
  await screen.findByRole('button', { name: 'Re-Index Notes' });
  await act(async () => finishRefresh(Response.json([reselect])));
  expect(screen.getByRole('button', { name: 'Re-Index Notes' })).toBeTruthy();
  expect(screen.queryByRole('button', { name: 'Select again: Notes' })).toBeNull();
  expect(screen.queryByRole('alert')).toBeNull();
});

it('keeps a newer Retry result when an older refresh after selecting fails late', async () => {
  const user = userEvent.setup();
  let failRefresh: (error: Error) => void = () => {};
  request
    .mockResolvedValueOnce(Response.json([reselect]))
    .mockResolvedValueOnce(new Response(null, { status: 503 }))
    .mockReturnValueOnce(new Promise((_, reject) => (failRefresh = reject)))
    .mockResolvedValueOnce(Response.json([folder]));
  vi.mocked(invoke).mockResolvedValue(true);
  render(<DesktopFolders />);
  await user.click(await screen.findByRole('button', { name: 'Select again: Notes' }));
  const retry = await screen.findByRole('button', { name: 'Retry' });
  await user.click(screen.getByRole('button', { name: 'Select again: Notes' }));
  await user.click(retry);
  await screen.findByRole('button', { name: 'Re-Index Notes' });
  await act(async () => failRefresh(new Error('late')));
  expect(screen.queryByRole('alert')).toBeNull();
  expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull();
});

it('keeps focus on the saved folder card while Save & rescan runs', async () => {
  const user = userEvent.setup();
  let scanning = false;
  request.mockImplementation(async (url) => {
    if (url === '/desktop/folders') {
      return Response.json([scanning ? { ...folder, state: 'scanning', total: 5 } : folder]);
    }
    if (url === '/desktop/folders/abc/scan') {
      scanning = true;
      return new Response();
    }
    throw new Error(`Unexpected request ${url}`);
  });
  render(<DesktopFolders />);
  await user.click(await screen.findByRole('button', { name: 'Edit Notes' }));
  await user.click(screen.getByRole('button', { name: 'Save & rescan' }));
  const card = document.getElementById('desktop-source-folder-abc');
  await vi.waitFor(() => expect(card?.contains(document.activeElement)).toBe(true));
  expect(document.activeElement).not.toBe(document.body);
  expect(
    (screen.getByRole('button', { name: 'Add Local Folder' }) as HTMLButtonElement).disabled,
  ).toBe(false);
});

it('shows a failed Git removal inside the Git section only', async () => {
  const user = userEvent.setup();
  gitRequest.mockImplementation(() =>
    Response.json({ git_available: true, sources: [repository] }),
  );
  request.mockImplementation(async (url) => {
    if (url === '/desktop/folders') return Response.json([folder]);
    if (url === '/desktop/git/repo') return new Response(null, { status: 500 });
    throw new Error(`Unexpected request ${url}`);
  });
  render(<DesktopFolders />);
  await user.click(await screen.findByRole('button', { name: 'Remove Repository' }));
  await user.click(screen.getByRole('button', { name: 'Remove repository' }));
  const gitSection = document.getElementById('desktop-git-sources') as HTMLElement;
  const folderSection = document.getElementById('desktop-local-folders') as HTMLElement;
  expect((await within(gitSection).findByRole('alert')).textContent).toBe(
    'Could not remove Repository. Try again.',
  );
  expect(within(folderSection).queryByRole('alert')).toBeNull();
});

it('closes the Git wizard with Escape pressed on its header toggle', async () => {
  gitRequest.mockImplementation(() => Response.json({ git_available: true, sources: [] }));
  request.mockImplementation(async (url) => {
    if (url === '/desktop/folders') return Response.json([]);
    throw new Error(`Unexpected request ${url}`);
  });
  render(<DesktopFolders />);
  fireEvent.click(await screen.findByRole('button', { name: 'Add Git Repository' }));
  expect(screen.getByLabelText('Git URL')).toBeTruthy();
  fireEvent.keyDown(screen.getByRole('button', { name: 'Close Add Git Repository' }), {
    key: 'Escape',
  });
  expect(screen.queryByLabelText('Git URL')).toBeNull();
});

it('discards a picked folder draft once under StrictMode when the panel unmounts', async () => {
  request.mockImplementation(async (url) => {
    if (url === '/desktop/folders') return Response.json([]);
    if (url === '/desktop/indexer/drafts/draft/analyze') return Response.json(draftReview);
    if (url === '/desktop/indexer/drafts/draft') return Response.json({ ok: true });
    throw new Error(`Unexpected request ${url}`);
  });
  vi.mocked(invoke).mockResolvedValueOnce({ draft_id: 'draft', label: 'Notes' });
  const user = userEvent.setup();
  const { unmount } = render(
    <StrictMode>
      <DesktopFolders />
    </StrictMode>,
  );
  await user.click(await screen.findByRole('button', { name: 'Add Local Folder' }));
  await screen.findByRole('heading', { name: 'Analysis Results for: Notes' });
  const discards = () =>
    request.mock.calls.filter(
      ([url, options]) => url === '/desktop/indexer/drafts/draft' && options?.method === 'DELETE',
    );
  expect(discards()).toHaveLength(0);
  unmount();
  await vi.waitFor(() => expect(discards()).toHaveLength(1));
});

it('disables the header close control while a folder start request is pending', async () => {
  request.mockImplementation(async (url) => {
    if (url === '/desktop/folders') return Response.json([]);
    if (url === '/desktop/indexer/drafts/draft/analyze') return Response.json(draftReview);
    if (url === '/desktop/indexer/drafts/draft/start') return new Promise<Response>(() => {});
    throw new Error(`Unexpected request ${url}`);
  });
  vi.mocked(invoke).mockResolvedValueOnce({ draft_id: 'draft', label: 'Notes' });
  render(
    <StrictMode>
      <DesktopFolders />
    </StrictMode>,
  );
  fireEvent.click(await screen.findByRole('button', { name: 'Add Local Folder' }));
  fireEvent.click(await screen.findByRole('button', { name: 'Start Indexing' }));
  await vi.waitFor(() =>
    expect(
      (screen.getByRole('button', { name: 'Close Add Local Folder' }) as HTMLButtonElement)
        .disabled,
    ).toBe(true),
  );
});

it('discards a folder draft whose picker resolves after the panel unmounts', async () => {
  let resolvePick!: (value: unknown) => void;
  vi.mocked(invoke).mockReturnValueOnce(
    new Promise((resolve) => {
      resolvePick = resolve;
    }),
  );
  request.mockImplementation(async (url) => {
    if (url === '/desktop/folders') return Response.json([]);
    if (url === '/desktop/indexer/drafts/draft') return Response.json({ ok: true });
    throw new Error(`Unexpected request ${url}`);
  });
  const { unmount } = render(<DesktopFolders />);
  fireEvent.click(await screen.findByRole('button', { name: 'Add Local Folder' }));
  unmount();
  await act(async () => resolvePick({ draft_id: 'draft', label: 'Notes' }));
  await vi.waitFor(() =>
    expect(request).toHaveBeenCalledWith(
      '/desktop/indexer/drafts/draft',
      expect.objectContaining({ method: 'DELETE' }),
    ),
  );
});
