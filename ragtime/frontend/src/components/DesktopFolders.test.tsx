import { invoke } from '@tauri-apps/api/core';
import { bindDesktopLaunch } from '@/api/desktopTransport';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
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

it('lists git sources and retries authentication with an in-memory token', async () => {
  const repository = {
    ...folder,
    id: 'repo',
    source_kind: 'git',
    label: 'Repository',
    branch: 'main',
    search_mode: 'text',
    include_code: true,
    file_patterns: [],
    exclude_patterns: [],
  };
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
  fireEvent.click(await screen.findByRole('button', { name: 'Fetch and re-index Repository' }));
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
  const repository = {
    ...folder,
    id: 'repo',
    source_kind: 'git',
    label: 'Repository',
    search_mode: 'text',
    include_code: true,
    file_patterns: [],
    exclude_patterns: [],
  };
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
  fireEvent.click(await screen.findByRole('button', { name: 'Fetch and re-index Repository' }));
  expect(await screen.findByText('Could not refresh Git repositories.')).toBeTruthy();
  expect(screen.getByRole('button', { name: 'Fetch and re-index Repository' })).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
  await vi.waitFor(() =>
    expect(screen.queryByText('Could not refresh Git repositories.')).toBeNull(),
  );
});

it('allows the Git wizard while availability is still unknown', async () => {
  request.mockImplementation(() => Response.json([]));
  gitRequest.mockReturnValue(new Promise(() => {}));
  render(<DesktopFolders />);
  fireEvent.click(screen.getByRole('button', { name: 'Add Git repository' }));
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
  fireEvent.click(screen.getByRole('button', { name: 'Add a folder' }));
  const heading = await screen.findByRole('heading', { name: 'Checking Notes…' });
  expect(document.activeElement).toBe(heading);
  expect((screen.getByRole('button', { name: 'Add a folder' }) as HTMLButtonElement).disabled).toBe(
    true,
  );
  expect(
    (screen.getByRole('button', { name: 'Add Git repository' }) as HTMLButtonElement).disabled,
  ).toBe(true);
  unmount();
  await vi.waitFor(() =>
    expect(request).toHaveBeenCalledWith(
      '/desktop/indexer/drafts/draft',
      expect.objectContaining({ method: 'DELETE' }),
    ),
  );
});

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

it('renders indexer panels directly under the route and opens Tools on request', async () => {
  request.mockResolvedValue(Response.json([folder]));
  const onOpenTools = vi.fn();
  const { container } = render(
    <div id="workbench-indexer-route">
      <DesktopFolders onOpenTools={onOpenTools} />
    </div>,
  );
  await screen.findByRole('button', { name: 'Add a folder' });
  expect(
    container.querySelector('#workbench-indexer-route > #desktop-indexer-sources.card'),
  ).toBeTruthy();
  expect(
    container.querySelector('#workbench-indexer-route > #desktop-folder-search.card'),
  ).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: 'Tools' }));
  expect(onOpenTools).toHaveBeenCalledOnce();
});

it('reviews a folder draft before starting indexing', async () => {
  const result = {
    review_token: 'review',
    label: 'Notes',
    chunk_limit: 8192,
    over_limit: false,
    total_files: 2,
    total_size_mb: 1,
    estimated_chunks: 2,
    estimated_index_size_mb: 1,
    warnings: ['Network folder'],
    suggested_exclusions: [],
    file_type_stats: [],
  };
  request.mockImplementation(async (url) => {
    if (url === '/desktop/folders') return Response.json([]);
    if (url === '/desktop/indexer/drafts/draft/analyze') return Response.json(result);
    if (url === '/desktop/indexer/drafts/draft/start') return Response.json({ id: 'abc' });
    throw new Error(`Unexpected request ${url}`);
  });
  vi.mocked(invoke).mockResolvedValueOnce({ draft_id: 'draft', label: 'Notes' });
  render(<DesktopFolders />);
  fireEvent.click(screen.getByRole('button', { name: 'Add a folder' }));
  expect(await screen.findByText('Review Notes')).toBeTruthy();
  expect(screen.getByText('Network folder')).toBeTruthy();
  fireEvent.click(screen.getByLabelText('Include code files'));
  const start = screen.getByRole('button', { name: 'Start indexing' }) as HTMLButtonElement;
  expect(start.disabled).toBe(true);
  fireEvent.click(screen.getByRole('button', { name: 'Re-analyze' }));
  await vi.waitFor(() => expect(start.disabled).toBe(false));
  fireEvent.click(start);
  await vi.waitFor(() =>
    expect(request).toHaveBeenCalledWith(
      '/desktop/indexer/drafts/draft/start',
      expect.objectContaining({ method: 'POST' }),
    ),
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
  fireEvent.click(screen.getByRole('button', { name: 'Add a folder' }));
  await screen.findByText('Checking Notes…');
  fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
  await act(async () => finish(Response.json(draftReview)));
  expect(screen.queryByText('Review Notes')).toBeNull();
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
  fireEvent.click(screen.getByRole('button', { name: 'Add a folder' }));
  expect(await screen.findByText('Network folder')).toBeTruthy();
  expect(screen.getByText('Large folder')).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: /Apply All/i }));
  expect(
    (screen.getByRole('button', { name: 'Start indexing' }) as HTMLButtonElement).disabled,
  ).toBe(true);
  fireEvent.click(screen.getByRole('button', { name: 'Re-analyze' }));
  await vi.waitFor(() =>
    expect(request).toHaveBeenLastCalledWith(
      '/desktop/indexer/drafts/draft/analyze',
      expect.objectContaining({
        body: expect.stringContaining('"exclude_patterns":["node_modules/**"]'),
      }),
    ),
  );
  expect(
    (screen.getByRole('button', { name: 'Start indexing' }) as HTMLButtonElement).disabled,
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
    await screen.findByText('Add a folder or Git repository to start searching your files.');
    fireEvent.click(screen.getByRole('button', { name: 'Add Git repository' }));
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
  const add = await screen.findByRole('button', { name: 'Add a folder' });
  await user.click(add);
  expect(invoke).toHaveBeenCalledWith('desktop_pick_folder_draft', { launchId: 'active' });
  expect(request).toHaveBeenCalledTimes(1);
  await user.click(add);
  await user.click(await screen.findByRole('button', { name: 'Start indexing' }));
  await screen.findByRole('button', { name: /Remove Notes/ });
});

it('changes a local folder to text only on explicit scan', async () => {
  const user = userEvent.setup();
  request
    .mockResolvedValueOnce(
      Response.json([{ ...folder, search_mode: 'hybrid', include_code: true }]),
    )
    .mockResolvedValueOnce(new Response())
    .mockResolvedValueOnce(Response.json([{ ...folder, search_mode: 'text' }]));
  render(<DesktopFolders />);
  await screen.findByRole('button', { name: 'Scan Notes' });
  await user.click(screen.getByRole('button', { name: 'Edit Notes' }));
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
    click(/Scan Notes/);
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

it('scopes keyboard search, renders plain text and discards stale previews on confirmed removal', async () => {
  const user = userEvent.setup();
  let finish!: (response: Response) => void;
  const pending = new Promise<Response>((resolve) => {
    finish = resolve;
  });
  const remaining = { ...folder, id: 'xyz', label: 'Other' };
  request
    .mockResolvedValueOnce(Response.json([folder, remaining]))
    .mockResolvedValueOnce(Response.json([hit]))
    .mockResolvedValueOnce(Response.json({ content: '<img src=x>' }))
    .mockReturnValueOnce(pending)
    .mockResolvedValueOnce(new Response())
    .mockResolvedValueOnce(Response.json([remaining]));
  render(<DesktopFolders />);
  await user.selectOptions(await screen.findByRole('combobox', { name: 'Source' }), 'folder:abc');
  await user.type(screen.getByRole('searchbox'), 'draft{Enter}');
  expect(request).toHaveBeenCalledWith(
    '/desktop/folders/search',
    expect.objectContaining({
      method: 'POST',
      body: JSON.stringify({ query: 'draft', grant_id: 'abc' }),
    }),
  );
  click(/draft.txt/);
  await screen.findByText('<img src=x>');
  expect(request).toHaveBeenCalledWith(
    '/desktop/folders/preview',
    expect.objectContaining({
      method: 'POST',
      body: JSON.stringify({ path: 'draft.txt', grant_id: 'abc' }),
    }),
  );
  click(/Remove Notes/);
  expect(screen.getByText(/past messages.*backups/i)).toBeTruthy();
  click(/Keep folder/);
  expect(request).toHaveBeenCalledTimes(3);
  click(/draft.txt/);
  click(/Remove Notes/);
  await user.click(screen.getByRole('button', { name: /Confirm removal/ }));
  expect(request).toHaveBeenCalledWith('/desktop/folders/abc', {
    method: 'DELETE',
  });
  await act(async () => finish(Response.json({ content: 'late preview' })));
  expect(screen.queryByText(/excerpt|late preview|draft.txt/)).toBeNull();
  expect((screen.getByRole('searchbox') as HTMLInputElement).value).toBe('');
});

it('lets keyboard users dismiss removal from the trigger without revoking access', async () => {
  const user = userEvent.setup();
  request.mockResolvedValueOnce(Response.json([folder]));
  render(<DesktopFolders />);
  const remove = await screen.findByRole('button', { name: 'Remove Notes' });
  remove.focus();
  await user.keyboard('{Enter}');
  expect(screen.getByRole('button', { name: 'Confirm removal' })).toBeTruthy();
  await user.keyboard('{Escape}');
  expect(screen.queryByRole('button', { name: 'Confirm removal' })).toBeNull();
  expect(document.activeElement).toBe(remove);
  await user.keyboard('{Enter}{Enter}');
  expect(screen.queryByRole('button', { name: 'Confirm removal' })).toBeNull();
  expect(request).toHaveBeenCalledTimes(1);
});

it('offers recovery for a failed folder list and reports unsuccessful searches', async () => {
  request
    .mockResolvedValueOnce(new Response(null, { status: 503 }))
    .mockResolvedValueOnce(Response.json([folder]))
    .mockResolvedValueOnce(new Response(null, { status: 403 }));
  render(<DesktopFolders />);
  await screen.findByRole('alert');
  click(/Retry/);
  await userEvent.setup().type(await screen.findByRole('searchbox'), 'query{Enter}');
  expect(request.mock.calls[2][1]?.body).toBe('{"query":"query"}');
  await screen.findByRole('alert');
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
  expect(screen.queryByRole('button', { name: 'Scan Notes' })).toBeNull();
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
  await screen.findByRole('button', { name: 'Scan Notes' });
  expect((await screen.findByText('Folder list updated.')).getAttribute('role')).toBe('status');
  expect(request.mock.calls.map(([url]) => url)).toEqual(['/desktop/folders', '/desktop/folders']);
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

it('disables unavailable search scopes and falls back when a selected folder needs reselecting', async () => {
  const user = userEvent.setup();
  request
    .mockResolvedValueOnce(Response.json([folder]))
    .mockResolvedValueOnce(new Response())
    .mockResolvedValueOnce(Response.json([reselect]));
  render(<DesktopFolders />);
  const scope = await screen.findByRole('combobox', { name: 'Source' });
  await user.selectOptions(scope, 'folder:abc');
  await user.click(screen.getByRole('button', { name: 'Scan Notes' }));
  const option = await screen.findByRole('option', {
    name: 'Notes (select again)',
  });
  expect((option as HTMLOptionElement).disabled).toBe(true);
  expect((scope as HTMLSelectElement).value).toBe('');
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
  expect(screen.getByRole('button', { name: 'Scan Bad' })).toBeTruthy();
  await user.click(screen.getByRole('button', { name: 'Remove Notes' }));
  request.mockResolvedValueOnce(new Response()).mockResolvedValueOnce(Response.json([failed]));
  await user.click(screen.getByRole('button', { name: 'Confirm removal' }));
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
  await screen.findByRole('button', { name: 'Scan Notes' });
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
  expect(screen.getByRole('button', { name: 'Scan Notes' })).toBeTruthy();
  await act(async () => {
    finish(Response.json([reselect, scanning]));
  });
  expect(screen.getByRole('button', { name: 'Scan Notes' })).toBeTruthy();
});

it('clears all-folder results and ignores a late preview after starting a draft', async () => {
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
  await user.type(await screen.findByRole('searchbox'), 'draft{Enter}');
  await user.click(await screen.findByRole('button', { name: /draft.txt/ }));
  await user.click(screen.getByRole('button', { name: 'Add a folder' }));
  await user.click(await screen.findByRole('button', { name: 'Start indexing' }));
  await act(async () => finish(Response.json({ content: 'late preview' })));
  expect(screen.queryByText('excerpt')).toBeNull();
  expect(screen.queryByText('late preview')).toBeNull();
});

it('ignores a late all-folder search after starting a draft even without a state change', async () => {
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
  await user.type(await screen.findByRole('searchbox'), 'draft{Enter}');
  await user.click(screen.getByRole('button', { name: 'Add a folder' }));
  await user.click(await screen.findByRole('button', { name: 'Start indexing' }));
  await act(async () => finish(Response.json([hit])));
  expect(screen.queryByText('excerpt')).toBeNull();
});

it('clears all-folder results and preview when polling discovers reselect', async () => {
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
  fireEvent.change(screen.getByRole('searchbox'), {
    target: { value: 'draft' },
  });
  await act(async () => {
    fireEvent.submit(screen.getByRole('search'));
  });
  await act(async () => {
    click(/draft.txt/);
  });
  expect(screen.getByText('preview content')).toBeTruthy();
  await act(() => vi.advanceTimersByTimeAsync(1000));
  expect(screen.queryByText('excerpt')).toBeNull();
  expect(screen.queryByText('preview content')).toBeNull();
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
  render(<DesktopFolders />);
  await user.click(await screen.findByRole('button', { name: 'Select again: Notes' }));
  const search = screen.getByRole('searchbox');
  search.focus();
  await act(async () => finish(true));
  expect(document.activeElement).toBe(search);
});

it('focuses Add a folder when the picker row disappears and focus was lost', async () => {
  request.mockResolvedValueOnce(Response.json([reselect])).mockResolvedValueOnce(Response.json([]));
  vi.mocked(invoke).mockResolvedValueOnce(true);
  render(<DesktopFolders />);
  await userEvent.setup().click(await screen.findByRole('button', { name: 'Select again: Notes' }));
  expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Add a folder' }));
});

it('restores Add a folder after picker cancellation when focus is lost', async () => {
  let finish!: (chosen: boolean) => void;
  vi.mocked(invoke).mockReturnValueOnce(
    new Promise((resolve) => {
      finish = resolve;
    }),
  );
  request.mockResolvedValueOnce(Response.json([folder]));
  const user = userEvent.setup();
  render(<DesktopFolders />);
  const add = await screen.findByRole('button', { name: 'Add a folder' });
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
  await user.click(await screen.findByRole('button', { name: 'Add a folder' }));
  expect((await screen.findByRole('alert')).textContent).toBe(pickerUnavailable);
});

it('surfaces a specific folder draft picker error', async () => {
  request.mockResolvedValue(Response.json([folder]));
  vi.mocked(invoke).mockRejectedValueOnce(new Error('Network drives cannot be pinned safely.'));
  render(<DesktopFolders />);
  await userEvent.setup().click(await screen.findByRole('button', { name: 'Add a folder' }));
  expect((await screen.findByRole('alert')).textContent).toBe(
    'Network drives cannot be pinned safely.',
  );
});

it('shows a plain string picker rejection as the message and stays quiet on cancel', async () => {
  const user = userEvent.setup();
  request.mockResolvedValueOnce(Response.json([folder]));
  vi.mocked(invoke).mockResolvedValueOnce(false).mockRejectedValueOnce('Some other native error');
  render(<DesktopFolders />);
  const add = await screen.findByRole('button', { name: 'Add a folder' });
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
  await userEvent.setup().click(await screen.findByRole('button', { name: 'Add a folder' }));
  expect((await screen.findByRole('alert')).textContent).toBe(message);
});

it('uses the generic add message for an empty or multiline string rejection', async () => {
  const user = userEvent.setup();
  request.mockResolvedValueOnce(Response.json([folder]));
  vi.mocked(invoke).mockRejectedValueOnce('line one\nstack trace here');
  render(<DesktopFolders />);
  await user.click(await screen.findByRole('button', { name: 'Add a folder' }));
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
  await screen.findByRole('button', { name: 'Scan Notes' });
  await act(async () => finishRefresh(Response.json([reselect])));
  expect(screen.getByRole('button', { name: 'Scan Notes' })).toBeTruthy();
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
  await screen.findByRole('button', { name: 'Scan Notes' });
  await act(async () => failRefresh(new Error('late')));
  expect(screen.queryByRole('alert')).toBeNull();
  expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull();
});
