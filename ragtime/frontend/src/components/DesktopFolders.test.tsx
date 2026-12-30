import { invoke } from '@tauri-apps/api/core';
import { bindDesktopLaunch } from '@/api/desktopTransport';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { apiFetch } from '@/api/client';
import { DesktopFolders } from './DesktopFolders';

vi.mock('@/api/client', () => ({ apiFetch: vi.fn() }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }));

const request = vi.mocked(apiFetch);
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

beforeEach(() => bindDesktopLaunch('active'));
afterEach(() => {
  bindDesktopLaunch(undefined);
  cleanup();
  vi.useRealTimers();
  vi.resetAllMocks();
});

it('only reloads after a native selection, not picker cancellation', async () => {
  const user = userEvent.setup();
  request.mockResolvedValueOnce(Response.json([])).mockResolvedValueOnce(Response.json([folder]));
  vi.mocked(invoke).mockResolvedValueOnce(false).mockResolvedValueOnce(true);
  render(<DesktopFolders />);
  const add = await screen.findByRole('button', { name: 'Add a folder' });
  const mode = screen.getByLabelText('Search mode') as HTMLSelectElement;
  expect(mode.value).toBe('hybrid');
  await user.selectOptions(mode, 'text');
  await user.click(screen.getByLabelText('Include code files'));
  await user.click(add);
  expect(invoke).toHaveBeenCalledWith('desktop_pick_folder', {
    launchId: 'active',
    searchMode: 'text',
    includeCode: true,
  });
  expect(request).toHaveBeenCalledTimes(1);
  await user.click(add);
  await screen.findByRole('button', { name: /Remove Notes/ });
  expect(request.mock.calls.map(([url]) => url)).toEqual(['/desktop/folders', '/desktop/folders']);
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
  const mode = screen.getByLabelText('Search mode for Notes') as HTMLSelectElement;
  expect(mode.value).toBe('hybrid');
  const row = mode.closest('li')!;
  expect(row.querySelector('[role="status"]')).toBeNull();
  await user.selectOptions(mode, 'text');
  expect(row.querySelector('[role="status"]')).not.toBeNull();
  await user.selectOptions(mode, 'hybrid');
  expect(row.querySelector('[role="status"]')).toBeNull();
  await user.click(screen.getByLabelText('Include code files for Notes'));
  expect(row.querySelector('[role="status"]')).not.toBeNull();
  await user.selectOptions(mode, 'text');
  expect(request).toHaveBeenCalledTimes(1);
  await user.click(screen.getByRole('button', { name: /Scan Notes/ }));
  expect(request).toHaveBeenCalledWith(
    '/desktop/folders/abc/scan',
    expect.objectContaining({
      method: 'POST',
      body: JSON.stringify({ search_mode: 'text', include_code: false }),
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
  await user.selectOptions(await screen.findByRole('combobox', { name: 'Folder' }), 'abc');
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
      body: JSON.stringify({ grant_id: 'abc', path: 'draft.txt' }),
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
  expect(document.activeElement?.id).toBe('desktop-folder-action-abc');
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
  const scope = await screen.findByRole('combobox', { name: 'Folder' });
  await user.selectOptions(scope, 'abc');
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
  expect(screen.getByRole('button', { name: 'Scan Bad' }).id).toBe('desktop-folder-action-bad');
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
  expect((await screen.findByRole('alert')).textContent).toContain('Could not refresh folders');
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

it('clears all-folder results and ignores a late preview after a successful pick', async () => {
  const user = userEvent.setup();
  let finish!: (response: Response) => void;
  const pending = new Promise<Response>((resolve) => {
    finish = resolve;
  });
  request
    .mockResolvedValueOnce(Response.json([folder]))
    .mockResolvedValueOnce(Response.json([hit]))
    .mockReturnValueOnce(pending)
    .mockResolvedValueOnce(Response.json([folder]));
  vi.mocked(invoke).mockResolvedValueOnce(true);
  render(<DesktopFolders />);
  await user.type(await screen.findByRole('searchbox'), 'draft{Enter}');
  await user.click(await screen.findByRole('button', { name: /draft.txt/ }));
  await user.click(screen.getByRole('button', { name: 'Add a folder' }));
  await act(async () => finish(Response.json({ content: 'late preview' })));
  expect(screen.queryByText('excerpt')).toBeNull();
  expect(screen.queryByText('late preview')).toBeNull();
});

it('ignores a late all-folder search after a successful pick even without a state change', async () => {
  const user = userEvent.setup();
  let finish!: (response: Response) => void;
  const pending = new Promise<Response>((resolve) => {
    finish = resolve;
  });
  request
    .mockResolvedValueOnce(Response.json([folder]))
    .mockReturnValueOnce(pending)
    .mockResolvedValueOnce(Response.json([folder]));
  vi.mocked(invoke).mockResolvedValueOnce(true);
  render(<DesktopFolders />);
  await user.type(await screen.findByRole('searchbox'), 'draft{Enter}');
  await user.click(screen.getByRole('button', { name: 'Add a folder' }));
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

it('keeps the add message for other picker failures and stays quiet on cancel', async () => {
  const user = userEvent.setup();
  request.mockResolvedValueOnce(Response.json([folder]));
  vi.mocked(invoke).mockResolvedValueOnce(false).mockRejectedValueOnce('Some other native error');
  render(<DesktopFolders />);
  const add = await screen.findByRole('button', { name: 'Add a folder' });
  await user.click(add);
  expect(screen.queryByRole('alert')).toBeNull();
  await user.click(add);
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
