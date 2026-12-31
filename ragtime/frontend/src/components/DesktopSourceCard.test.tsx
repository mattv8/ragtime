import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { DesktopRequestError, type DesktopIndexSource } from '@/api/desktopIndexer';
import { DesktopSourceCard, type DesktopSourceCardProps } from './DesktopSourceCard';

afterEach(cleanup);

const folder: DesktopIndexSource = {
  id: 'one',
  source_kind: 'folder',
  label: 'Documents',
  state: 'ready',
  processed: 0,
  skipped: 2,
  search_mode: 'hybrid',
  include_code: true,
  file_patterns: [],
  exclude_patterns: ['tmp/**'],
  file_count: 1234,
  chunk_count: 2345,
  size_bytes: 1048576,
  semantic_available: false,
  last_indexed_at: '2024-01-01T00:00:00Z',
};

const git: DesktopIndexSource = {
  ...folder,
  id: 'repo',
  source_kind: 'git',
  label: 'Documents',
  url: 'https://github.com/example/docs.git',
  branch: 'main',
  commit_sha: '0123456789abcdef',
};

function buildProps(
  source: DesktopIndexSource,
  overrides: Partial<DesktopSourceCardProps> = {},
): DesktopSourceCardProps {
  return {
    source,
    busy: false,
    onSearch: vi.fn(),
    onEdit: vi.fn(),
    onScanFolder: vi.fn().mockResolvedValue(undefined),
    onRefreshGit: vi.fn().mockResolvedValue(undefined),
    onCancelScan: vi.fn(),
    onSelectAgain: vi.fn(),
    onRemove: vi.fn(),
    ...overrides,
  };
}

function setup(source = folder, overrides: Partial<DesktopSourceCardProps> = {}) {
  const props = buildProps(source, overrides);
  render(
    <ul>
      <DesktopSourceCard {...props} />
    </ul>,
  );
  return props;
}

describe('DesktopSourceCard', () => {
  it('renders folder metadata without a global toggle', () => {
    setup();
    expect(screen.queryByRole('checkbox')).toBeNull();
    for (const text of [
      'In-place folder',
      '1,234 files',
      '2,345 / 8,192 chunks',
      '1.00 MB',
      'Embeddings pending',
      'Code included',
      '1 exclusions',
      '2 skipped',
    ]) {
      expect(screen.getByText(text)).toBeTruthy();
    }
    expect(screen.getByText(/^Updated /)).toBeTruthy();
    expect(document.querySelector('li.filesystem-index-item')).toBeTruthy();
  });

  it('shows the Git URL, branch and short commit as meta pills', () => {
    setup(git);
    const url = document.querySelector('.meta-pill.path');
    expect(url?.textContent).toBe('https://github.com/example/docs.git');
    expect(url?.getAttribute('title')).toBe('https://github.com/example/docs.git');
    expect(screen.getByText('main')).toBeTruthy();
    expect(screen.getByText('0123456')).toBeTruthy();
    expect(screen.queryByText('In-place folder')).toBeNull();
  });

  it('offers Search, Edit, Re-Index and Remove on an indexed folder', () => {
    const props = setup();
    fireEvent.click(screen.getByRole('button', { name: 'Edit Documents' }));
    expect(props.onEdit).toHaveBeenCalledWith(folder);
    fireEvent.click(screen.getByRole('button', { name: 'Re-Index Documents' }));
    expect(props.onScanFolder).toHaveBeenCalledWith(folder);
  });

  it('passes the trigger element to the per-card Search callback', () => {
    const props = setup();
    const search = screen.getByRole('button', { name: 'Search Documents' });
    fireEvent.click(search);
    expect(props.onSearch).toHaveBeenCalledWith(folder, search);
  });

  it('hides Search when no Search callback is provided', () => {
    setup(folder, { onSearch: undefined });
    expect(screen.queryByRole('button', { name: 'Search Documents' })).toBeNull();
  });

  it('shows scanning progress and permits cancellation', () => {
    const props = setup({ ...folder, state: 'scanning', processed: 3, total: 10 });
    expect(screen.getByText('Indexing... 30%')).toBeTruthy();
    expect(screen.getByText('3 of 10 files')).toBeTruthy();
    expect(
      (screen.getByRole('button', { name: 'Edit Documents' }) as HTMLButtonElement).disabled,
    ).toBe(true);
    fireEvent.click(screen.getByRole('button', { name: 'Cancel scan for Documents' }));
    expect(props.onCancelScan).toHaveBeenCalledWith(props.source);
  });

  it('announces scan completion without announcing every progress update', () => {
    const source = { ...folder, state: 'scanning' as const, processed: 3, total: 10 };
    const props = buildProps(source);
    const { rerender } = render(
      <ul>
        <DesktopSourceCard {...props} />
      </ul>,
    );
    const progress = screen.getByRole('progressbar', { name: 'Documents indexing progress' });
    expect(progress.getAttribute('aria-valuenow')).toBe('3');
    rerender(
      <ul>
        <DesktopSourceCard {...props} source={{ ...source, processed: 4 }} />
      </ul>,
    );
    expect(screen.getByRole('status').textContent).toBe('');
    rerender(
      <ul>
        <DesktopSourceCard {...props} source={{ ...source, state: 'ready' }} />
      </ul>,
    );
    expect(screen.getByRole('status').textContent).toMatch(/complete/i);
  });

  it('explains a rejected token and retains the retry prompt', async () => {
    const refresh = vi.fn().mockRejectedValue(new DesktopRequestError('denied', 403));
    setup({ ...git, requires_token: true }, { onRefreshGit: refresh });
    fireEvent.click(screen.getByRole('button', { name: 'Pull and re-index Documents' }));
    const input = screen.getByLabelText('Personal access token') as HTMLInputElement;
    expect(document.activeElement).toBe(input);
    expect(document.getElementById(input.getAttribute('aria-describedby')!)?.textContent).toMatch(
      /doesn't save/i,
    );
    fireEvent.change(input, { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Fetch with token' }));
    expect(await screen.findByRole('alert')).toHaveProperty(
      'textContent',
      "That token didn't work. Check that it can read this repository.",
    );
    expect(input.value).toBe('');
  });

  it('reports a plain re-index failure on the card and clears it on retry', async () => {
    const props = setup();
    vi.mocked(props.onScanFolder)
      .mockRejectedValueOnce(new Error('Scan unavailable'))
      .mockResolvedValueOnce(undefined);
    fireEvent.click(screen.getByRole('button', { name: 'Re-Index Documents' }));
    expect((await screen.findByRole('alert')).textContent).toBe('Scan unavailable');
    fireEvent.click(screen.getByRole('button', { name: 'Re-Index Documents' }));
    await waitFor(() => expect(screen.queryByRole('alert')).toBeNull());
  });

  it('associates reselect action with its reason', () => {
    setup({ ...folder, state: 'reselect', error: 'Changed folder' });
    const action = screen.getByRole('button', { name: 'Select again: Documents' });
    expect(document.getElementById(action.getAttribute('aria-describedby')!)?.textContent).toBe(
      'Changed folder',
    );
    expect(screen.queryByRole('button', { name: 'Edit Documents' })).toBeNull();
    expect(screen.queryByRole('button', { name: 'Search Documents' })).toBeNull();
  });

  it.each([true, false])('requests and clears git token (requires_token=%s)', async (required) => {
    const refresh = vi.fn().mockResolvedValue(undefined);
    if (!required) refresh.mockRejectedValueOnce(new DesktopRequestError('Unauthorized', 401));
    const source = { ...git, requires_token: required };
    setup(source, { onRefreshGit: refresh });
    fireEvent.click(screen.getByRole('button', { name: 'Pull and re-index Documents' }));
    const token = (await screen.findByLabelText('Personal access token')) as HTMLInputElement;
    fireEvent.change(token, { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Fetch with token' }));
    await waitFor(() => expect(refresh).toHaveBeenLastCalledWith(source, { git_token: 'secret' }));
    expect(token.value).toBe('');
  });

  it('retries a 401 Git pull with a token after the first attempt is rejected', async () => {
    const refresh = vi
      .fn()
      .mockRejectedValueOnce(new DesktopRequestError('Unauthorized', 401))
      .mockResolvedValueOnce(undefined);
    setup(git, { onRefreshGit: refresh });
    fireEvent.click(screen.getByRole('button', { name: 'Pull and re-index Documents' }));
    const token = (await screen.findByLabelText('Personal access token')) as HTMLInputElement;
    fireEvent.change(token, { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Fetch with token' }));
    await waitFor(() => expect(refresh).toHaveBeenCalledTimes(2));
    expect(refresh).toHaveBeenLastCalledWith(git, { git_token: 'secret' });
    await waitFor(() => expect(screen.queryByLabelText('Personal access token')).toBeNull());
  });

  it('confirms folder removal inline and restores focus on Escape', () => {
    const props = setup();
    const remove = screen.getByRole('button', { name: 'Remove Documents' });
    fireEvent.click(remove);
    const group = screen.getByRole('group', { name: 'Remove Documents?' });
    expect(group.textContent).toMatch(/not your files on disk/);
    expect(group.textContent).toMatch(/Past messages and backups/);
    const confirmation = screen.getByRole('button', { name: 'Remove folder' });
    expect(
      document.getElementById(confirmation.getAttribute('aria-describedby')!)?.textContent,
    ).toMatch(/backups/i);
    fireEvent.keyDown(screen.getByRole('button', { name: 'Keep folder' }), { key: 'Escape' });
    expect(document.activeElement).toBe(remove);
    expect(screen.queryByRole('group', { name: 'Remove Documents?' })).toBeNull();
    fireEvent.click(remove);
    fireEvent.click(screen.getByRole('button', { name: 'Remove folder' }));
    expect(props.onRemove).toHaveBeenCalledWith(folder);
  });

  it('confirms repository removal with repository wording', () => {
    const props = setup(git);
    fireEvent.click(screen.getByRole('button', { name: 'Remove Documents' }));
    expect(screen.getByRole('group', { name: 'Remove Documents?' }).textContent).toMatch(
      /not the remote repository/,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Keep repository' }));
    expect(screen.queryByRole('group', { name: 'Remove Documents?' })).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Remove Documents' }));
    fireEvent.click(screen.getByRole('button', { name: 'Remove repository' }));
    expect(props.onRemove).toHaveBeenCalledWith(git);
  });

  it('closes the removal confirmation from its trigger with Escape and a second click', () => {
    setup();
    const trigger = screen.getByRole('button', { name: 'Remove Documents' });
    trigger.focus();
    fireEvent.click(trigger);
    expect(screen.queryByRole('group', { name: 'Remove Documents?' })).toBeTruthy();
    fireEvent.keyDown(trigger, { key: 'Escape' });
    expect(screen.queryByRole('group', { name: 'Remove Documents?' })).toBeNull();
    expect(document.activeElement).toBe(trigger);
    fireEvent.click(trigger);
    fireEvent.click(trigger);
    expect(screen.queryByRole('group', { name: 'Remove Documents?' })).toBeNull();
  });

  it('closes the token drawer from the pull trigger and clears the token', () => {
    setup({ ...git, requires_token: true });
    const fetch = screen.getByRole('button', { name: 'Pull and re-index Documents' });
    fetch.focus();
    fireEvent.click(fetch);
    fireEvent.change(screen.getByLabelText('Personal access token'), {
      target: { value: 'secret' },
    });
    fireEvent.keyDown(screen.getByLabelText('Personal access token'), { key: 'Escape' });
    expect(screen.queryByLabelText('Personal access token')).toBeNull();
    expect(document.activeElement).toBe(fetch);
    fireEvent.click(fetch);
    expect((screen.getByLabelText('Personal access token') as HTMLInputElement).value).toBe('');
  });

  it('ignores a second Re-Index click while the first scan request is pending', async () => {
    let finish!: () => void;
    const scan = vi.fn(
      () =>
        new Promise<void>((resolve) => {
          finish = resolve;
        }),
    );
    setup(folder, { onScanFolder: scan });
    const reindex = screen.getByRole('button', { name: 'Re-Index Documents' });
    fireEvent.click(reindex);
    fireEvent.click(reindex);
    expect(scan).toHaveBeenCalledTimes(1);
    expect((reindex as HTMLButtonElement).disabled).toBe(true);
    await act(async () => finish());
    expect(
      (screen.getByRole('button', { name: 'Re-Index Documents' }) as HTMLButtonElement).disabled,
    ).toBe(false);
  });

  it('moves focus back to the pull action after a token fetch succeeds', async () => {
    setup({ ...git, requires_token: true }, { onRefreshGit: vi.fn().mockResolvedValue(undefined) });
    const pull = screen.getByRole('button', { name: 'Pull and re-index Documents' });
    fireEvent.click(pull);
    fireEvent.change(screen.getByLabelText('Personal access token'), {
      target: { value: 'secret' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Fetch with token' }));
    await waitFor(() => expect(document.activeElement).toBe(pull));
    expect(screen.queryByLabelText('Personal access token')).toBeNull();
  });
});
