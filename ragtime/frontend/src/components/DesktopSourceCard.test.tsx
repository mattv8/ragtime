import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { DesktopRequestError, type DesktopIndexSource } from '@/api/desktopIndexer';
import { DesktopSourceCard } from './DesktopSourceCard';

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

function setup(source = folder, refresh = vi.fn().mockResolvedValue(undefined)) {
  const props = {
    source,
    busy: false,
    onScanFolder: vi.fn(),
    onRefreshGit: refresh,
    onCancelScan: vi.fn(),
    onSelectAgain: vi.fn(),
    onRemove: vi.fn(),
  };
  render(
    <ul>
      <DesktopSourceCard {...props} />
    </ul>,
  );
  return props;
}

describe('DesktopSourceCard', () => {
  it('renders source metadata without a global toggle', () => {
    setup();
    expect(screen.queryByRole('checkbox')).toBeNull();
    for (const text of [
      'Local folder',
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
    const props = {
      source,
      busy: false,
      onScanFolder: vi.fn(),
      onRefreshGit: vi.fn(),
      onCancelScan: vi.fn(),
      onSelectAgain: vi.fn(),
      onRemove: vi.fn(),
    };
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
    setup({ ...folder, source_kind: 'git', requires_token: true }, refresh);
    fireEvent.click(screen.getByRole('button', { name: 'Fetch and re-index Documents' }));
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

  it('reports a plain scan failure on the card and clears it on retry', async () => {
    const props = setup();
    props.onScanFolder
      .mockRejectedValueOnce(new Error('Scan unavailable'))
      .mockResolvedValueOnce(undefined);
    fireEvent.click(screen.getByRole('button', { name: 'Scan Documents' }));
    expect((await screen.findByRole('alert')).textContent).toBe('Scan unavailable');
    fireEvent.click(screen.getByRole('button', { name: 'Scan Documents' }));
    await waitFor(() => expect(screen.queryByRole('alert')).toBeNull());
  });

  it('associates reselect action with its reason', () => {
    setup({ ...folder, state: 'reselect', error: 'Changed folder' });
    const action = screen.getByRole('button', { name: 'Select again: Documents' });
    expect(document.getElementById(action.getAttribute('aria-describedby')!)?.textContent).toBe(
      'Changed folder',
    );
  });

  it.each([true, false])('requests and clears git token (requires_token=%s)', async (required) => {
    const refresh = vi.fn().mockResolvedValue(undefined);
    if (!required) refresh.mockRejectedValueOnce(new DesktopRequestError('Unauthorized', 401));
    const source = {
      ...folder,
      source_kind: 'git' as const,
      branch: 'main',
      requires_token: required,
    };
    setup(source, refresh);
    expect(screen.getByText('Git')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Fetch and re-index Documents' }));
    const token = (await screen.findByLabelText('Personal access token')) as HTMLInputElement;
    fireEvent.change(token, { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Fetch with token' }));
    await waitFor(() => expect(refresh).toHaveBeenLastCalledWith(source, { git_token: 'secret' }));
    expect(token.value).toBe('');
  });

  it('saves normalized edit options and restores focus on Escape', async () => {
    const props = setup();
    const edit = screen.getByRole('button', { name: 'Edit Documents' });
    fireEvent.click(edit);
    fireEvent.change(screen.getByLabelText('Include patterns'), {
      target: { value: ' src/**,  docs/** , ' },
    });
    fireEvent.click(screen.getByLabelText('Include code files'));
    fireEvent.click(screen.getByRole('button', { name: 'Save & rescan' }));
    await waitFor(() =>
      expect(props.onScanFolder).toHaveBeenCalledWith(folder, {
        search_mode: 'hybrid',
        include_code: false,
        file_patterns: ['src/**', 'docs/**'],
        exclude_patterns: ['tmp/**'],
      }),
    );
    fireEvent.click(edit);
    fireEvent.keyDown(screen.getByLabelText('Include patterns'), { key: 'Escape' });
    expect(document.activeElement).toBe(edit);
  });

  it('confirms removal and restores focus on Escape', () => {
    const props = setup();
    const remove = screen.getByRole('button', { name: 'Remove Documents' });
    fireEvent.click(remove);
    expect(screen.getByRole('group', { name: 'Remove Documents?' }).textContent).toMatch(
      /Past messages and backups/,
    );
    const confirmation = screen.getByRole('button', { name: 'Confirm removal' });
    expect(
      document.getElementById(confirmation.getAttribute('aria-describedby')!)?.textContent,
    ).toMatch(/backups/i);
    fireEvent.keyDown(screen.getByRole('button', { name: 'Keep folder' }), { key: 'Escape' });
    expect(document.activeElement).toBe(remove);
    fireEvent.click(remove);
    fireEvent.click(screen.getByRole('button', { name: 'Confirm removal' }));
    expect(props.onRemove).toHaveBeenCalledWith(folder);
  });

  it.each([
    ['Edit Documents', 'Include patterns'],
    ['Remove Documents', 'Remove Documents?'],
  ])('closes %s from its focused trigger with Escape and a second click', (name, drawer) => {
    setup();
    const trigger = screen.getByRole('button', { name });
    trigger.focus();
    fireEvent.click(trigger);
    expect(screen.queryByLabelText(drawer)).toBeTruthy();
    fireEvent.keyDown(trigger, { key: 'Escape' });
    expect(screen.queryByLabelText(drawer)).toBeNull();
    expect(document.activeElement).toBe(trigger);
    fireEvent.click(trigger);
    fireEvent.click(trigger);
    expect(screen.queryByLabelText(drawer)).toBeNull();
  });

  it('closes the token drawer from the fetch trigger and clears the token', () => {
    setup({ ...folder, source_kind: 'git', requires_token: true });
    const fetch = screen.getByRole('button', { name: 'Fetch and re-index Documents' });
    fetch.focus();
    fireEvent.click(fetch);
    fireEvent.change(screen.getByLabelText('Personal access token'), {
      target: { value: 'secret' },
    });
    fireEvent.keyDown(fetch, { key: 'Escape' });
    expect(screen.queryByLabelText('Personal access token')).toBeNull();
    expect(document.activeElement).toBe(fetch);
    fireEvent.click(fetch);
    expect((screen.getByLabelText('Personal access token') as HTMLInputElement).value).toBe('');
  });
});
