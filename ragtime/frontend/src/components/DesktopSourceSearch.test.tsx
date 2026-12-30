import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { previewDesktopFile, searchDesktopSources } from '@/api/desktopIndexer';
import type { DesktopIndexSource, DesktopSearchMatch } from '@/api/desktopIndexer';
import { DesktopSourceSearch } from './DesktopSourceSearch';

vi.mock('@/api/desktopIndexer', () => ({
  searchDesktopSources: vi.fn(),
  previewDesktopFile: vi.fn(),
}));

const folder: DesktopIndexSource = {
  id: 'one',
  source_kind: 'folder',
  label: 'Notes',
  state: 'ready',
  processed: 0,
  skipped: 0,
  search_mode: 'text',
  include_code: false,
  file_patterns: [],
  exclude_patterns: [],
};
const git: DesktopIndexSource = { ...folder, id: 'two', source_kind: 'git', label: 'Repo' };
const folderMatch: DesktopSearchMatch = {
  grant_id: 'one',
  source_kind: 'folder',
  path: 'notes.txt',
  ordinal: 0,
  content: 'excerpt',
  score: 1,
};
const gitMatch: DesktopSearchMatch = {
  ...folderMatch,
  grant_id: undefined,
  source_id: 'git:two',
  source_kind: 'git',
  path: 'code.ts',
};

beforeEach(() => {
  vi.mocked(searchDesktopSources).mockResolvedValue([]);
  vi.mocked(previewDesktopFile).mockResolvedValue({ content: '<img src=x>' });
});
afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

function search() {
  fireEvent.change(screen.getByRole('searchbox'), { target: { value: '  query  ' } });
  fireEvent.click(screen.getByRole('button', { name: 'Search' }));
}

describe('DesktopSourceSearch', () => {
  it('collapses an open preview without fetching it again', async () => {
    vi.mocked(searchDesktopSources).mockResolvedValue([folderMatch]);
    render(<DesktopSourceSearch sources={[folder]} resetKey="a" />);
    search();
    const result = await screen.findByRole('button', { name: 'Notes / notes.txt' });
    fireEvent.click(result);
    await screen.findByLabelText('File preview');
    fireEvent.click(result);
    expect(screen.queryByLabelText('File preview')).toBeNull();
    expect(previewDesktopFile).toHaveBeenCalledTimes(1);
  });
  it('explains an empty search result', async () => {
    render(<DesktopSourceSearch sources={[folder]} resetKey="a" />);
    search();
    expect(
      await screen.findByText('No matches. Try different words or another source.'),
    ).toBeTruthy();
  });
  it.each([
    ['', undefined],
    ['folder:one', { grant_id: 'one' }],
    ['git:two', { source_id: 'git:two' }],
  ])('searches scope %s', async (scope, expected) => {
    render(<DesktopSourceSearch sources={[folder, git]} resetKey="a" />);
    fireEvent.change(screen.getByLabelText('Source'), { target: { value: scope } });
    search();
    await waitFor(() =>
      expected
        ? expect(searchDesktopSources).toHaveBeenCalledWith('query', expected)
        : expect(searchDesktopSources).toHaveBeenCalledWith('query'),
    );
  });

  it('disables sources requiring reselection', () => {
    render(<DesktopSourceSearch sources={[{ ...folder, state: 'reselect' }]} resetKey="a" />);
    expect(
      (screen.getByRole('option', { name: 'Notes (select again)' }) as HTMLOptionElement).disabled,
    ).toBe(true);
  });

  it.each([
    [folderMatch, 'Notes / notes.txt', { grant_id: 'one' }],
    [gitMatch, 'Repo / code.ts', { source_id: 'git:two' }],
  ])('previews source content as plain text', async (match, label, expected) => {
    vi.mocked(searchDesktopSources).mockResolvedValue([match]);
    render(<DesktopSourceSearch sources={[folder, git]} resetKey="a" />);
    search();
    fireEvent.click(await screen.findByRole('button', { name: label }));
    const preview = await screen.findByLabelText('File preview');
    expect(preview.textContent).toBe('<img src=x>');
    expect(preview.querySelector('img')).toBeNull();
    expect(previewDesktopFile).toHaveBeenCalledWith(match.path, expected);
  });

  it('discards a pending preview on reset', async () => {
    let resolvePreview!: (value: { content: string }) => void;
    vi.mocked(searchDesktopSources).mockResolvedValue([folderMatch]);
    vi.mocked(previewDesktopFile).mockReturnValue(
      new Promise((resolve) => (resolvePreview = resolve)),
    );
    const { rerender } = render(<DesktopSourceSearch sources={[folder]} resetKey="a" />);
    search();
    fireEvent.click(await screen.findByRole('button', { name: 'Notes / notes.txt' }));
    rerender(<DesktopSourceSearch sources={[folder]} resetKey="b" />);
    await act(async () => resolvePreview({ content: 'stale content' }));
    expect(screen.queryByText('stale content')).toBeNull();
    expect((screen.getByRole('searchbox') as HTMLInputElement).value).toBe('');
  });

  it('reports search errors', async () => {
    vi.mocked(searchDesktopSources).mockRejectedValue(new Error('failure'));
    render(<DesktopSourceSearch sources={[folder]} resetKey="a" />);
    search();
    expect(await screen.findByRole('alert')).toBeTruthy();
  });

  it('reports preview errors', async () => {
    vi.mocked(searchDesktopSources).mockResolvedValue([folderMatch]);
    vi.mocked(previewDesktopFile).mockRejectedValue(new Error('failure'));
    render(<DesktopSourceSearch sources={[folder]} resetKey="a" />);
    search();
    fireEvent.click(await screen.findByRole('button', { name: 'Notes / notes.txt' }));
    expect(await screen.findByRole('alert')).toBeTruthy();
  });
});
