import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { UserSpaceCodeIndexesModal } from './UserSpaceCodeIndexesModal';

const reindex = vi.hoisted(() => vi.fn());
const listIndexes = vi.hoisted(() => vi.fn());
const saveSettings = vi.hoisted(() => vi.fn());
vi.mock('@/api/client', () => ({
  api: {
    getSettings: async () => ({
      settings: {
        userspace_code_index_enabled: true,
        search_mode: 'hybrid',
        embedding_provider: 'builtin',
      },
    }),
    updateSettings: saveSettings,
    listUserSpaceCodeIndexJobs: async () => [],
    listUserSpaceCodeIndexes: listIndexes,
    reindexUserSpaceCodeIndex: reindex,
  },
}));

const manuals = {
  workspace_id: 'ws',
  workspace_name: 'Manuals',
  updated_at: '2026-12-10T00:00:00Z',
  status: 'completed',
  search_mode: 'text',
  file_count: 2,
  chunk_count: 3,
  symbol_count: 4,
  dirty_path_count: 0,
};

beforeEach(() => {
  listIndexes.mockResolvedValue([manuals]);
  saveSettings.mockImplementation(async (settings) => settings);
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.resetAllMocks();
});

it('keeps ordinary workspace refresh separate from explicit adoption', async () => {
  render(<UserSpaceCodeIndexesModal isOpen onClose={vi.fn()} />);
  fireEvent.click(await screen.findByRole('button', { name: 'Reindex' }));
  expect(reindex).toHaveBeenCalledWith('ws');
  fireEvent.click(await screen.findByRole('button', { name: 'Change search settings' }));
  expect(screen.queryByRole('button', { name: 'Reindex' })).toBeNull();
  const mode = screen.getByLabelText('Search mode') as HTMLSelectElement;
  expect(document.activeElement).toBe(mode);
  expect(mode.value).toBe('text');
  fireEvent.click(screen.getByRole('button', { name: 'Cancel change' }));
  expect(screen.getByRole('button', { name: 'Reindex' })).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: 'Change search settings' }));
  fireEvent.change(mode, { target: { value: 'hybrid' } });
  expect(reindex).toHaveBeenCalledTimes(1);
  fireEvent.click(screen.getByRole('button', { name: 'Rebuild index' }));
  await waitFor(() => expect(reindex).toHaveBeenLastCalledWith('ws', 'hybrid'));
});

it('preserves an active edit across a poll that reorders two workspaces', async () => {
  vi.useFakeTimers({ toFake: ['setInterval', 'clearInterval'] });
  const parts = {
    ...manuals,
    workspace_id: 'parts',
    workspace_name: 'Parts',
    status: 'indexing',
    updated_at: '2026-12-11T00:00:00Z',
  };
  listIndexes.mockResolvedValueOnce([manuals, parts]).mockResolvedValue([
    { ...manuals, updated_at: '2026-12-12T00:00:00Z' },
    { ...parts, status: 'completed' },
  ]);
  render(<UserSpaceCodeIndexesModal isOpen onClose={vi.fn()} />);
  const row = within((await screen.findByText('Manuals')).closest('tr')!);
  fireEvent.click(row.getByRole('button', { name: 'Change search settings' }));
  const select = row.getByLabelText('Search mode') as HTMLSelectElement;
  fireEvent.change(select, { target: { value: 'hybrid' } });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(2000);
  });
  expect(listIndexes).toHaveBeenCalledTimes(2);
  expect(row.getByLabelText('Search mode')).toBe(select);
  expect(select.value).toBe('hybrid');
  fireEvent.click(row.getByRole('button', { name: 'Cancel change' }));
  const other = within(screen.getByText('Parts').closest('tr')!);
  fireEvent.click(other.getByRole('button', { name: 'Change search settings' }));
  expect(other.getByRole('button', { name: 'Rebuild index' })).toBeTruthy();
  expect(reindex).not.toHaveBeenCalled();
});

it('resets both the edit and row actions when indexing is disabled and re-enabled', async () => {
  const user = userEvent.setup();
  render(<UserSpaceCodeIndexesModal isOpen onClose={vi.fn()} />);
  await user.click(await screen.findByRole('button', { name: 'Change search settings' }));
  await user.selectOptions(screen.getByLabelText('Search mode'), 'hybrid');
  const toggle = screen.getByRole('checkbox', { name: /Enable User Space code indexing/ });
  await user.click(toggle);
  expect(await screen.findByRole('button', { name: 'Delete index' })).toBeTruthy();
  expect(screen.queryByRole('button', { name: 'Rebuild index' })).toBeNull();
  await user.click(toggle);
  await user.click(await screen.findByRole('button', { name: 'Change search settings' }));
  expect((screen.getByLabelText('Search mode') as HTMLSelectElement).value).toBe('text');
  expect(reindex).not.toHaveBeenCalled();
});

it('scopes keyboard focus to the open dialog and returns it to the opener', async () => {
  const user = userEvent.setup();
  const close = vi.fn();
  const view = (open: boolean) => (
    <>
      <button>Open indexes</button>
      <UserSpaceCodeIndexesModal isOpen={open} onClose={close} />
    </>
  );
  const { rerender } = render(view(false));
  const opener = screen.getByRole('button', { name: 'Open indexes' });
  opener.focus();
  await user.keyboard('{Escape}');
  expect(close).not.toHaveBeenCalled();
  rerender(view(true));
  const dialog = screen.getByRole('dialog', { name: 'User Space Code Indexes' });
  const dismiss = within(dialog).getByRole('button', { name: /Close/ });
  await waitFor(() => expect(document.activeElement).toBe(dismiss));
  await user.tab({ shift: true });
  expect(document.activeElement).toBe(within(dialog).getByRole('button', { name: 'Delete index' }));
  await user.keyboard('{Escape}');
  expect(close).toHaveBeenCalledTimes(1);
  rerender(view(false));
  expect(document.activeElement).toBe(opener);
});
