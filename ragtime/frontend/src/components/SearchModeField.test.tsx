import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { SearchRebuild } from './SearchModeField';

afterEach(cleanup);

it('preserves cancel on external disable and restores focus after Escape', () => {
  const onEditingChange = vi.fn();
  const props = { id: 'search', onEditingChange, onRebuild: vi.fn() };
  const { rerender } = render(<SearchRebuild {...props} />);
  const trigger = screen.getByRole('button', { name: 'Change search settings' });
  fireEvent.click(trigger);
  expect(document.activeElement).toBe(screen.getByLabelText('Search mode'));
  rerender(<SearchRebuild {...props} disabled />);
  const cancel = screen.getByRole('button', { name: 'Cancel change' }) as HTMLButtonElement;
  expect(cancel.disabled).toBe(false);
  fireEvent.click(cancel);
  expect(document.activeElement?.getAttribute('data-search-rebuild')).toBe('search');
  rerender(<SearchRebuild {...props} />);
  fireEvent.click(trigger);
  fireEvent.keyDown(screen.getByLabelText('Search mode'), { key: 'Escape' });
  expect(document.activeElement).toBe(trigger);
  expect(onEditingChange.mock.calls).toEqual([[true], [false], [true], [false]]);
  expect(props.onRebuild).not.toHaveBeenCalled();
});

it.each([408, 500])('closes the editor without offering a blind retry after %i', async (status) => {
  const onEditingChange = vi.fn();
  const onRebuild = vi.fn().mockRejectedValue({ status });
  render(<SearchRebuild id="search" onEditingChange={onEditingChange} onRebuild={onRebuild} />);
  const trigger = screen.getByRole('button', {
    name: 'Change search settings',
  }) as HTMLButtonElement;
  fireEvent.click(trigger);
  fireEvent.click(screen.getByRole('button', { name: 'Rebuild index' }));
  expect((await screen.findByRole('alert')).textContent).toMatch(/check indexing jobs/i);
  expect(trigger.disabled).toBe(true);
  expect(onEditingChange).toHaveBeenLastCalledWith(false);
});

it('waits for hybrid provider disclosure but allows a deliberate text rebuild', async () => {
  const onEditingChange = vi.fn();
  const onRebuild = vi.fn().mockResolvedValue({});
  render(
    <SearchRebuild
      id="search"
      mode="hybrid"
      defaults={{ status: 'loading', retry: vi.fn(), requestKey: 0 }}
      onEditingChange={onEditingChange}
      onRebuild={onRebuild}
    />,
  );
  fireEvent.click(screen.getByRole('button', { name: 'Change search settings' }));
  const rebuild = screen.getByRole('button', { name: 'Rebuild index' }) as HTMLButtonElement;
  expect(rebuild.disabled).toBe(true);
  fireEvent.change(screen.getByLabelText('Search mode'), { target: { value: 'text' } });
  fireEvent.click(rebuild);
  await screen.findByText(/queued/i);
  expect(onRebuild).toHaveBeenCalledWith('text');
  expect(onEditingChange).toHaveBeenLastCalledWith(false);
});
