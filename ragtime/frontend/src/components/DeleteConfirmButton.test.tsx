import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { DeleteConfirmButton } from './DeleteConfirmButton';

afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

it('preserves its default labels and confirmation title', () => {
  vi.useFakeTimers();
  const onDelete = vi.fn();
  const view = render(<DeleteConfirmButton onDelete={onDelete} />);
  const button = screen.getByRole('button', { name: 'Delete' });
  expect(button.title).toBe('Delete');
  fireEvent.click(button);
  expect(button.title).toBe('Click to confirm deletion');
  expect(button.textContent).toBe('Confirm? (3)');
  act(() => vi.advanceTimersByTime(3000));
  view.rerender(<DeleteConfirmButton onDelete={onDelete} deleting />);
  expect(button.textContent).toBe('Deleting...');
});
