import { cleanup, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { IndexCard } from './IndexCard';

afterEach(cleanup);

describe('IndexCard', () => {
  it('omits the toggle and preserves source identity when no toggle is supplied', () => {
    const { container } = render(
      <IndexCard title="Folder" dataAttributes={{ 'data-source-id': 'folder-1' }} />,
    );
    expect(screen.queryByRole('checkbox')).toBeNull();
    expect(container.querySelector('[data-source-id="folder-1"]')?.className).not.toContain(
      'index-disabled',
    );
  });

  it('labels toggle and edit actions with the source title', () => {
    render(
      <IndexCard
        title="Folder"
        onToggle={vi.fn()}
        onEditTitle={vi.fn()}
        onEditDescription={vi.fn()}
      />,
    );
    expect(screen.getByRole('checkbox', { name: 'Enable Folder' })).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Edit Folder name' })).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Edit Folder description' })).toBeTruthy();
  });

  it('keeps the index title in the toggle label when a custom toggle title is supplied', () => {
    render(<IndexCard title="Folder" onToggle={vi.fn()} toggleTitle="Enabled for RAG" />);
    expect(screen.getByRole('checkbox', { name: 'Folder: Enabled for RAG' })).toBeTruthy();
  });
  it('disables the toggle checkbox when toggleDisabled is true', async () => {
    const user = userEvent.setup();
    const onToggle = vi.fn();

    render(
      <IndexCard title="Git index" enabled={true} onToggle={onToggle} toggleDisabled={true} />,
    );

    const checkbox = screen.getByRole('checkbox');
    expect((checkbox as HTMLInputElement).disabled).toBe(true);

    await user.click(checkbox);
    expect(onToggle).not.toHaveBeenCalled();
  });
});
