import { cleanup, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { THEME_PACKS } from '@/theme';
import { ThemePackPicker } from './ThemePackPicker';

afterEach(() => {
  cleanup();
});

describe('ThemePackPicker', () => {
  it('renders one card per theme pack inside the stable web grid', () => {
    const { container } = render(<ThemePackPicker value="default" onChange={() => {}} />);

    const grid = container.querySelector('#appearance-theme-grid');
    expect(grid?.getAttribute('data-workbench-boundary')).toBe('appearance-theme-grid');
    expect(container.querySelectorAll('button.appearance-theme-card')).toHaveLength(
      THEME_PACKS.length,
    );
    for (const pack of THEME_PACKS) {
      const card = container.querySelector(`[data-appearance-theme-card="${pack.id}"]`);
      expect(card?.getAttribute('data-theme-pack-card')).toBe(pack.id);
    }
  });

  it('marks only the selected pack as pressed and shows its check', () => {
    const { container } = render(<ThemePackPicker value="modern" onChange={() => {}} />);

    for (const pack of THEME_PACKS) {
      const card = container.querySelector(`[data-appearance-theme-card="${pack.id}"]`);
      expect(card?.getAttribute('aria-pressed')).toBe(pack.id === 'modern' ? 'true' : 'false');
    }
    expect(container.querySelectorAll('.appearance-theme-card-check')).toHaveLength(1);
  });

  it('reports the chosen pack id on click', async () => {
    const onChange = vi.fn();
    render(<ThemePackPicker value="default" onChange={onChange} />);

    await userEvent.click(screen.getByRole('button', { name: new RegExp(THEME_PACKS[2].label) }));

    expect(onChange).toHaveBeenCalledTimes(1);
    expect(onChange).toHaveBeenCalledWith(THEME_PACKS[2].id);
  });

  it('does not report clicks when disabled', async () => {
    const onChange = vi.fn();
    render(<ThemePackPicker value="default" onChange={onChange} disabled />);

    for (const button of screen.getAllByRole('button')) {
      expect((button as HTMLButtonElement).disabled).toBe(true);
    }
    await userEvent.click(screen.getAllByRole('button')[0]);
    expect(onChange).not.toHaveBeenCalled();
  });
});
