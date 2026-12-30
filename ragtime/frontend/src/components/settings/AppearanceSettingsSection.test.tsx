import { cleanup, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { AppearanceSettingsSection } from './AppearanceSettingsSection';

afterEach(() => {
  cleanup();
});

function renderSection(isAdmin: boolean) {
  const setDefaultThemePack = vi.fn();
  const onToggle = vi.fn();
  render(
    <AppearanceSettingsSection
      open
      onToggle={onToggle}
      formData={{}}
      settings={null}
      setFormData={vi.fn()}
      defaultThemePack="default"
      setDefaultThemePack={setDefaultThemePack}
      isAdmin={isAdmin}
      handleSaveBranding={vi.fn()}
      brandingSaving={false}
    />,
  );
  return { setDefaultThemePack, onToggle };
}

describe('AppearanceSettingsSection (web)', () => {
  it('keeps the web section, fieldset, and theme grid hooks', () => {
    renderSection(true);

    expect(document.querySelector('[data-settings-accordion-section="appearance"]')).toBeTruthy();
    expect(document.getElementById('setting-appearance')).toBeTruthy();
    expect(document.getElementById('appearance-theme-grid')).toBeTruthy();
    expect(document.querySelectorAll('[data-appearance-theme-card]').length).toBeGreaterThan(0);
  });

  it('lets admins choose the default theme pack', async () => {
    const { setDefaultThemePack } = renderSection(true);

    await userEvent.click(
      document.querySelector('[data-appearance-theme-card="modern"]') as HTMLElement,
    );

    expect(setDefaultThemePack).toHaveBeenCalledWith('modern');
  });

  it('disables theme cards and hides save for non-admins', () => {
    renderSection(false);

    const cards = document.querySelectorAll<HTMLButtonElement>('[data-appearance-theme-card]');
    for (const card of cards) {
      expect(card.disabled).toBe(true);
    }
    expect(screen.queryByRole('button', { name: 'Save Appearance' })).toBeNull();
  });
});
