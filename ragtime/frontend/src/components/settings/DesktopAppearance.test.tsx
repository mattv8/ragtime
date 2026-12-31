import { cleanup, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { DesktopAppearance } from './DesktopAppearance';

afterEach(() => {
  cleanup();
});

function renderAppearance(overrides: Partial<Parameters<typeof DesktopAppearance>[0]> = {}) {
  const props = {
    theme: 'default' as const,
    mode: 'system' as const,
    zoom: 100,
    onThemeChange: vi.fn(),
    onModeChange: vi.fn(),
    onZoomChange: vi.fn(),
    ...overrides,
  };
  render(<DesktopAppearance {...props} />);
  return props;
}

function modeGroup(): HTMLElement {
  return document.getElementById('desktop-appearance-mode') as HTMLElement;
}

function zoomGroup(): HTMLElement {
  return document.getElementById('desktop-appearance-zoom') as HTMLElement;
}

describe('DesktopAppearance', () => {
  it('exposes stable identities for the section and its controls', () => {
    renderAppearance();

    expect(document.getElementById('desktop-appearance')).toBeTruthy();
    expect(modeGroup().getAttribute('role')).toBe('group');
    expect(zoomGroup().getAttribute('role')).toBe('group');
    expect(document.getElementById('appearance-theme-grid')).toBeTruthy();
  });

  it('names the section with a visually hidden heading instead of a duplicate title', () => {
    renderAppearance();

    const section = document.getElementById('desktop-appearance') as HTMLElement;
    expect(section.getAttribute('aria-labelledby')).toBe('desktop-appearance-title');
    const heading = document.getElementById('desktop-appearance-title') as HTMLElement;
    expect(heading.textContent).toBe('Appearance');
    expect(heading.style.position).toBe('absolute');
  });

  it('labels the theme chooser group with the visible Theme label', () => {
    renderAppearance();

    const group = screen.getByRole('group', { name: 'Theme' });
    const labelId = group.getAttribute('aria-labelledby');
    expect(labelId).toBeTruthy();
    expect(document.getElementById(labelId as string)?.textContent).toBe('Theme');
    expect(within(group).getAllByRole('button').length).toBeGreaterThan(0);
  });

  it('reports theme selection through the shared picker', async () => {
    const props = renderAppearance();

    await userEvent.click(
      document.querySelector('[data-appearance-theme-card="serif"]') as HTMLElement,
    );

    expect(props.onThemeChange).toHaveBeenCalledWith('serif');
  });

  it('marks the active color mode and reports each mode choice', async () => {
    const props = renderAppearance({ mode: 'light' });
    const group = within(modeGroup());

    expect(group.getByRole('button', { name: 'Light' }).getAttribute('aria-pressed')).toBe('true');
    expect(group.getByRole('button', { name: 'System' }).getAttribute('aria-pressed')).toBe(
      'false',
    );

    await userEvent.click(group.getByRole('button', { name: 'Dark' }));
    await userEvent.click(group.getByRole('button', { name: 'System' }));

    expect(props.onModeChange).toHaveBeenNthCalledWith(1, 'dark');
    expect(props.onModeChange).toHaveBeenNthCalledWith(2, 'system');
  });

  it('steps zoom in 10 percent increments and reports the new value', async () => {
    const props = renderAppearance({ zoom: 100 });
    const group = within(zoomGroup());

    expect(group.getByText('100%')).toBeTruthy();
    await userEvent.click(group.getByRole('button', { name: 'Zoom in' }));
    await userEvent.click(group.getByRole('button', { name: 'Zoom out' }));

    expect(props.onZoomChange).toHaveBeenNthCalledWith(1, 110);
    expect(props.onZoomChange).toHaveBeenNthCalledWith(2, 90);
  });

  it('disables zoom controls at the 80 and 200 percent bounds', () => {
    const { unmount } = render(
      <DesktopAppearance
        theme="default"
        mode="system"
        zoom={80}
        onThemeChange={() => {}}
        onModeChange={() => {}}
        onZoomChange={() => {}}
      />,
    );
    expect(
      (within(zoomGroup()).getByRole('button', { name: 'Zoom out' }) as HTMLButtonElement).disabled,
    ).toBe(true);
    unmount();

    render(
      <DesktopAppearance
        theme="default"
        mode="system"
        zoom={200}
        onThemeChange={() => {}}
        onModeChange={() => {}}
        onZoomChange={() => {}}
      />,
    );
    expect(
      (within(zoomGroup()).getByRole('button', { name: 'Zoom in' }) as HTMLButtonElement).disabled,
    ).toBe(true);
  });

  it('shows an inline error alert when provided', () => {
    renderAppearance({ error: 'Zoom could not be applied.' });

    expect(screen.getByRole('alert').textContent).toBe('Zoom could not be applied.');
  });

  it('omits the error alert when there is no error', () => {
    renderAppearance();

    expect(screen.queryByRole('alert')).toBeNull();
  });
});
