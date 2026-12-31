import { cleanup, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { readFileSync } from 'node:fs';
// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { join } from 'node:path';
// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { cwd } from 'node:process';
import { useState } from 'react';
import type { ReactNode } from 'react';
import { afterEach, describe, expect, it } from 'vitest';

import {
  DESKTOP_SETTINGS_SECTION_IDS,
  DesktopSettings,
  type DesktopSettingsRequest,
  type DesktopSettingsSection,
  type DesktopSettingsSectionId,
} from './DesktopSettings';

afterEach(() => {
  cleanup();
});

type SectionOverrides = Partial<Record<DesktopSettingsSectionId, DesktopSettingsSection>>;

function makeSections(overrides: SectionOverrides = {}) {
  return Object.fromEntries(
    DESKTOP_SETTINGS_SECTION_IDS.map((id) => [
      id,
      overrides[id] ?? {
        content: <p>{`${id} content`}</p>,
        status: <span>{`${id} status`}</span>,
      },
    ]),
  ) as Record<DesktopSettingsSectionId, DesktopSettingsSection>;
}

function StatefulChild(): ReactNode {
  const [count, setCount] = useState(0);
  return (
    <button type="button" onClick={() => setCount((value) => value + 1)}>
      {`Clicks ${count}`}
    </button>
  );
}

function getSectionButton(title: string): HTMLElement {
  return screen.getByRole('button', { name: new RegExp(title) });
}

function getFilterInput(): HTMLElement {
  return screen.getByRole('textbox', { name: 'Filter settings' });
}

function isOpen(title: string): boolean {
  return getSectionButton(title).getAttribute('aria-expanded') === 'true';
}

function getItem(id: DesktopSettingsSectionId): HTMLElement {
  const item = document.querySelector<HTMLElement>(`[data-desktop-settings-item="${id}"]`);
  if (!item) {
    throw new Error(`Missing settings item ${id}`);
  }
  return item;
}

function isItemVisible(id: DesktopSettingsSectionId): boolean {
  return !getItem(id).hasAttribute('hidden');
}

describe('DesktopSettings', () => {
  it('renders the eight sections closed by default with their status', () => {
    render(<DesktopSettings sections={makeSections()} />);

    expect(DESKTOP_SETTINGS_SECTION_IDS).toHaveLength(8);
    for (const title of [
      'AI Models',
      'Ragtime servers',
      'MCP servers',
      'Appearance',
      'Startup & background',
      'Agent behavior',
      'Data & backups',
      'Help & diagnostics',
    ]) {
      expect(isOpen(title)).toBe(false);
    }
    expect(screen.getByText('mcp-servers status')).toBeTruthy();
  });

  it('opens initially requested sections', () => {
    render(<DesktopSettings sections={makeSections()} initialOpen={['startup', 'help']} />);

    expect(isOpen('Startup & background')).toBe(true);
    expect(isOpen('Help & diagnostics')).toBe(true);
    expect(isOpen('Data & backups')).toBe(false);
  });

  it('gives each section header a stable highlight id', () => {
    render(<DesktopSettings sections={makeSections()} />);

    expect(document.getElementById('desktop-settings-appearance')?.tagName).toBe('BUTTON');
    expect(document.getElementById('desktop-settings-llm-providers')?.tagName).toBe('BUTTON');
  });

  it('filters sections by keyword and reports matches in a persistent live region', async () => {
    const user = userEvent.setup();
    render(<DesktopSettings sections={makeSections()} />);
    const results = document.getElementById('desktop-settings-results');

    expect(results?.getAttribute('role')).toBe('status');
    expect(results?.textContent).toBe('');

    await user.type(getFilterInput(), 'mcp');

    await waitFor(() => expect(isItemVisible('appearance')).toBe(false));
    expect(isItemVisible('mcp-servers')).toBe(true);
    expect(getSectionButton('MCP servers')).toBeTruthy();
    expect(results?.textContent).toBe('1 matching section.');

    await user.clear(getFilterInput());
    await user.type(getFilterInput(), 'zzz-no-match');

    await waitFor(() => expect(results?.textContent).toBe('No settings match this filter.'));
    for (const id of DESKTOP_SETTINGS_SECTION_IDS) {
      expect(isItemVisible(id)).toBe(false);
    }
  });

  it.each([
    ['iterations', 'agent-behavior'],
    ['password', 'data'],
    ['executable', 'llm-providers'],
    ['paired', 'ragtime-server'],
  ] as const)('finds the control noun %s in the %s section', async (query, id) => {
    const user = userEvent.setup();
    render(<DesktopSettings sections={makeSections()} />);

    await user.type(getFilterInput(), query);

    await waitFor(() => {
      expect(isItemVisible(id)).toBe(true);
      for (const other of DESKTOP_SETTINGS_SECTION_IDS.filter((item) => item !== id)) {
        expect(isItemVisible(other)).toBe(false);
      }
    });
  });

  it('opens matching sections while filtering and keeps them closed after a manual collapse', async () => {
    const user = userEvent.setup();
    render(<DesktopSettings sections={makeSections()} />);

    await user.type(getFilterInput(), 'appearance');
    await waitFor(() => expect(isOpen('Appearance')).toBe(true));

    await user.click(getSectionButton('Appearance'));
    expect(isOpen('Appearance')).toBe(false);
  });

  it('preserves manual open state across filtering and clearing', async () => {
    const user = userEvent.setup();
    render(<DesktopSettings sections={makeSections()} />);

    await user.click(getSectionButton('Data & backups'));
    expect(isOpen('Data & backups')).toBe(true);

    await user.type(getFilterInput(), 'mcp');
    await waitFor(() => expect(isItemVisible('data')).toBe(false));

    await user.click(screen.getByRole('button', { name: 'Clear all filters' }));
    await waitFor(() => expect(isOpen('Data & backups')).toBe(true));
  });

  it('keeps stateful child content mounted and its state across filtering', async () => {
    const user = userEvent.setup();
    render(
      <DesktopSettings
        sections={makeSections({
          data: { content: <StatefulChild />, status: undefined },
        })}
        initialOpen={['data']}
      />,
    );

    await user.click(screen.getByRole('button', { name: 'Clicks 0' }));
    await user.click(screen.getByRole('button', { name: 'Clicks 1' }));
    expect(screen.getByRole('button', { name: 'Clicks 2' })).toBeTruthy();

    await user.type(getFilterInput(), 'mcp');
    await waitFor(() => expect(isItemVisible('data')).toBe(false));

    expect(screen.getByText('Clicks 2')).toBeTruthy();

    await user.click(screen.getByRole('button', { name: 'Clear all filters' }));
    await waitFor(() => expect(isItemVisible('data')).toBe(true));
    expect(screen.getByRole('button', { name: 'Clicks 2' })).toBeTruthy();
  });

  it('opens a requested section and keeps it visible while filtering', async () => {
    const user = userEvent.setup();
    const { rerender } = render(<DesktopSettings sections={makeSections()} />);

    await user.type(getFilterInput(), 'mcp');
    await waitFor(() => expect(isItemVisible('appearance')).toBe(false));

    const request: DesktopSettingsRequest = { id: 'appearance', request: 1 };
    rerender(<DesktopSettings sections={makeSections()} requestedSection={request} />);

    expect(isOpen('Appearance')).toBe(true);
    expect(isItemVisible('appearance')).toBe(true);
    expect(isItemVisible('mcp-servers')).toBe(true);
  });

  it('reopens a section when the same id is requested again after a collapse', async () => {
    const user = userEvent.setup();
    const { rerender } = render(
      <DesktopSettings sections={makeSections()} requestedSection={{ id: 'data', request: 1 }} />,
    );
    expect(isOpen('Data & backups')).toBe(true);

    await user.click(getSectionButton('Data & backups'));
    expect(isOpen('Data & backups')).toBe(false);

    rerender(
      <DesktopSettings sections={makeSections()} requestedSection={{ id: 'data', request: 2 }} />,
    );
    expect(isOpen('Data & backups')).toBe(true);
  });

  it('drops a navigation pin made while unfiltered so later filters hide that section', async () => {
    const user = userEvent.setup();
    const { rerender } = render(
      <DesktopSettings
        sections={makeSections()}
        requestedSection={{ id: 'mcp-servers', request: 1 }}
      />,
    );
    expect(isOpen('MCP servers')).toBe(true);

    await user.type(getFilterInput(), 'appearance');
    await waitFor(() => expect(isItemVisible('mcp-servers')).toBe(false));
    expect(isItemVisible('appearance')).toBe(true);

    rerender(
      <DesktopSettings
        sections={makeSections()}
        requestedSection={{ id: 'mcp-servers', request: 1 }}
      />,
    );
    expect(isItemVisible('mcp-servers')).toBe(false);
  });

  it('clears a navigation pin made during a filter when the query is cleared', async () => {
    const user = userEvent.setup();
    const { rerender } = render(<DesktopSettings sections={makeSections()} />);

    await user.type(getFilterInput(), 'appearance');
    await waitFor(() => expect(isItemVisible('mcp-servers')).toBe(false));

    rerender(
      <DesktopSettings
        sections={makeSections()}
        requestedSection={{ id: 'mcp-servers', request: 1 }}
      />,
    );
    expect(isItemVisible('mcp-servers')).toBe(true);
    expect(isOpen('MCP servers')).toBe(true);

    await user.click(screen.getByRole('button', { name: 'Clear all filters' }));
    await waitFor(() => expect(isItemVisible('mcp-servers')).toBe(true));
    expect(isItemVisible('appearance')).toBe(true);

    await user.type(getFilterInput(), 'appearance');
    await waitFor(() => expect(isItemVisible('mcp-servers')).toBe(false));
  });

  it('keeps a navigated section mounted with its state when a later search hides it', async () => {
    const user = userEvent.setup();
    render(
      <DesktopSettings
        sections={makeSections({
          'mcp-servers': { content: <StatefulChild /> },
        })}
        requestedSection={{ id: 'mcp-servers', request: 1 }}
      />,
    );

    await user.click(screen.getByRole('button', { name: 'Clicks 0' }));
    await user.type(getFilterInput(), 'appearance');
    await waitFor(() => expect(isItemVisible('mcp-servers')).toBe(false));

    expect(screen.getByText('Clicks 1')).toBeTruthy();
  });

  it('matches the sticky filter toolbar background to the workbench canvas', () => {
    const css = readFileSync(join(cwd(), 'src/styles/desktop-settings.css'), 'utf8');
    const toolbarRule = css.match(/^#desktop-settings-toolbar\s*\{(?<body>[^}]*)\}/m);

    expect(toolbarRule?.groups?.body).toContain(
      'background: var(--color-workbench, var(--color-bg-primary));',
    );
  });

  it('uses inverse text on the Modern danger button for readable contrast', () => {
    const css = readFileSync(join(cwd(), 'src/styles/desktop-settings.css'), 'utf8');
    const dangerRule = css.match(
      /^\[data-theme-pack='modern'\] #desktop-settings \.btn-danger\s*\{(?<body>[^}]*)\}/m,
    );

    expect(dangerRule?.groups?.body).toContain('color: var(--color-text-inverse);');
  });
});
