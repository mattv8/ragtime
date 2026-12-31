// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { readFileSync } from 'node:fs';
// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { cwd } from 'node:process';
// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { getRuleBody } from '@/testHelpers/cssRuleUtils';

const readStyle = (path: string): string => readFileSync(join(cwd(), 'src', path), 'utf8');
const scope = ":root:not([data-theme-pack='modern']) #desktop-workbench";

describe('desktop page styles', () => {
  it('scopes page layout and contrast changes away from Modern', () => {
    const css = readStyle('styles/desktop-pages.css');
    expect(
      getRuleBody(css, `${scope} :is(#workbench-indexer-route, #workbench-tools-route)`),
    ).toContain('gap: 16px');
    expect(getRuleBody(css, `${scope} .meta-pill.indexing`)).toContain('animation: none');
    expect(getRuleBody(css, `${scope} .wizard-progress`)).toContain('flex-wrap: wrap');
  });

  it('preserves inline destructive confirmations and constrains settings', () => {
    const css = readStyle('styles/desktop-settings.css');
    expect(
      getRuleBody(css, `${scope} #desktop-settings .btn-danger:not([aria-describedby])`),
    ).toContain('background: transparent');
    expect(getRuleBody(css, `${scope} #desktop-settings .settings-accordion-body > *`)).toContain(
      'max-width: 960px',
    );
    expect(
      getRuleBody(
        css,
        ':root:not([data-theme-pack]) #desktop-workbench #desktop-settings .btn-danger:not([aria-describedby])',
      ),
    ).toContain('color-mix(in srgb, var(--color-error) 65%, var(--color-text-primary))');
  });

  it('keeps ordinary badges legible without changing colored states or completed steps', () => {
    const css = readStyle('styles/desktop-pages.css');
    expect(
      getRuleBody(
        css,
        `${scope} #tools-connections .tool-card-badges .tool-badge:not(.badge-warning, .tool-skills-badge)`,
      ),
    ).toContain('background: transparent');
    expect(getRuleBody(css, `${scope} #workbench-indexer-route .memory-badge`)).toContain(
      'background: transparent',
    );
    expect(
      getRuleBody(css, `${scope} .wizard-step.navigable:not(.active, .completed) .step-number`),
    ).toContain('color: var(--color-text-primary)');
  });

  it('keeps theme previews independent of the active surface and focus visible', () => {
    const css = readStyle('components/settings/desktop-appearance.css');
    const card = `${scope} #desktop-appearance .appearance-theme-card`;
    expect(getRuleBody(css, `${card}:hover`)).toContain(
      'background: var(--appearance-card-background)',
    );
    expect(getRuleBody(css, `${card}:focus-visible`)).toContain(
      'outline: 2px solid var(--color-focus)',
    );
    expect(getRuleBody(css, `${card}[aria-pressed='true']`)).toContain(
      '0 0 0 2px var(--color-primary)',
    );
    expect(css).toContain('@media (forced-colors: active)');
  });

  it('lays out the search controls responsively without overriding coarse minimums', () => {
    const css = readStyle('styles/desktop-folders.css');
    expect(getRuleBody(css, '#desktop-folder-query')).toContain(
      'grid-template-columns: minmax(10rem, 14rem) minmax(0, 1fr) auto',
    );
    expect(getRuleBody(css, '@media (max-width: 560px)')).toContain(
      'grid-template-columns: minmax(0, 1fr)',
    );
    expect(getRuleBody(css, '#desktop-folder-query :is(input, select):focus')).toContain(
      'box-shadow: none',
    );
    expect(getRuleBody(css, '#desktop-folder-query :is(input, select, button)')).not.toContain(
      'min-height',
    );
    expect(getRuleBody(css, "#desktop-folder-query input[type='search']")).toContain(
      'padding: 0 14px',
    );
    expect(getRuleBody(css, '#desktop-folder-query select')).toContain('padding: 0 40px 0 14px');
  });
});
