// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { readFileSync } from 'node:fs';
// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { cwd } from 'node:process';
// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { join } from 'node:path';

import { describe, expect, it } from 'vitest';

import { getRuleBody } from '@/testHelpers/cssRuleUtils';

const css = readFileSync(join(cwd(), 'src/styles/instruction-skills.css'), 'utf8');

describe('instruction skills style contracts', () => {
  it('uses readable scoped ink for empty content and the Skills menu description', () => {
    expect(getRuleBody(css, '.instruction-skills-empty > h4')).toContain(
      'color: var(--color-text-primary);',
    );
    for (const selector of [
      '.instruction-skills-empty > p',
      '[data-instruction-skills-menu-description]',
    ]) {
      expect(getRuleBody(css, selector)).toContain('color: var(--color-text-secondary);');
    }
    const toolsPanel = readFileSync(join(cwd(), 'src/components/ToolsPanel.tsx'), 'utf8');
    expect(toolsPanel).toContain('<span data-instruction-skills-menu-description>');
  });

  it('keeps mono fields above global input specificity and preserves coarse-pointer sizing', () => {
    const selector = '#instruction-skills-dialog .instruction-skills-mono';
    expect(getRuleBody(css, selector)).toContain('font-family: var(--font-mono);');
    expect(getRuleBody(css, selector)).toContain('font-size: var(--text-sm);');
    expect(getRuleBody(getRuleBody(css, '@media (pointer: coarse)'), selector)).toContain(
      'font-size: 16px;',
    );
  });

  it('keeps the Always badge tinted above the shared tool-badge rule', () => {
    const badge = getRuleBody(css, '.tool-badge.instruction-skill-badge-always');
    expect(badge).toContain('background: var(--color-primary-light);');
    expect(badge).toContain('border-color: var(--color-primary-border);');
    expect(badge).toContain('color: var(--color-text-primary);');
  });

  it('lets Description use its two rows and removes only empty validation spacing', () => {
    expect(getRuleBody(css, '#instruction-skill-description')).toContain('min-height: 0;');
    expect(css).toContain(
      '#instruction-skill-name-error:empty,\n#instruction-skill-description-error:empty {',
    );
    expect(getRuleBody(css, '#instruction-skill-description-error:empty')).toContain(
      'display: none;',
    );
  });

  it('outlines toggle thumbs and focus in forced colors while preserving distinct positions', () => {
    const forcedColors = getRuleBody(css, '@media (forced-colors: active)');
    const toggle = '#instruction-skills-dialog .instruction-skill-row-toggle';
    const thumb = getRuleBody(forcedColors, `${toggle} .toggle-slider::before`);
    expect(thumb).toContain('border: 2px solid ButtonText;');
    expect(thumb).toContain('background: Canvas;');
    expect(thumb).toContain('transform: translateX(0);');
    const checked = getRuleBody(forcedColors, `${toggle} input:checked + .toggle-slider::before`);
    expect(checked).toContain('transform: translateX(20px);');
    expect(checked).toContain('background: Highlight;');
    expect(getRuleBody(forcedColors, `${toggle} input:focus-visible + .toggle-slider`)).toContain(
      'outline: 2px solid Highlight;',
    );
    expect(forcedColors).not.toContain('forced-color-adjust: none');
  });

  it('uses themed secondary Move buttons without losing coarse-pointer target sizes', () => {
    const dialog = readFileSync(join(cwd(), 'src/components/InstructionSkillsDialog.tsx'), 'utf8');
    for (const direction of ['up', 'down']) {
      expect(dialog).toContain(
        `className="btn btn-secondary"\n                            data-instruction-skill-move="${direction}"`,
      );
    }
    const buttons = getRuleBody(
      getRuleBody(css, '@media (pointer: coarse)'),
      '.instruction-skill-move button',
    );
    expect(buttons).toContain('min-width: 44px;');
    expect(buttons).toContain('min-height: 44px;');
  });

  it('puts the Modern dialog on the desk gray with widget-gray panes', () => {
    const dialog = getRuleBody(css, "[data-theme-pack='modern'] #instruction-skills-dialog");
    expect(dialog).toContain('background: var(--color-workbench);');
    expect(dialog).toContain('border-color: var(--color-border-strong);');
    const panes = getRuleBody(
      css,
      "[data-theme-pack='modern'] #instruction-skills-rail,\n[data-theme-pack='modern'] #instruction-skill-editor",
    );
    expect(panes).toContain('border: var(--workbench-container-border);');
    expect(panes).toContain('border-radius: var(--workbench-surface-radius);');
    expect(panes).toContain('background: var(--color-widget);');
    expect(css).not.toContain("[data-theme-pack='modern'] .instruction-skills-rail {");
  });

  it('uses the Modern titlebar, toolbar and compact control heights', () => {
    expect(
      getRuleBody(css, "[data-theme-pack='modern'] #instruction-skills-dialog > .modal-header"),
    ).toContain('min-height: var(--workbench-titlebar-height);');
    expect(
      getRuleBody(css, "[data-theme-pack='modern'] #instruction-skills-rail-header"),
    ).toContain('min-height: var(--workbench-toolbar-height);');
    const compact = getRuleBody(css, '@media (min-width: 769px) and (pointer: fine)');
    for (const selector of [
      "[data-theme-pack='modern'] #instruction-skills-dialog .btn",
      "[data-theme-pack='modern'] #instruction-skill-name",
    ]) {
      expect(getRuleBody(compact, selector)).toContain('height: var(--workbench-control-height);');
    }
  });

  it('keeps 44px touch targets for Modern section toggles and Delivery options', () => {
    const touch = getRuleBody(
      css.slice(css.lastIndexOf('@media (pointer: coarse) {')),
      '@media (pointer: coarse)',
    );
    for (const selector of [
      "[data-theme-pack='modern'] #instruction-skills-dialog .instruction-builtin-toggle",
      "[data-theme-pack='modern'] #instruction-skills-dialog .appearance-mode-option",
    ]) {
      expect(getRuleBody(touch, selector)).toContain('min-height: 44px;');
    }
  });

  it('paints the selected row solid primary outside forced colors and keeps its hover clear', () => {
    const paint = getRuleBody(css, '@media (forced-colors: none)');
    const row =
      "[data-theme-pack='modern'] #instruction-skills-dialog .instruction-skill-row[data-selected='true']";
    expect(getRuleBody(paint, row)).toContain('background: var(--color-primary);');
    expect(getRuleBody(paint, `${row} .toggle-slider`)).toContain(
      'border-color: var(--color-primary-text);',
    );
    expect(getRuleBody(paint, `${row} .tool-badge`)).toContain('background: var(--color-surface);');
    expect(
      getRuleBody(
        css,
        "[data-theme-pack='modern'] #instruction-skills-dialog .instruction-skill-row-main:hover:not(:disabled)",
      ),
    ).toContain('background: transparent;');
  });

  it('sizes the Delivery label and footer reasons like their siblings in every pack', () => {
    const label = getRuleBody(css, '#instruction-skill-mode-label');
    expect(label).toContain('font-size: var(--text-sm);');
    expect(label).toContain('font-weight: 500;');
    expect(getRuleBody(css, '#instruction-skills-footer .field-help')).toContain(
      'font-size: var(--text-xs);',
    );
  });

  it('keeps Modern destructive, drop and close-focus states visible in the dialog', () => {
    const discard = getRuleBody(
      css,
      "[data-theme-pack='modern'] #instruction-skills-unsaved-confirm .btn-danger,\n[data-theme-pack='modern'] #instruction-skills-unsaved-confirm .btn-danger:hover:not(:disabled)",
    );
    expect(discard).toContain('background: var(--color-error);');
    expect(discard).toContain('color: var(--color-text-inverse);');
    expect(
      getRuleBody(
        css,
        "[data-theme-pack='modern'] #instruction-skills-dialog .modal-close:focus-visible",
      ),
    ).toContain('outline-offset: -2px;');
    const compact = getRuleBody(css, '@media (min-width: 769px) and (pointer: fine)');
    expect(
      getRuleBody(compact, "[data-theme-pack='modern'] #instruction-skills-dialog .modal-close"),
    ).toContain('height: var(--workbench-control-height);');
    const paint = getRuleBody(css, '@media (forced-colors: none)');
    expect(paint).toContain(
      "[data-theme-pack='modern'] #instruction-skills-dialog .instruction-skill-row[data-selected='true'][data-drop-position='before']::before,",
    );
    expect(
      getRuleBody(
        paint,
        "[data-theme-pack='modern'] #instruction-skills-dialog .instruction-skill-row[data-selected='true'][data-drop-position='after']::after",
      ),
    ).toContain('background: var(--color-primary-text);');
  });
});
