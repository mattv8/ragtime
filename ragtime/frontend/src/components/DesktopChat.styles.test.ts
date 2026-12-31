// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { readFileSync } from 'node:fs';
// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { cwd } from 'node:process';
// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { join } from 'node:path';

import { describe, expect, it } from 'vitest';
import { collectRuleSelectors, getRuleBody } from '@/testHelpers/cssRuleUtils';

const css = readFileSync(join(cwd(), 'src/styles/desktop-chat.css'), 'utf8');
const scope = ":root:not([data-theme-pack='modern']) #desktop-workbench";

describe('desktop chat style contracts', () => {
  it('scopes all selectors to non-Modern desktop', () => {
    for (const selector of collectRuleSelectors(css)) {
      expect(selector.startsWith(scope)).toBe(true);
    }
  });

  it('keeps the framed layout and composer within the desktop breakpoint', () => {
    const desktop = getRuleBody(css, '@media (min-width: 769px)');
    expect(desktop).toContain('box-shadow: var(--shadow-sm)');
    expect(getRuleBody(desktop, `${scope} #chat-workbench-composer`)).toContain(
      'env(safe-area-inset-bottom, 0px)',
    );
    expect(getRuleBody(desktop, `${scope} #chat-workbench-main .chat-messages`)).toContain(
      'var(--chat-message-navigator-gutter, 0px)',
    );
    expect(desktop).toContain(
      '#chat-workbench-sidebar .chat-conversation-search-input:focus-visible',
    );
    const header = getRuleBody(desktop, `${scope} #chat-workbench-header`);
    expect(header).toContain('min-height: 40px');
    expect(header).not.toMatch(/^\s*height:/m);
    const coarse = getRuleBody(css, '@media (min-width: 769px) and (pointer: coarse)');
    expect(getRuleBody(coarse, `${scope} #chat-workbench-header`)).not.toMatch(/^\s*height:/m);
    expect(getRuleBody(desktop, `${scope} .chat-page-container.chat-page-fullscreen`)).toContain(
      'inset: var(--desktop-titlebar-height) 8px 8px',
    );
    expect(desktop).toContain('#chat-workbench-composer > :not(.rc-visually-hidden)');
    expect(
      getRuleBody(
        desktop,
        `${scope} #chat-workbench-sidebar :is(.chat-sidebar-footer, .chat-show-older-btn)`,
      ),
    ).toContain('border-end-start-radius: calc(var(--radius-lg) - 1px)');
    expect(
      getRuleBody(desktop, `${scope} #chat-workbench-sidebar .chat-conversation-search-input`),
    ).toContain('border-start-start-radius: calc(var(--radius-lg) - 1px)');
  });

  it('keeps assistant messages and compact controls styled at every width', () => {
    const shared = css.slice(0, css.indexOf('@media (min-width: 769px)'));
    expect(getRuleBody(shared, `${scope} .chat-branch-wrapper-assistant`)).toContain(
      'max-width: 100%',
    );
    const content = getRuleBody(
      shared,
      `${scope} .chat-branch-wrapper-assistant .chat-message-content`,
    );
    expect(content).toContain('background: transparent');
    expect(content).toContain('border: 0');
    expect(content).toContain('padding: 0');
    expect(getRuleBody(shared, `${scope} #chat-workbench-header`)).toContain(
      'border-bottom: 1px solid var(--color-border)',
    );
    expect(shared).toContain('#chat-workbench-header #chat-mobile-sidebar-toggle');
    expect(shared).toContain('#chat-workbench-header .chat-header-actions > .btn-icon');
  });

  it('keeps sash focus and collapsed restore accessible without affecting search handles', () => {
    const desktop = getRuleBody(css, '@media (min-width: 769px)');
    const shared = css.slice(0, css.indexOf('@media (min-width: 769px)'));
    expect(getRuleBody(shared, `${scope} .chat-resize-handle:focus-visible`)).toContain(
      'z-index: 801',
    );
    expect(getRuleBody(shared, `${scope} .chat-resize-handle:focus-visible::after`)).toContain(
      'var(--color-focus)',
    );
    expect(desktop).toContain(".chat-panel > .chat-resize-handle[data-collapsed-side='before']");
    expect(desktop).toContain('inset-inline-start: -8px');
    expect(css).not.toContain('chat-in-chat-search-resize-handle');
    expect(css).toContain('@media (forced-colors: active)');
    expect(css).toContain('@media (prefers-reduced-motion: reduce)');
  });

  it('retains the sidebar search focus indicator in forced colors on desktop', () => {
    const forced = getRuleBody(css, '@media (forced-colors: active)');
    const desktop = getRuleBody(forced, '@media (min-width: 769px)');
    const focus = getRuleBody(
      desktop,
      `${scope} #chat-workbench-sidebar .chat-conversation-search-input:focus-visible`,
    );
    expect(focus).toContain('outline: 2px solid Highlight');
    expect(focus).toContain('outline-offset: -2px');
  });

  it('only removes the status border in the ready state', () => {
    const ready = getRuleBody(css, `${scope} #desktop-status-chip[data-ready='true']`);
    expect(ready).toContain('border-color: transparent');
    expect(ready).toContain('color: var(--color-text-secondary)');
  });
});
