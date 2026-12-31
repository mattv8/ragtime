// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { readFileSync } from 'node:fs';
// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { cwd } from 'node:process';
// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { join } from 'node:path';

import { describe, expect, it } from 'vitest';

import { getRuleBody } from '@/testHelpers/cssRuleUtils';

describe('ChatMessageNavigator styles contract', () => {
  it('defines the centered navigator overlay, bounded tick stack, and responsive accessibility rules', () => {
    const css = readFileSync(join(cwd(), 'src/styles/chat.css'), 'utf8');
    const navigatorItemRule = getRuleBody(css, '.chat-message-navigator-item');
    const navigatorItemTextRule = getRuleBody(css, '.chat-message-navigator-item-text');
    const navigatorTickRule = getRuleBody(css, '.chat-message-navigator-tick');

    expect(css).toMatch(
      /\.chat-message-region\s*\{[\s\S]*display:\s*flex;[\s\S]*min-height:\s*0;[\s\S]*position:\s*relative;/,
    );
    expect(css).toMatch(
      /\.chat-message-navigator\s*\{[\s\S]*position:\s*absolute;[\s\S]*right:\s*0;[\s\S]*bottom:\s*var\(--space-lg\);[\s\S]*pointer-events:\s*none;/,
    );
    expect(css).toMatch(/--chat-message-navigator-offset:\s*var\(--space-sm\);/);
    expect(css).toMatch(/--chat-message-navigator-rail-width:\s*2rem;/);
    expect(getRuleBody(css, '.chat-message-navigator')).toContain(
      '--chat-message-navigator-active-tick-width: 1.25rem;',
    );
    expect(getRuleBody(css, '.chat-message-navigator-rail')).toContain(
      'padding: var(--space-sm) 0;',
    );
    expect(css).toMatch(
      /\.chat-message-navigator-trigger\s*\{[\s\S]*pointer-events:\s*auto;[\s\S]*top:\s*50%;[\s\S]*max-height:\s*min\(100%,\s*var\(--chat-message-navigator-panel-height\)\);[\s\S]*transform:\s*translateY\(-50%\);/,
    );
    expect(css).toMatch(
      /\.chat-message-navigator-rail\s*\{[\s\S]*align-items:\s*center;[\s\S]*box-shadow:\s*none;/,
    );
    expect(css).toMatch(
      /\.chat-message-navigator:hover \.chat-message-navigator-rail,[\s\S]*\.chat-message-navigator\.is-open \.chat-message-navigator-rail\s*\{[\s\S]*box-shadow:[\s\S]*var\(--shadow-sm\);/,
    );
    expect(css).toMatch(
      /\.chat-message-navigator-popover\s*\{[\s\S]*position:\s*absolute;[\s\S]*right:\s*calc\([\s\S]*var\(--chat-message-navigator-offset\)[\s\S]*var\(--chat-message-navigator-rail-width\)[\s\S]*var\(--chat-message-navigator-gap\)[\s\S]*\);/,
    );
    expect(css).toMatch(/--chat-message-navigator-panel-width:\s*min\(20rem,/);
    expect(css).toMatch(/--chat-message-navigator-panel-height:\s*18rem;/);
    expect(css).toMatch(
      /\.chat-message-navigator-popover\s*\{[\s\S]*top:\s*50%;[\s\S]*max-height:\s*min\(var\(--chat-message-navigator-panel-height\),\s*100%\);[\s\S]*transform:\s*translate\(var\(--space-xs\),\s*-50%\);/,
    );
    expect(css).toMatch(
      /\.chat-message-navigator-ticks,\s*\.chat-message-navigator-list\s*\{[\s\S]*scroll-behavior:\s*auto;/,
    );
    expect(css).toMatch(
      /\.chat-message-navigator-ticks\s*\{[\s\S]*flex:\s*0\s+1\s+auto;[\s\S]*max-height:\s*100%;[\s\S]*overflow-y:\s*auto;/,
    );
    const ticks = getRuleBody(css, '.chat-message-navigator-ticks');
    expect(ticks).toContain(
      'padding: var(--space-xs) calc((100% - var(--chat-message-navigator-active-tick-width)) / 2);',
    );
    expect(ticks).toContain('scroll-padding-block: var(--space-xs);');
    expect(css).toMatch(/\.chat-message-navigator-list\s*\{[\s\S]*overflow-y:\s*auto;/);
    expect(navigatorItemRule).toMatch(/flex:\s*0\s+0\s+auto;/);
    expect(navigatorItemRule).toMatch(/display:\s*block;/);
    expect(navigatorItemRule).toMatch(/font-size:\s*var\(--text-sm\);/);
    expect(navigatorItemRule).toMatch(/white-space:\s*normal;/);
    expect(navigatorItemRule).not.toMatch(/-webkit-box-orient:/);
    expect(navigatorItemRule).not.toMatch(/-webkit-line-clamp:/);
    expect(navigatorItemRule).not.toMatch(/text-overflow:/);
    expect(navigatorItemTextRule).toMatch(/display:\s*-webkit-box;/);
    expect(navigatorItemTextRule).toMatch(/line-clamp:\s*2;/);
    expect(navigatorItemTextRule).toMatch(/-webkit-box-orient:\s*vertical;/);
    expect(navigatorItemTextRule).toMatch(/-webkit-line-clamp:\s*2;/);
    expect(navigatorItemTextRule).toMatch(/overflow:\s*hidden;/);
    expect(css).toContain('scrollbar-width: none;');
    expect(css).toMatch(
      /\.chat-message-navigator-tick\.is-active\s*\{[\s\S]*background:\s*var\(--color-primary\)/,
    );
    expect(getRuleBody(css, '.chat-message-navigator-tick.is-active')).toContain(
      'width: var(--chat-message-navigator-active-tick-width);',
    );
    expect(navigatorTickRule).toMatch(/border:\s*0;/);
    expect(navigatorTickRule).toMatch(/padding:\s*0;/);
    expect(navigatorTickRule).toMatch(/cursor:\s*pointer;/);
    expect(css).toMatch(
      /\.chat-message-navigator-item\.is-active,\s*\.chat-message-navigator-item\.is-previewed\s*\{[\s\S]*(?:border-color:\s*var\(--color-primary-border\)|box-shadow:\s*inset[^;]*var\(--color-primary\))/,
    );
    expect(css).toContain('@container chat-embedded (max-width: 720px)');
    expect(css).toContain('@media (hover: none), (pointer: coarse)');
    expect(css).toMatch(
      /@media[\s\S]*\.chat-message-navigator\s*\{[\s\S]*display:\s*none\s*!important;/,
    );
    expect(css).toMatch(
      /@media\s*\(prefers-reduced-motion:\s*reduce\)[\s\S]*\.chat-message-navigator[\s\S]*transition:\s*none\s*!important;/,
    );
    expect(css).toMatch(
      /@media\s*\(prefers-reduced-motion:\s*reduce\)[\s\S]*\.chat-message-navigator-popover\s*\{[\s\S]*transform:\s*translateY\(-50%\);/,
    );
  });

  it('reserves a responsive gutter and fits the navigator to its content', () => {
    const css = readFileSync(join(cwd(), 'src/styles/chat.css'), 'utf8');
    const region = getRuleBody(css, '.chat-message-region');
    const navigator = getRuleBody(css, '.chat-message-navigator');
    const gutterSelector =
      ".chat-message-region[data-message-navigation-gutter='true'] > .chat-messages";

    for (const name of ['offset', 'gap', 'rail-width']) {
      expect(region).toContain(`--chat-message-navigator-${name}:`);
      expect(navigator).not.toContain(`--chat-message-navigator-${name}:`);
      expect(getRuleBody(css, gutterSelector)).toContain(`var(--chat-message-navigator-${name})`);
    }
    const messagesCss = css.slice(css.indexOf('\n.chat-messages {\n  flex: 1;') + 1);
    expect(getRuleBody(messagesCss, '.chat-messages')).toContain(
      'padding-inline-end: var(--chat-message-navigator-gutter, var(--space-lg));',
    );
    for (const query of [
      '@container chat-message-region (max-width: 720px)',
      '@container chat-embedded (max-width: 720px)',
      '@media (hover: none), (pointer: coarse)',
    ]) {
      expect(getRuleBody(getRuleBody(css, query), gutterSelector)).toContain(
        '--chat-message-navigator-gutter: initial;',
      );
    }
    for (const selector of [
      '.chat-message-navigator-trigger',
      '.chat-message-navigator-rail',
      '.chat-message-navigator-popover',
    ]) {
      const rule = getRuleBody(css, selector);
      expect(rule).toMatch(/max-height:\s*(?:min\(|100%)/);
      expect(rule).not.toMatch(/(?:^|[\s;])height:\s*/);
      expect(rule).toContain('flex-direction: column;');
    }
    const listCss = css.slice(
      css.indexOf('\n.chat-message-navigator-list {\n  display: flex;') + 1,
    );
    expect(getRuleBody(listCss, '.chat-message-navigator-list')).toContain('flex: 0 1 auto;');
  });

  it('keeps transcript and tick focus visible, including forced colors', () => {
    const css = readFileSync(join(cwd(), 'src/styles/chat.css'), 'utf8');
    expect(getRuleBody(css, '.chat-messages:focus-visible')).toContain('outline-offset: -2px;');
    const tick = getRuleBody(css, '.chat-message-navigator-tick');
    expect(tick).toContain('background: var(--color-text-secondary);');
    expect(tick).toContain('opacity: 1;');
    expect(css).toMatch(
      /^\.chat-message-navigator-tick:focus-visible \{\s*outline: 2px solid var\(--color-focus\);/m,
    );
    const navigatorCss = css.slice(css.indexOf('\n.chat-message-navigator-tick {'));
    const forcedColors = getRuleBody(navigatorCss, '@media (forced-colors: active)');
    expect(forcedColors).toMatch(
      /\.chat-message-navigator-tick,\s*\.chat-message-navigator-tick:hover,\s*\.chat-message-navigator-tick:focus-visible\s*\{\s*forced-color-adjust: none;\s*background: CanvasText;\s*opacity: 1;/,
    );
    expect(forcedColors).toMatch(
      /\.chat-message-navigator-tick\.is-active,\s*\.chat-message-navigator-tick\.is-active:hover,\s*\.chat-message-navigator-tick\.is-active:focus-visible\s*\{\s*background: Highlight;/,
    );
    expect(forcedColors).toMatch(
      /\.chat-message-navigator-tick:focus-visible\s*\{\s*outline: 2px solid Highlight;/,
    );
  });
});
