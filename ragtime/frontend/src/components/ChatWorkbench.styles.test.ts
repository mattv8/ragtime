// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { readFileSync } from 'node:fs';
// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { cwd } from 'node:process';
// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { join } from 'node:path';

import { describe, expect, it } from 'vitest';

import { expectModernScopedSelectors, getRuleBody } from '@/testHelpers/cssRuleUtils';

const cssPath = join(cwd(), 'src/styles/workbench-chat.css');
const chatCssPath = join(cwd(), 'src/styles/chat.css');
const workbenchCssPath = join(cwd(), 'src/styles/workbench.css');
const responsiveCssPath = join(cwd(), 'src/styles/responsive.css');
const adminCssPath = join(cwd(), 'src/styles/workbench-admin.css');
const chatPanelPath = join(cwd(), 'src/components/ChatPanel.tsx');
const publicSharedChatPath = join(cwd(), 'src/components/PublicSharedChatView.tsx');

function read(filePath: string): string {
  return readFileSync(filePath, 'utf8');
}

describe('Chat workbench surface contract', () => {
  it('provides coarse-pointer chat header targets and hides the phone label accessibly', () => {
    const webChatPanel =
      '.chat-panel:not(.chat-panel-embedded, .chat-panel-desktop, .chat-panel-shared)';
    const css = read(responsiveCssPath)
      .split('/* Chat header touch targets */')[1]
      .replace(/\s+/g, ' ');
    const coarse = getRuleBody(css, '@media (pointer: coarse)');
    const touchTargets = getRuleBody(
      coarse,
      `${webChatPanel} #chat-mobile-sidebar-toggle, .chat-header .chat-header-actions .btn.btn-sm`,
    );
    for (const declaration of [
      'height: 44px;',
      'min-width: 44px;',
      'min-height: 44px;',
      'justify-content: center;',
    ]) {
      expect(touchTargets).toContain(declaration);
    }
    expect(
      getRuleBody(
        coarse,
        "[data-theme-pack='modern'] .chat-panel:not(.chat-panel-shared) .chat-header",
      ),
    ).toContain('padding-block: var(--space-xs);');
    expect(getRuleBody(coarse, `${webChatPanel} .chat-header`)).toContain('flex-wrap: wrap;');
    const info = getRuleBody(coarse, `${webChatPanel} .chat-header-info`);
    expect(info).toContain('flex-basis: 12rem;');
    expect(info).toContain('min-height: 44px;');
    const actions = getRuleBody(coarse, `${webChatPanel} .chat-header-actions`);
    for (const declaration of [
      'flex-shrink: 1;',
      'flex-wrap: wrap;',
      'justify-content: flex-end;',
      'margin-inline-start: auto;',
    ]) {
      expect(actions).toContain(declaration);
    }
    const phone = getRuleBody(css, '@media (pointer: coarse) and (max-width: 480px)');
    const label = getRuleBody(phone, `${webChatPanel} .chat-new-chat-label`);
    for (const declaration of [
      'position: absolute;',
      'width: 1px;',
      'height: 1px;',
      'overflow: hidden;',
      'clip-path: inset(50%);',
      'white-space: nowrap;',
    ]) {
      expect(label).toContain(declaration);
    }
  });

  it('stretches the editable composer and marks read-only surfaces', () => {
    const css = read(join(cwd(), 'src/styles/chat-composer.css'));
    const field = getRuleBody(css, '.chat-composer-card > .chat-input-field');
    for (const declaration of [
      'display: flex;',
      'flex-direction: column;',
      'flex: 1 1 auto;',
      'cursor: text;',
    ]) {
      expect(field).toContain(declaration);
    }
    const editor = getRuleBody(css, '.chat-composer-card > .chat-input-field > .chat-rich-input');
    for (const declaration of ['flex: 1 0 auto;', 'min-width: 0;', 'cursor: text;']) {
      expect(editor).toContain(declaration);
    }
    expect(editor).not.toContain('min-height: 100%');
    expect(css).toContain(
      ".chat-composer-card > .chat-input-field:has(> .chat-rich-input[contenteditable='false']),",
    );
    expect(
      getRuleBody(
        css,
        ".chat-composer-card > .chat-input-field > .chat-rich-input[contenteditable='false']",
      ),
    ).toContain('cursor: not-allowed;');
  });

  it('preserves the navigator gutter and full-opacity tick colors in Modern', () => {
    const css = read(cssPath);
    const messages = getRuleBody(css, "[data-theme-pack='modern'] .chat-messages");
    expect(messages).toContain(
      'padding-inline-end: var(--chat-message-navigator-gutter, calc(var(--workbench-padding) + var(--space-xs)));',
    );
    const mobile = getRuleBody(css, '@media (max-width: 768px)');
    expect(getRuleBody(mobile, "[data-theme-pack='modern'] .chat-messages")).toContain(
      'padding-inline-end: var(--chat-message-navigator-gutter, var(--space-sm));',
    );
    const tick = getRuleBody(css, "[data-theme-pack='modern'] .chat-message-navigator-tick");
    expect(tick).toContain('background: var(--color-text-muted);');
    expect(tick).toContain('opacity: 1;');
    expect(css).toMatch(
      /\[data-theme-pack='modern'\] \.chat-message-navigator \.chat-message-navigator-tick:hover,\s*\[data-theme-pack='modern'\] \.chat-message-navigator \.chat-message-navigator-tick:focus-visible,[^{]*\{\s*background: var\(--color-text-primary\);/,
    );
    const forcedColors = getRuleBody(css, '@media (forced-colors: active)');
    expect(
      getRuleBody(
        forcedColors,
        "[data-theme-pack='modern'] .chat-message-navigator .chat-message-navigator-tick:focus-visible",
      ),
    ).toContain('background: CanvasText;');
    expect(forcedColors).toMatch(
      /\[data-theme-pack='modern'\] \.chat-message-navigator \.chat-message-navigator-tick\.is-active,\s*\[data-theme-pack='modern'\] \.chat-message-navigator \.chat-message-navigator-tick\.is-active:hover,\s*\[data-theme-pack='modern'\] \.chat-message-navigator \.chat-message-navigator-tick\.is-active:focus-visible\s*\{\s*background: Highlight;/,
    );
    const responsive = read(responsiveCssPath);
    const landscape = getRuleBody(
      responsive,
      '@media (max-height: 500px) and (orientation: landscape)',
    );
    expect(getRuleBody(landscape, '.chat-messages')).toContain(
      'padding-inline-end: var(--chat-message-navigator-gutter, var(--space-sm));',
    );
  });

  it('gives footer controls independent focus outlines and uses the current editor selector', () => {
    const composer = read(join(cwd(), 'src/styles/chat-composer.css'));
    for (const selector of ['chat-send-btn-inline', 'chat-queue-btn-inline', 'btn-attach-menu']) {
      expect(composer).toMatch(
        new RegExp(`\\.${selector}:focus-visible[\\s\\S]*?\\{\\s*outline:\\s*2px solid`),
      );
    }
    expect(read(cssPath)).not.toContain('.rich-chat-input-editor');
  });
  it('defines token-driven chat workbench surfaces and responsive states', () => {
    const css = read(cssPath);
    const chatCss = read(chatCssPath);
    const workbenchCss = read(workbenchCssPath);
    const responsiveCss = read(responsiveCssPath);
    const responsiveMax768 = getRuleBody(responsiveCss, '@media (max-width: 768px)');
    const responsiveMobileChatSidebar = getRuleBody(responsiveMax768, '.chat-sidebar');
    const responsiveMobileChatMain = getRuleBody(responsiveMax768, '.chat-main');

    expect(css).toMatch(/\.chat-page-container\s*\{[\s\S]*width:\s*100%;[\s\S]*max-width:\s*none;/);
    expect(css).toMatch(
      /\.chat-page-container\.chat-page-fullscreen\s*\{[\s\S]*position:\s*fixed;[\s\S]*inset:\s*var\(--workbench-padding\);/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.chat-panel\s*\{[\s\S]*display:\s*flex;[\s\S]*gap:\s*var\(--workbench-gap\);[\s\S]*background:\s*transparent;/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.chat-sidebar\s*\{[\s\S]*display:\s*flex;[\s\S]*gap:\s*var\(--workbench-gap\);[\s\S]*background:\s*transparent;/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.chat-conversation-list\s*\{[\s\S]*background:\s*var\(--color-panel\);[\s\S]*border-radius:\s*var\(--workbench-surface-radius\);/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.chat-main\s*\{[\s\S]*display:\s*flex;[\s\S]*flex-direction:\s*column;[\s\S]*gap:\s*var\(--workbench-gap\);/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.chat-message-region\s*\{[\s\S]*background:\s*var\(--color-panel\);[\s\S]*border-radius:\s*var\(--workbench-surface-radius\);/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.chat-message\.chat-message-assistant,[\s\S]*background:\s*var\(--color-panel\);/,
    );
    expect(css).toMatch(
      /\.chat-header\s*\{[\s\S]*min-height:\s*var\(--workbench-titlebar-height\);[\s\S]*padding:\s*0\s+var\(--space-sm\);/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.chat-input-wrapper\s*\{[\s\S]*background:\s*var\(--color-panel\);[\s\S]*border-radius:\s*var\(--workbench-surface-radius\);/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.chat-conversation-search-input\s*\{[\s\S]*min-height:\s*var\(--workbench-titlebar-height\);[\s\S]*border-radius:\s*var\(--workbench-surface-radius\);/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.chat-conversation-search-input::placeholder\s*\{[\s\S]*color:\s*var\(--color-text-muted\);/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.chat-show-older-btn\s*\{[\s\S]*background:\s*var\(--color-input-bg\);[\s\S]*border:\s*var\(--workbench-container-border\);[\s\S]*border-radius:\s*var\(--workbench-surface-radius\);/,
    );
    const adminCss = read(adminCssPath);
    expect(adminCss).toMatch(
      /\[data-theme-pack='modern'\]\s+:where\(button:not\(\.chat-message-navigator-tick\),\s*\[role='button'\]:not\(\.chat-message-navigator-tick\)\)/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.chat-welcome,\s*\[data-theme-pack='modern'\]\s+\.chat-empty-state\s*\{[\s\S]*background:\s*transparent;[\s\S]*border:\s*none;/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.chat-message-navigator-rail\s*\{[\s\S]*background:\s*transparent;/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.chat-message-navigator-tick\s*\{[\s\S]*display:\s*block;/,
    );
    expect(css).toMatch(/\.markdown-content\s*\{[\s\S]*color:\s*var\(--color-text-primary\);/);
    const modernErrorRule = getRuleBody(css, "[data-theme-pack='modern'] .chat-error");
    const modernToolCallsRule = getRuleBody(css, "[data-theme-pack='modern'] .chat-tool-calls");

    expect(modernErrorRule).toMatch(/margin-inline:\s*0;/);
    expect(modernToolCallsRule).not.toMatch(/border-(?:top|block-start)\s*:/);
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.chat-branch-wrapper-assistant\s*\{[\s\S]*width:\s*80%;[\s\S]*max-width:\s*80%;[\s\S]*align-self:\s*flex-start;/,
    );
    const baseBranchWrapper = getRuleBody(chatCss, '.chat-branch-wrapper');
    const baseUserBranchWrapper = getRuleBody(chatCss, '.chat-branch-wrapper-user');
    expect(baseBranchWrapper).toMatch(/max-width:\s*85%;/);
    expect(baseBranchWrapper).not.toMatch(/contain:/);
    expect(baseUserBranchWrapper).toMatch(/width:\s*85%;/);
    expect(chatCss).toMatch(
      /\.chat-message-user\s+\.chat-message-content\s*\{[\s\S]*width:\s*fit-content;[\s\S]*max-width:\s*100%;/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.chat-branch-wrapper-assistant\s+\.chat-message-assistant,[\s\S]*width:\s*100%;/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.tool-call\.tool-call-datatable,[\s\S]*background:\s*transparent;[\s\S]*border:\s*none;/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.tool-call\.tool-call-chart,[\s\S]*background:\s*transparent;[\s\S]*border:\s*none;/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.tool-call:not\(:has\(\.tool-call-details\)\),[\s\S]*border-color:\s*transparent;/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.tool-call:has\(\.tool-call-details\),[\s\S]*border:\s*var\(--workbench-container-border\);/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.reasoning-block\s+\.tool-call:not\(:has\(\.tool-call-details\)\),[\s\S]*border-color:\s*transparent;/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.reasoning-block\s+\.tool-call:has\(\.tool-call-details\),[\s\S]*border:\s*var\(--workbench-container-border\);/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.reasoning-embedded-tool\s+\.tool-call:not\(:has\(\.tool-call-details\)\)[\s\S]*margin-inline-start:\s*calc\(var\(--space-xs\)\s*\*\s*-1\);/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.reasoning-embedded-tool\s+\.tool-call:not\(:has\(\.tool-call-details\)\)[\s\S]*padding:\s*4px\s+var\(--space-xs\);/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.reasoning-embedded-tool\.chat-tool-calls\s*\{[\s\S]*margin:\s*0\.5em\s+0;/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.tool-call-userspace-diff-card\s*\{[\s\S]*background:\s*var\(--color-editor\);/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.markdown-content\s+table\s*\{[\s\S]*background:\s*var\(--color-editor\);/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.markdown-content\s+\.markdown-codeblock\s+pre,[\s\S]*border:\s*none;/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.reasoning-block\s*\{[\s\S]*background:\s*var\(--color-widget\);[\s\S]*border-radius:\s*var\(--workbench-control-radius\);/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.live-data-refresh-btn\s+\.theme-chrome-icon\s*\{[\s\S]*transform:\s*translateY\(-2px\);/,
    );
    // The animated loading spinner rotates via `transform`, so a competing static
    // `transform` on the same element (the old `svg` nudge) silently killed the spin
    // in the Modern theme. Guard against reintroducing a transform on the spinner and
    // require the alignment nudge to come from `top` instead, in both scopes.
    expect(css).not.toMatch(
      /\[data-theme-pack='modern'\]\s+\.live-data-refresh-btn\s+svg\s*(?:,|\{)/,
    );
    expect(chatCss).not.toMatch(/\.viz-version-anchor\s+\.live-data-refresh-btn\s+svg\s*(?:,|\{)/);
    const modernSpinnerRule = getRuleBody(
      css,
      "[data-theme-pack='modern'] .live-data-refresh-btn .userspace-icon-spin",
    );
    expect(modernSpinnerRule).toMatch(/top:\s*1px;/);
    expect(modernSpinnerRule).not.toMatch(/transform:/);
    const anchorSpinnerRule = getRuleBody(
      chatCss,
      '.viz-version-anchor .live-data-refresh-btn .userspace-icon-spin',
    );
    expect(anchorSpinnerRule).toMatch(/top:\s*1px;/);
    expect(anchorSpinnerRule).not.toMatch(/transform:/);
    expect(css).toMatch(/\.datatable-container\s*\{[\s\S]*background:\s*var\(--color-editor\);/);
    expect(css).toMatch(/\.chat-panel-embedded\s*\{[\s\S]*border-radius:\s*0;/);
    expect(css).toMatch(/\.chat-panel-shared\s*\{[\s\S]*width:\s*100%;/);
    expect(css).toContain('@media (max-width: 768px)');
    expect(css).toMatch(
      /@media\s*\(max-width:\s*768px\)[\s\S]*\.chat-sidebar\s*\{[\s\S]*position:\s*absolute;/,
    );
    expect(css).toMatch(
      /@media\s*\(max-width:\s*768px\)[\s\S]*\.chat-panel\s*>\s*\.resize-handle-horizontal\.chat-resize-handle,[\s\S]*\.chat-in-chat-search-resize-handle\s*\{[\s\S]*display:\s*none;/,
    );
    expect(css).toContain('@media (prefers-reduced-motion: reduce)');
    expect(css).toMatch(
      /@media\s*\(prefers-reduced-motion:\s*reduce\)[\s\S]*\.chat-panel[\s\S]*transition:\s*none !important;/,
    );
    expect(css).toContain('@media (forced-colors: active)');
    expect(workbenchCss).toMatch(/\.resize-handle::before\s*\{[\s\S]*pointer-events:\s*auto;/);
    expect(workbenchCss).toMatch(/\.resize-handle::after\s*\{[\s\S]*pointer-events:\s*none;/);
    expect(workbenchCss).not.toContain('.chat-in-chat-search-resize-handle');
    expect(css).toContain('.chat-in-chat-search-resize-handle-horizontal');
    expect(css).toContain('.chat-in-chat-search-resize-handle-vertical');
    expect(css).toMatch(/#chat-mobile-sidebar-toggle\s*\{[\s\S]*display:\s*none;/);
    expect(css).toMatch(
      /@media\s*\(max-width:\s*768px\)[\s\S]*#chat-mobile-sidebar-toggle\s*\{[\s\S]*display:\s*inline-flex;[\s\S]*z-index:\s*26;/,
    );
    expect(responsiveMobileChatSidebar).not.toContain('z-index');
    expect(responsiveMobileChatMain).not.toContain('z-index');
    expect(css).not.toMatch(/#[0-9a-fA-F]{3,8}/);
  });

  it('scopes every chat workbench selector to the Modern theme pack, including media queries', () => {
    const css = read(cssPath);

    expectModernScopedSelectors(css);
    expect(css).toMatch(
      /@media\s*\(max-width:\s*1024px\)[\s\S]*\[data-theme-pack='modern'\]\s+\.chat-branch-wrapper-assistant\s*\{[\s\S]*width:\s*100%;[\s\S]*max-width:\s*100%;/,
    );
    expect(css).toMatch(
      /@media\s*\(max-width:\s*768px\)[\s\S]*\[data-theme-pack='modern'\]\s+\.chat-sidebar/,
    );
    expect(css).toMatch(
      /@media\s*\(prefers-reduced-motion:\s*reduce\)[\s\S]*\[data-theme-pack='modern'\]\s+\.chat-panel/,
    );
    expect(css).toMatch(
      /@media\s*\(forced-colors:\s*active\)[\s\S]*\[data-theme-pack='modern'\]\s+\.chat-panel/,
    );
  });

  it('uses shared theme subscription, selective chrome icons, and stable workbench hooks', () => {
    const chatPanel = read(chatPanelPath);
    const publicSharedChat = read(publicSharedChatPath);

    expect(chatPanel).toContain('subscribeToThemeChanges');
    expect(chatPanel).toContain('ThemeChromeIcon');
    expect(chatPanel).toContain('layout-sidebar-left');
    expect(chatPanel).toContain('layout-sidebar-left-off');
    expect(chatPanel).toMatch(/codicon="refresh"/);
    expect(chatPanel).toMatch(/codicon="close"/);
    expect(chatPanel).toMatch(/codicon="ellipsis"/);
    expect(chatPanel).toMatch(/id="chat-workbench-panel"/);
    expect(chatPanel).toMatch(/id="chat-workbench-sidebar"/);
    expect(chatPanel).toMatch(/id="chat-workbench-main"/);
    expect(chatPanel).toMatch(/id="chat-workbench-header"/);
    expect(chatPanel).toMatch(/id="chat-workbench-composer"/);
    expect(chatPanel).toMatch(/id="chat-mobile-sidebar-toggle"/);
    expect(chatPanel).toMatch(/id="chat-prompt-debug-modal"/);
    expect(chatPanel).toMatch(/id="chat-compaction-review-modal"/);
    expect(chatPanel).toMatch(
      /className="chat-branch-wrapper chat-branch-wrapper-assistant chat-branch-wrapper-streaming"/,
    );
    expect(publicSharedChat).toMatch(/id="public-shared-chat-view"/);
    expect(publicSharedChat).toMatch(/id="public-shared-chat-panel"/);
    expect(publicSharedChat).toMatch(/id="public-shared-chat-composer"/);
  });

  it('unifies embedded chat control surfaces under one Modern variable', () => {
    const css = read(cssPath);

    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.chat-panel-embedded\s*\{[\s\S]*--chat-embedded-control-surface:\s*var\(--color-panel\);/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.chat-panel-embedded\s+\.chat-header\s*\{[\s\S]*background:\s*var\(--color-chrome\);[\s\S]*border-radius:\s*var\(--workbench-surface-radius\);/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.chat-panel-embedded\s+\.chat-workspace-conversation-trigger[\s\S]*background:\s*var\(--chat-embedded-control-surface\)/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.chat-panel-embedded\s+\.chat-input-wrapper\s*\{[\s\S]*background:\s*var\(--color-panel\);[\s\S]*border-radius:\s*var\(--workbench-surface-radius\);/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.chat-panel-embedded\s+\.chat-header-actions\s+:is\([\s\S]*?\.model-selector-trigger\)\s*\{[\s\S]*?background:\s*var\(--chat-embedded-control-surface\);/,
    );
    const editorFocus = '.chat-input-wrapper:has(.chat-rich-input:focus)';
    expect(getRuleBody(read(chatCssPath), editorFocus)).toMatch(
      /border-color:\s*var\(--color-primary\)/,
    );
    expect(
      getRuleBody(css, `[data-theme-pack='modern'] .chat-panel-embedded ${editorFocus}`),
    ).toMatch(/border-color:\s*var\(--color-focus\)/);
    expect(css).not.toMatch(/\.chat-panel-embedded\s+\.chat-input-wrapper:focus-within/);
    expect(read(chatCssPath)).toMatch(
      /@media \(forced-colors: active\)\s*\{\s*\.chat-input-wrapper:has\(\.chat-rich-input:focus\)\s*\{\s*outline:\s*2px solid Highlight;/,
    );
  });

  it('keeps the active Modern chat row readable on the solid primary fill', () => {
    const css = read(cssPath);
    const activeRow = getRuleBody(css, `[data-theme-pack='modern'] .chat-conversation-item.active`);
    expect(activeRow).toContain('background: var(--color-primary);');
    expect(activeRow).toContain('color: var(--color-primary-text);');
    expect(activeRow).toContain('--item-bg: var(--color-primary);');
    expect(css).toMatch(
      /\.chat-conversation-item\.active \.chat-conversation-title,[^{}]*\.chat-conversation-item\.active \.chat-conversation-meta,[^{}]*\.chat-action-btn[^{}]*\{\s*color: var\(--color-primary-text\);\s*\}/,
    );
    expect(css).not.toMatch(
      /\.chat-conversation-item\.active \.chat-conversation-meta\s*\{\s*opacity/,
    );
    expect(
      getRuleBody(
        css,
        `[data-theme-pack='modern'] .chat-conversation-item.active .chat-search-highlight`,
      ),
    ).toContain('color: var(--color-text-inverse);');
  });

  it('wires chat sidebar resizing through the drag-end commit callback', () => {
    const chatPanel = read(chatPanelPath);

    expect(chatPanel).toMatch(/const commitResizeSidebar = useCallback\(/);
    expect(chatPanel).toMatch(/onResizeEnd=\{commitResizeSidebar\}/);
  });

  it('styles sandboxed HTML components like the other inline visualizations', () => {
    const css = read(cssPath);
    const chatCss = read(chatCssPath);

    // Modern pack: the tool-call shell around an HTML component is transparent and borderless.
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.tool-call\.tool-call-html-component,[\s\S]*?\{[\s\S]*?background:\s*transparent;[\s\S]*?border:\s*none;[\s\S]*?padding:\s*0;/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.chat-tool-calls\s+\.tool-call\.tool-call-html-component\.tool-call-complete/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.tool-call\.tool-call-html-component:hover,[\s\S]*?\{[\s\S]*?background:\s*transparent;[\s\S]*?border-color:\s*transparent;/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.html-component-container\s*\{[\s\S]*?background:\s*var\(--color-editor\);[\s\S]*?border-radius:\s*var\(--workbench-control-radius\);/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.html-component-action-btn,[\s\S]*?\{[\s\S]*?border-radius:\s*var\(--workbench-control-radius\);/,
    );

    // Base chat styles: token-driven container, borderless frame, error and source surfaces.
    expect(chatCss).toMatch(
      /\.tool-call-html-component\s*\{[\s\S]*?border:\s*none;[\s\S]*?background:\s*transparent;[\s\S]*?padding:\s*0;/,
    );
    expect(chatCss).toMatch(
      /\.html-component-container\s*\{[\s\S]*?background:\s*var\(--color-surface\);[\s\S]*?border:\s*1px solid var\(--color-border\);[\s\S]*?border-radius:\s*var\(--radius-md\);[\s\S]*?padding:\s*var\(--space-md\);/,
    );
    expect(chatCss).toMatch(
      /\.html-component-frame\s*\{[\s\S]*?display:\s*block;[\s\S]*?width:\s*100%;[\s\S]*?border:\s*0;[\s\S]*?background:\s*transparent;/,
    );
    expect(chatCss).toMatch(
      /\.html-component-error\s*\{[\s\S]*?background:\s*var\(--color-error-light\);[\s\S]*?border:\s*1px solid var\(--color-error-border\);[\s\S]*?color:\s*var\(--color-error\);/,
    );
    expect(chatCss).toMatch(/\.html-component-canvas\[hidden\]\s*\{[\s\S]*?display:\s*none;/);
    expect(chatCss).toMatch(
      /\.html-component-heading\s*\{[\s\S]*?flex-direction:\s*column;[\s\S]*?gap:\s*0;[\s\S]*?text-align:\s*left;/,
    );
    expect(chatCss).toMatch(
      /\.html-component-description\s*\{[\s\S]*?margin:\s*0;[\s\S]*?color:\s*var\(--color-text-muted\);/,
    );
    expect(chatCss).toMatch(
      /\.html-component-source\s*\{[\s\S]*?overflow:\s*hidden;[\s\S]*?border:\s*1px solid var\(--color-border\);[\s\S]*?font-size:\s*var\(--text-xs\);/,
    );
    expect(chatCss).toMatch(/\.html-component-source\s+\.cm-editor\s*\{[\s\S]*?height:\s*100%;/);
    expect(chatCss).toMatch(
      /\.html-component-source\s*>\s*\.cm-theme-none\s*\{[\s\S]*?height:\s*100%;/,
    );
    expect(chatCss).toMatch(/\.html-component-with-anchor\s*\{[\s\S]*?max-width:\s*730px;/);
    expect(chatCss).toMatch(/\.html-component-with-anchor-expanded\s*\{[\s\S]*?max-width:\s*none;/);
  });

  it('gives the Modern shared chat the signed-in gutters, titlebar, and phone topnav', () => {
    const css = read(cssPath);
    const responsiveCss = read(responsiveCssPath);
    const modernMax768 = getRuleBody(css, '@media (max-width: 768px)');
    const modernMax480 = getRuleBody(css, '@media (max-width: 480px)');
    const responsiveMax768 = getRuleBody(responsiveCss, '@media (max-width: 768px)');

    const sharedHostRule = getRuleBody(
      css,
      "[data-theme-pack='modern'] .chat-workbench-shell > .shared-blur-host",
    );
    expect(sharedHostRule).toMatch(/gap:\s*var\(--workbench-gap\);/);
    expect(sharedHostRule).toMatch(/padding-inline:\s*var\(--workbench-padding\);/);
    const sharedHostChildRule = getRuleBody(
      css,
      "[data-theme-pack='modern'] .chat-workbench-shell > .shared-blur-host > .container",
    );
    expect(sharedHostChildRule).toMatch(/width:\s*100%;/);
    expect(sharedHostChildRule).toMatch(/max-width:\s*none;/);
    expect(sharedHostChildRule).toMatch(/margin:\s*0;/);

    const sharedPanelRule = getRuleBody(css, "[data-theme-pack='modern'] .chat-panel-shared");
    expect(sharedPanelRule).toMatch(/width:\s*100%;/);
    expect(sharedPanelRule).not.toMatch(/background/);
    expect(sharedPanelRule).not.toMatch(/border/);

    const ownerColRule = getRuleBody(css, "[data-theme-pack='modern'] .chat-shared-owner-col");
    expect(ownerColRule).toMatch(/flex-direction:\s*row;/);
    expect(ownerColRule).toMatch(/align-items:\s*baseline;/);
    expect(ownerColRule).toMatch(/justify-content:\s*flex-end;/);
    expect(ownerColRule).toMatch(/gap:\s*var\(--space-xs\);/);
    expect(ownerColRule).toMatch(/min-width:\s*0;/);
    expect(ownerColRule).toMatch(/max-width:\s*100%;/);
    const headerRightRule = getRuleBody(
      css,
      "[data-theme-pack='modern'] .chat-shared-header-right",
    );
    expect(headerRightRule).toMatch(/flex-shrink:\s*1;/);
    expect(headerRightRule).toMatch(/min-width:\s*0;/);
    expect(headerRightRule).toMatch(/max-width:\s*45%;/);
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.chat-shared-owner-label\s*\{[^}]*flex:\s*none;/,
    );
    expect(css).toMatch(
      /\[data-theme-pack='modern'\]\s+\.chat-shared-owner-value\s*\{[^}]*min-width:\s*0;/,
    );

    const topnavLinksRule = getRuleBody(
      css,
      "[data-theme-pack='modern'] .chat-workbench-topnav .topnav-links",
    );
    expect(topnavLinksRule).toMatch(/grid-column:\s*-2\s*\/\s*-1;/);
    expect(topnavLinksRule).toMatch(/justify-self:\s*end;/);

    const sharedHostPhoneRule = getRuleBody(
      modernMax768,
      "[data-theme-pack='modern'] .chat-workbench-shell > .shared-blur-host",
    );
    expect(sharedHostPhoneRule).toMatch(/padding-inline:\s*var\(--space-xs\);/);
    const sharedInfoPhoneRule = getRuleBody(
      modernMax768,
      "[data-theme-pack='modern'] .chat-header-shared .chat-header-info",
    );
    expect(sharedInfoPhoneRule).toMatch(/padding-inline-start:\s*0;/);
    const modernLinksPhoneRule = getRuleBody(
      modernMax768,
      "[data-theme-pack='modern'] .chat-workbench-topnav .topnav-links",
    );
    expect(modernLinksPhoneRule).toMatch(/display:\s*flex;/);
    expect(modernLinksPhoneRule).toMatch(/padding-top:\s*0;/);
    expect(modernLinksPhoneRule).toMatch(/border-top:\s*0;/);

    const sharedHeaderTinyRule = getRuleBody(
      modernMax480,
      "[data-theme-pack='modern'] .chat-header.chat-header-shared",
    );
    expect(sharedHeaderTinyRule).toMatch(/padding-block:\s*var\(--space-xs\);/);
    const ownerColTinyRule = getRuleBody(
      modernMax480,
      "[data-theme-pack='modern'] .chat-shared-owner-col",
    );
    expect(ownerColTinyRule).toMatch(/justify-content:\s*flex-start;/);
    const headerRightTinyRule = getRuleBody(
      modernMax480,
      "[data-theme-pack='modern'] .chat-shared-header-right",
    );
    expect(headerRightTinyRule).toMatch(/max-width:\s*none;/);

    const allPackLinksPhoneRule = getRuleBody(
      responsiveMax768,
      '.chat-workbench-topnav .topnav-links',
    );
    expect(allPackLinksPhoneRule).toMatch(/display:\s*flex;/);
    expect(allPackLinksPhoneRule).toMatch(/order:\s*initial;/);
    expect(allPackLinksPhoneRule).toMatch(/width:\s*auto;/);
  });
});
