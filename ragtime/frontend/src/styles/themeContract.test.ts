// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { readFileSync } from 'node:fs';
// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { cwd } from 'node:process';
// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { join } from 'node:path';

import { describe, expect, it } from 'vitest';

import { getRuleBody } from '@/testHelpers/cssRuleUtils';

const TERMINAL_ANSI_SUFFIXES = [
  'black',
  'red',
  'green',
  'yellow',
  'blue',
  'magenta',
  'cyan',
  'white',
  'bright-black',
  'bright-red',
  'bright-green',
  'bright-yellow',
  'bright-blue',
  'bright-magenta',
  'bright-cyan',
  'bright-white',
] as const;

const REQUIRED_THEME_TOKENS = [
  '--color-workbench',
  '--color-chrome',
  '--color-editor',
  '--color-panel',
  '--color-widget',
  '--color-badge-accent-bg',
  '--color-badge-accent-text',
  '--color-focus',
  '--color-sash-hover',
  '--color-terminal-surface',
  '--color-terminal-foreground',
  '--color-terminal-cursor',
  '--color-terminal-selection',
  ...TERMINAL_ANSI_SUFFIXES.map((suffix) => `--color-terminal-ansi-${suffix}`),
] as const;

const LEGACY_TERMINAL_TOKEN_PATTERN =
  /--terminal-(?:background|foreground|cursor|cursor-accent|selection-background|selection-inactive-background|ansi-[\w-]+)/;

function readProjectFile(relativePath: string): string {
  return readFileSync(join(cwd(), relativePath), 'utf8');
}

function getMergedRuleProperties(css: string, selector: string): Record<string, string> {
  const blocks: string[] = [];
  let searchStart = 0;

  while (searchStart < css.length) {
    const start = css.indexOf(`${selector} {`, searchStart);
    if (start < 0) {
      break;
    }

    const bodyStart = css.indexOf('{', start);
    let depth = 0;

    for (let index = bodyStart; index < css.length; index += 1) {
      const character = css[index];
      if (character === '{') depth += 1;
      if (character === '}') {
        depth -= 1;
        if (depth === 0) {
          blocks.push(css.slice(bodyStart + 1, index));
          searchStart = index + 1;
          break;
        }
      }
    }
  }

  expect(blocks.length).toBeGreaterThan(0);
  return Object.assign({}, ...blocks.map((block) => parseCustomProperties(block)));
}

function parseCustomProperties(block: string): Record<string, string> {
  return Object.fromEntries(
    Array.from(block.matchAll(/(--[\w-]+)\s*:\s*([^;]+);/g), (match) => [
      match[1],
      match[2].trim(),
    ]),
  );
}

function collectDirectVarEdges(properties: Record<string, string>): Map<string, string[]> {
  return new Map(
    Object.entries(properties).map(([property, value]) => [
      property,
      Array.from(value.matchAll(/var\((--[\w-]+)/g), (match) => match[1]),
    ]),
  );
}

function expectNoAliasCycles(properties: Record<string, string>): void {
  const edges = collectDirectVarEdges(properties);
  const visiting = new Set<string>();
  const visited = new Set<string>();

  const visit = (property: string, path: string[]) => {
    if (visited.has(property)) {
      return;
    }
    if (visiting.has(property)) {
      throw new Error(`Alias cycle detected: ${[...path, property].join(' -> ')}`);
    }

    visiting.add(property);
    for (const dependency of edges.get(property) ?? []) {
      if (edges.has(dependency)) {
        visit(dependency, [...path, property]);
      }
    }
    visiting.delete(property);
    visited.add(property);
  };

  for (const property of edges.keys()) {
    visit(property, []);
  }
}

function expectRequiredTokens(properties: Record<string, string>): void {
  for (const token of REQUIRED_THEME_TOKENS) {
    expect(properties[token], `${token} should be defined`).toBeTruthy();
  }
}

describe('theme contract', () => {
  it('defines the required theme and canonical terminal tokens for each pack and effective mode', () => {
    const themeCss = readProjectFile('src/styles/theme.css');
    const serifCss = readProjectFile('src/styles/themes/serif.css');
    const modernCss = readProjectFile('src/styles/themes/modern.css');

    const defaultDark = getMergedRuleProperties(themeCss, ':root');
    const defaultLight = getMergedRuleProperties(themeCss, "[data-theme='light']");
    const defaultSystemLight = getMergedRuleProperties(
      getRuleBody(themeCss, '@media (prefers-color-scheme: light)'),
      ":root:not([data-theme='dark'])",
    );

    const serifDark = getMergedRuleProperties(serifCss, "[data-theme-pack='serif']");
    const serifLight = getMergedRuleProperties(
      serifCss,
      "[data-theme-pack='serif'][data-theme='light']",
    );
    const serifSystemLight = getMergedRuleProperties(
      getRuleBody(serifCss, '@media (prefers-color-scheme: light)'),
      "[data-theme-pack='serif']:not([data-theme='dark'])",
    );

    const modernDark = getMergedRuleProperties(modernCss, "[data-theme-pack='modern']");
    const modernLight = getMergedRuleProperties(
      modernCss,
      "[data-theme-pack='modern'][data-theme='light']",
    );
    const modernSystemLight = getMergedRuleProperties(
      getRuleBody(modernCss, '@media (prefers-color-scheme: light)'),
      "[data-theme-pack='modern']:not([data-theme='dark'])",
    );

    for (const properties of [
      defaultDark,
      defaultLight,
      defaultSystemLight,
      serifDark,
      serifLight,
      serifSystemLight,
      modernDark,
      modernLight,
      modernSystemLight,
    ]) {
      expectRequiredTokens(properties);
    }
  });

  it('keeps explicit and system light token blocks identical for every pack', () => {
    const themeCss = readProjectFile('src/styles/theme.css');
    const serifCss = readProjectFile('src/styles/themes/serif.css');
    const modernCss = readProjectFile('src/styles/themes/modern.css');

    expect(parseCustomProperties(getRuleBody(themeCss, "[data-theme='light']"))).toEqual(
      parseCustomProperties(
        getRuleBody(
          getRuleBody(themeCss, '@media (prefers-color-scheme: light)'),
          ":root:not([data-theme='dark'])",
        ),
      ),
    );

    expect(
      parseCustomProperties(getRuleBody(serifCss, "[data-theme-pack='serif'][data-theme='light']")),
    ).toEqual(
      parseCustomProperties(
        getRuleBody(
          getRuleBody(serifCss, '@media (prefers-color-scheme: light)'),
          "[data-theme-pack='serif']:not([data-theme='dark'])",
        ),
      ),
    );

    expect(
      parseCustomProperties(
        getRuleBody(modernCss, "[data-theme-pack='modern'][data-theme='light']"),
      ),
    ).toEqual(
      parseCustomProperties(
        getRuleBody(
          getRuleBody(modernCss, '@media (prefers-color-scheme: light)'),
          "[data-theme-pack='modern']:not([data-theme='dark'])",
        ),
      ),
    );
  });

  it('uses only canonical terminal token names and has no alias cycles in theme declarations', () => {
    const files = [
      'src/styles/theme.css',
      'src/styles/themes/serif.css',
      'src/styles/themes/modern.css',
    ] as const;

    for (const relativePath of files) {
      const css = readProjectFile(relativePath);
      expect(css).not.toMatch(LEGACY_TERMINAL_TOKEN_PATTERN);
      expectNoAliasCycles(parseCustomProperties(css));
    }
  });

  it('uses local font assets and validates the pre-paint pack against the shared allowlist', () => {
    const html = readProjectFile('index.html');

    expect(html).not.toContain('fonts.googleapis.com');
    expect(html).not.toContain('fonts.gstatic.com');
    expect(html).toContain("var allowedThemePacks = ['default', 'modern', 'serif'];");
    expect(html).toContain("if (allowedThemePacks.includes(pack) && pack !== 'default') {");
  });

  it('keeps sash tokens and forced-colors support in the shared workbench contract', () => {
    const themeCss = readProjectFile('src/styles/theme.css');
    const modernCss = readProjectFile('src/styles/themes/modern.css');
    const workbenchCss = readProjectFile('src/styles/workbench.css');

    expect(themeCss).not.toContain('--sash-size: 4px;');
    expect(themeCss).not.toContain('--sash-hover-size: 4px;');
    expect(themeCss).toContain('--color-sash-hover: var(--color-focus);');
    expect(modernCss).toContain('--sash-size: 4px;');
    expect(modernCss).toContain('--sash-hover-size: 4px;');
    expect(workbenchCss).toContain('@media (forced-colors: active)');
    expect(workbenchCss).toContain('background: var(--color-sash-hover);');
  });

  it('keeps compact workbench dimensions out of the base theme contract and inside the Modern pack', () => {
    const themeCss = readProjectFile('src/styles/theme.css');
    const modernCss = readProjectFile('src/styles/themes/modern.css');

    const defaultDark = getMergedRuleProperties(themeCss, ':root');
    const modernDark = getMergedRuleProperties(modernCss, "[data-theme-pack='modern']");

    expect(defaultDark['--workbench-gap']).toBeUndefined();
    expect(defaultDark['--workbench-padding']).toBeUndefined();
    expect(defaultDark['--workbench-surface-radius']).toBeUndefined();
    expect(defaultDark['--workbench-control-radius']).toBeUndefined();
    expect(defaultDark['--workbench-titlebar-height']).toBeUndefined();
    expect(defaultDark['--workbench-toolbar-height']).toBeUndefined();
    expect(defaultDark['--workbench-control-height']).toBeUndefined();
    expect(defaultDark['--sash-size']).toBeUndefined();
    expect(defaultDark['--sash-hover-size']).toBeUndefined();

    expect(modernDark['--workbench-gap']).toBe('4px');
    expect(modernDark['--workbench-padding']).toBe('8px');
    expect(modernDark['--workbench-surface-radius']).toBe('8px');
    expect(modernDark['--workbench-control-radius']).toBe('4px');
    expect(modernDark['--workbench-titlebar-height']).toBe('35px');
    expect(modernDark['--workbench-toolbar-height']).toBe('32px');
    expect(modernDark['--workbench-control-height']).toBe('28px');
    expect(modernDark['--sash-size']).toBe('4px');
    expect(modernDark['--sash-hover-size']).toBe('4px');
  });

  it('defines the canonical toast z-layer token in the root theme contract', () => {
    const themeCss = readProjectFile('src/styles/theme.css');
    const defaultDark = getMergedRuleProperties(themeCss, ':root');

    expect(defaultDark['--z-toast']).toBe('1200');
  });
});

const WCAG_AA_TEXT_CONTRAST = 4.5;
const FAINT_TEXT_TOKENS = ['--color-text-muted', '--color-link', '--color-warning-text'] as const;
const READING_SURFACE_TOKENS = ['--color-surface', '--color-bg-primary'] as const;

function resolveColorValue(
  value: string,
  properties: Record<string, string>,
  property: string,
): string {
  const aliasMatch = /^var\((--[\w-]+)\)$/.exec(value);
  if (!aliasMatch) {
    return value;
  }

  const target = properties[aliasMatch[1]];
  if (!target) {
    throw new Error(`${property} aliases undefined token ${aliasMatch[1]}`);
  }
  return resolveColorValue(target, properties, aliasMatch[1]);
}

function resolveColorToken(properties: Record<string, string>, token: string): string {
  const value = properties[token];
  if (!value) {
    throw new Error(`${token} should be defined`);
  }
  return resolveColorValue(value, properties, token);
}

function relativeLuminance(hexColor: string): number {
  const hex = /^#([0-9a-f]{6})$/i.exec(hexColor)?.[1];
  if (!hex) {
    throw new Error(`Expected a #rrggbb color, got ${hexColor}`);
  }

  const [red, green, blue] = [0, 2, 4].map((offset) => {
    const channel = parseInt(hex.slice(offset, offset + 2), 16) / 255;
    return channel <= 0.03928 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * red + 0.7152 * green + 0.0722 * blue;
}

function contrastRatio(foreground: string, background: string): number {
  const luminances = [relativeLuminance(foreground), relativeLuminance(background)];
  const lighter = Math.max(...luminances);
  const darker = Math.min(...luminances);
  return (lighter + 0.05) / (darker + 0.05);
}

describe('tool count badge contrast', () => {
  it('meets AA in every theme mode and uses the badge tokens', () => {
    const base = readProjectFile('src/styles/theme.css');
    const modes = [
      getMergedRuleProperties(base, ':root'),
      getMergedRuleProperties(base, "[data-theme='light']"),
      getMergedRuleProperties(
        getRuleBody(base, '@media (prefers-color-scheme: light)'),
        ":root:not([data-theme='dark'])",
      ),
    ];
    const allModes = [...modes];
    for (const pack of ['modern', 'serif']) {
      const css = readProjectFile(`src/styles/themes/${pack}.css`);
      const selector = `[data-theme-pack='${pack}']`;
      allModes.push(
        { ...modes[0], ...getMergedRuleProperties(css, selector) },
        { ...modes[1], ...getMergedRuleProperties(css, `${selector}[data-theme='light']`) },
        {
          ...modes[2],
          ...getMergedRuleProperties(
            getRuleBody(css, '@media (prefers-color-scheme: light)'),
            `${selector}:not([data-theme='dark'])`,
          ),
        },
      );
    }
    for (const properties of allModes) {
      expect(
        contrastRatio(
          resolveColorToken(properties, '--color-badge-accent-text'),
          resolveColorToken(properties, '--color-badge-accent-bg'),
        ),
      ).toBeGreaterThanOrEqual(4.5);
    }
    const badge = getRuleBody(readProjectFile('src/styles/components.css'), '.tool-count-badge');
    expect(badge).toContain('background: var(--color-badge-accent-bg);');
    expect(badge).toContain('color: var(--color-badge-accent-text);');
  });
});

describe('faint text contrast', () => {
  it('keeps muted, link and warning text at 4.5:1 on surfaces in every Serif and Default mode', () => {
    const themeCss = readProjectFile('src/styles/theme.css');
    const serifCss = readProjectFile('src/styles/themes/serif.css');

    const defaultModes = {
      'Default dark': getMergedRuleProperties(themeCss, ':root'),
      'Default light': getMergedRuleProperties(themeCss, "[data-theme='light']"),
      'Default system light': getMergedRuleProperties(
        getRuleBody(themeCss, '@media (prefers-color-scheme: light)'),
        ":root:not([data-theme='dark'])",
      ),
    };
    const serifModes = {
      'Serif dark': {
        ...defaultModes['Default dark'],
        ...getMergedRuleProperties(serifCss, "[data-theme-pack='serif']"),
      },
      'Serif light': {
        ...defaultModes['Default light'],
        ...getMergedRuleProperties(serifCss, "[data-theme-pack='serif'][data-theme='light']"),
      },
      'Serif system light': {
        ...defaultModes['Default system light'],
        ...getMergedRuleProperties(
          getRuleBody(serifCss, '@media (prefers-color-scheme: light)'),
          "[data-theme-pack='serif']:not([data-theme='dark'])",
        ),
      },
    };

    for (const [modeName, properties] of Object.entries({ ...defaultModes, ...serifModes })) {
      for (const surfaceToken of READING_SURFACE_TOKENS) {
        const surface = resolveColorToken(properties, surfaceToken);
        for (const textToken of FAINT_TEXT_TOKENS) {
          const ratio = contrastRatio(resolveColorToken(properties, textToken), surface);
          expect(
            ratio,
            `${modeName}: ${textToken} on ${surfaceToken} is ${ratio.toFixed(2)}:1`,
          ).toBeGreaterThanOrEqual(WCAG_AA_TEXT_CONTRAST);
        }
      }
    }
  });
});

function normalizeDeclarations(body: string): string {
  return body.replace(/\s+/g, ' ').trim();
}

describe('system light code blocks', () => {
  it('repeats the explicit light code block rules under system light for every pack', () => {
    const chatCss = readProjectFile('src/styles/chat.css');
    const systemLightBody = getRuleBody(chatCss, '@media (prefers-color-scheme: light)');

    const explicitLightSelectors = [
      "[data-theme='light'] .markdown-codeblock",
      "[data-theme='light'] .markdown-codeblock-header",
      "[data-theme='light'] .markdown-codeblock-copy:hover",
    ];

    for (const explicitSelector of explicitLightSelectors) {
      const systemSelector = explicitSelector.replace(
        "[data-theme='light']",
        ":root:not([data-theme='dark'])",
      );
      const explicitDeclarations = normalizeDeclarations(getRuleBody(chatCss, explicitSelector));
      expect(explicitDeclarations).not.toBe('');
      expect(normalizeDeclarations(getRuleBody(systemLightBody, systemSelector))).toBe(
        explicitDeclarations,
      );
    }
  });
});
