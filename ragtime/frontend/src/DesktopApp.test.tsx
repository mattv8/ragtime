import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { api, apiFetch } from '@/api/client';
import { getRuleBody } from '@/testHelpers/cssRuleUtils';
import { DesktopApp } from './DesktopApp';
import { StrictMode, useEffect, useRef } from 'react';
// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { readFileSync } from 'node:fs';
// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { cwd } from 'node:process';
// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { join } from 'node:path';

vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn(), isTauri: () => true }));
vi.mock('@tauri-apps/api/event', () => ({ listen: vi.fn(async () => () => {}) }));
vi.mock('@tauri-apps/api/window', () => ({
  getCurrentWindow: () => ({
    minimize: minimizeWindow,
    toggleMaximize: maximizeWindow,
    isFullscreen: async () => false,
    onResized: async () => () => {},
  }),
}));
const { minimizeWindow, maximizeWindow } = vi.hoisted(() => ({
  minimizeWindow: vi.fn().mockResolvedValue(undefined),
  maximizeWindow: vi.fn().mockResolvedValue(undefined),
}));
vi.mock('@/api/client', () => ({ api: { getCurrentUser: vi.fn() }, apiFetch: vi.fn() }));
vi.mock('@/auth/sessionLifecycle', () => ({
  sessionLifecycle: { adoptSession: vi.fn(), capture: vi.fn() },
}));
const mockAvailableModels = vi.hoisted(() => ({ current: [] as Array<Record<string, unknown>> }));
const mockAvailableReadiness = vi.hoisted(() => ({
  current: undefined as
    | { provider_states: Array<{ provider: string; base_url: string }> }
    | undefined,
}));
vi.mock('@/contexts/AvailableModelsContext', () => ({
  AvailableModelsProvider: ({ children }: { children: React.ReactNode }) => children,
  useAvailableModels: () => ({
    models: mockAvailableModels.current,
    readiness: mockAvailableReadiness.current,
    refresh: vi.fn(),
  }),
}));
vi.mock('@/components/settings/DesktopMcpServers', () => ({
  DesktopMcpServers: () => <div id="desktop-mcp-test" />,
}));
const aiModelsCalls = vi.hoisted(() => [] as Array<Record<string, unknown>>);
vi.mock('@/components/settings/DesktopAiModels', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/components/settings/DesktopAiModels')>();
  return {
    ...actual,
    DesktopAiModels: (props: React.ComponentProps<typeof actual.DesktopAiModels>) => {
      aiModelsCalls.push(props as unknown as Record<string, unknown>);
      return (
        <>
          <actual.DesktopAiModels {...props} />
          <button type="button" onClick={() => props.onSelectionChanged?.()}>
            Selection changed
          </button>
          <button
            type="button"
            onClick={() =>
              props.onConnected?.('Saved model', {
                configured: true,
                provider: 'openrouter',
                model: 'saved',
                has_key: true,
              } as never)
            }
          >
            Connect saved model
          </button>
        </>
      );
    },
  };
});
const toolsPanelProps = vi.hoisted(() => vi.fn());
vi.mock('@/components/ToolsPanel', () => ({
  ToolsPanel: (props: unknown) => {
    toolsPanelProps(props);
    return <div id="tools-connections" />;
  },
}));
const engineeringRenders = vi.hoisted(() => vi.fn());
vi.mock('@/components/DesktopEngineering', () => ({
  DesktopEngineering: () => {
    engineeringRenders();
    return <div id="desktop-engineering-test" />;
  },
}));
vi.mock('@/components/ChatPanel', () => ({
  ChatPanel: ({
    desktopReconnecting,
    desktopRouteActive,
    needsModel,
    onOpenModelSetup,
    onActiveConversationChange,
    onHasPersistedChatsChange,
    focusComposerRequest,
    onDesktopProviderError,
    onDesktopActiveModelChange,
  }: {
    desktopReconnecting: boolean;
    desktopRouteActive?: boolean;
    needsModel?: boolean;
    onOpenModelSetup?: () => void;
    onActiveConversationChange?: (id: string | null) => void;
    onHasPersistedChatsChange?: (hasChats: boolean) => void;
    focusComposerRequest?: number;
    onDesktopProviderError: (kind: string, provider?: string) => void;
    onDesktopActiveModelChange?: (
      selection:
        | { status: 'ready'; modelId: string; modelName: string; provider: string }
        | { status: 'unavailable'; modelId: string; provider?: string }
        | { status: 'checking'; modelId: string; provider?: string }
        | { status: 'unverified'; modelId: string; provider?: string }
        | null,
    ) => void;
  }) => {
    const input = useRef<HTMLInputElement>(null);
    useEffect(() => {
      if (focusComposerRequest && desktopRouteActive) input.current?.focus();
    }, [focusComposerRequest, desktopRouteActive]);
    return (
      <section
        id="chat-workbench-panel"
        aria-busy={desktopReconnecting}
        data-route-active={String(desktopRouteActive)}
      >
        <input ref={input} aria-label="Draft" />
        <button onClick={() => onActiveConversationChange?.('auto-empty')}>Set empty chat</button>
        <button onClick={() => onHasPersistedChatsChange?.(true)}>Report persisted chats</button>
        <a href="https://manual.example/help">Help</a>
        {needsModel && onOpenModelSetup && (
          <button type="button" onClick={onOpenModelSetup}>
            Connect a model
          </button>
        )}
        <button onClick={() => onDesktopProviderError('credentials')}>Reject key</button>
        <button onClick={() => onDesktopProviderError('credentials', 'anthropic')}>
          Reject Anthropic key
        </button>
        <button
          onClick={() =>
            onDesktopActiveModelChange?.({
              status: 'ready',
              modelId: 'custom-chat',
              modelName: 'Custom Chat',
              provider: 'openai_compatible',
            })
          }
        >
          Switch chat to compatible
        </button>
        <button
          onClick={() =>
            onDesktopActiveModelChange?.({
              status: 'checking',
              modelId: 'claude-opus-4-6',
              provider: 'claude_code',
            })
          }
        >
          Check chat model
        </button>
        <button
          onClick={() =>
            onDesktopActiveModelChange?.({
              status: 'unverified',
              modelId: 'claude-opus-4-6',
              provider: 'claude_code',
            })
          }
        >
          Mark chat unverified
        </button>
        <button onClick={() => onDesktopProviderError('rate_limited')}>Throttle</button>
        <button onClick={() => onDesktopProviderError('offline')}>Offline</button>
        <button onClick={() => onDesktopProviderError('quota')}>Out of credit</button>
        <button
          onClick={() =>
            onDesktopActiveModelChange?.({
              status: 'ready',
              modelId: 'claude-opus-4-6',
              modelName: 'Claude Opus 4.6',
              provider: 'claude_code',
            })
          }
        >
          Switch chat to Claude Code
        </button>
        <button
          onClick={() =>
            onDesktopActiveModelChange?.({
              status: 'unavailable',
              modelId: 'old',
              provider: 'ollama',
            })
          }
        >
          Mark chat model unavailable
        </button>
        <button onClick={() => onDesktopProviderError('model_unavailable', 'claude_code')}>
          Report Claude unavailable
        </button>
      </section>
    );
  },
}));

const native = vi.mocked(invoke);
const grant = { mode: 'upgrade', launch_id: 'candidate', pending: true, locked: [] };
const status = {
  state: 'ready',
  version: '1.0.0',
  platform: 'macos',
  activity: { ...grant, mode: 'ordinary', pending: false },
};
const configuredProvider = {
  configured: true,
  provider: 'openai',
  model: 'gpt-4.1',
  base_url: null,
  has_key: true,
};

it('keeps Windows window controls usable during startup', async () => {
  fixture();
  vi.stubGlobal('navigator', { ...navigator, userAgent: 'Windows NT 10.0' });
  let enable!: () => void;
  const enabling = new Promise<void>((resolve) => {
    enable = resolve;
  });
  native.mockImplementation((name) =>
    name === 'desktop_enable_window_chrome' ? enabling : new Promise(() => {}),
  );
  render(
    <StrictMode>
      <DesktopApp />
    </StrictMode>,
  );
  expect(screen.queryByRole('button', { name: 'Minimize' })).toBeNull();
  await act(async () => enable());
  expect(
    native.mock.calls.filter(([name]) => name === 'desktop_enable_window_chrome'),
  ).toHaveLength(1);
  for (const name of ['Minimize', 'Maximize or restore', 'Close']) {
    expect(
      screen.getByRole('button', { name }).querySelector('svg[aria-hidden="true"]'),
    ).toBeTruthy();
  }
  fireEvent.click(screen.getByRole('button', { name: 'Minimize' }));
  fireEvent.click(screen.getByRole('button', { name: 'Maximize or restore' }));
  fireEvent.click(screen.getByRole('button', { name: 'Close' }));
  expect(minimizeWindow).toHaveBeenCalled();
  expect(maximizeWindow).toHaveBeenCalled();
  expect(native).toHaveBeenCalledWith('desktop_close');
});

it('shows onboarding while keeping the chat panel mounted on a fresh launch', async () => {
  fixture();
  native.mockResolvedValue(status);
  render(<DesktopApp />);
  expect(await screen.findByRole('heading', { name: 'Connect a model' })).toBeTruthy();
  expect(document.getElementById('workbench-onboarding-route')?.hidden).toBe(false);
  expect(document.getElementById('workbench-chat-route')?.hidden).toBe(true);
  expect(document.getElementById('chat-workbench-panel')).toBeTruthy();
  expect(screen.getByRole('button', { name: 'No model' })).toBeTruthy();
  expect(screen.getByRole('button', { name: 'Chat' })).toBeTruthy();
  expect(screen.getByRole('button', { name: 'Settings' })).toBeTruthy();
});

it('preserves an onboarding key while visiting settings', async () => {
  fixture();
  native.mockResolvedValue(status);
  render(<DesktopApp />);
  fireEvent.change(await screen.findByLabelText('Model provider'), { target: { value: 'openai' } });
  const key = screen.getByLabelText('API key') as HTMLInputElement;
  fireEvent.change(key, { target: { value: 'unsaved-key' } });
  fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
  fireEvent.click(screen.getByRole('button', { name: /AI models/i }));
  expect(document.getElementById('desktop-setup-pointer')).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: 'Continue setup' }));
  expect(screen.getByLabelText('API key')).toBe(key);
  expect(key.value).toBe('unsaved-key');
  await waitFor(() => expect(document.activeElement).toBe(key));
});

it('opens Data and backups from first-run onboarding', async () => {
  fixture();
  native.mockResolvedValue(status);
  render(<DesktopApp />);
  fireEvent.click(await screen.findByRole('button', { name: 'Open Data & backups' }));
  await waitFor(() => {
    expect(
      screen.getByRole('button', { name: /Data & backups/i }).getAttribute('aria-expanded'),
    ).toBe('true');
    expect(document.activeElement).toBe(
      document.querySelector('#desktop-settings-item-data .settings-accordion-header'),
    );
  });
});

it('keeps first-run restore available when a new empty chat is reported', async () => {
  fixture();
  native.mockResolvedValue(status);
  render(<DesktopApp />);
  await screen.findByRole('button', { name: 'Open Data & backups' });
  fireEvent.click(screen.getByText('Set empty chat', { selector: 'button' }));
  fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
  fireEvent.click(screen.getByRole('button', { name: 'Chat' }));
  expect(screen.getByRole('button', { name: 'Open Data & backups' })).toBeTruthy();
  expect(screen.queryByRole('button', { name: 'View existing chats' })).toBeNull();
});

it('offers existing chats when restored persisted history is reported without a stored chat id', async () => {
  fixture();
  native.mockResolvedValue(status);
  render(<DesktopApp />);
  await screen.findByRole('button', { name: 'Open Data & backups' });
  fireEvent.click(screen.getByText('Report persisted chats', { selector: 'button' }));
  fireEvent.click(screen.getByRole('button', { name: 'View existing chats' }));
  await waitFor(() => expect(document.activeElement).toBe(screen.getByLabelText('Draft')));
});

it('allows recovery profiles to view chats and return to setup', async () => {
  fixture(null, ['chat'], ['chat', 'settings'], {
    configured: false,
    provider: 'openai',
    needs: 'openai_key',
    base_url: null,
  });
  native.mockResolvedValue(status);
  render(<DesktopApp />);
  const key = await screen.findByLabelText('API key');
  await waitFor(() => expect(document.activeElement).toBe(key));
  fireEvent.click(screen.getByRole('button', { name: 'View existing chats' }));
  expect(screen.getByLabelText('Draft')).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: 'Connect a model' }));
  expect(screen.getByLabelText('API key')).toBe(key);
  await waitFor(() => expect(document.activeElement).toBe(key));
});

it('keeps settings setup open after disconnect until returning to chat', async () => {
  const provider: Record<string, unknown> = { ...configuredProvider };
  fixture(null, ['chat'], ['chat', 'settings'], provider);
  native.mockResolvedValue(status);
  render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
  fireEvent.click(screen.getByRole('button', { name: /AI models/i }));
  Object.assign(provider, { configured: false, provider: null, model: null, has_key: false });
  fireEvent.click(screen.getByText('Selection changed'));
  await waitFor(() => expect(screen.getByRole('button', { name: 'No model' })).toBeTruthy());
  expect(screen.getByRole('button', { name: /AI models/i }).getAttribute('aria-expanded')).toBe(
    'true',
  );
  expect(document.getElementById('desktop-provider-settings')?.closest('[hidden]')).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Chat' }));
  expect(screen.getByRole('heading', { name: 'Connect a model' })).toBeTruthy();
});

it('keeps desktop modal and compact layout contracts', () => {
  fixture();
  const css = readFileSync(join(cwd(), 'src/styles/desktop.css'), 'utf8');
  expect(css).toMatch(
    /body:has\(#desktop-shell\[data-custom-chrome='true'\]\)\s*\{[^}]*--desktop-titlebar-height:\s*35px/s,
  );
  expect(css).toMatch(
    /body:has\(#desktop-shell\[data-custom-chrome='true'\]\) \.modal-overlay,\s*body:has\(#desktop-shell\[data-custom-chrome='true'\]\) \.image-modal-overlay\s*\{[^}]*top:\s*var\(--desktop-titlebar-height\)/s,
  );
  expect(css).not.toMatch(/\.image-modal-overlay\s*\{[^}]*z-index:\s*var\(--z-modal\)/s);
  expect(css).toMatch(
    /body:has\(\s*\.modal-overlay,\s*\.image-modal-overlay,\s*\[role='dialog'\]\[aria-modal='true'\]:not\(#chat-workbench-sidebar\),\s*\[role='alertdialog'\]\[aria-modal='true'\]\s*\)\s*#desktop-shell\s*#workbench-topnav\s*\{[^}]*z-index:\s*calc\(var\(--z-modal\) - 1\)/s,
  );
  expect(css).not.toMatch(/\.chat-composer-footer\s*\{[^}]*flex-wrap:\s*nowrap/s);
  const finePointer = css.split('@media (max-width: 768px) and (not (pointer: coarse))')[1];
  expect(finePointer).toBeDefined();
  expect(finePointer).toMatch(/#workbench-topnav[\s\S]*min-height:\s*28px/);
  expect(finePointer).toMatch(/#chat-workbench-composer[\s\S]*height:\s*30px/);
  const switcher = css.match(/#desktop-view-switcher\s*\{[^}]*appearance:\s*auto;[^}]*\}/s)?.[0];
  expect(switcher).toContain('padding-inline: var(--space-xs);');
  expect(switcher).toContain('min-width: calc(4ch + 28px);');
  expect(switcher).not.toContain('1.75rem');
  expect(css).toMatch(
    /@media \(max-width: 260px\)\s*\{\s*#desktop-workbench #chat-workbench-header \.chat-header-title-row\s*\{[^}]*clip-path:\s*inset\(50%\)/s,
  );
});

it.each([
  ['macos', 'Macintosh; Intel Mac OS X 10_15_7', true],
  ['windows', 'Windows NT 10.0', true],
  ['linux', 'X11; Linux x86_64', false],
] as const)(
  'marks frame drag regions and excludes interactive controls on %s',
  async (platform, userAgent, hasTitlebar) => {
    fixture();
    vi.stubGlobal('navigator', { ...navigator, userAgent });
    native.mockImplementation(async (name) => {
      if (name === 'desktop_status') return { ...status, platform };
      return undefined;
    });
    render(<DesktopApp />);
    await screen.findByLabelText('Draft');
    if (platform === 'windows') {
      await waitFor(() =>
        expect(document.getElementById('desktop-shell')?.getAttribute('data-custom-chrome')).toBe(
          'true',
        ),
      );
    }
    expect(
      document.getElementById('workbench-topnav')?.getAttribute('data-tauri-drag-region'),
    ).toBe('deep');
    expect(
      document.getElementById('workbench-shell-stack')?.getAttribute('data-tauri-drag-region'),
    ).toBe('true');
    expect(
      document.getElementById('desktop-status-popover')?.getAttribute('data-tauri-drag-region'),
    ).toBe('false');
    for (const control of [
      screen.getByRole('button', { name: 'Chat' }),
      screen.getByRole('button', { name: 'Settings' }),
      document.getElementById('desktop-view-switcher'),
      document.getElementById('desktop-status-chip'),
    ]) {
      expect(control?.hasAttribute('data-tauri-drag-region')).toBe(false);
    }
    if (hasTitlebar) {
      expect(document.getElementById('desktop-titlebar')).toBeTruthy();
      expect(
        document.getElementById('desktop-drag-region')?.hasAttribute('data-tauri-drag-region'),
      ).toBe(true);
    } else {
      expect(document.getElementById('desktop-titlebar')).toBeNull();
    }
  },
);

it('keeps desktop window drag layout contracts', () => {
  fixture();
  const css = readFileSync(join(cwd(), 'src/styles/desktop.css'), 'utf8');
  const linksRule = css.match(/#desktop-workbench #workbench-topnav-links\s*\{[^}]*\}/s)?.[0];
  expect(linksRule).toContain('justify-self: start;');
  expect(linksRule).toContain('max-width: 100%;');
  expect(css).toMatch(
    /#desktop-shell\[data-custom-chrome='true'\] \.topnav-actions > \*\s*\{[^}]*pointer-events:\s*auto;/s,
  );
  expect(css).not.toMatch(/\.topnav-actions\s*\{[^}]*pointer-events:\s*auto/s);
  expect(css).not.toMatch(/#desktop-drag-region\s*\{[^}]*margin-left:/s);
  const topnavRule = css.match(/#desktop-workbench #workbench-topnav\s*\{[^}]*\}/s)?.[0];
  expect(topnavRule).toContain('margin-block: 0;');
  expect(topnavRule).toContain('user-select: none;');
  const customTopnavRule = css.match(
    /#desktop-shell\[data-custom-chrome='true'\] #workbench-topnav\s*\{[^}]*\}/s,
  )?.[0];
  expect(customTopnavRule).toContain('padding-block: 0;');
  expect(customTopnavRule).toContain('pointer-events: none;');
  const popoverRule = css.match(/#desktop-status-popover\s*\{[^}]*\}/s)?.[0];
  expect(popoverRule).toContain('user-select: text;');
});

it('keeps balanced desktop frame spacing contracts', () => {
  fixture();
  const css = readFileSync(join(cwd(), 'src/styles/desktop.css'), 'utf8');
  const shellRule = css.match(/#desktop-workbench #workbench-shell-stack\s*\{[^}]*\}/s)?.[0];
  expect(shellRule).toContain('gap: var(--workbench-gap, var(--space-xs));');
  expect(shellRule).toContain('padding-inline: var(--workbench-padding, var(--space-sm));');
  expect(shellRule).toContain('padding-bottom: var(--workbench-padding, var(--space-sm));');
  const topnavRule = css.match(/#desktop-workbench #workbench-topnav\s*\{[^}]*\}/s)?.[0];
  expect(topnavRule).toContain(
    'width: calc(100% + 2 * var(--workbench-padding, var(--space-sm)));',
  );
  expect(topnavRule).toContain('max-width: none;');
  expect(topnavRule).toContain(
    'margin-inline: calc(-1 * var(--workbench-padding, var(--space-sm)));',
  );
  expect(css).not.toContain("[data-theme-pack='modern'] #desktop-workbench #workbench-topnav");
  expect(css).not.toMatch(
    /\[data-theme-pack='modern'\]\s+#desktop-workbench\s+#workbench-shell-stack:has/,
  );
  const compact = getRuleBody(css, '@media (max-width: 768px)');
  const compactShellRule = compact.match(
    /#desktop-workbench #workbench-shell-stack\s*\{[^}]*\}/s,
  )?.[0];
  expect(compactShellRule).toContain('padding-inline: var(--space-xs);');
  expect(compactShellRule).toContain('padding-bottom: var(--space-xs);');
  const compactChatShellRule = compact.match(
    /#desktop-workbench\s+#workbench-shell-stack:has\(> #desktop-content > #workbench-chat-route:not\(\[hidden\]\)\)\s*\{[^}]*\}/s,
  )?.[0];
  expect(compactChatShellRule).toContain('padding-inline: 0;');
  expect(compactChatShellRule).toContain('padding-bottom: 0;');
  const compactTopnavRule = compact.match(/#desktop-workbench #workbench-topnav\s*\{[^}]*\}/s)?.[0];
  expect(compactTopnavRule).toContain('width: calc(100% + 2 * var(--space-xs));');
  expect(compactTopnavRule).toContain('margin-inline: calc(-1 * var(--space-xs));');
  const compactChatTopnavRule = compact.match(
    /#desktop-workbench\s+#workbench-shell-stack:has\(> #desktop-content > #workbench-chat-route:not\(\[hidden\]\)\)\s*>\s*#workbench-topnav\s*\{[^}]*\}/s,
  )?.[0];
  expect(compactChatTopnavRule).toContain('width: 100%;');
  expect(compactChatTopnavRule).toContain('margin-inline: 0;');
});

it('keeps desktop chat transcript scrollbar and gutter contracts', () => {
  fixture();
  const css = readFileSync(join(cwd(), 'src/styles/desktop.css'), 'utf8');
  const macosRule = css.match(
    /#desktop-shell\[data-platform='macos'\] \.chat-message-region > \.chat-messages\s*\{[^}]*\}/s,
  )?.[0];
  expect(macosRule).toContain('scrollbar-width: none;');
  const macosWebkitRule = css.match(
    /#desktop-shell\[data-platform='macos'\] \.chat-message-region > \.chat-messages::-webkit-scrollbar\s*\{[^}]*\}/s,
  )?.[0];
  expect(macosWebkitRule).toContain('display: none;');
  const restingThumbRule = css.match(
    /#desktop-shell\[data-platform='windows'\] \.chat-message-region > \.chat-messages::-webkit-scrollbar-thumb,[^{]*\{[^}]*\}/s,
  )?.[0];
  expect(restingThumbRule).toContain('background: transparent;');
  const offsetRule = css.match(
    /#desktop-shell\[data-platform='windows'\] \.chat-message-region,\s*#desktop-shell\[data-platform='linux'\] \.chat-message-region\s*\{[^}]*\}/s,
  )?.[0];
  expect(offsetRule).toContain(
    '--chat-message-navigator-offset: calc(var(--space-sm) + var(--space-xs));',
  );
  const revealedThumbRule = css.match(
    /#desktop-shell\[data-platform='windows'\] \.chat-message-region:is\(:hover, :focus-within\) > \.chat-messages::-webkit-scrollbar-thumb,[^{]*\{[^}]*\}/s,
  )?.[0];
  expect(revealedThumbRule).toContain('background: var(--color-text-secondary);');
  const revealedColorRule = css.match(
    /#desktop-shell\[data-platform='windows'\] \.chat-message-region:is\(:hover, :focus-within\) > \.chat-messages,[^{]*\{[^}]*\}/s,
  )?.[0];
  expect(revealedColorRule).toContain('scrollbar-color: var(--color-text-secondary) transparent;');
  const touchBody = getRuleBody(css, '@media (hover: none), (pointer: coarse)');
  expect(touchBody).toContain('scrollbar-color: var(--color-text-secondary) transparent;');
  expect(touchBody).toContain('background: var(--color-text-secondary);');
  const contrastBody = getRuleBody(css, '@media (prefers-contrast: more), (forced-colors: active)');
  expect(contrastBody).toContain('scrollbar-width: thin;');
  expect(contrastBody).toContain('display: block;');
  expect(contrastBody).toContain('width: 8px;');
  expect(contrastBody).toContain('var(--color-text-primary)');
  expect(contrastBody).toContain(
    '#desktop-shell[data-platform] .chat-message-region:is(:hover, :focus-within) > .chat-messages {',
  );
  expect(contrastBody).toContain(
    '#desktop-shell[data-platform] .chat-message-region:is(:hover, :focus-within) > .chat-messages::-webkit-scrollbar-thumb {',
  );
  const forcedColorsBody = getRuleBody(
    css.slice(
      css.indexOf('@media (forced-colors: active) {', css.indexOf('prefers-contrast: more')),
    ),
    '@media (forced-colors: active)',
  );
  expect(forcedColorsBody).toMatch(
    /#desktop-workbench \.chat-message-navigator-tick:focus-visible\s*\{\s*outline-color: Highlight;\s*\}/,
  );
  const focusRule = css.match(
    /#desktop-workbench #chat-workbench-main > \.chat-messages:focus-visible\s*\{[^}]*\}/s,
  )?.[0];
  expect(focusRule).toContain('outline-offset: -2px;');
  const compact = getRuleBody(css, '@media (max-width: 768px)');
  expect(compact).toContain(
    'padding-inline: var(--space-sm) var(--chat-message-navigator-gutter, var(--space-sm));',
  );
});

it('keeps the native Windows frame when custom chrome activation fails', async () => {
  fixture();
  vi.stubGlobal('navigator', { ...navigator, userAgent: 'Windows NT 10.0' });
  native.mockImplementation((name) =>
    name === 'desktop_enable_window_chrome'
      ? Promise.reject(new Error('unavailable'))
      : new Promise(() => {}),
  );
  render(<DesktopApp />);
  await waitFor(() => expect(native).toHaveBeenCalledWith('desktop_enable_window_chrome'));
  expect(screen.queryByRole('button', { name: 'Minimize' })).toBeNull();
  expect(document.getElementById('desktop-shell')?.getAttribute('data-custom-chrome')).toBe(
    'false',
  );
});

it('switches the active view using the compact view selector', async () => {
  fixture();
  native.mockImplementation(async (name) => (name === 'desktop_status' ? status : undefined));
  render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  fireEvent.change(screen.getByLabelText('Current view'), { target: { value: 'settings' } });
  expect(document.getElementById('workbench-chat-route')?.hasAttribute('hidden')).toBe(true);
  expect(document.getElementById('workbench-settings-route')).toBeTruthy();
});

it('focuses the settings filter from the preferences shortcut', async () => {
  fixture();
  native.mockImplementation(async (name) => (name === 'desktop_status' ? status : undefined));
  render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  fireEvent.keyDown(document, { key: ',', metaKey: true });
  await waitFor(() =>
    expect(document.activeElement).toBe(screen.getByRole('textbox', { name: 'Filter settings' })),
  );
});

it('mounts only the active route model setup after visiting settings', async () => {
  fixture();
  native.mockImplementation(async (name) => (name === 'desktop_status' ? status : undefined));
  render(<DesktopApp />);
  await screen.findByRole('heading', { name: 'Connect a model' });
  expect(document.querySelectorAll('#desktop-connect-model')).toHaveLength(1);
  fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
  expect(document.querySelectorAll('#desktop-connect-model')).toHaveLength(1);
  fireEvent.click(screen.getByRole('button', { name: /AI models/i }));
  fireEvent.click(screen.getByRole('button', { name: 'Continue setup' }));
  expect(screen.getByRole('heading', { name: 'Connect a model' })).toBeTruthy();
});

it('serializes rapid zoom changes and persists the latest applied value', async () => {
  fixture();
  let finish!: () => void;
  const first = new Promise<void>((resolve) => {
    finish = resolve;
  });
  native.mockImplementation(async (name, args) => {
    if (name === 'desktop_status') return status;
    if (name === 'desktop_zoom' && (args as { scale: number }).scale === 1.1) return first;
  });
  render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  fireEvent.keyDown(document, { key: '+', metaKey: true });
  fireEvent.keyDown(document, { key: '+', metaKey: true });
  await waitFor(() => expect(native).toHaveBeenCalledWith('desktop_zoom', { scale: 1.1 }));
  expect(native).not.toHaveBeenCalledWith('desktop_zoom', { scale: 1.2 });
  await act(async () => finish());
  await waitFor(() => expect(native).toHaveBeenCalledWith('desktop_zoom', { scale: 1.2 }));
  await waitFor(() =>
    expect(localStorage.setItem).toHaveBeenLastCalledWith('desktop-zoom:owner', '120'),
  );
  expect(document.documentElement.style.getPropertyValue('--desktop-native-inset')).toBe(
    `${80 / 1.2}px`,
  );
});

it('restores the owner zoom and does not persist a failed change', async () => {
  fixture();
  vi.mocked(localStorage.getItem).mockImplementation((key) =>
    key === 'desktop-zoom:owner' ? '140' : null,
  );
  native.mockImplementation(async (name, args) => {
    if (name === 'desktop_status') return status;
    if (name === 'desktop_zoom' && (args as { scale: number }).scale === 1.5) throw Error('failed');
  });
  render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  await waitFor(() => expect(native).toHaveBeenCalledWith('desktop_zoom', { scale: 1.4 }));
  fireEvent.keyDown(document, { key: '+', metaKey: true });
  await screen.findByText('Zoom is unavailable.');
  expect(localStorage.setItem).not.toHaveBeenCalledWith('desktop-zoom:owner', '150');
  expect(document.documentElement.style.getPropertyValue('--desktop-native-inset')).toBe(
    `${80 / 1.4}px`,
  );
});

it('does not disable the native tray when startup is hidden', async () => {
  fixture('false');
  native.mockImplementation(async (name) => {
    if (name === 'desktop_status') return status;
    if (name === 'desktop_startup_status') return { at_login: true, hidden: true };
  });
  render(<DesktopApp />);
  fireEvent.click(await screen.findByRole('button', { name: 'Settings' }));
  fireEvent.click(screen.getByRole('button', { name: /startup/i }));
  const hidden = screen.getByLabelText('Start hidden in the tray') as HTMLInputElement;
  await waitFor(() => expect(hidden.checked).toBe(true));
  expect((screen.getByLabelText('Show tray icon') as HTMLInputElement).checked).toBe(true);
  expect(native).not.toHaveBeenCalledWith('desktop_tray', { enabled: false });
  expect(localStorage.setItem).toHaveBeenCalledWith('desktop-tray', 'true');
});

it('clears hidden startup before disabling the tray', async () => {
  fixture('true');
  native.mockImplementation(async (name, args) => {
    if (name === 'desktop_status') return status;
    if (name === 'desktop_startup_status') return { at_login: true, hidden: true };
    if (name === 'desktop_set_startup') return (args as { preferences: unknown }).preferences;
  });
  render(<DesktopApp />);
  fireEvent.click(await screen.findByRole('button', { name: 'Settings' }));
  fireEvent.click(screen.getByRole('button', { name: /startup/i }));
  const tray = screen.getByLabelText('Show tray icon') as HTMLInputElement;
  await waitFor(() => expect(tray.checked && !tray.disabled).toBe(true));
  fireEvent.click(tray);
  await waitFor(() => expect(tray.checked).toBe(false));
  const calls = native.mock.calls.map(([name]) => name);
  expect(calls.indexOf('desktop_set_startup')).toBeLessThan(calls.indexOf('desktop_tray'));
  expect(native).toHaveBeenCalledWith('desktop_set_startup', {
    preferences: { at_login: true, hidden: false },
  });
  expect(native).toHaveBeenCalledWith('desktop_tray', { enabled: false });
});

it('restores the next owner zoom after the previous owner request settles', async () => {
  fixture();
  vi.mocked(localStorage.getItem).mockImplementation((key) =>
    key === 'desktop-zoom:owner' ? '110' : key === 'desktop-zoom:other' ? '150' : null,
  );
  let finish!: () => void;
  const first = new Promise<void>((resolve) => {
    finish = resolve;
  });
  native.mockImplementation(async (name, args) => {
    if (name === 'desktop_status') return status;
    if (name === 'desktop_zoom' && (args as { scale: number }).scale === 1.1) return first;
  });
  const view = render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  await waitFor(() => expect(native).toHaveBeenCalledWith('desktop_zoom', { scale: 1.1 }));
  view.unmount();
  vi.mocked(api.getCurrentUser).mockResolvedValue({ id: 'other' } as Awaited<
    ReturnType<typeof api.getCurrentUser>
  >);
  render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  expect(native).not.toHaveBeenCalledWith('desktop_zoom', { scale: 1.5 });
  await act(async () => finish());
  await waitFor(() => expect(native).toHaveBeenCalledWith('desktop_zoom', { scale: 1.5 }));
  await waitFor(() =>
    expect(localStorage.setItem).toHaveBeenLastCalledWith('desktop-zoom:other', '150'),
  );
});

it('drains queued native menu actions on each wake without trusting the payload', async () => {
  fixture();
  let queued = ['settings'];
  native.mockImplementation(async (name) => {
    if (name === 'desktop_status') return status;
    if (name === 'desktop_take_menu_actions') return queued.splice(0);
    if (name === 'desktop_check_update') return null;
    return undefined;
  });
  render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  await waitFor(() =>
    expect(document.getElementById('workbench-settings-route')?.hasAttribute('hidden')).toBe(false),
  );
  const wake = vi.mocked(listen).mock.lastCall?.[1] as (event: unknown) => void;
  queued = ['check-updates', 'about'];
  await act(async () => wake({ payload: 'ignored' }));
  expect(document.getElementById('desktop-status-popover')?.hasAttribute('hidden')).toBe(false);
  await waitFor(() =>
    expect(native.mock.calls.some(([name]) => name === 'desktop_check_update')).toBe(true),
  );
  expect(native.mock.calls.filter(([name]) => name === 'desktop_take_menu_actions')).toHaveLength(
    2,
  );
});

it('offers an available update in the top bar and keeps its status in the popover', async () => {
  fixture();
  native.mockImplementation(async (name) => {
    if (name === 'desktop_status') return status;
    if (name === 'desktop_take_menu_actions') return ['check-updates'];
    if (name === 'desktop_check_update') return { version: '2.0.0', size: 2048 };
    return undefined;
  });
  render(<DesktopApp />);
  const updateChip = await screen.findByRole('button', { name: 'Update 2.0.0' });
  const popover = document.getElementById('desktop-status-popover') as HTMLElement;
  expect(popover.hidden).toBe(false);
  expect(screen.getByText(/Ragtime 2\.0\.0 is available/)).toBeTruthy();

  fireEvent.keyDown(document, { key: 'Escape' });
  expect(popover.hidden).toBe(true);
  vi.useFakeTimers();
  fireEvent.click(updateChip);
  fireEvent.pointerLeave(popover);
  act(() => vi.advanceTimersByTime(150));
  expect(popover.hidden).toBe(false);
});

function fixture(
  tray: string | null = null,
  capabilities: string[] = ['chat'],
  views = ['chat', 'settings'],
  provider: Record<string, unknown> = { configured: false },
  profileOverrides: Record<string, unknown> = {},
) {
  vi.stubGlobal('localStorage', {
    getItem: vi.fn((key: string) => (key === 'desktop-tray' ? tray : null)),
    setItem: vi.fn(),
    removeItem: vi.fn(),
    clear: vi.fn(),
  });
  vi.mocked(api.getCurrentUser).mockResolvedValue({ id: 'owner' } as Awaited<
    ReturnType<typeof api.getCurrentUser>
  >);
  vi.mocked(apiFetch).mockImplementation(async (path) =>
    Response.json(
      path === '/desktop/profile'
        ? {
            version: 1,
            platform: 'darwin',
            views,
            capabilities,
            providers: ['ollama'],
            toolModes: [],
            notices: [],
            defaults: { themePack: 'modern', webglBackground: false },
            ...profileOverrides,
          }
        : path === '/desktop/provider'
          ? provider
          : path === '/desktop/paired-servers'
            ? { servers: [] }
            : { configured: false },
    ),
  );
}

const pairedServer = {
  id: 'a1b2c3d4e5f60718',
  origin: 'https://ragtime.example.com',
  host: 'ragtime.example.com',
  state: 'online',
  account_label: 'alex@example.com',
  last_checked_at: '2026-12-31T16:55:00Z',
  available_count: 0,
  total_count: 0,
  groups: [],
  items: [],
};

it('summarizes a paired server in the status popover and shows its tools panel', async () => {
  fixture(null, ['chat'], ['chat', 'tools', 'settings']);
  const previous = vi.mocked(apiFetch).getMockImplementation()!;
  vi.mocked(apiFetch).mockImplementation(async (path, ...args) =>
    path === '/desktop/paired-servers'
      ? Response.json({ servers: [pairedServer] })
      : previous(path, ...args),
  );
  native.mockImplementation(async (name) => (name === 'desktop_status' ? status : undefined));
  render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  await waitFor(() =>
    expect(document.getElementById('desktop-status-server')?.textContent).toBe(
      'Server tools: Online',
    ),
  );
  expect(document.getElementById('desktop-status-chip')?.getAttribute('aria-label')).toBe(
    'No model',
  );
  fireEvent.click(screen.getByRole('button', { name: 'Tools' }));
  expect(
    document.querySelector('#workbench-tools-route [data-tools-panel="paired-server"]'),
  ).toBeTruthy();
});

it('lays a paired server hosted tool out as a list item in the tools grid', async () => {
  fixture(null, ['chat'], ['chat', 'tools', 'settings']);
  const previous = vi.mocked(apiFetch).getMockImplementation()!;
  const hostedTool = {
    kind: 'tool_config',
    item_id: 't1',
    slug: 'sales',
    name: 'Sales Warehouse',
    tool_type: 'postgres',
    description: '',
    group_id: null,
    group_name: null,
    effective_allow_write: false,
    available: true,
    unavailable_code: null,
    skill_count: 0,
  };
  vi.mocked(apiFetch).mockImplementation(async (path, ...args) =>
    path === '/desktop/paired-servers'
      ? Response.json({
          servers: [{ ...pairedServer, available_count: 1, total_count: 1, items: [hostedTool] }],
        })
      : previous(path, ...args),
  );
  native.mockImplementation(async (name) => (name === 'desktop_status' ? status : undefined));
  render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  await waitFor(() =>
    expect(document.getElementById('desktop-status-server')?.textContent).toBe(
      'Server tools: Online',
    ),
  );
  fireEvent.click(screen.getByRole('button', { name: 'Tools' }));
  expect(
    document.querySelector(
      '#workbench-tools-route [data-tools-panel="paired-server"] .tools-grid [role="listitem"] #desktop-hosted-tool-a1b2c3d4e5f60718-t1',
    ),
  ).toBeTruthy();
});

it('omits the paired server status and opens pairing from the MCP help when none is paired', async () => {
  fixture(null, ['chat', 'mcp'], ['chat', 'tools', 'settings']);
  native.mockImplementation(async (name) => (name === 'desktop_status' ? status : undefined));
  render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  expect(document.getElementById('desktop-status-server')).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Tools' }));
  expect(
    document.querySelector('#workbench-tools-route [data-tools-panel="paired-server"]'),
  ).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'pair it in Settings' }));
  await waitFor(() =>
    expect(
      screen.getByRole('button', { name: /Ragtime servers/ }).getAttribute('aria-expanded'),
    ).toBe('true'),
  );
});

it('shows desktop tools and opens MCP settings from its companion panel', async () => {
  fixture(null, ['chat', 'mcp'], ['chat', 'tools', 'settings']);
  native.mockImplementation(async (name) => (name === 'desktop_status' ? status : undefined));
  render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  fireEvent.click(screen.getByRole('button', { name: 'Tools' }));
  expect(document.querySelector('#workbench-tools-route #tools-connections')).toBeTruthy();
  expect(toolsPanelProps).toHaveBeenLastCalledWith(
    expect.objectContaining({
      capabilities: expect.objectContaining({
        allowUserAccessControl: false,
        liveHealthStream: false,
      }),
    }),
  );
  expect(document.getElementById('desktop-connections')).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Manage MCP servers' }));
  await waitFor(() => expect(document.getElementById('desktop-mcp-test')).toBeTruthy());
});

it('omits the MCP companion panel when the MCP capability is not granted', async () => {
  fixture(null, ['chat'], ['chat', 'tools', 'settings']);
  native.mockImplementation(async (name) => (name === 'desktop_status' ? status : undefined));
  render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  fireEvent.click(screen.getByRole('button', { name: 'Tools' }));
  expect(document.querySelector('#workbench-tools-route #tools-connections')).toBeTruthy();
  expect(document.getElementById('desktop-tools-mcp')).toBeNull();
});

it('renders SolidWorks engineering tools on Windows when SolidWorks is a tool mode', async () => {
  fixture(null, ['chat'], ['chat', 'tools', 'settings'], undefined, {
    platform: 'win32',
    toolModes: ['solidworks'],
  });
  native.mockImplementation(async (name) => (name === 'desktop_status' ? status : undefined));
  render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  fireEvent.click(screen.getByRole('button', { name: 'Tools' }));
  await waitFor(() =>
    expect(document.querySelector('#workbench-tools-route #desktop-engineering-test')).toBeTruthy(),
  );
  expect(engineeringRenders).toHaveBeenCalled();
});

it('announces tool changes from the tools panel to the chat composer', async () => {
  fixture(null, ['chat'], ['chat', 'tools', 'settings']);
  native.mockImplementation(async (name) => (name === 'desktop_status' ? status : undefined));
  render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  fireEvent.click(screen.getByRole('button', { name: 'Tools' }));
  const onChanged = vi.fn();
  window.addEventListener('ragtime-desktop-tools-changed', onChanged);
  const { onToolsChanged } = toolsPanelProps.mock.lastCall?.[0] as { onToolsChanged: () => void };
  act(() => onToolsChanged());
  window.removeEventListener('ragtime-desktop-tools-changed', onChanged);
  expect(onChanged).toHaveBeenCalledTimes(1);
});

/** Runs queued animation frames, including frames that a frame queues, until none remain. */
async function flushFrames(frames: FrameRequestCallback[]) {
  for (let pass = 0; pass < 4 && frames.length > 0; pass += 1) {
    const pending = frames.splice(0);
    await act(async () => {
      pending.forEach((frame) => frame(0));
    });
  }
}

it.each([
  { action: 'Manage', state: 'online', target: 'desktop-paired-server-refresh' },
  { action: 'Sign in again', state: 'auth_expired', target: 'desktop-paired-server-reauth' },
])(
  'focuses the server control, not the Settings header, after $action from Tools',
  async ({ action, state, target }) => {
    fixture(null, ['chat'], ['chat', 'tools', 'settings']);
    const previous = vi.mocked(apiFetch).getMockImplementation()!;
    vi.mocked(apiFetch).mockImplementation(async (path, ...args) =>
      path === '/desktop/paired-servers'
        ? Response.json({ servers: [{ ...pairedServer, state }] })
        : previous(path, ...args),
    );
    native.mockImplementation(async (name) => (name === 'desktop_status' ? status : undefined));
    const frames: FrameRequestCallback[] = [];
    vi.stubGlobal('requestAnimationFrame', (fn: FrameRequestCallback) => frames.push(fn));
    render(<DesktopApp />);
    await screen.findByLabelText('Draft');
    fireEvent.click(screen.getByRole('button', { name: 'Tools' }));
    fireEvent.click(await screen.findByRole('button', { name: action }));
    await waitFor(() => expect(document.getElementById(target)).not.toBeNull());

    await flushFrames(frames);

    expect(document.activeElement).toBe(document.getElementById(target));
  },
);

it('nests the version inside the brand so the topnav keeps its layout', async () => {
  fixture();
  native.mockImplementation(async (name) => (name === 'desktop_status' ? status : undefined));
  render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  expect(document.querySelector('#workbench-topnav > .topnav-version')).toBeNull();
  expect(
    document.querySelector('#workbench-topnav .topnav-brand .topnav-version')?.textContent,
  ).toBe('1.0.0');
});

it('focuses the settings filter on the first preferences shortcut without a frame delay', async () => {
  fixture();
  native.mockImplementation(async (name) => (name === 'desktop_status' ? status : undefined));
  render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  expect(document.getElementById('workbench-settings-route')).toBeNull();
  fireEvent.keyDown(document, { key: ',', metaKey: true });
  expect(document.activeElement).toBe(screen.getByRole('textbox', { name: 'Filter settings' }));
});

it('prefills the restored provider destination while keeping no model active', async () => {
  fixture(null, ['chat'], ['chat', 'settings'], {
    configured: false,
    provider: 'openrouter',
    model: 'm1',
    has_key: false,
  });
  native.mockImplementation(async (name) => (name === 'desktop_status' ? status : undefined));
  aiModelsCalls.length = 0;
  render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
  await waitFor(() => expect(aiModelsCalls.length).toBeGreaterThan(0));
  expect(aiModelsCalls[aiModelsCalls.length - 1]?.initial).toMatchObject({
    provider: 'openrouter',
    model: 'm1',
  });
  expect(document.getElementById('desktop-status-chip')?.getAttribute('aria-label')).toBe(
    'No model',
  );
});

it('re-reads the saved provider when the AI model selection changes', async () => {
  const provider: Record<string, unknown> = {
    configured: true,
    provider: 'openrouter',
    model: 'm1',
    has_key: true,
  };
  fixture(null, ['chat'], ['chat', 'settings'], provider);
  native.mockImplementation(async (name) => (name === 'desktop_status' ? status : undefined));
  render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  await waitFor(() =>
    expect(document.getElementById('desktop-status-chip')?.getAttribute('aria-label')).toBe(
      'Ready',
    ),
  );
  expect(document.getElementById('desktop-status-chip')?.getAttribute('data-tone')).toBe('success');
  Object.assign(provider, { configured: false, provider: null, model: null, has_key: false });
  fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
  fireEvent.click(screen.getByText('Selection changed'));
  await waitFor(() =>
    expect(document.getElementById('desktop-status-chip')?.getAttribute('aria-label')).toBe(
      'No model',
    ),
  );
  expect(document.getElementById('desktop-status-chip')?.getAttribute('data-tone')).toBe('warning');
  expect(
    vi.mocked(apiFetch).mock.calls.filter(([path]) => path === '/desktop/provider').length,
  ).toBeGreaterThanOrEqual(2);
});

async function renderStatus() {
  fixture();
  native.mockImplementation(async (name) => (name === 'desktop_status' ? status : undefined));
  render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  return {
    chip: screen.getByRole('button', { name: 'No model' }),
    popover: document.getElementById('desktop-status-popover') as HTMLElement,
  };
}

function enablePointerEvents() {
  vi.stubGlobal(
    'PointerEvent',
    class extends MouseEvent {
      pointerType: string;
      constructor(type: string, init: PointerEventInit) {
        super(type, init);
        this.pointerType = init.pointerType ?? '';
      }
    },
  );
}

it('shows warning and error tones for model and provider states', async () => {
  const { chip } = await renderStatus();
  expect(chip.getAttribute('data-tone')).toBe('warning');
  fireEvent.click(screen.getByText('Offline'));
  expect(chip.getAttribute('aria-label')).toBe('Offline');
  expect(chip.getAttribute('data-tone')).toBe('error');
  fireEvent.click(screen.getByText('Report Claude unavailable'));
  expect(chip.getAttribute('aria-label')).toBe('Check model');
  expect(chip.getAttribute('data-tone')).toBe('error');
});

it('opens after the hover delay and closes after leaving the popover', async () => {
  const { chip, popover } = await renderStatus();
  enablePointerEvents();
  vi.useFakeTimers();
  fireEvent.pointerEnter(chip, { pointerType: 'mouse' });
  act(() => vi.advanceTimersByTime(149));
  expect(popover.hidden).toBe(true);
  act(() => vi.advanceTimersByTime(1));
  expect(popover.hidden).toBe(false);
  fireEvent.pointerLeave(chip, { pointerType: 'mouse' });
  fireEvent.pointerEnter(popover, { pointerType: 'mouse' });
  act(() => vi.advanceTimersByTime(150));
  expect(popover.hidden).toBe(false);
  fireEvent.pointerLeave(popover, { pointerType: 'mouse' });
  act(() => vi.advanceTimersByTime(150));
  expect(popover.hidden).toBe(true);
});

it('ignores touch hover and pins on click', async () => {
  const { chip, popover } = await renderStatus();
  enablePointerEvents();
  vi.useFakeTimers();
  fireEvent.pointerEnter(chip, { pointerType: 'touch' });
  act(() => vi.advanceTimersByTime(150));
  expect(popover.hidden).toBe(true);
  fireEvent.click(chip);
  fireEvent.pointerLeave(chip, { pointerType: 'touch' });
  act(() => vi.advanceTimersByTime(150));
  expect(popover.hidden).toBe(false);
});

it('pins a hover-opened status and cancels pending hover on two clicks', async () => {
  const { chip, popover } = await renderStatus();
  enablePointerEvents();
  vi.useFakeTimers();
  fireEvent.pointerEnter(chip, { pointerType: 'mouse' });
  act(() => vi.advanceTimersByTime(150));
  fireEvent.click(chip);
  fireEvent.pointerLeave(chip, { pointerType: 'mouse' });
  act(() => vi.advanceTimersByTime(150));
  expect(popover.hidden).toBe(false);
  fireEvent.click(chip);
  fireEvent.pointerEnter(chip, { pointerType: 'mouse' });
  fireEvent.click(chip);
  fireEvent.click(chip);
  act(() => vi.advanceTimersByTime(150));
  expect(popover.hidden).toBe(true);
});

it.each(['pointer', 'focus'])('pins the popover on %s interaction', async (interaction) => {
  const { chip, popover } = await renderStatus();
  enablePointerEvents();
  vi.useFakeTimers();
  fireEvent.pointerEnter(chip, { pointerType: 'pen' });
  act(() => vi.advanceTimersByTime(150));
  if (interaction === 'pointer') fireEvent.pointerDown(popover, { pointerType: 'pen' });
  else fireEvent.focus(popover);
  fireEvent.pointerLeave(popover, { pointerType: 'pen' });
  act(() => vi.advanceTimersByTime(150));
  expect(popover.hidden).toBe(false);
});

it('keeps composer focus on Escape from a hover-opened popover', async () => {
  const { chip, popover } = await renderStatus();
  enablePointerEvents();
  const draft = screen.getByLabelText('Draft');
  draft.focus();
  vi.useFakeTimers();
  fireEvent.pointerEnter(chip, { pointerType: 'mouse' });
  act(() => vi.advanceTimersByTime(150));
  fireEvent.keyDown(document, { key: 'Escape' });
  expect(popover.hidden).toBe(true);
  expect(document.activeElement).toBe(draft);
});

it('shows the current state in the status line', async () => {
  const { chip } = await renderStatus();
  fireEvent.click(chip);
  expect(document.getElementById('desktop-status-state')?.textContent).toBe('Status: No model');
  fireEvent.click(
    within(document.getElementById('workbench-topnav-links')!).getByRole('button', {
      name: 'Settings',
    }),
  );
  fireEvent.click(screen.getByText('Connect saved model'));
  expect(chip.getAttribute('aria-label')).toBe('Ready');
  expect(chip.getAttribute('data-tone')).toBe('success');
  fireEvent.click(chip);
  expect(document.getElementById('desktop-status-state')?.textContent).toBe('Local service ready.');
});

it('keeps focus in the status popover when a native update check disables its button', async () => {
  fixture();
  const queued = ['check-updates'];
  native.mockImplementation(async (name) => {
    if (name === 'desktop_status') return status;
    if (name === 'desktop_take_menu_actions') return queued.splice(0);
    if (name === 'desktop_check_update') return new Promise(() => {});
    return undefined;
  });
  render(<DesktopApp />);
  await waitFor(() =>
    expect(native.mock.calls.some(([name]) => name === 'desktop_check_update')).toBe(true),
  );
  await waitFor(() =>
    expect(document.activeElement).toBe(document.getElementById('desktop-status-popover')),
  );
});

it('moves focus into the status popover after Escape and a native check-updates request', async () => {
  fixture();
  let queued: string[] = [];
  native.mockImplementation(async (name) => {
    if (name === 'desktop_status') return status;
    if (name === 'desktop_take_menu_actions') return queued.splice(0);
    if (name === 'desktop_check_update') return new Promise(() => {});
    return undefined;
  });
  render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  const chip = document.getElementById('desktop-status-chip') as HTMLButtonElement;
  fireEvent.click(chip);
  expect(document.getElementById('desktop-status-popover')?.hasAttribute('hidden')).toBe(false);
  chip.focus();
  fireEvent.keyDown(document, { key: 'Escape' });
  expect(document.getElementById('desktop-status-popover')?.hasAttribute('hidden')).toBe(true);
  expect(document.activeElement).toBe(chip);
  queued = ['check-updates'];
  const wake = vi.mocked(listen).mock.lastCall?.[1] as (event: unknown) => void;
  await act(async () => wake({ payload: 'ignored' }));
  await waitFor(() =>
    expect(document.activeElement).toBe(document.getElementById('desktop-status-popover')),
  );
  expect(document.getElementById('desktop-status-popover')?.hasAttribute('hidden')).toBe(false);
});

it('ignores an older selection read that finishes after a newer save', async () => {
  fixture(null, ['chat'], ['chat', 'settings']);
  native.mockImplementation(async (name) => (name === 'desktop_status' ? status : undefined));
  const previous = vi.mocked(apiFetch).getMockImplementation()!;
  let holdSelection = false;
  let releaseStale: ((response: Response) => void) | undefined;
  vi.mocked(apiFetch).mockImplementation(async (path, ...args) =>
    path === '/desktop/provider' && holdSelection
      ? new Promise<Response>((resolve) => {
          releaseStale = resolve;
        })
      : previous(path, ...args),
  );
  render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
  holdSelection = true;
  fireEvent.click(screen.getByText('Selection changed'));
  await waitFor(() => expect(releaseStale).toBeTypeOf('function'));
  fireEvent.click(screen.getByText('Connect saved model'));
  expect(document.getElementById('desktop-status-chip')?.getAttribute('aria-label')).toBe('Ready');
  await act(async () => {
    releaseStale?.(
      Response.json({ configured: false, provider: null, model: null, has_key: false }),
    );
  });
  expect(document.getElementById('desktop-status-chip')?.getAttribute('aria-label')).toBe('Ready');
});

afterEach(() => {
  cleanup();
  mockAvailableReadiness.current = undefined;
  localStorage.clear();
  vi.restoreAllMocks();
  vi.resetAllMocks();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

it('keeps an accessible pending status and resumes monitoring after a slow activation', async () => {
  fixture();
  vi.useFakeTimers();
  let finish!: () => void;
  const confirmation = new Promise<void>((resolve) => {
    finish = resolve;
  });
  let checks = 0;
  native.mockImplementation(async (name) => {
    if (name === 'desktop_status') {
      checks += 1;
      return { ...status, activity: { ...grant, pending: checks <= 2 } };
    }
    if (name === 'desktop_ui_ready') return confirmation;
  });
  await act(async () => {
    render(<DesktopApp />);
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(5000);
  });
  expect(
    screen.getAllByRole('status').some((element) => !element.closest('#desktop-workbench')),
  ).toBe(true);
  await act(async () => {
    finish();
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(4500);
  });
  expect(checks).toBeGreaterThan(2);
});

it('waits for a mounted workbench and a paint before acknowledging that exact launch', async () => {
  fixture();
  const frames: FrameRequestCallback[] = [];
  vi.stubGlobal('requestAnimationFrame', (fn: FrameRequestCallback) => frames.push(fn));
  native.mockImplementation(async (name) =>
    name === 'desktop_status' ? { ...status, activity: grant } : undefined,
  );
  render(<DesktopApp />);
  await screen.findByLabelText('Draft');
  expect(native).not.toHaveBeenCalledWith('desktop_ui_ready', expect.anything());
  await act(async () => {
    frames.shift()?.(0);
  });
  expect(native).not.toHaveBeenCalledWith('desktop_ui_ready', expect.anything());
  await act(async () => {
    frames.shift()?.(16);
  });
  expect(native).toHaveBeenCalledWith('desktop_ui_ready', { launchId: 'candidate' });
});

it.each(['original', 'replacement'])(
  'recovers after a reversible close into %s exactly once',
  async (next) => {
    fixture(null, ['chat'], ['chat', 'settings'], configuredProvider);
    vi.useFakeTimers();
    const running = (id: string) => ({
      ...status,
      activity: { ...grant, launch_id: id, mode: 'ordinary', pending: false },
    });
    let reply: unknown = running('original');
    native.mockImplementation(async () => reply);
    await act(async () => {
      render(<DesktopApp />);
    });
    expect(api.getCurrentUser).toHaveBeenCalledTimes(1);
    const draft = screen.getByLabelText('Draft') as HTMLInputElement;
    fireEvent.change(draft, { target: { value: 'Keep this unsent' } });
    reply = { state: 'closing' };
    await act(async () => {
      await vi.advanceTimersByTimeAsync(4000);
    });
    expect(screen.queryByRole('textbox', { name: 'Draft' })).toBeNull();
    reply = running(next);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(10000);
    });
    expect(screen.getByRole('textbox', { name: 'Draft' })).toBe(draft);
    expect(draft.value).toBe('Keep this unsent');
    expect(api.getCurrentUser).toHaveBeenCalledTimes(2);
    expect(
      native.mock.calls.every(([command]) =>
        [
          'desktop_status',
          'desktop_take_menu_actions',
          'desktop_startup_status',
          'desktop_zoom',
        ].includes(command as string),
      ),
    ).toBe(true);
  },
);

it('keeps an unsaved draft through closing, failed restart and explicit retry', async () => {
  fixture(null, ['chat'], ['chat', 'settings'], configuredProvider);
  vi.useFakeTimers();
  let reply: unknown = status;
  native.mockImplementation(async (command) => (command === 'desktop_status' ? reply : undefined));
  await act(async () => {
    render(<DesktopApp />);
  });
  const draft = screen.getByLabelText('Draft') as HTMLInputElement;
  fireEvent.change(draft, { target: { value: 'Unsent and not persisted' } });
  reply = { state: 'closing' };
  await act(async () => {
    await vi.advanceTimersByTimeAsync(4000);
  });
  reply = { state: 'error', error: 'Could not reopen' };
  await act(async () => {
    await vi.advanceTimersByTimeAsync(1100);
  });
  const retry = screen.getByRole('button', { name: 'Try again' });
  expect(document.activeElement).toBe(retry);
  expect(screen.queryByRole('textbox')).toBeNull();
  reply = status;
  await act(async () => {
    fireEvent.click(retry);
  });
  expect(screen.getByRole('textbox')).toBe(draft);
  expect(draft.value).toBe('Unsent and not persisted');
  expect(native.mock.calls.filter(([command]) => command === 'desktop_retry')).toHaveLength(1);
});

it('withdraws chat drawer capability while the workbench settles and restores it after', async () => {
  fixture(null, ['chat'], ['chat', 'settings'], configuredProvider);
  vi.useFakeTimers();
  let reply: unknown = status;
  native.mockImplementation(async (command) => (command === 'desktop_status' ? reply : undefined));
  await act(async () => {
    render(<DesktopApp />);
  });
  const panel = document.getElementById('chat-workbench-panel') as HTMLElement;
  expect(panel.dataset.routeActive).toBe('true');
  const draft = screen.getByLabelText('Draft') as HTMLInputElement;
  fireEvent.change(draft, { target: { value: 'Still unsent while settling' } });
  reply = { state: 'settling', step: 'service' };
  await act(async () => {
    await vi.advanceTimersByTimeAsync(4000);
  });
  expect(document.getElementById('desktop-workbench')?.style.display).toBe('none');
  expect(panel.dataset.routeActive).toBe('false');
  expect(draft.value).toBe('Still unsent while settling');
  reply = status;
  await act(async () => {
    await vi.advanceTimersByTimeAsync(4000);
  });
  expect(panel.dataset.routeActive).toBe('true');
  expect(screen.getByLabelText('Draft')).toBe(draft);
  expect(draft.value).toBe('Still unsent while settling');
});

it('detects a replacement that completed between polls and discards the prior owner', async () => {
  fixture();
  vi.useFakeTimers();
  let id = 'first';
  native.mockImplementation(async () => ({
    ...status,
    activity: { ...grant, launch_id: id, pending: false },
  }));
  await act(async () => {
    render(<DesktopApp />);
  });
  const old = screen.getByLabelText('Draft');
  id = 'next';
  vi.mocked(api.getCurrentUser).mockResolvedValue({ id: 'replacement-owner' } as Awaited<
    ReturnType<typeof api.getCurrentUser>
  >);
  await act(async () => {
    await vi.advanceTimersByTimeAsync(8500);
  });
  expect(api.getCurrentUser).toHaveBeenCalledTimes(2);
  expect(screen.getByLabelText('Draft')).not.toBe(old);
});

it('discards replies to an obsolete bootstrap before mounting a new owner', async () => {
  fixture();
  vi.useFakeTimers();
  let id = 'prior';
  let finish!: (owner: Awaited<ReturnType<typeof api.getCurrentUser>>) => void;
  vi.mocked(api.getCurrentUser).mockImplementationOnce(
    () =>
      new Promise((resolve) => {
        finish = resolve;
      }),
  );
  native.mockImplementation(async () => ({
    ...status,
    activity: { ...grant, pending: false, launch_id: id },
  }));
  await act(async () => {
    render(<DesktopApp />);
  });
  id = 'next';
  await act(async () => {
    finish({ id: 'obsolete' } as Awaited<ReturnType<typeof api.getCurrentUser>>);
  });
  expect(screen.queryByLabelText('Draft')).toBeNull();
  await act(async () => {
    await vi.advanceTimersByTimeAsync(5000);
  });
  expect(api.getCurrentUser).toHaveBeenCalledTimes(2);
  expect(screen.getByLabelText('Draft')).toBeTruthy();
});

it('allows a bounded status recheck while the copy is still owned, then a controlled retry', async () => {
  fixture();
  let reply: unknown = { state: 'settling' };
  native.mockImplementation(async (cmd) => (cmd === 'desktop_status' ? reply : undefined));
  render(<DesktopApp />);
  const recheck = await screen.findByRole('button', { name: 'Recheck status' });
  fireEvent.click(recheck);
  await waitFor(() => expect(native).toHaveBeenCalledTimes(2));
  expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull();
  reply = { state: 'copy-stopped', error: 'Upgrade preparation stopped.' };
  fireEvent.click(recheck);
  const retry = await screen.findByRole('button', { name: 'Try again' });
  reply = status;
  fireEvent.click(retry);
  await screen.findByLabelText('Draft');
  expect(native.mock.calls.filter(([cmd]) => cmd === 'desktop_retry')).toHaveLength(1);
  expect(native.mock.calls.some(([cmd]) => cmd === 'desktop_install_update')).toBe(false);
});

it('does not acknowledge a failed bootstrap and offers recovery for the failed candidate', async () => {
  fixture();
  vi.mocked(apiFetch).mockRejectedValue(new Error('unavailable'));
  native.mockImplementation(async (name) =>
    name === 'desktop_status' ? { ...status, activity: grant } : undefined,
  );
  render(<DesktopApp />);
  await screen.findByRole('button', { name: 'Try again' });
  expect(native).not.toHaveBeenCalledWith('desktop_ui_ready', expect.anything());
  expect(native).toHaveBeenCalledWith('desktop_start_failed', { launchId: 'candidate' });
});

it('never claims a successful restore for an interrupted transfer requiring restart', async () => {
  fixture();
  native.mockResolvedValue({ ...status, activity: { ...grant, restart: true } });
  render(<DesktopApp />);
  await screen.findByRole('button', { name: 'Restart Ragtime' });
  expect(screen.queryByText(/backup restored/i)).toBeNull();
});

it('targets the verified ordinary live service for recovery and a manual restart', async () => {
  fixture();
  vi.mocked(api.getCurrentUser).mockRejectedValueOnce(new Error('bootstrap unavailable'));
  let launch = 'live';
  native.mockImplementation(async (command) => {
    if (command === 'desktop_status')
      return { ...status, activity: { ...status.activity, launch_id: launch } };
    if (command === 'desktop_switch_profile') return false;
    if (command === 'desktop_retry') launch = 'replacement';
  });
  render(<DesktopApp />);
  const retry = await screen.findByRole('button', { name: 'Try again' });
  fireEvent.click(screen.getByText(/Profile recovery/i));
  fireEvent.click(screen.getByRole('button', { name: 'Create empty profile' }));
  await waitFor(() =>
    expect(native).toHaveBeenCalledWith('desktop_switch_profile', {
      action: 'empty',
      launchId: 'live',
    }),
  );
  fireEvent.click(retry);
  await screen.findByLabelText('Draft');
  expect(native).toHaveBeenCalledWith('desktop_retry', { launchId: 'live' });
  expect(api.getCurrentUser).toHaveBeenCalledTimes(2);
});

it('retires the failed activation before shutdown even when focus arrives during failure', async () => {
  fixture();
  vi.useFakeTimers();
  let reply: unknown = { ...status, activity: grant };
  let finish!: () => void;
  native.mockImplementation(async (command) => {
    if (command === 'desktop_status') return reply;
    if (command === 'desktop_ui_ready') throw new Error('rejected');
    if (command === 'desktop_start_failed') {
      reply = { state: 'error' };
      return new Promise<void>((resolve) => {
        finish = resolve;
      });
    }
  });
  await act(async () => {
    render(<DesktopApp />);
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(100);
  });
  await act(async () => {
    window.dispatchEvent(new Event('focus'));
    await vi.advanceTimersByTimeAsync(9000);
  });
  await act(async () => {
    finish();
  });
  await act(async () => {
    window.dispatchEvent(new Event('focus'));
    await vi.advanceTimersByTimeAsync(5000);
  });
  expect(native.mock.calls.filter(([name]) => name === 'desktop_retry')).toHaveLength(0);
  reply = status;
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
  });
  expect(screen.getByLabelText('Draft')).toBeTruthy();
  expect(native.mock.calls.filter(([name]) => name === 'desktop_retry')).toHaveLength(1);
});

it.each(['same', 'reaped', 'replacement', 'settling', 'unavailable'])(
  'reconciles a rejected live profile switch: %s',
  async (outcome) => {
    fixture(null, ['chat'], ['chat', 'settings'], configuredProvider);
    vi.useFakeTimers();
    vi.mocked(api.getCurrentUser).mockRejectedValueOnce(new Error('bootstrap failed'));
    const replacement = { ...status, activity: { ...status.activity, launch_id: 'replacement' } };
    let reply: unknown = status;
    let rechecking = false;
    let checks = 0;
    native.mockImplementation(async (command) => {
      if (command === 'desktop_status') {
        if (rechecking && ++checks === 1 && outcome === 'unavailable')
          throw new Error('transition');
        return reply;
      }
      if (command === 'desktop_switch_profile') {
        rechecking = true;
        if (outcome === 'reaped')
          reply = {
            state: 'error',
            failed_launch_id: null,
            previous: '0.1.0',
            error: 'Upgrade stopped',
          };
        if (outcome === 'replacement' || outcome === 'unavailable') reply = replacement;
        if (outcome === 'settling') reply = { state: 'settling', step: 'service' };
        throw new Error('selection failed');
      }
      if (command === 'desktop_retry') reply = replacement;
    });
    await act(async () => {
      render(<DesktopApp />);
    });
    fireEvent.click(screen.getByText(/profile recovery/i));
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Create empty profile' }));
    });
    expect(checks).toBeGreaterThan(0);
    if (outcome === 'settling') {
      expect(screen.getByRole('button', { name: 'Recheck status' })).toBeTruthy();
      reply = replacement;
    }
    await act(async () => {
      await vi.advanceTimersByTimeAsync(9200);
    });
    expect(native.mock.calls.filter(([cmd]) => cmd === 'desktop_switch_profile')).toHaveLength(1);
    expect(native.mock.calls.some(([cmd]) => cmd === 'desktop_retry')).toBe(false);
    if (outcome === 'same' || outcome === 'reaped') {
      if (outcome === 'reaped')
        expect(screen.getByRole('button', { name: /previous version.*0.1.0/i })).toBeTruthy();
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
      });
      expect(native.mock.calls.filter(([cmd]) => cmd === 'desktop_retry')).toEqual(
        outcome === 'same' ? [['desktop_retry', { launchId: 'candidate' }]] : [['desktop_retry']],
      );
    }
    expect(screen.getByRole('textbox', { name: 'Draft' })).toBeTruthy();
    expect(api.getCurrentUser).toHaveBeenCalledTimes(2);
  },
);

it('ignores a failed-switch status that completes after a newer explicit retry', async () => {
  fixture(null, ['chat'], ['chat', 'settings'], configuredProvider);
  vi.mocked(api.getCurrentUser).mockRejectedValueOnce(new Error('bootstrap failed'));
  let inFlight = false;
  let finish!: (next: unknown) => void;
  native.mockImplementation(async (command) => {
    if (command === 'desktop_switch_profile') {
      inFlight = true;
      throw new Error('rejected');
    }
    if (command === 'desktop_retry') inFlight = false;
    if (command === 'desktop_status' && inFlight)
      return new Promise((resolve) => {
        finish = resolve;
      });
    return status;
  });
  render(<DesktopApp />);
  const retry = await screen.findByRole('button', { name: 'Try again' });
  fireEvent.click(screen.getByText(/profile recovery/i));
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Create empty profile' }));
  });
  expect(finish).toBeTypeOf('function');
  await act(async () => {
    fireEvent.click(retry);
  });
  const draft = screen.getByRole('textbox', { name: 'Draft' });
  await act(async () => {
    finish({ state: 'error', error: 'stale' });
  });
  expect(screen.getByRole('textbox', { name: 'Draft' })).toBe(draft);
  expect(screen.queryByRole('alert')).toBeNull();
  expect(api.getCurrentUser).toHaveBeenCalledTimes(2);
});

it.each([
  ['busy', 1],
  ['service', 0],
  ['copy', 0],
] as const)(
  'waits out %s contention without spending a different operation’s retry',
  async (step, expected) => {
    fixture(null, ['chat'], ['chat', 'settings'], configuredProvider);
    vi.useFakeTimers();
    let reply: unknown = status;
    native.mockImplementation(async (command) => {
      if (command === 'desktop_status') return reply;
      if (command === 'desktop_retry')
        reply = { ...status, activity: { ...status.activity, launch_id: 'new' } };
    });
    await act(async () => {
      render(<DesktopApp />);
    });
    reply = { state: 'settling', step };
    await act(async () => {
      await vi.advanceTimersByTimeAsync(8000);
    });
    expect(native.mock.calls.some(([name]) => name === 'desktop_retry')).toBe(false);
    reply = { state: 'error' };
    await act(async () => {
      await vi.advanceTimersByTimeAsync(9500);
    });
    expect(native.mock.calls.filter(([name]) => name === 'desktop_retry')).toHaveLength(expected);
    if (expected) expect(screen.getByRole('textbox')).toBeTruthy();
    else expect(screen.getByRole('button', { name: 'Try again' })).toBeTruthy();
  },
);

it.each([
  ['anthropic', 'Reject key', /Anthropic.*API key/, '#desktop-settings-provider-key'],
  ['openai_compatible', 'Offline', /server/i, '#desktop-settings-provider-url'],
  ['anthropic', 'Throttle', /Anthropic.*minute/, '[data-desktop-provider="anthropic"]'],
  [
    'openai_compatible',
    'Throttle',
    /^Your server.*minute/,
    '[data-desktop-provider="openai_compatible"]',
  ],
  [
    'openai_compatible',
    'Out of credit',
    /Add credit with that service/,
    '[data-desktop-provider="openai_compatible"]',
  ],
] as const)(
  'routes %s failure %s to the right action and Settings field',
  async (provider, action, message, target) => {
    fixture();
    native.mockResolvedValue(status);
    const previous = vi.mocked(apiFetch).getMockImplementation()!;
    vi.mocked(apiFetch).mockImplementation(async (path, ...args) =>
      path === '/desktop/provider'
        ? Response.json({
            configured: true,
            provider,
            model: 'claude',
            base_url: provider === 'anthropic' ? null : 'https://example.org/v1',
            has_key: true,
          })
        : path === '/desktop/provider/catalog'
          ? Response.json({
              models: [],
              allowed_models: [],
              provider_states: [
                {
                  provider,
                  configured: true,
                  connected: true,
                  available: true,
                  base_url: provider === 'anthropic' ? null : 'https://example.org/v1',
                  has_key: true,
                },
              ],
            })
          : previous(path, ...args),
    );
    render(<DesktopApp />);
    fireEvent.click(await screen.findByRole('button', { name: action }));
    expect(screen.getByRole('alert').textContent).toMatch(message);
    fireEvent.click(screen.getByRole('button', { name: 'AI Models settings' }));
    await waitFor(() => expect(document.activeElement?.closest(target)).toBeTruthy());
  },
);

it.each(['claude_code', 'openai_codex'] as const)(
  'asks a %s subscription to sign in again and focuses its sign-in control',
  async (provider) => {
    fixture();
    native.mockResolvedValue(status);
    const previous = vi.mocked(apiFetch).getMockImplementation()!;
    vi.mocked(apiFetch).mockImplementation(async (path, ...args) =>
      path === '/desktop/provider'
        ? Response.json({
            configured: true,
            provider,
            model: 'model',
            base_url: null,
            has_key: false,
          })
        : path === '/desktop/provider/catalog'
          ? Response.json({
              models: [],
              allowed_models: [],
              provider_states: [{ provider, configured: true, connected: true, available: true }],
            })
          : path.startsWith('/desktop/provider-auth/')
            ? Response.json({ connected: false, installed: true })
            : previous(path, ...args),
    );
    render(<DesktopApp />);
    fireEvent.click(await screen.findByRole('button', { name: 'Reject key' }));
    const alert = screen.getByRole('alert').textContent ?? '';
    expect(alert).toMatch(/sign in/i);
    expect(alert).not.toMatch(/API key/);
    fireEvent.click(screen.getByRole('button', { name: 'AI Models settings' }));
    await waitFor(() =>
      expect(document.activeElement?.closest(`#desktop-provider-sign-in-${provider}`)).toBeTruthy(),
    );
  },
);

it('routes a non-default provider failure to that provider', async () => {
  fixture(null, ['chat'], ['chat', 'settings'], configuredProvider);
  native.mockResolvedValue(status);
  const previous = vi.mocked(apiFetch).getMockImplementation()!;
  vi.mocked(apiFetch).mockImplementation(async (path, ...args) =>
    path === '/desktop/provider/catalog'
      ? Response.json({
          models: [],
          allowed_models: [],
          provider_states: ['openai', 'anthropic'].map((provider) => ({
            provider,
            configured: true,
            connected: true,
            available: true,
            has_key: true,
          })),
        })
      : previous(path, ...args),
  );
  render(<DesktopApp />);
  fireEvent.click(await screen.findByRole('button', { name: 'Reject Anthropic key' }));
  fireEvent.click(screen.getByRole('button', { name: 'AI Models settings' }));
  await waitFor(() => expect(document.activeElement?.id).toBe('desktop-settings-provider-key'));
  expect(
    aiModelsCalls.some(
      (call) => (call.focusRequest as { provider?: string } | undefined)?.provider === 'anthropic',
    ),
  ).toBe(true);
  expect(document.getElementById('desktop-provider-editor')?.textContent).toContain('Anthropic');
});

it('consumes a provider failure deep link only once across Settings visits', async () => {
  fixture(null, ['chat'], ['chat', 'settings'], configuredProvider);
  native.mockResolvedValue(status);
  const previous = vi.mocked(apiFetch).getMockImplementation()!;
  vi.mocked(apiFetch).mockImplementation(async (path, ...args) =>
    path === '/desktop/provider/catalog'
      ? Response.json({
          models: [],
          allowed_models: [],
          provider_states: [
            {
              provider: 'openai',
              configured: true,
              connected: true,
              available: true,
              has_key: true,
            },
          ],
        })
      : previous(path, ...args),
  );
  render(<DesktopApp />);
  fireEvent.click(await screen.findByRole('button', { name: 'Reject key' }));
  fireEvent.click(screen.getByRole('button', { name: 'AI Models settings' }));
  await waitFor(() => expect(document.activeElement?.id).toBe('desktop-settings-provider-key'));
  fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
  expect(document.getElementById('desktop-provider-editor')).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Chat' }));
  fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
  await screen.findByRole('button', { name: 'Edit connection' });
  expect(document.getElementById('desktop-provider-editor')).toBeNull();
});

it('reopens and focuses the provider editor on repeated failure links', async () => {
  fixture(null, ['chat'], ['chat', 'settings'], configuredProvider);
  native.mockResolvedValue(status);
  const previous = vi.mocked(apiFetch).getMockImplementation()!;
  vi.mocked(apiFetch).mockImplementation(async (path, ...args) =>
    path === '/desktop/provider/catalog'
      ? Response.json({
          models: [],
          allowed_models: [],
          provider_states: [
            {
              provider: 'openai',
              configured: true,
              connected: true,
              available: true,
              has_key: true,
            },
          ],
        })
      : previous(path, ...args),
  );
  render(<DesktopApp />);
  fireEvent.click(await screen.findByRole('button', { name: 'Reject key' }));
  fireEvent.click(screen.getByRole('button', { name: 'AI Models settings' }));
  await waitFor(() => expect(document.activeElement?.id).toBe('desktop-settings-provider-key'));
  fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
  expect(document.getElementById('desktop-provider-editor')).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'AI Models settings' }));
  await waitFor(() => expect(document.activeElement?.id).toBe('desktop-settings-provider-key'));
  expect(document.getElementById('desktop-provider-editor')).toBeTruthy();
});

it('refreshes reopened Settings when a pending provider save completes', async () => {
  fixture(null, ['chat'], ['chat', 'settings'], configuredProvider);
  native.mockResolvedValue(status);
  const previous = vi.mocked(apiFetch).getMockImplementation()!;
  const stale = {
    models: [],
    allowed_models: [],
    provider_states: [{ provider: 'openai', configured: true, connected: true, available: true }],
  };
  const updated = {
    ...stale,
    models: [{ id: 'new-model', name: 'New Model', provider: 'anthropic' }],
    allowed_models: ['anthropic::new-model'],
    provider_states: [
      ...stale.provider_states,
      {
        provider: 'anthropic',
        configured: true,
        connected: true,
        available: true,
      },
    ],
  };
  let resolvePut!: (response: Response) => void;
  let saved = false;
  let catalogCalls = 0;
  vi.mocked(apiFetch).mockImplementation(async (path, ...args) => {
    if (path === '/desktop/provider/catalog') {
      catalogCalls += 1;
      return Response.json(saved ? updated : stale);
    }
    if (path === '/desktop/provider/test')
      return Response.json({
        models: [{ id: 'new-model', name: 'New Model', context_limit: 8192 }],
      });
    if (path === '/desktop/provider' && args[0]?.method === 'PUT')
      return new Promise<Response>((resolve) => {
        resolvePut = resolve;
      });
    return previous(path, ...args);
  });
  render(<DesktopApp />);
  fireEvent.click(await screen.findByRole('button', { name: 'Settings' }));
  fireEvent.click(screen.getByRole('button', { name: /AI models/i }));
  fireEvent.click(await screen.findByRole('button', { name: 'Add provider' }));
  fireEvent.change(screen.getByLabelText('Model provider'), { target: { value: 'anthropic' } });
  fireEvent.change(screen.getByLabelText('API key'), { target: { value: 'synthetic' } });
  fireEvent.click(screen.getByRole('button', { name: 'Show models' }));
  fireEvent.click(await screen.findByRole('button', { name: 'Add provider' }));
  await waitFor(() => expect(resolvePut).toBeDefined());
  fireEvent.click(screen.getByRole('button', { name: 'Chat' }));
  fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
  await screen.findByRole('button', { name: 'Add provider' });
  const callsBeforeSave = catalogCalls;
  saved = true;
  await act(async () =>
    resolvePut(
      Response.json({
        configured: true,
        provider: 'anthropic',
        model: 'new-model',
        base_url: null,
        has_key: true,
      }),
    ),
  );
  await waitFor(() => expect(catalogCalls).toBeGreaterThan(callsBeforeSave));
  expect(await screen.findByText('1 model')).toBeTruthy();
  expect(document.querySelector('[data-desktop-provider="anthropic"]')).toBeTruthy();
  expect(document.querySelector('[data-provider-chat-count="anthropic"]')?.textContent).toBe(
    '1 in chat',
  );
});

it('preserves queued model choices after leaving and reopening Settings', async () => {
  fixture(null, ['chat'], ['chat', 'settings'], configuredProvider);
  native.mockResolvedValue(status);
  const previous = vi.mocked(apiFetch).getMockImplementation()!;
  const catalog = {
    models: [
      { id: 'one', name: 'One', provider: 'openai' },
      { id: 'two', name: 'Two', provider: 'openai' },
      { id: 'three', name: 'Three', provider: 'openai' },
      { id: 'four', name: 'Four', provider: 'openai' },
    ],
    default_model: 'openai::one',
    allowed_models: ['openai::one'],
    provider_states: [{ provider: 'openai', configured: true, connected: true, available: true }],
  };
  let resolveFirst!: (response: Response) => void;
  const first = new Promise<Response>((resolve) => {
    resolveFirst = resolve;
  });
  const patches: Array<{
    default_model: string;
    allowed_models: string[];
    known_models?: string[];
  }> = [];
  vi.mocked(apiFetch).mockImplementation(async (path, ...args) => {
    if (path === '/desktop/provider/catalog') return Response.json(catalog);
    if (path === '/desktop/provider/preferences') {
      const body = JSON.parse(String(args[0]?.body)) as (typeof patches)[number];
      patches.push(body);
      const { known_models: _known, ...applied } = body;
      return patches.length === 1 ? first : Response.json({ ...catalog, ...applied });
    }
    return previous(path, ...args);
  });
  render(<DesktopApp />);
  fireEvent.click(await screen.findByRole('button', { name: 'Settings' }));
  fireEvent.click(screen.getByRole('button', { name: /AI models/i }));
  const modelCheckbox = (id: string) =>
    document.querySelector<HTMLInputElement>(
      `[data-model-id="openai::${id}"] input[type="checkbox"]`,
    )!;
  fireEvent.click(await screen.findByRole('button', { name: 'Configure chat models' }));
  fireEvent.click(modelCheckbox('two'));
  fireEvent.click(modelCheckbox('three'));
  fireEvent.click(screen.getByRole('button', { name: 'Save Filter' }));
  await waitFor(() => expect(patches).toHaveLength(1));
  fireEvent.click(screen.getByRole('button', { name: 'Chat' }));
  fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
  fireEvent.click(await screen.findByRole('button', { name: 'Configure chat models' }));
  expect(modelCheckbox('two')).toHaveProperty('checked', true);
  expect(modelCheckbox('three')).toHaveProperty('checked', true);
  fireEvent.click(modelCheckbox('four'));
  fireEvent.click(screen.getByRole('button', { name: 'Save Filter' }));
  expect(patches).toHaveLength(1);
  await act(async () =>
    resolveFirst(
      Response.json({
        ...catalog,
        allowed_models: ['openai::one', 'openai::two'],
      }),
    ),
  );
  await waitFor(() => expect(patches).toHaveLength(2));
  expect(patches[1]).toEqual({
    default_model: 'openai::one',
    allowed_models: ['openai::one', 'openai::two', 'openai::three', 'openai::four'],
    known_models: ['openai::one', 'openai::two', 'openai::three', 'openai::four'],
  });
});

it.each([
  ['absent', ['chat'], false],
  ['advertised', ['chat', 'mcp'], true],
] as const)(
  'mounts MCP servers only when the capability is %s',
  async (_label, capabilities, mounted) => {
    fixture(null, [...capabilities]);
    native.mockResolvedValue(status);
    render(<DesktopApp />);
    await screen.findByLabelText('Draft');
    fireEvent.click(screen.getByRole('button', { name: 'Settings' }));
    expect(document.getElementById('desktop-mcp-test') !== null).toBe(mounted);
    expect(screen.queryByText('MCP servers are not available in this app.') !== null).toBe(
      !mounted,
    );
  },
);

it('shows the selected display name after connecting rather than a raw model identifier', async () => {
  fixture();
  native.mockResolvedValue(status);
  const previous = vi.mocked(apiFetch).getMockImplementation()!;
  vi.mocked(apiFetch).mockImplementation(async (path, ...args) => {
    if (path === '/desktop/provider/test')
      return Response.json({
        models: [{ id: 'hosted-v1', name: 'Chat Model', context_limit: 8192 }],
      });
    if (path === '/desktop/provider' && args[0]?.method === 'PUT')
      return Response.json({
        configured: true,
        provider: 'openai',
        model: 'hosted-v1',
        base_url: null,
        has_key: true,
      });
    return previous(path, ...args);
  });
  render(<DesktopApp />);
  fireEvent.change(await screen.findByLabelText('Model provider'), { target: { value: 'openai' } });
  fireEvent.change(await screen.findByLabelText('API key'), { target: { value: 'synthetic' } });
  fireEvent.click(screen.getByRole('button', { name: 'Show models' }));
  fireEvent.click(await screen.findByRole('button', { name: 'Connect' }));
  await waitFor(() =>
    expect(
      screen.getAllByRole('status').some((element) => element.textContent?.includes('Chat Model')),
    ).toBe(true),
  );
  fireEvent.click(screen.getByRole('button', { name: 'Ready' }));
  expect(document.getElementById('desktop-status-popover')?.textContent).toContain('Chat Model');
  expect(document.getElementById('desktop-status-popover')?.textContent).not.toContain('Address:');
});

it('does not discard an unconfigured recovery model during bootstrap', async () => {
  fixture();
  native.mockResolvedValue(status);
  const previous = vi.mocked(apiFetch).getMockImplementation()!;
  vi.mocked(apiFetch).mockImplementation(async (path, ...args) =>
    path === '/desktop/provider'
      ? Response.json({
          configured: false,
          provider: 'openai',
          model: 'old-model',
          base_url: null,
          needs: 'openai_key',
        })
      : previous(path, ...args),
  );
  render(<DesktopApp />);
  const reason = await screen.findByText(/old-model/);
  expect(document.activeElement).toBe(screen.getByLabelText('API key'));
  expect(document.activeElement?.getAttribute('aria-describedby')).toBe(reason.id);
  expect(screen.queryByRole('alert')).toBeNull();
  expect(document.getElementById('desktop-notice-slot')).toBeNull();
  expect(screen.getByRole('button', { name: 'Needs key' })).toBeDefined();
});

it('opens a replacement in Settings with only its newly bootstrapped endpoint', async () => {
  fixture();
  let name = 'old';
  const previous = vi.mocked(apiFetch).getMockImplementation()!;
  vi.mocked(apiFetch).mockImplementation(async (path, ...args) =>
    path === '/desktop/provider'
      ? Response.json({
          configured: true,
          provider: 'openai_compatible',
          base_url: `https://${name}.invalid/v1`,
          model: name,
        })
      : path === '/desktop/provider/catalog'
        ? Response.json({
            models: [],
            allowed_models: [],
            provider_states: [
              {
                provider: 'openai_compatible',
                configured: true,
                connected: true,
                available: true,
                base_url: `https://${name}.invalid/v1`,
                has_key: true,
              },
            ],
          })
        : previous(path, ...args),
  );
  native.mockImplementation(async () => ({
    ...status,
    activity: { ...status.activity, launch_id: name },
  }));
  render(<DesktopApp />);
  fireEvent.click(await screen.findByRole('button', { name: 'Settings' }));
  fireEvent.click(screen.getByRole('button', { name: /AI models/i }));
  fireEvent.click(await screen.findByRole('button', { name: 'Edit connection' }));
  fireEvent.change(screen.getByLabelText(/^API key/), {
    target: { value: 'discard-before-rebinding' },
  });
  name = 'replacement';
  await act(async () => {
    window.dispatchEvent(new Event('focus'));
  });
  fireEvent.click(screen.getByRole('button', { name: /AI models/i }));
  fireEvent.click(await screen.findByRole('button', { name: 'Edit connection' }));
  // Scoped to AI models: the paired-server form in Settings has its own "Server address" field.
  expect(
    (
      within(document.getElementById('desktop-provider-settings') as HTMLElement).getByLabelText(
        'Server address',
      ) as HTMLInputElement
    ).value,
  ).toBe('https://replacement.invalid/v1');
  expect((screen.getByLabelText(/^API key/) as HTMLInputElement).value).toBe('');
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Show models' }));
  });
  const tested = vi
    .mocked(apiFetch)
    .mock.calls.filter(([path]) => path === '/desktop/provider/test');
  expect(tested).toHaveLength(1);
  expect(JSON.parse(String(tested[0][1]?.body))).toEqual({
    provider: 'openai_compatible',
    base_url: 'https://replacement.invalid/v1',
  });
});

it.each([null, 'unrelated'])(
  'does not restart after a missed deliberate stop or stale death (%s)',
  async (failed_launch_id) => {
    fixture();
    vi.useFakeTimers();
    let reply: unknown = status;
    native.mockImplementation(async (command) =>
      command === 'desktop_status' ? reply : undefined,
    );
    await act(async () => {
      render(<DesktopApp />);
    });
    reply = { state: 'error', failed_launch_id };
    await act(async () => {
      await vi.advanceTimersByTimeAsync(9000);
    });
    expect(native.mock.calls.filter(([cmd]) => cmd === 'desktop_retry')).toHaveLength(0);
    expect(screen.getByRole('button', { name: 'Try again' })).toBeTruthy();
  },
);

it('rechecks a busy retry race and restarts only the launch that died', async () => {
  fixture(null, ['chat'], ['chat', 'settings'], configuredProvider);
  vi.useFakeTimers();
  let reply: unknown = status;
  let busy = true;
  let restarts = 0;
  native.mockImplementation(async (command, args) => {
    if (command === 'desktop_status') return reply;
    if (command === 'desktop_retry') {
      if (busy) throw 'Finish the current operation and try again.';
      if ((args as { failedLaunchId: string }).failedLaunchId !== 'candidate')
        throw new Error('Wrong identity');
      restarts += 1;
      reply = { ...status, activity: { ...status.activity, launch_id: 'replacement' } };
    }
  });
  await act(async () => {
    render(<DesktopApp />);
  });
  reply = { state: 'error', failed_launch_id: 'candidate' };
  await act(async () => {
    await vi.advanceTimersByTimeAsync(4100);
  });
  expect(restarts).toBe(0);
  busy = false;
  await act(async () => {
    await vi.advanceTimersByTimeAsync(9500);
  });
  expect(restarts).toBe(1);
  expect(screen.getByRole('textbox')).toBeTruthy();
});

it('keeps the composer mounted during a single reconnect and uses native HTTPS handoff', async () => {
  fixture(null, ['chat'], ['chat', 'settings'], configuredProvider);
  let release!: () => void;
  const retry = new Promise<void>((resolve) => {
    release = resolve;
  });
  let alive = true;
  native.mockImplementation(async (name) => {
    if (name === 'desktop_status') return alive ? status : { state: 'error' };
    if (name === 'desktop_retry') return retry;
  });
  render(<DesktopApp />);
  const draft = await screen.findByLabelText('Draft');
  fireEvent.click(screen.getByRole('link', { name: 'Help' }));
  expect(native).toHaveBeenCalledWith('desktop_open_link', { url: 'https://manual.example/help' });
  alive = false;
  act(() => {
    window.dispatchEvent(new Event('focus'));
  });
  await waitFor(() =>
    expect(native).toHaveBeenCalledWith('desktop_retry', { failedLaunchId: 'candidate' }),
  );
  expect(screen.getByLabelText('Draft')).toBe(draft);
  expect(draft.closest('section')?.getAttribute('aria-busy')).toBe('true');
  alive = true;
  await act(async () => {
    release();
  });
  await waitFor(() =>
    expect(screen.getByLabelText('Draft').closest('section')?.getAttribute('aria-busy')).toBe(
      'false',
    ),
  );
  expect(screen.getByLabelText('Draft')).toBe(draft);
});

async function openSettings(platform: string | undefined, tray: string | null = null) {
  fixture(tray);
  native.mockImplementation(async (command) => {
    if (command === 'desktop_status') return { ...status, platform };
    if (command === 'desktop_startup_status') return { at_login: true, hidden: false };
  });
  render(<DesktopApp />);
  fireEvent.click(await screen.findByRole('button', { name: 'Settings' }));
  fireEvent.click(screen.getByRole('button', { name: /startup/i }));
}

it('hides the tray switch on Linux and never asks the shell for a tray', async () => {
  await openSettings('linux');
  await waitFor(() => expect(native).toHaveBeenCalledWith('desktop_startup_status'));
  expect(screen.queryByLabelText('Show tray icon')).toBeNull();
  expect(native.mock.calls.some(([command]) => command === 'desktop_tray')).toBe(false);
});

it('leaves the stored tray choice on Linux untouched', async () => {
  await openSettings('linux', 'true');
  await waitFor(() => expect(native).toHaveBeenCalledWith('desktop_startup_status'));
  expect(native.mock.calls.some(([command]) => command === 'desktop_tray')).toBe(false);
  expect(localStorage.removeItem).not.toHaveBeenCalledWith('desktop-tray');
  expect(localStorage.setItem).not.toHaveBeenCalledWith('desktop-tray', expect.anything());
});

it('leaves the stored tray choice and the shell alone until the platform is known', async () => {
  await openSettings(undefined, 'true');
  expect(screen.queryByLabelText(/system tray/i)).toBeNull();
  expect(native.mock.calls.some(([command]) => command === 'desktop_tray')).toBe(false);
  expect(localStorage.removeItem).not.toHaveBeenCalledWith('desktop-tray');
});

it.each(['macos', 'windows'])('restores the stored tray choice on %s', async (platform) => {
  await openSettings(platform, 'true');
  const tray = (await screen.findByLabelText('Show tray icon')) as HTMLInputElement;
  await waitFor(() => expect(tray.disabled).toBe(false));
  expect(tray.checked).toBe(true);
  await waitFor(() => expect(native).toHaveBeenCalledWith('desktop_tray', { enabled: true }));
  expect(localStorage.removeItem).not.toHaveBeenCalledWith('desktop-tray');
});

it('shows the tray notice on macOS when the shell cannot provide a tray', async () => {
  fixture('true');
  native.mockImplementation(async (command) => {
    if (command === 'desktop_status') return status;
    if (command === 'desktop_startup_status') return { at_login: true, hidden: false };
    if (command === 'desktop_tray') throw new Error('unavailable');
  });
  render(<DesktopApp />);
  fireEvent.click(await screen.findByRole('button', { name: 'Settings' }));
  fireEvent.click(screen.getByRole('button', { name: /startup/i }));
  const tray = screen.getByLabelText('Show tray icon') as HTMLInputElement;
  expect(await screen.findByText('The system tray is unavailable.')).toBeTruthy();
  expect(tray.checked).toBe(false);
  expect(localStorage.removeItem).toHaveBeenCalledWith('desktop-tray');
});

it('shows the resolved friendly model name in status popover and settings summary', async () => {
  mockAvailableModels.current = [
    { id: 'gpt-6.2-sol', name: 'GPT 6.2 Sol', provider: 'openai_codex', context_limit: 272000 },
  ];
  try {
    fixture(null, ['chat'], ['chat', 'settings'], {
      configured: true,
      provider: 'openai_codex',
      model: 'gpt-6.2-sol',
      base_url: null,
      has_key: false,
    });
    native.mockResolvedValue(status);
    render(<DesktopApp />);
    const ready = await screen.findByRole('button', { name: 'Ready' });
    fireEvent.click(ready);
    expect(await screen.findByText('Model: GPT 6.2 Sol')).toBeTruthy();
    fireEvent.click(document.querySelector('[data-desktop-view="settings"]') as HTMLElement);
    const header = screen.getByRole('button', { name: /AI models/i });
    expect(header.getAttribute('aria-expanded')).toBe('false');
    const statusText = header.querySelector('.desktop-ai-models-status')?.textContent;
    expect(statusText).toContain('Default: GPT 6.2 Sol');
    expect(statusText).toContain('OpenAI Codex');
    expect(statusText).not.toContain('·');
  } finally {
    mockAvailableModels.current = [];
  }
});

it('updates status popover recipient for per-chat provider switches and hides stale custom addresses', async () => {
  fixture(null, ['chat'], ['chat', 'settings'], {
    configured: true,
    provider: 'openai_compatible',
    model: 'local-model',
    base_url: 'http://localhost:9999/v1',
    has_key: false,
  });
  native.mockResolvedValue(status);
  render(<DesktopApp />);
  fireEvent.click(await screen.findByRole('button', { name: 'Switch chat to Claude Code' }));
  fireEvent.click(screen.getByRole('button', { name: 'Ready' }));
  const popover = document.getElementById('desktop-status-popover');
  expect(popover?.textContent).toContain('Model: Claude Opus 4.6');
  expect(popover?.textContent).toContain('Messages go to: Claude Code');
  expect(popover?.textContent).not.toContain('Address:');

  fireEvent.click(screen.getByRole('button', { name: 'Mark chat model unavailable' }));
  expect(popover?.textContent).toContain("This chat's model is unavailable.");
  expect(popover?.textContent).toContain('Default model: local-model');
  expect(popover?.textContent).not.toContain('Messages go to:');
  expect(popover?.textContent).not.toContain('Address:');
});

it('does not claim the default recipient while checking a chat model', async () => {
  fixture(null, ['chat'], ['chat', 'settings'], configuredProvider);
  native.mockResolvedValue(status);
  render(<DesktopApp />);
  fireEvent.click(await screen.findByRole('button', { name: 'Check chat model' }));
  fireEvent.click(screen.getByRole('button', { name: 'Ready' }));
  const popover = document.getElementById('desktop-status-popover');
  expect(popover?.textContent).toContain("Checking this chat's model…");
  expect(popover?.textContent).toContain('Default model: gpt-4.1');
  expect(popover?.textContent).not.toContain('Messages go to:');
});

it('hides the default destination while restoring a saved chat', async () => {
  fixture(null, ['chat'], ['chat', 'settings'], {
    configured: true,
    provider: 'openai_compatible',
    model: 'local-model',
    base_url: 'http://localhost:9999/v1',
    has_key: false,
  });
  vi.mocked(localStorage.getItem).mockImplementation((key) =>
    key === 'desktop-chat:owner' ? 'saved-chat' : null,
  );
  native.mockResolvedValue(status);
  render(<DesktopApp />);
  fireEvent.click(await screen.findByRole('button', { name: 'Ready' }));
  const popover = document.getElementById('desktop-status-popover');
  expect(popover?.textContent).toContain("Checking this chat's model…");
  expect(popover?.textContent).not.toContain('Messages go to:');
  expect(popover?.textContent).not.toContain('Address:');
});

it('hides the default destination for an unverified chat', async () => {
  fixture(null, ['chat'], ['chat', 'settings'], {
    configured: true,
    provider: 'openai_compatible',
    model: 'local-model',
    base_url: 'http://localhost:9999/v1',
    has_key: false,
  });
  native.mockResolvedValue(status);
  render(<DesktopApp />);
  fireEvent.click(await screen.findByRole('button', { name: 'Mark chat unverified' }));
  fireEvent.click(screen.getByRole('button', { name: 'Ready' }));
  const popover = document.getElementById('desktop-status-popover');
  expect(popover?.textContent).toContain("Could not verify this chat's model.");
  expect(popover?.textContent).toContain('Default model: local-model');
  expect(popover?.textContent).not.toContain('Messages go to:');
  expect(popover?.textContent).not.toContain('Address:');
});

it('shows the non-default compatible server address for its active chat', async () => {
  mockAvailableReadiness.current = {
    provider_states: [{ provider: 'openai_compatible', base_url: 'http://localhost:8088/v1' }],
  };
  try {
    fixture(null, ['chat'], ['chat', 'settings'], configuredProvider);
    native.mockResolvedValue(status);
    render(<DesktopApp />);
    fireEvent.click(await screen.findByRole('button', { name: 'Switch chat to compatible' }));
    fireEvent.click(screen.getByRole('button', { name: 'Ready' }));
    const popover = document.getElementById('desktop-status-popover');
    expect(popover?.textContent).toContain('Messages go to: Compatible server');
    expect(popover?.textContent).toContain('Address: http://localhost:8088/v1');
  } finally {
    mockAvailableReadiness.current = undefined;
  }
});

it('blames the reported provider for model_unavailable errors', async () => {
  fixture(null, ['chat'], ['chat', 'settings'], {
    configured: true,
    provider: 'openai_codex',
    model: 'gpt-6.2-sol',
    base_url: null,
    has_key: false,
  });
  native.mockResolvedValue(status);
  render(<DesktopApp />);
  fireEvent.click(await screen.findByRole('button', { name: 'Report Claude unavailable' }));
  const alert = await screen.findByRole('alert');
  expect(alert.textContent).toContain("This chat's model is no longer available on Claude Code.");
  expect(alert.textContent).not.toContain('OpenAI Codex');
});

it('does not fall back to a different provider with the same model ID for the default label', async () => {
  mockAvailableModels.current = [
    { id: 'shared-model', name: 'Wrong OpenAI Label', provider: 'openai', context_limit: 128000 },
  ];
  try {
    fixture(null, ['chat'], ['chat', 'settings'], {
      configured: true,
      provider: 'openai_codex',
      model: 'shared-model',
      base_url: null,
      has_key: false,
    });
    native.mockResolvedValue(status);
    render(<DesktopApp />);
    fireEvent.click(await screen.findByRole('button', { name: 'Ready' }));
    const popover = document.getElementById('desktop-status-popover');
    expect(popover?.textContent).toContain('Model: shared-model');
    expect(popover?.textContent).not.toContain('Wrong OpenAI Label');
  } finally {
    mockAvailableModels.current = [];
  }
});
