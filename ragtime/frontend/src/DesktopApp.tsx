import { Component, type ReactNode, useCallback, useEffect, useRef, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { getCurrentWindow } from '@tauri-apps/api/window';
import { api, apiFetch } from '@/api/client';
import { beginDesktopActivation, bindDesktopLaunch } from '@/api/desktopTransport';
import { parseProfile, type DesktopView, type ProfileView } from '@/api/profile';
import { sessionLifecycle } from '@/auth/sessionLifecycle';
import { ChatPanel, type DesktopProviderError } from '@/components/ChatPanel';
import {
  hostedProvider,
  providerNames,
  providerSentenceStart,
  providerSubjects,
  type Provider,
} from '@/desktopProviders';
import { DesktopConnections } from '@/components/DesktopConnections';
import { DesktopData } from '@/components/DesktopData';
import { DesktopEngineering } from '@/components/DesktopEngineering';
import { DesktopCompany, DesktopToolAccess } from '@/components/DesktopToolAccess';
import { DesktopFolders } from '@/components/DesktopFolders';
import { DesktopModelSetup, type ProviderDestination } from '@/components/DesktopModelSetup';
import { DesktopSupport } from '@/components/DesktopSupport';
import { DesktopWindowControls } from '@/components/DesktopWindowControls';
import { desktopPlatform } from '@/desktopWindow';
import { AvailableModelsProvider, useAvailableModels } from '@/contexts/AvailableModelsContext';
import {
  getStoredColorMode,
  isThemePackId,
  resolveThemePackId,
  setColorMode,
  setThemePack,
  THEME_PACKS,
} from '@/theme';
import type { User } from '@/types';
import '@/styles/global.css';
import '@/styles/desktop.css';

type Activity = {
  mode: 'first' | 'ordinary' | 'upgrade';
  pending: boolean;
  launch_id: string;
  chat: boolean;
  scan: boolean;
  transfer: boolean;
  restart: boolean;
  locked: string[];
};
export type Lifecycle = {
  state: 'starting' | 'ready' | 'error' | 'closing' | 'settling' | 'copy-stopped';
  failed_launch_id?: string | null;
  error?: string;
  activity?: Activity;
  version?: string;
  platform?: string;
  step?: string;
  previous?: string | null;
  recovered?: boolean;
  recoveries?: string[];
};

function providerFailureMessage(failure: DesktopProviderError, provider: Provider) {
  const hosted = hostedProvider(provider);
  const name = providerSentenceStart(provider);
  switch (failure) {
    case 'offline':
      if (hosted)
        return `Ragtime could not reach ${name}. Check your internet connection, then send again.`;
      return provider === 'ollama'
        ? 'Ollama is not answering. Start Ollama, then send again.'
        : 'The model server is not answering. Check that it is running, then send again.';
    case 'credentials':
      return hosted
        ? `${name} did not accept your API key. Paste a new key in Settings > AI provider.`
        : 'The server did not accept the key. Check it in Settings > AI provider.';
    case 'quota':
      return hosted
        ? `Your ${name} account has no credit left. Add credit at ${hosted.billing}, then send again.`
        : 'Your account with this server has no credit left. Add credit with that service, then send again.';
    case 'rate_limited':
      return `${name} is limiting requests. Wait a minute, then send again.`;
    case 'other':
      return `${name} could not reply. Send again, or choose another model in Settings > AI provider.`;
  }
}

function focusProviderSetting(failure: DesktopProviderError) {
  const field =
    failure === 'credentials'
      ? document.getElementById('desktop-provider-key')
      : failure === 'offline' || failure === 'other'
        ? document.getElementById('desktop-provider-url')
        : null;
  (
    field ?? document.querySelector<HTMLInputElement>('#desktop-provider-options :checked')
  )?.focus();
}
type Session = {
  profile: ProfileView;
  owner: User;
  model: string | null;
  destination?: ProviderDestination;
};
const labels: Record<DesktopView, string> = {
  chat: 'Chat',
  indexer: 'Indexer',
  tools: 'Tools',
  settings: 'Settings',
};

async function bootstrap(): Promise<Session> {
  const [profile, owner, provider] = await Promise.all([
    apiFetch('/desktop/profile'),
    api.getCurrentUser(),
    apiFetch('/desktop/provider'),
  ]);
  if (!profile.ok || !provider.ok || !owner.id) throw new Error('The local service is unavailable');
  const view = parseProfile(await profile.json());
  const config = await provider.json();
  return {
    profile: view,
    owner,
    model: config.configured ? config.model : null,
    destination: config.configured || config.needs === 'openai_key' ? config : undefined,
  };
}

function Workbench({
  session,
  lifecycle,
  reconnecting,
}: {
  session: Session;
  lifecycle: Lifecycle;
  reconnecting: boolean;
}) {
  const { owner, profile } = session;
  const { activity } = lifecycle;
  const [providerFailure, setProviderFailure] = useState<DesktopProviderError | null>(null);
  const [active, setActive] = useState<DesktopView>('chat');
  const [configured, setConfigured] = useState<{
    session: Session;
    model: string;
    destination: ProviderDestination;
  }>();
  const { model, destination } = configured?.session === session ? configured : session;
  const [visitedTools, setVisitedTools] = useState(false);
  const [tray, setTray] = useState(() => localStorage.getItem('desktop-tray') === 'true');
  const platform = lifecycle.platform;
  const trayOffered = platform === 'macos' || platform === 'windows';
  const zoom = useRef(1);
  const recipient = destination && model ? providerNames[destination.provider] : undefined;
  const [statusOpen, setStatusOpen] = useState(false);
  const [fullscreen, setFullscreen] = useState(false);
  const [notice, setNotice] = useState('');
  const [theme, setTheme] = useState(() => resolveThemePackId(owner.theme_pack, 'modern'));
  const [mode, setMode] = useState(getStoredColorMode);
  useEffect(() => {
    setTheme(resolveThemePackId(session.owner.theme_pack, session.profile.defaults.themePack));
    setProviderFailure(null);
  }, [session]);
  const { refresh } = useAvailableModels();
  const historyKey = `desktop-chat:${owner.id}`;
  const initial = localStorage.getItem(historyKey);
  const [conversationId, setConversationId] = useState(initial);
  const remember = useCallback(
    (id: string | null) => {
      setConversationId(id);
      if (id) localStorage.setItem(historyKey, id);
    },
    [historyKey],
  );
  const connected = (name: string, selected: ProviderDestination) => {
    refresh();
    setConfigured({ session, model: name, destination: selected });
    setProviderFailure(null);
    setNotice(
      active === 'chat' ? `Connected to ${name} at ${providerSubjects[selected.provider]}.` : '',
    );
    window.dispatchEvent(new Event('ragtime-desktop-tools-changed'));
  };
  useEffect(() => {
    if (!platform) return;
    if (!trayOffered) {
      localStorage.removeItem('desktop-tray');
      return;
    }
    if (!tray && localStorage.getItem('desktop-tray') !== 'true') return;
    void invoke('desktop_tray', { enabled: tray })
      .then(() => {
        localStorage.setItem('desktop-tray', String(tray));
      })
      .catch(() => {
        setTray(false);
        localStorage.removeItem('desktop-tray');
        setNotice('The system tray is unavailable.');
      });
  }, [tray, platform, trayOffered]);
  useEffect(() => {
    function dismiss(event: Event) {
      if (
        event.target instanceof Element &&
        !event.target.closest('#desktop-status-chip, #desktop-status-popover')
      ) {
        setStatusOpen(false);
      }
    }
    function shortcut(event: KeyboardEvent) {
      if (reconnecting) return;
      if (event.key === 'Escape' && document.getElementById('desktop-status-popover')) {
        setStatusOpen(false);
        document.getElementById('desktop-status-chip')?.focus();
      }
      if (!event.ctrlKey && !event.metaKey) return;
      if (event.key.toLowerCase() === 'w') {
        event.preventDefault();
        void invoke('desktop_close').catch(() => setNotice('Use the window close button to quit.'));
        return;
      }
      if (activity?.pending) return;
      if (['+', '=', '-', '0'].includes(event.key)) {
        event.preventDefault();
        const change = event.key === '-' ? -0.1 : 0.1;
        const scale = event.key === '0' ? 1 : Math.max(0.8, Math.min(2, zoom.current + change));
        zoom.current = scale;
        void invoke('desktop_zoom', { scale })
          .then(() => {
            document.documentElement.style.setProperty('--desktop-native-inset', `${80 / scale}px`);
            document.documentElement.style.setProperty(
              '--desktop-caption-button-width',
              `${46 / scale}px`,
            );
          })
          .catch(() => setNotice('Zoom is unavailable.'));
        return;
      }
      if (event.key === ',') {
        event.preventDefault();
        if (fullscreen)
          document
            .querySelector<HTMLButtonElement>('#chat-workbench-header [title="Exit full screen"]')
            ?.click();
        setStatusOpen(false);
        setFullscreen(false);
        setActive('settings');
      }
      if (event.key.toLowerCase() === 'n') {
        event.preventDefault();
        setActive('chat');
        document
          .querySelector<HTMLButtonElement>('#workbench-chat-route .chat-new-chat-btn')
          ?.click();
      }
    }
    function openLink(event: MouseEvent) {
      if (!(event.target instanceof Element)) return;
      const link = event.target.closest<HTMLAnchorElement>('a[href]');
      const url = link?.getAttribute('href');
      if (!url || url.startsWith('#')) return;
      event.preventDefault();
      event.stopPropagation();
      if (url.startsWith('https://') && !activity?.pending) {
        void invoke('desktop_open_link', { url }).catch(() =>
          setNotice('This link cannot be opened.'),
        );
      } else {
        setNotice('Only HTTPS links can open in the system browser.');
      }
    }
    document.addEventListener('click', openLink, true);
    document.addEventListener('auxclick', openLink, true);
    document.addEventListener('keydown', shortcut);
    document.addEventListener('pointerdown', dismiss);
    document.addEventListener('focusin', dismiss);
    return () => {
      document.removeEventListener('keydown', shortcut);
      document.removeEventListener('click', openLink, true);
      document.removeEventListener('auxclick', openLink, true);
      document.removeEventListener('pointerdown', dismiss);
      document.removeEventListener('focusin', dismiss);
    };
  }, [fullscreen, activity?.pending, reconnecting]);
  const setup = !reconnecting && (
    <DesktopModelSetup
      key={activity?.launch_id}
      context={active === 'settings' ? 'settings' : 'chat'}
      initial={destination}
      onConnected={connected}
    />
  );
  const stateLabel = reconnecting
    ? 'Reconnecting…'
    : activity?.pending
      ? 'Opening chat'
      : activity?.transfer
        ? 'Transferring'
        : activity?.scan
          ? 'Indexing'
          : destination?.needs === 'openai_key'
            ? 'Needs key'
            : providerFailure === 'offline'
              ? 'Offline'
              : providerFailure
                ? 'Check model'
                : model
                  ? 'Ready'
                  : 'No model';
  const workbenchVisible = lifecycle.state === 'ready' || lifecycle.state === 'error';
  const workbenchInert = reconnecting || !!activity?.pending;
  const chatRouteActive = active === 'chat';
  const chatInteractive = chatRouteActive && workbenchVisible && !workbenchInert;
  return (
    <div
      id="desktop-workbench"
      style={workbenchVisible ? undefined : { display: 'none' }}
      data-workbench-shell="authenticated"
      className="app-shell app-shell-locked"
      aria-busy={activity?.pending}
      ref={(node) => {
        if (node) node.inert = workbenchInert;
      }}
    >
      <button
        type="button"
        id="desktop-skip-message"
        className="btn btn-secondary"
        onClick={() => {
          setActive('chat');
          requestAnimationFrame(() =>
            document
              .querySelector<HTMLElement>('#chat-workbench-composer [role="textbox"]')
              ?.focus(),
          );
        }}
      >
        Skip to message
      </button>
      <div id="workbench-shell-stack">
        <nav id="workbench-topnav" className="topnav" aria-label="Ragtime" hidden={fullscreen}>
          <span className="topnav-brand">Ragtime</span>
          <select
            id="desktop-view-switcher"
            aria-label="Current view"
            value={active}
            onChange={(event) => {
              const view = event.target.value as DesktopView;
              setStatusOpen(false);
              if (view === 'tools') setVisitedTools(true);
              setActive(view);
            }}
          >
            {profile.views.map((view) => (
              <option key={view} value={view}>
                {labels[view]}
              </option>
            ))}
          </select>
          <div id="workbench-topnav-links" className="topnav-links">
            {profile.views.map((view) => (
              <button
                type="button"
                key={view}
                data-desktop-view={view}
                className={`topnav-link${view === active ? ' active' : ''}`}
                aria-current={active === view ? 'page' : undefined}
                onClick={() => {
                  setStatusOpen(false);
                  if (view === 'tools') setVisitedTools(true);
                  setActive(view);
                }}
              >
                {labels[view]}
              </button>
            ))}
          </div>
          <div className="topnav-actions" data-workbench-surface="topnav-actions">
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              id="desktop-status-chip"
              onClick={() => setStatusOpen(!statusOpen)}
              aria-expanded={statusOpen}
              aria-controls="desktop-status-popover"
            >
              {stateLabel}
            </button>
            {statusOpen && (
              <aside id="desktop-status-popover" className="card">
                <strong>Ragtime Desktop {lifecycle.version}</strong>
                <span>
                  {reconnecting
                    ? 'Reconnecting to local storage. Your draft stays here.'
                    : 'Local service ready.'}
                </span>
                {!reconnecting && activity?.chat && <span>Chat in progress</span>}
                <span>{model ? `Model: ${model}` : 'Choose a model to start chatting.'}</span>
                {recipient && <span>Messages go to: {recipient}</span>}
                {destination?.provider === 'openai_compatible' && (
                  <span>Address: {destination.base_url}</span>
                )}
                {recipient && <span>Model availability is checked when you send.</span>}
                <span>History is stored on this computer.</span>
                <button
                  type="button"
                  className="btn btn-sm btn-secondary"
                  onClick={() => {
                    setStatusOpen(false);
                    setActive('settings');
                  }}
                >
                  Settings
                </button>
              </aside>
            )}
          </div>
        </nav>
        {(notice || providerFailure) && (
          <div id="desktop-notice-slot" role={providerFailure ? 'alert' : 'status'}>
            <span>
              {providerFailure
                ? providerFailureMessage(
                    providerFailure,
                    destination?.provider ?? 'openai_compatible',
                  )
                : notice}
            </span>
            {providerFailure && (
              <button
                type="button"
                className="btn btn-sm btn-secondary"
                onClick={() => {
                  setActive('settings');
                  requestAnimationFrame(() => focusProviderSetting(providerFailure));
                }}
              >
                AI provider settings
              </button>
            )}
            <button
              type="button"
              className="btn btn-sm btn-secondary"
              onClick={() => {
                setNotice('');
                setProviderFailure(null);
              }}
            >
              Dismiss
            </button>
          </div>
        )}
        <div className="container" id="desktop-content">
          <div
            id="workbench-chat-route"
            hidden={!chatRouteActive}
            data-workbench-route-root="chat"
            className={`chat-page-container${fullscreen ? ' chat-page-fullscreen' : ''}`}
          >
            <ChatPanel
              key={JSON.stringify(activity?.locked ?? [])}
              desktop
              desktopRouteActive={chatInteractive}
              currentUser={owner}
              personalOnly
              desktopReconnecting={reconnecting}
              desktopLaunchId={activity?.launch_id}
              pasteShortcut={profile.platform === 'darwin' ? '⌘V' : 'Ctrl+V'}
              onDesktopProviderError={setProviderFailure}
              activeProviderModel={model}
              initialConversationId={initial}
              onActiveConversationChange={remember}
              onFullscreenChange={setFullscreen}
              modelSetup={!model && active === 'chat' ? setup : undefined}
            />
          </div>
          {active === 'indexer' && (
            <div id="workbench-indexer-route" data-workbench-route-root="indexer">
              <DesktopFolders
                onOpenTools={() => {
                  setVisitedTools(true);
                  setActive('tools');
                }}
              />
            </div>
          )}
          {visitedTools && (
            <div
              id="workbench-tools-route"
              key={activity?.launch_id}
              hidden={active !== 'tools'}
              data-workbench-route-root="tools"
            >
              <DesktopToolAccess
                key={conversationId}
                conversationId={conversationId}
                recipient={recipient}
              />
              <DesktopConnections />
              {profile.platform === 'win32' && profile.toolModes.includes('solidworks') && (
                <DesktopEngineering />
              )}
            </div>
          )}
          {active === 'settings' && !reconnecting && (
            <div
              id="workbench-settings-route"
              key={activity?.launch_id}
              data-workbench-route-root="settings"
            >
              <section id="desktop-appearance" className="card">
                <h2>Appearance</h2>
                {trayOffered && (
                  <label>
                    <input
                      type="checkbox"
                      checked={tray}
                      onChange={(event) => setTray(event.target.checked)}
                    />
                    Keep running in the system tray when I close the window
                  </label>
                )}
                <label>
                  Theme
                  <select
                    value={theme}
                    onChange={(event) => {
                      const value = event.target.value;
                      if (!isThemePackId(value)) return;
                      setTheme(value);
                      setThemePack(value);
                      void apiFetch('/auth/me', {
                        method: 'PATCH',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ theme_pack: value }),
                      })
                        .then((response) => {
                          if (!response.ok) setNotice('The theme could not be saved.');
                        })
                        .catch(() => setNotice('The theme could not be saved.'));
                    }}
                  >
                    {THEME_PACKS.map((pack) => (
                      <option key={pack.id} value={pack.id}>
                        {pack.label}
                      </option>
                    ))}
                  </select>
                </label>
                <label>
                  Color mode
                  <select
                    value={mode}
                    onChange={(event) => {
                      const value = event.target.value;
                      if (value === 'system' || value === 'light' || value === 'dark') {
                        setMode(value);
                        setColorMode(value);
                      }
                    }}
                  >
                    <option value="system">System</option>
                    <option value="dark">Dark</option>
                    <option value="light">Light</option>
                  </select>
                </label>
              </section>
              <section id="desktop-provider-settings" className="card">
                <h2 id="desktop-provider-settings-title">AI provider</h2>
                {model && (
                  <>
                    <p>Model: {model}</p>
                    <p>Messages go to: {recipient}</p>
                  </>
                )}
                {setup}
              </section>
              {profile.capabilities.includes('company') && <DesktopCompany />}
              <DesktopData />
              <DesktopSupport
                version={lifecycle.version ?? ''}
                platform={lifecycle.platform ?? profile.platform}
                recovered={lifecycle.recovered}
                recoveries={lifecycle.recoveries}
                step={reconnecting ? 'reconnecting' : 'ready'}
              />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export function DesktopApp() {
  const [platform] = useState(desktopPlatform);
  const [nativeFullscreen, setNativeFullscreen] = useState(false);
  const [windowsChrome, setWindowsChrome] = useState(false);
  const chromeActivation = useRef<Promise<void> | undefined>(undefined);
  useEffect(() => {
    if (platform !== 'windows') return;
    let active = true;
    chromeActivation.current ??= invoke<void>('desktop_enable_window_chrome');
    void chromeActivation.current
      .then(() => {
        if (active) setWindowsChrome(true);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [platform]);
  useEffect(() => {
    if (platform === 'linux') return;
    let active = true;
    let unlisten: (() => void) | undefined;
    const window = getCurrentWindow();
    const update = () => {
      void window
        .isFullscreen()
        .then((fullscreen) => {
          if (active) setNativeFullscreen(fullscreen);
        })
        .catch(() => {});
    };
    update();
    void window
      .onResized(update)
      .then((dispose) => {
        if (active) unlisten = dispose;
        else dispose();
      })
      .catch(() => {});
    return () => {
      active = false;
      unlisten?.();
    };
  }, [platform]);
  return (
    <div
      id="desktop-shell"
      data-platform={platform}
      data-native-fullscreen={nativeFullscreen}
      data-custom-chrome={platform === 'macos' || windowsChrome}
    >
      {(platform === 'macos' || windowsChrome) && (
        <div id="desktop-titlebar">
          <div id="desktop-drag-region" data-tauri-drag-region aria-hidden="true" />
          {platform === 'windows' && <DesktopWindowControls />}
        </div>
      )}
      <DesktopAppContent />
    </div>
  );
}

class WorkbenchBoundary extends Component<
  { children: ReactNode; onFailure: () => void },
  { failed: boolean }
> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  componentDidCatch() {
    this.props.onFailure();
  }
  render() {
    return this.state.failed ? null : this.props.children;
  }
}

type Paint = { id: string; finish: (accepted: boolean) => void };

function DesktopAppContent() {
  const [session, setSession] = useState<Session | null>(null);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  const [lifecycle, setLifecycle] = useState<Lifecycle>({ state: 'starting', step: 'integrity' });
  const [reconnecting, setReconnecting] = useState(false);
  const [delayed, setDelayed] = useState(false);
  const [paint, setPaint] = useState<Paint>();
  const waiting = useRef<Paint | undefined>(undefined);
  const [restart, setRestart] = useState<'confirmed' | 'required'>();
  const retireMonitor = useRef<() => void>(undefined);
  const [failedLaunchId, setFailedLaunchId] = useState<string>();
  const recheck = useRef<() => Promise<void>>(undefined);
  const [checkingCopy, setCheckingCopy] = useState(false);
  const retry = useRef<HTMLButtonElement>(null);
  const fail = useCallback(async (message: string, id?: string, liveId?: string) => {
    const retire = retireMonitor.current;
    retire?.();
    setFailedLaunchId(id ? undefined : liveId);
    bindDesktopLaunch(undefined);
    waiting.current?.finish(false);
    waiting.current = undefined;
    setPaint(undefined);
    if (id) setSession(null);
    setReconnecting(true);
    if (id) {
      setLifecycle((previous) => ({ ...previous, state: 'settling', step: 'service' }));
      await invoke('desktop_start_failed', { launchId: id }).catch(() => {});
      if (retireMonitor.current !== retire) return;
      const next = await invoke<Lifecycle>('desktop_status').catch(() => null);
      if (retireMonitor.current !== retire) return;
      if (next) {
        if (
          next.state === 'settling' ||
          next.state === 'closing' ||
          (next.state === 'ready' && next.activity?.launch_id !== id)
        ) {
          setAttempt((value) => value + 1);
          return;
        }
        if (next.state === 'ready') setFailedLaunchId(next.activity?.launch_id);
        setLifecycle(next);
        if (next.activity?.restart) {
          setRestart('required');
          return;
        }
      }
    }
    setError(message);
  }, []);
  useEffect(() => {
    if (!paint) return;
    let frame = requestAnimationFrame(() => {
      frame = requestAnimationFrame(() => {
        if (waiting.current !== paint) return;
        if (!document.querySelector('#desktop-workbench #chat-workbench-panel')) {
          void fail('The chat window could not open.', paint.id);
          return;
        }
        void invoke('desktop_ui_ready', { launchId: paint.id })
          .then(() => {
            if (waiting.current !== paint) return;
            waiting.current = undefined;
            paint.finish(true);
            setPaint(undefined);
            setLifecycle((current) =>
              current.activity
                ? { ...current, activity: { ...current.activity, pending: false } }
                : current,
            );
          })
          .catch(() => {
            if (waiting.current === paint)
              void fail('Could not activate the updated profile.', paint.id);
          });
      });
    });
    return () => cancelAnimationFrame(frame);
  }, [paint, fail]);

  useEffect(() => {
    setDelayed(false);
    if ((session && !paint) || error) return;
    const timer = window.setTimeout(() => setDelayed(true), 30000);
    return () => window.clearTimeout(timer);
  }, [session, error, lifecycle.step, paint]);

  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    let checking = false;
    let current: Session | null = null;
    let currentId: string | undefined;
    let retryId: string | undefined;
    let checkingShutdown = false;
    const retire = () => {
      cancelled = true;
      retryId = undefined;
      window.clearTimeout(timer);
    };
    retireMonitor.current = retire;
    function afterRestore() {
      if (!cancelled) setRestart('confirmed');
    }
    async function check() {
      if (checking || cancelled) return;
      if (waiting.current) {
        window.clearTimeout(timer);
        timer = window.setTimeout(check, 1000);
        return;
      }
      checking = true;
      window.clearTimeout(timer);
      let pendingId: string | undefined;
      try {
        let result = await invoke<Lifecycle>('desktop_status');
        if (cancelled) return;
        if (result.state !== 'ready') {
          setLifecycle((previous) => ({ ...result, activity: previous.activity }));
        }
        if (
          result.state === 'closing' ||
          result.state === 'settling' ||
          result.state === 'starting' ||
          result.state === 'copy-stopped'
        ) {
          checkingShutdown = result.state === 'closing' || result.state === 'settling';
          if (result.state !== 'settling' || result.step !== 'busy') retryId = undefined;
          current = null;
          bindDesktopLaunch(undefined);
          setReconnecting(true);
          if (result.state === 'copy-stopped') {
            retire();
            setError(
              result.error ?? 'Update preparation stopped. Try again to reopen your profile.',
            );
            return;
          }
          timer = window.setTimeout(check, result.state === 'starting' ? 300 : 1000);
          return;
        }
        if (result.state === 'error') {
          bindDesktopLaunch(undefined);
          if (
            retryId &&
            (result.failed_launch_id === undefined || result.failed_launch_id === retryId)
          ) {
            setReconnecting(true);
            try {
              await invoke('desktop_retry', { failedLaunchId: retryId });
            } catch (reason) {
              if (cancelled) return;
              if (reason === 'Finish the current operation and try again.') {
                timer = window.setTimeout(check, 1000);
                return;
              }
            }
            retryId = undefined;
            if (!cancelled) setAttempt((value) => value + 1);
            return;
          }
          await fail(result.error ?? 'Ragtime could not start its local service.');
          return;
        }
        if (result.state === 'ready') {
          checkingShutdown = false;
          if (result.activity?.restart) {
            setRestart((previous) => previous ?? 'required');
            return;
          }
          const id = result.activity?.launch_id;
          if (!id) throw new Error('Missing service identity');
          if (!current || currentId !== id) {
            if (current) {
              setReconnecting(true);
              setLifecycle((previous) => ({ ...previous, state: 'starting' }));
            }
            current = null;
            retryId = undefined;
            bindDesktopLaunch(id, 'opening');
            // A profile switch can finish while any bootstrap request is outstanding.
            // Do not adopt the owner, theme or activation until the launch is still current.
            const candidate = await bootstrap().catch(() => null);
            if (cancelled) return;
            const confirmed = await invoke<Lifecycle>('desktop_status');
            if (cancelled) return;
            if (
              confirmed.state !== 'ready' ||
              confirmed.activity?.launch_id !== id ||
              confirmed.activity.restart
            ) {
              bindDesktopLaunch(undefined);
              timer = window.setTimeout(check, 300);
              return;
            }
            pendingId = confirmed.activity.pending ? id : undefined;
            if (!candidate) {
              setLifecycle(confirmed);
              await fail('Ragtime could not verify the local service.', pendingId, id);
              return;
            }
            current = candidate;
            currentId = id;
            retryId = id;
            result = confirmed;
            bindDesktopLaunch(id);
            sessionLifecycle.adoptSession(sessionLifecycle.capture('public'), current.owner.id);
            setThemePack(
              resolveThemePackId(current.owner.theme_pack, current.profile.defaults.themePack),
            );
            if (pendingId) {
              waiting.current = { id: pendingId, finish: beginDesktopActivation() };
              setPaint(waiting.current);
            }
            setReconnecting(false);
          }
          setLifecycle(result);
          if (result.activity) {
            const key = `desktop-chat:${current.owner.id}`;
            for (const id of result.activity.locked) {
              if (localStorage.getItem(key) === id) localStorage.removeItem(key);
              const draftKey = `desktop-chat-draft:${encodeURIComponent(current.owner.id)}:${encodeURIComponent(id)}`;
              localStorage.removeItem(draftKey);
              localStorage.removeItem(`unconfirmed:${draftKey}`);
              localStorage.removeItem(
                `desktop-chat-scroll:${encodeURIComponent(current.owner.id)}:${encodeURIComponent(id)}`,
              );
            }
          }
          setSession(current);
          timer = window.setTimeout(check, 4000);
          return;
        }
        timer = window.setTimeout(check, 300);
      } catch {
        if (!cancelled) {
          bindDesktopLaunch(undefined);
          if (checkingShutdown) {
            timer = window.setTimeout(check, 1000);
            return;
          }
          if (current && !pendingId && retryId) {
            current = null;
            setReconnecting(true);
            timer = window.setTimeout(check, 1000);
            return;
          }
          await fail('Ragtime could not verify the local service.', pendingId, currentId);
        }
      } finally {
        checking = false;
      }
    }
    recheck.current = check;
    void check();
    window.addEventListener('focus', check);
    window.addEventListener('ragtime-desktop-tools-changed', check);
    window.addEventListener('ragtime-desktop-restored', afterRestore);
    return () => {
      retire();
      retireMonitor.current = undefined;
      recheck.current = undefined;
      bindDesktopLaunch(undefined);
      waiting.current?.finish(false);
      waiting.current = undefined;
      window.clearTimeout(timer);
      window.removeEventListener('focus', check);
      window.removeEventListener('ragtime-desktop-tools-changed', check);
      window.removeEventListener('ragtime-desktop-restored', afterRestore);
    };
  }, [attempt, fail]);
  useEffect(() => {
    if (error) retry.current?.focus();
  }, [error]);
  if (restart)
    return (
      <main id="desktop-start-screen">
        <h1>{restart === 'confirmed' ? 'Backup restored' : 'Restart required'}</h1>
        <p role="status">
          {restart === 'confirmed'
            ? 'Restart Ragtime to open the restored profile.'
            : 'Restart Ragtime to check local storage before continuing.'}
        </p>
        <button
          type="button"
          className="btn btn-primary"
          onClick={() =>
            void invoke('desktop_restart').catch(() =>
              setError('Quit and reopen Ragtime to continue.'),
            )
          }
        >
          Restart Ragtime
        </button>
        {error && <p role="alert">{error}</p>}
      </main>
    );
  const closing = lifecycle.state === 'closing' || lifecycle.state === 'settling';
  const recovery =
    closing && !error ? (
      <main id="desktop-start-screen">
        <h1>
          {lifecycle.state !== 'settling'
            ? 'Closing Ragtime…'
            : lifecycle.step === 'busy'
              ? 'Waiting for the current operation'
              : lifecycle.step === 'service'
                ? 'Stopping the local service'
                : 'Stopping update preparation'}
        </h1>
        <section id="desktop-start-progress">
          {lifecycle.state === 'settling' && (
            <p role="status">
              {lifecycle.step === 'busy'
                ? 'Finish or cancel any open dialog. Ragtime will check the service again.'
                : lifecycle.step === 'service'
                  ? 'Keep Ragtime open while it checks that the service has stopped.'
                  : 'Your profile stays locked until the copy stops. Keep Ragtime open.'}
            </p>
          )}
          <button
            type="button"
            className="btn btn-primary"
            disabled={checkingCopy}
            onClick={async () => {
              setCheckingCopy(true);
              try {
                await recheck.current?.();
              } finally {
                setCheckingCopy(false);
              }
            }}
          >
            {checkingCopy ? 'Checking…' : 'Recheck status'}
          </button>
        </section>
      </main>
    ) : null;
  const workbench = session && (
    <WorkbenchBoundary
      key={session.owner.id}
      onFailure={() => {
        setSession(null);
        void fail(
          'The chat window could not open.',
          waiting.current?.id,
          lifecycle.activity?.launch_id,
        );
      }}
    >
      <AvailableModelsProvider>
        <Workbench
          session={session}
          lifecycle={error ? { ...lifecycle, state: 'starting' } : lifecycle}
          reconnecting={reconnecting}
        />
      </AvailableModelsProvider>
      {paint && (
        <section id="desktop-activation-progress" role="status" aria-live="polite">
          <span>
            {delayed
              ? 'Still verifying the updated profile. Keep Ragtime open.'
              : 'Opening your updated profile…'}
          </span>
          <progress
            aria-label="Opening chat"
            max={3}
            value={3}
            aria-valuetext="Step 3 of 3, Opening chat"
          />
        </section>
      )}
    </WorkbenchBoundary>
  );
  if (recovery || (session && !error))
    return (
      <>
        {workbench}
        {recovery ??
          (lifecycle.state === 'starting' && (
            <main id="desktop-start-screen" role="status">
              Reopening Ragtime…
            </main>
          ))}
      </>
    );
  const step = lifecycle.state === 'ready' ? 3 : lifecycle.step === 'service' ? 2 : 1;
  const label =
    step === 3
      ? 'Opening chat'
      : step === 2
        ? 'Starting Ragtime'
        : lifecycle.step === 'key'
          ? 'Unlocking your system key store'
          : lifecycle.step === 'integrity'
            ? 'Checking Ragtime files'
            : 'Preparing storage';
  return (
    <>
      {workbench}
      <main id="desktop-start-screen">
        <h1>Ragtime</h1>
        {error ? (
          <section id="desktop-start-error">
            <p role="alert">{error}</p>
            <button
              type="button"
              className="btn btn-primary"
              ref={retry}
              onClick={() => {
                setError('');
                setLifecycle({ ...lifecycle, state: 'starting' });
                const restart = failedLaunchId
                  ? invoke('desktop_retry', { launchId: failedLaunchId })
                  : invoke('desktop_retry');
                void restart
                  .catch(async () => {
                    const next = await invoke<Lifecycle>('desktop_status').catch(() => null);
                    if (
                      !next ||
                      (next.state === 'ready' && next.activity?.launch_id === failedLaunchId)
                    ) {
                      setError('Could not restart the local service.');
                      return false;
                    }
                  })
                  .then((accepted) => {
                    if (accepted === false) return;
                    setFailedLaunchId(undefined);
                    setAttempt((value) => value + 1);
                  });
              }}
            >
              Try again
            </button>
            <DesktopSupport
              version={lifecycle.version ?? ''}
              platform={lifecycle.platform ?? ''}
              step={lifecycle.step || 'opening'}
              failed
              failedLaunchId={failedLaunchId}
              onSwitchStatus={(next) => {
                setFailedLaunchId(undefined);
                if (next?.state === 'error' || next?.state === 'copy-stopped') {
                  setLifecycle(next);
                  setError(next.error ?? 'Could not switch profiles. Try again to reopen Ragtime.');
                  return;
                }
                setError('');
                setLifecycle({ state: 'starting' });
                setAttempt((value) => value + 1);
              }}
              recovered={lifecycle.recovered}
              recoveries={lifecycle.recoveries}
              previous={lifecycle.previous}
            />
          </section>
        ) : (
          <section id="desktop-start-progress">
            <p role="status" aria-live="polite">
              {label}
            </p>
            <progress
              max={3}
              value={step}
              aria-label="Desktop startup"
              aria-valuetext={`Step ${step} of 3, ${label}`}
            />
            {step === 1 && <p>Your computer may ask to allow Ragtime to use the key store.</p>}
            {delayed && <p>Still working. Keep Ragtime open while storage is checked.</p>}
          </section>
        )}
      </main>
    </>
  );
}
