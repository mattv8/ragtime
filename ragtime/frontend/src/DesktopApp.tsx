import {
  Component,
  type ReactNode,
  type PointerEvent as ReactPointerEvent,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import { invoke } from '@tauri-apps/api/core';
import { getCurrentWindow } from '@tauri-apps/api/window';
import { listen } from '@tauri-apps/api/event';
import { api, apiFetch } from '@/api/client';
import { beginDesktopActivation, bindDesktopLaunch } from '@/api/desktopTransport';
import { parseProfile, type DesktopView, type ProfileView } from '@/api/profile';
import { sessionLifecycle } from '@/auth/sessionLifecycle';
import {
  ChatPanel,
  type DesktopActiveChatModel,
  type DesktopProviderError,
} from '@/components/ChatPanel';
import {
  desktopProviderGroups,
  hostedProvider,
  providerNames,
  providerSentenceStart,
  providerSubjects,
  type Provider,
} from '@/desktopProviders';
import { ToolsPanel } from '@/components/ToolsPanel';
import { DesktopPairedToolsPanels } from '@/components/DesktopPairedToolsPanels';
import {
  DesktopPairedServers,
  type PairedServerFocusRequest,
} from '@/components/settings/DesktopPairedServers';
import { useDesktopPairedServers } from '@/hooks/useDesktopPairedServers';
import { createDesktopToolsCapabilities } from '@/types/toolCapabilities';
import { DesktopData } from '@/components/DesktopData';
import { DesktopEngineering } from '@/components/DesktopEngineering';
import { DesktopFolders } from '@/components/DesktopFolders';
import type { ProviderDestination } from '@/components/DesktopModelSetup';
import { DesktopOnboardingPage } from '@/components/DesktopOnboardingPage';
import {
  DesktopAiModels,
  type DesktopProviderFocusRequest,
} from '@/components/settings/DesktopAiModels';
import { createPreferenceSaveQueue } from '@/components/settings/desktopModelPreferences';
import { DesktopSupport } from '@/components/DesktopSupport';
import { DesktopUpdates } from '@/components/DesktopUpdates';
import { DesktopWindowControls } from '@/components/DesktopWindowControls';
import { DesktopAppearance } from '@/components/settings/DesktopAppearance';
import { DesktopAgentBehavior } from '@/components/settings/DesktopAgentBehavior';
import { DesktopMcpServers } from '@/components/settings/DesktopMcpServers';
import {
  DesktopSettings,
  type DesktopSettingsRequest,
  type DesktopSettingsSectionId,
} from '@/components/settings/DesktopSettings';
import { DesktopStartup, useDesktopStartup } from '@/components/settings/DesktopStartup';
import { desktopPlatform } from '@/desktopWindow';
import { AvailableModelsProvider, useAvailableModels } from '@/contexts/AvailableModelsContext';
import { providersSame } from '@/utils/modelProviders';
import { getStoredColorMode, resolveThemePackId, setColorMode, setThemePack } from '@/theme';
import type { User } from '@/types';
import type { LocalPairedServerView } from '@/types/desktopPairing';
import '@/styles/global.css';
import '@/styles/desktop.css';
import '@/styles/desktop-chat.css';
import '@/styles/desktop-pages.css';

const STATUS_HOVER_DELAY_MS = 150;
type StatusOpen = false | 'hover' | 'pinned';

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
  const subscription = desktopProviderGroups[provider] === 'subscription';
  const name = providerSentenceStart(provider);
  switch (failure) {
    case 'offline':
      if (hosted || subscription)
        return `Ragtime could not reach ${name}. Check your internet connection, then send again.`;
      return provider === 'ollama'
        ? 'Ollama is not answering. Start Ollama, then send again.'
        : 'The model server is not answering. Check that it is running, then send again.';
    case 'credentials':
      if (subscription)
        return `${name} did not accept your sign-in. Sign in again in Settings > AI Models, then send again.`;
      return hosted
        ? `${name} did not accept your API key. Paste a new key in Settings > AI Models.`
        : 'The server did not accept the key. Check it in Settings > AI Models.';
    case 'quota':
      if (subscription)
        return `Your ${name} account has no usage left. Check your plan, then send again.`;
      return hosted
        ? `Your ${name} account has no credit left. Add credit at ${hosted.billing}, then send again.`
        : 'Your account with this server has no credit left. Add credit with that service, then send again.';
    case 'rate_limited':
      return `${name} is limiting requests. Wait a minute, then send again.`;
    case 'model_unavailable':
      return `This chat's model is no longer available on ${name}. Choose another model, or reconnect in Settings > AI Models.`;
    case 'other':
      return `${name} could not reply. Send again, or choose another model in Settings > AI Models.`;
  }
}

function focusOnboardingControl() {
  requestAnimationFrame(() => {
    const route = document.getElementById('workbench-onboarding-route');
    const controls = [
      '#desktop-provider-select',
      '#desktop-provider-key',
      '#desktop-provider-url',
      '#desktop-setup-step-provider-trigger',
    ].map((selector) => route?.querySelector<HTMLElement>(selector));
    controls.find((element) => element && !element.closest('[hidden]'))?.focus();
  });
}

function focusSettingsSection(sectionId: DesktopSettingsSectionId) {
  requestAnimationFrame(() =>
    requestAnimationFrame(() => {
      const section = document.getElementById(`desktop-settings-item-${sectionId}`);
      (
        section?.querySelector<HTMLElement>('.settings-accordion-header') ??
        section?.querySelector<HTMLElement>('button')
      )?.focus();
    }),
  );
}
/** One status for all paired servers; the local service status stays in the chip. */
function pairedServersSummary(servers: LocalPairedServerView[]): string {
  const online = servers.filter((server) => server.state === 'online').length;
  if (servers.some((server) => server.state === 'auth_expired')) return 'Sign in required';
  if (online === servers.length) return 'Online';
  if (online === 0 && servers.every((server) => server.state === 'offline')) return 'Offline';
  return `${online} of ${servers.length} online`;
}

type Session = {
  profile: ProfileView;
  owner: User;
  model: string | null;
  destination?: ProviderDestination;
};
let desktopZoomQueue: Promise<void> = Promise.resolve();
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
    destination: config.provider ? config : undefined,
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
  const launchId = activity?.launch_id;
  const preferencesQueue = useMemo(() => {
    void launchId;
    return createPreferenceSaveQueue();
  }, [launchId]);
  const historyKey = `desktop-chat:${owner.id}`;
  const initial = localStorage.getItem(historyKey);
  const [providerFailure, setProviderFailure] = useState<{
    kind: DesktopProviderError;
    provider?: Provider;
  } | null>(null);
  const [activeChatModel, setActiveChatModel] = useState<DesktopActiveChatModel>(() =>
    initial ? { status: 'checking' } : null,
  );
  const handleDesktopProviderError = useCallback(
    (kind: DesktopProviderError | null, provider?: Provider) => {
      setProviderFailure(kind ? { kind, provider } : null);
    },
    [],
  );
  const [active, setActive] = useState<DesktopView>('chat');
  const [configured, setConfigured] = useState<{
    session: Session;
    model: string | null;
    destination?: ProviderDestination;
  }>();
  const { model, destination } = configured?.session === session ? configured : session;
  const [onboardingLatched, setOnboardingLatched] = useState(() => !session.model);
  const [browsingChatsWithoutModel, setBrowsingChatsWithoutModel] = useState(false);
  const [hadModelInSession, setHadModelInSession] = useState(() => Boolean(session.model));
  const [persistedHistory, setPersistedHistory] = useState<{
    session: Session;
    launchId: string | undefined;
    hasChats: boolean;
  }>();
  const hasPersistedChats =
    persistedHistory?.session === session &&
    persistedHistory.launchId === activity?.launch_id &&
    persistedHistory.hasChats;
  const [focusComposerRequest, setFocusComposerRequest] = useState(0);
  const reportPersistedChats = useCallback(
    (hasChats: boolean) => {
      setPersistedHistory({ session, launchId: activity?.launch_id, hasChats });
    },
    [session, activity?.launch_id],
  );
  const [visitedTools, setVisitedTools] = useState(false);
  const platform = lifecycle.platform;
  const startup = useDesktopStartup(platform, activity?.launch_id);
  const zoomKey = `desktop-zoom:${owner.id}`;
  const [zoom, setZoom] = useState(() => {
    const value = Number(localStorage.getItem(zoomKey));
    return value >= 80 && value <= 200 ? value : 100;
  });
  const desiredZoom = useRef(zoom);
  const confirmedZoom = useRef(zoom);
  const zoomRequest = useRef(0);
  const [settingsRequest, setSettingsRequest] = useState<DesktopSettingsRequest>();
  const [providerFocusRequest, setProviderFocusRequest] = useState<DesktopProviderFocusRequest>();
  const providerFocusSeq = useRef(0);
  const [catalogRevision, setCatalogRevision] = useState(0);
  const handleCatalogMutated = useCallback(() => setCatalogRevision((value) => value + 1), []);
  const recipient = destination && model ? providerNames[destination.provider] : undefined;
  const desktopToolsCapabilities = useMemo(
    () => createDesktopToolsCapabilities({ recipient }),
    [recipient],
  );
  const [statusOpen, setStatusOpen] = useState<StatusOpen>(false);
  const statusTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(
    () => () => {
      if (statusTimer.current !== null) clearTimeout(statusTimer.current);
    },
    [],
  );
  const clearStatusTimer = () => {
    if (statusTimer.current !== null) clearTimeout(statusTimer.current);
    statusTimer.current = null;
  };
  const enterStatus = (event: ReactPointerEvent) => {
    if (event.pointerType === 'touch') return;
    clearStatusTimer();
    statusTimer.current = setTimeout(
      () => setStatusOpen((current) => current || 'hover'),
      STATUS_HOVER_DELAY_MS,
    );
  };
  const enterStatusPopover = (event: ReactPointerEvent) => {
    if (event.pointerType !== 'touch') clearStatusTimer();
  };
  const leaveStatus = (event: ReactPointerEvent) => {
    if (event.pointerType === 'touch') return;
    clearStatusTimer();
    statusTimer.current = setTimeout(
      () => setStatusOpen((current) => (current === 'hover' ? false : current)),
      STATUS_HOVER_DELAY_MS,
    );
  };
  const toggleStatus = () => {
    clearStatusTimer();
    setStatusOpen((current) => (current === 'pinned' ? false : 'pinned'));
  };
  const pinStatus = () => {
    clearStatusTimer();
    setStatusOpen('pinned');
  };
  const [fullscreen, setFullscreen] = useState(false);
  const [notice, setNotice] = useState('');
  const [theme, setTheme] = useState(() => resolveThemePackId(owner.theme_pack, 'modern'));
  const [mode, setMode] = useState(getStoredColorMode);
  const [transferBusy, setTransferBusy] = useState(false);
  const [updateBusy, setUpdateBusy] = useState(false);
  const [updateVersion, setUpdateVersion] = useState<string | null>(null);
  const [checkRequest, setCheckRequest] = useState(0);
  const [settingsVisited, setSettingsVisited] = useState(false);
  // Counts filter-focus requests; the effect focuses after Settings has committed and is visible.
  const [settingsFocusRequest, setSettingsFocusRequest] = useState(0);
  // Counts native status-popover focus requests; the effect focuses after the popover is visible.
  const [statusFocusRequest, setStatusFocusRequest] = useState(0);
  const pairedServers = useDesktopPairedServers();
  const { reload: reloadPairedServers } = pairedServers;
  useEffect(() => {
    // A new launch is a new local service, so its paired-server list is read again.
    void reloadPairedServers();
  }, [launchId, reloadPairedServers]);
  const [pairedServerFocus, setPairedServerFocus] = useState<PairedServerFocusRequest>();
  const openPairedServersSettings = (
    serverId?: string,
    action?: PairedServerFocusRequest['action'],
  ) => {
    setStatusOpen(false);
    setSettingsVisited(true);
    setActive('settings');
    setSettingsRequest((previous) => ({
      id: 'ragtime-server',
      request: (previous?.request ?? 0) + 1,
    }));
    // A server action focuses its own control once the Settings section is visible.
    if (!action) focusSettingsSection('ragtime-server');
    setPairedServerFocus((previous) => ({
      serverId,
      action,
      request: (previous?.request ?? 0) + 1,
    }));
  };
  const settingsActive = active === 'settings' && !reconnecting;
  useEffect(() => {
    if (active === 'settings') setSettingsVisited(true);
  }, [active]);
  useEffect(() => {
    if (settingsFocusRequest === 0) return;
    document.querySelector<HTMLInputElement>('#desktop-settings-toolbar input')?.focus();
  }, [settingsFocusRequest]);
  useEffect(() => {
    if (statusFocusRequest === 0) return;
    document.getElementById('desktop-status-popover')?.focus();
  }, [statusFocusRequest]);
  useEffect(() => {
    // A launch that leaves takes its DesktopData or DesktopUpdates operation with it.
    setTransferBusy(false);
    setUpdateBusy(false);
    setCatalogRevision(0);
  }, [activity?.launch_id]);
  useEffect(() => {
    if (lifecycle.state !== 'ready' || reconnecting) return;
    let cancelled = false;
    let unlisten: (() => void) | undefined;
    let queue: Promise<void> = Promise.resolve();
    function handle(action: unknown) {
      if (action === 'about') {
        setStatusOpen('pinned');
        setStatusFocusRequest((value) => value + 1);
      } else if (action === 'check-updates') {
        setStatusOpen('pinned');
        setCheckRequest((value) => value + 1);
        // Focus the popover, not the check button: a started check disables that button.
        setStatusFocusRequest((value) => value + 1);
      } else if (action === 'settings') {
        document
          .querySelector<HTMLButtonElement>('#chat-workbench-header [title="Exit full screen"]')
          ?.click();
        setStatusOpen(false);
        setFullscreen(false);
        setActive('settings');
      }
    }
    // The event is only a wake signal; the native queue holds the actual actions.
    // Each wake drains after the previous one so arrivals are handled in order.
    function drain() {
      queue = queue
        .then(async () => {
          if (cancelled) return;
          const actions = await invoke<string[]>('desktop_take_menu_actions');
          if (Array.isArray(actions)) actions.forEach(handle);
        })
        .catch(() => {});
    }
    void listen('ragtime-desktop-menu', drain)
      .then((dispose) => {
        if (cancelled) {
          dispose();
          return;
        }
        unlisten = dispose;
        drain();
      })
      .catch(() => {});
    return () => {
      cancelled = true;
      unlisten?.();
    };
  }, [lifecycle.state, reconnecting]);
  const lastSessionOwnerRef = useRef(session.owner.id);
  useEffect(() => {
    setTheme(resolveThemePackId(session.owner.theme_pack, session.profile.defaults.themePack));
    setProviderFailure(null);
    if (lastSessionOwnerRef.current !== session.owner.id) {
      lastSessionOwnerRef.current = session.owner.id;
      setActiveChatModel(
        localStorage.getItem(`desktop-chat:${session.owner.id}`) ? { status: 'checking' } : null,
      );
    }
  }, [session]);
  const {
    models: availableModels = [],
    refresh,
    readiness: modelsReadiness,
  } = useAvailableModels();
  const modelDisplayName = useMemo(() => {
    if (!model) return model;
    const targetId = destination?.model || model;
    const matched = destination?.provider
      ? availableModels.find(
          (entry) => providersSame(entry.provider, destination.provider) && entry.id === targetId,
        )
      : availableModels.find((entry) => entry.id === targetId);
    return matched?.name || model;
  }, [availableModels, destination?.model, destination?.provider, model]);
  const remember = useCallback(
    (id: string | null) => {
      if (id) localStorage.setItem(historyKey, id);
    },
    [historyKey],
  );
  // Bumped when the session or launch changes and on unmount; stale selection reads are dropped.
  const selectionGeneration = useRef(0);
  useEffect(() => {
    selectionGeneration.current += 1;
    setOnboardingLatched(!session.model);
    setBrowsingChatsWithoutModel(false);
    setHadModelInSession(Boolean(session.model));
  }, [session, activity?.launch_id]);
  useEffect(
    () => () => {
      selectionGeneration.current += 1;
    },
    [],
  );
  // Shared by refreshSelection and connected: the newest selection write or read wins.
  const selectionSequence = useRef(0);
  const refreshSelection = useCallback(async () => {
    const generation = selectionGeneration.current;
    const sequence = ++selectionSequence.current;
    try {
      const response = await apiFetch('/desktop/provider');
      if (!response.ok) return;
      const config = await response.json();
      if (generation !== selectionGeneration.current || sequence !== selectionSequence.current)
        return;
      setConfigured({
        session,
        model: config.configured ? config.model : null,
        destination: config.provider ? config : undefined,
      });
      if (config.configured) {
        setProviderFailure(null);
        setHadModelInSession(true);
        setOnboardingLatched(false);
        setBrowsingChatsWithoutModel(false);
      }
      refresh(true);
      window.dispatchEvent(new Event('ragtime-desktop-tools-changed'));
    } catch {
      // Keep the current selection when the local service cannot be read.
    }
  }, [refresh, session]);
  const connected = (name: string, selected: ProviderDestination) => {
    // Invalidates any refreshSelection still in flight, so an older read cannot overwrite this save.
    ++selectionSequence.current;
    refresh(true);
    setConfigured({ session, model: name, destination: selected });
    setHadModelInSession(true);
    setOnboardingLatched(false);
    setBrowsingChatsWithoutModel(false);
    setProviderFailure(null);
    if (active === 'chat') setFocusComposerRequest((value) => value + 1);
    setNotice(
      active === 'chat' ? `Connected to ${name} at ${providerSubjects[selected.provider]}.` : '',
    );
    window.dispatchEvent(new Event('ragtime-desktop-tools-changed'));
  };
  const openChatView = useCallback(
    (options?: { showOnboarding?: boolean }) => {
      setStatusOpen(false);
      setActive('chat');
      if (!model) setOnboardingLatched(true);
      if (options?.showOnboarding) setBrowsingChatsWithoutModel(false);
    },
    [model],
  );
  const changeZoom = useCallback(
    (value: number) => {
      const percent = Math.max(80, Math.min(200, Math.round(value)));
      const request = ++zoomRequest.current;
      desiredZoom.current = percent;
      setZoom(percent);
      desktopZoomQueue = desktopZoomQueue.then(async () => {
        const scale = percent / 100;
        try {
          await invoke('desktop_zoom', { scale });
          confirmedZoom.current = percent;
          localStorage.setItem(zoomKey, String(percent));
          document.documentElement.style.setProperty('--desktop-native-inset', `${80 / scale}px`);
          document.documentElement.style.setProperty(
            '--desktop-caption-button-width',
            `${46 / scale}px`,
          );
        } catch {
          if (zoomRequest.current === request) {
            desiredZoom.current = confirmedZoom.current;
            setZoom(confirmedZoom.current);
            setNotice('Zoom is unavailable.');
          }
        }
      });
    },
    [zoomKey],
  );
  useEffect(() => {
    const stored = Number(localStorage.getItem(zoomKey));
    changeZoom(stored >= 80 && stored <= 200 ? stored : 100);
  }, [changeZoom, zoomKey]);
  useEffect(() => {
    function dismiss(event: Event) {
      if (
        event.target instanceof Element &&
        !event.target.closest('#desktop-status-chip, #desktop-status-popover, #desktop-update-chip')
      ) {
        setStatusOpen(false);
      }
    }
    function shortcut(event: KeyboardEvent) {
      if (reconnecting) return;
      const popover = document.getElementById('desktop-status-popover');
      if (event.key === 'Escape' && popover && !popover.hidden) {
        setStatusOpen(false);
        // Hover must not steal focus from the composer.
        if (statusOpen === 'pinned') document.getElementById('desktop-status-chip')?.focus();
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
        changeZoom(event.key === '0' ? 100 : desiredZoom.current + (event.key === '-' ? -10 : 10));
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
        setSettingsVisited(true);
        setActive('settings');
        setSettingsFocusRequest((value) => value + 1);
      }
      if (event.key.toLowerCase() === 'n') {
        event.preventDefault();
        openChatView({ showOnboarding: true });
        if (model) {
          document
            .querySelector<HTMLButtonElement>('#workbench-chat-route .chat-new-chat-btn')
            ?.click();
        }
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
  }, [fullscreen, activity?.pending, reconnecting, changeZoom, model, openChatView, statusOpen]);
  const failureProvider =
    providerFailure?.provider ??
    activeChatModel?.provider ??
    destination?.provider ??
    'openai_compatible';
  const chatModelUnavailable = active === 'chat' && activeChatModel?.status === 'unavailable';
  const chatModelChecking = active === 'chat' && activeChatModel?.status === 'checking';
  const chatModelUnverified = active === 'chat' && activeChatModel?.status === 'unverified';
  const popoverModelName =
    active === 'chat' && activeChatModel?.status === 'ready'
      ? activeChatModel.modelName
      : modelDisplayName;
  const popoverProvider =
    active === 'chat' && activeChatModel?.status === 'ready'
      ? activeChatModel.provider
      : destination?.provider;
  const popoverCompatibleBaseUrl = useMemo(() => {
    if (popoverProvider !== 'openai_compatible') return undefined;
    const stateUrl = modelsReadiness?.provider_states?.find((entry) =>
      providersSame(entry.provider, 'openai_compatible'),
    )?.base_url;
    if (stateUrl) return stateUrl;
    return destination?.provider === 'openai_compatible'
      ? (destination.base_url ?? undefined)
      : undefined;
  }, [
    destination?.base_url,
    destination?.provider,
    modelsReadiness?.provider_states,
    popoverProvider,
  ]);
  const popoverRecipient =
    popoverProvider && popoverModelName ? providerNames[popoverProvider] : undefined;
  const onboardingMounted = onboardingLatched && !model && !reconnecting;
  const onboardingActive = onboardingMounted && !browsingChatsWithoutModel;
  const hasExistingProfile =
    destination?.needs === 'openai_key' ||
    Boolean(destination?.provider) ||
    hadModelInSession ||
    hasPersistedChats;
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
            : providerFailure?.kind === 'offline'
              ? 'Offline'
              : providerFailure
                ? 'Check model'
                : model
                  ? 'Ready'
                  : 'No model';
  const stateTone =
    stateLabel === 'Ready'
      ? 'success'
      : stateLabel === 'Offline' || stateLabel === 'Check model'
        ? 'error'
        : 'warning';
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
      {/* Outside the route containers so transitions are announced while a route is hidden. */}
      <div id="desktop-server-announcer" role="status" aria-live="polite" aria-atomic="true">
        {pairedServers.announcement}
      </div>
      <button
        type="button"
        id="desktop-skip-message"
        className="btn btn-secondary"
        onClick={() => {
          if (onboardingActive) {
            openChatView({ showOnboarding: true });
            focusOnboardingControl();
          } else {
            setActive('chat');
            setFocusComposerRequest((value) => value + 1);
          }
        }}
      >
        {onboardingActive && active === 'chat' ? 'Skip to model setup' : 'Skip to message'}
      </button>
      <div id="workbench-shell-stack" data-tauri-drag-region>
        <nav
          id="workbench-topnav"
          className="topnav"
          aria-label="Ragtime"
          hidden={fullscreen && !onboardingActive}
          data-tauri-drag-region="deep"
        >
          <span className="topnav-brand">
            Ragtime
            {lifecycle.version && <span className="topnav-version">{lifecycle.version}</span>}
          </span>
          <select
            id="desktop-view-switcher"
            aria-label="Current view"
            value={active}
            onChange={(event) => {
              const view = event.target.value as DesktopView;
              setStatusOpen(false);
              if (view === 'tools') setVisitedTools(true);
              if (view === 'chat') openChatView();
              else setActive(view);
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
                  if (view === 'chat') openChatView();
                  else setActive(view);
                }}
              >
                {labels[view]}
              </button>
            ))}
          </div>
          <div className="topnav-actions" data-workbench-surface="topnav-actions">
            {updateVersion && (
              <button
                type="button"
                className="btn btn-primary btn-sm"
                id="desktop-update-chip"
                aria-haspopup="dialog"
                aria-controls="desktop-status-popover"
                onClick={pinStatus}
              >
                Update {updateVersion}
              </button>
            )}
            <button
              type="button"
              id="desktop-status-chip"
              data-tone={stateTone}
              aria-label={stateLabel}
              aria-haspopup="dialog"
              onPointerEnter={enterStatus}
              onPointerLeave={leaveStatus}
              onClick={toggleStatus}
              aria-expanded={Boolean(statusOpen)}
              aria-controls="desktop-status-popover"
            />
            <aside
              id="desktop-status-popover"
              className="card"
              role="dialog"
              aria-labelledby="desktop-status-popover-title"
              hidden={!statusOpen}
              tabIndex={-1}
              data-tauri-drag-region="false"
              onPointerEnter={enterStatusPopover}
              onPointerLeave={leaveStatus}
              onPointerDown={pinStatus}
              onFocus={pinStatus}
            >
              <strong id="desktop-status-popover-title">Ragtime Desktop {lifecycle.version}</strong>
              <span id="desktop-status-state">
                {reconnecting
                  ? 'Reconnecting to local storage. Your draft stays here.'
                  : stateLabel === 'Ready'
                    ? 'Local service ready.'
                    : `Status: ${stateLabel}`}
              </span>
              {!reconnecting && activity?.chat && <span>Chat in progress</span>}
              {chatModelUnavailable ? (
                <>
                  <span>This chat&apos;s model is unavailable.</span>
                  {modelDisplayName && <span>Default model: {modelDisplayName}</span>}
                </>
              ) : chatModelChecking ? (
                <>
                  <span>Checking this chat&apos;s model…</span>
                  {modelDisplayName && <span>Default model: {modelDisplayName}</span>}
                </>
              ) : chatModelUnverified ? (
                <>
                  <span>Could not verify this chat&apos;s model.</span>
                  {modelDisplayName && <span>Default model: {modelDisplayName}</span>}
                </>
              ) : (
                <>
                  <span>
                    {popoverModelName
                      ? `Model: ${popoverModelName}`
                      : 'Choose a model to start chatting.'}
                  </span>
                  {popoverRecipient && <span>Messages go to: {popoverRecipient}</span>}
                  {popoverProvider === 'openai_compatible' && popoverCompatibleBaseUrl && (
                    <span>Address: {popoverCompatibleBaseUrl}</span>
                  )}
                  {popoverRecipient && <span>Model availability is checked when you send.</span>}
                </>
              )}
              <span>History is stored on this computer.</span>
              {pairedServers.servers.length > 0 && (
                <span id="desktop-status-server">
                  {`Server tools: ${pairedServersSummary(pairedServers.servers)}`}
                </span>
              )}
              <button
                type="button"
                className="btn btn-sm btn-secondary"
                style={{ justifySelf: 'start' }}
                onClick={() => {
                  setStatusOpen(false);
                  setSettingsVisited(true);
                  setActive('settings');
                  setSettingsFocusRequest((value) => value + 1);
                }}
              >
                Settings
              </button>
              <DesktopUpdates
                checkRequest={checkRequest}
                onAvailable={setUpdateVersion}
                onBusyChange={setUpdateBusy}
                disabled={transferBusy}
              />
            </aside>
          </div>
        </nav>
        {(notice || providerFailure) && (
          <div id="desktop-notice-slot" role={providerFailure ? 'alert' : 'status'}>
            <span>
              {providerFailure
                ? providerFailureMessage(providerFailure.kind, failureProvider)
                : notice}
            </span>
            {providerFailure && (
              <button
                type="button"
                className="btn btn-sm btn-secondary"
                onClick={() => {
                  setSettingsVisited(true);
                  setActive('settings');
                  setSettingsRequest((previous) => ({
                    id: 'llm-providers',
                    request: (previous?.request ?? 0) + 1,
                  }));
                  setProviderFocusRequest({
                    provider: failureProvider,
                    kind: providerFailure.kind,
                    request: ++providerFocusSeq.current,
                  });
                }}
              >
                AI Models settings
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
          {onboardingMounted && (
            <div
              id="workbench-onboarding-route"
              hidden={!chatRouteActive || !onboardingActive}
              data-workbench-route-root="onboarding"
            >
              <DesktopOnboardingPage
                key={activity?.launch_id}
                initial={destination}
                hasExistingProfile={hasExistingProfile}
                onConnected={connected}
                onDisconnected={refreshSelection}
                onOpenBackupRestore={() => {
                  setSettingsVisited(true);
                  setActive('settings');
                  setSettingsRequest((previous) => ({
                    id: 'data',
                    request: (previous?.request ?? 0) + 1,
                  }));
                  focusSettingsSection('data');
                }}
                onViewExistingChats={() => {
                  setBrowsingChatsWithoutModel(true);
                  setFocusComposerRequest((value) => value + 1);
                }}
              />
            </div>
          )}
          <div
            id="workbench-chat-route"
            hidden={!chatRouteActive || onboardingActive}
            data-workbench-route-root="chat"
            className={`chat-page-container${fullscreen ? ' chat-page-fullscreen' : ''}`}
          >
            <ChatPanel
              key={JSON.stringify(activity?.locked ?? [])}
              desktop
              onOpenDesktopTools={() => {
                setVisitedTools(true);
                setActive('tools');
              }}
              onOpenDesktopIndexer={() => setActive('indexer')}
              onOpenDesktopPairedServers={(serverId) =>
                openPairedServersSettings(serverId, 'reauth')
              }
              desktopRefreshingServerIds={pairedServers.refreshingIds}
              desktopServerRefreshErrors={pairedServers.refreshErrors}
              onRefreshDesktopPairedServer={(serverId) => void pairedServers.refresh(serverId)}
              desktopRouteActive={chatInteractive && !onboardingActive}
              focusComposerRequest={focusComposerRequest}
              onHasPersistedChatsChange={reportPersistedChats}
              currentUser={owner}
              personalOnly
              desktopReconnecting={reconnecting}
              desktopLaunchId={activity?.launch_id}
              pasteShortcut={profile.platform === 'darwin' ? '⌘V' : 'Ctrl+V'}
              onDesktopProviderError={handleDesktopProviderError}
              onDesktopActiveModelChange={setActiveChatModel}
              activeProviderModel={modelDisplayName}
              initialConversationId={initial}
              onActiveConversationChange={remember}
              onFullscreenChange={setFullscreen}
              needsModel={!model}
              onOpenModelSetup={() => {
                openChatView({ showOnboarding: true });
                focusOnboardingControl();
              }}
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
              key={activity?.launch_id ? `tools:${activity.launch_id}` : 'tools'}
              hidden={active !== 'tools'}
              data-workbench-route-root="tools"
            >
              <ToolsPanel
                capabilities={desktopToolsCapabilities}
                currentUser={owner}
                onOpenIndexer={() => setActive('indexer')}
                onToolsChanged={() =>
                  window.dispatchEvent(new Event('ragtime-desktop-tools-changed'))
                }
              />
              <DesktopPairedToolsPanels
                servers={pairedServers.servers}
                refreshingIds={pairedServers.refreshingIds}
                refreshErrors={pairedServers.refreshErrors}
                onRefresh={(id) => void pairedServers.refresh(id)}
                onOpenSettings={(serverId) => openPairedServersSettings(serverId, 'manage')}
                onReauthenticate={(server) => openPairedServersSettings(server.id, 'reauth')}
              />
              {profile.capabilities.includes('mcp') && (
                <section id="desktop-tools-mcp" className="card" data-tools-panel="mcp">
                  <div className="card-header">
                    <h2>MCP servers</h2>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => {
                        setSettingsVisited(true);
                        setActive('settings');
                        setSettingsRequest((previous) => ({
                          id: 'mcp-servers',
                          request: (previous?.request ?? 0) + 1,
                        }));
                      }}
                    >
                      Manage MCP servers
                    </button>
                  </div>
                  <p className="fieldset-help">
                    Connect external MCP servers with OAuth or local commands in Settings. Enable
                    configured tools per chat using the wrench button in the chat composer. To use
                    tools from a Ragtime server,{' '}
                    <button
                      type="button"
                      className="btn-link"
                      onClick={() => openPairedServersSettings()}
                    >
                      pair it in Settings
                    </button>
                    .
                  </p>
                </section>
              )}
              {profile.platform === 'win32' && profile.toolModes.includes('solidworks') && (
                <DesktopEngineering />
              )}
            </div>
          )}
          {settingsVisited && (
            <div
              id="workbench-settings-route"
              key={activity?.launch_id ? `settings:${activity.launch_id}` : 'settings'}
              hidden={!settingsActive}
              data-workbench-route-root="settings"
            >
              <DesktopSettings
                requestedSection={settingsRequest}
                sections={{
                  'llm-providers': {
                    status: model ? (
                      <span className="desktop-ai-models-status">
                        <span>
                          Default: <strong>{modelDisplayName}</strong>
                        </span>
                        {recipient && (
                          <>
                            {' '}
                            <span>{recipient}</span>
                          </>
                        )}
                      </span>
                    ) : undefined,
                    content: (
                      <div id="desktop-provider-settings">
                        {settingsActive && (
                          <DesktopAiModels
                            key={activity?.launch_id}
                            initial={destination}
                            providerFailure={
                              providerFailure
                                ? { kind: providerFailure.kind, provider: failureProvider }
                                : null
                            }
                            focusRequest={providerFocusRequest}
                            catalogRevision={catalogRevision}
                            onCatalogMutated={handleCatalogMutated}
                            preferencesQueue={preferencesQueue}
                            onFocusRequestHandled={() => setProviderFocusRequest(undefined)}
                            onboardingActive={onboardingMounted}
                            onContinueSetup={() => {
                              openChatView({ showOnboarding: true });
                              focusOnboardingControl();
                            }}
                            onConnected={connected}
                            onSelectionChanged={refreshSelection}
                          />
                        )}
                      </div>
                    ),
                  },
                  'ragtime-server': {
                    status:
                      pairedServers.servers.length > 0 ? (
                        <span>
                          {pairedServers.servers.length === 1 ? (
                            <span className="paired-server-host">
                              {pairedServers.servers[0].host}
                            </span>
                          ) : (
                            `${pairedServers.servers.length} paired`
                          )}
                        </span>
                      ) : undefined,
                    content: (
                      <DesktopPairedServers
                        servers={pairedServers.servers}
                        loading={pairedServers.loading}
                        loadError={pairedServers.loadError}
                        onReload={() => void pairedServers.reload()}
                        focusServerRequest={pairedServerFocus}
                        onConnect={pairedServers.connect}
                        onCancelConnect={pairedServers.cancelConnect}
                        onRefresh={pairedServers.refresh}
                        onUnpair={pairedServers.unpair}
                        refreshingIds={pairedServers.refreshingIds}
                        refreshErrors={pairedServers.refreshErrors}
                      />
                    ),
                  },
                  'mcp-servers': {
                    content: profile.capabilities.includes('mcp') ? (
                      <DesktopMcpServers />
                    ) : (
                      <p className="muted">MCP servers are not available in this app.</p>
                    ),
                  },
                  appearance: {
                    content: (
                      <DesktopAppearance
                        theme={theme}
                        mode={mode}
                        zoom={zoom}
                        onThemeChange={(value) => {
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
                        onModeChange={(value) => {
                          setMode(value);
                          setColorMode(value);
                        }}
                        onZoomChange={changeZoom}
                      />
                    ),
                  },
                  startup: { content: <DesktopStartup startup={startup} /> },
                  'agent-behavior': { content: <DesktopAgentBehavior /> },
                  data: {
                    content: <DesktopData disabled={updateBusy} onBusyChange={setTransferBusy} />,
                  },
                  help: {
                    content: (
                      <DesktopSupport
                        version={lifecycle.version ?? ''}
                        platform={lifecycle.platform ?? profile.platform}
                        recovered={lifecycle.recovered}
                        recoveries={lifecycle.recoveries}
                        step={reconnecting ? 'reconnecting' : 'ready'}
                      />
                    ),
                  },
                }}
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
