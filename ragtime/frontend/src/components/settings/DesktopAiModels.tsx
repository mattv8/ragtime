import { useCallback, useEffect, useRef, useState } from 'react';
import { apiFetch } from '@/api/client';
import type { DesktopProviderError } from '@/components/ChatPanel';
import { useAvailableModels } from '@/contexts/AvailableModelsContext';
import { desktopProviderGroups, type Provider } from '@/desktopProviders';
import { toScopedModelIdentifier } from '@/utils/modelSelection';
import type { AvailableModel } from '@/types';
import {
  parseDesktopCatalog,
  createPreferenceSaveQueue,
  publishCatalogToQueue,
  runSerializedCatalogMutation,
  type CatalogData,
  type CatalogProviderState,
  type PreferenceSaveQueue,
} from './desktopModelPreferences';
import { DesktopChatModels } from './DesktopChatModels';
import { DesktopProviderEditor, type DesktopProviderEditorMode } from './DesktopProviderEditor';
import { providerLabel, type ProviderDestination } from './desktopProviderConnection';
import './DesktopAiModels.css';

export interface DesktopProviderFocusRequest {
  provider: Provider;
  kind: DesktopProviderError;
  request: number;
}
export interface DesktopAiModelsProps {
  initial?: ProviderDestination;
  onboardingActive?: boolean;
  onContinueSetup?: () => void;
  providerFailure?: { kind: DesktopProviderError; provider?: Provider } | null;
  focusRequest?: DesktopProviderFocusRequest;
  catalogRevision?: number;
  onCatalogMutated?: () => void;
  preferencesQueue?: PreferenceSaveQueue;
  onFocusRequestHandled?: () => void;
  onConnected: (displayName: string, destination: ProviderDestination) => void;
  onSelectionChanged?: () => void;
}
type Editor = {
  mode: DesktopProviderEditorMode;
  provider?: Provider;
  focusField?: 'key' | 'url' | 'sign-in' | 'select';
  initialDestination?: ProviderDestination;
  state?: CatalogProviderState;
};
const contextProviders: Provider[] = [
  'openai_compatible',
  'llama_cpp',
  'lmstudio',
  'omlx',
  'openai',
];
const REFRESH_TIMEOUT_MS = 20_000;
const CATALOG_LOAD_TIMEOUT_MS = 20_000;

export function DesktopAiModels({
  initial,
  onboardingActive = false,
  onContinueSetup,
  providerFailure,
  focusRequest,
  catalogRevision,
  onCatalogMutated,
  preferencesQueue,
  onFocusRequestHandled,
  onConnected,
  onSelectionChanged,
}: DesktopAiModelsProps) {
  const [catalog, setCatalog] = useState<CatalogData | null>(null);
  const catalogRef = useRef<CatalogData | null>(null);
  const localQueue = useRef(createPreferenceSaveQueue());
  const activeQueue = preferencesQueue ?? localQueue.current;
  const updateCatalog = useCallback((next: CatalogData) => {
    catalogRef.current = next;
    setCatalog(next);
  }, []);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [warning, setWarning] = useState('');
  const [status, setStatus] = useState('');
  const [editor, setEditor] = useState<Editor | null>(null);
  const [confirmDisconnect, setConfirmDisconnect] = useState<Provider | null>(null);
  const [disconnecting, setDisconnecting] = useState(false);
  const [refreshingProvider, setRefreshingProvider] = useState<Provider | null>(null);
  const [missingContextByProvider, setMissingContextByProvider] = useState<
    Partial<Record<Provider, number>>
  >({});
  const generation = useRef(0);
  const mounted = useRef(false);
  const handledRequest = useRef<number | null>(null);
  const initialHandled = useRef(false);
  const focusAfterLoad = useRef<string | null>(null);
  const cancelRef = useRef<HTMLButtonElement>(null);
  const openerId = useRef<string | null>(null);
  const focusFrame = useRef<number | null>(null);
  const scheduleFocus = useCallback((run: () => void) => {
    if (focusFrame.current !== null) cancelAnimationFrame(focusFrame.current);
    focusFrame.current = requestAnimationFrame(() => {
      focusFrame.current = null;
      if (mounted.current) run();
    });
  }, []);
  const { refresh } = useAvailableModels();
  const handleChanged = useCallback(() => {
    refresh(true);
    onSelectionChanged?.();
  }, [refresh, onSelectionChanged]);
  const load = useCallback(async () => {
    const current = ++generation.current;
    if (mounted.current) {
      setLoading(true);
      setError('');
    }
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), CATALOG_LOAD_TIMEOUT_MS);
    const aborted = new Promise<never>((_, reject) => {
      controller.signal.addEventListener(
        'abort',
        () => reject(new DOMException('Catalog load timed out', 'AbortError')),
        { once: true },
      );
    });
    try {
      const response = await Promise.race([
        apiFetch('/desktop/provider/catalog', { signal: controller.signal }),
        aborted,
      ]);
      if (!response.ok) throw new Error('Catalog unavailable');
      const next = parseDesktopCatalog(await Promise.race([response.json(), aborted]));
      if (mounted.current && generation.current === current) {
        if (!activeQueue.mutating && !activeQueue.inFlight)
          publishCatalogToQueue(activeQueue, next);
        updateCatalog(next);
        setLoading(false);
      }
    } catch {
      if (mounted.current && generation.current === current) {
        setError('Providers and models could not be loaded.');
        setLoading(false);
      }
    } finally {
      clearTimeout(timeout);
    }
  }, [activeQueue, updateCatalog]);
  useEffect(() => {
    mounted.current = true;
    void load();
    return () => {
      mounted.current = false;
      if (focusFrame.current !== null) {
        cancelAnimationFrame(focusFrame.current);
        focusFrame.current = null;
      }
    };
  }, [load, catalogRevision]);
  useEffect(() => {
    if (!loading && focusAfterLoad.current) {
      document.querySelector<HTMLElement>(focusAfterLoad.current)?.focus();
      focusAfterLoad.current = null;
    }
  }, [catalog, loading]);
  useEffect(() => {
    if (confirmDisconnect) cancelRef.current?.focus();
  }, [confirmDisconnect]);
  useEffect(() => {
    if (!focusRequest) handledRequest.current = null;
    if (onboardingActive || loading || !catalog) return;
    if (focusRequest && handledRequest.current !== focusRequest.request) {
      handledRequest.current = focusRequest.request;
      initialHandled.current = true;
      const { provider, kind } = focusRequest;
      setStatus('');
      openerId.current = catalog.providerStates.some((item) => item.provider === provider)
        ? `desktop-provider-${kind === 'model_unavailable' ? ((missingContextByProvider[provider] ?? 0) > 0 || contextProviders.includes(provider) ? 'add-model' : 'refresh') : 'edit'}-${provider}`
        : 'desktop-providers-add';
      const state = catalog.providerStates.find((item) => item.provider === provider);
      const subscription = desktopProviderGroups[provider] === 'subscription';
      const local = desktopProviderGroups[provider] === 'local' || provider === 'openai_compatible';
      if (!state)
        setEditor({
          mode: 'add-provider',
          provider,
          focusField: subscription
            ? 'sign-in'
            : kind === 'offline' && local
              ? 'url'
              : local && provider !== 'openai_compatible'
                ? 'url'
                : 'key',
        });
      else if (kind === 'credentials')
        setEditor({
          mode: subscription ? 'reauthorize' : 'edit-connection',
          provider,
          state,
          focusField: subscription ? 'sign-in' : 'key',
        });
      else if (kind === 'offline' && local)
        setEditor({ mode: 'edit-connection', provider, state, focusField: 'url' });
      else if (kind === 'model_unavailable') setEditor({ mode: 'add-model', provider, state });
      else {
        setEditor(null);
        document.querySelector<HTMLElement>(`[data-desktop-provider="${provider}"]`)?.focus();
      }
      onFocusRequestHandled?.();
      return;
    }
    if (!initialHandled.current && initial?.needs === 'openai_key') {
      initialHandled.current = true;
      openerId.current = 'desktop-providers-title';
      setEditor({
        mode: 'edit-connection',
        provider: 'openai',
        state: catalog.providerStates.find((item) => item.provider === 'openai'),
        initialDestination: initial,
        focusField: 'key',
      });
    }
  }, [
    catalog,
    focusRequest,
    initial,
    loading,
    onboardingActive,
    onFocusRequestHandled,
    missingContextByProvider,
  ]);
  function reconcileCatalog() {
    handleChanged();
    if (mounted.current) void load();
    else onCatalogMutated?.();
  }
  async function refreshProvider(provider: Provider) {
    setRefreshingProvider(provider);
    setWarning('');
    setStatus('');
    try {
      await runSerializedCatalogMutation(activeQueue, async () => {
        const controller = new AbortController();
        const timeout = setTimeout(() => controller.abort(), REFRESH_TIMEOUT_MS);
        const aborted = new Promise<never>((_, reject) => {
          controller.signal.addEventListener(
            'abort',
            () => reject(new DOMException('Refresh timed out', 'AbortError')),
            { once: true },
          );
        });
        try {
          const response = await Promise.race([
            apiFetch(`/desktop/provider/${encodeURIComponent(provider)}/refresh`, {
              method: 'POST',
              signal: controller.signal,
            }),
            aborted,
          ]);
          if (!response.ok) throw new Error('Refresh failed');
          handleChanged();
          const body = await Promise.race([response.json(), aborted]);
          const nextCatalog = parseDesktopCatalog(body.catalog);
          publishCatalogToQueue(activeQueue, nextCatalog, { notifySubscriber: true });
          const added = Number(body.added_count) || 0;
          const removed = Number(body.removed_count) || 0;
          const missing = Number(body.missing_context_count) || 0;
          const missingMessage = `${missing} ${missing === 1 ? 'needs' : 'need'} a context size.`;
          catalogRef.current = nextCatalog;
          if (mounted.current) {
            updateCatalog(nextCatalog);
            setMissingContextByProvider((prev) => ({ ...prev, [provider]: missing }));
            setStatus(
              added === 0 && removed === 0
                ? `Models are up to date.${missing ? ` ${missingMessage}` : ''}`
                : [
                    added ? `${added} ${added === 1 ? 'model' : 'models'} added.` : '',
                    removed ? `${removed} no longer available.` : '',
                    missing ? missingMessage : '',
                  ]
                    .filter(Boolean)
                    .join(' '),
            );
          } else onCatalogMutated?.();
        } catch (error) {
          // Reconcile before the queue is released so a queued write built on the old catalog is never sent.
          reconcileCatalog();
          throw error;
        } finally {
          clearTimeout(timeout);
        }
      });
    } catch (error) {
      if (
        typeof error === 'object' &&
        error !== null &&
        'name' in error &&
        error.name === 'AbortError'
      ) {
        if (mounted.current) setWarning('Refreshing models timed out. Reloading saved models.');
      } else if (mounted.current)
        setWarning('Models could not be refreshed. Check your connection and try again.');
    } finally {
      if (mounted.current) {
        setRefreshingProvider(null);
        scheduleFocus(() => {
          if (document.activeElement === document.body)
            document.getElementById(`desktop-provider-refresh-${provider}`)?.focus();
        });
      }
    }
  }
  async function disconnect(provider: Provider) {
    setStatus('');
    setDisconnecting(true);
    try {
      const response = await apiFetch(`/desktop/provider/${encodeURIComponent(provider)}`, {
        method: 'DELETE',
      });
      if (!response.ok) {
        const body = await response.json().catch(() => null);
        if (body?.detail?.code === 'disconnect_partial') {
          handleChanged();
          if (mounted.current) {
            setWarning(body.detail.message || 'The provider was only partially disconnected.');
            setConfirmDisconnect(null);
            focusAfterLoad.current = '#desktop-providers-title';
            void load();
          } else onCatalogMutated?.();
          return;
        }
        throw new Error('Disconnect failed');
      }
      handleChanged();
      if (mounted.current) {
        setConfirmDisconnect(null);
        setMissingContextByProvider((prev) => {
          const next = { ...prev };
          delete next[provider];
          return next;
        });
        setStatus(`Disconnected ${providerLabel(provider)}.`);
        focusAfterLoad.current = '#desktop-providers-title';
        void load();
      } else onCatalogMutated?.();
    } catch {
      if (mounted.current) setWarning('The provider could not be disconnected. Try again.');
    } finally {
      if (mounted.current) setDisconnecting(false);
    }
  }
  const states = [...(catalog?.providerStates ?? [])];
  const allowedSet = new Set(catalog?.allowed ?? []);
  const providerCounts = new Map<string, number>();
  const providerChatCounts = new Map<string, number>();
  const modelsByScopedId = new Map<string, AvailableModel>();
  for (const model of catalog?.models ?? []) {
    modelsByScopedId.set(toScopedModelIdentifier(model), model);
    providerCounts.set(model.provider, (providerCounts.get(model.provider) ?? 0) + 1);
    if (allowedSet.has(toScopedModelIdentifier(model)))
      providerChatCounts.set(model.provider, (providerChatCounts.get(model.provider) ?? 0) + 1);
  }
  if (
    editor?.mode === 'reauthorize' &&
    editor.state &&
    !states.some((state) => state.provider === editor.provider)
  )
    states.push(editor.state);
  return (
    <div id="desktop-ai-models">
      {loading && <p role="status">Loading providers and models…</p>}
      {error && (
        <div className="desktop-ai-models-error" role="alert">
          {error}{' '}
          <button type="button" className="btn btn-sm btn-secondary" onClick={() => void load()}>
            Try again
          </button>
        </div>
      )}
      {catalog && catalog.models.length > 0 && (
        <DesktopChatModels
          catalog={catalog}
          onCatalogUpdated={updateCatalog}
          onChanged={handleChanged}
          refreshBusy={refreshingProvider !== null}
          getLatestCatalog={() => catalogRef.current ?? catalog}
          onReconcileCatalog={reconcileCatalog}
          preferencesQueue={activeQueue}
        />
      )}
      {onboardingActive ? (
        <section id="desktop-setup-pointer" aria-labelledby="desktop-provider-settings-title">
          <h3 id="desktop-provider-settings-title">Connect a model</h3>
          <p>
            {catalog?.models.length
              ? 'Choose a default model above, or open the setup page to connect another provider.'
              : 'Finish connecting your first model on the setup page.'}
          </p>
          <button
            id="desktop-setup-continue"
            type="button"
            className="btn btn-sm btn-primary"
            onClick={onContinueSetup}
          >
            Continue setup
          </button>
        </section>
      ) : (
        <section id="desktop-providers" aria-labelledby="desktop-providers-title">
          <h3 id="desktop-providers-title" tabIndex={-1}>
            Providers
          </h3>
          {warning && (
            <p role="alert" className="desktop-ai-models-error">
              {warning}
            </p>
          )}
          <div id="desktop-providers-list">
            {states.map((state) => {
              const provider = state.provider;
              const label = providerLabel(provider);
              const subscription = desktopProviderGroups[provider] === 'subscription';
              const count = providerCounts.get(provider) ?? 0;
              const inChatCount = providerChatCounts.get(provider) ?? 0;
              const missingCount = missingContextByProvider[provider] ?? 0;
              const selected = editor?.provider === provider || confirmDisconnect === provider;
              const failure = providerFailure?.provider === provider ? providerFailure.kind : null;
              const badge =
                failure === 'credentials'
                  ? subscription
                    ? 'Sign-in rejected'
                    : 'Key rejected'
                  : failure === 'offline'
                    ? 'Not reachable'
                    : failure === 'quota'
                      ? 'Out of credit'
                      : failure === 'rate_limited'
                        ? 'Rate limited'
                        : failure === 'other'
                          ? 'Provider error'
                          : subscription
                            ? 'Sign-in saved'
                            : desktopProviderGroups[provider] === 'local' ||
                                provider === 'openai_compatible'
                              ? 'Address saved'
                              : 'API key saved';
              const next =
                confirmDisconnect === provider
                  ? catalog?.allowed
                      .map((id) => modelsByScopedId.get(id))
                      .find((model) => model && model.provider !== provider)
                  : undefined;
              const remainingModels = catalog?.models.some((model) => model.provider !== provider);
              const isDefault = catalog?.defaultModel?.startsWith(`${provider}::`);
              const promptId = `desktop-disconnect-prompt-${provider}`;
              return (
                <article
                  key={provider}
                  data-desktop-provider={provider}
                  aria-labelledby={`desktop-provider-name-${provider}`}
                  data-selected={selected ? 'true' : undefined}
                  tabIndex={-1}
                >
                  <div className="desktop-provider-head">
                    <strong id={`desktop-provider-name-${provider}`}>{label}</strong>{' '}
                    <span
                      className="desktop-provider-badge"
                      data-tone={
                        failure && failure !== 'rate_limited'
                          ? 'error'
                          : failure === 'rate_limited'
                            ? 'warning'
                            : subscription ||
                                (desktopProviderGroups[provider] === 'api_key' &&
                                  provider !== 'openai_compatible')
                              ? 'success'
                              : 'neutral'
                      }
                    >
                      {badge}
                    </span>
                    {missingCount > 0 && (
                      <span className="desktop-provider-badge" data-tone="warning">
                        {missingCount} {missingCount === 1 ? 'needs' : 'need'} a context size
                      </span>
                    )}
                  </div>
                  <div className="desktop-provider-meta">
                    {state.baseUrl && (
                      <code className="desktop-provider-endpoint">{state.baseUrl}</code>
                    )}
                    <span data-provider-model-count={provider}>
                      {count} {count === 1 ? 'model' : 'models'}
                    </span>
                    <span data-provider-chat-count={provider}>{inChatCount} in chat</span>
                  </div>
                  {confirmDisconnect === provider ? (
                    <div
                      className="desktop-provider-confirm"
                      data-desktop-provider-confirm={provider}
                    >
                      <p id={promptId}>
                        Disconnect {label}?
                        {count > 0 &&
                          ` This removes its ${count} ${count === 1 ? 'model' : 'models'} from Ragtime.`}
                        {isDefault &&
                          (next
                            ? ` ${next.name} will become the default.`
                            : remainingModels
                              ? ' You will need to choose a new default.'
                              : ' You will need to connect another model.')}
                      </p>
                      <button
                        type="button"
                        className="btn btn-sm btn-danger"
                        aria-describedby={promptId}
                        disabled={disconnecting}
                        onClick={() => void disconnect(provider)}
                      >
                        Disconnect {label}
                      </button>
                      <button
                        ref={cancelRef}
                        type="button"
                        className="btn btn-sm btn-secondary"
                        disabled={disconnecting}
                        onClick={() => {
                          setConfirmDisconnect(null);
                          scheduleFocus(() =>
                            document
                              .querySelector<HTMLButtonElement>(
                                `[data-desktop-provider="${provider}"] [data-disconnect]`,
                              )
                              ?.focus(),
                          );
                        }}
                      >
                        Cancel
                      </button>
                    </div>
                  ) : (
                    <div
                      className="desktop-provider-actions"
                      data-desktop-provider-actions={provider}
                    >
                      <button
                        id={`desktop-provider-refresh-${provider}`}
                        type="button"
                        className="btn btn-sm btn-secondary"
                        disabled={!!editor || !!confirmDisconnect || !!refreshingProvider}
                        onClick={() => void refreshProvider(provider)}
                      >
                        {refreshingProvider === provider ? 'Refreshing…' : 'Refresh models'}
                      </button>
                      {(missingCount > 0 || contextProviders.includes(provider)) && (
                        <button
                          id={`desktop-provider-add-model-${provider}`}
                          type="button"
                          className="btn btn-sm btn-secondary"
                          disabled={!!editor || !!confirmDisconnect || !!refreshingProvider}
                          onClick={() => {
                            openerId.current = `desktop-provider-add-model-${provider}`;
                            setStatus('');
                            setEditor({ mode: 'add-model', provider, state });
                          }}
                        >
                          Set context size
                        </button>
                      )}
                      <button
                        id={`desktop-provider-edit-${provider}`}
                        type="button"
                        className="btn btn-sm btn-secondary"
                        disabled={!!editor || !!confirmDisconnect || !!refreshingProvider}
                        onClick={() => {
                          openerId.current = `desktop-provider-edit-${provider}`;
                          setStatus('');
                          setEditor({
                            mode: subscription ? 'reauthorize' : 'edit-connection',
                            provider,
                            state,
                          });
                        }}
                      >
                        {subscription ? 'Sign in again' : 'Edit connection'}
                      </button>
                      <button
                        data-disconnect
                        type="button"
                        className="btn btn-sm btn-danger"
                        disabled={!!editor || !!confirmDisconnect || !!refreshingProvider}
                        onClick={() => {
                          setWarning('');
                          setStatus('');
                          setConfirmDisconnect(provider);
                        }}
                      >
                        Disconnect
                      </button>
                    </div>
                  )}
                </article>
              );
            })}
          </div>
          {editor && catalog && (
            <DesktopProviderEditor
              key={`${editor.mode}-${editor.provider ?? ''}`}
              {...editor}
              providerState={editor.state}
              existingModels={catalog.models}
              hasDefaultModel={!!catalog.defaultModel}
              currentDefaultModel={catalog.defaultModel}
              onCancel={() => {
                setEditor(null);
                scheduleFocus(() => {
                  if (openerId.current) document.getElementById(openerId.current)?.focus();
                });
              }}
              onSwitchToEdit={
                editor.mode === 'add-model'
                  ? (focusField) =>
                      setEditor({
                        ...editor,
                        mode: 'edit-connection',
                        focusField:
                          focusField ??
                          (editor.provider && desktopProviderGroups[editor.provider] === 'local'
                            ? 'url'
                            : 'key'),
                      })
                  : undefined
              }
              onSaved={(result) => {
                if (result.becameDefault) onConnected(result.displayName, result.destination);
                handleChanged();
                if (mounted.current) {
                  if (typeof result.missingContextCount === 'number')
                    setMissingContextByProvider((prev) => ({
                      ...prev,
                      [result.destination.provider]: result.missingContextCount!,
                    }));
                  setEditor(null);
                  setStatus(result.message || `${result.displayName} added.`);
                  focusAfterLoad.current = `[data-desktop-provider="${result.destination.provider}"]`;
                  void load();
                } else onCatalogMutated?.();
              }}
            />
          )}
          {catalog && !editor && !confirmDisconnect && !loading && (
            <>
              {states.length === 0 && <p>No providers yet.</p>}
              <button
                id="desktop-providers-add"
                type="button"
                className="btn btn-sm btn-primary"
                disabled={!!refreshingProvider}
                onClick={() => {
                  openerId.current = 'desktop-providers-add';
                  setStatus('');
                  setEditor({ mode: 'add-provider' });
                }}
              >
                Add provider
              </button>
            </>
          )}
          <div role="status">{status}</div>
        </section>
      )}
    </div>
  );
}
