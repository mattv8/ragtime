import { useEffect, useMemo, useRef, useState } from 'react';
import { ModelSelector } from '../ModelSelector';
import type { AvailableModel } from '@/types/api';
import {
  desktopProviderGroupLabels,
  desktopProviderGroups,
  desktopProviderIds,
  type DesktopProviderGroup,
  type Provider,
} from '@/desktopProviders';
import { DesktopProviderSignIn, type DesktopSignInProvider } from './DesktopProviderSignIn';
import {
  defaultAddresses,
  privacyNote,
  providerHelp,
  providerLabel,
  safeEndpointSummary,
  useDesktopProviderConnection,
  validateEndpoint,
  type ProviderDestination,
  type ConnectionTarget,
} from './desktopProviderConnection';

function getCatalogModelRawId(item: AvailableModel): string {
  return item.id.startsWith(`${item.provider}::`)
    ? item.id.slice(item.provider.length + 2)
    : item.id;
}
export interface EditorProviderState {
  provider: Provider;
  baseUrl: string | null;
  configured: boolean;
  connected: boolean;
  available: boolean;
  hasKey: boolean;
}

export type DesktopProviderEditorMode =
  | 'add-provider'
  | 'add-model'
  | 'edit-connection'
  | 'reauthorize';

export interface DesktopProviderEditorProps {
  mode: DesktopProviderEditorMode;
  provider?: Provider;
  initialDestination?: ProviderDestination;
  providerState?: EditorProviderState;
  existingModels: AvailableModel[];
  hasDefaultModel: boolean;
  currentDefaultModel: string | null;
  focusField?: 'key' | 'url' | 'sign-in' | 'select';
  onSaved: (result: {
    displayName: string;
    destination: ProviderDestination;
    becameDefault: boolean;
    message?: string;
    missingContextCount?: number;
  }) => void;
  onCancel: () => void;
  onSwitchToEdit?: (focusField?: 'key' | 'url') => void;
}

const groups: DesktopProviderGroup[] = ['api_key', 'local', 'subscription'];

export function DesktopProviderEditor({
  mode,
  provider: initialProvider,
  initialDestination,
  providerState,
  existingModels,
  hasDefaultModel,
  currentDefaultModel,
  focusField,
  onSaved,
  onCancel,
  onSwitchToEdit,
}: DesktopProviderEditorProps) {
  const [makeDefault, setMakeDefault] = useState(false);
  const [anchor, setAnchor] = useState<string | null>(null);
  const reauthSave = useRef(false);
  const omittedModelSave = useRef(false);
  const reverify = useRef(false);
  const started = useRef(false);
  const focused = useRef(false);
  const editorRef = useRef<HTMLElement>(null);
  const initialId = initialProvider ?? initialDestination?.provider;
  const [selectedProvider, setSelectedProvider] = useState<Provider | ''>(initialId ?? '');
  const initialAddress = providerState?.baseUrl ?? initialDestination?.base_url;
  const safeAddress =
    initialId && initialAddress && validateEndpoint(initialId, initialAddress)
      ? initialAddress
      : initialId
        ? (defaultAddresses[initialId] ?? '')
        : '';
  const connection = useDesktopProviderConnection({
    initial: initialDestination,
    initialProvider: initialId,
    initialUrl: safeAddress,
    savedBaseUrl: providerState?.baseUrl ?? initialDestination?.base_url ?? null,
    hasSavedKey:
      (selectedProvider === providerState?.provider && Boolean(providerState.hasKey)) ||
      (selectedProvider === initialDestination?.provider && Boolean(initialDestination.has_key)),
    actionLabel: (readyCount) =>
      mode === 'add-provider' && readyCount > 0 ? 'Add provider' : 'Save model',
    onError: () => {
      reverify.current = false;
      reauthSave.current = false;
    },
    onDiscovered: (result, problem) => {
      if (!reverify.current || problem) return;
      reverify.current = false;
      const savedIds = new Set(
        existingModels.filter((m) => m.provider === initialId).map(getCatalogModelRawId),
      );
      const defaultBelongs = currentDefaultModel?.startsWith(`${initialId}::`);
      const candidate = defaultBelongs
        ? result.models.find((item) => `${initialId}::${item.id}` === currentDefaultModel)
        : result.models.find(
            (item) =>
              savedIds.has(item.id) && (!result.needs_context_size || item.context_limit != null),
          );
      if (candidate && result.needs_context_size && candidate.context_limit == null) return;
      if (candidate) setAnchor(candidate.id);
    },
    onSaved: (saved) => {
      const { displayName, destination } = saved;
      onSaved({
        displayName,
        destination,
        becameDefault:
          !hasDefaultModel ||
          makeDefault ||
          (!omittedModelSave.current &&
            currentDefaultModel === `${destination.provider}::${destination.model}`),
        message: reauthSave.current
          ? `Reauthorized ${providerLabel(destination.provider)}.`
          : undefined,
        missingContextCount: saved.missingContextCount,
      });
    },
  });
  const {
    provider,
    url,
    key,
    list,
    model,
    size,
    error,
    pending,
    saving,
    hosted,
    subscription,
    subscriptionReady,
    signInPromptOpen,
    acceptsKey,
    hasKey,
    needsSize,
    readyModelCount,
    missingContextCount,
    status,
    changeEndpoint,
    setKey,
    setModel,
    setSize,
    resetResults,
    selectProvider,
    switchToOpenAi,
    discoverModels,
    saveModel,
    handleSignInReadiness,
    handleAuthPromptChange,
    triggerAutoDiscover,
  } = connection;
  const providerModels = useMemo(
    () => existingModels.filter((item) => item.provider === provider),
    [existingModels, provider],
  );
  const selectorModels = useMemo(
    () =>
      list?.models.map((item) => ({
        ...item,
        provider: item.provider ?? provider,
        group: item.group ?? undefined,
        model_provider: item.model_provider ?? undefined,
        model_provider_label: item.model_provider_label ?? undefined,
        model_family: item.model_family ?? undefined,
        display_name: item.display_name ?? undefined,
        selector_label: item.selector_label ?? undefined,
        host_provider_label: item.host_provider_label ?? undefined,
        model_variant: item.model_variant ?? undefined,
      })) ?? [],
    [list, provider],
  );
  const bulkAdd = mode === 'add-provider' && hasDefaultModel && readyModelCount > 0;
  const showPicker = !bulkAdd || makeDefault;
  const defaultOwnedByProvider = Boolean(
    provider && currentDefaultModel?.startsWith(`${provider}::`),
  );
  const canOmitModel =
    mode !== 'add-model' &&
    hasDefaultModel &&
    readyModelCount > 0 &&
    !makeDefault &&
    (mode === 'add-provider' || !defaultOwnedByProvider);
  const defaultMatch = existingModels.find(
    (item) => `${item.provider}::${getCatalogModelRawId(item)}` === currentDefaultModel,
  );
  const resolvedDefaultLabel = defaultMatch
    ? defaultMatch.selector_label || defaultMatch.name
    : currentDefaultModel?.split('::').slice(1).join('::') ||
      currentDefaultModel ||
      'the current model';
  const primarySaveLabel =
    mode === 'add-provider' && readyModelCount > 0 ? 'Add provider' : 'Save model';
  const busySaveLabel = bulkAdd ? 'Adding…' : 'Saving…';
  const chooseOpenAi = error?.target === 'switch-openai';

  useEffect(() => {
    if (mode !== 'add-model' || started.current || !provider) return;
    started.current = true;
    if (subscription) triggerAutoDiscover();
    else void discoverModels();
  }, [mode, provider, subscription, discoverModels, triggerAutoDiscover]);

  useEffect(() => {
    if (!anchor || pending || !list) return;
    setAnchor(null);
    reauthSave.current = true;
    omittedModelSave.current = false;
    void saveModel({
      setDefault: false,
      modelOverride: anchor,
    });
  }, [anchor, pending, list, provider, currentDefaultModel, saveModel]);

  useEffect(() => {
    if (focused.current) return;
    const selector =
      focusField === 'sign-in'
        ? `[id="desktop-provider-sign-in-${provider}"] button`
        : focusField
          ? `#desktop-settings-provider-${focusField}`
          : 'input:not([disabled]), select:not([disabled]), button:not([disabled])';
    const target = editorRef.current?.querySelector<HTMLElement>(selector);
    if (target) {
      target.focus();
      focused.current = true;
      return;
    }
    if (focusField === 'sign-in') return;
    const heading = editorRef.current?.querySelector<HTMLElement>('#desktop-provider-editor-title');
    if (heading) {
      heading.focus();
      focused.current = true;
    }
  });

  const focusedList = useRef<typeof list>(undefined);
  useEffect(() => {
    if (!list?.models.length || focusedList.current === list) return;
    focusedList.current = list;
    document
      .getElementById(showPicker ? 'desktop-settings-model' : 'desktop-settings-provider-save')
      ?.focus();
  }, [list, showPicker]);
  useEffect(() => {
    if (!error) return;
    const id =
      mode === 'add-model' && (error.target === 'key' || error.target === 'url')
        ? 'desktop-settings-edit-connection'
        : error.target === 'switch-openai'
          ? 'desktop-settings-switch-openai'
          : error.target === 'model'
            ? 'desktop-settings-model'
            : error.target === 'size'
              ? 'desktop-settings-context-size'
              : `desktop-settings-provider-${error.target}`;
    document.getElementById(id)?.focus();
  }, [error, mode]);

  function field(target: ConnectionTarget, description?: string) {
    const invalid = error?.target === target;
    return {
      'aria-invalid': invalid || undefined,
      'aria-describedby': invalid
        ? [description, 'desktop-settings-provider-error'].filter(Boolean).join(' ')
        : description,
    };
  }
  function feedback(target: ConnectionTarget) {
    return error?.target === target ? (
      <p role="alert" id="desktop-settings-provider-error">
        {error.message}
      </p>
    ) : null;
  }

  function updateConnection(update: () => void) {
    reverify.current = false;
    setAnchor(null);
    reauthSave.current = false;
    resetResults();
    update();
  }

  return (
    <section
      ref={editorRef}
      id="desktop-provider-editor"
      className="desktop-provider-editor"
      data-editor-mode={mode}
      aria-labelledby="desktop-provider-editor-title"
    >
      <h3 id="desktop-provider-editor-title" tabIndex={-1}>
        {mode === 'add-provider'
          ? 'Add provider'
          : mode === 'add-model'
            ? `Set context size for ${provider ? providerLabel(provider) : ''}`
            : mode === 'reauthorize'
              ? `Sign in to ${provider ? providerLabel(provider) : ''} again`
              : `Edit ${provider ? providerLabel(provider) : ''} connection`}
      </h3>
      <div className="desktop-provider-editor-grid">
        <div data-editor-panel="connection">
          <h4>Connection</h4>
          <form
            id="desktop-settings-provider-connection"
            noValidate
            onSubmit={(event) => {
              event.preventDefault();
              void discoverModels();
            }}
          >
            {mode === 'add-provider' && (
              <div className="form-group">
                <label htmlFor="desktop-settings-provider-select">Model provider</label>
                <select
                  id="desktop-settings-provider-select"
                  value={provider}
                  disabled={saving}
                  onChange={(event) => {
                    reverify.current = false;
                    setAnchor(null);
                    setSelectedProvider(event.target.value as Provider | '');
                    selectProvider(event.target.value as Provider | '');
                  }}
                >
                  <option value="">Choose a provider</option>
                  {groups.map((group) => (
                    <optgroup key={group} label={desktopProviderGroupLabels[group]}>
                      {desktopProviderIds
                        .filter((id) => desktopProviderGroups[id] === group)
                        .map((id) => (
                          <option key={id} value={id}>
                            {providerLabel(id)}
                          </option>
                        ))}
                    </optgroup>
                  ))}
                </select>
              </div>
            )}
            {provider && mode !== 'add-provider' && <p>{providerLabel(provider)}</p>}
            {provider && mode === 'add-model' && (
              <p>
                {url && <code>{safeEndpointSummary(url)}</code>}
                {hasKey && ' Saved API key.'}
              </p>
            )}
            {provider &&
              (mode === 'edit-connection' || mode === 'reauthorize') &&
              providerModels.length > 0 && (
                <p className="desktop-provider-warning">
                  Your {providerModels.length} saved{' '}
                  {providerModels.length === 1 ? 'model' : 'models'} will be rechecked{' '}
                  {mode === 'reauthorize'
                    ? 'after you sign in. Any that are no longer available will be removed.'
                    : 'after changing the key or address. Changing the server address discards the old server’s models.'}
                </p>
              )}
            {provider && mode !== 'add-model' && (
              <>
                <p>{providerHelp[provider]}</p>
                {!subscription && (
                  <>
                    {!hosted && (
                      <div className="form-group">
                        <label htmlFor="desktop-settings-provider-url">Server address</label>
                        <input
                          id="desktop-settings-provider-url"
                          value={url}
                          disabled={saving}
                          {...field('url')}
                          onChange={(event) =>
                            updateConnection(() => changeEndpoint(provider, event.target.value))
                          }
                        />
                        {feedback('url')}
                      </div>
                    )}
                    {acceptsKey && (
                      <div className="form-group">
                        <label htmlFor="desktop-settings-provider-key">API key</label>
                        <input
                          id="desktop-settings-provider-key"
                          type="password"
                          autoComplete="off"
                          value={key}
                          disabled={saving}
                          {...field('key')}
                          onChange={(event) => updateConnection(() => setKey(event.target.value))}
                        />
                        {feedback('key')}
                        {hasKey && <p>Leave empty to keep the saved API key.</p>}
                        {initialDestination?.needs === 'openai_key' && provider === 'openai' && (
                          <p>Enter your OpenAI API key to restore this connection.</p>
                        )}
                      </div>
                    )}
                  </>
                )}
                <p id="desktop-settings-provider-note">{privacyNote(provider, url)}</p>
              </>
            )}
            {provider &&
              !list &&
              (mode !== 'add-model' || !pending) &&
              (!subscription || subscriptionReady) && (
                <button
                  id="desktop-settings-provider-check"
                  type="submit"
                  className={
                    chooseOpenAi || signInPromptOpen
                      ? 'btn btn-sm btn-secondary'
                      : 'btn btn-sm btn-primary'
                  }
                  disabled={Boolean(pending) || (subscription && !subscriptionReady)}
                >
                  Show models
                </button>
              )}
            {chooseOpenAi && (
              <button
                id="desktop-settings-switch-openai"
                type="button"
                className="btn btn-sm btn-primary"
                disabled={saving}
                onClick={() => {
                  setSelectedProvider('openai');
                  switchToOpenAi();
                }}
              >
                Switch to OpenAI
              </button>
            )}
            {(error?.target === 'key' || error?.target === 'url') && mode === 'add-model' && (
              <>
                {onSwitchToEdit && (
                  <button
                    id="desktop-settings-edit-connection"
                    type="button"
                    className="btn btn-sm btn-secondary"
                    disabled={saving}
                    onClick={() => onSwitchToEdit(error.target === 'url' ? 'url' : 'key')}
                  >
                    Edit connection
                  </button>
                )}
              </>
            )}
          </form>
          {provider && subscription && (
            <DesktopProviderSignIn
              provider={provider as DesktopSignInProvider}
              hideDisconnect
              onReadinessChange={handleSignInReadiness}
              onAuthPromptChange={handleAuthPromptChange}
              onConnected={() => {
                if (mode !== 'add-model') reverify.current = mode === 'reauthorize';
                triggerAutoDiscover();
              }}
            />
          )}
        </div>
        <div data-editor-panel="model">
          <h4>Model</h4>
          {!list && <p>Show models to choose one.</p>}
          {status && (saving || !(list && bulkAdd)) && (
            <p role="status">{saving ? busySaveLabel : status}</p>
          )}
          {list && (
            <>
              {mode === 'add-provider' &&
                (bulkAdd ? (
                  <p>
                    {missingContextCount > 0
                      ? `${readyModelCount} ${readyModelCount === 1 ? 'model is' : 'models are'} ready and will be added to chat. ${missingContextCount} ${missingContextCount === 1 ? 'needs' : 'need'} a context size before you can use ${missingContextCount === 1 ? 'it' : 'them'}.`
                      : `All ${readyModelCount} ${readyModelCount === 1 ? 'model' : 'models'} will be added to chat.`}
                    {!makeDefault && ` Your default stays ${resolvedDefaultLabel}.`}
                  </p>
                ) : (
                  !hasDefaultModel && (
                    <p>
                      Ragtime adds every model this provider offers. Choose the one new chats start
                      with.
                      {missingContextCount > 0 &&
                        ` ${missingContextCount} ${missingContextCount === 1 ? 'model needs' : 'models need'} a context size before use.`}
                    </p>
                  )
                ))}
              {showPicker && (
                <>
                  <div className="form-group">
                    <label id="desktop-settings-model-label" htmlFor="desktop-settings-model">
                      {mode === 'add-model' ? 'Model' : 'Default model'}
                    </label>
                    <ModelSelector
                      variant="full"
                      triggerId="desktop-settings-model"
                      ariaLabelledBy="desktop-settings-model-label"
                      describedBy={
                        error?.target === 'model' ? 'desktop-settings-provider-error' : undefined
                      }
                      invalid={error?.target === 'model'}
                      models={selectorModels}
                      selectedModelId={model}
                      onModelChange={(next) => {
                        setModel(next);
                        setSize('');
                      }}
                      disabled={saving}
                      placeholder="Choose a model"
                    />
                    {feedback('model')}
                  </div>
                  {needsSize && (
                    <div className="form-group">
                      <label htmlFor="desktop-settings-context-size">Context size</label>
                      <input
                        id="desktop-settings-context-size"
                        value={size}
                        inputMode="numeric"
                        autoComplete="off"
                        disabled={saving}
                        {...field('size', 'desktop-settings-context-size-help')}
                        onChange={(event) => setSize(event.target.value)}
                      />
                      {feedback('size')}
                      <p id="desktop-settings-context-size-help">
                        Enter the model's context window in tokens.
                      </p>
                    </div>
                  )}
                </>
              )}
              <label htmlFor="desktop-settings-make-default">
                <input
                  id="desktop-settings-make-default"
                  type="checkbox"
                  checked={!hasDefaultModel || makeDefault}
                  disabled={!hasDefaultModel || saving}
                  onChange={(event) => setMakeDefault(event.target.checked)}
                />
                {bulkAdd ? 'Change the default model' : 'Make default for new chats'}
              </label>
              {!hasDefaultModel && <p>Required because no default model is selected yet.</p>}
            </>
          )}
        </div>
      </div>
      {error &&
        (!error.target ||
          !['key', 'url', 'model', 'size'].includes(error.target) ||
          (error.target === 'key' && (!acceptsKey || mode === 'add-model')) ||
          (error.target === 'url' && (mode === 'add-model' || hosted)) ||
          (error.target === 'model' && !list) ||
          (error.target === 'size' && (!list || !needsSize))) && (
          <p id="desktop-settings-provider-error" role="alert">
            {error.target === 'key' && !acceptsKey && provider
              ? `${providerLabel(provider)} rejected this connection as unauthorized. If your server requires an API key, use Other compatible server instead.`
              : error.message}
          </p>
        )}
      <div className="desktop-provider-editor-footer">
        <button
          id="desktop-settings-provider-cancel"
          type="button"
          className="btn btn-sm btn-secondary"
          disabled={saving}
          onClick={() => {
            reverify.current = false;
            resetResults();
            onCancel();
          }}
        >
          Cancel
        </button>
        {list && (
          <button
            id="desktop-settings-provider-save"
            type="button"
            className="btn btn-sm btn-primary"
            disabled={Boolean(pending) || (!canOmitModel && !model)}
            onClick={() => {
              reauthSave.current = false;
              omittedModelSave.current = canOmitModel;
              void saveModel({
                setDefault: !hasDefaultModel || makeDefault,
                omitModel: canOmitModel,
              });
            }}
          >
            {saving ? busySaveLabel : primarySaveLabel}
          </button>
        )}
      </div>
    </section>
  );
}
