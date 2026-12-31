import { useLayoutEffect, useRef, useState } from 'react';
import { Check, ChevronDown } from 'lucide-react';
import {
  desktopProviderGroupLabels,
  desktopProviderGroups,
  desktopProviderIds,
  type Provider,
  type DesktopProviderGroup,
} from '@/desktopProviders';
import {
  DesktopProviderSignIn,
  type DesktopSignInProvider,
} from './settings/DesktopProviderSignIn';
import {
  defaultAddresses,
  providerHelp,
  providerLabel,
  privacyNote,
  safeEndpointSummary,
  useDesktopProviderConnection,
  type ConnectionProblem as Problem,
  type ConnectionTarget as Target,
  type ProviderDestination,
} from './settings/desktopProviderConnection';
export type { ProviderDestination } from './settings/desktopProviderConnection';
import { ModelSelector } from './ModelSelector';
import '../styles/desktop-model-setup.css';

type SetupStep = 'provider' | 'connect' | 'model';
type StepState = 'current' | 'done' | 'upcoming';
type StepTriggerProps = {
  step: SetupStep;
  state: StepState;
  title: string;
  summary: React.ReactNode;
  action: string;
  canOpen: boolean;
};

function resolveErrorForControls(
  problem: Problem,
  hasList: boolean,
): { step: SetupStep; target: Target } {
  const target = problem.target;
  if (!hasList)
    return {
      step: 'connect',
      target: !target || ['model', 'size', 'save'].includes(target) ? 'check' : target,
    };
  if (target && ['key', 'url', 'check', 'switch-openai'].includes(target))
    return { step: 'connect', target };
  return { step: 'model', target: target ?? 'save' };
}

function focusControl(id: string) {
  const control = document.getElementById(id);
  control?.focus();
  control?.scrollIntoView?.({ block: 'nearest' });
}

export function DesktopModelSetup({
  initial,
  onConnected,
  onDisconnected,
}: {
  initial?: ProviderDestination;
  onConnected: (displayName: string, destination: ProviderDestination) => void;
  /** Called after a subscription sign-in is disconnected from its sign-in panel. */
  onDisconnected?: () => void;
}) {
  const [expandedStep, setExpandedStep] = useState<SetupStep>(
    initial?.provider ? 'connect' : 'provider',
  );
  const actionLabel = 'Connect';
  const busyActionLabel = 'Connecting…';
  const {
    provider,
    url,
    key,
    list,
    readyModelCount,
    missingContextCount,
    model,
    size,
    error,
    saved,
    pending,
    signInPromptOpen,
    hosted,
    local,
    subscription,
    subscriptionReady,
    acceptsKey,
    name,
    address,
    hasKey,
    recovery,
    selected,
    needsSize,
    status,
    saving,
    setKey,
    setModel,
    setSize,
    setError,
    setSaved,
    resetResults,
    changeEndpoint,
    submit,
    handleSignInReadiness,
    handleAuthPromptChange,
    triggerAutoDiscover,
    switchToOpenAi,
  } = useDesktopProviderConnection({
    initial,
    actionLabel,
    busyActionLabel,
    onDiscovered: (_result, problem) => {
      pendingFocusModelRef.current = !problem;
      setExpandedStep('model');
    },
    onError: (problem, hasList) => {
      const { step, target } = resolveErrorForControls(problem, hasList);
      pendingErrorFocusRef.current = true;
      setError({ ...problem, target });
      setExpandedStep(step);
    },
    onSignInNotReady: () => setExpandedStep((step) => (step === 'model' ? 'connect' : step)),
    onSaved: ({ displayName, destination }) => {
      setSaved('');
      setExpandedStep('connect');
      onConnected(displayName, destination);
    },
  });
  const keyNoteId = recovery ? 'desktop-provider-recovery' : 'desktop-key-note';
  const browsingSelectRef = useRef(false);
  const pendingFocusModelRef = useRef(false);
  const pendingErrorFocusRef = useRef(false);
  const pendingDiscoveryFocusRef = useRef(false);
  const stepFocusRef = useRef<SetupStep | null>(null);
  function openStep(step: SetupStep) {
    stepFocusRef.current = step;
    setExpandedStep(step);
  }
  useLayoutEffect(() => {
    if (stepFocusRef.current !== expandedStep) return;
    stepFocusRef.current = null;
    focusControl(`desktop-setup-step-${expandedStep}-trigger`);
  }, [expandedStep]);
  useLayoutEffect(() => {
    if (pending === 'check' && pendingDiscoveryFocusRef.current) {
      pendingDiscoveryFocusRef.current = false;
      focusControl('desktop-provider-check');
    }
  }, [pending]);
  useLayoutEffect(() => {
    if (list && expandedStep === 'model' && pendingFocusModelRef.current) {
      pendingFocusModelRef.current = false;
      focusControl('desktop-model');
    }
  }, [list, expandedStep]);
  useLayoutEffect(() => {
    if (!error?.target || !pendingErrorFocusRef.current) return;
    const targetStep = ['model', 'size', 'save'].includes(error.target) ? 'model' : 'connect';
    if (expandedStep !== targetStep) return;
    pendingErrorFocusRef.current = false;
    const target = error.target;
    focusControl(
      target === 'model'
        ? 'desktop-model'
        : target === 'size'
          ? 'desktop-context-size'
          : `desktop-provider-${target}`,
    );
  }, [error, expandedStep]);
  useLayoutEffect(() => {
    if (saved) focusControl('desktop-provider-saved');
  }, [saved]);

  function field(target: Target, description?: string) {
    const invalid = error?.target === target;
    return {
      'aria-invalid': invalid || undefined,
      'aria-describedby': invalid
        ? [description, 'desktop-provider-error'].filter(Boolean).join(' ')
        : description,
    };
  }
  const errorTarget = error?.target;
  function feedback(target: Target) {
    if (!error || errorTarget !== target) return null;
    return (
      <p role="alert" id="desktop-provider-error">
        <span id={target === 'size' ? 'desktop-context-size-error' : undefined}>
          {error.message}
        </span>
      </p>
    );
  }
  const providerExpanded = expandedStep === 'provider';
  const connectExpanded = expandedStep === 'connect';
  const modelExpanded = expandedStep === 'model';
  const providerState = !provider || providerExpanded ? 'current' : 'done';
  const connectState = !provider
    ? 'upcoming'
    : connectExpanded
      ? 'current'
      : list
        ? 'done'
        : 'upcoming';
  const modelState: StepState = list && modelExpanded ? 'current' : 'upcoming';
  const trigger = ({ step, state, title, summary, action, canOpen }: StepTriggerProps) => (
    <button
      id={`desktop-setup-step-${step}-trigger`}
      type="button"
      className="desktop-setup-step-trigger"
      aria-expanded={expandedStep === step}
      aria-controls={
        step === 'provider' || (step === 'connect' && provider) || (step === 'model' && list)
          ? `desktop-setup-step-${step}-body`
          : undefined
      }
      aria-current={state === 'current' ? 'step' : undefined}
      aria-disabled={expandedStep === step || undefined}
      disabled={!canOpen || saving}
      onClick={() => {
        if (expandedStep !== step) setExpandedStep(step);
      }}
    >
      <span className="desktop-setup-step-marker" aria-hidden="true">
        {state === 'done' ? (
          <Check size={14} />
        ) : step === 'provider' ? (
          '1'
        ) : step === 'connect' ? (
          '2'
        ) : (
          '3'
        )}
      </span>
      <span className="desktop-setup-step-label">
        {state === 'done' && <span className="rc-visually-hidden">Completed: </span>}
        <strong className="desktop-setup-step-title">{title}</strong>
        {summary}
      </span>
      <span className="desktop-setup-step-action">
        {action}
        {expandedStep !== step && canOpen && (
          <ChevronDown aria-hidden="true" className="desktop-setup-step-chevron" size={16} />
        )}
      </span>
    </button>
  );
  const providerSummary =
    !providerExpanded && provider ? (
      <span className="desktop-setup-summary">
        {providerLabel(provider)}{' '}
        <span className="desktop-provider-group-badge">
          {desktopProviderGroupLabels[desktopProviderGroups[provider]]}
        </span>
      </span>
    ) : null;
  const connectTitle =
    !connectExpanded && list
      ? 'Connection'
      : !provider
        ? 'Connect to the provider'
        : hosted
          ? 'Add your API key'
          : provider === 'openai_compatible'
            ? 'Enter the server address'
            : subscription
              ? 'Sign in'
              : 'Check the address';
  const connectSummary =
    !connectExpanded && provider && list ? (
      <span className="desktop-setup-summary">
        {hosted ? (
          key.trim() ? (
            'API key entered'
          ) : hasKey ? (
            'Saved API key'
          ) : (
            'Credentials'
          )
        ) : subscription ? (
          'Signed in'
        ) : (
          <>
            <span className="desktop-setup-summary-mono">{safeEndpointSummary(address)}</span>
            {acceptsKey && (key.trim() || hasKey) && (
              <span className="desktop-provider-group-badge">
                {key.trim() ? 'API key entered' : 'Saved key'}
              </span>
            )}
          </>
        )}
      </span>
    ) : null;
  const modelSummary =
    !modelExpanded && selected ? (
      <span className="desktop-setup-summary-value">{selected.name}</span>
    ) : null;
  const selectorModels = (list?.models ?? []).map((item) => ({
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
  }));
  return (
    <section
      id="desktop-connect-model"
      data-setup-context="onboarding"
      aria-labelledby="desktop-onboarding-title"
    >
      <ol id="desktop-setup-steps" className="desktop-setup-steps">
        <li id="desktop-setup-step-provider" data-step-state={providerState}>
          {trigger({
            step: 'provider',
            state: providerState,
            title: providerExpanded || !provider ? 'Choose a provider' : 'Provider',
            summary: providerSummary,
            action: !providerExpanded && provider ? 'Change' : '',
            canOpen: true,
          })}
          <div
            id="desktop-setup-step-provider-body"
            className="desktop-setup-step-body"
            hidden={!providerExpanded}
          >
            <div className="form-group">
              <label htmlFor="desktop-provider-select">Model provider</label>
              <select
                id="desktop-provider-select"
                value={provider}
                disabled={saving}
                autoFocus={!recovery && !initial?.provider}
                onPointerDown={() => {
                  browsingSelectRef.current = false;
                }}
                onMouseDown={() => {
                  browsingSelectRef.current = false;
                }}
                onBlur={() => {
                  browsingSelectRef.current = false;
                }}
                onKeyDown={(event) => {
                  if (
                    ['ArrowDown', 'ArrowUp', 'Home', 'End', 'PageUp', 'PageDown'].includes(
                      event.key,
                    )
                  )
                    browsingSelectRef.current = true;
                  if (event.key === 'Enter' && provider && providerExpanded) {
                    event.preventDefault();
                    browsingSelectRef.current = false;
                    openStep('connect');
                  }
                }}
                onChange={(event) => {
                  const next = event.target.value as Provider;
                  changeEndpoint(
                    next,
                    initial?.provider === next
                      ? (initial.base_url ?? '')
                      : (defaultAddresses[next] ?? ''),
                  );
                  if (!browsingSelectRef.current) openStep('connect');
                }}
              >
                <option value="" disabled>
                  Choose a provider…
                </option>
                {(['api_key', 'local', 'subscription'] as DesktopProviderGroup[]).map((group) => (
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
            {provider && (
              <>
                <div className="desktop-provider-meta">
                  <span className="desktop-provider-group-badge">
                    {desktopProviderGroupLabels[desktopProviderGroups[provider]]}
                  </span>
                  <span id="desktop-provider-help">{providerHelp[provider]}</span>
                </div>
                <div className="desktop-setup-actions">
                  <button
                    type="button"
                    className="btn btn-sm btn-primary desktop-setup-main-action"
                    onClick={() => openStep('connect')}
                  >
                    Continue with {providerLabel(provider)}
                  </button>
                </div>
              </>
            )}
          </div>
        </li>
        <li id="desktop-setup-step-connect" data-step-state={connectState}>
          {trigger({
            step: 'connect',
            state: connectState,
            title: connectTitle,
            summary: connectSummary,
            action: !connectExpanded && provider ? (list ? 'Edit' : 'Open') : '',
            canOpen: Boolean(provider),
          })}
          {provider && (
            <div
              id="desktop-setup-step-connect-body"
              className="desktop-setup-step-body"
              hidden={!connectExpanded}
              aria-busy={pending === 'check' || undefined}
            >
              {subscription && (
                <DesktopProviderSignIn
                  provider={provider as DesktopSignInProvider}
                  onConnected={() => {
                    setExpandedStep('connect');
                    pendingDiscoveryFocusRef.current = true;
                    triggerAutoDiscover();
                  }}
                  onReadinessChange={handleSignInReadiness}
                  onDisconnected={onDisconnected}
                  onAuthPromptChange={handleAuthPromptChange}
                />
              )}
              {subscription && <p id="desktop-provider-note">{privacyNote(provider, address)}</p>}
              {(!subscription || subscriptionReady) && (
                <form
                  id="desktop-provider-connection"
                  noValidate
                  onSubmit={(event) => {
                    event.preventDefault();
                    void submit('check');
                  }}
                >
                  {!hosted && !subscription && (
                    <div className="form-group">
                      <label htmlFor="desktop-provider-url">
                        {local ? 'Ollama address' : 'Server address'}
                      </label>
                      <input
                        id="desktop-provider-url"
                        type="url"
                        value={url}
                        disabled={saving}
                        autoComplete="off"
                        spellCheck={false}
                        {...field('url', 'desktop-address-help desktop-provider-note')}
                        onChange={(event) => changeEndpoint(provider, event.target.value)}
                      />
                      <p id="desktop-address-help">
                        {local
                          ? 'Change this only if you run Ollama on another port.'
                          : 'For example http://localhost:1234/v1 for LM Studio, or the address your service gives you.'}
                      </p>
                      {feedback('url')}
                    </div>
                  )}
                  {acceptsKey && (
                    <div className="form-group">
                      <label htmlFor="desktop-provider-key">
                        {hosted ? 'API key' : 'API key (only if the server needs one)'}
                      </label>
                      <input
                        id="desktop-provider-key"
                        type="password"
                        autoComplete="off"
                        value={key}
                        disabled={saving}
                        autoFocus={recovery}
                        {...field('key', keyNoteId)}
                        onChange={(event) => {
                          resetResults();
                          setKey(event.target.value);
                        }}
                      />
                      <p id={keyNoteId}>
                        {recovery
                          ? `Your OpenAI connection moved to the new OpenAI choice. Paste your OpenAI API key to keep using ${initial?.model}. Your chats are safe.`
                          : hasKey
                            ? `A key is saved for ${hosted ? name : 'this server'}. Leave this empty to keep it, or paste a new key to replace it.`
                            : 'Your key is encrypted on this computer and protected by your system key store.'}
                      </p>
                      {feedback('key')}
                    </div>
                  )}
                  {!subscription && (
                    <p id="desktop-provider-note">{privacyNote(provider, address)}</p>
                  )}
                  <button
                    id="desktop-provider-check"
                    type="submit"
                    className={
                      list || errorTarget === 'switch-openai' || signInPromptOpen
                        ? 'btn btn-sm btn-secondary'
                        : 'btn btn-sm btn-primary desktop-setup-main-action'
                    }
                    disabled={saving}
                    aria-disabled={!!pending}
                    {...field('check')}
                  >
                    {pending === 'check' ? 'Finding models…' : 'Show models'}
                  </button>
                  {list && (
                    <button
                      type="button"
                      className={
                        signInPromptOpen ? 'btn btn-sm btn-secondary' : 'btn btn-sm btn-primary'
                      }
                      onClick={() => openStep('model')}
                    >
                      Back to models
                    </button>
                  )}
                  {feedback('check')}
                  {feedback('switch-openai')}
                  {error?.target === 'switch-openai' && (
                    <button
                      type="button"
                      className="btn btn-sm btn-primary desktop-setup-main-action"
                      id="desktop-provider-switch-openai"
                      onClick={() => {
                        switchToOpenAi();
                        setExpandedStep('connect');
                        focusControl('desktop-provider-key');
                      }}
                    >
                      Switch to OpenAI
                    </button>
                  )}
                </form>
              )}
            </div>
          )}
        </li>
        <li id="desktop-setup-step-model" data-step-state={modelState}>
          {trigger({
            step: 'model',
            state: modelState,
            title: 'Choose a model',
            summary: modelSummary,
            action: !modelExpanded && list ? 'Resume' : '',
            canOpen: Boolean(provider && list),
          })}
          <div id="desktop-provider-status" role="status">
            {saved ? '' : status}
          </div>
          {saved && (
            <p tabIndex={-1} id="desktop-provider-saved">
              {saved}
            </p>
          )}
          <div
            id="desktop-setup-step-model-body"
            className="desktop-setup-step-body"
            hidden={!modelExpanded}
            aria-busy={saving || undefined}
          >
            {list && (
              <div id="desktop-model-selection">
                <p>
                  Ragtime adds every model this provider offers. Choose the one new chats start
                  with.
                </p>
                {missingContextCount > 0 && (
                  <p>
                    {readyModelCount} {readyModelCount === 1 ? 'model is' : 'models are'} ready.{' '}
                    {missingContextCount} {missingContextCount === 1 ? 'needs' : 'need'} a context
                    size before you can use {missingContextCount === 1 ? 'it' : 'them'}.
                  </p>
                )}
                <div className="form-group">
                  <label id="desktop-model-label" htmlFor="desktop-model">
                    Default model
                  </label>
                  <ModelSelector
                    variant="full"
                    triggerId="desktop-model"
                    ariaLabelledBy="desktop-model-label"
                    describedBy={error?.target === 'model' ? 'desktop-provider-error' : undefined}
                    invalid={error?.target === 'model'}
                    models={selectorModels}
                    selectedModelId={model}
                    disabled={saving}
                    placeholder="Choose a model"
                    onModelChange={(next) => {
                      setModel(next);
                      setSize('');
                      setError(undefined);
                    }}
                  />
                  {feedback('model')}
                </div>
                {needsSize && (
                  <div className="form-group">
                    <label htmlFor="desktop-context-size">Context size (tokens)</label>
                    <input
                      id="desktop-context-size"
                      type="text"
                      inputMode="numeric"
                      autoComplete="off"
                      value={size}
                      disabled={saving}
                      {...field('size', 'desktop-context-size-help')}
                      onChange={(event) => {
                        setSize(event.target.value);
                        setError(undefined);
                      }}
                    />
                    {feedback('size')}
                    <p id="desktop-context-size-help">
                      {provider === 'openai' ? (
                        <>
                          Ragtime could not look up this model's size. Find{' '}
                          <strong>Context window</strong> on the model's page at
                          platform.openai.com/docs/models and enter it here.
                        </>
                      ) : (
                        <>
                          How much text this model can read at once. Your server did not report it,
                          so Ragtime needs it to keep long chats inside the limit. In LM Studio:
                          open the model's load settings and copy <strong>Context Length</strong>.
                          Use the length it is loaded with, not the largest it supports. In
                          llama.cpp: the <code>--ctx-size</code> (<code>-c</code>) value. For a
                          hosted service: the model's page lists it.
                        </>
                      )}
                    </p>
                  </div>
                )}
                <div id="desktop-provider-actions">
                  <button
                    id="desktop-provider-save"
                    type="button"
                    className="btn btn-sm btn-primary"
                    disabled={!selected || saving}
                    {...field('save')}
                    onClick={() => void submit('save')}
                  >
                    {saving ? busyActionLabel : actionLabel}
                  </button>
                  {feedback('save')}
                </div>
              </div>
            )}
          </div>
        </li>
      </ol>
    </section>
  );
}
