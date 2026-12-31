import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { Check, ChevronDown } from 'lucide-react';
import { apiFetch } from '@/api/client';
import {
  desktopProviderGroupLabels,
  desktopProviderGroups,
  desktopProviderIds,
  hostedProvider,
  providerNames,
  providerSentenceStart,
  providerSubjects,
  type Provider,
  type DesktopProviderGroup,
} from '@/desktopProviders';
import {
  DesktopProviderSignIn,
  type DesktopSignInProvider,
  type DesktopSignInReadiness,
} from './settings/DesktopProviderSignIn';
import '../styles/desktop-model-setup.css';

export type ProviderDestination = {
  provider: Provider;
  base_url: string | null;
  model?: string;
  has_key?: boolean;
  needs?: 'openai_key' | null;
};
type Model = { id: string; name: string; context_limit: number | null };
type Discovery = { models: Model[]; needs_context_size: boolean };
type Target = 'key' | 'url' | 'check' | 'model' | 'size' | 'save' | 'switch-openai';
type Problem = { message: string; target?: Target };
type SetupStep = 'provider' | 'connect' | 'model';
type StepState = 'current' | 'done' | 'upcoming';
type StepTriggerProps = { step: SetupStep; state: StepState; title: string; summary: React.ReactNode; action: string; canOpen: boolean };

function resolveErrorForControls(problem: Problem, hasList: boolean): { step: SetupStep; target: Target } {
  const target = problem.target;
  if (!hasList) return { step: 'connect', target: !target || ['model', 'size', 'save'].includes(target) ? 'check' : target };
  if (target && ['key', 'url', 'check', 'switch-openai'].includes(target)) return { step: 'connect', target };
  return { step: 'model', target: target ?? 'save' };
}

function safeEndpointSummary(value: string): string {
  try { return new URL(value).origin; } catch { return 'Address set'; }
}

const ollamaAddress = 'http://127.0.0.1:11434';
const defaultAddresses: Partial<Record<Provider, string>> = {
  ollama: ollamaAddress,
  llama_cpp: 'http://127.0.0.1:8080',
  lmstudio: 'http://127.0.0.1:1234',
  omlx: 'http://127.0.0.1:8000',
};
const help: Record<Provider, string> = {
  openai: 'GPT models. Needs an API key from platform.openai.com.',
  anthropic: 'Claude models. Needs an API key from platform.claude.com.',
  ollama: 'Free models that run here. Ollama must be installed and running.',
  openai_compatible: 'Any other server with an OpenAI-style API.',
  openrouter: 'Needs an API key from openrouter.ai.',
  llama_cpp: 'llama.cpp must be running on this computer.',
  lmstudio: 'LM Studio must be running on this computer.',
  omlx: 'oMLX must be running on this computer.',
  github_copilot: 'Sign in with your GitHub Copilot account. No API key needed.',
  openai_codex: 'Sign in with your OpenAI Codex account. No API key needed.',
  claude_code: 'Sign in with your Claude Code account. No API key needed.',
};

function endpoint(provider: Provider, value: string) {
  try {
    const url = new URL(value);
    if (url.username || url.password || url.search || url.hash) return null;
    const loopback = /^(127\.\d+\.\d+\.\d+|localhost|\[::1\])$/.test(url.hostname);
    if (provider === 'ollama' && !loopback) return null;
    if (url.protocol === 'https:' || (loopback && url.protocol === 'http:')) {
      return loopback ? 'local' : 'remote';
    }
  } catch {
    return null;
  }
  return null;
}

function privacyNote(provider: Provider, address: string) {
  switch (provider) {
    case 'openai':
      return "Your messages, and any file text Ragtime adds to them, go to OpenAI under your account. To show model sizes, Ragtime downloads OpenAI's public model list from models.dev. It sends no key, message or model name there.";
    case 'anthropic':
      return 'Your messages, and any file text Ragtime adds to them, go to Anthropic under your account. Ragtime contacts no other service for this.';
    case 'ollama':
      return 'Ragtime sends messages only to Ollama at this address. They stay on this computer unless you choose an Ollama cloud model.';
    case 'openai_compatible':
    case 'llama_cpp':
    case 'lmstudio':
    case 'omlx':
      return endpoint(provider, address) === 'local'
        ? 'Ragtime sends messages only to the server at this address. They stay on this computer unless that server passes them on.'
        : 'Your messages, any file text Ragtime adds to them, and your key go to this server. Only use a server you trust.';
    default:
      return `Your messages and any file text Ragtime adds to them go to ${providerSubjects[provider]} under your account.`;
  }
}

function providerProblem(provider: Provider, code: unknown, options: { actionLabel: string; model?: string }): Problem {
  const { actionLabel, model } = options;
  const hosted = hostedProvider(provider);
  const ollama = provider === 'ollama';
  const name = providerSentenceStart(provider);
  if (desktopProviderGroups[provider] === 'subscription') {
    if (code === 'credentials' || code === 'key_required' || code === 'invalid_settings') {
      return {
        target: 'check',
        message: `${name} could not be verified. Check your sign-in and try again.`,
      };
    }
    if (code === 'unreachable') {
      return {
        target: 'check',
        message: `Ragtime could not reach ${name}. Check your connection and try again.`,
      };
    }
    if (code === 'subscription_unavailable') {
      return {
        target: 'check',
        message: `${name} sign-in needs to be verified before saving. Sign in and try again.`,
      };
    }
  }
  switch (code) {
    case 'key_required':
      return {
        target: 'key',
        message: `Paste your ${hosted ? name : 'server'} API key, then select Show models.`,
      };
    case 'invalid_settings':
      return hosted
        ? {
            target: 'key',
            message: `${name} did not recognize this as an API key. Copy the whole key again from ${hosted.site}.`,
          }
        : {
            target: 'url',
            message: `Ragtime cannot use this address. Check it in ${ollama ? 'Ollama' : 'Server'} address.`,
          };
    case 'choose_openai':
      return {
        target: 'switch-openai',
        message:
          "That is OpenAI's own address. Switch to OpenAI instead; your key moves with you.",
      };
    case 'context_size_required':
      return {
        target: 'size',
        message: `Enter the context size, then select ${actionLabel}.`,
      };
    case 'model_unavailable':
      return {
        target: 'model',
        message: `${model} is no longer available from ${providerSubjects[provider]}. Choose another model, then select ${actionLabel}.`,
      };
    case 'credentials':
      return {
        target: 'key',
        message: hosted
          ? `${name} did not accept this key. Create a new key at ${hosted.keys} and paste it in API key.`
          : 'The server did not accept the key. Paste the correct key in API key.',
      };
    case 'quota':
      return {
        message: hosted
          ? `Your ${name} account has no credit left. Add credit at ${hosted.billing}, then try again.`
          : 'Your account has no credit left. Add credit with your provider, then try again.',
      };
    case 'rate_limited':
      return {
        message: `${name} is receiving too many requests from this key. Wait a minute, then try again.`,
      };
    case 'unreachable':
      if (hosted)
        return {
          target: 'check',
          message: `Ragtime could not reach ${name}. Check this computer's internet connection, then try again.`,
        };
      return ollama
        ? {
            target: 'check',
            message:
              'Ollama is not answering at this address. Start Ollama, then select Show models again.',
          }
        : {
            target: 'url',
            message:
              'No server answered at this address. Check that it is running and the address in Server address is right.',
          };
    case 'provider_error':
      return {
        message: `${name} returned an error. Try again in a moment, or choose another model.`,
      };
    case 'settings_changed':
      return {
        target: 'save',
        message:
          `Not saved. The saved key changed while Ragtime was saving. Select ${actionLabel} to try again.`,
      };
    case 'key_store':
      return {
        target: 'save',
        message:
          `Not saved. Your computer blocked access to its key store. Allow Ragtime when asked, then select ${actionLabel} again.`,
      };
    case 'empty':
      if (hosted)
        return {
          target: 'key',
          message: `${name} offers no chat models to this key. Check the key's project or workspace permissions at ${hosted.site}.`,
        };
      return {
        target: 'check',
        message: ollama
          ? 'Ollama has no models yet. In a terminal run ollama pull llama3.2 (or any model), then select Show models again.'
          : 'The server lists no chat models. Load a model in the server (in LM Studio, load one first), then select Show models again.',
      };
    default:
      return {
        message:
          "Ragtime's local service did not answer. Try again. If it keeps failing, restart Ragtime.",
      };
  }
}

function parseContextSize(value: string) {
  if (!/^(?:\d+|\d{1,3}(?:[ ,_]\d{3})+)$/.test(value)) return null;
  const size = Number(value.replace(/[ ,_]/g, ''));
  return size >= 1024 && size <= 10000000 ? size : null;
}

function focusControl(id: string) {
  const control = document.getElementById(id);
  control?.focus();
  control?.scrollIntoView?.({ block: 'nearest' });
}

export function DesktopModelSetup({
  initial,
  context = 'onboarding',
  onConnected,
  onDisconnected,
}: {
  initial?: ProviderDestination;
  context?: 'onboarding' | 'settings';
  onConnected: (displayName: string, destination: ProviderDestination) => void;
  /** Called after a subscription sign-in is disconnected from its sign-in panel. */
  onDisconnected?: () => void;
}) {
  const [provider, setProvider] = useState<Provider | ''>(initial?.provider ?? '');
  const [expandedStep, setExpandedStep] = useState<SetupStep>(initial?.provider ? 'connect' : 'provider');
  const [url, setUrl] = useState(initial?.base_url ?? '');
  const [key, setKey] = useState('');
  const [list, setList] = useState<Discovery>();
  const [model, setModel] = useState('');
  const [size, setSize] = useState('');
  const [error, setError] = useState<Problem>();
  const [saved, setSaved] = useState('');
  const [pending, setPending] = useState<'check' | 'save' | null>(null);
  // Set only by a live sign-in completing; discovery then runs once the sign-in reports ready.
  const [autoDiscoverProvider, setAutoDiscoverProvider] = useState<Provider | null>(null);
  // Readiness comes only from the sign-in child; it is tagged with its provider so a stale report never applies.
  const [signIn, setSignIn] = useState<DesktopSignInReadiness | null>(null);
  // While a sign-in authorization prompt is open, Show models is secondary so only one primary action shows.
  const [signInPromptOpen, setSignInPromptOpen] = useState(false);
  const isOnboarding = context === 'onboarding';
  const actionLabel = isOnboarding ? 'Connect' : 'Save';
  const busyActionLabel = isOnboarding ? 'Connecting…' : 'Saving…';
  const saving = pending === 'save';
  const hosted = provider ? hostedProvider(provider) : null;
  const local = provider === 'ollama';
  const subscription = !!provider && desktopProviderGroups[provider] === 'subscription';
  const subscriptionReady = subscription && signIn?.provider === provider && signIn.ready === true;
  const acceptsKey = !subscription && !['ollama', 'llama_cpp'].includes(provider);
  const name = provider ? providerSubjects[provider] : '';
  const address = url.trim();
  const sameDestination =
    initial?.provider === provider &&
    (subscription || hosted !== null || address === initial.base_url);
  const hasKey = sameDestination && initial.has_key;
  const recovery = initial?.needs === 'openai_key' && provider === 'openai';
  const keyNoteId = recovery ? 'desktop-provider-recovery' : 'desktop-key-note';
  const selected = list?.models.find((item) => item.id === model);
  const needsSize = list?.needs_context_size && selected?.context_limit === null;
  const request = useRef<AbortController | null>(null);
  const pendingActionRef = useRef<'check' | 'save' | null>(null);
  const browsingSelectRef = useRef(false);
  const pendingFocusModelRef = useRef(false);
  const pendingErrorFocusRef = useRef(false);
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
  useEffect(() => () => request.current?.abort(), []);
  // Stable: the sign-in child keeps its reporter across renders, and each report
  // clears discovery results because the auth identity may have changed.
  const handleSignInReadiness = useCallback((readiness: DesktopSignInReadiness) => {
    request.current?.abort();
    request.current = null;
    pendingActionRef.current = null;
    setPending(null);
    setList(undefined);
    setModel('');
    setSize('');
    setError(undefined);
    setSaved('');
    setSignIn(readiness);
    if (!readiness.ready) {
      setAutoDiscoverProvider(null);
      setExpandedStep((step) => step === 'model' ? 'connect' : step);
    }
  }, []);
  const handleAuthPromptChange = useCallback((open: boolean) => {
    setSignInPromptOpen(open);
    if (open && pendingActionRef.current === 'check') {
      request.current?.abort();
      request.current = null;
      pendingActionRef.current = null;
      setPending(null);
    }
  }, []);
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

  function resetResults() {
    request.current?.abort();
    request.current = null;
    pendingActionRef.current = null;
    setPending(null);
    setList(undefined);
    setModel('');
    setSize('');
    setError(undefined);
    setSaved('');
  }

  function reportError(problem: Problem, hasList: boolean) {
    const { step, target } = resolveErrorForControls(problem, hasList);
    pendingErrorFocusRef.current = true;
    setError({ ...problem, target });
    setExpandedStep(step);
  }

  function changeEndpoint(next: Provider | '', nextUrl: string) {
    resetResults();
    setAutoDiscoverProvider(null);
    setSignIn(null);
    setSignInPromptOpen(false);
    setProvider(next);
    setUrl(nextUrl);
    setKey('');
    if (!next) setExpandedStep('provider');
  }

  function showModels(result: Discovery, problem?: Problem) {
    if (!provider) return;
    if (!result.models.length) {
      setList(undefined);
      setExpandedStep('connect');
      reportError(providerProblem(provider, 'empty', { actionLabel }), false);
      return;
    }
    const previous = sameDestination && result.models.find((item) => item.id === initial.model);
    setList(result);
    pendingFocusModelRef.current = !problem;
    setExpandedStep('model');
    setModel(previous ? previous.id : result.models.length === 1 ? result.models[0].id : '');
    setSize('');
    if (problem) reportError(problem, true);
    else setError(undefined);
  }

  async function submit(action: 'check' | 'save') {
    if (request.current || !provider) return;
    const checking = action === 'check';
    let listPresent = !checking && Boolean(list);
    if (checking) resetResults();
    if (subscription && !subscriptionReady) return;
    if (!subscription && !hosted && !endpoint(provider, address)) {
      reportError({
        target: 'url',
        message: local
          ? 'Ollama must run on this computer. Use an address like http://127.0.0.1:11434.'
          : 'Enter the server address, starting with https://, or http:// for a server on this computer.',
      }, listPresent);
      return;
    }
    if (hosted && !key.trim() && !hasKey) {
      reportError(providerProblem(provider, 'key_required', { actionLabel }), listPresent);
      return;
    }
    const limit = !checking && needsSize ? parseContextSize(size.trim()) : undefined;
    if (limit === null) {
      reportError(
        size.trim()
          ? {
              target: 'size',
              message: 'Enter a whole number from 1,024 to 10,000,000, for example 8192.',
            }
          : providerProblem(provider, 'context_size_required', { actionLabel }), listPresent,
      );
      return;
    }
    const controller = new AbortController();
    request.current = controller;
    pendingActionRef.current = action;
    setPending(action);
    setError(undefined);
    const connection = {
      provider,
      base_url: hosted || subscription ? undefined : address,
      api_key: acceptsKey && key.trim() ? key.trim() : undefined,
    };
    async function send(method: 'POST' | 'PUT') {
      const response = await apiFetch(
        method === 'POST' ? '/desktop/provider/test' : '/desktop/provider',
        {
          method,
          signal: controller.signal,
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(
            method === 'POST' ? connection : { ...connection, model, context_limit: limit },
          ),
        },
      );
      const result = await response.json();
      controller.signal.throwIfAborted();
      return { ok: response.ok, result };
    }
    try {
      const { ok, result } = await send(checking ? 'POST' : 'PUT');
      if (!ok) {
        const code = result?.detail?.code;
        const problem = code === 'settings_changed' && checking
          ? { target: 'check' as const, message: 'Not checked. The saved settings changed while checking models. Select Show models to try again.' }
          : providerProblem(provider, code, { actionLabel, model: selected?.name });
        if (!checking && code === 'model_unavailable') {
          setList(undefined);
          listPresent = false;
          const refreshed = await send('POST');
          if (refreshed.ok) showModels(refreshed.result, problem);
          else reportError(providerProblem(provider, refreshed.result?.detail?.code, { actionLabel }), listPresent);
          return;
        }
        if (!checking && code === 'context_size_required' && list) {
          setList({
            ...list,
            needs_context_size: true,
            models: list.models.map((item) =>
              item.id === model ? { ...item, context_limit: null } : item,
            ),
          });
        }
        reportError(problem, listPresent);
      } else if (checking) {
        showModels(result);
      } else {
        if (result.configured !== true || result.model !== model || result.provider !== provider)
          throw new Error();
        setKey('');
        setList(undefined);
        setModel('');
        setSize('');
        setExpandedStep(provider ? 'connect' : 'provider');
        const displayName = selected?.name || model;
        if (context === 'settings') setSaved(`Saved. New messages use ${displayName} at ${name}.`);
        onConnected(displayName, result);
      }
    } catch {
      if (!controller.signal.aborted) reportError(providerProblem(provider, null, { actionLabel }), listPresent);
    } finally {
      if (request.current === controller) {
        request.current = null;
        pendingActionRef.current = null;
        setPending(null);
      }
    }
  }

  // Keeps the latest submit so the auto-discover effect reads current subscriptionReady and provider.
  const submitRef = useRef(submit);
  useEffect(() => {
    submitRef.current = submit;
  });
  useEffect(() => {
    if (!autoDiscoverProvider || autoDiscoverProvider !== provider || !subscriptionReady) return;
    setAutoDiscoverProvider(null);
    focusControl('desktop-provider-check');
    void submitRef.current('check');
  }, [autoDiscoverProvider, provider, subscriptionReady]);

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
  const status = saving
    ? busyActionLabel
    : pending
      ? `Asking ${name} for its models…`
      : list
        ? list.models.length === 1
          ? `1 model found. Select ${actionLabel} to use it.`
          : selected ? `${list.models.length} models found. Select ${actionLabel} to continue.` : `${list.models.length} models found. Choose one.`
        : '';
  const providerExpanded = expandedStep === 'provider';
  const connectExpanded = expandedStep === 'connect';
  const modelExpanded = expandedStep === 'model';
  const providerState = !provider || providerExpanded ? 'current' : 'done';
  const connectState = !provider ? 'upcoming' : connectExpanded ? 'current' : list ? 'done' : 'upcoming';
  const modelState: StepState = list && modelExpanded ? 'current' : 'upcoming';
  const providerLabel = (id: Provider) => id === 'openai_compatible' ? 'Other compatible server' : id === 'ollama' ? 'Ollama' : providerNames[id];
  const trigger = ({ step, state, title, summary, action, canOpen }: StepTriggerProps) => (
    <button id={`desktop-setup-step-${step}-trigger`} type="button" className="desktop-setup-step-trigger"
      aria-expanded={expandedStep === step} aria-controls={step === 'provider' || (step === 'connect' && provider) || (step === 'model' && list) ? `desktop-setup-step-${step}-body` : undefined}
      aria-current={state === 'current' ? 'step' : undefined} aria-disabled={expandedStep === step || undefined} disabled={!canOpen || saving}
      onClick={() => { if (expandedStep !== step) setExpandedStep(step); }}>
      <span className="desktop-setup-step-marker" aria-hidden="true">{state === 'done' ? <Check size={14} /> : step === 'provider' ? '1' : step === 'connect' ? '2' : '3'}</span>
      <span className="desktop-setup-step-label">{state === 'done' && <span className="rc-visually-hidden">Completed: </span>}<strong className="desktop-setup-step-title">{title}</strong>{summary}</span>
      <span className="desktop-setup-step-action">{action}{expandedStep !== step && canOpen && <ChevronDown aria-hidden="true" className="desktop-setup-step-chevron" size={16} />}</span>
    </button>
  );
  const providerSummary = !providerExpanded && provider ? <span className="desktop-setup-summary">{providerLabel(provider)} <span className="desktop-provider-group-badge">{desktopProviderGroupLabels[desktopProviderGroups[provider]]}</span></span> : null;
  const connectTitle = !connectExpanded && list ? 'Connection' : !provider ? 'Connect to the provider' : hosted ? 'Add your API key' : provider === 'openai_compatible' ? 'Enter the server address' : subscription ? 'Sign in' : 'Check the address';
  const connectSummary = !connectExpanded && provider && list ? <span className="desktop-setup-summary">{hosted ? (key.trim() ? 'API key entered' : hasKey ? 'Saved API key' : 'Credentials') : subscription ? 'Signed in' : <><span className="desktop-setup-summary-mono">{safeEndpointSummary(address)}</span>{acceptsKey && (key.trim() || hasKey) && <span className="desktop-provider-group-badge">{key.trim() ? 'API key entered' : 'Saved key'}</span>}</>}</span> : null;
  const modelSummary = !modelExpanded && selected ? <span className="desktop-setup-summary-value">{selected.name}</span> : null;
  return (
    <section
      id="desktop-connect-model"
      data-setup-context={context}
      aria-labelledby={isOnboarding ? 'desktop-onboarding-title' : 'desktop-provider-settings-title'}
    >
      {!isOnboarding && <h3 id="desktop-provider-settings-title" className="desktop-setup-settings-heading">Connect or change a provider</h3>}
      <ol id="desktop-setup-steps" className="desktop-setup-steps">
      <li id="desktop-setup-step-provider" data-step-state={providerState}>
        {trigger({ step: 'provider', state: providerState, title: providerExpanded || !provider ? 'Choose a provider' : 'Provider', summary: providerSummary, action: !providerExpanded && provider ? 'Change' : '', canOpen: true })}
        <div id="desktop-setup-step-provider-body" className="desktop-setup-step-body" hidden={!providerExpanded}>
          <div className="form-group">
          <label htmlFor="desktop-provider-select">Model provider</label>
          <select id="desktop-provider-select" value={provider} disabled={saving} autoFocus={isOnboarding && !recovery && !initial?.provider}
            onPointerDown={() => { browsingSelectRef.current = false; }}
            onMouseDown={() => { browsingSelectRef.current = false; }}
            onBlur={() => { browsingSelectRef.current = false; }}
            onKeyDown={(event) => {
              if (['ArrowDown', 'ArrowUp', 'Home', 'End', 'PageUp', 'PageDown'].includes(event.key)) browsingSelectRef.current = true;
              if (event.key === 'Enter' && provider && providerExpanded) {
                event.preventDefault();
                browsingSelectRef.current = false;
                openStep('connect');
              }
            }}
            onChange={(event) => {
              const next = event.target.value as Provider;
              changeEndpoint(next, initial?.provider === next ? (initial.base_url ?? '') : (defaultAddresses[next] ?? ''));
              if (!browsingSelectRef.current) openStep('connect');
            }}>
            <option value="" disabled>Choose a provider…</option>
            {(['api_key', 'local', 'subscription'] as DesktopProviderGroup[]).map((group) => (
              <optgroup key={group} label={desktopProviderGroupLabels[group]}>
                {desktopProviderIds.filter((id) => desktopProviderGroups[id] === group).map((id) => <option key={id} value={id}>{providerLabel(id)}</option>)}
              </optgroup>
            ))}
          </select>
          </div>
          {provider && <><div className="desktop-provider-meta"><span className="desktop-provider-group-badge">{desktopProviderGroupLabels[desktopProviderGroups[provider]]}</span><span id="desktop-provider-help">{help[provider]}</span></div><div className="desktop-setup-actions"><button type="button" className="btn btn-sm btn-primary desktop-setup-main-action" onClick={() => openStep('connect')}>Continue with {providerLabel(provider)}</button></div></>}
        </div>
      </li>
      <li id="desktop-setup-step-connect" data-step-state={connectState}>
        {trigger({ step: 'connect', state: connectState, title: connectTitle, summary: connectSummary, action: !connectExpanded && provider ? list ? 'Edit' : 'Open' : '', canOpen: Boolean(provider) })}
      {provider && <div id="desktop-setup-step-connect-body" className="desktop-setup-step-body" hidden={!connectExpanded} aria-busy={pending === 'check' || undefined}>
      {subscription && (
        <DesktopProviderSignIn
          provider={provider as DesktopSignInProvider}
          onConnected={() => {
            setExpandedStep('connect');
            setAutoDiscoverProvider(provider as Provider);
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
                autoFocus={isOnboarding && recovery}
                {...field('key', keyNoteId)}
                onChange={(event) => {
                  resetResults();
                  setKey(event.target.value);
                }}
              />
              <p id={keyNoteId}>
                {recovery
                  ? `Your OpenAI connection moved to the new OpenAI choice. Paste your OpenAI API key to keep using ${initial.model}. Your chats are safe.`
                  : hasKey
                    ? `A key is saved for ${hosted ? name : 'this server'}. Leave this empty to keep it, or paste a new key to replace it.`
                    : 'Your key is encrypted on this computer and protected by your system key store.'}
              </p>
              {feedback('key')}
            </div>
          )}
          {!subscription && <p id="desktop-provider-note">{privacyNote(provider, address)}</p>}
          <button
            id="desktop-provider-check"
            type="submit"
            className={list || errorTarget === 'switch-openai' || signInPromptOpen ? 'btn btn-sm btn-secondary' : 'btn btn-sm btn-primary desktop-setup-main-action'}
            disabled={saving}
            aria-disabled={!!pending}
            {...field('check')}
          >
            {pending === 'check' ? 'Finding models…' : 'Show models'}
          </button>
          {list && <button type="button" className={signInPromptOpen ? 'btn btn-sm btn-secondary' : 'btn btn-sm btn-primary'} onClick={() => openStep('model')}>Back to models</button>}
          {feedback('check')}
          {feedback('switch-openai')}
          {error?.target === 'switch-openai' && (
            <button
              type="button"
              className="btn btn-sm btn-primary desktop-setup-main-action"
              id="desktop-provider-switch-openai"
              onClick={() => {
                resetResults();
                setProvider('openai');
                setUrl('');
                setExpandedStep('connect');
                focusControl('desktop-provider-key');
              }}
            >
              Switch to OpenAI
            </button>
          )}
        </form>
      )}
      </div>}
      </li>
      <li id="desktop-setup-step-model" data-step-state={modelState}>
        {trigger({ step: 'model', state: modelState, title: 'Choose a model', summary: modelSummary, action: !modelExpanded && list ? 'Resume' : '', canOpen: Boolean(provider && list) })}
        <div id="desktop-provider-status" role="status">{saved ? '' : status}</div>
        {saved && <p tabIndex={-1} id="desktop-provider-saved">{saved}</p>}
        <div id="desktop-setup-step-model-body" className="desktop-setup-step-body" hidden={!modelExpanded} aria-busy={saving || undefined}>
      {list && (
        <div id="desktop-model-selection">
          <div className="form-group">
            <label htmlFor="desktop-model">Model</label>
            <select
              id="desktop-model"
              value={model}
              disabled={saving}
              {...field('model')}
              onChange={(event) => {
                setModel(event.target.value);
                setSize('');
                setError(undefined);
              }}
            >
              <option value="">Choose a model</option>
              {list.models.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.name}
                </option>
              ))}
            </select>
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
                    How much text this model can read at once. Your server did not report it, so
                    Ragtime needs it to keep long chats inside the limit. In LM Studio: open the
                    model's load settings and copy <strong>Context Length</strong>. Use the length
                    it is loaded with, not the largest it supports. In llama.cpp: the{' '}
                    <code>--ctx-size</code> (<code>-c</code>) value. For a hosted service: the
                    model's page lists it.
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
