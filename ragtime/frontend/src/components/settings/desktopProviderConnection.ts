import { useCallback, useEffect, useRef, useState } from 'react';
import { apiFetch } from '@/api/client';
import {
  desktopProviderGroups,
  hostedProvider,
  providerNames,
  providerSentenceStart,
  providerSubjects,
  type Provider,
} from '@/desktopProviders';
import type { DesktopSignInReadiness } from './DesktopProviderSignIn';

export type ProviderDestination = {
  provider: Provider;
  base_url: string | null;
  model?: string;
  has_key?: boolean;
  needs?: 'openai_key' | null;
};
export type DiscoveredModel = {
  id: string;
  name: string;
  context_limit: number | null;
  provider?: string;
  group?: string | null;
  model_provider?: string | null;
  model_provider_label?: string | null;
  model_family?: string | null;
  display_name?: string | null;
  selector_label?: string | null;
  host_provider_label?: string | null;
  model_variant?: string | null;
  freshness_rank?: number | null;
  is_latest?: boolean;
};
export type Discovery = { models: DiscoveredModel[]; needs_context_size: boolean };
export type ConnectionTarget =
  | 'key'
  | 'url'
  | 'check'
  | 'model'
  | 'size'
  | 'save'
  | 'switch-openai';
export type ConnectionProblem = { message: string; target?: ConnectionTarget };
export type UseDesktopProviderConnectionOptions = {
  initial?: ProviderDestination;
  initialProvider?: Provider | '';
  initialUrl?: string;
  hasSavedKey?: boolean;
  savedBaseUrl?: string | null;
  actionLabel: string | ((readyModelCount: number) => string);
  busyActionLabel?: string;
  onDiscovered?: (result: Discovery, problem?: ConnectionProblem) => void;
  onSaved?: (result: {
    displayName: string;
    destination: ProviderDestination;
    setDefault: boolean;
    missingContextCount: number;
  }) => void;
  onError?: (problem: ConnectionProblem, hasList: boolean) => void;
  onSignInNotReady?: () => void;
};

export const ollamaAddress = 'http://127.0.0.1:11434';
export const defaultAddresses: Partial<Record<Provider, string>> = {
  ollama: ollamaAddress,
  llama_cpp: 'http://127.0.0.1:8080',
  lmstudio: 'http://127.0.0.1:1234',
  omlx: 'http://127.0.0.1:8000',
};
export const providerHelp: Record<Provider, string> = {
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
export const providerLabel = (id: Provider) =>
  id === 'openai_compatible'
    ? 'Other compatible server'
    : id === 'ollama'
      ? 'Ollama'
      : providerNames[id];

export function safeEndpointSummary(value: string): string {
  try {
    return new URL(value).origin;
  } catch {
    return 'Address set';
  }
}

export function validateEndpoint(provider: Provider, value: string) {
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

export function privacyNote(provider: Provider, address: string) {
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
      return validateEndpoint(provider, address) === 'local'
        ? 'Ragtime sends messages only to the server at this address. They stay on this computer unless that server passes them on.'
        : 'Your messages, any file text Ragtime adds to them, and your key go to this server. Only use a server you trust.';
    default:
      return `Your messages and any file text Ragtime adds to them go to ${providerSubjects[provider]} under your account.`;
  }
}

export function providerProblem(
  provider: Provider,
  code: unknown,
  options: { actionLabel: string; model?: string },
): ConnectionProblem {
  const { actionLabel, model } = options;
  const hosted = hostedProvider(provider);
  const ollama = provider === 'ollama';
  const name = providerSentenceStart(provider);
  if (desktopProviderGroups[provider] === 'subscription') {
    if (code === 'credentials' || code === 'key_required' || code === 'invalid_settings')
      return {
        target: 'check',
        message: `${name} could not be verified. Check your sign-in and try again.`,
      };
    if (code === 'unreachable')
      return {
        target: 'check',
        message: `Ragtime could not reach ${name}. Check your connection and try again.`,
      };
    if (code === 'subscription_unavailable')
      return {
        target: 'check',
        message: `${name} sign-in needs to be verified before saving. Sign in and try again.`,
      };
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
        message: "That is OpenAI's own address. Switch to OpenAI instead; your key moves with you.",
      };
    case 'context_size_required':
      return { target: 'size', message: `Enter the context size, then select ${actionLabel}.` };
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
        message: `Not saved. The saved key changed while Ragtime was saving. Select ${actionLabel} to try again.`,
      };
    case 'key_store':
      return {
        target: 'save',
        message: `Not saved. Your computer blocked access to its key store. Allow Ragtime when asked, then select ${actionLabel} again.`,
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

export function parseContextSize(value: string) {
  if (!/^(?:\d+|\d{1,3}(?:[ ,_]\d{3})+)$/.test(value)) return null;
  const size = Number(value.replace(/[ ,_]/g, ''));
  return size >= 1024 && size <= 10000000 ? size : null;
}

type SaveOptions = { setDefault?: boolean; modelOverride?: string; omitModel?: boolean };

export function useDesktopProviderConnection(options: UseDesktopProviderConnectionOptions) {
  const { initial } = options;
  const [provider, setProvider] = useState<Provider | ''>(
    options.initialProvider ?? initial?.provider ?? '',
  );
  const [url, setUrl] = useState(options.initialUrl ?? initial?.base_url ?? '');
  const [key, setKey] = useState('');
  const [list, setList] = useState<Discovery>();
  const [model, setModel] = useState('');
  const [size, setSize] = useState('');
  const [error, setError] = useState<ConnectionProblem>();
  const [saved, setSaved] = useState('');
  const [pending, setPending] = useState<'check' | 'save' | null>(null);
  const [signIn, setSignIn] = useState<DesktopSignInReadiness | null>(null);
  const [signInPromptOpen, setSignInPromptOpen] = useState(false);
  const [autoDiscoverProvider, setAutoDiscoverProvider] = useState<Provider | null>(null);
  const request = useRef<AbortController | null>(null);
  const mountedRef = useRef(true);
  const pendingActionRef = useRef<'check' | 'save' | null>(null);
  const optionsRef = useRef(options);
  optionsRef.current = options;
  const providerRef = useRef(provider);
  providerRef.current = provider;
  const hosted = provider ? hostedProvider(provider) : null;
  const local = provider === 'ollama';
  const readyModelCount = !list
    ? 0
    : local
      ? list.models.length
      : list.models.filter((item) => item.context_limit !== null && item.context_limit > 0).length;
  const missingContextCount = !list || local ? 0 : list.models.length - readyModelCount;
  const actionLabel =
    typeof options.actionLabel === 'function'
      ? options.actionLabel(readyModelCount)
      : options.actionLabel;
  const subscription = !!provider && desktopProviderGroups[provider] === 'subscription';
  const subscriptionReady = subscription && signIn?.provider === provider && signIn.ready;
  const acceptsKey = !subscription && !['ollama', 'llama_cpp'].includes(provider);
  const name = provider ? providerSubjects[provider] : '';
  const address = url.trim();
  const savedBaseUrl = options.savedBaseUrl ?? initial?.base_url;
  const endpointMatches =
    savedBaseUrl != null && address.replace(/\/+$/, '') === savedBaseUrl.trim().replace(/\/+$/, '');
  const sameDestination =
    (initial?.provider ?? options.initialProvider) === provider &&
    (subscription || hosted !== null || endpointMatches);
  const hasKey =
    (subscription || hosted !== null || sameDestination) &&
    (options.hasSavedKey ?? (sameDestination && Boolean(initial?.has_key)));
  const recovery = initial?.needs === 'openai_key' && provider === 'openai';
  const selected = list?.models.find((item) => item.id === model);
  const needsSize = Boolean(list?.needs_context_size && selected?.context_limit === null);
  const saving = pending === 'save';
  const status = saving
    ? (options.busyActionLabel ?? 'Saving…')
    : pending
      ? `Asking ${name} for its models…`
      : list
        ? list.models.length === 1
          ? `1 model found. Select ${actionLabel} to use it.`
          : selected
            ? `${list.models.length} models found. Select ${actionLabel} to continue.`
            : `${list.models.length} models found. Choose one.`
        : '';

  const resetResults = useCallback(() => {
    if (pendingActionRef.current === 'save') return;
    request.current?.abort();
    request.current = null;
    pendingActionRef.current = null;
    setPending(null);
    setList(undefined);
    setModel('');
    setSize('');
    setError(undefined);
    setSaved('');
  }, []);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (pendingActionRef.current === 'check') request.current?.abort();
    };
  }, []);
  const handleSignInReadiness = useCallback(
    (readiness: DesktopSignInReadiness) => {
      if (readiness.provider !== providerRef.current) return;
      resetResults();
      setSignIn(readiness);
      if (!readiness.ready) {
        setAutoDiscoverProvider(null);
        optionsRef.current.onSignInNotReady?.();
      }
    },
    [resetResults],
  );
  const handleAuthPromptChange = useCallback((open: boolean) => {
    setSignInPromptOpen(open);
    if (open && pendingActionRef.current === 'check') {
      request.current?.abort();
      request.current = null;
      pendingActionRef.current = null;
      setPending(null);
    }
  }, []);
  function reportError(problem: ConnectionProblem, hasList: boolean) {
    setError(problem);
    options.onError?.(problem, hasList);
  }
  function changeEndpoint(next: Provider | '', nextUrl: string) {
    resetResults();
    setAutoDiscoverProvider(null);
    setSignIn(null);
    setSignInPromptOpen(false);
    providerRef.current = next;
    setProvider(next);
    setUrl(nextUrl);
    setKey('');
  }
  function selectProvider(next: Provider | '') {
    changeEndpoint(next, next ? (defaultAddresses[next] ?? '') : '');
  }
  function switchToOpenAi() {
    const currentKey = key;
    changeEndpoint('openai', '');
    setKey(currentKey);
  }
  function showModels(result: Discovery, problem?: ConnectionProblem) {
    if (!provider) return;
    if (!result.models.length) {
      setList(undefined);
      reportError(providerProblem(provider, 'empty', { actionLabel }), false);
      return;
    }
    const previous = sameDestination && result.models.find((item) => item.id === initial?.model);
    setList(result);
    setModel(previous ? previous.id : result.models.length === 1 ? result.models[0].id : '');
    setSize('');
    if (problem) reportError(problem, true);
    else setError(undefined);
    options.onDiscovered?.(result, problem);
  }
  async function submit(action: 'check' | 'save', saveOptions: SaveOptions = {}) {
    if (request.current || !provider) return;
    const checking = action === 'check';
    let listPresent = !checking && Boolean(list);
    if (checking) resetResults();
    if (subscription && !subscriptionReady) return;
    if (!subscription && !hosted && !validateEndpoint(provider, address)) {
      reportError(
        {
          target: 'url',
          message: local
            ? 'Ollama must run on this computer. Use an address like http://127.0.0.1:11434.'
            : 'Enter the server address, starting with https://, or http:// for a server on this computer.',
        },
        listPresent,
      );
      return;
    }
    if (hosted && !key.trim() && !hasKey) {
      reportError(providerProblem(provider, 'key_required', { actionLabel }), listPresent);
      return;
    }
    const chosenModel = saveOptions.modelOverride ?? model;
    const chosen = list?.models.find((item) => item.id === chosenModel);
    const omitModel = saveOptions.omitModel === true && saveOptions.setDefault === false;
    const requiresSize = !omitModel && list?.needs_context_size && chosen?.context_limit === null;
    const limit = !checking && requiresSize ? parseContextSize(size.trim()) : undefined;
    if (limit === null) {
      reportError(
        size.trim()
          ? {
              target: 'size',
              message: 'Enter a whole number from 1,024 to 10,000,000, for example 8192.',
            }
          : providerProblem(provider, 'context_size_required', { actionLabel }),
        listPresent,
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
          ...(method === 'POST' ? { signal: controller.signal } : {}),
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(
            method === 'POST'
              ? connection
              : {
                  ...connection,
                  ...(!omitModel ? { model: chosenModel, context_limit: limit } : {}),
                  ...(saveOptions.setDefault === false ? { set_default: false } : {}),
                },
          ),
        },
      );
      const result = await response.json();
      if (method === 'POST') controller.signal.throwIfAborted();
      return { ok: response.ok, result };
    }
    try {
      const { ok, result } = await send(checking ? 'POST' : 'PUT');
      if (!mountedRef.current && (checking || !ok)) return;
      if (!ok) {
        const code = result?.detail?.code;
        const problem: ConnectionProblem =
          code === 'settings_changed' && checking
            ? {
                target: 'check',
                message:
                  'Not checked. The saved settings changed while checking models. Select Show models to try again.',
              }
            : providerProblem(provider, code, { actionLabel, model: chosen?.name });
        if (!checking && code === 'model_unavailable') {
          setList(undefined);
          listPresent = false;
          const refreshed = await send('POST');
          if (!mountedRef.current) return;
          if (refreshed.ok) showModels(refreshed.result, problem);
          else
            reportError(
              providerProblem(provider, refreshed.result?.detail?.code, { actionLabel }),
              listPresent,
            );
          return;
        }
        if (!checking && code === 'context_size_required' && list) {
          setList({
            ...list,
            needs_context_size: true,
            models: list.models.map((item) =>
              item.id === chosenModel ? { ...item, context_limit: null } : item,
            ),
          });
        }
        reportError(problem, listPresent);
      } else if (checking) {
        showModels(result);
      } else {
        if (
          result.configured !== true ||
          typeof result.model !== 'string' ||
          !result.model ||
          (!omitModel && result.model !== chosenModel) ||
          result.provider !== provider
        )
          throw new Error();
        const displayName =
          list?.models.find((item) => item.id === result.model)?.name || result.model || name;
        optionsRef.current.onSaved?.({
          displayName,
          destination: result,
          setDefault: saveOptions.setDefault !== false,
          missingContextCount:
            !omitModel && chosen?.context_limit === null && !local
              ? Math.max(0, missingContextCount - 1)
              : missingContextCount,
        });
        if (!mountedRef.current) return;
        setKey('');
        setList(undefined);
        setModel('');
        setSize('');
        setSaved(
          saveOptions.setDefault === false
            ? `Saved ${displayName} at ${name}.`
            : `Saved. New messages use ${displayName} at ${name}.`,
        );
      }
    } catch {
      if (mountedRef.current && !controller.signal.aborted)
        reportError(providerProblem(provider, null, { actionLabel }), listPresent);
    } finally {
      if (request.current === controller) {
        request.current = null;
        pendingActionRef.current = null;
        if (mountedRef.current) setPending(null);
      }
    }
  }
  const submitRef = useRef(submit);
  useEffect(() => {
    submitRef.current = submit;
  });
  useEffect(() => {
    if (!autoDiscoverProvider || autoDiscoverProvider !== provider || !subscriptionReady) return;
    setAutoDiscoverProvider(null);
    void submitRef.current('check');
  }, [autoDiscoverProvider, provider, subscriptionReady]);
  function triggerAutoDiscover() {
    if (provider) setAutoDiscoverProvider(provider);
  }
  return {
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
    signIn,
    signInPromptOpen,
    hosted,
    local,
    subscription,
    subscriptionReady,
    acceptsKey,
    name,
    address,
    sameDestination,
    hasKey,
    recovery,
    selected,
    needsSize,
    status,
    saving,
    setProvider,
    setKey,
    setModel,
    setSize,
    setError,
    setSaved,
    selectProvider,
    resetResults,
    reportError,
    changeEndpoint,
    discoverModels: () => submit('check'),
    saveModel: (saveOptions?: SaveOptions) => submit('save', saveOptions),
    submit,
    handleSignInReadiness,
    handleAuthPromptChange,
    triggerAutoDiscover,
    switchToOpenAi,
  };
}

export type DesktopProviderConnection = ReturnType<typeof useDesktopProviderConnection>;
