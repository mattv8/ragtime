import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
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
  openai_compatible: 'LM Studio, llama.cpp, OpenRouter or any server with an OpenAI-style API.',
  openrouter: 'Connect to OpenRouter with an API key.',
  llama_cpp: 'Connect to a running llama.cpp server.',
  lmstudio: 'Connect to a running LM Studio server.',
  omlx: 'Connect to a running oMLX server.',
  github_copilot: 'Sign in with GitHub Copilot.',
  openai_codex: 'Sign in with OpenAI Codex.',
  claude_code: 'Sign in with Claude Code.',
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

function providerProblem(provider: Provider, code: unknown, model?: string): Problem {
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
          "That is OpenAI's own address. Choose OpenAI above instead; your key moves with you.",
      };
    case 'context_size_required':
      return {
        target: 'size',
        message: 'Enter the context size, then select Save.',
      };
    case 'model_unavailable':
      return {
        target: 'model',
        message: `${model} is no longer available from ${providerSubjects[provider]}. Choose another model, then select Save.`,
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
          'Not saved. The saved key changed while Ragtime was saving. Select Save to try again.',
      };
    case 'key_store':
      return {
        target: 'save',
        message:
          'Not saved. Your computer blocked access to its key store. Allow Ragtime when asked, then select Save again.',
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
  context = 'chat',
  onConnected,
  onDisconnected,
}: {
  initial?: ProviderDestination;
  context?: 'chat' | 'settings';
  onConnected: (displayName: string, destination: ProviderDestination) => void;
  /** Called after a subscription sign-in is disconnected from its sign-in panel. */
  onDisconnected?: () => void;
}) {
  const [provider, setProvider] = useState<Provider>(initial?.provider ?? 'openai');
  const [url, setUrl] = useState(initial?.base_url ?? '');
  const [key, setKey] = useState('');
  const [list, setList] = useState<Discovery>();
  const [model, setModel] = useState('');
  const [size, setSize] = useState('');
  const [error, setError] = useState<Problem>();
  const [saved, setSaved] = useState('');
  const [pending, setPending] = useState<'check' | 'save' | null>(null);
  // Readiness comes only from the sign-in child; it is tagged with its provider so a stale report never applies.
  const [signIn, setSignIn] = useState<DesktopSignInReadiness | null>(null);
  const saving = pending === 'save';
  const hosted = hostedProvider(provider);
  const local = provider === 'ollama';
  const subscription = desktopProviderGroups[provider] === 'subscription';
  const subscriptionReady = subscription && signIn?.provider === provider && signIn.ready === true;
  const acceptsKey = !subscription && !['ollama', 'llama_cpp'].includes(provider);
  const name = providerSubjects[provider];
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
  useEffect(() => () => request.current?.abort(), []);
  // Stable: the sign-in child keeps its reporter across renders, and each report
  // clears discovery results because the auth identity may have changed.
  const handleSignInReadiness = useCallback((readiness: DesktopSignInReadiness) => {
    request.current?.abort();
    request.current = null;
    setPending(null);
    setList(undefined);
    setModel('');
    setSize('');
    setError(undefined);
    setSaved('');
    setSignIn(readiness);
  }, []);
  useLayoutEffect(() => {
    if (list) focusControl('desktop-model');
  }, [list]);
  useLayoutEffect(() => {
    if (!error?.target) return;
    const target = error.target;
    focusControl(
      target === 'model'
        ? 'desktop-model'
        : target === 'size'
          ? 'desktop-context-size'
          : `desktop-provider-${target}`,
    );
  }, [error]);
  useLayoutEffect(() => {
    if (saved) focusControl('desktop-provider-saved');
  }, [saved]);

  function resetResults() {
    request.current?.abort();
    request.current = null;
    setPending(null);
    setList(undefined);
    setModel('');
    setSize('');
    setError(undefined);
    setSaved('');
  }

  function changeEndpoint(next: Provider, nextUrl: string) {
    resetResults();
    setSignIn(null);
    setProvider(next);
    setUrl(nextUrl);
    setKey('');
  }

  function showModels(result: Discovery, problem?: Problem) {
    if (!result.models.length) {
      setList(undefined);
      setError(providerProblem(provider, 'empty'));
      return;
    }
    const previous = sameDestination && result.models.find((item) => item.id === initial.model);
    setList(result);
    setModel(previous ? previous.id : result.models.length === 1 ? result.models[0].id : '');
    setSize('');
    setError(problem);
  }

  async function submit(action: 'check' | 'save') {
    if (request.current) return;
    const checking = action === 'check';
    if (checking) resetResults();
    if (subscription && !subscriptionReady) return;
    if (!subscription && !hosted && !endpoint(provider, address)) {
      setError({
        target: 'url',
        message: local
          ? 'Ollama must run on this computer. Use an address like http://127.0.0.1:11434.'
          : 'Enter the server address, starting with https://, or http:// for a server on this computer.',
      });
      return;
    }
    if (hosted && !key.trim() && !hasKey) {
      setError(providerProblem(provider, 'key_required'));
      return;
    }
    const limit = !checking && needsSize ? parseContextSize(size.trim()) : undefined;
    if (limit === null) {
      setError(
        size.trim()
          ? {
              target: 'size',
              message: 'Enter a whole number from 1,024 to 10,000,000, for example 8192.',
            }
          : providerProblem(provider, 'context_size_required'),
      );
      return;
    }
    const controller = new AbortController();
    request.current = controller;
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
        const problem = providerProblem(provider, code, selected?.name);
        if (!checking && code === 'model_unavailable') {
          setList(undefined);
          const refreshed = await send('POST');
          if (refreshed.ok) showModels(refreshed.result, problem);
          else setError(providerProblem(provider, refreshed.result?.detail?.code));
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
        setError(problem);
      } else if (checking) {
        showModels(result);
      } else {
        if (result.configured !== true || result.model !== model || result.provider !== provider)
          throw new Error();
        setKey('');
        setList(undefined);
        setModel('');
        setSize('');
        const displayName = selected?.name || model;
        if (context === 'settings') setSaved(`Saved. New messages use ${displayName} at ${name}.`);
        onConnected(displayName, result);
      }
    } catch {
      if (!controller.signal.aborted) setError(providerProblem(provider, null));
    } finally {
      if (request.current === controller) {
        request.current = null;
        setPending(null);
      }
    }
  }

  function field(target: Target, description?: string) {
    const invalid = error?.target === target;
    return {
      'aria-invalid': invalid || undefined,
      'aria-describedby': invalid
        ? [description, 'desktop-provider-error'].filter(Boolean).join(' ')
        : description,
    };
  }
  const errorTarget = error?.target ?? (list ? 'save' : 'check');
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
    ? 'Saving…'
    : pending
      ? `Asking ${name} for its models…`
      : list
        ? list.models.length === 1
          ? '1 model found. Select Save to use it.'
          : `${list.models.length} models found. Choose one.`
        : '';
  return (
    <section
      id="desktop-connect-model"
      aria-busy={!!pending}
      aria-labelledby={
        context === 'settings' ? 'desktop-provider-settings-title' : 'desktop-model-title'
      }
    >
      {context === 'chat' && (
        <>
          <h2 id="desktop-model-title">Connect a model</h2>
          <p>Ragtime needs an AI model to answer.</p>
        </>
      )}
      <fieldset id="desktop-provider-options" disabled={saving}>
        <legend>Where should Ragtime send your questions?</legend>
        {(['api_key', 'local', 'subscription'] as DesktopProviderGroup[]).map((group) => (
          <div
            id={`desktop-provider-group-${group}`}
            role="group"
            aria-label={`Providers: ${desktopProviderGroupLabels[group]}`}
            key={group}
          >
            <p id={`desktop-provider-group-label-${group}`}>{desktopProviderGroupLabels[group]}</p>
            {desktopProviderIds
              .filter((id) => desktopProviderGroups[id] === group)
              .map((id) => (
                <label data-provider-option={id} key={id}>
                  <input
                    type="radio"
                    autoFocus={context === 'chat' && !recovery && provider === id}
                    name="desktop-provider"
                    value={id}
                    checked={provider === id}
                    aria-describedby={`desktop-provider-help-${id}`}
                    onChange={() =>
                      changeEndpoint(
                        id,
                        initial?.provider === id
                          ? (initial.base_url ?? '')
                          : (defaultAddresses[id] ?? ''),
                      )
                    }
                  />
                  <span>
                    {id === 'openai_compatible' ? 'Other compatible server' : providerNames[id]}
                    <span aria-hidden="true" className="help" id={`desktop-provider-help-${id}`}>
                      {help[id]}
                    </span>
                  </span>
                </label>
              ))}
          </div>
        ))}
      </fieldset>
      {subscription && (
        <DesktopProviderSignIn
          provider={provider as DesktopSignInProvider}
          onReadinessChange={handleSignInReadiness}
          onDisconnected={onDisconnected}
        />
      )}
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
                autoFocus={context === 'chat' && recovery}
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
          <p id="desktop-provider-note">{privacyNote(provider, address)}</p>
          <button
            id="desktop-provider-check"
            type="submit"
            className="btn btn-sm btn-secondary"
            disabled={saving}
            aria-disabled={!!pending}
            {...field('check')}
          >
            {pending === 'check' ? 'Finding models…' : 'Show models'}
          </button>
          {feedback('check')}
          {feedback('switch-openai')}
          {error?.target === 'switch-openai' && (
            <button
              type="button"
              className="btn btn-sm"
              id="desktop-provider-switch-openai"
              onClick={() => {
                resetResults();
                setProvider('openai');
                setUrl('');
                focusControl('desktop-provider-key');
              }}
            >
              Switch to OpenAI
            </button>
          )}
        </form>
      )}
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
              {saving ? 'Saving…' : 'Save'}
            </button>
            {feedback('save')}
          </div>
        </div>
      )}
      <div id="desktop-provider-status" role={saved ? undefined : 'status'}>
        {saved ? (
          <p tabIndex={-1} id="desktop-provider-saved">
            {saved}
          </p>
        ) : (
          status
        )}
      </div>
    </section>
  );
}
