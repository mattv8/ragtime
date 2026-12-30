import { useCallback, useEffect, useRef, useState } from 'react';
import type { AppSettings, SearchMode } from '@/types';

type SearchDefaults = Pick<AppSettings, 'search_mode' | 'embedding_provider'>;
interface DefaultsState {
  status: 'loading' | 'failed' | 'ready';
  requestKey: number;
  retry: () => void;
}

const knownProviders: ReadonlySet<string> = new Set<SearchDefaults['embedding_provider']>([
  'builtin',
  'ollama',
  'openai',
  'openai_codex',
  'openrouter',
  'llama_cpp',
  'lmstudio',
  'omlx',
  'openai_compatible',
]);

export function useNewIndexSearch(initialMode?: SearchMode) {
  const [saved, setSaved] = useState<SearchDefaults>();
  const [status, setStatus] = useState<DefaultsState['status']>('loading');
  const [requestKey, setRequestKey] = useState(0);
  const failDefaults = useCallback(() => {
    setSaved(undefined);
    setStatus('failed');
  }, []);
  const setDefaults = useCallback(
    ({ search_mode, embedding_provider }: SearchDefaults) => {
      if (search_mode !== 'text' && search_mode !== 'hybrid') {
        failDefaults();
        return;
      }
      if (!knownProviders.has(embedding_provider)) {
        if (search_mode === 'text') setSaved({ search_mode, embedding_provider });
        else setSaved(undefined);
        setStatus('failed');
        return;
      }
      setSaved({ search_mode, embedding_provider });
      setStatus('ready');
    },
    [failDefaults],
  );
  const retry = useCallback(() => {
    setStatus('loading');
    setRequestKey((key) => key + 1);
  }, []);
  const [choice, setChoice] = useState<SearchMode | undefined>(initialMode);
  const mode = choice ?? saved?.search_mode;
  return {
    mode,
    ready: mode === 'text' || status === 'ready',
    provider: status === 'ready' ? saved?.embedding_provider : undefined,
    defaults: { status, retry, requestKey },
    setChoice,
    setDefaults,
    failDefaults,
  };
}

interface SearchModeFieldProps {
  id: string;
  mode?: SearchMode | null;
  label?: string;
  provider?: string;
  disabled?: boolean;
  onChange?: (mode: SearchMode) => void;
  consequence?: string;
  defaults?: DefaultsState;
}

export function SearchModeField({
  id,
  label = 'Search mode',
  mode,
  provider,
  disabled,
  onChange,
  consequence,
  defaults,
}: SearchModeFieldProps) {
  const helpId = `${id}-help`;
  const pending = defaults && defaults.status !== 'ready';
  return (
    <div className="form-group" data-search-mode={id}>
      <label htmlFor={id}>{label}</label>
      <select
        id={id}
        aria-describedby={helpId}
        value={mode ?? ''}
        disabled={disabled || !onChange}
        onChange={(event) => onChange?.(event.target.value as SearchMode)}
      >
        {!mode && (
          <option value="" disabled>
            {defaults ? 'Choose search mode' : 'Keep existing index settings'}
          </option>
        )}
        <option value="hybrid" disabled={pending}>
          Text, structure &amp; semantic
        </option>
        <option value="text">Text &amp; structure only</option>
      </select>
      <p id={helpId} className="field-help" style={{ color: 'var(--color-text-primary)' }}>
        {!onChange
          ? 'This index keeps its current search settings unless you explicitly change them.'
          : mode === 'text'
            ? 'Search words and identifiers without generating embeddings.'
            : pending
              ? 'Choose text only to continue without an embedding provider.'
              : provider === 'builtin'
                ? 'Semantic search is configured to use the built-in model locally when available.'
                : `Indexing sends content to ${provider || 'the configured embedding provider'} for semantic search.`}
        {consequence && ` ${consequence}`}
      </p>
      {defaults?.status === 'loading' && <p role="status">Loading search settings…</p>}
      {defaults?.status === 'failed' && (
        <div data-search-defaults-error={id}>
          <p role="alert">Could not load the search settings.</p>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            disabled={disabled}
            onClick={() => {
              document.getElementById(id)?.focus();
              defaults.retry();
            }}
          >
            Retry search settings
          </button>
        </div>
      )}
    </div>
  );
}

interface SearchRebuildProps extends Pick<
  SearchModeFieldProps,
  'id' | 'mode' | 'provider' | 'disabled' | 'defaults'
> {
  onRebuild: (mode: SearchMode) => Promise<unknown>;
  onEditingChange?: (editing: boolean) => void;
}

export function isSearchRebuildRejected(error: unknown) {
  const status = error && typeof error === 'object' && 'status' in error ? error.status : undefined;
  return typeof status === 'number' && status >= 400 && status < 500 && status !== 408;
}

export function SearchRebuild({
  id,
  mode,
  provider,
  disabled,
  defaults,
  onRebuild,
  onEditingChange,
}: SearchRebuildProps) {
  const [choice, setChoice] = useState<SearchMode>();
  const [state, setState] = useState<'idle' | 'busy' | 'queued' | 'failed' | 'unconfirmed'>('idle');
  const trigger = useRef<HTMLButtonElement>(null);
  const group = useRef<HTMLDivElement>(null);
  const receipt = useRef<HTMLParagraphElement>(null);
  const busy = disabled || state === 'busy' || state === 'queued' || state === 'unconfirmed';
  const editing = Boolean(choice);
  const canRebuild =
    !busy &&
    (choice === 'text' ||
      (choice === 'hybrid' &&
        provider &&
        knownProviders.has(provider) &&
        (!defaults || defaults.status === 'ready')));

  useEffect(() => {
    if (editing) document.getElementById(id)?.focus();
  }, [editing, id]);

  useEffect(() => {
    if (state === 'queued' || state === 'unconfirmed') receipt.current?.focus();
  }, [state]);

  function close(next: 'idle' | 'queued' | 'unconfirmed') {
    setChoice(undefined);
    setState(next);
    onEditingChange?.(false);
    if (next === 'idle') (disabled ? group : trigger).current?.focus();
  }

  async function rebuild(selected: SearchMode) {
    if (!canRebuild) return;
    setState('busy');
    try {
      await onRebuild(selected);
      close('queued');
    } catch (error) {
      if (isSearchRebuildRejected(error)) setState('failed');
      else close('unconfirmed');
    }
  }

  return (
    <div
      ref={group}
      tabIndex={-1}
      role="group"
      aria-label="Index search settings"
      data-search-rebuild={id}
      onKeyDown={(event) => {
        if (event.key !== 'Escape' || !editing) return;
        event.stopPropagation();
        event.preventDefault();
        if (state !== 'busy') close('idle');
      }}
    >
      <SearchModeField
        id={id}
        mode={choice ?? mode}
        provider={provider}
        defaults={editing ? defaults : undefined}
        onChange={choice ? setChoice : undefined}
        disabled={busy}
        consequence={
          choice
            ? 'Rebuild index applies this choice to the entire saved source. Unsaved edits are excluded.'
            : undefined
        }
      />
      <button
        ref={trigger}
        className="btn btn-secondary btn-sm"
        type="button"
        disabled={editing ? state === 'busy' : busy}
        aria-expanded={editing}
        aria-controls={id}
        onClick={() => {
          if (editing) return close('idle');
          setChoice(mode ?? 'text');
          onEditingChange?.(true);
          setState('idle');
        }}
      >
        {choice ? 'Cancel change' : 'Change search settings'}
      </button>
      {choice && (
        <button
          className="btn btn-secondary btn-sm"
          type="button"
          style={{ marginInlineStart: 'var(--space-sm)' }}
          disabled={!canRebuild}
          onClick={() => void rebuild(choice)}
        >
          {state === 'busy' ? 'Starting rebuild…' : 'Rebuild index'}
        </button>
      )}
      {state === 'failed' && <p role="alert">Could not start the rebuild. Try again.</p>}
      {state === 'unconfirmed' && (
        <p ref={receipt} tabIndex={-1} role="alert">
          Rebuild unconfirmed. Check indexing jobs before trying again.
        </p>
      )}
      {state === 'queued' && (
        <p ref={receipt} tabIndex={-1} role="status">
          Rebuild queued. Check indexing jobs for progress.
        </p>
      )}
    </div>
  );
}
