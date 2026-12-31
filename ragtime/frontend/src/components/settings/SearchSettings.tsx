import { useEffect, useRef, useState } from 'react';
import { api } from '@/api';
import type { AppSettings, EmbeddingStatus, SearchMode } from '@/types';
import { SearchModeField } from '../SearchModeField';

type Provider = AppSettings['embedding_provider'];

interface SearchSettingsProps {
  mode: SearchMode;
  provider: Provider;
  savedProvider: Provider;
  savedMode: SearchMode;
  open: boolean;
  saving: boolean;
  onModeChange: (mode: SearchMode) => void;
  onProviderChange: (provider: Provider) => void;
  onCopyLlm?: () => void;
}

const STATUS_POLL_MS = 2000;
const deviceNames: Record<string, string> = {
  cpu: 'CPU',
  cuda: 'CUDA',
  coreml: 'Core ML',
  directml: 'DirectML',
};

type RuntimeStatus = EmbeddingStatus | { state: 'checking' | 'failed' | 'retrying' };

function runtimeLabel(status: RuntimeStatus): string {
  switch (status.state) {
    case 'failed':
      return 'Could not read local status.';
    case 'idle':
      return 'Idle. The model loads on first use.';
    case 'checking':
      return 'Checking local status…';
    case 'retrying':
      return 'Retrying…';
    case 'loading':
      return 'Loading…';
    case 'ready': {
      const device = deviceNames[status.device?.toLowerCase().replace(/\s/g, '') ?? ''];
      const guidance = status.message?.replace(/^Using CPU because /, '');
      if (device === 'CPU' && guidance?.startsWith('CUDA is unavailable.')) {
        return `Ready on CPU. ${guidance}`;
      }
      return device ? `Ready on ${device}` : 'Ready';
    }
    case 'unavailable':
      return `${status.message || 'Local embeddings unavailable.'} Search uses text and structure only.`;
    case 'disabled':
      return 'Local embeddings are disabled.';
    default:
      return 'Status unavailable.';
  }
}

function LocalEmbeddingStatus() {
  const [status, setStatus] = useState<RuntimeStatus>({ state: 'checking' });
  const statusRef = useRef<HTMLSpanElement>(null);
  const retryRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (document.activeElement === statusRef.current) retryRef.current?.focus();
  }, [status]);

  useEffect(() => {
    if (status.state !== 'checking' && status.state !== 'loading') return;
    let active = true;
    const readStatus = async () => {
      try {
        const next = await api.getEmbeddingStatus();
        if (active) setStatus(next);
      } catch {
        if (active) setStatus({ state: 'failed' });
      }
    };
    const timer =
      status.state === 'loading' ? window.setTimeout(readStatus, STATUS_POLL_MS) : undefined;
    if (status.state === 'checking') void readStatus();
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [status]);

  async function retry() {
    if (document.activeElement === retryRef.current) statusRef.current?.focus();
    if (status.state === 'failed') {
      setStatus({ state: 'checking' });
      return;
    }
    setStatus({ state: 'retrying' });
    try {
      setStatus(await api.retryEmbeddingStatus());
    } catch {
      setStatus({ state: 'failed' });
    }
  }

  return (
    <div
      id="settings-local-embedding-status"
      style={{
        display: 'flex',
        flexWrap: 'wrap',
        alignItems: 'center',
        gap: 'var(--space-sm)',
        marginTop: 'var(--space-sm)',
        color: 'var(--color-text-primary)',
        fontSize: 'var(--text-sm)',
      }}
    >
      <span
        ref={statusRef}
        role="status"
        tabIndex={-1}
        style={{ outlineColor: 'var(--color-input-focus)' }}
      >
        {runtimeLabel(status)}
      </span>
      {(status.state === 'failed' || status.state === 'unavailable') && (
        <button ref={retryRef} type="button" className="btn btn-secondary btn-sm" onClick={retry}>
          Retry
        </button>
      )}
    </div>
  );
}

export function SearchSettings(props: SearchSettingsProps) {
  const { mode, provider, savedMode, savedProvider, open, saving } = props;
  const localSaved = savedMode === 'hybrid' && savedProvider === 'builtin';
  return (
    <div id="settings-search-defaults">
      <p className="fieldset-help" style={{ color: 'var(--color-text-primary)' }}>
        <strong>Default for new indexes.</strong> Existing indexes keep their search settings.
      </p>
      <div className="form-row">
        <SearchModeField
          id="settings-search-mode"
          mode={mode}
          provider={provider}
          disabled={saving}
          onChange={props.onModeChange}
        />
        {mode === 'hybrid' && (
          <div className="form-group" id="setting-embedding_provider">
            <label htmlFor="settings-embedding-provider">Embedding provider</label>
            <div className="input-with-button input-with-actions">
              <select
                id="settings-embedding-provider"
                value={provider}
                disabled={saving}
                onChange={(event) => props.onProviderChange(event.target.value as Provider)}
              >
                <option value="builtin">Built-in (local)</option>
                <option value="ollama">Ollama</option>
                <option value="llama_cpp">llama.cpp</option>
                <option value="lmstudio">LM Studio</option>
                <option value="omlx">oMLX</option>
                <option value="openai_compatible">OpenAI-compatible</option>
                <option value="openai">OpenAI</option>
                <option value="openrouter">OpenRouter</option>
                {savedProvider === 'openai_codex' && (
                  <option value="openai_codex">OpenAI Codex (existing configuration)</option>
                )}
              </select>
              {props.onCopyLlm && (
                <button type="button" className="btn btn-test" onClick={props.onCopyLlm}>
                  Use LLM Provider
                </button>
              )}
            </div>
            {provider === 'builtin' &&
              (localSaved ? (
                open && <LocalEmbeddingStatus />
              ) : (
                <p className="field-help">Save to check local model status.</p>
              ))}
          </div>
        )}
      </div>
    </div>
  );
}
