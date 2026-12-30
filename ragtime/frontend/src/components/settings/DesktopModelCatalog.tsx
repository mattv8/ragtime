import { useCallback, useEffect, useRef, useState } from 'react';
import { apiFetch } from '@/api/client';
import {
  desktopProviderLabels,
  isDesktopProviderId,
  type DesktopProviderId,
} from '@/desktopProviders';
import type { AvailableModelsResponse } from '@/types';
import './DesktopModelCatalog.css';

type Model = { id: string; name: string; provider: DesktopProviderId; label: string };
type Catalog = { models: Model[]; defaultModel: string | null; allowed: string[] };

const TITLE_ID = 'desktop-model-catalog-title';
const PARTIAL_DISCONNECT_FALLBACK =
  'Disconnected from Ragtime, but the saved credential file could not be removed. Check the profile directory.';

type ErrorDetail = { code?: unknown; message?: unknown };

function errorDetail(body: unknown): ErrorDetail | null {
  if (!body || typeof body !== 'object' || !('detail' in body)) return null;
  const detail = body.detail;
  return detail && typeof detail === 'object' ? (detail as ErrorDetail) : null;
}

function partialDisconnectMessage(detail: ErrorDetail): string {
  return typeof detail.message === 'string' && detail.message
    ? detail.message
    : PARTIAL_DISCONNECT_FALLBACK;
}
const triggerId = (provider: DesktopProviderId) => `desktop-catalog-disconnect-${provider}`;
const cancelId = (provider: DesktopProviderId) => `desktop-catalog-cancel-${provider}`;
const confirmId = (provider: DesktopProviderId) => `desktop-catalog-confirm-${provider}`;
const promptId = (provider: DesktopProviderId) => `desktop-catalog-prompt-${provider}`;

function parseCatalog(data: AvailableModelsResponse): Catalog {
  if (!Array.isArray(data.models) || !Array.isArray(data.allowed_models)) throw new Error();
  const models = data.models.map((model) => {
    if (!isDesktopProviderId(model.provider) || !model.id || !model.name) throw new Error();
    const id = model.id.startsWith(`${model.provider}::`)
      ? model.id
      : `${model.provider}::${model.id}`;
    return {
      id,
      name: model.name,
      provider: model.provider,
      label: desktopProviderLabels[model.provider],
    };
  });
  const ids = new Set(models.map((model) => model.id));
  if (ids.size !== models.length || data.allowed_models.some((id) => !ids.has(id)))
    throw new Error();
  if (data.default_model != null && !ids.has(data.default_model)) throw new Error();
  const allowed = [...data.allowed_models];
  if (data.default_model && !allowed.includes(data.default_model)) allowed.push(data.default_model);
  return { models, allowed, defaultModel: data.default_model ?? null };
}

export function DesktopModelCatalog({
  revision,
  onChanged,
}: {
  revision: number;
  onChanged: () => void;
}) {
  const [catalog, setCatalog] = useState<Catalog>();
  const [query, setQuery] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [confirm, setConfirm] = useState<DesktopProviderId>();
  const generation = useRef(0);
  const mounted = useRef(true);
  const restoreFocus = useRef<string>();

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  useEffect(() => {
    if (confirm) {
      document.getElementById(cancelId(confirm))?.focus();
      return;
    }
    const target = restoreFocus.current;
    restoreFocus.current = undefined;
    if (target) document.getElementById(target)?.focus();
  }, [confirm]);

  const load = useCallback(async (keepError = false) => {
    const current = ++generation.current;
    setBusy(true);
    if (!keepError) setError('');
    try {
      const response = await apiFetch('/desktop/provider/catalog');
      if (!response.ok) throw new Error();
      const next = parseCatalog(await response.json());
      if (mounted.current && current === generation.current) setCatalog(next);
    } catch {
      if (mounted.current && current === generation.current)
        setError('Models could not be loaded. Try again.');
    } finally {
      if (mounted.current && current === generation.current) setBusy(false);
    }
  }, []);

  useEffect(() => {
    void load();
    return () => {
      generation.current += 1;
    };
  }, [load, revision]);

  async function save() {
    if (!catalog || busy) return;
    const current = ++generation.current;
    setBusy(true);
    setError('');
    try {
      const response = await apiFetch('/desktop/provider/preferences', {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          default_model: catalog.defaultModel,
          allowed_models: catalog.allowed,
        }),
      });
      if (!response.ok) throw new Error();
      // The backend has committed the change, so the parent hears about it even after unmount.
      onChanged();
      let next: Catalog;
      try {
        next = parseCatalog(await response.json());
      } catch {
        if (mounted.current && current === generation.current)
          setError(
            'Preferences were saved, but the updated model list could not be read. Reload models.',
          );
        return;
      }
      if (mounted.current && current === generation.current) setCatalog(next);
    } catch {
      if (mounted.current && current === generation.current)
        setError('Preferences could not be saved. Try again.');
    } finally {
      if (mounted.current && current === generation.current) setBusy(false);
    }
  }

  async function disconnect(provider: DesktopProviderId) {
    if (busy) return;
    const current = ++generation.current;
    setBusy(true);
    setError('');
    try {
      const response = await apiFetch(`/desktop/provider/${encodeURIComponent(provider)}`, {
        method: 'DELETE',
      });
      if (!response.ok) {
        const body: unknown = await response.json().catch(() => null);
        const detail = errorDetail(body);
        if (detail?.code !== 'disconnect_partial') throw new Error();
        // The removal is committed and only the credential file remains, so reconcile even after unmount.
        onChanged();
        if (mounted.current && current === generation.current) setConfirm(undefined);
        if (mounted.current) {
          await load(true);
          if (mounted.current) setError(partialDisconnectMessage(detail));
        }
        return;
      }
      // The backend has committed the removal, so the parent hears about it even after unmount.
      onChanged();
      if (mounted.current && current === generation.current) {
        restoreFocus.current = TITLE_ID;
        setConfirm(undefined);
      }
      if (mounted.current) await load();
    } catch {
      if (mounted.current && current === generation.current)
        setError('Provider could not be disconnected. Try again.');
    } finally {
      if (mounted.current && current === generation.current) setBusy(false);
    }
  }

  function closeConfirm(provider: DesktopProviderId) {
    restoreFocus.current = triggerId(provider);
    setConfirm(undefined);
  }

  const visible =
    catalog?.models.filter((model) =>
      `${model.label} ${model.name} ${model.id}`.toLowerCase().includes(query.trim().toLowerCase()),
    ) ?? [];
  const providers = [...new Set(catalog?.models.map((model) => model.provider) ?? [])];

  return (
    <section id="desktop-model-catalog" aria-labelledby={TITLE_ID} aria-busy={busy}>
      <h3 id={TITLE_ID} tabIndex={-1}>
        Available models
      </h3>
      {error && (
        <p role="alert">
          {error}{' '}
          <button type="button" className="btn btn-sm btn-secondary" onClick={() => void load()}>
            Reload models
          </button>
        </p>
      )}
      {!catalog && !error && <p role="status">Loading models…</p>}
      {catalog && (
        <>
          {catalog.models.length === 0 ? (
            <p>No verified models yet. Connect a provider above.</p>
          ) : (
            <>
              <label htmlFor="desktop-model-filter">Search models</label>
              <input
                id="desktop-model-filter"
                className="desktop-model-catalog-search"
                type="search"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
              />
              {visible.length === 0 && <p>No models match this search.</p>}
              <div id="desktop-model-catalog-list">
                {visible.map((model) => (
                  <div
                    role="group"
                    aria-label={`${model.label} ${model.name}`}
                    data-model-id={model.id}
                    key={model.id}
                  >
                    <span>
                      {model.name} <small>{model.label}</small>
                    </span>
                    <label>
                      <input
                        type="checkbox"
                        checked={catalog.allowed.includes(model.id)}
                        disabled={busy || catalog.defaultModel === model.id}
                        onChange={(event) =>
                          setCatalog({
                            ...catalog,
                            allowed: event.target.checked
                              ? [...catalog.allowed, model.id]
                              : catalog.allowed.filter((id) => id !== model.id),
                          })
                        }
                      />{' '}
                      Show in chat
                    </label>
                    <label>
                      <input
                        type="radio"
                        name="desktop-default-model"
                        checked={catalog.defaultModel === model.id}
                        disabled={busy}
                        onChange={() =>
                          setCatalog({
                            ...catalog,
                            defaultModel: model.id,
                            allowed: catalog.allowed.includes(model.id)
                              ? catalog.allowed
                              : [...catalog.allowed, model.id],
                          })
                        }
                      />{' '}
                      Default
                    </label>
                  </div>
                ))}
              </div>
              <button
                type="button"
                className="btn btn-sm btn-primary"
                disabled={busy || !catalog.defaultModel}
                onClick={() => void save()}
              >
                Save model preferences
              </button>
              <div id="desktop-model-catalog-providers">
                {providers.map((provider) => (
                  <div data-catalog-provider={provider} key={provider}>
                    {confirm === provider ? (
                      <>
                        <span id={promptId(provider)}>
                          Disconnect {desktopProviderLabels[provider]}?
                        </span>{' '}
                        <button
                          id={confirmId(provider)}
                          type="button"
                          className="btn btn-sm btn-danger"
                          aria-describedby={promptId(provider)}
                          onClick={() => void disconnect(provider)}
                        >
                          Confirm disconnect
                        </button>{' '}
                        <button
                          id={cancelId(provider)}
                          type="button"
                          className="btn btn-sm btn-secondary"
                          onClick={() => closeConfirm(provider)}
                        >
                          Cancel
                        </button>
                      </>
                    ) : (
                      <button
                        id={triggerId(provider)}
                        type="button"
                        className="btn btn-sm btn-secondary"
                        disabled={busy}
                        onClick={() => setConfirm(provider)}
                      >
                        Disconnect {desktopProviderLabels[provider]}
                      </button>
                    )}
                  </div>
                ))}
              </div>
            </>
          )}
        </>
      )}
    </section>
  );
}
