import { invokeDesktop as invoke } from '@/api/desktopTransport';
import { useCallback, useEffect, useRef, useState } from 'react';
import { apiFetch } from '@/api/client';
import '@/styles/desktop-engineering.css';

const base = '/desktop/engineering';
const verifyInterval = 15_000;
type Envelope<T> =
  | { ok: true; result: T }
  | { ok: false; error: { code: string; message: string } };
type Vault = { vault: string; user: string; identity: string };
type Item = { document_id: number; folder_id: number; name: string; revision?: string };
type Artifact = {
  artifact_id: string;
  file_name: string;
  size_bytes: number;
  format: string;
  sha256: string;
};

class EngineeringError extends Error {
  constructor(
    readonly code: string,
    message: string,
  ) {
    super(message);
  }
}

function unwrap<T>(response: Envelope<T>): T {
  if (!response.ok) throw new EngineeringError(response.error.code, response.error.message);
  return response.result;
}

async function post<T>(route: string, data: object): Promise<T> {
  const response = await apiFetch(`${base}/${route}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  });
  return unwrap<T>(await response.json());
}

function execute<T>(operation: string, args: object = {}) {
  return post<T>('execute', { operation, arguments: args });
}

function toolsChanged() {
  window.dispatchEvent(new Event('ragtime-desktop-tools-changed'));
}

async function revoke(resource: 'document' | 'vault') {
  const response = await apiFetch(`${base}/${resource}`, { method: 'DELETE' });
  if (response.headers.get('content-type')?.includes('application/json'))
    unwrap(await response.json());
  if (!response.ok) throw new Error();
  toolsChanged();
}

function usePanelRequest() {
  const generation = useRef(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(
    () => () => {
      generation.current++;
    },
    [],
  );

  const run = useCallback(
    async <T,>(
      task: () => Promise<T>,
      publish: (value: T) => void,
      failed?: (message: string, code?: string) => void,
    ) => {
      const current = ++generation.current;
      setBusy(true);
      setError(null);
      try {
        const value = await task();
        if (current === generation.current) publish(value);
      } catch (cause) {
        if (current !== generation.current) return;
        const safe = cause instanceof EngineeringError ? cause : null;
        const message = safe?.message || 'Could not complete the request. Try again.';
        setError(message);
        failed?.(message, safe?.code);
      } finally {
        if (current === generation.current) setBusy(false);
      }
    },
    [],
  );
  return { busy, error, run, setError };
}

function PanelStatus({ busy, error }: { busy: boolean; error: string | null }) {
  if (error) return <p role="alert">{error}</p>;
  return busy ? <p role="status">Working…</p> : null;
}

async function generateArtifact(format?: string) {
  const artifact = format
    ? await execute<Artifact>('model.export', { format })
    : await execute<Artifact>('model.preview');
  if (!/^[a-f0-9]{32}$/.test(artifact.artifact_id)) throw new Error();
  if (format) return { artifact };
  const response = await apiFetch(`${base}/preview/${artifact.artifact_id}`);
  if (!response.ok || response.headers.get('content-type')?.split(';')[0] !== 'image/png')
    throw new Error();
  return { artifact, preview: await response.blob() };
}

function useGrantRequest(resource: 'document' | 'vault') {
  const { busy, error, run, setError } = usePanelRequest();
  const [retry, setRetry] = useState(false);
  const remove = useCallback(
    (reason: string | null = null) => {
      void run(
        () => revoke(resource),
        () => {
          setRetry(false);
          setError(reason);
        },
        () => setRetry(true),
      );
      setError(reason);
    },
    [resource, run, setError],
  );
  const retryButton = retry ? (
    <button className="btn btn-sm" disabled={busy} onClick={() => remove()}>
      Retry removal
    </button>
  ) : null;
  return { busy, error, run, remove, retryButton };
}

function CadPanel({ initial }: { initial: string | null }) {
  const { busy, error, run, remove, retryButton } = useGrantRequest('document');
  const [part, setPart] = useState(initial);
  const [format, setFormat] = useState('step');
  const [result, setResult] = useState<{
    summary?: string;
    artifact?: Artifact;
    url?: string;
    message?: string;
  }>({});
  const url = result.url;
  useEffect(
    () => () => {
      if (url) URL.revokeObjectURL(url);
    },
    [url],
  );

  function failed(_message: string, code?: string) {
    setResult({});
    if (code === 'selection_changed' || code === 'selection_required') {
      setPart(null);
      toolsChanged();
    }
  }
  function generate(output?: string) {
    setResult({});
    void run(
      () => generateArtifact(output),
      ({ artifact, preview }) => {
        setResult({ artifact, url: preview ? URL.createObjectURL(preview) : undefined });
      },
      failed,
    );
  }
  const artifact = result.artifact;
  return (
    <section
      id="desktop-cad"
      className="card"
      data-tools-panel="cad"
      aria-labelledby="desktop-cad-title"
    >
      <h2 id="desktop-cad-title">SolidWorks CAD</h2>
      {retryButton ??
        (!part ? (
          <>
            <p>
              Choose a standalone local .sldprt part without external references, outside the PDM
              cache.
            </p>
            <div id="desktop-cad-setup" className="engineering-actions">
              <button
                className="btn btn-sm"
                disabled={busy}
                onClick={() =>
                  void run(
                    () => execute<{ installed?: boolean }>('status'),
                    (status) =>
                      setResult({
                        message:
                          status.installed === false
                            ? 'SolidWorks is not installed.'
                            : 'SolidWorks is available.',
                      }),
                    failed,
                  )
                }
              >
                Check SolidWorks
              </button>
              <button
                className="btn btn-sm btn-primary"
                disabled={busy}
                onClick={() =>
                  void run(
                    async () =>
                      unwrap(
                        await invoke<Envelope<{ file_name?: string }>>('desktop_pick_document'),
                      ),
                    (selection) => {
                      setPart(selection.file_name || 'Selected part');
                      setResult({});
                      toolsChanged();
                    },
                    failed,
                  )
                }
              >
                Choose part
              </button>
            </div>
          </>
        ) : (
          <>
            <div id="desktop-cad-selection" className="engineering-actions">
              <strong>{part}</strong>
              <button
                className="btn btn-sm"
                onClick={() => {
                  setPart(null);
                  setResult({});
                  remove();
                }}
              >
                Remove part
              </button>
            </div>
            <div id="desktop-cad-actions" className="engineering-actions">
              <button
                className="btn btn-sm"
                disabled={busy}
                onClick={() =>
                  void run(
                    () => execute('model.summary'),
                    (summary) => setResult({ summary: JSON.stringify(summary, null, 2) }),
                    failed,
                  )
                }
              >
                Summary
              </button>
              <button className="btn btn-sm" disabled={busy} onClick={() => generate()}>
                Preview
              </button>
              <select
                aria-label="Export format"
                value={format}
                disabled={busy}
                onChange={(event) => setFormat(event.target.value)}
              >
                {['step', 'stl', '3mf', 'glb'].map((value) => (
                  <option key={value} value={value}>
                    {value.toUpperCase()}
                  </option>
                ))}
              </select>
              <button className="btn btn-sm" disabled={busy} onClick={() => generate(format)}>
                Export
              </button>
            </div>
          </>
        ))}
      <PanelStatus busy={busy} error={error} />
      {result.summary && <pre id="desktop-cad-summary">{result.summary}</pre>}
      {url && <img src={url} alt={`Preview of ${part}`} />}
      {artifact && (
        <div id="desktop-cad-artifact" className="engineering-actions">
          <span>{artifact.file_name}</span>
          <button
            className="btn btn-sm"
            disabled={busy}
            onClick={() =>
              void run(
                () => invoke<boolean>('desktop_save_artifact', { id: artifact.artifact_id }),
                (saved) => setResult({ ...result, message: saved ? 'Saved.' : 'Save canceled.' }),
                failed,
              )
            }
          >
            Save
          </button>
        </div>
      )}
      {result.message && <p role="status">{result.message}</p>}
    </section>
  );
}

function checkVaults() {
  return execute<{ vaults: Vault[] }>('pdm.status');
}

function PdmPanel({ initial }: { initial: Vault | null }) {
  const { busy, error, run, remove, retryButton } = useGrantRequest('vault');
  const [vaults, setVaults] = useState<Vault[] | null>(null);
  const [selection, setSelection] = useState(initial);
  const [query, setQuery] = useState('');
  const [items, setItems] = useState<Item[] | null>(null);
  const [detail, setDetail] = useState<string | null>(null);

  const disconnect = useCallback(
    (reason: string | null = null) => {
      setSelection(null);
      setVaults(null);
      setQuery('');
      setItems(null);
      setDetail(null);
      remove(reason);
    },
    [remove],
  );

  useEffect(() => {
    if (!selection || busy) return;
    function verify() {
      void run(
        checkVaults,
        ({ vaults }) => {
          if (
            !vaults.some(
              (row) => row.vault === selection?.vault && row.identity === selection?.identity,
            )
          ) {
            disconnect('The signed-in PDM account changed. Check signed-in vaults again.');
          }
        },
        (message, code) => {
          if (code !== 'host_busy') disconnect(message);
        },
      );
    }
    window.addEventListener('focus', verify);
    const timer = window.setInterval(verify, verifyInterval);
    return () => {
      window.removeEventListener('focus', verify);
      window.clearInterval(timer);
    };
  }, [selection, busy, run, disconnect]);

  function failed(message: string, code?: string) {
    setVaults(null);
    setItems(null);
    setDetail(null);
    if (
      selection &&
      [
        'pdm_signed_out',
        'pdm_identity_changed',
        'selection_required',
        'selection_changed',
      ].includes(code ?? '')
    )
      disconnect(message);
  }
  function inspect(operation: 'pdm.lookup' | 'pdm.references', { document_id, folder_id }: Item) {
    setDetail(null);
    void run(
      () => execute(operation, { document_id, folder_id }),
      (value) => setDetail(JSON.stringify(value, null, 2)),
      failed,
    );
  }

  return (
    <section
      id="desktop-pdm"
      className="card"
      data-tools-panel="pdm"
      aria-labelledby="desktop-pdm-title"
    >
      <h2 id="desktop-pdm-title">SolidWorks PDM</h2>
      {retryButton ??
        (!selection ? (
          <>
            <button
              className="btn btn-sm"
              disabled={busy}
              onClick={() => void run(checkVaults, (result) => setVaults(result.vaults), failed)}
            >
              Check signed-in vaults
            </button>
            {vaults?.length === 0 && (
              <p role="status">No signed-in vaults. Sign in with the PDM client and check again.</p>
            )}
            {!!vaults?.length && (
              <ul id="desktop-pdm-vaults">
                {vaults.map(({ vault, user, identity }) => (
                  <li key={vault} data-pdm-vault={vault}>
                    <strong>
                      {vault} — {user}
                    </strong>
                    <p>
                      Uses your signed-in account. PDM may show its own sign-in dialog. Check the
                      account before connecting.
                    </p>
                    <button
                      className="btn btn-sm btn-primary"
                      disabled={busy}
                      onClick={() =>
                        void run(
                          () => post<{ vault: string; user: string }>('vault', { vault, identity }),
                          (result) => {
                            setSelection({ ...result, identity });
                            setVaults(null);
                            toolsChanged();
                          },
                          failed,
                        )
                      }
                    >
                      Connect to vault
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </>
        ) : (
          <>
            <div id="desktop-pdm-selection" className="engineering-actions">
              <strong>
                {selection.vault} — {selection.user}
              </strong>
              <button className="btn btn-sm" onClick={() => disconnect()}>
                Disconnect vault
              </button>
            </div>
            <form
              id="desktop-pdm-search"
              className="engineering-actions"
              onSubmit={(event) => {
                event.preventDefault();
                if (busy || !query.trim()) return;
                setItems(null);
                setDetail(null);
                void run(
                  () => execute<{ items: Item[] }>('pdm.search', { query: query.trim() }),
                  (result) => setItems(result.items),
                  failed,
                );
              }}
            >
              <input
                type="search"
                aria-label="Search vault"
                placeholder="Search vault"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
              />
              <button className="btn btn-sm" disabled={busy || !query.trim()}>
                Search
              </button>
            </form>
            {items?.length === 0 && <p role="status">No matching documents.</p>}
            {!!items?.length && (
              <ul id="desktop-pdm-results">
                {items.map((item) => {
                  const key = `${item.folder_id}-${item.document_id}`;
                  return (
                    <li key={key} data-pdm-document={key} className="engineering-actions">
                      <strong>{item.name}</strong>
                      {item.revision && <span>Revision {item.revision}</span>}
                      <button
                        className="btn btn-sm"
                        disabled={busy}
                        onClick={() => inspect('pdm.lookup', item)}
                      >
                        Look up
                      </button>
                      <button
                        className="btn btn-sm"
                        disabled={busy}
                        onClick={() => inspect('pdm.references', item)}
                      >
                        References
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}
            {detail && <pre id="desktop-pdm-detail">{detail}</pre>}
          </>
        ))}
      <PanelStatus busy={busy} error={error} />
    </section>
  );
}

export function DesktopEngineering() {
  const [initial, setInitial] = useState<{ document: string | null; vault: Vault | null }>();
  const { run, error, busy } = usePanelRequest();
  const load = useCallback(
    () =>
      void run(async () => {
        const response = await apiFetch(`${base}/selection`);
        if (!response.ok) throw new Error();
        return response.json();
      }, setInitial),
    [run],
  );
  useEffect(load, [load]);
  return (
    <div id="desktop-engineering">
      {initial ? (
        <>
          <CadPanel initial={initial.document} />
          <PdmPanel initial={initial.vault} />
        </>
      ) : (
        <>
          <PanelStatus busy={busy} error={error} />
          {error && (
            <button className="btn btn-sm" onClick={load}>
              Retry
            </button>
          )}
        </>
      )}
    </div>
  );
}
