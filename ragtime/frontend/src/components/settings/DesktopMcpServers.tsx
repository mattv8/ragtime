import { useCallback, useEffect, useRef, useState } from 'react';
import { apiFetch } from '@/api/client';
import { invoke } from '@tauri-apps/api/core';
import './DesktopMcpServers.css';

type Transport = 'stdio' | 'streamable_http' | 'sse';
type AuthMode = 'none' | 'bearer' | 'headers' | 'oauth';
type SecretAction = 'keep' | 'replace' | 'clear';
interface Draft {
  name: string;
  transport: Transport;
  url?: string;
  command?: string;
  args?: string[];
  cwd?: string;
  env?: Record<string, string>;
  auth?: { mode: AuthMode; token?: string; headers?: Record<string, string> };
}
interface Tool {
  name: string;
  description?: string;
  input_schema?: unknown;
}
interface Server {
  id: string;
  name: string;
  transport: Transport;
  url?: string;
  command?: string;
  args?: string[];
  cwd?: string;
  auth_mode: AuthMode;
  has_secrets: boolean;
  status: string;
  tools: Tool[];
}
type PendingAction = { kind: 'remove' | 'refresh'; id: string };
interface Operation {
  id: string;
  status: 'testing' | 'sign_in' | 'ready' | 'failed';
  authorization_url?: string;
  tools?: Tool[];
  error?: string;
}

const base = '/desktop/mcp/servers';
const emptyDraft = (): Draft => ({
  name: '',
  transport: 'streamable_http',
  url: '',
  auth: { mode: 'none' },
});
const transportLabels: Record<Transport, string> = {
  streamable_http: 'Streamable HTTP',
  sse: 'Legacy SSE',
  stdio: 'Local command (stdio)',
};
const statusLabels: Record<string, string> = {
  ready: 'Ready',
  testing: 'Testing',
  sign_in: 'Sign in required',
  failed: 'Failed',
};
const operationMessages: Record<Exclude<Operation['status'], 'failed'>, string> = {
  testing: 'Testing connection…',
  sign_in: 'Finish sign-in in your browser.',
  ready: 'Connection works. Review the tools and save.',
};
const ADD_BUTTON_ID = 'desktop-mcp-add-server';
const removeButtonId = (id: string) => `desktop-mcp-remove-${id}`;
const refreshButtonId = (id: string) => `desktop-mcp-refresh-${id}`;
const removePromptId = (id: string) => `desktop-mcp-remove-prompt-${id}`;
const refreshPromptId = (id: string) => `desktop-mcp-refresh-prompt-${id}`;
const removeCancelId = (id: string) => `desktop-mcp-cancel-removal-${id}`;
const refreshCancelId = (id: string) => `desktop-mcp-cancel-refresh-${id}`;
const json = (body: unknown): RequestInit => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
});
function operationMessage(operation: Operation): string {
  if (operation.status === 'failed')
    return operation.error || 'Test failed. Check your configuration and try again.';
  return operationMessages[operation.status];
}
async function fetchJson<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await apiFetch(path, options);
  if (!response.ok) throw new Error('Request failed');
  return response.json() as Promise<T>;
}
function parseObject(value: string): Record<string, string> {
  const parsed: unknown = JSON.parse(value || '{}');
  if (
    !parsed ||
    typeof parsed !== 'object' ||
    Array.isArray(parsed) ||
    Object.values(parsed).some((item) => typeof item !== 'string')
  )
    throw new Error('Expected an object of strings');
  return parsed as Record<string, string>;
}
function parseDraft(value: string): Draft {
  const candidate: unknown = JSON.parse(value);
  if (!candidate || typeof candidate !== 'object' || Array.isArray(candidate)) throw new Error();
  const item = candidate as Record<string, unknown>;
  const allowed = ['name', 'transport', 'url', 'command', 'args', 'cwd', 'env', 'auth'];
  if (
    Object.keys(item).some((key) => !allowed.includes(key)) ||
    typeof item.name !== 'string' ||
    !item.name.trim() ||
    (item.transport !== undefined &&
      (typeof item.transport !== 'string' ||
        !['stdio', 'streamable_http', 'sse'].includes(item.transport))) ||
    ['url', 'command', 'cwd'].some((key) => item[key] != null && typeof item[key] !== 'string') ||
    (item.args !== undefined &&
      (!Array.isArray(item.args) || item.args.some((arg) => typeof arg !== 'string')))
  )
    throw new Error();
  if (item.env !== undefined) parseObject(JSON.stringify(item.env));
  if (item.auth !== undefined) {
    if (!item.auth || typeof item.auth !== 'object' || Array.isArray(item.auth)) throw new Error();
    const auth = item.auth as Record<string, unknown>;
    if (
      Object.keys(auth).some((key) => !['mode', 'token', 'headers'].includes(key)) ||
      typeof auth.mode !== 'string' ||
      !['none', 'bearer', 'headers', 'oauth'].includes(auth.mode) ||
      (auth.token != null && typeof auth.token !== 'string')
    )
      throw new Error();
    if (auth.headers !== undefined) parseObject(JSON.stringify(auth.headers));
  }
  return {
    ...item,
    transport: (item.transport || (item.command ? 'stdio' : 'streamable_http')) as Transport,
  } as Draft;
}

export function DesktopMcpServers() {
  const [servers, setServers] = useState<Server[]>([]);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [editing, setEditing] = useState<string>();
  const [operation, setOperation] = useState<Operation>();
  const [operationOwner, setOperationOwner] = useState<string>();
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [saving, setSaving] = useState(false);
  const [confirmed, setConfirmed] = useState(false);
  const [pending, setPending] = useState<PendingAction>();
  const [importText, setImportText] = useState('');
  const [argsText, setArgsText] = useState('[]');
  const [envText, setEnvText] = useState('{}');
  const [headersText, setHeadersText] = useState('{}');
  const [envAction, setEnvAction] = useState<SecretAction>('replace');
  const [authAction, setAuthAction] = useState<SecretAction>('replace');
  const [canKeep, setCanKeep] = useState(false);
  const [reauthorize, setReauthorize] = useState(false);
  const active = useRef<string>();
  const generation = useRef(0);
  const mounted = useRef(true);
  const refreshing = useRef(false);
  const restoreFocus = useRef<string>();

  const cancelOperation = useCallback(() => {
    generation.current++;
    const id = active.current;
    active.current = undefined;
    setOperation(undefined);
    if (id)
      void apiFetch(`${base}/test/${encodeURIComponent(id)}`, { method: 'DELETE' }).catch(() => {});
  }, []);
  const load = useCallback(async () => {
    try {
      const result = await fetchJson<Server[]>(base);
      if (mounted.current) setServers(result);
    } catch {
      if (mounted.current) setError('Could not load MCP servers.');
    }
  }, []);
  const reconcileRefresh = useCallback(
    async (current: number) => {
      await load();
      window.dispatchEvent(new Event('ragtime-desktop-tools-changed'));
      if (mounted.current && generation.current === current) setBusy(false);
    },
    [load],
  );
  const cancelRefresh = useCallback(async () => {
    generation.current++;
    const current = generation.current;
    const id = active.current;
    active.current = undefined;
    refreshing.current = false;
    setOperation(undefined);
    try {
      if (id) {
        const response = await apiFetch(`${base}/test/${encodeURIComponent(id)}`, {
          method: 'DELETE',
        });
        if (!response.ok && response.status !== 404) throw new Error();
      }
    } catch {
      if (mounted.current && generation.current === current)
        setError('Could not confirm refresh cancellation. Check the server again.');
    }
    await reconcileRefresh(current);
  }, [reconcileRefresh]);
  useEffect(() => {
    const version = generation;
    mounted.current = true;
    void load();
    return () => {
      mounted.current = false;
      version.current++;
      if (active.current) {
        const wasRefresh = refreshing.current;
        void apiFetch(`${base}/test/${encodeURIComponent(active.current)}`, {
          method: 'DELETE',
        })
          .catch(() => {})
          .finally(() => {
            if (wasRefresh) window.dispatchEvent(new Event('ragtime-desktop-tools-changed'));
          });
      }
      refreshing.current = false;
      active.current = undefined;
    };
  }, [load]);
  useEffect(() => {
    if (!operation || (operation.status !== 'testing' && operation.status !== 'sign_in')) return;
    const current = generation.current;
    const timer = window.setTimeout(async () => {
      try {
        const next = await fetchJson<Operation>(`${base}/test/${encodeURIComponent(operation.id)}`);
        if (mounted.current && generation.current === current) setOperation(next);
      } catch {
        if (mounted.current && generation.current === current) {
          if (refreshing.current) {
            setError('The refresh could not be checked. Reloading servers.');
            void cancelRefresh();
            return;
          }
          void apiFetch(`${base}/test/${encodeURIComponent(operation.id)}`, {
            method: 'DELETE',
          }).catch(() => {});
          active.current = undefined;
          setOperation(undefined);
          setError('The test expired or could not be checked. Test again.');
        }
      }
    }, 1500);
    return () => window.clearTimeout(timer);
  }, [operation, cancelRefresh]);
  useEffect(() => {
    if (refreshing.current && (operation?.status === 'ready' || operation?.status === 'failed')) {
      refreshing.current = false;
      void reconcileRefresh(generation.current);
    }
  }, [operation, reconcileRefresh]);
  // Cancel takes focus when an inline confirmation opens.
  useEffect(() => {
    if (!pending) return;
    const cancel =
      pending.kind === 'remove' ? removeCancelId(pending.id) : refreshCancelId(pending.id);
    document.getElementById(cancel)?.focus();
  }, [pending]);
  // Returns focus to the control that opened a closed confirmation, once that control can take it.
  useEffect(() => {
    const target = restoreFocus.current;
    if (!target) return;
    const element = document.getElementById(target) as HTMLButtonElement | null;
    if (!element || element.disabled) return;
    restoreFocus.current = undefined;
    element.focus();
  });

  function change(next: Draft) {
    cancelOperation();
    setBusy(false);
    setConfirmed(false);
    setError('');
    setReauthorize(false);
    if (
      draft &&
      (draft.transport !== next.transport ||
        draft.url !== next.url ||
        draft.command !== next.command ||
        draft.cwd !== next.cwd ||
        draft.auth?.mode !== next.auth?.mode)
    ) {
      next = { ...next, auth: { mode: next.auth?.mode || 'none' } };
      setEnvText('{}');
      setHeadersText('{}');
      setEnvAction('replace');
      setAuthAction('replace');
      setCanKeep(false);
    }
    setDraft(next);
  }
  function open(server?: Server, fresh = false) {
    cancelOperation();
    setPending(undefined);
    setImportText('');
    setError('');
    setEditing(server?.id);
    setConfirmed(false);
    setArgsText(JSON.stringify(server?.args || [], null, 2));
    setEnvText('{}');
    setHeadersText('{}');
    setCanKeep(!!server);
    setEnvAction(server ? 'keep' : 'replace');
    setAuthAction(server ? 'keep' : 'replace');
    setReauthorize(fresh);
    setDraft(
      server
        ? {
            name: server.name,
            transport: server.transport,
            url: server.url,
            command: server.command,
            args: server.args,
            cwd: server.cwd,
            auth: { mode: server.auth_mode },
          }
        : emptyDraft(),
    );
  }
  async function start(path: string, body?: unknown, ownerId?: string) {
    cancelOperation();
    setPending(undefined);
    const isRefresh = body === undefined;
    refreshing.current = isRefresh;
    const current = generation.current;
    setBusy(true);
    setError('');
    try {
      const result = await fetchJson<Operation>(
        path,
        body === undefined ? { method: 'POST' } : json(body),
      );
      if (!mounted.current || current !== generation.current) {
        void apiFetch(`${base}/test/${encodeURIComponent(result.id)}`, { method: 'DELETE' })
          .catch(() => {})
          .finally(() => {
            if (isRefresh) window.dispatchEvent(new Event('ragtime-desktop-tools-changed'));
          });
        return;
      }
      active.current = result.id;
      setOperationOwner(ownerId);
      setOperation(result);
    } catch {
      if (mounted.current && current === generation.current) {
        refreshing.current = false;
        setError('Could not start the test.');
      }
    } finally {
      if (mounted.current && current === generation.current && !refreshing.current) setBusy(false);
    }
  }
  function test() {
    if (!draft) return;
    try {
      const args: unknown = JSON.parse(argsText);
      if (!Array.isArray(args) || args.some((item) => typeof item !== 'string')) throw new Error();
      const { env: _env, auth: _auth, ...publicDraft } = draft;
      const env = envAction === 'replace' ? parseObject(envText) : {};
      const headers =
        draft.auth?.mode === 'headers' && authAction === 'replace' ? parseObject(headersText) : {};
      if (
        canKeep &&
        ((envAction === 'replace' && !Object.keys(env).length) ||
          (draft.auth?.mode === 'headers' &&
            authAction === 'replace' &&
            !Object.keys(headers).length) ||
          (draft.auth?.mode === 'bearer' && authAction === 'replace' && !draft.auth.token?.trim()))
      ) {
        setError('Enter replacement values, or choose Keep or Clear.');
        return;
      }
      const config = {
        ...publicDraft,
        args,
        ...(envAction === 'clear' ||
        (envAction === 'replace' && (!canKeep || Object.keys(env).length))
          ? { env }
          : {}),
        auth: {
          mode: draft.auth?.mode || 'none',
          ...(draft.auth?.mode === 'headers' &&
          (authAction === 'clear' ||
            (authAction === 'replace' && (!canKeep || Object.keys(headers).length)))
            ? { headers }
            : {}),
          ...(draft.auth?.mode === 'bearer' &&
          (authAction === 'clear' || (authAction === 'replace' && (!canKeep || !!draft.auth.token)))
            ? { token: authAction === 'clear' ? null : draft.auth.token || null }
            : {}),
        },
      };
      void start(`${base}/test`, {
        config,
        ...(editing ? { server_id: editing } : {}),
        ...(reauthorize ? { reauthorize: true } : {}),
      });
    } catch {
      setError(
        'Arguments must be a JSON array of strings; environment and headers must be JSON objects of strings.',
      );
    }
  }
  async function save() {
    if (!operation || operation.status !== 'ready') return;
    setBusy(true);
    setSaving(true);
    try {
      const response = await apiFetch(editing ? `${base}/${encodeURIComponent(editing)}` : base, {
        ...json({ test_id: operation.id }),
        method: editing ? 'PUT' : 'POST',
      });
      if (!response.ok) throw new Error();
      active.current = undefined;
      generation.current++;
      setOperation(undefined);
      setDraft(null);
      setImportText('');
      await load();
      window.dispatchEvent(new Event('ragtime-desktop-tools-changed'));
    } catch {
      setError('Could not save. The test may have expired; test again.');
      cancelOperation();
    } finally {
      if (mounted.current) {
        setBusy(false);
        setSaving(false);
      }
    }
  }
  async function remove(id: string) {
    // Close the confirmation at once so it cannot be confirmed twice; focus goes to a stable control.
    restoreFocus.current = ADD_BUTTON_ID;
    setPending(undefined);
    try {
      const response = await apiFetch(`${base}/${encodeURIComponent(id)}`, { method: 'DELETE' });
      if (!response.ok) throw new Error();
      await load();
      window.dispatchEvent(new Event('ragtime-desktop-tools-changed'));
    } catch {
      restoreFocus.current = removeButtonId(id);
      setError('Could not remove the server.');
    }
  }
  function importDraft() {
    try {
      const imported = parseDraft(importText);
      change(imported);
      setDraft(imported);
      setImportText('');
      setArgsText(JSON.stringify(imported.args || [], null, 2));
      setEnvText(JSON.stringify(imported.env || {}, null, 2));
      setHeadersText(JSON.stringify(imported.auth?.headers || {}, null, 2));
      setCanKeep(false);
      setEnvAction('replace');
      setAuthAction('replace');
    } catch {
      setError('Invalid server JSON.');
    }
  }
  const renderOperation = (current: Operation) => (
    <div data-mcp-test={current.id}>
      {current.status === 'failed' ? (
        <p role="alert">{operationMessage(current)}</p>
      ) : (
        <p role="status">{operationMessage(current)}</p>
      )}
      {current.authorization_url && current.status === 'sign_in' && (
        <button
          type="button"
          className="btn btn-sm btn-secondary"
          onClick={() =>
            void invoke('desktop_open_link', { url: current.authorization_url }).catch(() =>
              setError('Could not open sign-in.'),
            )
          }
        >
          Open sign-in
        </button>
      )}
      <ul data-mcp-test-tools={current.id}>
        {current.tools?.map((tool) => (
          <li key={tool.name} data-mcp-tool={tool.name}>
            {tool.name}
            {tool.description && ` — ${tool.description}`}
          </li>
        ))}
      </ul>
      {!draft && (
        <button
          type="button"
          className="btn btn-sm btn-secondary"
          disabled={current.status === 'ready' || current.status === 'failed'}
          onClick={() => void cancelRefresh()}
        >
          Cancel
        </button>
      )}
    </div>
  );
  const operationOwnerListed = !!operationOwner && servers.some((s) => s.id === operationOwner);
  return (
    <section id="desktop-mcp-servers">
      <p>
        Connections make tools available to grant separately in each chat. Local commands run on
        your computer when tested.
      </p>
      {servers.map((server) => (
        <article key={server.id} data-mcp-server={server.id}>
          <h3>{server.name}</h3>
          <p className="mcp-server-meta">
            <span className="mcp-status-badge" data-mcp-status={server.status}>
              {statusLabels[server.status] ?? server.status}
            </span>
            <span className="mcp-transport">{transportLabels[server.transport]}</span>
          </p>
          <ul data-mcp-tool-list={server.id}>
            {server.tools.map((tool) => (
              <li key={tool.name} data-mcp-tool={tool.name}>
                {tool.name}
                {tool.description && ` — ${tool.description}`}
              </li>
            ))}
          </ul>
          <div className="mcp-server-actions" data-mcp-actions={server.id}>
            {pending?.id === server.id && pending.kind === 'refresh' ? (
              <>
                <span id={refreshPromptId(server.id)}>
                  Run {server.command || 'this command'} to refresh {server.name}?
                </span>
                <button
                  type="button"
                  className="btn btn-sm btn-primary"
                  aria-describedby={refreshPromptId(server.id)}
                  disabled={busy}
                  onClick={() => {
                    restoreFocus.current = refreshButtonId(server.id);
                    void start(
                      `${base}/${encodeURIComponent(server.id)}/refresh`,
                      undefined,
                      server.id,
                    );
                  }}
                >
                  Confirm refresh
                </button>
                <button
                  id={refreshCancelId(server.id)}
                  type="button"
                  className="btn btn-sm btn-secondary"
                  disabled={busy}
                  onClick={() => {
                    restoreFocus.current = refreshButtonId(server.id);
                    setPending(undefined);
                  }}
                >
                  Cancel refresh
                </button>
              </>
            ) : pending?.id === server.id && pending.kind === 'remove' ? (
              <>
                <span id={removePromptId(server.id)}>Remove this server?</span>
                <button
                  type="button"
                  className="btn btn-sm btn-danger"
                  aria-describedby={removePromptId(server.id)}
                  disabled={busy}
                  onClick={() => void remove(server.id)}
                >
                  Confirm remove
                </button>
                <button
                  id={removeCancelId(server.id)}
                  type="button"
                  className="btn btn-sm btn-secondary"
                  disabled={busy}
                  onClick={() => {
                    restoreFocus.current = removeButtonId(server.id);
                    setPending(undefined);
                  }}
                >
                  Cancel removal
                </button>
              </>
            ) : (
              <>
                <button
                  type="button"
                  className="btn btn-sm btn-secondary"
                  disabled={busy || !!draft}
                  onClick={() => open(server)}
                >
                  Edit
                </button>
                <button
                  id={refreshButtonId(server.id)}
                  type="button"
                  className="btn btn-sm btn-secondary"
                  disabled={busy || !!draft}
                  onClick={() => {
                    if (server.transport === 'stdio') {
                      setPending({ kind: 'refresh', id: server.id });
                    } else {
                      void start(
                        `${base}/${encodeURIComponent(server.id)}/refresh`,
                        undefined,
                        server.id,
                      );
                    }
                  }}
                >
                  Refresh
                </button>
                {server.auth_mode === 'oauth' && (
                  <button
                    type="button"
                    className="btn btn-sm btn-secondary"
                    disabled={busy || !!draft}
                    onClick={() => open(server, true)}
                  >
                    Reauthenticate
                  </button>
                )}
                <button
                  id={removeButtonId(server.id)}
                  type="button"
                  className="btn btn-sm btn-danger"
                  disabled={busy || !!draft}
                  onClick={() => setPending({ kind: 'remove', id: server.id })}
                >
                  Remove
                </button>
              </>
            )}
          </div>
          {operation && operationOwner === server.id && renderOperation(operation)}
        </article>
      ))}
      {!draft && (
        <button
          id={ADD_BUTTON_ID}
          type="button"
          className="btn btn-sm btn-primary"
          disabled={busy}
          onClick={() => open()}
        >
          Add server
        </button>
      )}
      {draft && (
        <form
          id="desktop-mcp-draft"
          onSubmit={(event) => {
            event.preventDefault();
            void save();
          }}
        >
          <fieldset disabled={saving}>
            {reauthorize && (
              <p>Test to start fresh sign-in. Saved credentials remain unchanged until you save.</p>
            )}
            {editing && (
              <p>Saved secret values are hidden. Keep, replace, or clear each set below.</p>
            )}
            <details id="desktop-mcp-import-json">
              <summary>Import from JSON</summary>
              <label>
                Import JSON
                <textarea
                  value={importText}
                  onChange={(event) => setImportText(event.target.value)}
                />
              </label>
              <button type="button" className="btn btn-sm btn-secondary" onClick={importDraft}>
                Import draft
              </button>
            </details>
            <label>
              Name
              <input
                value={draft.name}
                onChange={(event) => change({ ...draft, name: event.target.value })}
              />
            </label>
            <label>
              Transport
              <select
                value={draft.transport}
                onChange={(event) =>
                  change({ ...draft, transport: event.target.value as Transport })
                }
              >
                <option value="streamable_http">{transportLabels.streamable_http}</option>
                <option value="sse">{transportLabels.sse}</option>
                <option value="stdio">{transportLabels.stdio}</option>
              </select>
            </label>
            {draft.transport === 'stdio' ? (
              <>
                <label>
                  Command
                  <input
                    value={draft.command || ''}
                    placeholder="/absolute/path/to/executable"
                    aria-describedby="desktop-mcp-command-help"
                    onChange={(event) => change({ ...draft, command: event.target.value })}
                  />
                </label>
                <p id="desktop-mcp-command-help">
                  Enter the absolute path of an executable file. PATH lookup and shell commands are
                  not used.
                </p>
                <label>
                  Arguments (JSON)
                  <textarea
                    value={argsText}
                    onChange={(event) => {
                      change(draft);
                      setArgsText(event.target.value);
                      setDraft({ ...draft, auth: { mode: draft.auth?.mode || 'none' } });
                      setEnvText('{}');
                      setHeadersText('{}');
                      setEnvAction('replace');
                      setAuthAction('replace');
                      setCanKeep(false);
                    }}
                  />
                </label>
                <label>
                  Working directory
                  <input
                    value={draft.cwd || ''}
                    onChange={(event) => change({ ...draft, cwd: event.target.value })}
                  />
                </label>
                {canKeep && (
                  <label>
                    Environment handling
                    <select
                      value={envAction}
                      onChange={(event) => {
                        change(draft);
                        setEnvAction(event.target.value as SecretAction);
                      }}
                    >
                      <option value="keep">Keep saved environment</option>
                      <option value="replace">Replace environment</option>
                      <option value="clear">Clear environment</option>
                    </select>
                  </label>
                )}
                {envAction === 'replace' && (
                  <label>
                    Environment (JSON)
                    <textarea
                      value={envText}
                      onChange={(event) => {
                        change(draft);
                        setEnvText(event.target.value);
                      }}
                    />
                  </label>
                )}
                <label>
                  <input
                    type="checkbox"
                    checked={confirmed}
                    onChange={(event) => setConfirmed(event.target.checked)}
                  />{' '}
                  I understand testing runs this command on my computer.
                </label>
              </>
            ) : (
              <label>
                URL
                <input
                  value={draft.url || ''}
                  onChange={(event) => change({ ...draft, url: event.target.value })}
                />
              </label>
            )}
            <label>
              Authentication
              <select
                value={draft.auth?.mode || 'none'}
                onChange={(event) =>
                  change({ ...draft, auth: { mode: event.target.value as AuthMode } })
                }
              >
                <option value="none">None</option>
                <option value="bearer">Bearer token</option>
                <option value="headers">Headers</option>
                <option value="oauth">Browser sign-in</option>
              </select>
            </label>
            {(draft.auth?.mode === 'bearer' || draft.auth?.mode === 'headers') && canKeep && (
              <label>
                {draft.auth.mode === 'bearer' ? 'Token handling' : 'Headers handling'}
                <select
                  value={authAction}
                  onChange={(event) => {
                    change(draft);
                    setAuthAction(event.target.value as SecretAction);
                  }}
                >
                  <option value="keep">
                    Keep saved {draft.auth.mode === 'bearer' ? 'token' : 'headers'}
                  </option>
                  <option value="replace">Replace</option>
                  {draft.auth.mode === 'headers' && <option value="clear">Clear</option>}
                </select>
              </label>
            )}
            {draft.auth?.mode === 'bearer' && <p>Select None to remove the saved token.</p>}
            {draft.auth?.mode === 'bearer' && authAction === 'replace' && (
              <label>
                Token
                <input
                  type="password"
                  value={draft.auth.token || ''}
                  onChange={(event) =>
                    change({ ...draft, auth: { ...draft.auth!, token: event.target.value } })
                  }
                />
              </label>
            )}
            {draft.auth?.mode === 'headers' && authAction === 'replace' && (
              <label>
                Headers (JSON)
                <textarea
                  value={headersText}
                  onChange={(event) => {
                    change(draft);
                    setHeadersText(event.target.value);
                  }}
                />
              </label>
            )}
            <div className="mcp-server-actions">
              <button
                type="button"
                className="btn btn-sm btn-secondary"
                disabled={
                  busy ||
                  !draft.name ||
                  (draft.transport === 'stdio' && (!confirmed || !draft.command?.trim()))
                }
                onClick={test}
              >
                Test connection
              </button>
              <button
                type="submit"
                className="btn btn-sm btn-primary"
                disabled={busy || operation?.status !== 'ready'}
              >
                Save
              </button>
              <button
                type="button"
                className="btn btn-sm btn-secondary"
                disabled={saving}
                onClick={() => {
                  cancelOperation();
                  setBusy(false);
                  setDraft(null);
                  setImportText('');
                }}
              >
                Cancel
              </button>
            </div>
          </fieldset>
        </form>
      )}
      {operation && !operationOwnerListed && renderOperation(operation)}
      {error && <p role="alert">{error}</p>}
    </section>
  );
}
