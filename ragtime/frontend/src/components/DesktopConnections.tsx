import { useEffect, useRef, useState, type InputHTMLAttributes } from 'react';
import { apiFetch } from '@/api/client';
import '@/styles/desktop-connections.css';

const base = '/desktop/connections';
const kinds = {
  postgres: 'PostgreSQL',
  mysql: 'MySQL',
  mssql: 'SQL Server',
  http: 'HTTPS',
  ssh: 'SSH',
  odoo: 'Odoo over SSH',
};
type Kind = keyof typeof kinds;
type Connection = { id: string; kind: Kind; name: string; host: string; table: string };
const blank = {
  kind: 'postgres' as Kind,
  name: '',
  host: '',
  port: '',
  username: '',
  password: '',
  database: '',
  table: '',
  host_key: '',
  path: '',
  odoo_user_id: '',
};

function settings(draft: typeof blank) {
  const {
    kind,
    name,
    host,
    port,
    password,
    username,
    database,
    table,
    host_key,
    path,
    odoo_user_id,
  } = draft;
  const common = { kind, name, host, port: Number(port), password };
  switch (kind) {
    case 'http':
      return { ...common, path };
    case 'ssh':
      return { ...common, username, host_key };
    case 'odoo':
      return { ...common, username, host_key, database, path, odoo_user_id: Number(odoo_user_id) };
    default:
      return { ...common, username, database, table };
  }
}

function sample(kind: Kind) {
  switch (kind) {
    case 'http':
      return {};
    case 'ssh':
      return { command: 'hostname' };
    case 'odoo':
      return { model: 'res.users', fields: ['id'], query: '', limit: 1 };
    default:
      return { limit: 10 };
  }
}

async function post<T>(path: string, body: object): Promise<T> {
  const response = await apiFetch(base + path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error();
  return response.json();
}

export function DesktopConnections() {
  const [connections, setConnections] = useState<Connection[]>([]);
  const [draft, setDraft] = useState(blank);
  const [verified, setVerified] = useState(false);
  const [busy, setBusy] = useState('Loading connections…');
  const [error, setError] = useState('');
  const [reading, setReading] = useState('');
  const [result, setResult] = useState<{ id: string; text: string }>();
  const generation = useRef(0);
  const http = draft.kind === 'http';
  const odoo = draft.kind === 'odoo';
  const ssh = draft.kind === 'ssh' || odoo;

  useEffect(() => {
    let active = true;
    async function load() {
      try {
        const response = await apiFetch(base);
        if (!response.ok) throw new Error();
        const items: Connection[] = await response.json();
        if (active) setConnections(items);
      } catch {
        if (active) setError('Could not load connections. Reopen Tools to try again.');
      } finally {
        if (active) setBusy('');
      }
    }
    void load();
    return () => {
      active = false;
      generation.current += 1;
    };
  }, []);

  function resetRead() {
    generation.current += 1;
    setReading('');
    setResult(undefined);
    setError('');
  }

  function edit(next: typeof blank) {
    resetRead();
    setVerified(false);
    setDraft(next);
  }

  function field(
    key: Exclude<keyof typeof blank, 'kind'>,
    label: string,
    props: InputHTMLAttributes<HTMLInputElement> = {},
  ) {
    return (
      <label>
        {label}
        <input
          required
          {...props}
          value={draft[key]}
          onChange={({ target }) => {
            const next = { ...draft, [key]: target.value };
            if (key === 'host' || key === 'port') {
              next.password = '';
              next.host_key = '';
            }
            edit(next);
          }}
        />
      </label>
    );
  }

  async function check() {
    if (busy) return;
    resetRead();
    setVerified(false);
    setBusy('Testing connection…');
    try {
      const response = await post<{ ok: boolean }>('/test', settings(draft));
      if (response.ok !== true) throw new Error();
      setVerified(true);
    } catch {
      setError('Read check failed. Check the host, credentials and permissions.');
    } finally {
      setBusy('');
    }
  }

  async function save() {
    if (!verified || busy) return;
    resetRead();
    setBusy('Saving connection…');
    setVerified(false);
    try {
      const item = await post<Connection>('', settings(draft));
      window.dispatchEvent(new Event('ragtime-desktop-tools-changed'));
      setConnections((items) => [...items, item]);
      setDraft({ ...blank, kind: draft.kind });
    } catch {
      setError('Could not save the connection. Test the settings again.');
    } finally {
      setBusy('');
    }
  }

  async function read({ id, kind }: Connection) {
    resetRead();
    const current = generation.current;
    setReading(id);
    try {
      const data = await post<unknown>(`/${encodeURIComponent(id)}/read`, sample(kind));
      if (current === generation.current) setResult({ id, text: JSON.stringify(data, null, 2) });
    } catch {
      if (current === generation.current) setError('Could not read from this connection.');
    } finally {
      if (current === generation.current) setReading('');
    }
  }

  async function remove(id: string) {
    resetRead();
    setBusy('Removing connection…');
    try {
      const response = await apiFetch(`${base}/${encodeURIComponent(id)}`, { method: 'DELETE' });
      if (!response.ok) throw new Error();
      setConnections((items) => items.filter((item) => item.id !== id));
      window.dispatchEvent(new Event('ragtime-desktop-tools-changed'));
    } catch {
      setError('Could not remove the connection. Choose Remove to retry.');
    } finally {
      setBusy('');
    }
  }

  return (
    <section id="desktop-connections" aria-labelledby="desktop-connections-title">
      <h2 id="desktop-connections-title">Connections</h2>
      <ul id="desktop-connection-list">
        {connections.map((item) => (
          <li key={item.id} data-desktop-connection={item.id}>
            <div>
              <strong>{item.name}</strong> · {kinds[item.kind]} · {item.host}
              {item.table && ` · ${item.table}`}
            </div>
            <button
              type="button"
              className="btn btn-sm"
              disabled={!!busy || reading === item.id}
              aria-label={`Read ${item.name}`}
              onClick={() => void read(item)}
            >
              Read sample
            </button>
            <button
              type="button"
              className="btn btn-sm btn-danger"
              disabled={!!busy}
              aria-label={`Remove ${item.name}`}
              onClick={() => void remove(item.id)}
            >
              Remove
            </button>
            {reading === item.id && <span role="status">Reading…</span>}
            {result?.id === item.id && <pre id="desktop-connection-result">{result.text}</pre>}
          </li>
        ))}
      </ul>
      <form
        id="desktop-connection-form"
        autoComplete="off"
        onSubmit={(event) => {
          event.preventDefault();
          void check();
        }}
      >
        <fieldset disabled={!!busy} id="desktop-connection-fields">
          <legend>Add a connection</legend>
          <label>
            Type
            <select
              value={draft.kind}
              onChange={({ target }) => edit({ ...blank, kind: target.value as Kind })}
            >
              {Object.entries(kinds).map(([key, label]) => (
                <option key={key} value={key}>
                  {label}
                </option>
              ))}
            </select>
          </label>
          {field('name', 'Name', {
            maxLength: 48,
            pattern: String.raw`[a-zA-Z0-9][a-zA-Z0-9 _.\-]*`,
          })}
          {field('host', 'Host', {
            maxLength: 253,
            pattern: String.raw`[a-zA-Z0-9][a-zA-Z0-9.\-]*`,
          })}
          {field('port', 'Port', { type: 'number', min: 1, max: 65535 })}
          {!http && field('username', 'Username', { maxLength: 128 })}
          {field('password', http ? 'Bearer token (optional)' : 'Password', {
            type: 'password',
            required: !http,
            autoComplete: 'new-password',
          })}
          {ssh &&
            field('host_key', 'SSH host key', {
              placeholder: 'SHA256:…',
              pattern: String.raw`SHA256:[A-Za-z0-9+\/]{43}`,
              title: 'Enter the verified SHA256 fingerprint of the SSH host key.',
            })}
          {!http && draft.kind !== 'ssh' && field('database', 'Database', { maxLength: 128 })}
          {!http &&
            !ssh &&
            field('table', 'Table', { maxLength: 127, placeholder: 'schema.table' })}
          {(http || odoo) &&
            field('path', odoo ? 'Executable path' : 'Resource path', {
              maxLength: 1024,
              pattern: '/.*',
              placeholder: odoo ? '/usr/bin/odoo' : '/api/status',
            })}
          {odoo && field('odoo_user_id', 'Odoo user ID', { type: 'number', min: 2 })}
        </fieldset>
        <div id="desktop-connection-actions">
          <button className="btn btn-sm" type="submit" disabled={!!busy}>
            Test connection
          </button>
          <button
            className="btn btn-sm btn-primary"
            type="button"
            disabled={!!busy || !verified}
            onClick={() => void save()}
          >
            Save connection
          </button>
          <span role="status">{busy || (verified && 'Read check passed.')}</span>
        </div>
      </form>
      {error && <p role="alert">{error}</p>}
    </section>
  );
}
