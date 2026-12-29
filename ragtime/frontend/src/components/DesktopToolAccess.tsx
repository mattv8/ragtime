import { useCallback, useEffect, useRef, useState } from 'react';
import { invokeDesktop as invoke } from '@/api/desktopTransport';
import { apiFetch } from '@/api/client';

interface Grants {
  options: Record<string, string>;
  selected: string[];
}

const toolsChanged = 'ragtime-desktop-tools-changed';

function ChatGrants({ conversationId }: { conversationId: string }) {
  const [grants, setGrants] = useState<Grants>();
  const [error, setError] = useState('');
  const [pending, setPending] = useState(false);
  const generation = useRef(0);
  const active = useRef<AbortController | null>(null);
  const path = `/desktop/tools/${encodeURIComponent(conversationId)}`;
  const request = useCallback(
    async (ids?: string[]) => {
      const current = ++generation.current;
      active.current?.abort();
      const controller = new AbortController();
      const isCurrent = () => current === generation.current && !controller.signal.aborted;
      active.current = controller;
      if (!ids) setGrants(undefined);
      setPending(true);
      setError('');
      try {
        const response = await apiFetch(path, {
          signal: controller.signal,
          ...(ids && {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ ids }),
          }),
        });
        if (!response.ok) throw new Error();
        const data: Grants = await response.json();
        if (isCurrent()) setGrants(data);
      } catch {
        if (!isCurrent()) return;
        setGrants(undefined);
        setError(
          ids
            ? 'Could not confirm access. Use local and company tools in separate chats.'
            : 'Could not load tools for this chat.',
        );
      } finally {
        if (isCurrent()) setPending(false);
      }
    },
    [path],
  );
  useEffect(() => {
    const refresh = () => void request();
    refresh();
    window.addEventListener(toolsChanged, refresh);
    window.addEventListener('focus', refresh);
    return () => {
      active.current?.abort();
      window.removeEventListener(toolsChanged, refresh);
      window.removeEventListener('focus', refresh);
    };
  }, [request]);

  if (error)
    return (
      <>
        <p role="alert">{error}</p>
        <button type="button" className="btn btn-sm" onClick={() => void request()}>
          Retry
        </button>
      </>
    );
  if (!grants) return <p role="status">Loading tools…</p>;
  const options = Object.entries(grants.options);
  if (!options.length)
    return (
      <p role="status">No tools available. Add a connection or choose a local resource in Tools.</p>
    );
  return (
    <>
      {options.map(([id, name]) => {
        const selected = grants.selected.includes(id);
        return (
          <label key={id} data-desktop-grant={id} data-selected={selected}>
            <input
              type="checkbox"
              disabled={pending}
              checked={selected}
              onChange={() =>
                void request(
                  selected
                    ? grants.selected.filter((entry) => entry !== id)
                    : [...grants.selected, id],
                )
              }
            />
            {selected ? <strong>{name}</strong> : name}
          </label>
        );
      })}
      {pending && <p role="status">Updating access…</p>}
    </>
  );
}

export function DesktopToolAccess({
  conversationId,
  recipient,
}: {
  conversationId: string | null;
  recipient?: string;
}) {
  return (
    <section id="desktop-chat-access" className="card">
      <h2>Tools for this chat</h2>
      <p>
        Only selected tools can run. Their inputs and results go to{' '}
        <strong>{recipient || 'the chosen model'}</strong> and stay in this chat’s history.
        Permissions reset when you quit.
      </p>
      {!conversationId ? (
        <p>Open or start a chat to choose tools.</p>
      ) : (
        <ChatGrants key={conversationId} conversationId={conversationId} />
      )}
    </section>
  );
}

interface CompanyStatus {
  resource: string | null;
  tools: string[];
}

export function DesktopCompany() {
  const [resource, setResource] = useState('');
  const [status, setStatus] = useState<CompanyStatus>();
  const [retryDisconnect, setRetryDisconnect] = useState(false);
  const [error, setError] = useState('');
  const [pending, setPending] = useState(true);
  const path = '/desktop/company';
  useEffect(() => {
    let active = true;
    void apiFetch(path)
      .then((response) => {
        if (!response.ok) throw new Error();
        return response.json();
      })
      .then((result) => {
        if (active) setStatus(result);
      })
      .catch(() => {
        if (active) setError('Could not check the company connection.');
      })
      .finally(() => {
        if (active) setPending(false);
      });
    return () => {
      active = false;
    };
  }, []);
  async function connect(action: 'connect' | 'refresh' | 'disconnect') {
    if (pending) return;
    setPending(true);
    setError('');
    try {
      if (action === 'connect') {
        setStatus(await invoke<CompanyStatus>('desktop_connect_company', { resource }));
      } else {
        if (action === 'disconnect') {
          setRetryDisconnect(true);
          setStatus(undefined);
        }
        const response = await apiFetch(action === 'refresh' ? `${path}/refresh` : path, {
          method: action === 'refresh' ? 'POST' : 'DELETE',
        });
        if (!response.ok) throw new Error();
        if (action === 'refresh') setStatus(await response.json());
        else {
          setStatus({ resource: null, tools: [] });
          setResource('');
          setRetryDisconnect(false);
        }
      }
    } catch {
      setError(
        action === 'disconnect'
          ? 'Could not confirm disconnection. Retry or check access in your company account.'
          : 'Could not verify company access. Use a custom HTTPS /mcp/ route with user sign-in and PKCE enabled.',
      );
    } finally {
      window.dispatchEvent(new Event(toolsChanged));
      setPending(false);
    }
  }
  return (
    <section id="desktop-company-account" className="card">
      <h2>Connect to Ragtime</h2>
      <p>
        Your browser handles sign-in. Ordinary chat prompts go to your selected model, not to your
        company. Your company receives tool arguments. Results are saved in local chat history and
        sent to your chosen model. Connect only if your company permits this.
      </p>
      {retryDisconnect ? (
        <button
          type="button"
          className="btn btn-secondary"
          disabled={pending}
          onClick={() => void connect('disconnect')}
        >
          Retry disconnect
        </button>
      ) : status?.resource ? (
        <>
          <p>{status.resource}</p>
          <p>{status.tools.length} read tools available. Choose tools in a chat before use.</p>
          <ul id="desktop-company-tools">
            {status.tools.map((name) => (
              <li key={name} data-company-tool={name}>
                {name}
              </li>
            ))}
          </ul>
          <button
            type="button"
            className="btn btn-secondary"
            disabled={pending}
            onClick={() => void connect('refresh')}
          >
            Refresh
          </button>
          <button
            type="button"
            className="btn btn-secondary"
            disabled={pending}
            onClick={() => void connect('disconnect')}
          >
            Disconnect
          </button>
        </>
      ) : (
        <form
          id="desktop-company-signin"
          onSubmit={(event) => {
            event.preventDefault();
            void connect('connect');
          }}
        >
          <label>
            Company route
            <input
              type="url"
              required
              placeholder="https://example.org/mcp/catalog"
              value={resource}
              onChange={(event) => setResource(event.target.value)}
            />
          </label>
          <button type="submit" className="btn btn-primary" disabled={pending || !resource}>
            Sign in with browser
          </button>
        </form>
      )}
      {pending && <p role="status">Checking access…</p>}
      {error && <p role="alert">{error}</p>}
    </section>
  );
}
