import { useCallback, useEffect, useRef, useState } from 'react';
import { apiFetch } from '@/api/client';

interface Grants {
  options: Record<string, string>;
  selected: string[];
  sources?: Record<string, string>;
  mcp_revision?: number | null;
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
    async (ids?: string[], mcpRevision?: number | null) => {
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
            body: JSON.stringify({
              ids,
              ...(ids.some((id) => id.startsWith('mcp:')) && mcpRevision !== undefined
                ? { mcp_revision: mcpRevision }
                : {}),
            }),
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
            ? ids.some((id) => id.startsWith('mcp:'))
              ? 'Could not confirm access. The available tools may have changed; reload and choose again.'
              : 'Could not confirm access. Use local and company tools in separate chats.'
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
          {error.includes('reload') ? 'Reload tools' : 'Retry'}
        </button>
      </>
    );
  if (!grants) return <p role="status">Loading tools…</p>;
  const options = Object.entries(grants.options);
  if (!options.length)
    return (
      <p role="status">No tools available. Add a connection or choose a local resource in Tools.</p>
    );
  const groups = new Map<string, { name: string; sourceId?: string; entries: typeof options }>();
  for (const option of options) {
    const sourceId = /^mcp:([^:]+):/.exec(option[0])?.[1];
    const key = sourceId ? `mcp:${sourceId}` : 'local';
    const name = sourceId ? grants.sources?.[option[0]] || `MCP server ${sourceId}` : 'Local tools';
    const group = groups.get(key) || { name, sourceId, entries: [] };
    group.entries.push(option);
    groups.set(key, group);
  }
  return (
    <>
      {[...groups].map(([key, group]) => (
        <fieldset key={key} data-desktop-tool-source={group.sourceId || 'local'}>
          <legend>
            {group.sourceId && 'MCP: '}
            {group.name}
            {group.sourceId &&
              [...groups.values()].filter((item) => item.name === group.name).length > 1 &&
              ` (${group.sourceId})`}
          </legend>
          {group.entries.map(([id, name]) => {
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
                      grants.mcp_revision,
                    )
                  }
                />
                {selected ? <strong>{name}</strong> : name}
              </label>
            );
          })}
        </fieldset>
      ))}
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
      <p>When an MCP tool runs, its server receives its arguments separately from the model.</p>
      {!conversationId ? (
        <p>Open or start a chat to choose tools.</p>
      ) : (
        <ChatGrants key={conversationId} conversationId={conversationId} />
      )}
    </section>
  );
}
