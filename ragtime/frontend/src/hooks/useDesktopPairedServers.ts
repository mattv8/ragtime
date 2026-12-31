import { useCallback, useEffect, useRef, useState } from 'react';
import {
  cancelPairedServerConnect,
  connectPairedServer,
  listPairedServers,
  refreshPairedServer,
  unpairServer,
} from '@/api/desktopPairing';
import { desktopEventSource } from '@/api/desktopTransport';
import type {
  LocalPairedServerView,
  PairedServerState,
  UnpairResponse,
} from '@/types/desktopPairing';

export const TOOLS_CHANGED_EVENT = 'ragtime-desktop-tools-changed';
const EVENTS_PATH = '/desktop/paired-servers/events';
const ANNOUNCE_DEBOUNCE_MS = 1500;
const LOAD_ERROR = 'Could not load paired servers.';
const REFRESH_ERROR = 'Could not refresh server. Try again.';

interface Pending {
  host: string;
  state: PairedServerState;
}

function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === 'AbortError';
}

function transitionMessage(
  host: string,
  state: PairedServerState,
  announced: PairedServerState | undefined,
): string | null {
  if (state === 'offline') return `${host} is offline.`;
  if (state === 'auth_expired') return `${host} sign-in expired.`;
  if (state === 'online' && (announced === 'offline' || announced === 'auth_expired')) {
    return `${host} is back online.`;
  }
  return null;
}

/** Changes whenever a server's state, counts, or any group's or item's tool-facing fields change. */
function catalogProjectionKey(servers: LocalPairedServerView[]): string {
  return servers
    .map((server) =>
      [
        server.id,
        server.state,
        server.available_count,
        server.total_count,
        server.groups.map((group) => [group.id, group.name].join(':')).join(','),
        server.items
          .map((item) =>
            [
              item.item_id,
              item.name,
              item.description,
              item.tool_type,
              item.available,
              item.effective_allow_write,
              item.group_id,
              item.group_name,
              item.unavailable_code,
            ].join(':'),
          )
          .join(','),
      ].join('|'),
    )
    .join(';');
}

export function useDesktopPairedServers() {
  const [servers, setServers] = useState<LocalPairedServerView[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [refreshingIds, setRefreshingIds] = useState<ReadonlySet<string>>(() => new Set());
  const [refreshErrors, setRefreshErrors] = useState<Readonly<Record<string, string>>>({});
  const [announcement, setAnnouncement] = useState('');
  const mounted = useRef(false);
  const inFlight = useRef<Promise<void> | null>(null);
  const queued = useRef(false);
  const refreshing = useRef(new Set<string>());
  const availability = useRef<string | null>(null);
  const announced = useRef(new Map<string, PairedServerState>());
  const pending = useRef(new Map<string, Pending>());
  const timer = useRef<ReturnType<typeof setTimeout>>();

  const flush = useCallback(() => {
    const messages: string[] = [];
    for (const [id, { host, state }] of pending.current) {
      const previous = announced.current.get(id);
      if (previous === state) continue;
      announced.current.set(id, state);
      const message = transitionMessage(host, state, previous);
      if (message) messages.push(message);
    }
    pending.current.clear();
    if (messages.length > 0) setAnnouncement(messages.join(' '));
  }, []);

  const observe = useCallback(
    (next: LocalPairedServerView[]) => {
      let changed = false;
      for (const server of next) {
        const known = announced.current.get(server.id);
        if (known === undefined) {
          // First sight of a server is never announced; it only sets the baseline.
          if (server.state !== 'checking') announced.current.set(server.id, server.state);
          continue;
        }
        if (server.state === 'checking') continue;
        if (server.state === known) {
          // Flapping back to the announced state cancels the queued message.
          changed = pending.current.delete(server.id) || changed;
          continue;
        }
        pending.current.set(server.id, { host: server.host, state: server.state });
        changed = true;
      }
      if (changed) {
        clearTimeout(timer.current);
        timer.current = setTimeout(flush, ANNOUNCE_DEBOUNCE_MS);
      }
    },
    [flush],
  );

  const apply = useCallback(
    (next: LocalPairedServerView[]) => {
      observe(next);
      setServers(next);
      const key = catalogProjectionKey(next);
      // The first load is a baseline, not a change, so it dispatches nothing.
      if (availability.current !== null && key !== availability.current) {
        window.dispatchEvent(new Event(TOOLS_CHANGED_EVENT));
      }
      availability.current = key;
    },
    [observe],
  );

  /** Concurrent reloads share one request; a reload requested mid-flight runs once more afterward. */
  const reload = useCallback((): Promise<void> => {
    if (inFlight.current) {
      queued.current = true;
      return inFlight.current;
    }
    const run = (async () => {
      try {
        do {
          queued.current = false;
          try {
            const next = await listPairedServers();
            if (!mounted.current) return;
            apply(next);
            setLoadError(null);
          } catch (error) {
            // A superseded or retired request is dropped; a queued reload still runs below.
            if (mounted.current && !isAbortError(error)) setLoadError(LOAD_ERROR);
          }
        } while (queued.current && mounted.current);
      } finally {
        inFlight.current = null;
        if (mounted.current) setLoading(false);
      }
    })();
    inFlight.current = run;
    return run;
  }, [apply]);

  useEffect(() => {
    mounted.current = true;
    void reload();
    const source = desktopEventSource(EVENTS_PATH);
    const onServersChanged = () => void reload();
    // A reconnect may have missed events while the stream was down, so every open reloads.
    const onStreamOpen = () => void reload();
    source.addEventListener('servers_changed', onServersChanged);
    source.addEventListener('open', onStreamOpen);
    const queuedAnnouncements = pending.current;
    return () => {
      mounted.current = false;
      source.removeEventListener('servers_changed', onServersChanged);
      source.removeEventListener('open', onStreamOpen);
      source.close();
      clearTimeout(timer.current);
      queuedAnnouncements.clear();
    };
  }, [reload]);

  const setRefreshError = useCallback((serverId: string, message: string | null) => {
    setRefreshErrors((current) => {
      if (message === null) {
        if (!(serverId in current)) return current;
        const { [serverId]: _cleared, ...rest } = current;
        return rest;
      }
      return current[serverId] === message ? current : { ...current, [serverId]: message };
    });
  }, []);

  const connect = useCallback(
    async (resource: string, operationId: string, serverId?: string) => {
      const server = await connectPairedServer({ resource, operationId, serverId });
      await reload();
      return server;
    },
    [reload],
  );

  const cancelConnect = useCallback(
    (operationId: string) => cancelPairedServerConnect(operationId),
    [],
  );

  /** Duplicate calls for a server that is already refreshing resolve null without a request. */
  const refresh = useCallback(
    async (serverId: string): Promise<LocalPairedServerView | null> => {
      if (refreshing.current.has(serverId)) return null;
      refreshing.current.add(serverId);
      setRefreshingIds(new Set(refreshing.current));
      try {
        const server = await refreshPairedServer(serverId);
        setRefreshError(serverId, null);
        await reload();
        return server;
      } catch (error) {
        if (!isAbortError(error)) setRefreshError(serverId, REFRESH_ERROR);
        return null;
      } finally {
        refreshing.current.delete(serverId);
        setRefreshingIds(new Set(refreshing.current));
      }
    },
    [reload, setRefreshError],
  );

  const unpair = useCallback(
    async (serverId: string): Promise<UnpairResponse> => {
      const result = await unpairServer(serverId);
      setRefreshError(serverId, null);
      await reload();
      return result;
    },
    [reload, setRefreshError],
  );

  return {
    loading,
    loadError,
    servers,
    refreshingIds,
    refreshErrors,
    announcement,
    reload,
    connect,
    cancelConnect,
    refresh,
    unpair,
  };
}
