import { act, renderHook } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import type { HostedCatalogItem, LocalPairedServerView } from '@/types/desktopPairing';
import { TOOLS_CHANGED_EVENT, useDesktopPairedServers } from './useDesktopPairedServers';

const ANNOUNCE_DEBOUNCE_MS = 1500;
const SERVER_ID = 'a1b2c3d4e5f60718';
const LOAD_ERROR = 'Could not load paired servers.';
const REFRESH_ERROR = 'Could not refresh server. Try again.';

const api = vi.hoisted(() => ({
  listPairedServers: vi.fn(),
  connectPairedServer: vi.fn(),
  cancelPairedServerConnect: vi.fn(),
  refreshPairedServer: vi.fn(),
  unpairServer: vi.fn(),
}));

const transport = vi.hoisted(() => {
  class FakeEventSource {
    readonly listeners = new Map<string, () => void>();
    readonly close = vi.fn();
    constructor(readonly url: string) {
      sources.push(this);
    }
    addEventListener(type: string, listener: () => void) {
      this.listeners.set(type, listener);
    }
    removeEventListener(type: string) {
      this.listeners.delete(type);
    }
    emit(type: string) {
      this.listeners.get(type)?.();
    }
  }
  const sources: FakeEventSource[] = [];
  return { sources, FakeEventSource };
});

vi.mock('@/api/desktopPairing', () => api);
vi.mock('@/api/desktopTransport', () => ({
  desktopEventSource: (url: string) => new transport.FakeEventSource(url),
}));

const item: HostedCatalogItem = {
  kind: 'tool_config',
  item_id: 't1',
  slug: 'sales',
  name: 'Sales',
  tool_type: 'postgres',
  description: '',
  group_id: null,
  group_name: null,
  effective_allow_write: false,
  available: true,
  unavailable_code: null,
  skill_count: 0,
};

function server(overrides: Partial<LocalPairedServerView> = {}): LocalPairedServerView {
  return {
    id: SERVER_ID,
    origin: 'https://ragtime.example.com',
    host: 'ragtime.example.com',
    state: 'online',
    account_label: 'alex@example.com',
    last_checked_at: '2026-12-31T16:55:00Z',
    available_count: 1,
    total_count: 1,
    groups: [],
    items: [item],
    ...overrides,
  };
}

/** Flushes pending promise continuations and fake timers, then re-renders inside act. */
async function settle(ms = 0) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
}

beforeEach(() => {
  vi.useFakeTimers();
  transport.sources.length = 0;
  vi.resetAllMocks();
});

afterEach(() => {
  vi.useRealTimers();
});

it('loads servers on mount without announcing the initial state', async () => {
  api.listPairedServers.mockResolvedValueOnce([server({ state: 'offline' })]);
  const { result } = renderHook(() => useDesktopPairedServers());

  await settle();
  expect(result.current.loading).toBe(false);
  expect(result.current.servers).toHaveLength(1);
  expect(result.current.announcement).toBe('');
});

it('announces a state transition once the debounce settles', async () => {
  api.listPairedServers
    .mockResolvedValueOnce([server()])
    .mockResolvedValueOnce([server({ state: 'offline' })])
    .mockResolvedValueOnce([server({ state: 'online' })]);
  const { result } = renderHook(() => useDesktopPairedServers());
  await settle();

  await act(async () => transport.sources[0].emit('servers_changed'));
  await settle();
  await settle(ANNOUNCE_DEBOUNCE_MS);
  expect(result.current.announcement).toBe('ragtime.example.com is offline.');

  await act(async () => transport.sources[0].emit('servers_changed'));
  await settle();
  await settle(ANNOUNCE_DEBOUNCE_MS);
  expect(result.current.announcement).toBe('ragtime.example.com is back online.');
});

it('coalesces reloads requested while one is in flight into one trailing reload', async () => {
  let release!: () => void;
  api.listPairedServers
    .mockResolvedValueOnce([server()])
    .mockImplementationOnce(
      () =>
        new Promise<LocalPairedServerView[]>((resolve) => {
          release = () => resolve([server()]);
        }),
    )
    .mockResolvedValueOnce([server()]);
  renderHook(() => useDesktopPairedServers());
  await settle();

  act(() => {
    transport.sources[0].emit('servers_changed');
    transport.sources[0].emit('servers_changed');
    transport.sources[0].emit('servers_changed');
  });
  expect(api.listPairedServers).toHaveBeenCalledTimes(2);

  await act(async () => release());
  await settle();
  expect(api.listPairedServers).toHaveBeenCalledTimes(3);
});

it('runs a queued reload even when the in-flight request is superseded', async () => {
  let fail!: (reason: unknown) => void;
  api.listPairedServers
    .mockResolvedValueOnce([server()])
    .mockImplementationOnce(
      () =>
        new Promise<LocalPairedServerView[]>((_resolve, reject) => {
          fail = reject;
        }),
    )
    .mockResolvedValueOnce([server({ state: 'offline' })]);
  const { result } = renderHook(() => useDesktopPairedServers());
  await settle();

  act(() => {
    transport.sources[0].emit('servers_changed');
    transport.sources[0].emit('servers_changed');
  });
  await act(async () => fail(new DOMException('superseded', 'AbortError')));
  await settle();

  expect(api.listPairedServers).toHaveBeenCalledTimes(3);
  expect(result.current.servers[0].state).toBe('offline');
  expect(result.current.loadError).toBeNull();
});

it('dispatches the tools-changed event only when availability changes', async () => {
  const listener = vi.fn();
  window.addEventListener(TOOLS_CHANGED_EVENT, listener);
  api.listPairedServers.mockResolvedValueOnce([server()]).mockResolvedValueOnce([
    server({
      available_count: 0,
      items: [{ ...item, available: false, unavailable_code: 'heartbeat_missing' }],
    }),
  ]);
  try {
    renderHook(() => useDesktopPairedServers());
    await settle();
    expect(listener).not.toHaveBeenCalled();

    await act(async () => transport.sources[0].emit('servers_changed'));
    await settle();
    expect(listener).toHaveBeenCalledTimes(1);
  } finally {
    window.removeEventListener(TOOLS_CHANGED_EVENT, listener);
  }
});

it('dispatches the tools-changed event for a write-to-read downgrade with identical counts', async () => {
  const listener = vi.fn();
  window.addEventListener(TOOLS_CHANGED_EVENT, listener);
  api.listPairedServers
    .mockResolvedValueOnce([server({ items: [{ ...item, effective_allow_write: true }] })])
    .mockResolvedValueOnce([server({ items: [{ ...item, effective_allow_write: false }] })]);
  try {
    renderHook(() => useDesktopPairedServers());
    await settle();

    await act(async () => transport.sources[0].emit('servers_changed'));
    await settle();
    expect(listener).toHaveBeenCalledTimes(1);
  } finally {
    window.removeEventListener(TOOLS_CHANGED_EVENT, listener);
  }
});

it('dispatches the tools-changed event for a tool or group rename with identical counts', async () => {
  const listener = vi.fn();
  window.addEventListener(TOOLS_CHANGED_EVENT, listener);
  const group = { id: 'g1', name: 'Sales', description: '', sort_order: 0 };
  api.listPairedServers
    .mockResolvedValueOnce([server({ groups: [group], items: [{ ...item, group_id: 'g1' }] })])
    .mockResolvedValueOnce([
      server({
        groups: [{ ...group, name: 'Revenue' }],
        items: [{ ...item, group_id: 'g1', name: 'Revenue Warehouse' }],
      }),
    ]);
  try {
    renderHook(() => useDesktopPairedServers());
    await settle();

    await act(async () => transport.sources[0].emit('servers_changed'));
    await settle();
    expect(listener).toHaveBeenCalledTimes(1);
  } finally {
    window.removeEventListener(TOOLS_CHANGED_EVENT, listener);
  }
});

it('reloads when the event stream reconnects to recover missed events', async () => {
  api.listPairedServers.mockResolvedValue([server()]);
  renderHook(() => useDesktopPairedServers());
  await settle();
  expect(api.listPairedServers).toHaveBeenCalledTimes(1);

  await act(async () => transport.sources[0].emit('open'));
  await settle();
  expect(api.listPairedServers).toHaveBeenCalledTimes(2);
});

it('sets loadError when the load fails and clears it after a successful load', async () => {
  api.listPairedServers.mockRejectedValueOnce(new Error('boom')).mockResolvedValueOnce([server()]);
  const { result } = renderHook(() => useDesktopPairedServers());
  await settle();

  expect(result.current.loading).toBe(false);
  expect(result.current.loadError).toBe(LOAD_ERROR);
  expect(result.current.servers).toEqual([]);

  await act(async () => transport.sources[0].emit('servers_changed'));
  await settle();
  expect(result.current.loadError).toBeNull();
  expect(result.current.servers).toHaveLength(1);
});

it('does not set loadError for an aborted load', async () => {
  api.listPairedServers.mockRejectedValueOnce(new DOMException('gone', 'AbortError'));
  const { result } = renderHook(() => useDesktopPairedServers());
  await settle();

  expect(result.current.loadError).toBeNull();
});

it('dedupes concurrent refreshes of the same server and tracks refreshingIds', async () => {
  let finish!: (value: LocalPairedServerView) => void;
  api.listPairedServers.mockResolvedValue([server()]);
  api.refreshPairedServer.mockImplementationOnce(
    () =>
      new Promise<LocalPairedServerView>((resolve) => {
        finish = resolve;
      }),
  );
  const { result } = renderHook(() => useDesktopPairedServers());
  await settle();

  let first!: Promise<LocalPairedServerView | null>;
  act(() => {
    first = result.current.refresh(SERVER_ID);
  });
  expect(result.current.refreshingIds.has(SERVER_ID)).toBe(true);

  let second: LocalPairedServerView | null | undefined;
  await act(async () => {
    second = await result.current.refresh(SERVER_ID);
  });
  expect(second).toBeNull();
  expect(api.refreshPairedServer).toHaveBeenCalledTimes(1);

  await act(async () => finish(server()));
  await settle();
  await expect(first).resolves.toEqual(server());
  expect(result.current.refreshingIds.has(SERVER_ID)).toBe(false);
});

it('reports a refresh failure as an error for that server, then clears it on success', async () => {
  api.listPairedServers.mockResolvedValue([server()]);
  api.refreshPairedServer.mockRejectedValueOnce(new Error('down')).mockResolvedValueOnce(server());
  const { result } = renderHook(() => useDesktopPairedServers());
  await settle();

  let outcome: LocalPairedServerView | null | undefined;
  await act(async () => {
    outcome = await result.current.refresh(SERVER_ID);
  });
  expect(outcome).toBeNull();
  expect(result.current.refreshErrors).toEqual({ [SERVER_ID]: REFRESH_ERROR });

  await act(async () => {
    await result.current.refresh(SERVER_ID);
  });
  expect(result.current.refreshErrors).toEqual({});
});

it('resolves null without an error for an aborted refresh', async () => {
  api.listPairedServers.mockResolvedValue([server()]);
  api.refreshPairedServer.mockRejectedValueOnce(new DOMException('gone', 'AbortError'));
  const { result } = renderHook(() => useDesktopPairedServers());
  await settle();

  let outcome: LocalPairedServerView | null | undefined;
  await act(async () => {
    outcome = await result.current.refresh(SERVER_ID);
  });
  expect(outcome).toBeNull();
  expect(result.current.refreshErrors).toEqual({});
});

it('clears a refresh error when the server is unpaired', async () => {
  api.listPairedServers.mockResolvedValue([server()]);
  api.refreshPairedServer.mockRejectedValueOnce(new Error('down'));
  api.unpairServer.mockResolvedValue({ removed: true });
  const { result } = renderHook(() => useDesktopPairedServers());
  await settle();

  await act(async () => {
    await result.current.refresh(SERVER_ID);
  });
  expect(result.current.refreshErrors).toEqual({ [SERVER_ID]: REFRESH_ERROR });

  await act(async () => {
    await result.current.unpair(SERVER_ID);
  });
  expect(result.current.refreshErrors).toEqual({});
});

it('passes the operation to the native connect command and reloads afterward', async () => {
  api.listPairedServers.mockResolvedValue([server()]);
  api.connectPairedServer.mockResolvedValue(server());
  const { result } = renderHook(() => useDesktopPairedServers());
  await settle();

  await act(async () => {
    await result.current.connect('https://ragtime.example.com', 'op-1', SERVER_ID);
  });

  expect(api.connectPairedServer).toHaveBeenCalledWith({
    resource: 'https://ragtime.example.com',
    operationId: 'op-1',
    serverId: SERVER_ID,
  });
  expect(api.listPairedServers).toHaveBeenCalledTimes(2);
});
