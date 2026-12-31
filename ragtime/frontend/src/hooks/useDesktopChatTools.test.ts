import { act, cleanup, renderHook, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { apiFetch } from '@/api/client';
import { useDesktopChatTools } from './useDesktopChatTools';

vi.mock('@/api/client', () => ({ apiFetch: vi.fn() }));

const tools = [
  { id: 'toolconfig:a', name: 'A', tool_type: 'test', allow_write: true },
  { id: 'toolconfig:b', name: 'B', tool_type: 'test' },
];
const grants = (selected: string[] = [], write_ids: string[] = []) => ({
  catalog: tools,
  groups: [],
  selected,
  write_ids,
});
const response = (data: unknown, status = 200) =>
  ({
    ok: status >= 200 && status < 300,
    status,
    json: async () => data,
  }) as Response;
const selection = (toolIds: string[]) => ({ mode: 'custom' as const, toolIds, toolGroupIds: [] });

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((done, fail) => {
    resolve = done;
    reject = fail;
  });
  return { promise, resolve, reject };
}

beforeEach(() => {
  vi.mocked(apiFetch).mockReset();
});
afterEach(cleanup);

describe('useDesktopChatTools', () => {
  it('builds rapid selections on the latest pending update', async () => {
    const pending = deferred<Response>();
    vi.mocked(apiFetch).mockResolvedValueOnce(response(grants())).mockReturnValue(pending.promise);
    const { result } = renderHook(() => useDesktopChatTools('chat'));
    await waitFor(() => expect(result.current.availableTools).toHaveLength(2));
    act(() => {
      result.current.handleSelectionChange(selection(['toolconfig:a']));
      result.current.handleSelectionChange(selection(['toolconfig:b']));
    });
    const body = JSON.parse(String(vi.mocked(apiFetch).mock.calls[2][1]?.body));
    expect(body.ids).toEqual(['toolconfig:a', 'toolconfig:b']);
  });

  it.each(['focus', 'ragtime-desktop-tools-changed'])(
    'queues %s refresh until the PUT settles',
    async (event) => {
      const pending = deferred<Response>();
      vi.mocked(apiFetch)
        .mockResolvedValueOnce(response(grants()))
        .mockReturnValueOnce(pending.promise)
        .mockResolvedValueOnce(response(grants(['toolconfig:a'])));
      const { result } = renderHook(() => useDesktopChatTools('chat'));
      await waitFor(() => expect(result.current.availableTools).toHaveLength(2));
      act(() => result.current.handleSelectionChange(selection(['toolconfig:a'])));
      const signal = vi.mocked(apiFetch).mock.calls[1][1]?.signal as AbortSignal;
      act(() => window.dispatchEvent(new Event(event)));
      expect(signal.aborted).toBe(false);
      expect(apiFetch).toHaveBeenCalledTimes(2);
      await act(async () => pending.resolve(response(grants(['toolconfig:a']))));
      await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(3));
    },
  );

  it('resyncs after a failed PUT without clearing its error', async () => {
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(response(grants()))
      .mockRejectedValueOnce(new Error('connection dropped'))
      .mockResolvedValueOnce(response(grants(['toolconfig:a'])));
    const { result } = renderHook(() => useDesktopChatTools('chat'));
    await waitFor(() => expect(result.current.availableTools).toHaveLength(2));
    act(() => result.current.handleSelectionChange(selection(['toolconfig:a'])));
    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(3));
    await waitFor(() => expect(result.current.selectedToolIds.has('toolconfig:a')).toBe(true));
    expect(result.current.error).toBe('Could not confirm access. Please try again.');
  });

  it('aborts in-flight GETs on conversation switch and unmount', () => {
    vi.mocked(apiFetch).mockImplementation(() => new Promise(() => {}));
    const { rerender, unmount } = renderHook(({ id }) => useDesktopChatTools(id), {
      initialProps: { id: 'a' },
    });
    const first = vi.mocked(apiFetch).mock.calls[0][1]?.signal as AbortSignal;
    rerender({ id: 'b' });
    expect(first.aborted).toBe(true);
    const second = vi.mocked(apiFetch).mock.calls[1][1]?.signal as AbortSignal;
    unmount();
    expect(second.aborted).toBe(true);
  });

  it('prunes write access when a tool is deselected', async () => {
    const pending = deferred<Response>();
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(response(grants(['toolconfig:a'], ['toolconfig:a'])))
      .mockReturnValueOnce(pending.promise);
    const { result } = renderHook(() => useDesktopChatTools('chat'));
    await waitFor(() => expect(result.current.writableToolIds.has('toolconfig:a')).toBe(true));
    act(() => result.current.handleSelectionChange(selection([])));
    const body = JSON.parse(String(vi.mocked(apiFetch).mock.calls[1][1]?.body));
    expect(body.ids).toEqual([]);
    expect(body.write_ids).toEqual([]);
  });
});
