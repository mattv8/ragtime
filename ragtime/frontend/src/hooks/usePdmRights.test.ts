import { act, renderHook } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { PdmRightsResponse } from '../api/solidworks';
import { usePdmRights } from './usePdmRights';

const api = vi.hoisted(() => ({ checkPdmRights: vi.fn() }));
vi.mock('../api/solidworks', () => ({ solidworksApi: api }));

const response: PdmRightsResponse = {
  checked: true,
  user: 'Alice',
  root: {
    path: '\\',
    checked: true,
    exists: true,
    rights: { read: true, add_files: false, check_out: false, add_folders: false },
    write_ready: false,
  },
  folders: [],
  error: null,
};
const initial = {
  toolId: 'tool',
  pdmToolId: 'pdm',
  folders: ['\\A'],
  allowChanges: true,
  enabled: true,
};
const advance = async () => {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(400);
  });
};

describe('usePdmRights', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    api.checkPdmRights.mockReset().mockResolvedValue(response);
  });
  afterEach(() => vi.useRealTimers());

  it('keeps covered folders during debounce and request, then updates all folders', async () => {
    const item = { path: '\\A', checked: true, exists: true, rights: null, write_ready: true };
    let finish!: (value: PdmRightsResponse) => void;
    api.checkPdmRights
      .mockResolvedValueOnce({ ...response, folders: [item] })
      .mockImplementationOnce(
        () =>
          new Promise<PdmRightsResponse>((resolve) => {
            finish = resolve;
          }),
      );
    const { result, rerender } = renderHook((props) => usePdmRights(props), {
      initialProps: initial,
    });
    await advance();
    rerender({ ...initial, folders: ['\\a', '\\B'] });
    expect(result.current.state.folders).toEqual({ '\\a': 'write_ready', '\\b': 'not_checked' });
    expect(result.current.loading).toBe(true);
    await advance();
    expect(result.current.state.folders).toEqual({ '\\a': 'write_ready', '\\b': 'not_checked' });
    expect(result.current.loading).toBe(true);
    await act(async () => finish({ ...response, folders: [item, { ...item, path: '\\B' }] }));
    expect(result.current.state.folders).toEqual({ '\\a': 'write_ready', '\\b': 'write_ready' });
    expect(result.current.loading).toBe(false);
    rerender({ ...initial, folders: ['\\B'] });
    expect(result.current.state.folders).toEqual({ '\\b': 'write_ready' });
  });

  it.each([{ toolId: 'other' }, { pdmToolId: 'other' }])(
    'discards carried rights when identity changes: %j',
    async (change) => {
      api.checkPdmRights.mockResolvedValue({
        ...response,
        folders: [{ path: '\\A', checked: true, exists: true, rights: null, write_ready: true }],
      });
      const { result, rerender } = renderHook((props) => usePdmRights(props), {
        initialProps: initial,
      });
      await advance();
      expect(result.current.state.folders['\\a']).toBe('write_ready');
      rerender({ ...initial, ...change });
      expect(result.current.ok).toBe(false);
      expect(result.current.state.folders['\\a']).toBe('not_checked');
      expect(result.current.state.user).toBeNull();
      rerender(initial);
      expect(result.current.state.folders['\\a']).toBe('not_checked');
    },
  );

  it('hides results while disabled but preserves identity success on re-enable', async () => {
    const { result, rerender } = renderHook((props) => usePdmRights(props), {
      initialProps: initial,
    });
    await advance();
    rerender({ ...initial, enabled: false });
    expect(result.current.ok).toBe(true);
    rerender(initial);
    expect(result.current.ok).toBe(true);
  });

  it('preserves root semantics while changes are disabled and does not carry old errors', async () => {
    api.checkPdmRights.mockResolvedValueOnce({
      ...response,
      folders: [{ path: '\\A', checked: true, exists: true, rights: null, write_ready: true }],
    });
    const { result, rerender } = renderHook((props) => usePdmRights(props), {
      initialProps: initial,
    });
    await advance();
    rerender({ ...initial, allowChanges: false });
    expect(result.current.state.folders['\\a']).toBe('not_checked');
    expect(result.current.state.root).toBe('ok');
    expect(result.current.state.user).toBe('Alice');
    expect(result.current.error).toBeNull();
  });

  it('does not carry a previous error to a new key', async () => {
    api.checkPdmRights.mockRejectedValueOnce(new Error('offline'));
    const { result, rerender } = renderHook((props) => usePdmRights(props), {
      initialProps: initial,
    });
    await advance();
    expect(result.current.error).toBe('offline');
    rerender({ ...initial, folders: ['\\B'] });
    expect(result.current.error).toBeNull();
  });

  it('debounces rapid changes and sends only the latest folders', async () => {
    const { rerender, result } = renderHook((props) => usePdmRights(props), {
      initialProps: initial,
    });
    rerender({ ...initial, folders: ['\\B'] });
    rerender({ ...initial, folders: ['\\C'] });
    expect(result.current.loading).toBe(true);
    expect(api.checkPdmRights).not.toHaveBeenCalled();
    await advance();
    expect(api.checkPdmRights).toHaveBeenCalledTimes(1);
    expect(api.checkPdmRights).toHaveBeenCalledWith(
      'tool',
      { pdm_tool_id: 'pdm', folders: ['\\C'] },
      expect.any(AbortSignal),
    );
    expect(result.current.state.root).toBe('ok');
  });

  it('sends no folders when changes are off', async () => {
    renderHook(() => usePdmRights({ ...initial, allowChanges: false }));
    await advance();
    expect(api.checkPdmRights.mock.calls[0][1]).toEqual({ pdm_tool_id: 'pdm', folders: [] });
  });

  it('ignores stale responses and aborts on change and unmount', async () => {
    let resolveOld!: (value: PdmRightsResponse) => void;
    api.checkPdmRights.mockImplementation(
      () =>
        new Promise<PdmRightsResponse>((resolve) => {
          resolveOld = resolve;
        }),
    );
    const { result, rerender, unmount } = renderHook((props) => usePdmRights(props), {
      initialProps: initial,
    });
    await advance();
    const firstSignal = api.checkPdmRights.mock.calls[0][2] as AbortSignal;
    rerender({ ...initial, pdmToolId: 'other' });
    expect(firstSignal.aborted).toBe(true);
    await act(async () => resolveOld(response));
    expect(result.current.state.root).toBe('not_checked');
    expect(result.current.loading).toBe(true);
    await advance();
    const secondSignal = api.checkPdmRights.mock.calls[1][2] as AbortSignal;
    unmount();
    expect(secondSignal.aborted).toBe(true);
  });

  it.each([
    { ...initial, enabled: false },
    { ...initial, toolId: null },
    { ...initial, pdmToolId: null },
  ])('does not request when disabled or missing an id', async (props) => {
    const { result } = renderHook(() => usePdmRights(props));
    await advance();
    act(() => result.current.recheck());
    expect(api.checkPdmRights).not.toHaveBeenCalled();
    expect(result.current.loading).toBe(false);
    expect(result.current.error).toBeNull();
  });

  it('reports response and thrown errors', async () => {
    api.checkPdmRights
      .mockResolvedValueOnce({ ...response, error: { code: 'x', message: 'failed' } })
      .mockRejectedValueOnce(new Error('offline'));
    const { result } = renderHook(() => usePdmRights(initial));
    await advance();
    expect(result.current.error).toBe('failed');
    expect(result.current.errorInfo).toEqual({ code: 'x', message: 'failed' });
    expect(result.current.ok).toBe(false);
    await act(async () => result.current.recheck());
    expect(result.current.error).toBe('offline');
  });

  it('allows manual checks while disabled and avoids a duplicate on enable', async () => {
    const { result, rerender } = renderHook((props) => usePdmRights(props), {
      initialProps: { ...initial, enabled: false, manual: true },
    });
    expect(result.current.loading).toBe(false);
    await act(async () => result.current.recheck());
    expect(result.current.ok).toBe(true);
    expect(result.current.user).toBe('Alice');
    rerender({ ...initial, manual: true });
    await advance();
    expect(api.checkPdmRights).toHaveBeenCalledTimes(1);
  });

  it('carries manual success across folder changes and refreshes the new key once', async () => {
    const props = { ...initial, enabled: false, manual: true };
    const { result, rerender } = renderHook((value) => usePdmRights(value), {
      initialProps: props,
    });
    await act(async () => result.current.recheck());
    rerender({ ...props, folders: ['\\B'] });
    expect(result.current.ok).toBe(true);
    expect(result.current.user).toBe('Alice');
    await advance();
    expect(api.checkPdmRights).toHaveBeenCalledTimes(2);
    expect(api.checkPdmRights.mock.calls[1][1].folders).toEqual(['\\B']);
    expect(result.current.ok).toBe(true);
    api.checkPdmRights.mockRejectedValueOnce(new Error('offline'));
    await act(async () => result.current.recheck());
    expect(result.current.ok).toBe(false);
  });

  it('aborts a manual request on an A to B to A key round trip', async () => {
    let finish!: (value: PdmRightsResponse) => void;
    api.checkPdmRights.mockImplementationOnce(
      () =>
        new Promise<PdmRightsResponse>((resolve) => {
          finish = resolve;
        }),
    );
    const props = { ...initial, enabled: false, manual: true };
    const { result, rerender } = renderHook((value) => usePdmRights(value), {
      initialProps: props,
    });
    act(() => result.current.recheck());
    const signal = api.checkPdmRights.mock.calls[0][2] as AbortSignal;
    rerender({ ...props, folders: ['\\B'] });
    expect(signal.aborted).toBe(true);
    rerender(props);
    await act(async () => finish(response));
    expect(result.current.ok).toBe(false);
    expect(result.current.loading).toBe(false);
  });

  it('rechecks immediately with stable callback identity and cancels debounce', async () => {
    const { result, rerender } = renderHook((props) => usePdmRights(props), {
      initialProps: initial,
    });
    const recheck = result.current.recheck;
    rerender({ ...initial, folders: ['\\B'] });
    expect(result.current.recheck).toBe(recheck);
    await act(async () => result.current.recheck());
    expect(api.checkPdmRights).toHaveBeenCalledTimes(1);
    await advance();
    expect(api.checkPdmRights).toHaveBeenCalledTimes(1);
  });

  it('serializes requests per tool and prioritizes foreground requests', async () => {
    const finishes: Array<(value: PdmRightsResponse) => void> = [];
    api.checkPdmRights.mockImplementation(
      () => new Promise<PdmRightsResponse>((resolve) => finishes.push(resolve)),
    );
    const first = renderHook(() => usePdmRights({ ...initial, pdmToolId: 'first' }));
    const background = renderHook(() =>
      usePdmRights({ ...initial, pdmToolId: 'background', priority: false }),
    );
    const foreground = renderHook(() => usePdmRights({ ...initial, pdmToolId: 'foreground' }));
    const other = renderHook(() => usePdmRights({ ...initial, toolId: 'other' }));
    await advance();
    expect(api.checkPdmRights.mock.calls.map((call) => call[1].pdm_tool_id)).toEqual([
      'first',
      'pdm',
    ]);
    await act(async () => finishes[0](response));
    expect(api.checkPdmRights.mock.calls[2][1].pdm_tool_id).toBe('foreground');
    await act(async () => finishes[2](response));
    expect(api.checkPdmRights.mock.calls[3][1].pdm_tool_id).toBe('background');
    first.unmount();
    background.unmount();
    foreground.unmount();
    other.unmount();
  });

  it('removes aborted waiters and releases an active slot only once', async () => {
    const finishes: Array<(value: PdmRightsResponse) => void> = [];
    api.checkPdmRights.mockImplementation(
      () => new Promise<PdmRightsResponse>((resolve) => finishes.push(resolve)),
    );
    const first = renderHook(() => usePdmRights({ ...initial, pdmToolId: 'first' }));
    const cancelled = renderHook(() => usePdmRights({ ...initial, pdmToolId: 'cancelled' }));
    const second = renderHook(() => usePdmRights({ ...initial, pdmToolId: 'second' }));
    const third = renderHook(() => usePdmRights({ ...initial, pdmToolId: 'third' }));
    await advance();
    cancelled.unmount();
    first.unmount();
    expect(api.checkPdmRights.mock.calls.map((call) => call[1].pdm_tool_id)).toEqual([
      'first',
      'second',
    ]);
    await act(async () => finishes[0](response));
    expect(api.checkPdmRights).toHaveBeenCalledTimes(2);
    await act(async () => finishes[1](response));
    expect(api.checkPdmRights.mock.calls[2][1].pdm_tool_id).toBe('third');
    second.unmount();
    third.unmount();
  });
});
