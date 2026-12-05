import { act, renderHook, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { usePdmFileAccess } from './usePdmFileAccess';
import { enqueuePdmCall } from './pdmCallQueue';

const api = vi.hoisted(() => ({ checkPdmFileAccess: vi.fn() }));
vi.mock('../api/solidworks', () => ({ solidworksApi: api }));
const input = { toolId: 'tool', pdmToolId: 'pdm', enabled: true };
const response = {
  checked: true,
  user: 'user',
  folders: [],
  summary: { total: 0, readable: 0, denied: 0, unknown: 0 },
  error: null,
};

describe('usePdmFileAccess', () => {
  beforeEach(() => {
    api.checkPdmFileAccess.mockReset().mockResolvedValue(response);
  });
  it('waits for other PDM calls for the same tool', async () => {
    let release!: () => void;
    const signal = new AbortController().signal;
    const blocking = enqueuePdmCall('tool', {
      priority: true,
      signal,
      run: () =>
        new Promise<void>((resolve) => {
          release = resolve;
        }),
    });
    const { result } = renderHook(usePdmFileAccess, { initialProps: input });
    expect(api.checkPdmFileAccess).not.toHaveBeenCalled();
    act(() => release());
    await blocking;
    await waitFor(() => expect(result.current.state.status).toBe('done'));
  });
  it('checks once per key and rechecks on request', async () => {
    const { result, rerender } = renderHook(usePdmFileAccess, { initialProps: input });
    await waitFor(() => expect(result.current.state.status).toBe('done'));
    rerender(input);
    expect(api.checkPdmFileAccess).toHaveBeenCalledTimes(1);
    act(() => result.current.recheck());
    await waitFor(() => expect(api.checkPdmFileAccess).toHaveBeenCalledTimes(2));
  });
  it('aborts on key change and unmount', async () => {
    api.checkPdmFileAccess.mockImplementation(() => new Promise(() => {}));
    const { rerender, unmount } = renderHook(usePdmFileAccess, { initialProps: input });
    await waitFor(() => expect(api.checkPdmFileAccess).toHaveBeenCalledTimes(1));
    const first = api.checkPdmFileAccess.mock.calls[0][2] as AbortSignal;
    rerender({ ...input, pdmToolId: 'other' });
    expect(first.aborted).toBe(true);
    await waitFor(() => expect(api.checkPdmFileAccess).toHaveBeenCalledTimes(2));
    const second = api.checkPdmFileAccess.mock.calls[1][2] as AbortSignal;
    unmount();
    expect(second.aborted).toBe(true);
  });
  it('keeps backend errors and maps network failures', async () => {
    api.checkPdmFileAccess
      .mockResolvedValueOnce({ ...response, error: { code: 'no_index', message: 'none' } })
      .mockRejectedValueOnce(new Error('network'));
    const { result } = renderHook(usePdmFileAccess, { initialProps: input });
    await waitFor(() => expect(result.current.state.status).toBe('done'));
    expect(result.current.state.result?.error?.code).toBe('no_index');
    act(() => result.current.recheck());
    await waitFor(() =>
      expect(result.current.state).toMatchObject({ status: 'error', error: 'network' }),
    );
  });
});
