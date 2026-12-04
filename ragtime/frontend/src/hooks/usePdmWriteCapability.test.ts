import { act, renderHook, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { usePdmWriteCapability } from './usePdmWriteCapability';
import { usePdmRights } from './usePdmRights';

const api = vi.hoisted(() => ({ listPdmFolders: vi.fn(), checkPdmRights: vi.fn() }));
vi.mock('../api/solidworks', () => ({ solidworksApi: api }));

const input = {
  toolId: 'tool',
  pdmToolId: 'pdm',
  enabled: true,
  rootWriteReady: false,
  approvedReady: [] as string[],
};
const listing = {
  items: [{ name: 'A', vault_path: '\\A', rights: null, write_ready: true }],
  offset: 0,
  next_offset: 50,
  total: 100,
  snapshot: null,
  error: null,
};

describe('usePdmWriteCapability', () => {
  beforeEach(() => api.listPdmFolders.mockReset().mockResolvedValue(listing));

  it('skips listing for root or approved rights', () => {
    const { result, rerender } = renderHook((props) => usePdmWriteCapability(props), {
      initialProps: { ...input, rootWriteReady: true },
    });
    expect(result.current).toMatchObject({ status: 'verified', rootReady: true, readyCount: 1 });
    rerender({ ...input, approvedReady: ['\\A'] });
    expect(result.current).toMatchObject({ status: 'verified', readyFolders: ['\\A'] });
    expect(api.listPdmFolders).not.toHaveBeenCalled();
  });

  it('caches a partial listing and rechecks on demand', async () => {
    const { result, rerender } = renderHook((props) => usePdmWriteCapability(props), {
      initialProps: input,
    });
    await waitFor(() => expect(result.current.status).toBe('verified'));
    expect(result.current).toMatchObject({
      readyCount: 1,
      total: 100,
      partial: true,
      readyFolders: ['\\A'],
    });
    rerender({ ...input, enabled: false });
    expect(result.current.status).toBe('idle');
    rerender(input);
    expect(api.listPdmFolders).toHaveBeenCalledTimes(1);
    await act(async () => result.current.recheck());
    expect(api.listPdmFolders).toHaveBeenCalledTimes(2);
  });

  it('reports none and structured errors', async () => {
    api.listPdmFolders
      .mockResolvedValueOnce({ ...listing, items: [], next_offset: null })
      .mockResolvedValueOnce({ ...listing, error: { code: 'x', message: 'failed' } });
    const { result } = renderHook(() => usePdmWriteCapability(input));
    await waitFor(() => expect(result.current.status).toBe('none'));
    await act(async () => result.current.recheck());
    expect(result.current).toMatchObject({
      status: 'error',
      error: 'failed',
      errorInfo: { code: 'x' },
    });
  });

  it('serializes listing behind a rights request on the same tool', async () => {
    let finish!: (value: unknown) => void;
    api.checkPdmRights.mockImplementation(
      () =>
        new Promise((resolve) => {
          finish = resolve;
        }),
    );
    const rights = renderHook(() =>
      usePdmRights({
        ...input,
        enabled: false,
        manual: true,
        folders: [],
        allowChanges: false,
      }),
    );
    act(() => rights.result.current.recheck());
    const write = renderHook(() => usePdmWriteCapability(input));
    expect(write.result.current.status).toBe('checking');
    expect(api.listPdmFolders).not.toHaveBeenCalled();
    await act(async () =>
      finish({ checked: true, user: null, root: null, folders: [], error: null }),
    );
    await waitFor(() => expect(write.result.current.status).toBe('verified'));
    rights.unmount();
    write.unmount();
  });

  it.each([true, false])(
    'enables the write probe after rights succeed (root write ready: %s)',
    async (rootReady) => {
      let finish!: (value: unknown) => void;
      api.checkPdmRights.mockReset().mockImplementation(
        () =>
          new Promise((resolve) => {
            finish = resolve;
          }),
      );
      const { result } = renderHook(() => {
        const rights = usePdmRights({
          ...input,
          enabled: false,
          manual: true,
          folders: [],
          allowChanges: false,
        });
        const write = usePdmWriteCapability({
          ...input,
          enabled: rights.ok,
          rootWriteReady: rights.state.rootWriteReady,
        });
        return { rights, write };
      });
      act(() => result.current.rights.recheck());
      expect(api.listPdmFolders).not.toHaveBeenCalled();
      await act(async () =>
        finish({
          checked: true,
          user: 'Alice',
          root: { path: '\\', checked: true, exists: true, rights: null, write_ready: rootReady },
          folders: [],
          error: null,
        }),
      );
      await waitFor(() => expect(result.current.write.status).toBe('verified'));
      expect(api.listPdmFolders).toHaveBeenCalledTimes(rootReady ? 0 : 1);
      if (!rootReady) {
        expect(api.checkPdmRights.mock.invocationCallOrder[0]).toBeLessThan(
          api.listPdmFolders.mock.invocationCallOrder[0],
        );
      }
    },
  );
});
