import { useCallback, useEffect, useRef, useState } from 'react';
import { solidworksApi } from '../api/solidworks';
import { IDLE_WRITE_CHECK, type WriteCheckState } from '../utils/solidworksPdmAccess';
import { enqueuePdmCall } from './pdmCallQueue';

interface UsePdmWriteCapabilityInput {
  toolId: string | null;
  pdmToolId: string | null;
  enabled: boolean;
  priority?: boolean;
  rootWriteReady: boolean;
  approvedReady: string[];
}

export function usePdmWriteCapability(input: UsePdmWriteCapabilityInput): WriteCheckState & {
  recheck: () => void;
} {
  const key = JSON.stringify([input.toolId, input.pdmToolId]);
  const current = useRef(input);
  current.current = input;
  const controller = useRef<AbortController | null>(null);
  const cache = useRef(new Map<string, WriteCheckState>());
  const [, refresh] = useState(0);

  const recheck = useCallback(() => {
    const options = current.current;
    if (!options.enabled || !options.toolId || !options.pdmToolId) return;
    const requestKey = JSON.stringify([options.toolId, options.pdmToolId]);
    controller.current?.abort();
    if (options.rootWriteReady || options.approvedReady.length) {
      cache.current.delete(requestKey);
      refresh((value) => value + 1);
      return;
    }
    const abort = new AbortController();
    controller.current = abort;
    cache.current.set(requestKey, { ...IDLE_WRITE_CHECK, status: 'checking' });
    refresh((value) => value + 1);
    void enqueuePdmCall(options.toolId, {
      priority: options.priority ?? true,
      signal: abort.signal,
      run: () =>
        solidworksApi.listPdmFolders(
          options.toolId!,
          { pdm_tool_id: options.pdmToolId!, path: '\\', offset: 0 },
          abort.signal,
        ),
    })
      .then((response) => {
        if (abort.signal.aborted) return;
        const readyFolders = response.items
          .filter((item) => item.write_ready)
          .map((item) => item.vault_path);
        cache.current.set(requestKey, {
          ...IDLE_WRITE_CHECK,
          status: response.error ? 'error' : readyFolders.length ? 'verified' : 'none',
          readyCount: readyFolders.length,
          total: response.total,
          partial: response.next_offset !== null,
          readyFolders,
          error: response.error?.message ?? null,
          errorInfo: response.error,
        });
        refresh((value) => value + 1);
      })
      .catch((error: unknown) => {
        if (abort.signal.aborted || (error instanceof Error && error.name === 'AbortError')) return;
        cache.current.set(requestKey, {
          ...IDLE_WRITE_CHECK,
          status: 'error',
          error: error instanceof Error ? error.message : String(error),
        });
        refresh((value) => value + 1);
      });
  }, []);

  useEffect(() => {
    if (
      input.enabled &&
      input.toolId &&
      input.pdmToolId &&
      !input.rootWriteReady &&
      !input.approvedReady.length &&
      !cache.current.has(key)
    )
      recheck();
  }, [
    input.enabled,
    input.toolId,
    input.pdmToolId,
    input.rootWriteReady,
    input.approvedReady.length,
    key,
    recheck,
  ]);

  useEffect(
    () => () => {
      controller.current?.abort();
      if (cache.current.get(key)?.status === 'checking') cache.current.delete(key);
    },
    [key],
  );

  let state = IDLE_WRITE_CHECK;
  if (input.enabled && input.toolId && input.pdmToolId) {
    if (input.rootWriteReady || input.approvedReady.length) {
      state = {
        ...IDLE_WRITE_CHECK,
        status: 'verified',
        rootReady: input.rootWriteReady,
        readyCount: input.approvedReady.length || 1,
        readyFolders: input.approvedReady,
      };
    } else {
      state = cache.current.get(key) ?? { ...IDLE_WRITE_CHECK, status: 'checking' };
    }
  }
  return { ...state, recheck };
}
