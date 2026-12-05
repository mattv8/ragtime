import { useCallback, useEffect, useRef, useState } from 'react';
import { solidworksApi } from '../api/solidworks';
import { IDLE_FILE_ACCESS, type FileAccessState } from '../utils/solidworksPdmAccess';
import { enqueuePdmCall } from './pdmCallQueue';

export function usePdmFileAccess(input: {
  toolId: string | null;
  pdmToolId: string | null;
  enabled: boolean;
}): { state: FileAccessState; recheck: () => void } {
  const key = JSON.stringify([input.toolId, input.pdmToolId]);
  const current = useRef(input);
  current.current = input;
  const controller = useRef<AbortController | null>(null);
  const cache = useRef(new Map<string, FileAccessState>());
  const [, refresh] = useState(0);

  const recheck = useCallback(() => {
    const { toolId, pdmToolId, enabled } = current.current;
    if (!enabled || !toolId || !pdmToolId) return;
    const requestKey = JSON.stringify([toolId, pdmToolId]);
    controller.current?.abort();
    const abort = new AbortController();
    controller.current = abort;
    cache.current.set(requestKey, { ...IDLE_FILE_ACCESS, status: 'checking' });
    refresh((value) => value + 1);
    void enqueuePdmCall(toolId, {
      priority: true,
      signal: abort.signal,
      run: () => solidworksApi.checkPdmFileAccess(toolId, { pdm_tool_id: pdmToolId }, abort.signal),
    })
      .then((result) => {
        if (abort.signal.aborted) return;
        cache.current.set(requestKey, { status: 'done', result, error: null });
        refresh((value) => value + 1);
      })
      .catch((error: unknown) => {
        if (abort.signal.aborted || (error instanceof Error && error.name === 'AbortError')) return;
        cache.current.set(requestKey, {
          status: 'error',
          result: null,
          error: error instanceof Error ? error.message : String(error),
        });
        refresh((value) => value + 1);
      });
  }, []);

  useEffect(() => {
    const entries = cache.current;
    if (input.enabled && input.toolId && input.pdmToolId && !cache.current.has(key)) recheck();
    return () => {
      controller.current?.abort();
      if (entries.get(key)?.status === 'checking') entries.delete(key);
    };
  }, [key, input.enabled, input.toolId, input.pdmToolId, recheck]);

  return {
    state:
      input.enabled && input.toolId && input.pdmToolId
        ? (cache.current.get(key) ?? IDLE_FILE_ACCESS)
        : IDLE_FILE_ACCESS,
    recheck,
  };
}
