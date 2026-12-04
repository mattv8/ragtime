import { useCallback, useEffect, useRef, useState } from 'react';
import { solidworksApi, type PdmApiError, type PdmRightsResponse } from '../api/solidworks';
import { vaultFolderKey } from '../utils/solidworksPdmLink';
import { resolveRightsState, type RightsState } from '../utils/solidworksPdmRights';
import { enqueuePdmCall } from './pdmCallQueue';

const DEBOUNCE_MS = 400;

interface UsePdmRightsInput {
  toolId: string | null;
  pdmToolId: string | null;
  folders: string[];
  allowChanges: boolean;
  enabled: boolean;
  manual?: boolean;
  priority?: boolean;
}

interface UsePdmRightsResult {
  state: RightsState;
  loading: boolean;
  error: string | null;
  errorInfo: PdmApiError | null;
  ok: boolean;
  user: string | null;
  recheck: () => void;
}

export function usePdmRights(input: UsePdmRightsInput): UsePdmRightsResult {
  const { toolId, pdmToolId, folders, allowChanges, enabled } = input;
  const key = JSON.stringify([toolId, pdmToolId, allowChanges, folders.map(vaultFolderKey).sort()]);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const controller = useRef<AbortController | null>(null);
  const identity = toolId && pdmToolId ? JSON.stringify([toolId, pdmToolId]) : null;
  const carried = useRef<{
    identity: string | null;
    response: PdmRightsResponse | null;
    ok: boolean;
    generation: number;
  }>({
    identity,
    response: null,
    ok: false,
    generation: 0,
  });
  if (carried.current.identity !== identity) {
    carried.current = {
      identity,
      response: null,
      ok: false,
      generation: carried.current.generation + 1,
    };
  }
  const active = Boolean((enabled || (input.manual && carried.current.ok)) && identity);
  const permitted = Boolean((enabled || input.manual) && identity);
  const current = useRef({ input, key, permitted });
  current.current = { input, key, permitted };
  const [result, setResult] = useState<{
    key: string;
    generation: number;
    response: PdmRightsResponse | null;
    error: string | null;
    loading: boolean;
  } | null>(null);
  const latestResult = useRef(result);
  latestResult.current = result;

  const recheck = useCallback(() => {
    if (timer.current !== null) clearTimeout(timer.current);
    timer.current = null;
    controller.current?.abort();
    const { input: options, key: requestKey, permitted: canRequest } = current.current;
    if (!canRequest || !options.toolId || !options.pdmToolId) return;
    const abort = new AbortController();
    const generation = carried.current.generation;
    controller.current = abort;
    setResult({ key: requestKey, generation, response: null, error: null, loading: true });
    const requestToolId = options.toolId;
    const requestPdmId = options.pdmToolId;
    void enqueuePdmCall(requestToolId, {
      priority: options.priority ?? true,
      signal: abort.signal,
      run: () =>
        solidworksApi.checkPdmRights(
          requestToolId,
          { pdm_tool_id: requestPdmId, folders: options.allowChanges ? options.folders : [] },
          abort.signal,
        ),
    })
      .then((response) => {
        if (
          !abort.signal.aborted &&
          controller.current === abort &&
          current.current.permitted &&
          current.current.key === requestKey &&
          carried.current.generation === generation
        ) {
          carried.current.ok = Boolean(!response.error && response.root?.checked);
          carried.current.response = carried.current.ok ? response : null;
          setResult({
            key: requestKey,
            generation,
            response,
            error: response.error?.message ?? null,
            loading: false,
          });
        }
      })
      .catch((error: unknown) => {
        if (abort.signal.aborted || (error instanceof Error && error.name === 'AbortError')) return;
        if (
          current.current.permitted &&
          controller.current === abort &&
          current.current.key === requestKey &&
          carried.current.generation === generation
        ) {
          carried.current.ok = false;
          carried.current.response = null;
          setResult({
            key: requestKey,
            generation,
            response: null,
            error: error instanceof Error ? error.message : String(error),
            loading: false,
          });
        }
      });
  }, []);

  useEffect(() => {
    if (!active) {
      if (latestResult.current?.loading) setResult(null);
      return;
    }
    const result = latestResult.current;
    if (
      result?.key === key &&
      result.generation === carried.current.generation &&
      !result.loading &&
      !result.error &&
      result.response?.root?.checked
    )
      return;
    timer.current = setTimeout(recheck, DEBOUNCE_MS);
    return () => {
      if (timer.current !== null) clearTimeout(timer.current);
      timer.current = null;
      controller.current?.abort();
      controller.current = null;
    };
  }, [active, key, recheck]);

  useEffect(
    () => () => {
      if (timer.current !== null) clearTimeout(timer.current);
      controller.current?.abort();
    },
    [key],
  );

  const fresh =
    permitted && result?.key === key && result.generation === carried.current.generation
      ? result
      : null;
  return {
    state: resolveRightsState({
      response:
        fresh?.response ??
        (permitted && (!fresh || fresh.loading) ? carried.current.response : null),
      allowChanges,
      folders,
    }),
    loading: fresh?.loading ?? active,
    error: fresh?.error ?? null,
    errorInfo: fresh?.response?.error ?? null,
    ok: carried.current.ok,
    user: carried.current.ok ? (carried.current.response?.user ?? null) : null,
    recheck,
  };
}
