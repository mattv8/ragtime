import { useCallback, useEffect, useRef, useState } from 'react';
import { api } from '../api/client';
import type { PdmIndexStatusResponse, ToolConfig } from '../types/api';

export interface UsePdmToolsResult {
  tools: ToolConfig[];
  loading: boolean;
  loadError: string | null;
  indexStatus: PdmIndexStatusResponse | null;
  statusError: string | null;
  indexStatuses: Record<string, PdmIndexStatusResponse | null>;
  statusErrors: Record<string, string | null>;
  refreshStatuses: (ids?: string[]) => Promise<void>;
  refresh: () => Promise<void>;
  refreshStatus: () => Promise<void>;
}

const message = (error: unknown) => (error instanceof Error ? error.message : String(error));

export function usePdmTools(linkedToolIds: string | string[] | null): UsePdmToolsResult {
  const idsKey = JSON.stringify([
    ...new Set(typeof linkedToolIds === 'string' ? [linkedToolIds] : (linkedToolIds ?? [])),
  ]);
  const ids = JSON.parse(idsKey) as string[];
  const firstId = ids[0];
  const [tools, setTools] = useState<ToolConfig[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [indexStatuses, setIndexStatuses] = useState<Record<string, PdmIndexStatusResponse | null>>(
    {},
  );
  const [statusErrors, setStatusErrors] = useState<Record<string, string | null>>({});
  const [hidden, setHidden] = useState(document.hidden);
  const [statusSettled, setStatusSettled] = useState(0);
  const listGeneration = useRef(0);
  const inFlight = useRef(new Map<string, { promise: Promise<void> }>());
  const previousIds = useRef<string[]>([]);

  const refreshStatuses = useCallback(
    async (requestedIds?: string[]): Promise<void> => {
      const linkedIds = JSON.parse(idsKey) as string[];
      await Promise.all(
        [...new Set(requestedIds ?? linkedIds)]
          .filter((id) => linkedIds.includes(id))
          .map((id) => {
            const existing = inFlight.current.get(id);
            if (existing) return existing.promise;
            const entry = { promise: Promise.resolve() };
            entry.promise = (async () => {
              try {
                const next = await api.getPdmIndexStatus(id);
                if (inFlight.current.get(id) === entry) {
                  setIndexStatuses((previous) => ({ ...previous, [id]: next }));
                  setStatusErrors((previous) => ({ ...previous, [id]: null }));
                }
              } catch (error) {
                if (inFlight.current.get(id) === entry)
                  setStatusErrors((previous) => ({ ...previous, [id]: message(error) }));
              } finally {
                if (inFlight.current.get(id) === entry) {
                  inFlight.current.delete(id);
                  setStatusSettled((previous) => previous + 1);
                }
              }
            })();
            inFlight.current.set(id, entry);
            return entry.promise;
          }),
      );
    },
    [idsKey],
  );
  const refreshStatus = useCallback(() => refreshStatuses(), [refreshStatuses]);

  const refreshList = useCallback(async () => {
    const generation = ++listGeneration.current;
    setLoading(true);
    try {
      const next = await api.listToolConfigs();
      if (generation === listGeneration.current) {
        setTools(next.filter((tool) => tool.tool_type === 'solidworks_pdm'));
        setLoadError(null);
      }
    } catch (error) {
      if (generation === listGeneration.current) setLoadError(message(error));
    } finally {
      if (generation === listGeneration.current) setLoading(false);
    }
  }, []);

  const refresh = useCallback(async () => {
    await Promise.all([refreshList(), refreshStatus()]);
  }, [refreshList, refreshStatus]);

  useEffect(() => {
    void refreshList();
    return () => {
      listGeneration.current += 1;
    };
  }, [refreshList]);
  useEffect(() => {
    const linkedIds = JSON.parse(idsKey) as string[];
    const added = linkedIds.filter((id) => !previousIds.current.includes(id));
    for (const id of previousIds.current) {
      if (!linkedIds.includes(id)) inFlight.current.delete(id);
    }
    previousIds.current = linkedIds;
    setIndexStatuses((previous) =>
      Object.fromEntries(Object.entries(previous).filter(([id]) => linkedIds.includes(id))),
    );
    setStatusErrors((previous) =>
      Object.fromEntries(Object.entries(previous).filter(([id]) => linkedIds.includes(id))),
    );
    void refreshStatuses(added);
  }, [idsKey, refreshStatuses]);
  useEffect(
    () => () => {
      inFlight.current.clear();
      previousIds.current = [];
    },
    [],
  );
  useEffect(() => {
    const onVisibilityChange = () => setHidden(document.hidden);
    document.addEventListener('visibilitychange', onVisibilityChange);
    return () => document.removeEventListener('visibilitychange', onVisibilityChange);
  }, []);
  useEffect(() => {
    const linkedIds = JSON.parse(idsKey) as string[];
    const active = linkedIds.some((id) => {
      const job = indexStatuses[id]?.current_job?.status;
      return job === 'pending' || job === 'indexing';
    });
    if (hidden || inFlight.current.size || !active) return;
    const timer = window.setTimeout(() => void refreshStatus(), 3000);
    return () => window.clearTimeout(timer);
  }, [hidden, indexStatuses, idsKey, refreshStatus, statusSettled]);

  return {
    tools,
    loading,
    loadError,
    indexStatus: firstId ? (indexStatuses[firstId] ?? null) : null,
    statusError: firstId ? (statusErrors[firstId] ?? null) : null,
    indexStatuses,
    statusErrors,
    refresh,
    refreshStatus,
    refreshStatuses,
  };
}
