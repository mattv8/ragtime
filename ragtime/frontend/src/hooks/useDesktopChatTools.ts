import { useCallback, useEffect, useRef, useState } from 'react';
import { apiFetch } from '@/api/client';
import type {
  ToolGroupInfo,
  ToolSelectorMenuItem,
  ToolSelectorStatusBadge,
  ToolSelectorStatusBadgeContext,
  ToolSelectorTool,
} from '@/components/shared/ToolSelectorDropdown';
import {
  getEffectiveUserSpaceToolIdSet,
  type UserSpaceToolSelection,
} from '@/utils/userSpaceTools';

interface Grants {
  options?: Record<string, string>;
  sources?: Record<string, string>;
  catalog?: ToolSelectorTool[];
  groups?: ToolGroupInfo[];
  selected: string[];
  write_ids?: string[];
  mcp_revision?: number | null;
  scope?: string | null;
}

const emptyGrants: Grants = { catalog: [], groups: [], selected: [], write_ids: [] };
const conflictMessage = 'Available MCP tools changed. Review and choose again.';

function normalizeGrants(grants: Grants): Grants {
  return {
    ...grants,
    catalog:
      grants.catalog ??
      Object.entries(grants.options ?? {}).map(([id, name]) => ({
        id,
        name,
        tool_type: id.split(':')[0],
        group_id: id.startsWith('mcp:') ? `mcp:${id.split(':')[1]}` : null,
        group_name: grants.sources?.[id] ?? null,
      })),
    groups: grants.groups ?? [],
    selected: grants.selected ?? [],
    write_ids: grants.write_ids ?? [],
  };
}

export function useDesktopChatTools(conversationId: string | null) {
  const [grants, setGrants] = useState<Grants>(emptyGrants);
  const [grantsPath, setGrantsPath] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const generation = useRef(0);
  const active = useRef<AbortController | null>(null);
  const putInFlightRef = useRef(false);
  const refreshQueuedAfterPutRef = useRef(false);
  const optimisticStateRef = useRef<{ selectedIds: string[]; writeIds: string[] } | null>(null);
  const refreshRef = useRef<(preserveError?: boolean) => void>(() => {});
  const path = conversationId ? `/desktop/tools/${encodeURIComponent(conversationId)}` : null;

  const request = useCallback(
    async (
      update?: { ids: string[]; writeIds: string[]; revision?: number | null },
      preserveError = false,
    ) => {
      if (!path) return;
      if (!update && putInFlightRef.current) {
        refreshQueuedAfterPutRef.current = true;
        return;
      }
      const current = ++generation.current;
      active.current?.abort();
      const controller = new AbortController();
      active.current = controller;
      const isCurrent = () => generation.current === current && !controller.signal.aborted;
      let conflict = false;
      let resync = false;
      if (update) {
        putInFlightRef.current = true;
        optimisticStateRef.current = { selectedIds: update.ids, writeIds: update.writeIds };
        setGrants((previous) => ({
          ...previous,
          selected: update.ids,
          write_ids: update.writeIds,
        }));
      }
      setSaving(true);
      if (!preserveError) setError('');
      try {
        const response = await apiFetch(path, {
          signal: controller.signal,
          ...(update && {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              ids: update.ids,
              write_ids: update.writeIds,
              ...(update.ids.some((id) => id.startsWith('mcp:')) && update.revision != null
                ? { mcp_revision: update.revision }
                : {}),
            }),
          }),
        });
        if (response.status === 409) {
          conflict = true;
          let payload: unknown;
          try {
            payload = await response.json();
          } catch {
            /* reload below */
          }
          const candidate =
            payload && typeof payload === 'object' && 'detail' in payload
              ? (payload as { detail: unknown }).detail
              : payload;
          if (candidate && typeof candidate === 'object' && 'selected' in candidate) {
            if (isCurrent()) {
              optimisticStateRef.current = null;
              setGrants(normalizeGrants(candidate as Grants));
              setGrantsPath(path);
            }
          } else {
            const refreshed = await apiFetch(path, { signal: controller.signal });
            if (!refreshed.ok) throw new Error();
            const data: Grants = await refreshed.json();
            if (isCurrent()) {
              optimisticStateRef.current = null;
              setGrants(normalizeGrants(data));
              setGrantsPath(path);
            }
          }
          if (isCurrent()) setError(conflictMessage);
          return;
        }
        if (!response.ok) throw new Error();
        const data: Grants = await response.json();
        if (isCurrent()) {
          optimisticStateRef.current = null;
          setGrants(normalizeGrants(data));
          setGrantsPath(path);
        }
      } catch {
        if (isCurrent()) {
          setError(
            conflict
              ? conflictMessage
              : update
                ? 'Could not confirm access. Please try again.'
                : 'Could not load tools for this chat.',
          );
          resync = Boolean(update && !conflict);
        }
      } finally {
        if (isCurrent()) {
          setSaving(false);
          if (update) {
            putInFlightRef.current = false;
            if (resync || refreshQueuedAfterPutRef.current) {
              refreshQueuedAfterPutRef.current = false;
              refreshRef.current(resync);
            }
          }
        }
      }
    },
    [path],
  );
  refreshRef.current = (preserveError = false) => {
    void request(undefined, preserveError);
  };

  useEffect(() => {
    setGrants(emptyGrants);
    setGrantsPath(null);
    setError('');
    setSaving(false);
    putInFlightRef.current = false;
    refreshQueuedAfterPutRef.current = false;
    optimisticStateRef.current = null;
    if (!path) return;
    const refresh = () => {
      void request();
    };
    refresh();
    window.addEventListener('focus', refresh);
    window.addEventListener('ragtime-desktop-tools-changed', refresh);
    return () => {
      generation.current += 1;
      active.current?.abort();
      putInFlightRef.current = false;
      refreshQueuedAfterPutRef.current = false;
      optimisticStateRef.current = null;
      window.removeEventListener('focus', refresh);
      window.removeEventListener('ragtime-desktop-tools-changed', refresh);
    };
  }, [path, request]);

  const currentGrants = path && path === grantsPath ? grants : emptyGrants;
  const availableTools = currentGrants.catalog ?? [];
  const selectedToolIds = new Set(currentGrants.selected);
  const writableToolIds = new Set(currentGrants.write_ids ?? []);
  const handleSelectionChange = (selection: UserSpaceToolSelection) => {
    const requested = getEffectiveUserSpaceToolIdSet(selection, availableTools);
    const ids = new Set(optimisticStateRef.current?.selectedIds ?? currentGrants.selected);
    for (const id of new Set([...currentGrants.selected, ...requested])) {
      if (requested.has(id) !== selectedToolIds.has(id)) {
        if (requested.has(id)) ids.add(id);
        else ids.delete(id);
      }
    }
    const nextIds = [...ids];
    void request({
      ids: nextIds,
      writeIds: (optimisticStateRef.current?.writeIds ?? [...writableToolIds]).filter((id) =>
        ids.has(id),
      ),
      revision: currentGrants.mcp_revision,
    });
  };
  const toggleWriteForTool = (id: string) => {
    const next = new Set(optimisticStateRef.current?.writeIds ?? writableToolIds);
    if (next.has(id)) next.delete(id);
    else next.add(id);
    void request({
      ids: optimisticStateRef.current?.selectedIds ?? [...selectedToolIds],
      writeIds: [...next],
      revision: currentGrants.mcp_revision,
    });
  };
  const getToolMenuItems = (tool: ToolSelectorTool): ToolSelectorMenuItem[] =>
    tool.id.startsWith('toolconfig:') && tool.allow_write === true
      ? [
          {
            label: 'Allow write operations in this chat',
            checked: writableToolIds.has(tool.id),
            disabled: saving || !selectedToolIds.has(tool.id),
            description: selectedToolIds.has(tool.id)
              ? 'Default is read-only per chat.'
              : 'Select this tool first to enable writes.',
            onChange: () => toggleWriteForTool(tool.id),
          },
        ]
      : [];
  const getToolStatusBadge = (
    tool: ToolSelectorTool,
    ctx: ToolSelectorStatusBadgeContext,
  ): ToolSelectorStatusBadge => {
    if (!ctx.available)
      return {
        label: 'Separate chat',
        tone: 'warning',
        title: tool.disabled_reason || 'Use a separate chat',
      };
    if (tool.id.startsWith('toolconfig:') && tool.allow_write) {
      const badge: ToolSelectorStatusBadge =
        writableToolIds.has(tool.id) && ctx.selected
          ? {
              label: 'Write',
              tone: 'write',
              scope: 'conversation',
              title: 'Write enabled in this chat',
            }
          : {
              label: 'Read-only',
              tone: 'read',
              scope: 'conversation',
              title: 'Read-only in this chat (right-click to allow writes)',
            };
      return ctx.selected
        ? {
            ...badge,
            onClick: () => toggleWriteForTool(tool.id),
            disabled: saving,
            ariaLabel: writableToolIds.has(tool.id)
              ? `Disable write access for ${tool.name} in this chat`
              : `Allow write operations for ${tool.name} in this chat`,
          }
        : badge;
    }
    return { label: 'Read-only', tone: 'read' };
  };
  return {
    availableTools,
    toolGroups: currentGrants.groups ?? [],
    selectedToolIds,
    writableToolIds,
    saving: path ? saving : false,
    error: path ? error : '',
    handleSelectionChange,
    getToolMenuItems,
    getToolStatusBadge,
    retry: () => {
      void request();
    },
  };
}
