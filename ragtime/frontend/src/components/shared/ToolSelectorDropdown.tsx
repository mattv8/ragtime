import { useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { Settings, ChevronRight, X, Globe2, Wrench } from 'lucide-react';
import { ContextMenu } from './ContextMenu';
import { Popover } from '../Popover';
import { useAnchoredMenuPosition } from '@/hooks/useAnchoredMenuPosition';
import {
  getEffectiveUserSpaceToolIdSet,
  getSelectableUserSpaceToolIds,
  getUserSpaceGroupCheckState,
  isUserSpaceToolAvailable,
  normalizeToolSelectionMode,
  setUserSpaceToolSelectionForTools,
  toggleUserSpaceToolGroupSelection,
  toggleUserSpaceToolSelection,
  type UserSpaceToolSelection,
} from '@/utils/userSpaceTools';
import type { ToolSelectionMode } from '@/types';
import '@/styles/desktop-paired-servers.css';

export interface ToolSelectorFocusRequest {
  toolId: string;
  requestId: number;
}

export interface ToolSelectorTool {
  id: string;
  name: string;
  tool_type: string;
  description?: string | null;
  group_id?: string | null;
  group_name?: string | null;
  available?: boolean;
  disabled_reason?: string | null;
  allow_write?: boolean;
  source_label?: string | null;
  server_id?: string | null;
  unavailable_code?:
    | 'auth_expired'
    | 'server_offline'
    | 'heartbeat_missing'
    | 'heartbeat_failed'
    | 'checking'
    | 'separate_chat'
    | null;
}

export interface ToolGroupInfo {
  id: string;
  name: string;
  source_label?: string | null;
  server_id?: string | null;
  available_count?: number;
  total_count?: number;
  server_state?: 'online' | 'offline' | 'auth_expired' | 'checking';
}

export interface ToolSelectorToolGroup extends ToolGroupInfo {
  tools: ToolSelectorTool[];
}

export interface ToolSelectorMenuItem {
  label: string;
  checked: boolean;
  disabled?: boolean;
  description?: ReactNode;
  onChange: () => void;
}

export interface ToolSelectorStatusBadge {
  label: string;
  tone: 'read' | 'write' | 'warning';
  scope?: 'global' | 'conversation' | 'workspace';
  title?: string;
  onClick?: () => void;
  ariaLabel?: string;
  disabled?: boolean;
}

export interface ToolSelectorStatusBadgeContext {
  selected: boolean;
  available: boolean;
}

interface ToolSelectorDropdownProps {
  availableTools: ToolSelectorTool[];
  selectedToolIds: Set<string>;
  toolSelectionMode?: ToolSelectionMode;
  onSelectionChange: (selection: UserSpaceToolSelection) => void;
  builtInTools?: ToolSelectorTool[];
  selectedBuiltInToolIds?: Set<string>;
  onToggleBuiltInTool?: (toolId: string) => void;
  onBulkBuiltInToggle?: (selected: boolean) => void;
  /** Selected tool group IDs. When a group is selected, all its tools are effectively enabled. */
  selectedToolGroupIds?: Set<string>;
  toolGroups?: ToolGroupInfo[];
  /** Which direction the dropdown opens. 'down' (default) for toolbars, 'up' for inline chat input. */
  openDirection?: 'down' | 'up';
  disabled?: boolean;
  readOnly?: boolean;
  saving?: boolean;
  title?: string;
  workspaceBuiltInSectionLabel?: string;
  /** When provided, renders a "Show tool calls" toggle at the bottom of the dropdown. */
  showToolCalls?: boolean;
  onToggleToolCalls?: (value: boolean) => void;
  /** Generic right-click menu generator for configured tools. */
  getToolMenuItems?: (tool: ToolSelectorTool) => ToolSelectorMenuItem[];
  /** Generic right-click menu generator for configured tool groups. */
  getToolGroupMenuItems?: (group: ToolSelectorToolGroup) => ToolSelectorMenuItem[];
  /** Optional status badge for configured tool rows. Defaults to global read/write when available. */
  getToolStatusBadge?: (
    tool: ToolSelectorTool,
    context: ToolSelectorStatusBadgeContext,
  ) => ToolSelectorStatusBadge | null;
  focusRequest?: ToolSelectorFocusRequest | null;
  onRequestEnableWorkspaceTool?: (toolId: string) => void;
  /** Trigger glyph: the default settings gear, or an unlabeled Wrench with a count badge. */
  triggerIcon?: 'settings' | 'wrench';
  /** Shown under the dropdown title. */
  subtitle?: ReactNode;
  /** Shown at the bottom of the dropdown surface. */
  footer?: ReactNode;
  /** Hides the Select all / Deselect all toggle in the title row. */
  hideBulkToggle?: boolean;
  /** Replaces the empty-state fallback when no tools are configured at all. */
  emptyMessage?: ReactNode;
  triggerId?: string;
  routeActive?: boolean;
}

export function ToolSelectorDropdown({
  availableTools,
  selectedToolIds,
  toolSelectionMode,
  onSelectionChange,
  builtInTools = [],
  selectedBuiltInToolIds,
  onToggleBuiltInTool,
  onBulkBuiltInToggle,
  selectedToolGroupIds,
  toolGroups,
  openDirection = 'down',
  disabled = false,
  readOnly = false,
  saving = false,
  title = 'Tools',
  workspaceBuiltInSectionLabel = 'Workspace Tools',
  showToolCalls,
  onToggleToolCalls,
  getToolMenuItems,
  getToolGroupMenuItems,
  getToolStatusBadge,
  focusRequest = null,
  onRequestEnableWorkspaceTool,
  triggerIcon = 'settings',
  subtitle,
  footer,
  hideBulkToggle = false,
  emptyMessage,
  triggerId,
  routeActive = true,
}: ToolSelectorDropdownProps) {
  const [showDropdown, setShowDropdown] = useState(false);
  const [expandedGroupId, setExpandedGroupId] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [highlightedFocusRequestId, setHighlightedFocusRequestId] = useState<number | null>(null);
  const [focusRetryTick, setFocusRetryTick] = useState(0);
  const dropdownRef = useRef<HTMLDivElement>(null);
  const triggerButtonRef = useRef<HTMLButtonElement>(null);
  const titleId = useId();
  const menuRef = useRef<HTMLDivElement>(null);
  const searchInputRef = useRef<HTMLInputElement>(null);
  const contextMenuRef = useRef<HTMLDivElement>(null);
  const toolRowRefs = useRef(new Map<string, HTMLElement>());
  const processedFocusRequestIdRef = useRef<number | null>(null);
  const focusRetryCountRef = useRef(0);
  const [contextMenu, setContextMenu] = useState<{
    kind: 'tool' | 'group';
    id: string;
    x: number;
    y: number;
  } | null>(null);
  const dropdownPosition = useAnchoredMenuPosition({
    open: showDropdown,
    triggerRef: dropdownRef,
    menuRef,
    placement: openDirection === 'up' ? 'top-end' : 'bottom-end',
    measureKey: `${searchQuery}:${expandedGroupId ?? ''}`,
  });

  // Build grouped structure
  const { groups, ungroupedTools } = useMemo(() => {
    const groupMap = new Map<string, ToolSelectorToolGroup>();
    const ungrouped: ToolSelectorTool[] = [];

    // Initialise groups from toolGroups prop if available
    if (toolGroups) {
      for (const g of toolGroups) {
        groupMap.set(g.id, { ...g, tools: [] });
      }
    }

    for (const tool of availableTools) {
      if (tool.group_id) {
        let entry = groupMap.get(tool.group_id);
        if (!entry) {
          entry = {
            id: tool.group_id,
            name: tool.group_name || 'Group',
            source_label: tool.source_label,
            server_id: tool.server_id,
            tools: [],
          };
          groupMap.set(tool.group_id, entry);
        }
        entry.tools.push(tool);
      } else {
        ungrouped.push(tool);
      }
    }

    // Remove groups with 0 tools
    const groupList = Array.from(groupMap.entries())
      .filter(([, v]) => v.tools.length > 0)
      .map(([, v]) => v);

    return { groups: groupList, ungroupedTools: ungrouped };
  }, [availableTools, toolGroups]);

  const contextMenuItems = useMemo(() => {
    if (!contextMenu) return [];
    if (contextMenu.kind === 'tool') {
      const tool = availableTools.find((candidate) => candidate.id === contextMenu.id);
      return tool && getToolMenuItems ? getToolMenuItems(tool) : [];
    }
    const group = groups.find((candidate) => candidate.id === contextMenu.id);
    return group && getToolGroupMenuItems ? getToolGroupMenuItems(group) : [];
  }, [availableTools, contextMenu, getToolGroupMenuItems, getToolMenuItems, groups]);

  const markFocusRequestHandled = useCallback(() => {
    if (!focusRequest) return;
    processedFocusRequestIdRef.current = focusRequest.requestId;
    focusRetryCountRef.current = 0;
    setHighlightedFocusRequestId(null);
  }, [focusRequest]);

  const closeDropdown = useCallback(() => {
    markFocusRequestHandled();
    setShowDropdown(false);
    setExpandedGroupId(null);
    setSearchQuery('');
  }, [markFocusRequestHandled]);

  useEffect(() => {
    if (!routeActive && showDropdown) closeDropdown();
  }, [closeDropdown, routeActive, showDropdown]);

  useEffect(() => {
    if (!showDropdown) return;
    function handleEscape(event: KeyboardEvent) {
      if (event.key !== 'Escape' || contextMenu) return;
      if (searchQuery && document.activeElement === searchInputRef.current) {
        event.preventDefault();
        setSearchQuery('');
        return;
      }
      event.preventDefault();
      closeDropdown();
      triggerButtonRef.current?.focus();
    }
    document.addEventListener('keydown', handleEscape);
    return () => document.removeEventListener('keydown', handleEscape);
  }, [closeDropdown, contextMenu, searchQuery, showDropdown]);

  // Close dropdown when clicking outside
  useEffect(() => {
    function handleClickOutside(event: MouseEvent) {
      const target = event.target as Node;
      if (
        dropdownRef.current &&
        !dropdownRef.current.contains(target) &&
        !menuRef.current?.contains(target) &&
        !contextMenuRef.current?.contains(target)
      ) {
        closeDropdown();
      }
    }

    if (showDropdown) {
      document.addEventListener('mousedown', handleClickOutside);
      return () => {
        document.removeEventListener('mousedown', handleClickOutside);
      };
    }
  }, [closeDropdown, showDropdown]);

  useLayoutEffect(() => {
    if (!focusRequest) return;
    if (processedFocusRequestIdRef.current === focusRequest.requestId) return;
    const requestedTool = availableTools.find((tool) => tool.id === focusRequest.toolId);
    if (!requestedTool) return;

    if (!showDropdown) {
      setShowDropdown(true);
      return;
    }
    if (searchQuery) {
      setSearchQuery('');
      return;
    }
    if (requestedTool.group_id && expandedGroupId !== requestedTool.group_id) {
      setExpandedGroupId(requestedTool.group_id);
      return;
    }

    const row = toolRowRefs.current.get(focusRequest.toolId);
    if (!row) {
      if (focusRetryCountRef.current >= 5) {
        processedFocusRequestIdRef.current = focusRequest.requestId;
        focusRetryCountRef.current = 0;
        return;
      }
      focusRetryCountRef.current += 1;
      const retryTimer = window.setTimeout(() => setFocusRetryTick((tick) => tick + 1), 0);
      return () => window.clearTimeout(retryTimer);
    }
    row.scrollIntoView?.({ behavior: 'smooth', block: 'center' });
    processedFocusRequestIdRef.current = focusRequest.requestId;
    focusRetryCountRef.current = 0;
    setHighlightedFocusRequestId(focusRequest.requestId);
  }, [availableTools, expandedGroupId, focusRequest, focusRetryTick, searchQuery, showDropdown]);

  useEffect(() => {
    if (highlightedFocusRequestId === null) return;
    const cleanupTimer = window.setTimeout(() => {
      setHighlightedFocusRequestId((currentRequestId) =>
        currentRequestId === highlightedFocusRequestId ? null : currentRequestId,
      );
    }, 2000);

    return () => {
      window.clearTimeout(cleanupTimer);
    };
  }, [highlightedFocusRequestId]);

  useEffect(() => {
    if (!showDropdown) {
      setSearchQuery('');
      return;
    }
    const handle = setTimeout(() => {
      const target =
        searchInputRef.current ??
        menuRef.current?.querySelector<HTMLElement>(
          'input:not(:disabled), button:not(:disabled), a[href]',
        ) ??
        menuRef.current;
      target?.focus();
    }, 0);
    return () => clearTimeout(handle);
  }, [showDropdown]);

  useEffect(() => {
    if (!showDropdown) {
      setContextMenu(null);
    }
  }, [showDropdown]);

  useEffect(() => {
    function handlePointerDown(event: MouseEvent) {
      const target = event.target as Node;
      if (contextMenuRef.current && !contextMenuRef.current.contains(target)) {
        setContextMenu(null);
      }
    }
    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === 'Escape') {
        setContextMenu(null);
      }
    }
    function handleWindowBlur() {
      setContextMenu(null);
    }
    if (contextMenu) {
      document.addEventListener('mousedown', handlePointerDown);
      document.addEventListener('keydown', handleKeyDown);
      window.addEventListener('blur', handleWindowBlur);
      return () => {
        document.removeEventListener('mousedown', handlePointerDown);
        document.removeEventListener('keydown', handleKeyDown);
        window.removeEventListener('blur', handleWindowBlur);
      };
    }
  }, [contextMenu]);

  const hasGroups = groups.length > 0;
  const builtInSelectedIds = selectedBuiltInToolIds ?? new Set<string>();
  const builtInSelectedCount = builtInTools.filter((tool) =>
    builtInSelectedIds.has(tool.id),
  ).length;
  const totalToolCount = getSelectableUserSpaceToolIds(availableTools).length + builtInTools.length;
  const selection = useMemo<UserSpaceToolSelection>(
    () => ({
      mode: normalizeToolSelectionMode(toolSelectionMode),
      toolIds: Array.from(selectedToolIds),
      toolGroupIds: Array.from(selectedToolGroupIds ?? new Set<string>()),
    }),
    [selectedToolIds, selectedToolGroupIds, toolSelectionMode],
  );
  const effectiveToolIds = useMemo(
    () => getEffectiveUserSpaceToolIdSet(selection, availableTools),
    [selection, availableTools],
  );

  // Effective selected count: direct + group-expanded
  const effectiveSelectedCount = useMemo(() => {
    const visibleSelectedCount = availableTools.filter(
      (tool) => isUserSpaceToolAvailable(tool) && effectiveToolIds.has(tool.id),
    ).length;
    return visibleSelectedCount + builtInSelectedCount;
  }, [availableTools, builtInSelectedCount, effectiveToolIds]);
  const unavailableSelectedCount = availableTools.filter(
    (tool) => !isUserSpaceToolAvailable(tool) && selectedToolIds.has(tool.id),
  ).length;
  const triggerLabel = `${title} (${effectiveSelectedCount + unavailableSelectedCount}/${totalToolCount + unavailableSelectedCount} selected${unavailableSelectedCount ? `, ${unavailableSelectedCount} unavailable` : ''})`;

  const searchNeedle = searchQuery.trim().toLowerCase();
  const isSearching = searchNeedle.length > 0;
  const showEmptyMessage =
    !isSearching &&
    availableTools.length === 0 &&
    builtInTools.length === 0 &&
    Boolean(emptyMessage);
  const toolMatchesSearch = useCallback(
    (tool: ToolSelectorTool) => {
      if (!searchNeedle) return true;
      return [
        tool.name,
        tool.tool_type,
        tool.description || '',
        tool.group_name || '',
        tool.source_label || '',
      ]
        .join(' ')
        .toLowerCase()
        .includes(searchNeedle);
    },
    [searchNeedle],
  );
  const filteredBuiltInTools = useMemo(
    () => builtInTools.filter(toolMatchesSearch),
    [builtInTools, toolMatchesSearch],
  );
  const filteredWorkspaceBuiltInTools = useMemo(
    () => filteredBuiltInTools.filter((tool) => tool.tool_type === 'workspace-built-in'),
    [filteredBuiltInTools],
  );
  const filteredChatBuiltInTools = useMemo(
    () => filteredBuiltInTools.filter((tool) => tool.tool_type !== 'workspace-built-in'),
    [filteredBuiltInTools],
  );
  const filteredGroups = useMemo(() => {
    if (!isSearching) return groups;
    return groups
      .map((group) => {
        const groupMatches = group.name.toLowerCase().includes(searchNeedle);
        const tools = groupMatches ? group.tools : group.tools.filter(toolMatchesSearch);
        return { ...group, tools };
      })
      .filter((group) => group.tools.length > 0);
  }, [groups, isSearching, searchNeedle, toolMatchesSearch]);
  const filteredUngroupedTools = useMemo(
    () => (isSearching ? ungroupedTools.filter(toolMatchesSearch) : ungroupedTools),
    [isSearching, toolMatchesSearch, ungroupedTools],
  );
  const visibleAvailableToolIds = useMemo(
    () => [
      ...filteredGroups.flatMap((group) => group.tools.map((tool) => tool.id)),
      ...filteredUngroupedTools.map((tool) => tool.id),
    ],
    [filteredGroups, filteredUngroupedTools],
  );
  const visibleSelectableToolIds = useMemo(() => {
    const visibleIds = new Set(visibleAvailableToolIds);
    return availableTools
      .filter((tool) => visibleIds.has(tool.id) && isUserSpaceToolAvailable(tool))
      .map((tool) => tool.id);
  }, [availableTools, visibleAvailableToolIds]);
  const visibleBuiltInToolIds = useMemo(
    () => filteredBuiltInTools.map((tool) => tool.id),
    [filteredBuiltInTools],
  );
  const allVisibleCount = visibleSelectableToolIds.length + visibleBuiltInToolIds.length;
  const visibleCustomCount = visibleSelectableToolIds.length;
  const visibleBuiltInCount = visibleBuiltInToolIds.length;
  const allVisibleCustomSelected =
    visibleCustomCount > 0 &&
    visibleSelectableToolIds.every((toolId) => effectiveToolIds.has(toolId));
  const noVisibleCustomSelected = visibleSelectableToolIds.every(
    (toolId) => !effectiveToolIds.has(toolId),
  );
  const allVisibleBuiltInSelected =
    visibleBuiltInCount > 0 &&
    visibleBuiltInToolIds.every((toolId) => builtInSelectedIds.has(toolId));
  const anyVisibleBuiltInSelected = visibleBuiltInToolIds.some((toolId) =>
    builtInSelectedIds.has(toolId),
  );
  const allVisibleSelected =
    allVisibleCount > 0 &&
    (visibleCustomCount === 0 || allVisibleCustomSelected) &&
    (visibleBuiltInCount === 0 || allVisibleBuiltInSelected);
  const bulkAction: 'deselect_custom' | 'deselect_all' | 'select_all' =
    allVisibleSelected && visibleCustomCount > 0
      ? 'deselect_custom'
      : noVisibleCustomSelected && anyVisibleBuiltInSelected
        ? 'deselect_all'
        : allVisibleSelected
          ? 'deselect_all'
          : 'select_all';

  // Group checkbox state
  const getGroupCheckState = (
    groupId: string,
    tools: ToolSelectorTool[],
  ): 'all' | 'some' | 'none' => {
    return getUserSpaceGroupCheckState(selection, availableTools, groupId, tools);
  };

  const handleGroupToggle = (groupId: string, tools: ToolSelectorTool[]) => {
    if (readOnly || disabled) return;
    const selectableTools = tools.filter(isUserSpaceToolAvailable);
    if (selectableTools.length === 0) return;
    onSelectionChange(toggleUserSpaceToolGroupSelection(selection, availableTools, groupId, tools));
  };

  const handleBulkToggle = () => {
    if (readOnly || disabled || allVisibleCount === 0) return;
    const scopedToolIds = isSearching
      ? visibleSelectableToolIds
      : getSelectableUserSpaceToolIds(availableTools);

    if (bulkAction === 'deselect_custom') {
      onSelectionChange(
        setUserSpaceToolSelectionForTools(selection, availableTools, scopedToolIds, false),
      );
      return;
    }

    const nextSelected = bulkAction === 'select_all';
    onSelectionChange(
      setUserSpaceToolSelectionForTools(selection, availableTools, scopedToolIds, nextSelected),
    );
    if (onBulkBuiltInToggle) {
      onBulkBuiltInToggle(nextSelected);
    }
  };

  const renderToolItem = (tool: ToolSelectorTool) => {
    const toolAvailable = isUserSpaceToolAvailable(tool);
    const disabledReason = toolAvailable ? null : tool.disabled_reason || 'No recent heartbeat';
    const reasonId = `${titleId}-reason-${tool.id}`;
    const canRequestEnableInWorkspace =
      disabledReason === 'Disabled in Workspace' && !!onRequestEnableWorkspaceTool;
    const isFocusHighlighted =
      focusRequest?.toolId === tool.id && focusRequest.requestId === highlightedFocusRequestId;
    const checked = effectiveToolIds.has(tool.id);
    const statusBadge = getToolStatusBadge
      ? getToolStatusBadge(tool, { selected: checked, available: toolAvailable })
      : tool.allow_write === true
        ? {
            label: 'Write',
            tone: 'write' as const,
            scope: 'global' as const,
            title: 'Write access enabled globally',
          }
        : null;
    const handleContextMenu = (event: React.MouseEvent) => {
      if (!getToolMenuItems) return;
      const items = getToolMenuItems(tool);
      if (items.length === 0) return;
      event.preventDefault();
      setContextMenu({ kind: 'tool', id: tool.id, x: event.clientX, y: event.clientY });
    };
    const body = (
      <>
        <input
          type="checkbox"
          checked={checked}
          aria-label={tool.source_label ? `${tool.name}, from ${tool.source_label}` : tool.name}
          onChange={() => {
            if (toolAvailable || checked)
              onSelectionChange(toggleUserSpaceToolSelection(selection, availableTools, tool.id));
          }}
          disabled={readOnly || disabled || (!toolAvailable && !checked)}
          aria-describedby={toolAvailable ? undefined : reasonId}
        />
        <span className="userspace-tool-item-body">
          <span className="userspace-tool-item-title-row">
            <strong>{tool.name}</strong>
            {statusBadge && !statusBadge.onClick && (
              <span
                className={`userspace-tool-status-badge userspace-tool-status-badge-${statusBadge.tone} ${statusBadge.scope ? `userspace-tool-status-badge-${statusBadge.scope}` : ''}`}
                title={statusBadge.title}
              >
                {statusBadge.scope === 'global' && <Globe2 size={10} strokeWidth={2.4} />}
                {statusBadge.label}
              </span>
            )}
          </span>
          <small className="userspace-muted userspace-tool-meta-line">
            <span>{tool.tool_type}</span>
            {disabledReason && (
              <span>
                <span id={reasonId}>{disabledReason}</span>
                {canRequestEnableInWorkspace && (
                  <>
                    <button
                      type="button"
                      className="btn-link userspace-tool-enable-link"
                      onClick={(event) => {
                        event.preventDefault();
                        event.stopPropagation();
                        onRequestEnableWorkspaceTool?.(tool.id);
                      }}
                      aria-label={`Enable ${tool.name} in Workspace Tools`}
                    >
                      Enable?
                    </button>
                  </>
                )}
              </span>
            )}
          </small>
        </span>
      </>
    );

    const commonProps = {
      className: `checkbox-label userspace-tool-item ${toolAvailable ? '' : 'userspace-tool-item-disabled'} ${isFocusHighlighted ? 'highlight-setting' : ''}`,
      onContextMenu: handleContextMenu,
      'data-tool-id': tool.id,
      'data-tool-source': tool.id.startsWith('hosted:') ? 'hosted' : 'local',
      ref: (element: HTMLElement | null) => {
        if (element) {
          toolRowRefs.current.set(tool.id, element);
        } else {
          toolRowRefs.current.delete(tool.id);
        }
      },
    };

    const item =
      toolAvailable && statusBadge?.onClick ? (
        <div key={tool.id} {...commonProps}>
          <label className="userspace-tool-item-check-label">{body}</label>
          <button
            type="button"
            className={`userspace-tool-status-badge userspace-tool-status-badge-${statusBadge.tone} ${statusBadge.scope ? `userspace-tool-status-badge-${statusBadge.scope}` : ''}`}
            title={statusBadge.title}
            aria-label={statusBadge.ariaLabel || statusBadge.title || statusBadge.label}
            aria-pressed={statusBadge.tone === 'write'}
            disabled={statusBadge.disabled}
            onClick={statusBadge.onClick}
          >
            {statusBadge.label}
          </button>
        </div>
      ) : toolAvailable ? (
        <label key={tool.id} {...commonProps}>
          {body}
        </label>
      ) : (
        <div key={tool.id} {...commonProps}>
          {body}
        </div>
      );

    return item;
  };

  const renderBuiltInToolItem = (tool: ToolSelectorTool) => (
    <label key={tool.id} className="checkbox-label userspace-tool-item userspace-tool-item-builtin">
      <input
        type="checkbox"
        checked={builtInSelectedIds.has(tool.id)}
        onChange={() => onToggleBuiltInTool?.(tool.id)}
        disabled={readOnly || disabled || !onToggleBuiltInTool}
      />
      <span>{tool.name}</span>
    </label>
  );

  const hasRightClickOptions = Boolean(getToolMenuItems || getToolGroupMenuItems);

  return (
    <div className="userspace-tool-picker-wrap" ref={dropdownRef}>
      <button
        id={triggerId}
        ref={triggerButtonRef}
        type="button"
        className={`btn btn-secondary btn-sm btn-icon userspace-toolbar-action-btn ${showDropdown ? 'active' : ''}`}
        onClick={() => {
          if (showDropdown) {
            closeDropdown();
          } else {
            setShowDropdown(true);
          }
        }}
        title={triggerLabel}
        aria-label={triggerLabel}
        aria-expanded={showDropdown}
        aria-haspopup="dialog"
        disabled={disabled}
      >
        {triggerIcon === 'wrench' ? (
          <Wrench size={16} aria-hidden="true" />
        ) : (
          <Settings size={14} aria-hidden="true" />
        )}
        {triggerIcon === 'wrench' ? (
          effectiveSelectedCount > 0 && (
            <span className="tool-count-badge">{effectiveSelectedCount}</span>
          )
        ) : (
          <span className="tool-count-badge">{effectiveSelectedCount}</span>
        )}
      </button>
      {showDropdown &&
        createPortal(
          <Popover
            content="Right-click a tool for more options"
            position="top"
            trigger="hover"
            followCursor
            requireHoverIdleMs={1000}
            focusTrigger={false}
            zIndexAboveTrigger
            disabled={!hasRightClickOptions || contextMenu !== null}
            className="userspace-tool-dropdown"
            style={{
              top: dropdownPosition?.top,
              left: dropdownPosition?.left,
              maxHeight: dropdownPosition?.maxHeight,
              maxWidth: dropdownPosition?.maxWidth,
              visibility: dropdownPosition ? 'visible' : 'hidden',
            }}
          >
            <div
              ref={menuRef}
              className="userspace-tool-dropdown-surface"
              data-tool-selector-surface
              role="dialog"
              aria-labelledby={titleId}
              tabIndex={-1}
            >
              <div className="userspace-tool-dropdown-title">
                <h4 id={titleId}>{title}</h4>
                <div className="userspace-tool-title-actions">
                  {saving && (
                    <span className="userspace-muted userspace-tool-saving">Saving...</span>
                  )}
                  {!hideBulkToggle && (
                    <button
                      type="button"
                      className="userspace-tool-bulk-toggle"
                      onClick={handleBulkToggle}
                      disabled={readOnly || disabled || allVisibleCount === 0}
                    >
                      {allVisibleSelected || bulkAction === 'deselect_all'
                        ? isSearching
                          ? 'Deselect visible'
                          : 'Deselect all'
                        : isSearching
                          ? 'Select visible'
                          : 'Select all'}
                    </button>
                  )}
                </div>
              </div>
              {subtitle && (
                <div className="userspace-tool-dropdown-subtitle" data-tool-selector-subtitle>
                  {subtitle}
                </div>
              )}
              {readOnly && <p className="userspace-muted">Read-only access</p>}
              {(availableTools.length > 1 || builtInTools.length > 1) && (
                <div className="model-selector-search userspace-tool-search">
                  <input
                    ref={searchInputRef}
                    type="text"
                    className="model-selector-search-input"
                    placeholder="Search tools..."
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    aria-label="Filter tools"
                  />
                  {searchQuery && (
                    <button
                      type="button"
                      className="model-selector-search-clear"
                      onClick={() => {
                        setSearchQuery('');
                        searchInputRef.current?.focus();
                      }}
                      title="Clear search"
                      aria-label="Clear search"
                    >
                      <X size={12} />
                    </button>
                  )}
                </div>
              )}
              <div className="userspace-tool-list model-selector-dropdown-inner">
                {builtInTools.length > 0 && (
                  <div className="userspace-tool-builtins">
                    {filteredWorkspaceBuiltInTools.length > 0 && (
                      <>
                        <div className="userspace-tool-section-label">
                          {workspaceBuiltInSectionLabel}
                        </div>
                        {filteredWorkspaceBuiltInTools.map(renderBuiltInToolItem)}
                      </>
                    )}
                    {filteredChatBuiltInTools.length > 0 && (
                      <>
                        <div className="userspace-tool-section-label">Built-in</div>
                        {filteredChatBuiltInTools.map(renderBuiltInToolItem)}
                      </>
                    )}
                  </div>
                )}
                {builtInTools.length > 0 && availableTools.length > 0 && (
                  <div className="userspace-tool-divider" />
                )}
                {hasGroups &&
                  filteredGroups.map((group) => {
                    const checkState = getGroupCheckState(group.id, group.tools);
                    const isExpanded = expandedGroupId === group.id;
                    const handleGroupContextMenu = (event: React.MouseEvent) => {
                      if (!getToolGroupMenuItems) return;
                      const items = getToolGroupMenuItems(group);
                      if (items.length === 0) return;
                      event.preventDefault();
                      setContextMenu({
                        kind: 'group',
                        id: group.id,
                        x: event.clientX,
                        y: event.clientY,
                      });
                    };
                    return (
                      <div
                        key={group.id}
                        className="tool-group-section"
                        data-tool-group-id={group.id}
                      >
                        <div
                          className={`tool-group-header ${isExpanded ? 'expanded' : ''}`}
                          onContextMenu={handleGroupContextMenu}
                        >
                          <label className="tool-group-checkbox-hit">
                            <input
                              type="checkbox"
                              className="tool-group-checkbox"
                              checked={checkState === 'all'}
                              ref={(el) => {
                                if (el) el.indeterminate = checkState === 'some';
                              }}
                              onChange={() => handleGroupToggle(group.id, group.tools)}
                              disabled={
                                readOnly || disabled || !group.tools.some(isUserSpaceToolAvailable)
                              }
                              onClick={(e) => e.stopPropagation()}
                              aria-label={`Select all tools in ${group.name}${group.source_label ? ` from ${group.source_label}` : ''}`}
                            />
                          </label>
                          <button
                            type="button"
                            className="tool-group-header-toggle"
                            aria-expanded={isExpanded}
                            onClick={() => setExpandedGroupId(isExpanded ? null : group.id)}
                          >
                            <span className="tool-group-name">
                              {group.name}
                              {group.source_label && (
                                <span className="tool-group-source-caption">
                                  {group.source_label}
                                </span>
                              )}
                            </span>
                            <span className="tool-group-count">
                              {group.server_state === 'offline'
                                ? 'Offline'
                                : group.server_state === 'auth_expired'
                                  ? 'Sign in required'
                                  : group.source_label &&
                                      group.tools.filter(isUserSpaceToolAvailable).length <
                                        group.tools.length
                                    ? `${group.tools.filter(isUserSpaceToolAvailable).length} of ${group.tools.length} available`
                                    : group.tools.length}
                            </span>
                            <ChevronRight
                              size={14}
                              className={`tool-group-chevron ${isExpanded ? 'rotated' : ''}`}
                            />
                          </button>
                        </div>
                        {isExpanded && (
                          <div className="tool-group-submenu">
                            {group.tools.map(renderToolItem)}
                          </div>
                        )}
                      </div>
                    );
                  })}
                {filteredUngroupedTools.map(renderToolItem)}
                {showEmptyMessage && (
                  <div className="model-selector-empty" data-tool-selector-empty>
                    {emptyMessage}
                  </div>
                )}
                {!showEmptyMessage &&
                  filteredBuiltInTools.length === 0 &&
                  filteredGroups.length === 0 &&
                  filteredUngroupedTools.length === 0 && (
                    <div className="model-selector-empty">
                      No tools match "{searchQuery.trim()}"
                    </div>
                  )}
              </div>
              {onToggleToolCalls !== undefined && showToolCalls !== undefined && (
                <div className="userspace-tool-calls-toggle">
                  <label className="chat-toggle-control" title="Show/hide tool calls in messages">
                    <span className="chat-toggle-label">Show tool calls</span>
                    <label className="toggle-switch">
                      <input
                        type="checkbox"
                        checked={showToolCalls}
                        onChange={(e) => onToggleToolCalls(e.target.checked)}
                      />
                      <span className="toggle-slider"></span>
                    </label>
                  </label>
                </div>
              )}
              {footer && (
                <div
                  className="userspace-tool-dropdown-footer"
                  data-tool-selector-footer
                  onClick={(event) => {
                    if ((event.target as Element | null)?.closest('button, a')) closeDropdown();
                  }}
                >
                  {footer}
                </div>
              )}
            </div>
          </Popover>,
          document.body,
        )}
      {contextMenu && contextMenuItems.length > 0 && (
        <ContextMenu
          ref={contextMenuRef}
          items={contextMenuItems.map((item) => ({
            label: item.label,
            checked: item.checked,
            disabled: item.disabled,
            description: item.description,
            onSelect: item.onChange,
          }))}
          x={contextMenu.x}
          y={contextMenu.y}
        />
      )}
    </div>
  );
}
