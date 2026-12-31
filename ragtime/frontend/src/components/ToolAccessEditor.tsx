import { Ban, ChevronDown, ChevronRight, MoreHorizontal, X } from 'lucide-react';
import { createPortal } from 'react-dom';
import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent as ReactKeyboardEvent,
  type RefObject,
} from 'react';

import { Popover } from './Popover';
import {
  SearchFilterBar,
  normalizeSearchFilterText,
  searchFilterTextMatchesQuery,
  useLocalSearchFilterState,
} from './shared/SearchFilterBar';
import type { ToolAccessEntry, ToolAccessLevel, ToolAccessPolicy } from '@/types';

export type { ToolAccessEntry, ToolAccessLevel, ToolAccessPolicy } from '@/types';

export interface ToolAccessUserOption {
  id: string;
  username: string;
  display_name: string | null;
  is_admin: boolean;
}

export interface ToolAccessGroupOption {
  id: string;
  key: string;
  display_name: string;
  provider: string;
  member_count: number;
}

interface ToolAccessEditorProps {
  policy: ToolAccessPolicy;
  userOptions: ToolAccessUserOption[];
  groupOptions: ToolAccessGroupOption[];
  disabled?: boolean;
  globalWriteEnabled?: boolean;
  autoFocusSearch?: boolean;
  supportsWrite?: boolean;
  onCheckUserAccess?: (userId: string) => void;
  onChange: (policy: ToolAccessPolicy) => void;
}

type EntrySurfaceValue = ToolAccessLevel | null;
type EntryKind = 'users' | 'groups';
type AccessSurfaceKey = 'chat_access' | 'workspace_access' | 'mcp_access';
type DefaultSurfaceKey = 'default_chat_access' | 'default_workspace_access' | 'default_mcp_access';
type DismissReason = 'pointer' | 'escape';

interface SurfaceColumn {
  key: AccessSurfaceKey;
  defaultKey: DefaultSurfaceKey;
  label: string;
  ariaName: string;
}

interface PrincipalCandidateBase {
  key: string;
  principalId: string;
  label: string;
  searchText: string;
}

type PrincipalCandidate =
  | (PrincipalCandidateBase & { kind: 'users'; source: ToolAccessUserOption })
  | (PrincipalCandidateBase & { kind: 'groups'; source: ToolAccessGroupOption });

interface PrincipalRow {
  key: string;
  kind: EntryKind;
  principalId: string;
  label: string;
  detail: string | null;
  groupProvider: string | null;
  memberCount: number | null;
  isAdmin: boolean;
  isAutomaticAdmin: boolean;
  badges: string[];
  surfaceValues: Record<AccessSurfaceKey, EntrySurfaceValue>;
  searchText: string;
}

interface PanelPlacement {
  align: 'start' | 'end';
  width: 'anchor' | number;
  minWidth?: number;
}

interface RowMenuItem {
  key: string;
  label: string;
  onSelect: () => void;
}

interface AccessSelectProps {
  ariaLabel: string;
  value: EntrySurfaceValue;
  options: Array<EntrySurfaceValue | 'inherit'>;
  disabled: boolean;
  globalWriteEnabled: boolean;
  supportsWrite: boolean;
  enforceDefaultWriteCeiling?: boolean;
  lockedExplanation?: string;
  inheritFallback?: ToolAccessLevel;
  onChange: (value: EntrySurfaceValue) => void;
}

const SURFACE_COLUMNS: readonly SurfaceColumn[] = [
  { key: 'chat_access', defaultKey: 'default_chat_access', label: 'Chat', ariaName: 'chat' },
  {
    key: 'workspace_access',
    defaultKey: 'default_workspace_access',
    label: 'Workspace',
    ariaName: 'workspace',
  },
  { key: 'mcp_access', defaultKey: 'default_mcp_access', label: 'MCP', ariaName: 'MCP' },
];

const DEFAULT_ACCESS_LEVEL: ToolAccessLevel = 'deny';
const ADMIN_LOCKED_EXPLANATION = 'Admins always have full access.';
const RULE_GUIDANCE =
  'Deny in any matching rule wins, even over a direct user grant. Otherwise the highest grant wins. Inherit adds no rule.';
const MCP_GUIDANCE =
  "MCP covers /mcp and custom /mcp/<route> endpoints. A route's tool or index selection can narrow access further, never widen it. Shared MCP credentials have no user, so only Default applies.";

const PORTAL_Z_INDEX = 9100;
const VIEWPORT_PADDING = 8;
const PANEL_GAP = 4;
const MAX_PANEL_HEIGHT = 288;
const SELECT_MIN_WIDTH = 140;
const ROW_MENU_WIDTH = 200;
const ENABLED_ITEM_SELECTOR =
  '[role="option"]:not([aria-disabled="true"]):not(:disabled), [role="menuitem"]:not([aria-disabled="true"]):not(:disabled)';

function defaultOptionsFor(supportsWrite: boolean): ToolAccessLevel[] {
  return supportsWrite ? ['deny', 'read', 'read_write'] : ['deny', 'read'];
}

function entryOptionsFor(supportsWrite: boolean): Array<EntrySurfaceValue | 'inherit'> {
  return supportsWrite ? ['inherit', 'deny', 'read', 'read_write'] : ['inherit', 'deny', 'read'];
}

function formatLevelLabel(level: EntrySurfaceValue | 'inherit'): string {
  if (level === 'inherit') return 'Inherit';
  if (level === 'read_write') return 'Read+Write';
  if (level === 'read') return 'Read';
  return 'Deny';
}

function adminSurfaceValuesFor(
  level: ToolAccessLevel,
): Record<AccessSurfaceKey, EntrySurfaceValue> {
  return { chat_access: level, workspace_access: level, mcp_access: level };
}

function inheritedDefaultLevel(level: ToolAccessLevel, writeAllowed: boolean): ToolAccessLevel {
  return level === 'read_write' && !writeAllowed ? 'read' : level;
}

function formatUserLabel(user: ToolAccessUserOption): string {
  return user.display_name?.trim() || user.username;
}

function formatUserDetail(user: ToolAccessUserOption): string {
  return `@${user.username.replace(/^@/, '')}`;
}

function formatUserEntryDetail(entry: ToolAccessEntry, fallbackUsername?: string): string {
  const rawDetail = entry.principal_detail?.trim() || fallbackUsername || entry.principal_id;
  return `@${rawDetail.replace(/^@/, '')}`;
}

function formatGroupProvider(provider: string): string {
  if (provider === 'local_managed') return 'Internal';
  if (provider === 'ldap') return 'LDAP';
  return provider;
}

function formatGroupMemberCount(count: number): string {
  return `${count} member${count === 1 ? '' : 's'}`;
}

function formatPrincipalLabel(entry: ToolAccessEntry): string {
  return entry.display_name?.trim() || entry.principal_detail?.trim() || entry.principal_id;
}

function isUnavailableCandidate(candidate: PrincipalCandidate): boolean {
  return candidate.kind === 'users' && candidate.source.is_admin;
}

function enabledRemoveButtons(container: HTMLElement | null): HTMLButtonElement[] {
  return Array.from(
    container?.querySelectorAll<HTMLButtonElement>('[data-tool-access-remove]:not(:disabled)') ??
      [],
  );
}

function hasAnyRule(entry: Pick<ToolAccessEntry, AccessSurfaceKey>): boolean {
  return [entry.chat_access, entry.workspace_access, entry.mcp_access].some(
    (level) => level !== null && level !== undefined,
  );
}

function surfaceValuesOf(entry: ToolAccessEntry): Record<AccessSurfaceKey, EntrySurfaceValue> {
  return {
    chat_access: entry.chat_access,
    workspace_access: entry.workspace_access,
    mcp_access: entry.mcp_access ?? null,
  };
}

function getEntryBadges(
  entry: ToolAccessEntry,
  group: ToolAccessGroupOption | undefined,
  isAdmin: boolean,
): string[] {
  const badges: string[] = [];
  if (entry.orphaned) {
    badges.push('Orphaned');
  }
  if (group && group.member_count === 0) {
    badges.push('No members');
  }
  if (!isAdmin && !hasAnyRule(entry)) {
    badges.push('No rule yet');
  }
  return badges;
}

function pickNavigationTarget(
  items: HTMLButtonElement[],
  key: string,
): HTMLButtonElement | undefined {
  if (items.length === 0) return undefined;
  const currentIndex = items.indexOf(document.activeElement as HTMLButtonElement);
  switch (key) {
    case 'ArrowDown':
      return items[(currentIndex + 1) % items.length];
    case 'ArrowUp':
      return items[currentIndex <= 0 ? items.length - 1 : currentIndex - 1];
    case 'Home':
      return items[0];
    case 'End':
      return items[items.length - 1];
    default:
      return undefined;
  }
}

function handleItemNavigation(event: ReactKeyboardEvent<HTMLElement>): void {
  const items = Array.from(
    event.currentTarget.querySelectorAll<HTMLButtonElement>(ENABLED_ITEM_SELECTOR),
  );
  const target = pickNavigationTarget(items, event.key);
  if (!target) return;
  event.preventDefault();
  event.stopPropagation();
  target.focus();
}

function computeAnchoredPanelStyle(anchor: DOMRect, placement: PanelPlacement): CSSProperties {
  const minWidth = placement.minWidth ?? 0;
  const width = placement.width === 'anchor' ? Math.max(anchor.width, minWidth) : placement.width;
  const spaceAbove = Math.max(0, anchor.top - VIEWPORT_PADDING);
  const spaceBelow = Math.max(0, window.innerHeight - anchor.bottom - VIEWPORT_PADDING);
  const opensUpward = spaceAbove > spaceBelow;
  const style: CSSProperties = {
    position: 'fixed',
    width,
    maxHeight: Math.min(opensUpward ? spaceAbove : spaceBelow, MAX_PANEL_HEIGHT),
    zIndex: PORTAL_Z_INDEX,
    left:
      placement.align === 'start'
        ? Math.min(anchor.left, window.innerWidth - VIEWPORT_PADDING - width)
        : Math.max(VIEWPORT_PADDING, anchor.right - width),
  };

  if (opensUpward) {
    style.bottom = window.innerHeight - anchor.top + PANEL_GAP;
  } else {
    style.top = anchor.bottom + PANEL_GAP;
  }
  return style;
}

function useAnchoredPanelStyle(
  isOpen: boolean,
  anchorRef: RefObject<HTMLElement | null>,
  placement: PanelPlacement,
): CSSProperties | null {
  const [style, setStyle] = useState<CSSProperties | null>(null);
  const { align, width, minWidth } = placement;

  useEffect(() => {
    if (!isOpen) {
      setStyle(null);
      return undefined;
    }

    const updatePosition = () => {
      const anchor = anchorRef.current;
      if (!anchor) return;
      setStyle(
        computeAnchoredPanelStyle(anchor.getBoundingClientRect(), { align, width, minWidth }),
      );
    };

    updatePosition();
    window.addEventListener('resize', updatePosition);
    window.addEventListener('scroll', updatePosition, true);
    return () => {
      window.removeEventListener('resize', updatePosition);
      window.removeEventListener('scroll', updatePosition, true);
    };
  }, [align, anchorRef, isOpen, minWidth, width]);

  return style;
}

function useDismissablePopup(
  isOpen: boolean,
  insideRefs: ReadonlyArray<RefObject<HTMLElement | null>>,
  onDismiss: (reason: DismissReason) => void,
): void {
  useEffect(() => {
    if (!isOpen) return undefined;

    const handlePointerDown = (event: MouseEvent) => {
      const target = event.target as Node;
      if (insideRefs.some((ref) => ref.current?.contains(target))) return;
      onDismiss('pointer');
    };
    const handleEscape = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      event.preventDefault();
      event.stopPropagation();
      onDismiss('escape');
    };

    document.addEventListener('mousedown', handlePointerDown);
    document.addEventListener('keydown', handleEscape, true);
    return () => {
      document.removeEventListener('mousedown', handlePointerDown);
      document.removeEventListener('keydown', handleEscape, true);
    };
  }, [insideRefs, isOpen, onDismiss]);
}

function LevelLabel({ level }: { level: EntrySurfaceValue | 'inherit' }) {
  return (
    <>
      {level === 'deny' ? (
        <Ban size={13} aria-hidden="true" className="tool-access-deny-icon" />
      ) : null}
      {formatLevelLabel(level)}
    </>
  );
}

function IdentityBadges({ kind, isAdmin = false }: { kind: EntryKind; isAdmin?: boolean }) {
  if (kind !== 'groups' && !isAdmin) {
    return null;
  }

  return (
    <>
      {kind === 'groups' ? <span className="tool-access-kind-badge">Group</span> : null}
      {isAdmin ? (
        <span className="tool-access-kind-badge tool-access-admin-badge">Admin</span>
      ) : null}
    </>
  );
}

function GroupMetadata({
  provider,
  memberCount,
}: {
  provider: string;
  memberCount: number | null;
}) {
  return (
    <span className="tool-access-group-candidate-meta">
      <span className="tool-access-group-provider-badge">{formatGroupProvider(provider)}</span>
      {memberCount !== null ? (
        <span className="tool-access-group-member-count">
          {formatGroupMemberCount(memberCount)}
        </span>
      ) : null}
    </span>
  );
}

function AccessSelect({
  ariaLabel,
  value,
  options,
  disabled,
  globalWriteEnabled,
  supportsWrite,
  enforceDefaultWriteCeiling = false,
  lockedExplanation,
  inheritFallback,
  onChange,
}: AccessSelectProps) {
  const listboxId = useId();
  const hintId = useId();
  const wrapRef = useRef<HTMLDivElement>(null);
  const panelRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const [open, setOpen] = useState(false);
  const isLocked = Boolean(lockedExplanation);
  const panelStyle = useAnchoredPanelStyle(open && !isLocked, wrapRef, {
    align: 'start',
    width: 'anchor',
    minWidth: SELECT_MIN_WIDTH,
  });

  const selectedValue = value ?? 'inherit';
  const displayedValue = selectedValue === 'read_write' && !supportsWrite ? 'read' : selectedValue;
  const blocksReadWrite = supportsWrite && enforceDefaultWriteCeiling && !globalWriteEnabled;
  const effectiveSelectedValue =
    !isLocked && blocksReadWrite && displayedValue === 'read_write' ? 'read' : displayedValue;
  const isDisabled = disabled && !isLocked;
  const inheritHint = value === null ? inheritFallback : undefined;

  const panelReady = panelStyle !== null;
  useEffect(() => {
    if (!open || !panelReady) return;
    panelRef.current?.querySelector<HTMLButtonElement>('[aria-selected="true"]')?.focus();
  }, [open, panelReady]);

  const dismiss = useCallback((reason: DismissReason) => {
    setOpen(false);
    if (reason === 'escape') {
      triggerRef.current?.focus();
    }
  }, []);
  const insideRefs = useMemo(() => [wrapRef, panelRef], []);
  useDismissablePopup(open, insideRefs, dismiss);

  const selectOption = (nextValue: EntrySurfaceValue | 'inherit', isDisabledOption: boolean) => {
    if (isDisabledOption) {
      return;
    }
    onChange(nextValue === 'inherit' ? null : nextValue);
    setOpen(false);
    triggerRef.current?.focus();
  };

  const handleTriggerKeyDown = (event: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (disabled || isLocked) return;
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return;
    event.preventDefault();
    setOpen(true);
  };

  const handlePanelKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'Tab') {
      setOpen(false);
      triggerRef.current?.focus();
      return;
    }
    handleItemNavigation(event);
  };

  const trigger = (
    <button
      ref={triggerRef}
      type="button"
      className={`tool-access-select${isLocked ? ' is-locked' : ''}`}
      role="combobox"
      aria-label={ariaLabel}
      aria-expanded={open}
      aria-controls={open ? listboxId : undefined}
      aria-haspopup="listbox"
      aria-disabled={isLocked ? 'true' : undefined}
      aria-describedby={inheritHint !== undefined ? hintId : undefined}
      value={effectiveSelectedValue}
      disabled={isDisabled}
      onClick={() => {
        if (disabled || isLocked) {
          return;
        }
        setOpen((current) => !current);
      }}
      onKeyDown={handleTriggerKeyDown}
    >
      <span className="tool-access-select-label">
        <LevelLabel level={effectiveSelectedValue} />
      </span>
      <ChevronDown
        size={14}
        aria-hidden="true"
        className={`tool-access-select-chevron${open ? ' is-open' : ''}`}
      />
    </button>
  );

  return (
    <div className="tool-access-select-wrap" ref={wrapRef}>
      {isLocked ? <Popover content={lockedExplanation}>{trigger}</Popover> : trigger}
      {inheritHint !== undefined ? (
        <span id={hintId} className="tool-access-inherit-hint">
          Default: {formatLevelLabel(inheritHint)}
        </span>
      ) : null}
      {open && panelStyle
        ? createPortal(
            <div
              ref={panelRef}
              id={listboxId}
              className="tool-access-select-dropdown"
              role="listbox"
              aria-label={`${ariaLabel} options`}
              style={panelStyle}
              onKeyDown={handlePanelKeyDown}
            >
              {options.map((option) => {
                const optionValue = option ?? 'inherit';
                const optionDisabled = blocksReadWrite && option === 'read_write';
                const optionButton = (
                  <button
                    key={optionValue}
                    type="button"
                    className={`tool-access-select-option${effectiveSelectedValue === optionValue ? ' is-selected' : ''}${optionDisabled ? ' is-disabled' : ''}`}
                    role="option"
                    aria-selected={effectiveSelectedValue === optionValue}
                    aria-disabled={optionDisabled ? 'true' : undefined}
                    tabIndex={0}
                    onClick={() => selectOption(option, optionDisabled)}
                  >
                    <LevelLabel level={option} />
                  </button>
                );

                if (optionDisabled) {
                  return (
                    <Popover
                      key={optionValue}
                      content="Setting Default to Read+Write would grant everyone write access. Enable Write Access on this tool first. Specific users and groups can still be granted Read+Write below."
                      zIndexAboveTrigger
                    >
                      {optionButton}
                    </Popover>
                  );
                }

                return optionButton;
              })}
            </div>,
            document.body,
          )
        : null}
    </div>
  );
}

function RowActionsMenu({
  rowLabel,
  items,
  disabled,
}: {
  rowLabel: string;
  items: RowMenuItem[];
  disabled: boolean;
}) {
  const menuId = useId();
  const triggerRef = useRef<HTMLButtonElement>(null);
  const panelRef = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);
  const panelStyle = useAnchoredPanelStyle(open, triggerRef, {
    align: 'end',
    width: ROW_MENU_WIDTH,
  });

  const dismiss = useCallback((reason: DismissReason) => {
    setOpen(false);
    if (reason === 'escape') {
      triggerRef.current?.focus();
    }
  }, []);
  const insideRefs = useMemo(() => [triggerRef, panelRef], []);
  useDismissablePopup(open, insideRefs, dismiss);

  const panelReady = panelStyle !== null;
  useEffect(() => {
    if (!open || !panelReady) return;
    panelRef.current?.querySelector<HTMLButtonElement>('[role="menuitem"]')?.focus();
  }, [open, panelReady]);

  const handlePanelKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'Tab') {
      setOpen(false);
      triggerRef.current?.focus();
      return;
    }
    handleItemNavigation(event);
  };

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        className="btn btn-secondary btn-sm btn-icon tool-access-row-menu-trigger"
        aria-label={`More actions for ${rowLabel}`}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls={open ? menuId : undefined}
        disabled={disabled}
        onClick={() => setOpen((current) => !current)}
      >
        <MoreHorizontal size={14} aria-hidden="true" />
      </button>
      {open && panelStyle
        ? createPortal(
            <div
              ref={panelRef}
              id={menuId}
              className="tool-access-row-menu"
              role="menu"
              aria-label={`Actions for ${rowLabel}`}
              style={panelStyle}
              onKeyDown={handlePanelKeyDown}
            >
              {items.map((item) => (
                <button
                  key={item.key}
                  type="button"
                  role="menuitem"
                  className="tool-access-row-menu-item"
                  onClick={() => {
                    setOpen(false);
                    triggerRef.current?.focus();
                    item.onSelect();
                  }}
                >
                  {item.label}
                </button>
              ))}
            </div>,
            document.body,
          )
        : null}
    </>
  );
}

function SurfaceCell({
  surfaceLabel,
  select,
}: {
  surfaceLabel: string;
  select: AccessSelectProps;
}) {
  return (
    <div className="tool-access-table-cell" role="cell">
      <span className="tool-access-mobile-label">{surfaceLabel}</span>
      <AccessSelect {...select} />
    </div>
  );
}

export function ToolAccessEditor({
  policy,
  userOptions,
  groupOptions,
  disabled = false,
  globalWriteEnabled = true,
  autoFocusSearch = false,
  supportsWrite = true,
  onCheckUserAccess,
  onChange,
}: ToolAccessEditorProps) {
  const searchState = useLocalSearchFilterState();
  const searchInputRef = useRef<HTMLInputElement>(null);
  const searchWrapRef = useRef<HTMLDivElement>(null);
  const browseTriggerRef = useRef<HTMLButtonElement>(null);
  const candidateListRef = useRef<HTMLDivElement>(null);
  const candidateListId = useId();
  const editorRef = useRef<HTMLDivElement>(null);
  const tableBodyId = useId();
  const pendingRemovalFocusRef = useRef<number | null>(null);
  const [isBrowseOpen, setIsBrowseOpen] = useState(false);
  const [dismissedSearchInput, setDismissedSearchInput] = useState<string | null>(null);
  const [highlightedCandidateKey, setHighlightedCandidateKey] = useState<string | null>(null);
  const [adminsExpanded, setAdminsExpanded] = useState(false);

  useEffect(() => {
    if (autoFocusSearch) {
      searchInputRef.current?.focus();
    }
  }, [autoFocusSearch]);

  useEffect(() => {
    const removedIndex = pendingRemovalFocusRef.current;
    if (removedIndex === null) return;
    pendingRemovalFocusRef.current = null;
    const removeButtons = enabledRemoveButtons(editorRef.current);
    const nextButton = removeButtons[Math.min(removedIndex, removeButtons.length - 1)];
    (nextButton ?? searchInputRef.current)?.focus();
  }, [policy]);

  const usersById = useMemo(
    () => new Map(userOptions.map((user) => [user.id, user])),
    [userOptions],
  );
  const groupsById = useMemo(
    () => new Map(groupOptions.map((group) => [group.id, group])),
    [groupOptions],
  );

  const selectedUserIds = useMemo(
    () => new Set(policy.users.map((entry) => entry.principal_id)),
    [policy.users],
  );
  const selectedGroupIds = useMemo(
    () => new Set(policy.groups.map((entry) => entry.principal_id)),
    [policy.groups],
  );
  const canBrowse =
    !disabled &&
    (userOptions.some((user) => !selectedUserIds.has(user.id)) ||
      groupOptions.some((group) => !selectedGroupIds.has(group.id)));

  const adminLevel: ToolAccessLevel = supportsWrite ? 'read_write' : 'read';

  const principalRows = useMemo<PrincipalRow[]>(() => {
    const adminSurfaceValues = adminSurfaceValuesFor(adminLevel);
    return [
      ...policy.users.map((entry): PrincipalRow => {
        const user = usersById.get(entry.principal_id);
        const isAdmin = user?.is_admin ?? false;
        const label = formatPrincipalLabel(entry);
        const detail = formatUserEntryDetail(entry, user?.username);
        return {
          key: `user-${entry.principal_id}`,
          kind: 'users',
          principalId: entry.principal_id,
          label,
          detail,
          groupProvider: null,
          memberCount: null,
          isAdmin,
          isAutomaticAdmin: false,
          badges: getEntryBadges(entry, undefined, isAdmin),
          surfaceValues: isAdmin ? adminSurfaceValues : surfaceValuesOf(entry),
          searchText: `${label} ${detail} ${user?.username || ''}`,
        };
      }),
      ...userOptions
        .filter((user) => user.is_admin && !selectedUserIds.has(user.id))
        .map((user): PrincipalRow => {
          const label = formatUserLabel(user);
          const detail = formatUserDetail(user);
          return {
            key: `user-${user.id}`,
            kind: 'users',
            principalId: user.id,
            label,
            detail,
            groupProvider: null,
            memberCount: null,
            isAdmin: true,
            isAutomaticAdmin: true,
            badges: [],
            surfaceValues: adminSurfaceValues,
            searchText: `${label} ${detail} ${user.username}`,
          };
        }),
      ...policy.groups.map((entry): PrincipalRow => {
        const group = groupsById.get(entry.principal_id);
        const label = formatPrincipalLabel(entry);
        const badges = getEntryBadges(entry, group, false);
        const provider = group?.provider ?? null;
        return {
          key: `group-${entry.principal_id}`,
          kind: 'groups',
          principalId: entry.principal_id,
          label,
          detail: group ? null : entry.principal_detail?.trim() || entry.principal_id,
          groupProvider: provider,
          memberCount: group?.member_count ?? null,
          isAdmin: false,
          isAutomaticAdmin: false,
          badges,
          surfaceValues: surfaceValuesOf(entry),
          searchText: `${label} ${group?.key ?? ''} ${provider ? formatGroupProvider(provider) : ''} ${badges.join(' ')}`,
        };
      }),
    ];
  }, [
    adminLevel,
    groupsById,
    policy.groups,
    policy.users,
    selectedUserIds,
    userOptions,
    usersById,
  ]);

  const rowFilterQueries = useMemo(() => {
    const liveInput = normalizeSearchFilterText(searchState.input);
    return [
      ...searchState.tags.map(normalizeSearchFilterText),
      ...(liveInput ? [liveInput] : []),
    ].filter(Boolean);
  }, [searchState.input, searchState.tags]);

  const isFiltering = rowFilterQueries.length > 0;
  const matchesRowFilter = (row: PrincipalRow) =>
    searchFilterTextMatchesQuery(row.searchText, rowFilterQueries);

  const ruleRows = principalRows.filter((row) => !row.isAutomaticAdmin && matchesRowFilter(row));
  const automaticAdminRows = principalRows.filter((row) => row.isAutomaticAdmin);
  const matchingAdminRows = automaticAdminRows.filter(matchesRowFilter);
  const visibleAdminRows = isFiltering
    ? matchingAdminRows
    : adminsExpanded
      ? automaticAdminRows
      : [];

  const candidateQueries = useMemo(() => {
    const normalized = normalizeSearchFilterText(searchState.input);
    return normalized ? [normalized] : [];
  }, [searchState.input]);

  const isBrowseMode = isBrowseOpen && candidateQueries.length === 0;

  const addableCandidates = useMemo<PrincipalCandidate[]>(() => {
    if (candidateQueries.length === 0 && !isBrowseMode) {
      return [];
    }

    const users: PrincipalCandidate[] = userOptions
      .filter((user) => !selectedUserIds.has(user.id))
      .map((user) => ({
        key: `candidate-user-${user.id}`,
        kind: 'users' as const,
        principalId: user.id,
        label: formatUserLabel(user),
        searchText: `${formatUserLabel(user)} ${user.username}`,
        source: user,
      }))
      .filter((candidate) => searchFilterTextMatchesQuery(candidate.searchText, candidateQueries));

    const groups: PrincipalCandidate[] = groupOptions
      .filter((group) => !selectedGroupIds.has(group.id))
      .map((group) => ({
        key: `candidate-group-${group.id}`,
        kind: 'groups' as const,
        principalId: group.id,
        label: group.display_name,
        searchText: `${group.display_name} ${group.key} ${formatGroupProvider(group.provider)} ${formatGroupMemberCount(group.member_count)}`,
        source: group,
      }))
      .filter((candidate) => searchFilterTextMatchesQuery(candidate.searchText, candidateQueries));

    return [...users, ...groups];
  }, [
    candidateQueries,
    groupOptions,
    isBrowseMode,
    selectedGroupIds,
    selectedUserIds,
    userOptions,
  ]);

  const isSearchDismissed = dismissedSearchInput === searchState.input;
  const candidateListOpen =
    !disabled &&
    !isSearchDismissed &&
    addableCandidates.length > 0 &&
    (candidateQueries.length > 0 || isBrowseMode);
  const candidateStyle = useAnchoredPanelStyle(candidateListOpen, searchWrapRef, {
    align: 'start',
    width: 'anchor',
  });

  const enabledCandidates = addableCandidates.filter(
    (candidate) => !isUnavailableCandidate(candidate),
  );
  const highlightedCandidate =
    enabledCandidates.find((candidate) => candidate.key === highlightedCandidateKey) ??
    enabledCandidates[0];

  const closeCandidates = useCallback(() => {
    setIsBrowseOpen(false);
    setDismissedSearchInput(searchState.input);
  }, [searchState.input]);

  const dismissCandidates = useCallback(
    (reason: DismissReason) => {
      closeCandidates();
      if (reason === 'escape') {
        const focusTarget =
          candidateQueries.length > 0 ? searchInputRef.current : browseTriggerRef.current;
        focusTarget?.focus();
      }
    },
    [candidateQueries.length, closeCandidates],
  );
  const candidateInsideRefs = useMemo(() => [candidateListRef, browseTriggerRef], []);
  useDismissablePopup(candidateListOpen, candidateInsideRefs, dismissCandidates);

  const handleCandidateListKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.key !== 'Tab') {
      handleItemNavigation(event);
      return;
    }
    event.preventDefault();
    closeCandidates();
    const focusTarget =
      candidateQueries.length > 0 ? searchInputRef.current : browseTriggerRef.current;
    focusTarget?.focus();
  };

  const candidateOptionId = (key: string) => `${candidateListId}-opt-${key}`;
  const listReady = candidateListOpen && candidateStyle !== null;
  const activeCandidateId =
    listReady && highlightedCandidate ? candidateOptionId(highlightedCandidate.key) : undefined;

  const prevSearchInputRef = useRef(searchState.input);
  useEffect(() => {
    if (prevSearchInputRef.current === searchState.input) return;
    prevSearchInputRef.current = searchState.input;
    setDismissedSearchInput(null);
  }, [searchState.input]);

  useEffect(() => {
    const input = searchInputRef.current;
    if (!input) return;
    if (!listReady) {
      input.removeAttribute('role');
      input.removeAttribute('aria-expanded');
      input.removeAttribute('aria-controls');
      input.removeAttribute('aria-activedescendant');
      return;
    }
    input.setAttribute('role', 'combobox');
    input.setAttribute('aria-expanded', 'true');
    input.setAttribute('aria-controls', candidateListId);
    if (activeCandidateId) {
      input.setAttribute('aria-activedescendant', activeCandidateId);
    } else {
      input.removeAttribute('aria-activedescendant');
    }
  }, [activeCandidateId, candidateListId, listReady]);

  useEffect(() => {
    if (!activeCandidateId) return;
    document.getElementById(activeCandidateId)?.scrollIntoView?.({ block: 'nearest' });
  }, [activeCandidateId]);

  const updateEntry = (
    kind: EntryKind,
    principalId: string,
    surface: AccessSurfaceKey,
    nextValue: EntrySurfaceValue,
  ) => {
    onChange({
      ...policy,
      [kind]: policy[kind].map((entry) =>
        entry.principal_id === principalId ? { ...entry, [surface]: nextValue } : entry,
      ),
    });
  };

  const setEntryLevelOnAllSurfaces = (
    kind: EntryKind,
    principalId: string,
    level: ToolAccessLevel,
  ) => {
    onChange({
      ...policy,
      [kind]: policy[kind].map((entry) =>
        entry.principal_id === principalId
          ? { ...entry, chat_access: level, workspace_access: level, mcp_access: level }
          : entry,
      ),
    });
  };

  const updateDefault = (key: DefaultSurfaceKey, nextValue: ToolAccessLevel) => {
    onChange({ ...policy, [key]: nextValue });
  };

  const addUser = (user: ToolAccessUserOption) => {
    onChange({
      ...policy,
      users: [
        ...policy.users,
        {
          principal_id: user.id,
          chat_access: null,
          workspace_access: null,
          mcp_access: null,
          display_name: formatUserLabel(user),
          principal_detail: user.username,
          orphaned: false,
        },
      ],
    });
    setIsBrowseOpen(false);
    searchState.clear();
  };

  const addGroup = (group: ToolAccessGroupOption) => {
    onChange({
      ...policy,
      groups: [
        ...policy.groups,
        {
          principal_id: group.id,
          chat_access: null,
          workspace_access: null,
          mcp_access: null,
          display_name: group.display_name,
          principal_detail: group.provider,
          orphaned: false,
        },
      ],
    });
    setIsBrowseOpen(false);
    searchState.clear();
  };

  const removeEntry = (kind: EntryKind, principalId: string) => {
    onChange({
      ...policy,
      [kind]: policy[kind].filter((entry) => entry.principal_id !== principalId),
    });
  };

  const addCandidate = (candidate: PrincipalCandidate) => {
    if (candidate.kind === 'users') {
      addUser(candidate.source);
      return;
    }
    addGroup(candidate.source);
  };

  const moveHighlight = (step: 1 | -1) => {
    if (!highlightedCandidate) return;
    const currentIndex = enabledCandidates.indexOf(highlightedCandidate);
    const nextIndex = (currentIndex + step + enabledCandidates.length) % enabledCandidates.length;
    setHighlightedCandidateKey(enabledCandidates[nextIndex].key);
  };

  const handleSearchKeyDownCapture = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (!candidateListOpen || event.target !== searchInputRef.current) return;
    if (event.key === 'Tab') {
      closeCandidates();
      return;
    }
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      event.stopPropagation();
      moveHighlight(event.key === 'ArrowDown' ? 1 : -1);
      return;
    }
    if (event.key === 'Enter' && highlightedCandidate) {
      event.preventDefault();
      event.stopPropagation();
      addCandidate(highlightedCandidate);
    }
  };

  const handleSearchKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    if (event.target !== browseTriggerRef.current) return;
    if (event.key === 'Tab') {
      if (isBrowseOpen) closeCandidates();
      return;
    }
    if (event.key !== 'ArrowDown') return;
    const firstCandidate =
      candidateListRef.current?.querySelector<HTMLButtonElement>(ENABLED_ITEM_SELECTOR);
    if (!firstCandidate) return;
    event.preventDefault();
    firstCandidate.focus();
  };

  const defaultSelectProps = (column: SurfaceColumn): AccessSelectProps => ({
    ariaLabel: `Default ${column.ariaName} access`,
    value: policy[column.defaultKey] ?? DEFAULT_ACCESS_LEVEL,
    options: defaultOptionsFor(supportsWrite),
    disabled,
    globalWriteEnabled,
    supportsWrite,
    enforceDefaultWriteCeiling: true,
    onChange: (value) => {
      if (value) {
        updateDefault(column.defaultKey, value);
      }
    },
  });

  const entrySelectProps = (row: PrincipalRow, column: SurfaceColumn): AccessSelectProps => ({
    ariaLabel: `${row.label} ${column.ariaName} access`,
    value: row.surfaceValues[column.key],
    options: entryOptionsFor(supportsWrite),
    disabled,
    globalWriteEnabled,
    supportsWrite,
    lockedExplanation: row.isAdmin ? ADMIN_LOCKED_EXPLANATION : undefined,
    inheritFallback: inheritedDefaultLevel(
      policy[column.defaultKey] ?? DEFAULT_ACCESS_LEVEL,
      supportsWrite && globalWriteEnabled,
    ),
    onChange: (value) => updateEntry(row.kind, row.principalId, column.key, value),
  });

  const rowMenuItems = (row: PrincipalRow): RowMenuItem[] => {
    const items: RowMenuItem[] = [
      {
        key: 'deny-all',
        label: 'Deny on all surfaces',
        onSelect: () => setEntryLevelOnAllSurfaces(row.kind, row.principalId, 'deny'),
      },
      {
        key: 'read-all',
        label: 'Allow Read on all surfaces',
        onSelect: () => setEntryLevelOnAllSurfaces(row.kind, row.principalId, 'read'),
      },
    ];
    if (row.kind === 'users' && onCheckUserAccess) {
      items.push({
        key: 'check-access',
        label: 'Check access',
        onSelect: () => onCheckUserAccess(row.principalId),
      });
    }
    return items;
  };

  const renderPrincipalRow = (row: PrincipalRow) => (
    <div
      key={row.key}
      className="tool-access-table-row"
      role="row"
      data-access-principal={`${row.kind === 'users' ? 'user' : 'group'}:${row.principalId}`}
    >
      <div className="tool-access-table-cell tool-access-principal-cell" role="cell">
        <div className="tool-access-principal">
          <span className="tool-access-principal-name">
            <span className="tool-access-identity">
              <span>{row.label}</span>
              <IdentityBadges kind={row.kind} isAdmin={row.isAdmin} />
            </span>
          </span>
          <div className="tool-access-principal-meta">
            {row.groupProvider ? (
              <GroupMetadata provider={row.groupProvider} memberCount={row.memberCount} />
            ) : null}
            {row.detail ? <span className="tool-access-principal-detail">{row.detail}</span> : null}
            {row.badges.length > 0 ? (
              <span className="tool-access-badges" aria-label={`${row.label} status`}>
                {row.badges.map((badge) => (
                  <span key={badge} className="tool-access-badge">
                    {badge}
                  </span>
                ))}
              </span>
            ) : null}
          </div>
        </div>
      </div>
      {SURFACE_COLUMNS.map((column) => (
        <SurfaceCell
          key={column.key}
          surfaceLabel={column.label}
          select={entrySelectProps(row, column)}
        />
      ))}
      <div
        className="tool-access-table-cell tool-access-remove-cell tool-access-actions-cell"
        role="cell"
      >
        {row.isAdmin ? null : (
          <RowActionsMenu rowLabel={row.label} items={rowMenuItems(row)} disabled={disabled} />
        )}
        <button
          type="button"
          className="btn btn-secondary btn-sm btn-icon"
          disabled={disabled || row.isAutomaticAdmin}
          aria-label={
            row.isAutomaticAdmin ? `${row.label} access is automatic` : `Remove ${row.label}`
          }
          data-tool-access-remove
          onClick={(event) => {
            if (row.isAutomaticAdmin) {
              return;
            }
            pendingRemovalFocusRef.current = enabledRemoveButtons(editorRef.current).indexOf(
              event.currentTarget,
            );
            removeEntry(row.kind, row.principalId);
          }}
        >
          <X size={14} aria-hidden="true" />
        </button>
      </div>
    </div>
  );

  const hasOverrides = policy.users.length > 0 || policy.groups.length > 0;
  const hasMatchingRows = ruleRows.length > 0 || visibleAdminRows.length > 0;

  return (
    <div className="tool-access-editor" ref={editorRef} data-tool-access-editor>
      <p className="tool-access-rule-guidance">{RULE_GUIDANCE}</p>

      <div
        className="tool-access-search"
        ref={searchWrapRef}
        data-tool-access-search
        onKeyDownCapture={handleSearchKeyDownCapture}
        onKeyDown={handleSearchKeyDown}
      >
        <SearchFilterBar
          state={searchState}
          inputRef={searchInputRef}
          placeholder="Search or add users and groups..."
          ariaLabel="Search or add users and groups"
          className="tool-access-search-bar"
          disabled={disabled}
        />
        <div className="tool-access-browse-hint">
          Type to search, or{' '}
          <button
            ref={browseTriggerRef}
            type="button"
            className="btn-link"
            disabled={!canBrowse}
            aria-expanded={canBrowse && isBrowseMode ? 'true' : 'false'}
            aria-controls={canBrowse ? candidateListId : undefined}
            onClick={() => {
              setDismissedSearchInput(null);
              setIsBrowseOpen((open) => !open);
            }}
          >
            browse all
          </button>{' '}
          to add users and groups.
        </div>
      </div>
      {candidateListOpen && candidateStyle
        ? createPortal(
            <div
              ref={candidateListRef}
              id={candidateListId}
              className="tool-access-search-dropdown"
              role="listbox"
              aria-label="Add users and groups"
              style={candidateStyle}
              data-tool-access-candidates
              onKeyDown={handleCandidateListKeyDown}
            >
              {addableCandidates.map((candidate) => {
                const isUnavailable = isUnavailableCandidate(candidate);
                const isHighlighted = candidate.key === highlightedCandidate?.key;
                return (
                  <button
                    key={candidate.key}
                    id={candidateOptionId(candidate.key)}
                    type="button"
                    className={`tool-access-search-option${isHighlighted ? ' is-highlighted' : ''}`}
                    role="option"
                    aria-label={`Add ${candidate.label}`}
                    aria-selected={isHighlighted}
                    disabled={isUnavailable}
                    title={isUnavailable ? 'Admins already have full access.' : undefined}
                    onMouseDown={(event) => event.preventDefault()}
                    onClick={() => addCandidate(candidate)}
                  >
                    <span className="tool-access-search-option-title">
                      <span className="tool-access-identity">
                        <span>{candidate.label}</span>
                        <IdentityBadges
                          kind={candidate.kind}
                          isAdmin={candidate.kind === 'users' && candidate.source.is_admin}
                        />
                      </span>
                    </span>
                    <span className="tool-access-search-option-detail">
                      {candidate.kind === 'groups' ? (
                        <GroupMetadata
                          provider={candidate.source.provider}
                          memberCount={candidate.source.member_count}
                        />
                      ) : (
                        formatUserDetail(candidate.source)
                      )}
                    </span>
                  </button>
                );
              })}
            </div>,
            document.body,
          )
        : null}

      <div
        className="tool-access-table"
        role="table"
        aria-label="Tool access policy editor"
        data-tool-access-table
      >
        <div className="tool-access-table-head" role="rowgroup">
          <div className="tool-access-table-row tool-access-table-row-header" role="row">
            <div className="tool-access-table-cell tool-access-principal-cell" role="columnheader">
              Who
            </div>
            {SURFACE_COLUMNS.map((column) => (
              <div key={column.key} className="tool-access-table-cell" role="columnheader">
                {column.label}
              </div>
            ))}
            <div className="tool-access-table-cell tool-access-remove-cell" role="columnheader">
              Actions
            </div>
          </div>
        </div>

        <div id={tableBodyId} className="tool-access-table-body" role="rowgroup">
          <div
            className="tool-access-table-row tool-access-default-row"
            role="row"
            data-access-principal="default"
          >
            <div className="tool-access-table-cell tool-access-principal-cell" role="cell">
              <div className="tool-access-principal">
                <span className="tool-access-principal-name">Default</span>
                <span className="tool-access-principal-detail">When no override matches</span>
              </div>
            </div>
            {SURFACE_COLUMNS.map((column) => (
              <SurfaceCell
                key={column.key}
                surfaceLabel={column.label}
                select={defaultSelectProps(column)}
              />
            ))}
            <div className="tool-access-table-cell tool-access-remove-cell" role="cell">
              <button
                type="button"
                className="btn btn-secondary btn-sm btn-icon tool-access-default-lock-btn"
                disabled
                aria-label="Default access cannot be removed"
                title="The Default row sets fallback access for everyone and cannot be removed."
              >
                <X size={14} aria-hidden="true" />
              </button>
            </div>
          </div>

          {ruleRows.map(renderPrincipalRow)}

          {automaticAdminRows.length > 0 && !isFiltering ? (
            <div
              className="tool-access-table-row tool-access-admin-summary-row"
              role="row"
              data-tool-access-admins-summary
            >
              <div className="tool-access-table-cell tool-access-principal-cell" role="cell">
                <button
                  type="button"
                  className="tool-access-admin-toggle"
                  aria-expanded={adminsExpanded}
                  aria-controls={tableBodyId}
                  onClick={() => setAdminsExpanded((current) => !current)}
                >
                  {adminsExpanded ? (
                    <ChevronDown size={14} aria-hidden="true" />
                  ) : (
                    <ChevronRight size={14} aria-hidden="true" />
                  )}
                  Admins ({automaticAdminRows.length})
                </button>
                <span className="tool-access-principal-detail">Always full access</span>
              </div>
            </div>
          ) : null}

          {visibleAdminRows.map(renderPrincipalRow)}

          {!hasOverrides && !isFiltering ? (
            <div className="tool-access-table-empty" role="row">
              <div className="tool-access-table-empty-cell" role="cell">
                No user or group overrides. Search above to add one.
              </div>
            </div>
          ) : null}

          {isFiltering && !hasMatchingRows ? (
            <div className="tool-access-table-empty" role="row">
              <div className="tool-access-table-empty-cell" role="cell">
                No matching overrides.
              </div>
            </div>
          ) : null}
        </div>
      </div>

      <p className="tool-access-mcp-note">{MCP_GUIDANCE}</p>
    </div>
  );
}
