import type {
  AccessPolicyPreviewDraft,
  AccessSummaryMode,
  AuthGroup,
  IndexAccessEntryUpdate,
  IndexAccessLevel,
  IndexAccessPolicy,
  IndexAccessPolicyUpdateRequest,
  ToolAccessEntry,
  ToolAccessEntryUpdate,
  ToolAccessLevel,
  ToolAccessPolicy,
  User,
} from '@/types';
import type { ToolAccessGroupOption, ToolAccessUserOption } from '@/components/ToolAccessEditor';

type ToolAccessUser = Pick<User, 'id' | 'username' | 'display_name' | 'role'>;
type ToolAccessGroup = Pick<AuthGroup, 'id' | 'key' | 'display_name' | 'provider' | 'member_count'>;

type AccessSurfaceFields = Partial<
  Pick<ToolAccessEntryUpdate, 'chat_access' | 'workspace_access' | 'mcp_access'>
>;

const DEFAULT_ACCESS_LEVEL: ToolAccessLevel = 'deny';

const ACCESS_SUMMARY_PILL_LABELS: Record<AccessSummaryMode, string> = {
  admins_only: 'Access: Admins only',
  everyone: 'Access: Everyone',
  custom: 'Access: Custom',
};

function isSetLevel<L extends ToolAccessLevel>(level: L | null | undefined): level is L {
  return level !== null && level !== undefined;
}

function hasAnyAccessRule(entry: AccessSurfaceFields): boolean {
  return (
    isSetLevel(entry.chat_access) ||
    isSetLevel(entry.workspace_access) ||
    isSetLevel(entry.mcp_access)
  );
}

function capToReadLevel(level: ToolAccessLevel): IndexAccessLevel {
  return level === 'read_write' ? 'read' : level;
}

function capNullableToReadLevel(
  level: ToolAccessLevel | null | undefined,
): IndexAccessLevel | null {
  return isSetLevel(level) ? capToReadLevel(level) : null;
}

function capToWriteCapability(level: ToolAccessLevel, supportsWrite: boolean): ToolAccessLevel {
  return !supportsWrite && level === 'read_write' ? 'read' : level;
}

function capNullableToWriteCapability(
  level: ToolAccessLevel | null | undefined,
  supportsWrite: boolean,
): ToolAccessLevel | null {
  return isSetLevel(level) ? capToWriteCapability(level, supportsWrite) : null;
}

export function stripEmptyAccessEntries<T extends AccessSurfaceFields>(entries: readonly T[]): T[] {
  return entries.filter(hasAnyAccessRule);
}

export function countEmptyAccessEntries<T extends AccessSurfaceFields>(
  entries: readonly T[],
): number {
  return entries.length - stripEmptyAccessEntries(entries).length;
}

export function normalizePolicyForCapability(
  policy: ToolAccessPolicy,
  options: { supportsWrite: boolean },
): ToolAccessPolicy {
  const { supportsWrite } = options;
  const normalizeEntry = (entry: ToolAccessEntry): ToolAccessEntry => ({
    ...entry,
    chat_access: capNullableToWriteCapability(entry.chat_access, supportsWrite),
    workspace_access: capNullableToWriteCapability(entry.workspace_access, supportsWrite),
    mcp_access: capNullableToWriteCapability(entry.mcp_access, supportsWrite),
  });

  return {
    ...policy,
    default_chat_access: capToWriteCapability(policy.default_chat_access, supportsWrite),
    default_workspace_access: capToWriteCapability(policy.default_workspace_access, supportsWrite),
    default_mcp_access: capToWriteCapability(
      policy.default_mcp_access ?? DEFAULT_ACCESS_LEVEL,
      supportsWrite,
    ),
    users: policy.users.map(normalizeEntry),
    groups: policy.groups.map(normalizeEntry),
  };
}

function toIndexEntryUpdate(entry: ToolAccessEntry): IndexAccessEntryUpdate {
  return {
    principal_id: entry.principal_id,
    chat_access: capNullableToReadLevel(entry.chat_access),
    workspace_access: capNullableToReadLevel(entry.workspace_access),
    mcp_access: capNullableToReadLevel(entry.mcp_access),
  };
}

export function indexPolicyToToolAccessPolicy(indexPolicy: IndexAccessPolicy): ToolAccessPolicy {
  return {
    tool_id: indexPolicy.index_name,
    default_chat_access: indexPolicy.default_chat_access,
    default_workspace_access: indexPolicy.default_workspace_access,
    default_mcp_access: indexPolicy.default_mcp_access,
    users: stripEmptyAccessEntries(indexPolicy.users),
    groups: stripEmptyAccessEntries(indexPolicy.groups),
  };
}

export function toolAccessPolicyToIndexUpdate(
  policy: ToolAccessPolicy,
): IndexAccessPolicyUpdateRequest {
  return {
    default_chat_access: capToReadLevel(policy.default_chat_access),
    default_workspace_access: capToReadLevel(policy.default_workspace_access),
    default_mcp_access: capToReadLevel(policy.default_mcp_access ?? DEFAULT_ACCESS_LEVEL),
    users: stripEmptyAccessEntries(policy.users).map(toIndexEntryUpdate),
    groups: stripEmptyAccessEntries(policy.groups).map(toIndexEntryUpdate),
  };
}

export function clampIndexPreviewDraft(draft: AccessPolicyPreviewDraft): AccessPolicyPreviewDraft {
  const normalized = normalizePolicyForCapability(
    { tool_id: '', ...draft },
    { supportsWrite: false },
  );
  return {
    default_chat_access: normalized.default_chat_access,
    default_workspace_access: normalized.default_workspace_access,
    default_mcp_access: normalized.default_mcp_access ?? DEFAULT_ACCESS_LEVEL,
    users: normalized.users,
    groups: normalized.groups,
  };
}

export function formatAccessSummaryPill(summary?: AccessSummaryMode | null): string | null {
  return summary ? ACCESS_SUMMARY_PILL_LABELS[summary] : null;
}

export function summarizeDraftAccessPolicy(policy: ToolAccessPolicy): AccessSummaryMode {
  const hasExplicitRules =
    stripEmptyAccessEntries(policy.users).length > 0 ||
    stripEmptyAccessEntries(policy.groups).length > 0;
  if (hasExplicitRules) {
    return 'custom';
  }

  const defaults = [
    policy.default_chat_access,
    policy.default_workspace_access,
    policy.default_mcp_access ?? DEFAULT_ACCESS_LEVEL,
  ];
  if (defaults.every((level) => level === DEFAULT_ACCESS_LEVEL)) {
    return 'admins_only';
  }
  if (defaults.every((level) => level !== DEFAULT_ACCESS_LEVEL)) {
    return 'everyone';
  }
  return 'custom';
}

export function toToolAccessUserOptions(users: readonly ToolAccessUser[]): ToolAccessUserOption[] {
  return users.map((user) => ({
    id: user.id,
    username: user.username,
    display_name: user.display_name,
    is_admin: user.role === 'admin',
  }));
}

export function toToolAccessGroupOptions(
  groups: readonly ToolAccessGroup[],
): ToolAccessGroupOption[] {
  return groups.map((group) => ({
    id: group.id,
    key: group.key,
    display_name: group.display_name,
    provider: group.provider,
    member_count: group.member_count,
  }));
}
