import { describe, expect, it } from 'vitest';

import {
  clampIndexPreviewDraft,
  countEmptyAccessEntries,
  formatAccessSummaryPill,
  indexPolicyToToolAccessPolicy,
  normalizePolicyForCapability,
  stripEmptyAccessEntries,
  summarizeDraftAccessPolicy,
  toolAccessPolicyToIndexUpdate,
  toToolAccessGroupOptions,
  toToolAccessUserOptions,
} from './toolAccessOptions';
import type {
  AuthGroup,
  IndexAccessPolicy,
  ToolAccessEntry,
  ToolAccessPolicy,
  User,
} from '@/types';

type ToolAccessUserInput = Pick<User, 'id' | 'username' | 'display_name' | 'role'>;
type ToolAccessGroupInput = Pick<
  AuthGroup,
  'id' | 'key' | 'display_name' | 'provider' | 'member_count'
>;

describe('tool access option projections', () => {
  it('projects administrator status from role while preserving user identity and labels', () => {
    const users: readonly ToolAccessUserInput[] = Object.freeze([
      Object.freeze({
        id: 'user-admin',
        username: 'administrator',
        display_name: null,
        role: 'admin' as const,
      }),
      Object.freeze({
        id: 'user-named-admin',
        username: 'admin-like-user',
        display_name: '',
        role: 'user' as const,
      }),
      Object.freeze({
        id: 'user-whitespace-name',
        username: 'sloane',
        display_name: '  Sloane  ',
        role: 'user' as const,
      }),
    ]);

    const options = toToolAccessUserOptions(users);

    expect(options).toEqual([
      { id: 'user-admin', username: 'administrator', display_name: null, is_admin: true },
      { id: 'user-named-admin', username: 'admin-like-user', display_name: '', is_admin: false },
      {
        id: 'user-whitespace-name',
        username: 'sloane',
        display_name: '  Sloane  ',
        is_admin: false,
      },
    ]);
    expect(options).not.toBe(users);
    expect(options[0]).not.toBe(users[0]);
  });

  it('preserves ordered group metadata in fresh options', () => {
    const groups: readonly ToolAccessGroupInput[] = Object.freeze([
      Object.freeze({
        id: 'group-ldap',
        key: 'cn=engineering,ou=groups,dc=example,dc=com',
        display_name: 'Engineering',
        provider: 'ldap' as const,
        member_count: 0,
      }),
      Object.freeze({
        id: 'group-local',
        key: 'release-managers',
        display_name: 'Release Managers',
        provider: 'local' as const,
        member_count: 3,
      }),
    ]);

    const options = toToolAccessGroupOptions(groups);

    expect(options).toEqual([
      {
        id: 'group-ldap',
        key: 'cn=engineering,ou=groups,dc=example,dc=com',
        display_name: 'Engineering',
        provider: 'ldap',
        member_count: 0,
      },
      {
        id: 'group-local',
        key: 'release-managers',
        display_name: 'Release Managers',
        provider: 'local',
        member_count: 3,
      },
    ]);
    expect(options).not.toBe(groups);
    expect(options[0]).not.toBe(groups[0]);
  });

  it('returns a fresh empty array for empty principal lists', () => {
    const users: readonly ToolAccessUserInput[] = Object.freeze([]);
    const groups: readonly ToolAccessGroupInput[] = Object.freeze([]);

    expect(toToolAccessUserOptions(users)).toEqual([]);
    expect(toToolAccessUserOptions(users)).not.toBe(users);
    expect(toToolAccessGroupOptions(groups)).toEqual([]);
    expect(toToolAccessGroupOptions(groups)).not.toBe(groups);
  });
});

function entry(overrides: Partial<ToolAccessEntry> & { principal_id: string }): ToolAccessEntry {
  return { chat_access: null, workspace_access: null, ...overrides };
}

describe('access entry helpers', () => {
  const emptyRow = entry({ principal_id: 'user-empty' });
  const chatRow = entry({ principal_id: 'user-chat', chat_access: 'read' });
  const mcpRow = entry({ principal_id: 'group-mcp', mcp_access: 'deny' });

  it('keeps only rows that grant or deny at least one surface', () => {
    expect(stripEmptyAccessEntries([emptyRow, chatRow, mcpRow])).toEqual([chatRow, mcpRow]);
  });

  it('treats a row with only an MCP rule as non-empty', () => {
    expect(stripEmptyAccessEntries([mcpRow])).toEqual([mcpRow]);
  });

  it('counts rows where every surface is inherited', () => {
    expect(countEmptyAccessEntries([emptyRow, chatRow, mcpRow])).toBe(1);
    expect(countEmptyAccessEntries([])).toBe(0);
  });
});

function policy(overrides: Partial<ToolAccessPolicy> = {}): ToolAccessPolicy {
  return {
    tool_id: 'tool-1',
    default_chat_access: 'deny',
    default_workspace_access: 'deny',
    users: [],
    groups: [],
    ...overrides,
  };
}

describe('normalizePolicyForCapability', () => {
  it('defaults MCP to deny and entry MCP access to null when missing', () => {
    const normalized = normalizePolicyForCapability(
      policy({ users: [entry({ principal_id: 'user-1', chat_access: 'read' })] }),
      { supportsWrite: true },
    );

    expect(normalized.default_mcp_access).toBe('deny');
    expect(normalized.users[0].mcp_access).toBeNull();
  });

  it('keeps read_write defaults and entries when writes are supported', () => {
    const normalized = normalizePolicyForCapability(
      policy({
        default_chat_access: 'read_write',
        users: [entry({ principal_id: 'user-1', workspace_access: 'read_write' })],
      }),
      { supportsWrite: true },
    );

    expect(normalized.default_chat_access).toBe('read_write');
    expect(normalized.users[0].workspace_access).toBe('read_write');
  });

  it('clamps read_write to read on defaults and entries when writes are unsupported', () => {
    const normalized = normalizePolicyForCapability(
      policy({
        default_chat_access: 'read_write',
        default_workspace_access: 'read_write',
        default_mcp_access: 'read_write',
        users: [
          entry({ principal_id: 'user-1', chat_access: 'read_write', mcp_access: 'read_write' }),
        ],
        groups: [entry({ principal_id: 'group-1', workspace_access: 'read_write' })],
      }),
      { supportsWrite: false },
    );

    expect(normalized.default_chat_access).toBe('read');
    expect(normalized.default_workspace_access).toBe('read');
    expect(normalized.default_mcp_access).toBe('read');
    expect(normalized.users[0]).toMatchObject({ chat_access: 'read', mcp_access: 'read' });
    expect(normalized.groups[0].workspace_access).toBe('read');
  });
});

describe('document index adapters', () => {
  const indexPolicy: IndexAccessPolicy = {
    index_id: 'idx-uuid-1',
    index_name: 'handbook',
    default_chat_access: 'read',
    default_workspace_access: 'deny',
    default_mcp_access: 'deny',
    users: [entry({ principal_id: 'user-1', chat_access: 'deny', mcp_access: 'read' })],
    groups: [entry({ principal_id: 'group-1', workspace_access: 'read' })],
  };

  it('stores the index name as the tool id in the draft policy', () => {
    const draft = indexPolicyToToolAccessPolicy(indexPolicy);

    expect(draft.tool_id).toBe('handbook');
    expect(draft.default_chat_access).toBe('read');
    expect(draft.default_workspace_access).toBe('deny');
    expect(draft.default_mcp_access).toBe('deny');
    expect(draft.users).toEqual(indexPolicy.users);
    expect(draft.groups).toEqual(indexPolicy.groups);
  });

  it('round-trips a server policy back to the same index update body', () => {
    const update = toolAccessPolicyToIndexUpdate(indexPolicyToToolAccessPolicy(indexPolicy));

    expect(update).toEqual({
      default_chat_access: 'read',
      default_workspace_access: 'deny',
      default_mcp_access: 'deny',
      users: [
        { principal_id: 'user-1', chat_access: 'deny', workspace_access: null, mcp_access: 'read' },
      ],
      groups: [
        { principal_id: 'group-1', chat_access: null, workspace_access: 'read', mcp_access: null },
      ],
    });
  });

  it('strips empty rows and clamps read_write when building an index update', () => {
    const update = toolAccessPolicyToIndexUpdate(
      policy({
        default_chat_access: 'read_write',
        users: [
          entry({ principal_id: 'user-empty' }),
          entry({ principal_id: 'user-write', workspace_access: 'read_write' }),
        ],
      }),
    );

    expect(update.default_chat_access).toBe('read');
    expect(update.default_mcp_access).toBe('deny');
    expect(update.users).toEqual([
      { principal_id: 'user-write', chat_access: null, workspace_access: 'read', mcp_access: null },
    ]);
  });
});

describe('clampIndexPreviewDraft', () => {
  it('clamps read_write defaults and entries to read for document indexes', () => {
    const clamped = clampIndexPreviewDraft({
      default_chat_access: 'read_write',
      default_workspace_access: 'deny',
      default_mcp_access: 'read_write',
      users: [entry({ principal_id: 'user-1', chat_access: 'read_write' })],
      groups: [entry({ principal_id: 'group-1', mcp_access: 'read' })],
    });

    expect(clamped.default_chat_access).toBe('read');
    expect(clamped.default_mcp_access).toBe('read');
    expect(clamped.users[0].chat_access).toBe('read');
    expect(clamped.groups[0].mcp_access).toBe('read');
  });
});

describe('access summary helpers', () => {
  it('formats the list pill for each summary mode', () => {
    expect(formatAccessSummaryPill('admins_only')).toBe('Access: Admins only');
    expect(formatAccessSummaryPill('everyone')).toBe('Access: Everyone');
    expect(formatAccessSummaryPill('custom')).toBe('Access: Custom');
  });

  it('returns null when no summary is supplied', () => {
    expect(formatAccessSummaryPill(null)).toBeNull();
    expect(formatAccessSummaryPill(undefined)).toBeNull();
  });

  it('summarizes an all-deny draft without rules as admins only', () => {
    expect(summarizeDraftAccessPolicy(policy())).toBe('admins_only');
  });

  it('summarizes granting defaults without rules as everyone', () => {
    expect(
      summarizeDraftAccessPolicy(
        policy({
          default_chat_access: 'read',
          default_workspace_access: 'read',
          default_mcp_access: 'read',
        }),
      ),
    ).toBe('everyone');
  });

  it('summarizes any explicit rule, including a deny-only row, as custom', () => {
    expect(
      summarizeDraftAccessPolicy(
        policy({ users: [entry({ principal_id: 'user-1', mcp_access: 'deny' })] }),
      ),
    ).toBe('custom');
  });

  it('ignores empty rows when deciding whether rules exist', () => {
    expect(
      summarizeDraftAccessPolicy(policy({ users: [entry({ principal_id: 'user-empty' })] })),
    ).toBe('admins_only');
  });

  it('summarizes mixed defaults without rules as custom', () => {
    expect(summarizeDraftAccessPolicy(policy({ default_chat_access: 'read' }))).toBe('custom');
  });
});
