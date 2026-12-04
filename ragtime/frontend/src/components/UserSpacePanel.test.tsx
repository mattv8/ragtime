import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { forwardRef } from 'react';
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import type { UserDirectoryEntry } from '@/types';
import type { UserSpaceWorkspaceShareLinkStatus } from '@/types';

vi.mock('@xterm/xterm', () => ({
  Terminal: class {
    loadAddon() {}
    open() {}
    dispose() {}
    onData() {
      return { dispose() {} };
    }
    onResize() {
      return { dispose() {} };
    }
    write() {}
    writeln() {}
    clear() {}
    resize() {}
    focus() {}
  },
}));
vi.mock('@xterm/addon-fit', () => ({
  FitAddon: class {
    fit() {}
  },
}));
vi.mock('@uiw/react-codemirror', () => ({
  default: ({
    value,
    onChange,
    readOnly,
  }: {
    value: string;
    onChange: (value: string) => void;
    readOnly?: boolean;
  }) => (
    <textarea
      data-testid="code-editor"
      value={value}
      readOnly={readOnly}
      onChange={(event) => onChange(event.target.value)}
    />
  ),
}));

const {
  previewApiMock,
  panelToastMock,
  availableModelsMock,
  diffHoverTimersMock,
  workspaceChatSearchMock,
  workspaceScmActivityMock,
  shareLinkModalPropsMock,
  agentAccessModalPropsMock,
} = vi.hoisted(() => ({
  previewApiMock: {
    listUserSpaceWorkspaces: vi.fn(),
    getUserSpaceWorkspace: vi.fn(),
    getWorkspacesConversationStateSummaryLite: vi.fn(),
    getUserSpaceWorkspaceTabState: vi.fn(),
    listUserSpaceFiles: vi.fn(),
    getUserSpaceFile: vi.fn(),
    getUserSpaceChangedFileState: vi.fn(),
    getUserSpaceSnapshotTimeline: vi.fn(),
    listUserSpaceSqliteHistory: vi.fn(),
    subscribeUserSpaceSqliteHistoryEvents: vi.fn(),
    getUserSpaceWorkspaceCollabPresence: vi.fn(),
    listUserSpaceSqliteDatabases: vi.fn(),
    listUserSpaceAvailableTools: vi.fn(),
    listUserSpaceToolGroups: vi.fn(),
    listWorkspaceMounts: vi.fn(),
    getUserSpaceCollabWebSocketUrl: vi.fn(),
    authorizeUserSpaceBrowserSurfaces: vi.fn(),
    launchUserSpacePreview: vi.fn(),
    subscribeWorkspaceEvents: vi.fn(),
    refreshUserSpaceBridgeCredentials: vi.fn(),
    listUsersDirectory: vi.fn(),
    getLdapConfig: vi.fn(),
    discoverLdapWithStoredCredentials: vi.fn(),
    listUserSpaceWorkspaceShareLinks: vi.fn(),
    listUserSpaceWorkspaceAgentGrants: vi.fn(),
    upsertUserSpaceWorkspaceAgentGrant: vi.fn(),
    revokeUserSpaceWorkspaceAgentGrant: vi.fn(),
    createUserSpaceWorkspaceShareLink: vi.fn(),
    deleteUserSpaceWorkspaceShareLink: vi.fn(),
    getUserSpaceWorkspacePreviewEntryUrl: vi.fn(),
    subscribeUserSpaceWorkspaceShareLinkAnalytics: vi.fn(),
  },
  panelToastMock: [[], { error: vi.fn(), success: vi.fn(), info: vi.fn() }],
  availableModelsMock: {
    refresh: vi.fn(),
    awaitReady: vi.fn().mockResolvedValue(undefined),
  },
  diffHoverTimersMock: {
    registerHoverTarget: vi.fn(),
    clearHoverTarget: vi.fn(),
    dismiss: vi.fn(),
  },
  workspaceChatSearchMock: {
    query: '',
    setQuery: vi.fn(),
    results: [],
    activeIndex: -1,
    setActiveIndex: vi.fn(),
    clear: vi.fn(),
  },
  workspaceScmActivityMock: { hasActivity: false, syncState: null },
  shareLinkModalPropsMock: vi.fn(),
  agentAccessModalPropsMock: vi.fn(),
}));

let latestSqliteInspectorModalProps: unknown = null;
let sqliteInspectorModalRender: (props: unknown) => unknown = () => null;
let latestSnapshotRestorePanelProps: unknown = null;
const webSocketInstances: Array<{
  readyState: number;
  send: ReturnType<typeof vi.fn>;
  close: ReturnType<typeof vi.fn>;
  onopen: (() => void) | null;
  onmessage: ((event: MessageEvent) => void) | null;
}> = [];

vi.mock('@/api', () => ({ api: previewApiMock, ApiError: class ApiError extends Error {} }));
vi.mock('@/contexts/AvailableModelsContext', () => ({
  useAvailableModels: () => availableModelsMock,
}));
vi.mock('@/utils/codemirrorLanguage', () => ({
  useCodeMirrorLanguageExtension: () => null,
}));
vi.mock('@/utils/useUserSpaceToolHealthEvents', () => ({
  useUserSpaceToolHealthEvents: () => undefined,
}));
vi.mock('@/utils/useDiffHoverTimers', () => ({
  useDiffHoverTimers: () => diffHoverTimersMock,
}));
vi.mock('@/utils/useWorkspaceChatSearch', () => ({
  useWorkspaceChatSearch: () => workspaceChatSearchMock,
}));
vi.mock('./ChatPanel', () => ({
  ChatPanel: () => <div data-testid="chat-panel" />,
}));
vi.mock('./ConstrainedPathBrowser', () => ({
  ConstrainedPathBrowser: () => <div data-testid="path-browser" />,
}));
vi.mock('./shared/FileDiffOverlay', () => ({
  FileDiffOverlay: () => null,
}));
vi.mock('./shared/Toast', () => ({
  useToast: () => panelToastMock,
  ToastContainer: () => null,
}));
vi.mock('./shared/UserSpaceEnvVarsModal', () => ({
  UserSpaceEnvVarsModal: () => null,
}));
vi.mock('./shared/WorkspaceSqliteInspectorModal', () => ({
  WorkspaceSqliteInspectorModal: (props: unknown) => {
    latestSqliteInspectorModalProps = props;
    return sqliteInspectorModalRender(props);
  },
}));
vi.mock('./shared/DatabaseHistoryPanel', () => ({
  DatabaseHistoryPanel: ({
    snapshotId,
    captureWindow,
    contextLabel,
    iconOnly,
    triggerLabel,
    triggerDisabled,
    onSnapshotNavigate,
  }: {
    snapshotId?: string;
    captureWindow?: { start: string; end?: string };
    contextLabel?: string;
    iconOnly?: boolean;
    triggerLabel?: string;
    triggerDisabled?: boolean;
    onSnapshotNavigate?: (snapshotId: string) => void;
  }) => (
    <button
      type="button"
      aria-label={triggerLabel}
      data-history-trigger="true"
      data-history-snapshot-id={snapshotId}
      data-history-window-start={captureWindow?.start}
      data-history-window-end={captureWindow?.end}
      data-history-context-label={contextLabel}
      data-history-icon-only={iconOnly ? 'true' : 'false'}
      disabled={triggerDisabled}
      onClick={() => snapshotId && onSnapshotNavigate?.(snapshotId)}
    />
  ),
}));
vi.mock('./shared/SnapshotRestorePanel', () => ({
  SnapshotRestorePanel: (props: unknown) => {
    latestSnapshotRestorePanelProps = props;
    return <div data-testid="snapshot-restore-panel" />;
  },
}));
vi.mock('./shared/WorkspaceObjectStorageExplorer', () => ({
  WorkspaceObjectStorageExplorer: () => null,
}));
vi.mock('./shared/AgentAccessSection', () => ({
  AgentAccessSection: ({ workspaceId }: { workspaceId: string }) => (
    <div data-testid="agent-access-section">agent:{workspaceId}</div>
  ),
}));
vi.mock('./shared/ExternalApiAccessSection', () => ({
  ExternalApiAccessSection: ({
    workspaceId,
    previewOrigin,
  }: {
    workspaceId: string;
    previewOrigin: string | null;
  }) => (
    <div data-testid="external-api-access-section">
      api:{workspaceId}:{previewOrigin ?? ''}
    </div>
  ),
}));
vi.mock('./shared/ConnectYourAgentPanel', () => ({
  ConnectYourAgentPanel: ({
    workspaceId,
    canManage,
    selectionRequest,
  }: {
    workspaceId: string;
    canManage: boolean;
    selectionRequest?: { clientId: string };
  }) => (
    <div
      data-testid="connect-your-agent"
      data-workspace-id={workspaceId}
      data-can-manage={canManage}
      data-selection-client={selectionRequest?.clientId ?? ''}
    />
  ),
}));
vi.mock('./shared/AccountCodingAgentConnectModal', () => ({
  AccountCodingAgentConnectModal: ({
    isOpen,
    onClose,
  }: {
    isOpen: boolean;
    onClose: () => void;
  }) =>
    isOpen ? (
      <div
        role="dialog"
        aria-label="Connect your account agent"
        onKeyDown={(event) => {
          if (event.key === 'Escape') onClose();
        }}
      >
        <button type="button">Close</button>
      </div>
    ) : null,
}));
vi.mock('./shared/ShareLinkModal', () => ({
  ShareLinkModal: (props: {
    isOpen: boolean;
    loadingShareStatus: boolean;
    shareLinks: Array<{ id: string; label: string | null }>;
    apiAccessSection?: React.ReactNode;
    onCreateShareLink?: () => void;
    onOpenFullPreview?: () => void;
    onSaveShareAccess?: () => void;
    onDeleteSelectedShareLink: (shareId: string) => void;
  }) => {
    const {
      isOpen,
      loadingShareStatus,
      shareLinks,
      apiAccessSection,
      onCreateShareLink,
      onOpenFullPreview,
      onSaveShareAccess,
      onDeleteSelectedShareLink,
    } = props;
    shareLinkModalPropsMock(props);
    return isOpen ? (
      <div data-testid="share-link-modal">
        {shareLinks.map((link) => (
          <div key={link.id}>{link.label}</div>
        ))}
        <div data-testid="share-link-modal-api-access">{apiAccessSection}</div>
        <button type="button" onClick={() => onCreateShareLink?.()}>
          New Link
        </button>
        <button type="button" onClick={() => onOpenFullPreview?.()} disabled={loadingShareStatus}>
          Open Preview
        </button>
        <button type="button" onClick={() => onSaveShareAccess?.()} disabled={loadingShareStatus}>
          Save Access
        </button>
        <button
          type="button"
          onClick={() => {
            if (shareLinks[0]) {
              onDeleteSelectedShareLink(shareLinks[0].id);
            }
          }}
        >
          Delete first share
        </button>
      </div>
    ) : null;
  },
}));
vi.mock('./WorkspaceScmWizard', () => ({
  useWorkspaceScmWizardActivity: () => workspaceScmActivityMock,
  WorkspaceScmWizard: ({
    workspace,
    onAskAgent,
  }: {
    workspace?: { sqlite_persistence_mode?: string };
    onAskAgent?: () => void;
  }) => (
    <div data-testid="workspace-scm-mode" data-has-agent-action={String(Boolean(onAskAgent))}>
      {workspace?.sqlite_persistence_mode ?? 'missing'}
    </div>
  ),
}));
vi.mock('./shared/AdminWorkspaceModal', () => ({
  default: ({
    onSelectWorkspace,
    onWorkspaceDeleted,
  }: {
    onSelectWorkspace: (workspace: typeof WORKSPACE) => void;
    onWorkspaceDeleted: (id: string) => void;
  }) => (
    <div>
      <button onClick={() => onSelectWorkspace(WORKSPACE)}>Select admin workspace</button>
      <button onClick={() => onWorkspaceDeleted(WORKSPACE.id)}>Delete admin workspace</button>
    </div>
  ),
}));
vi.mock('./shared/AgentAccessButton', () => ({
  AgentAccessButton: forwardRef<HTMLButtonElement, { onClick: () => void; title: string }>(
    ({ onClick, title }, ref) => (
      <button ref={ref} type="button" title={title} aria-label={title} onClick={onClick}>
        Agent Access
      </button>
    ),
  ),
}));
vi.mock('./shared/AgentAccessModal', () => ({
  AgentAccessModal: ({
    isOpen,
    agentCollaborationSection,
    connectAgentSection,
    openRequest,
    onClose,
  }: {
    isOpen: boolean;
    agentCollaborationSection?: React.ReactNode;
    connectAgentSection?: React.ReactNode;
    openRequest?: { requestId: number; tabId: string } | null;
    onClose: () => void;
  }) => {
    agentAccessModalPropsMock({ isOpen, openRequest, onClose });
    return isOpen ? (
      <div data-testid="agent-access-modal" data-open-request={openRequest?.tabId ?? ''}>
        <div data-testid="agent-access-modal-collaboration">{agentCollaborationSection}</div>
        <div data-testid="agent-access-modal-connect-agent">{connectAgentSection}</div>
        <button type="button" onClick={onClose}>
          Close agent modal
        </button>
      </div>
    ) : null;
  },
}));
vi.mock('./shared/MemberManagementButton', () => ({ MemberManagementButton: () => null }));
vi.mock('./shared/MemberManagementModal', () => ({ MemberManagementModal: () => null }));
vi.mock('./shared/MiniLoadingSpinner', () => ({
  MiniLoadingSpinner: ({ title }: { title?: string }) => <span>{title ?? 'loading'}</span>,
}));
vi.mock('./shared/ToolSelectorDropdown', () => ({
  ToolSelectorDropdown: () => <div data-testid="tool-selector" />,
}));
vi.mock('./Popover', () => ({
  Popover: ({ children }: { children: React.ReactNode }) => <>{children}</>,
  DisabledPopover: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));
vi.mock('./UserSpaceStatusOverlay', () => ({
  UserSpaceStatusOverlay: ({
    items,
    extraClassName = '',
  }: {
    items: Array<{ id: string; content: React.ReactNode }>;
    extraClassName?: string;
  }) => (
    <div
      className={`userspace-status-overlay${extraClassName ? ` ${extraClassName}` : ''}`}
      role="status"
    >
      {items.map((item) => (
        <div key={item.id}>{item.content}</div>
      ))}
    </div>
  ),
}));
vi.mock('./UserSpaceArtifactPreview', () => ({
  UserSpaceArtifactPreview: ({
    runtimePreviewUrl,
    runtimeAuthorizationPending,
  }: {
    runtimePreviewUrl?: string;
    runtimeAuthorizationPending?: boolean;
  }) => (
    <div
      data-testid="preview-frame"
      data-preview-url={runtimePreviewUrl ?? ''}
      data-preview-pending={runtimeAuthorizationPending ? 'true' : 'false'}
    />
  ),
}));

import {
  UserSpacePanel,
  getWorkspaceToolReadOnlyDescription,
  getWorkspaceToolStatusBadgeForState,
  resolveAbsolutePaneFraction,
} from './UserSpacePanel';

const CURRENT_USER = {
  id: 'user-1',
  username: 'ada',
  display_name: 'Ada',
  email: 'ada@example.com',
  role: 'admin',
  auth_provider: 'local',
} as const;

const WORKSPACE = {
  id: 'ws-1',
  name: 'Workspace One',
  sqlite_persistence_mode: 'exclude',
  owner_user_id: 'user-1',
  selected_tool_ids: [],
  selected_tool_group_ids: [],
  conversation_ids: [],
  members: [],
  created_at: '2026-07-14T00:00:00Z',
  updated_at: '2026-07-14T00:00:00Z',
} as const;

const STARTING_RUNTIME_STATUS = {
  workspace_id: 'ws-1',
  session_state: 'running',
  devserver_running: false,
  devserver_port: 4173,
  last_error: null,
  live_data_warning: null,
  bridge_status: {
    state: 'healthy',
    bridge_url: 'https://bridge.example',
    token_session_id: 'session-1',
    current_session_id: 'session-1',
    issued_at: '2099-08-05T18:00:00Z',
    expires_at: '2099-08-05T19:00:00Z',
    last_success_at: '2099-08-05T18:30:00Z',
    detail: null,
  },
} as const;

const DEFAULT_CHAT_STATE = {
  conversation_id: null,
  has_live: false,
  has_interrupted: false,
};

const SHARE_LINKS_RESPONSE = {
  owner_username: 'ada',
  links: [
    {
      id: 'share-1',
      workspace_id: 'ws-1',
      has_share_link: true,
      owner_username: 'ada',
      label: 'Share one',
      share_slug: 'share-one',
      share_token: 'token-1',
      share_url: 'https://example.test/share-one',
      anonymous_share_url: 'https://example.test/a/share-one',
      subdomain_share_url: null,
      subdomain_share_enabled: false,
      subdomain_share_disabled_reason: null,
      created_at: '2026-07-14T00:00:00Z',
      public_hit_count: 0,
      last_public_hit_at: null,
      share_access_mode: 'token',
      selected_user_ids: [],
      selected_ldap_groups: [],
      has_password: false,
      active_share_style: 'anonymous',
    },
    {
      id: 'share-2',
      workspace_id: 'ws-1',
      has_share_link: true,
      owner_username: 'ada',
      label: 'Share two',
      share_slug: 'share-two',
      share_token: 'token-2',
      share_url: 'https://example.test/share-two',
      anonymous_share_url: 'https://example.test/a/share-two',
      subdomain_share_url: null,
      subdomain_share_enabled: false,
      subdomain_share_disabled_reason: null,
      created_at: '2026-07-14T00:00:00Z',
      public_hit_count: 0,
      last_public_hit_at: null,
      share_access_mode: 'token',
      selected_user_ids: [],
      selected_ldap_groups: [],
      has_password: false,
      active_share_style: 'anonymous',
    },
  ],
} as const;

const SQLITE_LIST_RESPONSE = {
  workspace_id: 'ws-1',
  databases: [
    {
      name: 'app.sqlite3',
      relative_path: '.ragtime/db/app.sqlite3',
      size_bytes: 1024,
      table_count: 0,
      last_modified_ms: 1_786_032_000_000,
      owner_workspace_id: 'ws-1',
      owner_workspace_name: 'Workspace One',
      ownership: 'owned',
      access_mode: 'read_write',
      persistence_mode: 'exclude',
      initialized: true,
    },
  ],
  total_bytes: 1024,
  default_database_name: 'app.sqlite3',
  persistence_mode: 'exclude',
} as const;

const EDITOR_USER = {
  ...CURRENT_USER,
  id: 'editor-1',
  username: 'editor',
  display_name: 'Editor',
  role: 'user',
} as const;

const VIEWER_USER = {
  ...CURRENT_USER,
  id: 'viewer-1',
  username: 'viewer',
  display_name: 'Viewer',
  role: 'user',
} as const;

function isoAtOffsetFromNow(offsetMs: number): string {
  return new Date(Date.now() + offsetMs).toISOString();
}

function setLayoutCookie(rightPaneCollapsed: boolean): void {
  document.cookie = `userspace_layout_${encodeURIComponent(CURRENT_USER.id)}=${encodeURIComponent(
    JSON.stringify({
      sidebarWidth: 180,
      sidebarCollapsed: false,
      leftPaneFraction: 0.5,
      rightPaneCollapsed,
      editorFraction: 0.6,
      editorChatCollapsedSide: null,
    }),
  )}; path=/`;
}

function buildWorkspaceForMember(
  userId: string,
  role: 'editor' | 'viewer',
  overrides: Partial<typeof WORKSPACE> = {},
) {
  return {
    ...WORKSPACE,
    owner_user_id: 'owner-1',
    members: [{ user_id: userId, role }],
    ...overrides,
  };
}

function createDeferredPromise<T>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

async function flushAsyncWork(): Promise<void> {
  await Promise.resolve();
  await Promise.resolve();
}

async function renderPanelWithRuntimeOverlay(rightPaneCollapsed: boolean) {
  setLayoutCookie(rightPaneCollapsed);

  render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);

  await waitFor(() => {
    expect(screen.getByText('Starting runtime...')).toBeTruthy();
  });

  const status = screen.getByRole('status');
  return status;
}

beforeAll(() => {
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      disconnect() {}
      unobserve() {}
    },
  );
  vi.stubGlobal(
    'WebSocket',
    class {
      static OPEN = 1;
      readyState = 1;
      send = vi.fn();
      close = vi.fn();
      onopen: (() => void) | null = null;
      onmessage: ((event: MessageEvent) => void) | null = null;
      constructor() {
        webSocketInstances.push(this);
      }
      addEventListener() {}
      removeEventListener() {}
    },
  );
  vi.stubGlobal('localStorage', {
    getItem: vi.fn(() => null),
    setItem: vi.fn(),
    removeItem: vi.fn(),
  });
  Object.defineProperty(window, 'matchMedia', {
    writable: true,
    value: vi.fn().mockReturnValue({
      matches: false,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }),
  });
});

beforeEach(() => {
  webSocketInstances.length = 0;
  document.cookie = 'userspace_layout_user-1=; path=/; max-age=0';
  previewApiMock.listUserSpaceWorkspaces.mockResolvedValue({ items: [{ ...WORKSPACE }], total: 1 });
  previewApiMock.getUserSpaceWorkspace.mockResolvedValue({ ...WORKSPACE });
  previewApiMock.getWorkspacesConversationStateSummaryLite.mockResolvedValue([]);
  previewApiMock.getUserSpaceWorkspaceTabState.mockResolvedValue({
    workspace_id: WORKSPACE.id,
    runtime_status: { ...STARTING_RUNTIME_STATUS },
    chat_state: { ...DEFAULT_CHAT_STATE },
  });
  previewApiMock.listUserSpaceFiles.mockResolvedValue([
    { path: 'dashboard/main.ts', updated_at: '2026-07-14T00:00:00Z', artifact_type: 'code' },
  ]);
  previewApiMock.getUserSpaceFile.mockResolvedValue({
    path: 'dashboard/main.ts',
    content: 'export const ready = true;\n',
    updated_at: '2026-07-14T00:00:00Z',
    artifact_type: 'code',
  });
  previewApiMock.getUserSpaceChangedFileState.mockResolvedValue({
    changed_paths: [],
    acknowledged_paths: [],
  });
  previewApiMock.getUserSpaceSnapshotTimeline.mockResolvedValue({
    snapshots: [],
    branches: [],
    current_snapshot_id: null,
    current_branch_id: null,
  });
  previewApiMock.listUserSpaceSqliteHistory.mockResolvedValue({
    workspace_id: WORKSPACE.id,
    backups: [],
    can_manage: true,
  });
  previewApiMock.subscribeUserSpaceSqliteHistoryEvents.mockReturnValue({
    close: vi.fn(),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
    onmessage: null,
  });
  previewApiMock.getUserSpaceWorkspaceCollabPresence.mockResolvedValue({
    version: 0,
    users: [],
    read_only: false,
  });
  previewApiMock.listUserSpaceSqliteDatabases.mockResolvedValue({
    ...SQLITE_LIST_RESPONSE,
    databases: SQLITE_LIST_RESPONSE.databases.map((database) => ({ ...database })),
  });
  previewApiMock.listUserSpaceAvailableTools.mockResolvedValue([]);
  previewApiMock.listUserSpaceToolGroups.mockResolvedValue([]);
  previewApiMock.listWorkspaceMounts.mockResolvedValue([]);
  previewApiMock.getUserSpaceCollabWebSocketUrl.mockReturnValue('ws://example.test/collab');
  previewApiMock.authorizeUserSpaceBrowserSurfaces.mockResolvedValue({
    authorizations: [
      {
        surface: 'collab',
        expires_at: '2026-07-15T00:00:00Z',
      },
      {
        surface: 'runtime_pty',
        expires_at: '2026-07-15T00:00:00Z',
      },
    ],
  });
  previewApiMock.launchUserSpacePreview.mockResolvedValue({
    workspace_id: WORKSPACE.id,
    preview_url: 'http://preview.test/session',
    preview_origin: 'http://preview.test',
    expires_at: '2026-07-15T00:00:00Z',
    preview_warning: null,
  });
  previewApiMock.subscribeWorkspaceEvents.mockReturnValue({
    close: vi.fn(),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
    onmessage: null,
    onerror: null,
  });
  previewApiMock.refreshUserSpaceBridgeCredentials.mockResolvedValue({
    ...STARTING_RUNTIME_STATUS.bridge_status,
  });
  previewApiMock.listUsersDirectory.mockResolvedValue([]);
  previewApiMock.getLdapConfig.mockResolvedValue({ discovered_groups: [] });
  previewApiMock.discoverLdapWithStoredCredentials.mockResolvedValue({
    success: true,
    groups: [],
  });
  previewApiMock.createUserSpaceWorkspaceShareLink.mockResolvedValue({
    id: 'share-created',
    workspace_id: WORKSPACE.id,
    owner_username: SHARE_LINKS_RESPONSE.owner_username,
    label: null,
    share_slug: 'share-created',
    share_token: 'token-created',
    share_url: 'https://example.test/share-created',
    anonymous_share_url: 'https://example.test/a/share-created',
    subdomain_share_url: null,
    subdomain_share_enabled: false,
    subdomain_share_disabled_reason: null,
  });
  previewApiMock.listUserSpaceWorkspaceShareLinks.mockResolvedValue({
    owner_username: SHARE_LINKS_RESPONSE.owner_username,
    links: SHARE_LINKS_RESPONSE.links.map((link) => ({ ...link })),
  });
  previewApiMock.listUserSpaceWorkspaceAgentGrants.mockResolvedValue([]);
  previewApiMock.getUserSpaceWorkspacePreviewEntryUrl.mockImplementation(
    (workspaceId: string, options?: { path?: string; autoStart?: boolean }) => {
      const params = new URLSearchParams();
      params.set('path', options?.path ?? '/');
      if (options?.autoStart) {
        params.set('auto_start', 'true');
      }
      return `/indexes/userspace/runtime/workspaces/${encodeURIComponent(workspaceId)}/preview-entry?${params.toString()}`;
    },
  );
  previewApiMock.deleteUserSpaceWorkspaceShareLink.mockResolvedValue(undefined);
  previewApiMock.subscribeUserSpaceWorkspaceShareLinkAnalytics.mockReturnValue({
    close: vi.fn(),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  });
});

afterEach(() => {
  document.cookie = 'agent_onboarding_dismissed=; max-age=0; path=/';
  cleanup();
  vi.useRealTimers();
  vi.clearAllMocks();
  shareLinkModalPropsMock.mockClear();
  agentAccessModalPropsMock.mockClear();
  latestSqliteInspectorModalProps = null;
  sqliteInspectorModalRender = () => null;
  latestSnapshotRestorePanelProps = null;
});

describe('UserSpacePanel workspace tool descriptions', () => {
  it('builds the authenticated preview-entry URL with encoded workspace and auto-start query', async () => {
    const { api: realApi } = await import('@/api/client');

    expect(
      realApi.getUserSpaceWorkspacePreviewEntryUrl('ws /1?#', {
        path: '/',
        autoStart: true,
      }),
    ).toBe(
      '/indexes/userspace/runtime/workspaces/ws%20%2F1%3F%23/preview-entry?path=%2F&auto_start=true',
    );
  });

  it('maps absolute collapse requests to the requested pane side', () => {
    expect(resolveAbsolutePaneFraction(0, 'after')).toBe(1);
    expect(resolveAbsolutePaneFraction(0, 'before')).toBe(0);
    expect(resolveAbsolutePaneFraction(55, 'before')).toBe(0.55);
    expect(resolveAbsolutePaneFraction(120, 'after')).toBe(0.9);
  });

  it('gives admins an inline Settings > Tools link for read-only tools', async () => {
    const user = userEvent.setup();
    const onNavigateToTools = vi.fn();

    render(
      <div>{getWorkspaceToolReadOnlyDescription(true, 'tool-read-only', onNavigateToTools)}</div>,
    );

    await user.click(screen.getByRole('link', { name: 'Settings > Tools' }));

    expect(onNavigateToTools).toHaveBeenCalledWith('tool:tool-read-only');
  });

  it('does not expose a settings link to non-admins', () => {
    render(<div>{getWorkspaceToolReadOnlyDescription(false, 'tool-read-only')}</div>);

    expect(screen.queryByRole('link', { name: 'Settings > Tools' })).toBeNull();
    expect(screen.getByText(/Ask an admin to enable/)).toBeTruthy();
  });

  it('explains that only workspace owners may manage workspace write access for a globally read-only tool', () => {
    render(
      <div>{getWorkspaceToolReadOnlyDescription(false, 'tool-read-only', undefined, true)}</div>,
    );

    expect(screen.queryByRole('link', { name: 'Settings > Tools' })).toBeNull();
    expect(
      screen.getByText(/This workspace only has Read access to this tool via its access policy/i),
    ).toBeTruthy();
  });

  it('does not render a badge for globally read-only tools', () => {
    expect(getWorkspaceToolStatusBadgeForState('ineligible')).toBeNull();
  });

  it('labels selected workspace tool access explicitly', () => {
    expect(getWorkspaceToolStatusBadgeForState('enabled')).toMatchObject({
      label: 'WORKSPACE WRITE',
      tone: 'warning',
      title: 'Workspace write enabled for this workspace',
    });
    expect(getWorkspaceToolStatusBadgeForState('eligible')).toMatchObject({
      label: 'WORKSPACE READ',
      tone: 'read',
      title: 'Selected for this workspace with read access.',
    });
  });

  it('renders the runtime overlay exactly once inside the preview section when expanded', async () => {
    await renderPanelWithRuntimeOverlay(false);

    const overlays = document.querySelectorAll('.userspace-status-overlay');
    expect(overlays).toHaveLength(1);

    const previewSection = document.querySelector('.userspace-preview-section');
    expect(previewSection).not.toBeNull();
    expect(previewSection?.querySelector('.userspace-status-overlay')).toBe(overlays[0]);
    expect(document.querySelector('.userspace-status-overlay-root')).toBeNull();
  });

  it('moves the runtime overlay to the collapsed-pane root when the preview pane starts collapsed', async () => {
    await renderPanelWithRuntimeOverlay(true);

    const overlays = document.querySelectorAll('.userspace-status-overlay');
    expect(overlays).toHaveLength(1);

    const collapsedRoot = document.querySelector('.userspace-status-overlay-root');
    expect(collapsedRoot).toBe(overlays[0]);

    const previewSection = document.querySelector('.userspace-preview-section');
    expect(previewSection?.querySelector('.userspace-status-overlay')).toBeNull();
  });

  it('fills the editor when User Space generation is disabled', async () => {
    render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);

    await waitFor(() => {
      const editorSection = document.querySelector('.userspace-editor-section') as HTMLElement;
      expect(editorSection).not.toBeNull();
      expect(editorSection.style.flex).toBe('1 1 0%');
      expect(editorSection.style.display).not.toBe('none');
    });
  });

  it('ignores a saved editor-collapsed preference when User Space generation is disabled', async () => {
    document.cookie = `userspace_layout_${encodeURIComponent(CURRENT_USER.id)}=${encodeURIComponent(
      JSON.stringify({
        sidebarWidth: 180,
        sidebarCollapsed: false,
        leftPaneFraction: 0.5,
        rightPaneCollapsed: false,
        editorFraction: 0.6,
        editorChatCollapsedSide: 'before',
      }),
    )}; path=/`;

    render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);

    await waitFor(() => {
      const editorSection = document.querySelector('.userspace-editor-section') as HTMLElement;
      expect(editorSection).not.toBeNull();
      expect(editorSection.style.flex).toBe('1 1 0%');
      expect(editorSection.style.display).not.toBe('none');
    });
  });

  it('preserves saved editor sizing when User Space generation is enabled', async () => {
    document.cookie = `userspace_layout_${encodeURIComponent(CURRENT_USER.id)}=${encodeURIComponent(
      JSON.stringify({
        sidebarWidth: 180,
        sidebarCollapsed: false,
        leftPaneFraction: 0.5,
        rightPaneCollapsed: false,
        editorFraction: 0.4,
        editorChatCollapsedSide: null,
      }),
    )}; path=/`;

    render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} userspaceGenerationEnabled />);

    await waitFor(() => {
      const editorSection = document.querySelector('.userspace-editor-section') as HTMLElement;
      expect(editorSection).not.toBeNull();
      expect(editorSection.style.flex).toBe('0.4 1 0%');
    });
  });

  it('removes the deleted share locally without reloading the share list', async () => {
    await renderPanelWithRuntimeOverlay(false);

    const manageShareButton = document.querySelector('[title="Manage share link"]');
    expect(manageShareButton).not.toBeNull();

    (manageShareButton as HTMLButtonElement).click();

    await waitFor(() => {
      const modal = document.querySelector('[data-testid="share-link-modal"]');
      expect(modal?.textContent?.includes('Share one')).toBe(true);
      expect(modal?.textContent?.includes('Share two')).toBe(true);
    });

    const modal = document.querySelector('[data-testid="share-link-modal"]');
    expect(modal).not.toBeNull();

    const deleteFirstShareButton = Array.from(
      (modal as HTMLElement).querySelectorAll('button'),
    ).find((button) => button.textContent === 'Delete first share');
    expect(deleteFirstShareButton).not.toBeNull();

    (deleteFirstShareButton as HTMLButtonElement).click();

    await waitFor(() => {
      const currentModal = document.querySelector('[data-testid="share-link-modal"]');
      expect(currentModal?.textContent?.includes('Share one')).toBe(false);
    });

    expect(
      document
        .querySelector('[data-testid="share-link-modal"]')
        ?.textContent?.includes('Share two'),
    ).toBe(true);
    expect(previewApiMock.deleteUserSpaceWorkspaceShareLink).toHaveBeenCalledWith(
      'ws-1',
      'share-1',
    );
    expect(previewApiMock.listUserSpaceWorkspaceShareLinks).toHaveBeenCalledTimes(1);
  });

  it('opens the authenticated preview-entry from the toolbar without touching public shares', async () => {
    const previewOpenSpy = vi.spyOn(window, 'open').mockImplementation(() => null);
    const workspaceId = 'ws /1?#';
    const workspace = { ...WORKSPACE, id: workspaceId };
    previewApiMock.listUserSpaceWorkspaces.mockResolvedValue({ items: [workspace], total: 1 });
    previewApiMock.getUserSpaceWorkspace.mockResolvedValue(workspace);
    previewApiMock.getUserSpaceWorkspaceTabState.mockResolvedValue({
      workspace_id: workspaceId,
      runtime_status: { ...STARTING_RUNTIME_STATUS, workspace_id: workspaceId },
      chat_state: { ...DEFAULT_CHAT_STATE },
    });
    try {
      render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);

      await waitFor(() => {
        expect(document.querySelector('[title="Open authenticated preview"]')).not.toBeNull();
      });

      const openPreviewButton = document.querySelector('[title="Open authenticated preview"]');
      expect(openPreviewButton).not.toBeNull();

      fireEvent.click(openPreviewButton as HTMLButtonElement);

      expect(previewOpenSpy).toHaveBeenCalledWith(
        '/indexes/userspace/runtime/workspaces/ws%20%2F1%3F%23/preview-entry?path=%2F&auto_start=true',
        '_blank',
        'noopener,noreferrer',
      );
      expect(previewApiMock.getUserSpaceWorkspacePreviewEntryUrl).toHaveBeenCalledWith(
        workspaceId,
        {
          path: '/',
          autoStart: true,
        },
      );
      expect(previewApiMock.listUserSpaceWorkspaceShareLinks).not.toHaveBeenCalled();
      expect(previewApiMock.createUserSpaceWorkspaceShareLink).not.toHaveBeenCalled();
    } finally {
      previewOpenSpy.mockRestore();
    }
  });

  it('opens the selected public share preview without creating another link', async () => {
    const previewOpenSpy = vi.spyOn(window, 'open').mockImplementation(() => null);

    try {
      await renderPanelWithRuntimeOverlay(false);

      const manageShareButton = document.querySelector('[title="Manage share link"]');
      expect(manageShareButton).not.toBeNull();

      await act(async () => {
        (manageShareButton as HTMLButtonElement).click();
      });

      await waitFor(() => {
        expect(screen.getByRole('button', { name: 'Open Preview' })).toBeTruthy();
      });

      await act(async () => {
        screen.getByRole('button', { name: 'Open Preview' }).click();
      });

      expect(previewOpenSpy).toHaveBeenCalledWith(
        'https://example.test/a/share-one',
        '_blank',
        'noopener,noreferrer',
      );
      expect(previewApiMock.createUserSpaceWorkspaceShareLink).not.toHaveBeenCalled();
    } finally {
      previewOpenSpy.mockRestore();
    }
  });

  it('keeps manage-share disabled during share creation while authenticated preview stays enabled', async () => {
    const createShareDeferred = createDeferredPromise<{
      id: string;
      workspace_id: string;
      owner_username: string;
      label: string | null;
      share_slug: string;
      share_token: string;
      share_url: string;
      anonymous_share_url: string;
      subdomain_share_url: null;
      subdomain_share_enabled: false;
      subdomain_share_disabled_reason: null;
    }>();
    previewApiMock.createUserSpaceWorkspaceShareLink.mockImplementationOnce(
      () => createShareDeferred.promise,
    );

    await renderPanelWithRuntimeOverlay(false);

    const manageShareButton = document.querySelector('[title="Manage share link"]');
    const authenticatedPreviewButton = document.querySelector(
      '[title="Open authenticated preview"]',
    );
    expect(manageShareButton).not.toBeNull();
    expect(authenticatedPreviewButton).not.toBeNull();

    await act(async () => {
      (manageShareButton as HTMLButtonElement).click();
    });

    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'New Link' })).toBeTruthy();
    });

    await act(async () => {
      screen.getByRole('button', { name: 'New Link' }).click();
      await Promise.resolve();
    });

    expect(
      (document.querySelector('[title="Manage share link"]') as HTMLButtonElement).disabled,
    ).toBe(true);
    expect(
      (document.querySelector('[title="Open authenticated preview"]') as HTMLButtonElement)
        .disabled,
    ).toBe(false);

    createShareDeferred.resolve({
      id: 'share-created',
      workspace_id: WORKSPACE.id,
      owner_username: SHARE_LINKS_RESPONSE.owner_username,
      label: null,
      share_slug: 'share-created',
      share_token: 'token-created',
      share_url: 'https://example.test/share-created',
      anonymous_share_url: 'https://example.test/a/share-created',
      subdomain_share_url: null,
      subdomain_share_enabled: false,
      subdomain_share_disabled_reason: null,
    });
  });

  it('does not create a share link when saving access without a selected link', async () => {
    previewApiMock.listUserSpaceWorkspaceShareLinks.mockResolvedValueOnce({
      owner_username: SHARE_LINKS_RESPONSE.owner_username,
      links: [],
    });

    await renderPanelWithRuntimeOverlay(false);

    const manageShareButton = document.querySelector('[title="Manage share link"]');
    expect(manageShareButton).not.toBeNull();

    await act(async () => {
      (manageShareButton as HTMLButtonElement).click();
    });

    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Save Access' })).toBeTruthy();
    });

    await act(async () => {
      screen.getByRole('button', { name: 'Save Access' }).click();
    });

    await waitFor(() => {
      expect(screen.getByText('Create a share link first')).toBeTruthy();
    });
    expect(previewApiMock.createUserSpaceWorkspaceShareLink).not.toHaveBeenCalled();
  });

  it('mounts Coding Agent Setup through Agent Access for the active workspace', async () => {
    await renderPanelWithRuntimeOverlay(false);

    expect(screen.queryByTestId('connect-your-agent')).toBeNull();

    const manageAgentAccessButton = document.querySelector(
      '[title="Agent access and coding agent setup"]',
    );
    expect(manageAgentAccessButton).not.toBeNull();
    await act(async () => {
      (manageAgentAccessButton as HTMLButtonElement).click();
    });

    await waitFor(() => {
      expect(screen.getByTestId('connect-your-agent')).toBeTruthy();
    });
    expect(screen.getByTestId('connect-your-agent').dataset.workspaceId).toBe(WORKSPACE.id);
    expect(screen.getByTestId('connect-your-agent').dataset.canManage).toBe('true');
  });

  it('opens the requested client through the existing Agent Access grant-read path', async () => {
    await renderPanelWithRuntimeOverlay(false);

    await userEvent.click(screen.getByRole('button', { name: 'Set up Claude Code' }));

    await waitFor(() => {
      expect(previewApiMock.listUserSpaceWorkspaceAgentGrants).toHaveBeenCalledWith(WORKSPACE.id);
      expect(screen.getByTestId('agent-access-modal').dataset.openRequest).toBe(
        'coding-agent-setup',
      );
    });
    expect(screen.getByTestId('connect-your-agent').dataset.selectionClient).toBe('claude-code');
    expect(previewApiMock.upsertUserSpaceWorkspaceAgentGrant).not.toHaveBeenCalled();
    expect(previewApiMock.revokeUserSpaceWorkspaceAgentGrant).not.toHaveBeenCalled();
  });

  it('persists rail dismissal across generation policy changes', async () => {
    const { rerender } = render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);
    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Dismiss agent setup' })).toBeTruthy();
    });

    await userEvent.click(screen.getByRole('button', { name: 'Dismiss agent setup' }));
    expect(screen.queryByRole('button', { name: 'Dismiss agent setup' })).toBeNull();
    await waitFor(() => {
      expect(document.activeElement).toBe(
        screen.getByRole('button', { name: 'Agent access and coding agent setup' }),
      );
    });

    // Toggling generation on then back off must not restore the dismissed rail
    rerender(<UserSpacePanel currentUser={{ ...CURRENT_USER }} userspaceGenerationEnabled />);
    expect(screen.queryByRole('button', { name: 'Connect your agent to build' })).toBeNull();
    rerender(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);
    // Rail stays hidden — dismissal is session-cookie-backed and persists
    expect(screen.queryByRole('button', { name: 'Dismiss agent setup' })).toBeNull();
  });

  it('persists rail dismissal in a session cookie across re-renders', async () => {
    render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);
    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Dismiss agent setup' })).toBeTruthy();
    });

    await userEvent.click(screen.getByRole('button', { name: 'Dismiss agent setup' }));

    // Cookie must be written
    expect(document.cookie).toContain('agent_onboarding_dismissed=');

    // Deliberate mid-test cleanup+render to simulate a page reload: beforeEach mocks
    // remain in effect from this test's setup, which is the correct state for re-mount.
    cleanup();
    render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);
    await waitFor(() => {
      expect(screen.queryByRole('button', { name: 'Dismiss agent setup' })).toBeNull();
    });
  });

  it('only renders the rail for a resolved workspace when embedded generation is disabled', async () => {
    previewApiMock.listUserSpaceWorkspaces.mockResolvedValue({ items: [], total: 0 });
    render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);

    await waitFor(() => {
      expect(previewApiMock.listUserSpaceWorkspaces).toHaveBeenCalled();
    });
    expect(screen.queryByRole('button', { name: 'Connect your agent to build' })).toBeNull();
  });

  it('opens account agent setup from the zero-workspace CTA', async () => {
    const user = userEvent.setup();
    previewApiMock.listUserSpaceWorkspaces.mockResolvedValue({ items: [], total: 0 });
    render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);

    const emptyState = await screen.findByRole('region', { name: 'No workspaces yet' });
    expect(screen.getAllByRole('button', { name: 'Connect account agent' })).toHaveLength(1);
    const cta = within(emptyState).getByRole('button', { name: 'Connect account agent' });
    expect(cta.className).toContain('btn-primary');
    await user.click(cta);

    expect(screen.getByRole('dialog', { name: 'Connect your account agent' })).toBeTruthy();
    await user.click(screen.getByRole('button', { name: 'Close' }));
    await user.keyboard('{Escape}');
    await waitFor(() => expect(document.activeElement).toBe(cta));
  });

  it('opens account agent setup from the active-workspace toolbar', async () => {
    const user = userEvent.setup();
    render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);

    const trigger = await screen.findByRole('button', { name: 'Connect account agent' });
    expect(trigger.getAttribute('aria-haspopup')).toBe('dialog');
    expect(trigger.title).toContain('Account-wide');
    await user.click(trigger);

    expect(screen.getByRole('dialog', { name: 'Connect your account agent' })).toBeTruthy();
    await user.click(screen.getByRole('button', { name: 'Close' }));
    await user.keyboard('{Escape}');
    await waitFor(() => expect(document.activeElement).toBe(trigger));
  });

  it('keeps account setup available and retries a failed workspace list', async () => {
    previewApiMock.listUserSpaceWorkspaces.mockRejectedValueOnce(new Error('List unavailable'));
    previewApiMock.listUserSpaceWorkspaces.mockResolvedValue({ items: [], total: 0 });
    render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);
    const retry = await screen.findByRole('button', { name: 'Retry' });
    expect(screen.getByRole('button', { name: 'Connect account agent' })).toBeTruthy();
    await userEvent.click(retry);
    await waitFor(() => expect(previewApiMock.listUserSpaceWorkspaces).toHaveBeenCalledTimes(2));
    await waitFor(() =>
      expect(document.activeElement).toBe(
        screen.getByRole('button', { name: 'Connect account agent' }),
      ),
    );
  });

  it('does not retain a list error after a workspace is added and removed', async () => {
    previewApiMock.listUserSpaceWorkspaces.mockRejectedValue(new Error('List unavailable'));
    render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);
    await screen.findByRole('button', { name: 'Retry' });
    previewApiMock.listUserSpaceWorkspaces.mockImplementation(() => new Promise(() => {}));
    await userEvent.click(screen.getByTitle('Manage all workspaces (Admin)'));
    await userEvent.click(screen.getByRole('button', { name: 'Select admin workspace' }));
    await userEvent.click(screen.getByRole('button', { name: 'Delete admin workspace' }));
    expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull();
  });

  it('returns a rail-opened modal to Workspace Grants for an ordinary toolbar open', async () => {
    await renderPanelWithRuntimeOverlay(false);
    await userEvent.click(screen.getByRole('button', { name: 'Set up Codex' }));
    await screen.findByTestId('agent-access-modal');
    expect(screen.getByTestId('agent-access-modal').dataset.openRequest).toBe('coding-agent-setup');

    await userEvent.click(
      screen.getByRole('button', { name: 'Agent access and coding agent setup' }),
    );
    await waitFor(() => {
      expect(screen.getByTestId('agent-access-modal').dataset.openRequest).toBe('');
    });
    expect(screen.getByTestId('connect-your-agent').dataset.selectionClient).toBe('');
  });

  it('passes read-only credential management to editors in Agent Access', async () => {
    const editorWorkspace = buildWorkspaceForMember(EDITOR_USER.id, 'editor');
    previewApiMock.listUserSpaceWorkspaces.mockResolvedValue({
      items: [editorWorkspace],
      total: 1,
    });
    previewApiMock.getUserSpaceWorkspace.mockResolvedValue(editorWorkspace);
    render(<UserSpacePanel currentUser={{ ...EDITOR_USER }} />);

    await waitFor(() => {
      expect(
        document.querySelector('[title="Agent access and coding agent setup"]'),
      ).not.toBeNull();
    });
    await act(async () => {
      (
        document.querySelector('[title="Agent access and coding agent setup"]') as HTMLButtonElement
      ).click();
    });

    await waitFor(() => {
      expect(screen.getByTestId('connect-your-agent').dataset.canManage).toBe('false');
    });
    expect(screen.getByTestId('agent-access-modal-collaboration').textContent).toBe('');
  });

  it('disables public preview and save actions while share status loads', async () => {
    const { ShareLinkModal: RealShareLinkModal } =
      await vi.importActual<typeof import('./shared/ShareLinkModal')>('./shared/ShareLinkModal');
    const shareUser: UserDirectoryEntry = {
      id: 'user-2',
      username: 'grace',
      display_name: 'Grace',
    };
    const modalShareStatus: UserSpaceWorkspaceShareLinkStatus = {
      ...SHARE_LINKS_RESPONSE.links[0],
      selected_user_ids: [],
      selected_ldap_groups: [],
    };
    const modalShareLinks: UserSpaceWorkspaceShareLinkStatus[] = SHARE_LINKS_RESPONSE.links.map(
      (link) => ({
        ...link,
        selected_user_ids: [...link.selected_user_ids],
        selected_ldap_groups: [...link.selected_ldap_groups],
      }),
    );

    const baseProps = {
      isOpen: true,
      shareLinkType: 'anonymous' as const,
      shareStatus: modalShareStatus,
      shareLinks: modalShareLinks,
      selectedShareId: 'share-1',
      shareSlugDraft: 'share-one',
      shareSlugAvailable: true,
      shareAccessMode: 'token' as const,
      sharePasswordDraft: '',
      shareSelectableUsers: [shareUser],
      shareSelectedUserIdsDraft: [],
      shareSelectedLdapGroupsDraft: [],
      shareLdapGroupDraft: '',
      ldapDiscoveredGroups: [],
      loadingLdapGroups: false,
      shareSubdomainEnabled: false,
      shareSubdomainDisabledReason: null,
      showProtectedSubdomainNotice: false,
      effectiveShareUrl: 'https://example.test/a/share-one',
      activeShareCreatedLabel: 'Created today',
      savingShareAccess: false,
      sharingWorkspace: false,
      checkingShareSlug: false,
      shareHasUnsavedChanges: false,
      onClose: () => undefined,
      onShareSlugChange: () => undefined,
      onShareAccessModeChange: () => undefined,
      onSharePasswordDraftChange: () => undefined,
      onToggleShareSelectedUser: () => undefined,
      onShareLdapGroupDraftChange: () => undefined,
      onAddShareLdapGroup: () => undefined,
      onRemoveShareLdapGroup: () => undefined,
      onSaveShareAccess: () => undefined,
      onOpenFullPreview: () => undefined,
      formatUserLabel: (user: UserDirectoryEntry, fallback: string) =>
        user.display_name || user.username || fallback,
    };

    const { rerender } = render(<RealShareLinkModal {...baseProps} loadingShareStatus={false} />);

    await userEvent.setup().click(screen.getAllByRole('button', { name: 'Edit link' })[0]);

    rerender(<RealShareLinkModal {...baseProps} loadingShareStatus />);

    expect(screen.getByRole('button', { name: 'Save Access' }).hasAttribute('disabled')).toBe(true);
    expect(screen.getByRole('button', { name: 'Open Preview' }).hasAttribute('disabled')).toBe(
      true,
    );
  });

  it('restores share links when delete fails without reloading the share list', async () => {
    previewApiMock.deleteUserSpaceWorkspaceShareLink.mockRejectedValueOnce(
      new Error('Delete share failed'),
    );

    await renderPanelWithRuntimeOverlay(false);

    const manageShareButton = document.querySelector('[title="Manage share link"]');
    expect(manageShareButton).not.toBeNull();

    (manageShareButton as HTMLButtonElement).click();

    await waitFor(() => {
      const modal = document.querySelector('[data-testid="share-link-modal"]');
      expect(modal?.textContent?.includes('Share one')).toBe(true);
      expect(modal?.textContent?.includes('Share two')).toBe(true);
    });

    const modal = document.querySelector('[data-testid="share-link-modal"]');
    expect(modal).not.toBeNull();

    const deleteFirstShareButton = Array.from(
      (modal as HTMLElement).querySelectorAll('button'),
    ).find((button) => button.textContent === 'Delete first share');
    expect(deleteFirstShareButton).not.toBeNull();

    (deleteFirstShareButton as HTMLButtonElement).click();

    await waitFor(() => {
      const currentModal = document.querySelector('[data-testid="share-link-modal"]');
      expect(currentModal?.textContent?.includes('Share one')).toBe(true);
      expect(currentModal?.textContent?.includes('Share two')).toBe(true);
    });

    expect(previewApiMock.deleteUserSpaceWorkspaceShareLink).toHaveBeenCalledWith(
      'ws-1',
      'share-1',
    );
    expect(previewApiMock.listUserSpaceWorkspaceShareLinks).toHaveBeenCalledTimes(1);
  });

  it('passes agent access sections to Agent Access and API access to Share Workspace', async () => {
    await renderPanelWithRuntimeOverlay(false);

    const manageAgentAccessButton = document.querySelector(
      '[title="Agent access and coding agent setup"]',
    );
    const manageShareButton = document.querySelector('[title="Manage share link"]');
    expect(manageAgentAccessButton).not.toBeNull();
    expect(manageShareButton).not.toBeNull();

    await act(async () => {
      (manageAgentAccessButton as HTMLButtonElement).click();
      (manageShareButton as HTMLButtonElement).click();
    });

    await waitFor(() => {
      expect(screen.getAllByTestId('agent-access-modal-collaboration')[0].textContent).toContain(
        'agent:ws-1',
      );
      expect(screen.getAllByTestId('agent-access-modal-connect-agent')[0]).toBeTruthy();
      expect(screen.getByTestId('share-link-modal-api-access').textContent).toContain('api:ws-1:');
    });
    const shareModalProps = shareLinkModalPropsMock.mock.calls[
      shareLinkModalPropsMock.mock.calls.length - 1
    ]?.[0] as Record<string, unknown>;
    expect(shareModalProps).not.toHaveProperty('agentAccessSection');
    expect(shareModalProps).not.toHaveProperty('connectAgentSection');
  });

  it('treats linked databases with tables as activating the SQLite inspector toolbar state', async () => {
    previewApiMock.listUserSpaceSqliteDatabases.mockResolvedValueOnce({
      ...SQLITE_LIST_RESPONSE,
      databases: [
        { ...SQLITE_LIST_RESPONSE.databases[0], table_count: 0 },
        {
          ...SQLITE_LIST_RESPONSE.databases[0],
          owner_workspace_id: 'linked-ws',
          owner_workspace_name: 'Reporting',
          ownership: 'linked',
          access_mode: 'read',
          table_count: 3,
        },
      ],
    });

    await renderPanelWithRuntimeOverlay(false);

    await waitFor(() => {
      const button = screen.getByLabelText('Open SQLite inspector');
      expect(button.getAttribute('title')).toBe('Open SQLite Inspector');
      expect(button.className.includes('btn-primary')).toBe(true);
    });
  });

  it('does not promote the active source workspace when a linked target promotion is reported', async () => {
    const user = userEvent.setup();
    sqliteInspectorModalRender = (props: unknown) => {
      const { isOpen, onPersistencePromoted } = props as {
        isOpen: boolean;
        onPersistencePromoted?: (workspaceId: string) => void;
      };
      return isOpen ? (
        <button type="button" onClick={() => onPersistencePromoted?.('linked-ws')}>
          Trigger linked promotion
        </button>
      ) : null;
    };

    await renderPanelWithRuntimeOverlay(false);

    const openInspectorButton = screen.getByLabelText('Open SQLite inspector');
    await user.click(openInspectorButton);
    await user.click(screen.getByRole('button', { name: 'Trigger linked promotion' }));

    expect(latestSqliteInspectorModalProps).toEqual(
      expect.objectContaining({
        workspaceId: 'ws-1',
        onPersistencePromoted: expect.any(Function),
      }),
    );
    const openInspectorButtonAfter = screen.getByLabelText('Open SQLite inspector');
    expect(openInspectorButtonAfter.className.includes('userspace-sqlite-mode-excluded')).toBe(
      true,
    );
  });

  it('hides bridge health, detail, and manual refresh UI for admin, editor, and viewer across former bridge label states', async () => {
    const scenarios = [
      {
        user: { ...CURRENT_USER },
        workspace: { ...WORKSPACE },
        runtimeStatus: { ...STARTING_RUNTIME_STATUS, devserver_running: true },
      },
      {
        user: { ...CURRENT_USER },
        workspace: { ...WORKSPACE },
        runtimeStatus: {
          ...STARTING_RUNTIME_STATUS,
          devserver_running: true,
          bridge_status: {
            state: 'session_mismatch',
            bridge_url: 'https://bridge.example',
            token_session_id: 'session-old',
            current_session_id: 'session-new',
            issued_at: '2026-08-05T18:00:00Z',
            expires_at: '2026-08-05T19:00:00Z',
            last_success_at: '2026-08-05T18:30:00Z',
            detail: 'Bridge session mismatch detail should stay hidden.',
          },
        },
      },
      {
        user: { ...CURRENT_USER },
        workspace: { ...WORKSPACE },
        runtimeStatus: {
          ...STARTING_RUNTIME_STATUS,
          devserver_running: true,
          bridge_status: {
            ...STARTING_RUNTIME_STATUS.bridge_status,
            state: 'not_running',
            detail: 'Bridge not running detail should stay hidden.',
          },
        },
      },
      {
        user: { ...EDITOR_USER },
        workspace: buildWorkspaceForMember(EDITOR_USER.id, 'editor'),
        runtimeStatus: { ...STARTING_RUNTIME_STATUS, devserver_running: true },
      },
      {
        user: { ...EDITOR_USER },
        workspace: buildWorkspaceForMember(EDITOR_USER.id, 'editor'),
        runtimeStatus: {
          ...STARTING_RUNTIME_STATUS,
          devserver_running: true,
          bridge_status: {
            state: 'expired',
            bridge_url: 'https://bridge.example',
            token_session_id: 'session-old',
            current_session_id: 'session-new',
            issued_at: '2026-08-05T18:00:00Z',
            expires_at: '2026-08-05T19:00:00Z',
            last_success_at: '2026-08-05T18:30:00Z',
            detail: 'Bridge credentials expired.',
          },
        },
      },
      {
        user: { ...EDITOR_USER },
        workspace: buildWorkspaceForMember(EDITOR_USER.id, 'editor'),
        runtimeStatus: {
          ...STARTING_RUNTIME_STATUS,
          devserver_running: true,
          bridge_status: {
            ...STARTING_RUNTIME_STATUS.bridge_status,
            state: 'invalid',
            detail: 'Bridge invalid detail should stay hidden.',
          },
        },
      },
      {
        user: { ...VIEWER_USER },
        workspace: buildWorkspaceForMember(VIEWER_USER.id, 'viewer'),
        runtimeStatus: { ...STARTING_RUNTIME_STATUS, devserver_running: true },
      },
      {
        user: { ...VIEWER_USER },
        workspace: buildWorkspaceForMember(VIEWER_USER.id, 'viewer'),
        runtimeStatus: {
          ...STARTING_RUNTIME_STATUS,
          devserver_running: true,
          bridge_status: {
            state: 'expired',
            bridge_url: 'https://bridge.example',
            token_session_id: 'session-old',
            current_session_id: 'session-new',
            issued_at: '2026-08-05T18:00:00Z',
            expires_at: '2026-08-05T19:00:00Z',
            last_success_at: '2026-08-05T18:30:00Z',
            detail: 'Bridge credentials expired.',
          },
        },
      },
      {
        user: { ...VIEWER_USER },
        workspace: buildWorkspaceForMember(VIEWER_USER.id, 'viewer'),
        runtimeStatus: {
          ...STARTING_RUNTIME_STATUS,
          devserver_running: true,
          bridge_status: {
            ...STARTING_RUNTIME_STATUS.bridge_status,
            state: 'missing',
            detail: 'Bridge missing detail should stay hidden.',
          },
        },
      },
      {
        user: { ...CURRENT_USER },
        workspace: { ...WORKSPACE },
        runtimeStatus: {
          ...STARTING_RUNTIME_STATUS,
          devserver_running: true,
          bridge_status: {
            ...STARTING_RUNTIME_STATUS.bridge_status,
            state: 'unavailable',
            detail: 'Bridge unavailable detail should stay hidden.',
          },
        },
      },
    ];

    for (const scenario of scenarios) {
      previewApiMock.listUserSpaceWorkspaces.mockResolvedValueOnce({
        items: [{ ...scenario.workspace }],
        total: 1,
      });
      previewApiMock.getUserSpaceWorkspace.mockResolvedValueOnce({ ...scenario.workspace });
      previewApiMock.getUserSpaceWorkspaceTabState.mockResolvedValueOnce({
        workspace_id: scenario.workspace.id,
        runtime_status: scenario.runtimeStatus,
        chat_state: { ...DEFAULT_CHAT_STATE },
      });

      render(<UserSpacePanel currentUser={scenario.user} />);

      await waitFor(() => {
        expect(screen.getByTestId('preview-frame')).toBeTruthy();
      });

      expect(
        screen.queryByText(
          /bridge (healthy|expired|invalid|missing|unavailable|not running|session mismatch)/i,
        ),
      ).toBeNull();
      expect(screen.queryByText(/Bridge credentials expired\./i)).toBeNull();
      expect(screen.queryByText(/Bridge session mismatch detail should stay hidden\./i)).toBeNull();
      expect(screen.queryByText(/Bridge not running detail should stay hidden\./i)).toBeNull();
      expect(screen.queryByText(/Bridge invalid detail should stay hidden\./i)).toBeNull();
      expect(screen.queryByText(/Bridge missing detail should stay hidden\./i)).toBeNull();
      expect(screen.queryByText(/Bridge unavailable detail should stay hidden\./i)).toBeNull();
      expect(screen.queryByText(/Expired /)).toBeNull();
      expect(screen.queryByText(/Expires /)).toBeNull();
      expect(screen.queryByText(/Last success /)).toBeNull();
      expect(screen.queryByRole('button', { name: /refresh bridge credentials/i })).toBeNull();

      cleanup();
    }
  });

  it('automatically refreshes near-expiry bridge credentials for editable workspaces and reloads workspace state', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2099-08-05T18:00:00Z'));

    const nearExpiry = isoAtOffsetFromNow(4 * 60 * 1000);
    const refreshedExpiry = isoAtOffsetFromNow(65 * 60 * 1000);

    previewApiMock.getUserSpaceWorkspaceTabState.mockImplementation(async () => ({
      workspace_id: WORKSPACE.id,
      runtime_status: {
        ...STARTING_RUNTIME_STATUS,
        devserver_running: true,
        bridge_status: {
          ...STARTING_RUNTIME_STATUS.bridge_status,
          expires_at: nearExpiry,
        },
      },
      chat_state: { ...DEFAULT_CHAT_STATE },
    }));
    previewApiMock.refreshUserSpaceBridgeCredentials.mockResolvedValueOnce({
      ...STARTING_RUNTIME_STATUS.bridge_status,
      expires_at: refreshedExpiry,
      last_success_at: refreshedExpiry,
    });

    render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });

    expect(previewApiMock.refreshUserSpaceBridgeCredentials).toHaveBeenCalledTimes(1);
    expect(previewApiMock.refreshUserSpaceBridgeCredentials).toHaveBeenCalledWith('ws-1');

    await act(async () => {
      await vi.advanceTimersByTimeAsync(30_000);
    });

    expect(previewApiMock.getUserSpaceWorkspaceTabState.mock.calls.length).toBeGreaterThanOrEqual(
      2,
    );
    expect(previewApiMock.refreshUserSpaceBridgeCredentials).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole('button', { name: 'Refresh bridge credentials' })).toBeNull();
  });

  it('automatically refreshes an expired bridge credential for an editable workspace', async () => {
    previewApiMock.getUserSpaceWorkspaceTabState.mockResolvedValue({
      workspace_id: WORKSPACE.id,
      runtime_status: {
        ...STARTING_RUNTIME_STATUS,
        devserver_running: true,
        bridge_status: {
          ...STARTING_RUNTIME_STATUS.bridge_status,
          state: 'expired',
          expires_at: '2000-08-05T19:00:00Z',
          detail: 'Runtime bridge credential has expired',
        },
      },
      chat_state: { ...DEFAULT_CHAT_STATE },
    });

    render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);

    await waitFor(() => {
      expect(previewApiMock.refreshUserSpaceBridgeCredentials).toHaveBeenCalledTimes(1);
    });
    expect(previewApiMock.refreshUserSpaceBridgeCredentials).toHaveBeenCalledWith('ws-1');
  });

  it('retries a failed automatic refresh only after the 60-second cooldown while the credential stays unchanged', async () => {
    vi.useFakeTimers();
    const initialNow = new Date('2099-08-05T18:00:00Z');
    vi.setSystemTime(initialNow);

    const nearExpiry = isoAtOffsetFromNow(4 * 60 * 1000);
    const refreshedExpiry = isoAtOffsetFromNow(65 * 60 * 1000);

    previewApiMock.getUserSpaceWorkspaceTabState.mockImplementation(async () => ({
      workspace_id: WORKSPACE.id,
      runtime_status: {
        ...STARTING_RUNTIME_STATUS,
        devserver_running: true,
        bridge_status: {
          ...STARTING_RUNTIME_STATUS.bridge_status,
          expires_at: nearExpiry,
        },
      },
      chat_state: { ...DEFAULT_CHAT_STATE },
    }));
    previewApiMock.refreshUserSpaceBridgeCredentials
      .mockRejectedValueOnce(new Error('Refresh bridge failed'))
      .mockResolvedValueOnce({
        ...STARTING_RUNTIME_STATUS.bridge_status,
        expires_at: refreshedExpiry,
        last_success_at: refreshedExpiry,
      });

    render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });

    expect(previewApiMock.refreshUserSpaceBridgeCredentials).toHaveBeenCalledTimes(1);
    await act(async () => {
      await Promise.resolve();
    });

    await act(async () => {
      await vi.advanceTimersByTimeAsync(50_000);
    });
    expect(previewApiMock.refreshUserSpaceBridgeCredentials).toHaveBeenCalledTimes(1);

    vi.setSystemTime(new Date(initialNow.getTime() + 60_000));
    await act(async () => {
      await vi.advanceTimersByTimeAsync(10_000);
    });

    expect(previewApiMock.refreshUserSpaceBridgeCredentials).toHaveBeenCalledTimes(2);
  });

  it('retries preview launch after 2 seconds without mounting the iframe URL and clears the error on success', async () => {
    vi.useFakeTimers();
    const firstLaunch = createDeferredPromise<{
      workspace_id: string;
      preview_url: string;
      preview_origin: string;
      expires_at: string;
      preview_warning: null;
    }>();
    previewApiMock.launchUserSpacePreview
      .mockImplementationOnce(() => firstLaunch.promise)
      .mockResolvedValueOnce({
        workspace_id: WORKSPACE.id,
        preview_url: 'http://preview.test/retried-session',
        preview_origin: 'http://preview.test',
        expires_at: '2026-07-15T00:00:00Z',
        preview_warning: null,
      });

    render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
      await flushAsyncWork();
    });
    expect(previewApiMock.launchUserSpacePreview.mock.calls.length).toBeGreaterThanOrEqual(1);

    await act(async () => {
      firstLaunch.reject(new Error('Bridge token expired while preparing preview session'));
      await flushAsyncWork();
    });

    const previewFrame = screen.getByTestId('preview-frame');
    expect(previewFrame.getAttribute('data-preview-url')).toBe('');
    expect(previewFrame.getAttribute('data-preview-pending')).toBe('true');
    expect(screen.getByText('Preview is still starting. Retrying automatically.')).toBeTruthy();
    expect(screen.queryByText('Bridge token expired while preparing preview session')).toBeNull();
    const launchCallCountAfterRejection = previewApiMock.launchUserSpacePreview.mock.calls.length;

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1_999);
    });
    expect(previewApiMock.launchUserSpacePreview.mock.calls.length).toBe(
      launchCallCountAfterRejection,
    );

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1);
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(previewApiMock.launchUserSpacePreview.mock.calls.length).toBeGreaterThan(
      launchCallCountAfterRejection,
    );
    expect(screen.getByTestId('preview-frame').getAttribute('data-preview-url')).toBe(
      'http://preview.test/retried-session',
    );
    expect(screen.getByTestId('preview-frame').getAttribute('data-preview-pending')).toBe('false');
    expect(screen.queryByText('Bridge token expired while preparing preview session')).toBeNull();
  });

  it('keeps hidden bridge-specific failures hidden after preview retry succeeds', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2099-08-05T18:00:00Z'));
    const nearExpiry = isoAtOffsetFromNow(4 * 60 * 1000);
    const firstLaunch = createDeferredPromise<{
      workspace_id: string;
      preview_url: string;
      preview_origin: string;
      expires_at: string;
      preview_warning: null;
    }>();
    previewApiMock.launchUserSpacePreview
      .mockImplementationOnce(() => firstLaunch.promise)
      .mockResolvedValueOnce({
        workspace_id: WORKSPACE.id,
        preview_url: 'http://preview.test/retried-session',
        preview_origin: 'http://preview.test',
        expires_at: '2026-07-15T00:00:00Z',
        preview_warning: null,
      });
    previewApiMock.getUserSpaceWorkspaceTabState.mockImplementation(async () => ({
      workspace_id: WORKSPACE.id,
      runtime_status: {
        ...STARTING_RUNTIME_STATUS,
        devserver_running: true,
        bridge_status: {
          ...STARTING_RUNTIME_STATUS.bridge_status,
          expires_at: nearExpiry,
        },
      },
      chat_state: { ...DEFAULT_CHAT_STATE },
    }));
    previewApiMock.refreshUserSpaceBridgeCredentials.mockRejectedValueOnce(
      new Error('Bridge credential refresh failed because runtime session changed'),
    );

    render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
      await flushAsyncWork();
    });
    expect(previewApiMock.launchUserSpacePreview.mock.calls.length).toBeGreaterThanOrEqual(1);

    await act(async () => {
      firstLaunch.reject(new Error('Bridge token expired while preparing preview session'));
      await flushAsyncWork();
    });

    expect(screen.queryByText('Bridge token expired while preparing preview session')).toBeNull();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1);
      await flushAsyncWork();
    });

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1_999);
      await flushAsyncWork();
    });

    expect(screen.getByTestId('preview-frame').getAttribute('data-preview-url')).toBe(
      'http://preview.test/retried-session',
    );
    expect(screen.queryByText('Bridge token expired while preparing preview session')).toBeNull();
    expect(
      screen.queryByText('Bridge credential refresh failed because runtime session changed'),
    ).toBeNull();
  });

  it('clears preview launch errors when leaving Preview and lets later console errors surface', async () => {
    previewApiMock.launchUserSpacePreview.mockRejectedValueOnce(
      new Error('Bridge token expired while preparing preview session'),
    );
    previewApiMock.authorizeUserSpaceBrowserSurfaces.mockImplementation(
      async (_workspaceId: string, surfaces: string[]) => {
        if (surfaces.includes('runtime_pty')) {
          throw new Error('Console authorization failed');
        }
        return {
          authorizations: [
            {
              surface: 'collab',
              expires_at: '2026-07-15T00:00:00Z',
            },
          ],
        };
      },
    );

    render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);

    await waitFor(() => {
      expect(screen.getByText('Preview is still starting. Retrying automatically.')).toBeTruthy();
    });
    expect(screen.queryByText('Bridge token expired while preparing preview session')).toBeNull();

    await act(async () => {
      (screen.getByRole('tab', { name: 'Console' }) as HTMLButtonElement).click();
    });

    await waitFor(() => {
      expect(screen.getByText('Console authorization failed')).toBeTruthy();
    });
    expect(screen.queryByText('Bridge token expired while preparing preview session')).toBeNull();
  });

  it('keeps automatic near-expiry bridge-refresh failures hidden from users', async () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2099-08-05T18:00:00Z'));

    const nearExpiry = isoAtOffsetFromNow(4 * 60 * 1000);
    previewApiMock.getUserSpaceWorkspaceTabState.mockImplementation(async () => ({
      workspace_id: WORKSPACE.id,
      runtime_status: {
        ...STARTING_RUNTIME_STATUS,
        devserver_running: true,
        bridge_status: {
          ...STARTING_RUNTIME_STATUS.bridge_status,
          expires_at: nearExpiry,
        },
      },
      chat_state: { ...DEFAULT_CHAT_STATE },
    }));
    previewApiMock.refreshUserSpaceBridgeCredentials.mockRejectedValueOnce(
      new Error('Bridge credential refresh failed because runtime session changed'),
    );

    render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
      await Promise.resolve();
      await Promise.resolve();
    });

    expect(previewApiMock.refreshUserSpaceBridgeCredentials).toHaveBeenCalledWith('ws-1');
    expect(
      screen.queryByText('Bridge credential refresh failed because runtime session changed'),
    ).toBeNull();
    expect(screen.queryByRole('button', { name: 'Refresh bridge credentials' })).toBeNull();
  });

  it('cancels pending preview retries on workspace switch and ignores stale launch responses', async () => {
    vi.useFakeTimers();

    const firstLaunch = createDeferredPromise<{
      workspace_id: string;
      preview_url: string;
      preview_origin: string;
      expires_at: string;
      preview_warning: null;
    }>();
    const workspaceTwo = {
      ...WORKSPACE,
      id: 'ws-2',
      name: 'Workspace Two',
      created_at: '2026-07-15T00:00:00Z',
      updated_at: '2026-07-15T00:00:00Z',
    };

    previewApiMock.listUserSpaceWorkspaces.mockResolvedValue({
      items: [{ ...WORKSPACE }, { ...workspaceTwo }],
      total: 2,
    });
    previewApiMock.getUserSpaceWorkspace.mockResolvedValue({ ...workspaceTwo });
    previewApiMock.launchUserSpacePreview.mockImplementation((workspaceId: string) => {
      if (workspaceId === 'ws-1') {
        return firstLaunch.promise;
      }
      return Promise.resolve({
        workspace_id: 'ws-2',
        preview_url: 'http://preview.test/ws-2-session',
        preview_origin: 'http://preview.test',
        expires_at: '2026-07-15T00:00:00Z',
        preview_warning: null,
      });
    });

    const { rerender } = render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });

    expect(previewApiMock.launchUserSpacePreview).toHaveBeenCalledWith('ws-1', expect.any(Object));

    rerender(
      <UserSpacePanel
        currentUser={{ ...CURRENT_USER }}
        openWorkspaceRequest={{ workspaceId: 'ws-2', requestId: 1 }}
      />,
    );

    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(previewApiMock.launchUserSpacePreview).toHaveBeenCalledWith('ws-2', expect.any(Object));
    expect(screen.getByTestId('preview-frame').getAttribute('data-preview-url')).toBe(
      'http://preview.test/ws-2-session',
    );
    const ws1LaunchCallsBeforeRetryWindow = previewApiMock.launchUserSpacePreview.mock.calls.filter(
      ([workspaceId]) => workspaceId === 'ws-1',
    ).length;

    firstLaunch.resolve({
      workspace_id: 'ws-1',
      preview_url: 'http://preview.test/stale-ws-1-session',
      preview_origin: 'http://preview.test',
      expires_at: '2026-07-15T00:00:00Z',
      preview_warning: null,
    });

    await act(async () => {
      await Promise.resolve();
      await vi.advanceTimersByTimeAsync(2_000);
    });

    expect(screen.getByTestId('preview-frame').getAttribute('data-preview-url')).toBe(
      'http://preview.test/ws-2-session',
    );
    expect(
      previewApiMock.launchUserSpacePreview.mock.calls.filter(
        ([workspaceId]) => workspaceId === 'ws-1',
      ).length,
    ).toBe(ws1LaunchCallsBeforeRetryWindow);
  });

  it('opens linked restore choices for an associated snapshot instead of restoring immediately', async () => {
    previewApiMock.listUserSpaceSqliteHistory.mockResolvedValue({
      workspace_id: 'ws-1',
      can_manage: true,
      backups: [
        {
          id: 'linked-backup',
          workspace_id: 'ws-1',
          database_name: 'app.sqlite3',
          created_at: '2026-07-14T00:00:00Z',
          trigger: 'snapshot',
          snapshot_id: 'snapshot-linked',
          snapshot_git_commit_hash: null,
          status: 'ready',
          size_bytes: 1,
          sha256: null,
          error: null,
          can_restore: true,
          can_delete: true,
        },
      ],
    });
    previewApiMock.getUserSpaceSnapshotTimeline.mockResolvedValue({
      snapshots: [
        {
          id: 'snapshot-linked',
          workspace_id: 'ws-1',
          branch_id: 'branch-main',
          branch_name: 'Main',
          is_current: false,
          can_rename: true,
          can_delete: true,
          created_at: '2026-07-14T00:00:00Z',
          file_count: 1,
          has_sqlite_history: true,
        },
      ],
      branches: [
        {
          id: 'branch-main',
          workspace_id: 'ws-1',
          name: 'Main',
          git_ref_name: 'main',
          is_active: true,
          commits_behind: 0,
          is_stale: false,
          created_at: '2026-07-14T00:00:00Z',
        },
      ],
      current_snapshot_id: null,
      current_branch_id: 'branch-main',
    });

    render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);
    await userEvent.setup().click(screen.getByRole('button', { name: /snapshots/i }));
    await userEvent.setup().click(await screen.findByRole('button', { name: 'Restore' }));

    expect(screen.getByTestId('snapshot-restore-panel')).toBeTruthy();
    expect(latestSnapshotRestorePanelProps).toEqual(
      expect.objectContaining({
        workspaceId: 'ws-1',
        snapshotId: 'snapshot-linked',
        defaultScope: 'code',
        allowCodeRestore: true,
        allowDatabaseRestore: true,
      }),
    );
  });

  it('waits for the timeline before focusing and highlighting only the requested snapshot', async () => {
    const timeline = createDeferredPromise<{
      snapshots: Array<Record<string, unknown>>;
      branches: Array<Record<string, unknown>>;
      current_snapshot_id: null;
      current_branch_id: string;
    }>();
    previewApiMock.getUserSpaceSnapshotTimeline.mockReturnValue(timeline.promise);

    render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);
    await waitFor(() => expect(latestSqliteInspectorModalProps).not.toBeNull());
    (
      latestSqliteInspectorModalProps as { onSnapshotNavigate?: (snapshotId: string) => void }
    ).onSnapshotNavigate?.('snapshot-target');

    await act(async () => {
      timeline.resolve({
        snapshots: [
          {
            id: 'snapshot-target',
            workspace_id: 'ws-1',
            branch_id: 'branch-main',
            branch_name: 'Main',
            is_current: false,
            can_rename: true,
            can_delete: true,
            created_at: '2026-07-14T00:00:00Z',
            file_count: 1,
          },
          {
            id: 'snapshot-other',
            workspace_id: 'ws-1',
            branch_id: 'branch-main',
            branch_name: 'Main',
            is_current: false,
            can_rename: true,
            can_delete: true,
            created_at: '2026-07-13T00:00:00Z',
            file_count: 1,
          },
        ],
        branches: [
          {
            id: 'branch-main',
            workspace_id: 'ws-1',
            name: 'Main',
            git_ref_name: 'main',
            is_active: true,
            commits_behind: 0,
            is_stale: false,
            created_at: '2026-07-13T00:00:00Z',
          },
        ],
        current_snapshot_id: null,
        current_branch_id: 'branch-main',
      });
    });

    await waitFor(() => {
      expect(document.querySelector('[data-snapshot-id="snapshot-target"] mark')?.textContent).toBe(
        'snapshot',
      );
    });
    expect(document.querySelector('[data-snapshot-id="snapshot-other"] mark')).toBeNull();
  });

  it('shows an explicit notice when the requested snapshot is missing from the loaded timeline', async () => {
    previewApiMock.getUserSpaceSnapshotTimeline.mockResolvedValue({
      snapshots: [],
      branches: [],
      current_snapshot_id: null,
      current_branch_id: null,
    });

    render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);
    await waitFor(() => expect(latestSqliteInspectorModalProps).not.toBeNull());
    (
      latestSqliteInspectorModalProps as { onSnapshotNavigate?: (snapshotId: string) => void }
    ).onSnapshotNavigate?.('snapshot-target');

    expect(await screen.findByText('The associated snapshot is no longer available.')).toBeTruthy();
    expect(document.querySelector('.userspace-snapshot-row-group--targeted')).toBeNull();
  });

  it('places a chronological database history icon after Restore in the preceding snapshot row', async () => {
    const hourlyBackup = {
      id: 'hourly-between',
      workspace_id: 'ws-1',
      database_name: 'app.sqlite3',
      created_at: '2026-07-14T11:00:00Z',
      trigger: 'scheduled' as const,
      snapshot_id: null,
      snapshot_git_commit_hash: null,
      status: 'ready' as const,
      size_bytes: 1,
      sha256: null,
      error: null,
      can_restore: true,
      can_delete: true,
    };
    previewApiMock.listUserSpaceSqliteHistory.mockResolvedValue({
      workspace_id: 'ws-1',
      can_manage: true,
      backups: [hourlyBackup],
    });
    previewApiMock.getUserSpaceSnapshotTimeline.mockResolvedValue({
      snapshots: [
        {
          id: 'later',
          workspace_id: 'ws-1',
          branch_id: 'branch-main',
          branch_name: 'Main',
          is_current: false,
          can_rename: true,
          can_delete: true,
          created_at: '2026-07-14T12:00:00Z',
          file_count: 1,
          has_sqlite_history: false,
        },
        {
          id: 'preceding',
          workspace_id: 'ws-1',
          branch_id: 'branch-main',
          branch_name: 'Main',
          is_current: false,
          can_rename: true,
          can_delete: true,
          created_at: '2026-07-14T10:00:00Z',
          file_count: 1,
          has_sqlite_history: false,
        },
      ],
      branches: [
        {
          id: 'branch-main',
          workspace_id: 'ws-1',
          name: 'Main',
          git_ref_name: 'main',
          is_active: true,
          commits_behind: 0,
          is_stale: false,
          created_at: '2026-07-14T12:00:00Z',
        },
      ],
      current_snapshot_id: null,
      current_branch_id: 'branch-main',
    });

    render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);
    await userEvent.setup().click(screen.getByRole('button', { name: /snapshots/i }));

    await waitFor(() => {
      expect(document.querySelector('[data-snapshot-actions="preceding"]')).toBeTruthy();
    });
    const precedingActions = document.querySelector('[data-snapshot-actions="preceding"]');
    expect(precedingActions?.parentElement?.lastElementChild).toBe(precedingActions);
    expect(precedingActions?.querySelector('.userspace-snapshot-restore-btn')).toBeTruthy();
    const historyTrigger = precedingActions?.querySelector('[data-history-trigger]');
    expect(historyTrigger?.getAttribute('data-history-icon-only')).toBe('true');
    expect(historyTrigger?.getAttribute('data-history-window-start')).toBe('2026-07-14T10:00:00Z');
    expect(historyTrigger?.getAttribute('data-history-window-end')).toBe('2026-07-14T12:00:00Z');
    expect(
      historyTrigger?.previousElementSibling?.classList.contains('userspace-snapshot-restore-btn'),
    ).toBe(true);
    expect(
      document.querySelector('[data-snapshot-actions="later"] [data-history-trigger]'),
    ).toBeNull();
    expect(document.querySelector('.userspace-db-checkpoint-row')).toBeNull();
    expect(previewApiMock.listUserSpaceSqliteHistory).toHaveBeenCalledWith('ws-1');
    expect(screen.getByRole('button', { name: 'Database history' })).toBeTruthy();

    cleanup();
    render(<UserSpacePanel currentUser={{ ...EDITOR_USER }} />);
    await userEvent.setup().click(screen.getByRole('button', { name: /snapshots/i }));
    await waitFor(() =>
      expect(document.querySelector('[data-snapshot-actions="preceding"]')).toBeTruthy(),
    );
    expect(document.querySelector('[data-history-trigger]')).toBeNull();
  });
});

describe('UserSpacePanel collaboration document ownership', () => {
  it('does not send a collab update after a programmatic file switch', async () => {
    previewApiMock.listUserSpaceFiles.mockResolvedValue([
      { path: 'dashboard/main.ts', updated_at: '2026-07-14T00:00:00Z', artifact_type: 'code' },
      { path: 'dashboard/other.ts', updated_at: '2026-07-14T00:00:01Z', artifact_type: 'code' },
    ]);
    previewApiMock.getUserSpaceFile.mockImplementation((_workspaceId: string, path: string) =>
      Promise.resolve({
        path,
        content: path === 'dashboard/main.ts' ? 'const main = true;\n' : 'const other = true;\n',
        updated_at: '2026-07-14T00:00:00Z',
        artifact_type: 'code',
      }),
    );

    render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);
    await waitFor(() => expect(webSocketInstances).toHaveLength(1));
    const socket = webSocketInstances[0];
    socket.onopen?.();
    socket.onmessage?.({
      data: JSON.stringify({
        type: 'snapshot',
        file_path: 'dashboard/main.ts',
        content: 'const main = true;\n',
        version: 1,
        read_only: false,
      }),
    } as MessageEvent);

    const user = userEvent.setup();
    await user.click(screen.getByRole('button', { name: 'dashboard' }));
    await user.click(screen.getByRole('button', { name: 'other.ts' }));
    await waitFor(() =>
      expect((screen.getByTestId('code-editor') as HTMLTextAreaElement).value).toBe(
        'const other = true;\n',
      ),
    );
    expect(socket.send).not.toHaveBeenCalledWith(expect.stringContaining('"type":"update"'));
  });

  it('ignores a stale file selection response', async () => {
    const otherFile = createDeferredPromise<{
      path: string;
      content: string;
      updated_at: string;
      artifact_type: string;
    }>();
    previewApiMock.listUserSpaceFiles.mockResolvedValue([
      { path: 'dashboard/main.ts', updated_at: '2026-07-14T00:00:00Z', artifact_type: 'code' },
      { path: 'dashboard/other.ts', updated_at: '2026-07-14T00:00:01Z', artifact_type: 'code' },
    ]);
    previewApiMock.getUserSpaceFile.mockImplementation((_workspaceId: string, path: string) => {
      if (path === 'dashboard/other.ts') return otherFile.promise;
      return Promise.resolve({
        path,
        content: 'const main = true;\n',
        updated_at: '2026-07-14T00:00:00Z',
        artifact_type: 'code',
      });
    });

    render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);
    await waitFor(() =>
      expect((screen.getByTestId('code-editor') as HTMLTextAreaElement).value).toBe(
        'const main = true;\n',
      ),
    );
    const user = userEvent.setup();
    await user.click(screen.getByRole('button', { name: 'dashboard' }));
    await user.click(screen.getByRole('button', { name: 'other.ts' }));
    await user.click(screen.getByRole('button', { name: 'main.ts' }));
    otherFile.resolve({
      path: 'dashboard/other.ts',
      content: 'const stale = true;\n',
      updated_at: '2026-07-14T00:00:01Z',
      artifact_type: 'code',
    });

    await flushAsyncWork();
    expect((screen.getByTestId('code-editor') as HTMLTextAreaElement).value).toBe(
      'const main = true;\n',
    );
  });

  it('loads shared paths from the new workspace instead of reusing the previous cache', async () => {
    const workspaceTwo = { ...WORKSPACE, id: 'ws-2', name: 'Workspace Two' };
    previewApiMock.listUserSpaceWorkspaces.mockResolvedValue({
      items: [{ ...WORKSPACE }, workspaceTwo],
      total: 2,
    });
    previewApiMock.getUserSpaceWorkspace.mockImplementation((workspaceId: string) =>
      Promise.resolve(workspaceId === 'ws-2' ? workspaceTwo : { ...WORKSPACE }),
    );
    previewApiMock.listUserSpaceFiles.mockImplementation((workspaceId: string) =>
      Promise.resolve([
        {
          path: 'dashboard/main.ts',
          updated_at: '2026-07-14T00:00:00Z',
          artifact_type: 'code',
          workspace_id: workspaceId,
        },
      ]),
    );
    previewApiMock.getUserSpaceFile.mockImplementation((workspaceId: string, path: string) =>
      Promise.resolve({
        path,
        content:
          workspaceId === 'ws-2' ? 'const workspaceTwo = true;\n' : 'const workspaceOne = true;\n',
        updated_at: '2026-07-14T00:00:00Z',
        artifact_type: 'code',
      }),
    );

    const { rerender } = render(<UserSpacePanel currentUser={{ ...CURRENT_USER }} />);
    await waitFor(() =>
      expect((screen.getByTestId('code-editor') as HTMLTextAreaElement).value).toBe(
        'const workspaceOne = true;\n',
      ),
    );

    rerender(
      <UserSpacePanel
        currentUser={{ ...CURRENT_USER }}
        openWorkspaceRequest={{ workspaceId: 'ws-2', requestId: 1 }}
      />,
    );

    await waitFor(() =>
      expect((screen.getByTestId('code-editor') as HTMLTextAreaElement).value).toBe(
        'const workspaceTwo = true;\n',
      ),
    );
    expect(previewApiMock.getUserSpaceFile).toHaveBeenCalledWith('ws-2', 'dashboard/main.ts');
  });
});
