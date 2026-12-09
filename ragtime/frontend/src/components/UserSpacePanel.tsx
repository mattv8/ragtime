import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type ReactNode,
} from 'react';
import {
  AlertCircle,
  ArrowLeft,
  ArrowLeftRight,
  ArrowRight,
  AtSign,
  Check,
  ChevronDown,
  ChevronRight,
  CopyPlus,
  Crown,
  Database,
  ExternalLink,
  File,
  FolderGit2Icon,
  HardDrive,
  HardDriveDownload,
  HardDriveUpload,
  History,
  Info,
  KeyRound,
  Link2,
  Maximize2,
  Minimize2,
  Pencil,
  Play,
  Plus,
  RefreshCw,
  RotateCw,
  Save,
  Shield,
  Square,
  Terminal,
  Trash2,
  Users,
  X,
} from 'lucide-react';
import CodeMirror from '@uiw/react-codemirror';
import {
  Decoration,
  EditorView,
  keymap,
  type DecorationSet,
  type ViewUpdate,
} from '@codemirror/view';
import { StateEffect, StateField, type Extension } from '@codemirror/state';
import { openSearchPanel } from '@codemirror/search';

import { Terminal as XTerm } from '@xterm/xterm';
import { FitAddon } from '@xterm/addon-fit';
import '@xterm/xterm/css/xterm.css';

import { api, ApiError } from '@/api';
import {
  areSameNormalizedStringArrays,
  clearInterruptDismiss,
  getDefaultShareSlug,
  normalizeShareSlugInput,
  normalizeUniqueStrings,
  resolveWorkspaceInterruptStateFromSummary,
} from '@/utils';
import { useCodeMirrorLanguageExtension } from '@/utils/codemirrorLanguage';
import type { InterruptChatStateSnapshot } from '@/utils/cookies';
import {
  canManageUserSpaceToolWriteForWorkspace,
  fetchUserSpaceToolCatalog,
  getNextWorkspaceToolOptions,
  getUserSpaceToolWorkspaceWriteState,
  isUserSpaceToolWriteEnabledForWorkspace,
  resolveDefaultSelectedToolIds,
  type UserSpaceToolSelection,
} from '@/utils/userSpaceTools';
import { useUserSpaceToolHealthEvents } from '@/utils/useUserSpaceToolHealthEvents';
import { buildSnapshotDatabaseWindows } from '@/utils/snapshotDatabaseHistory';
import { useSnapshotDatabaseHistory } from '@/utils/useSnapshotDatabaseHistory';
import { shouldSendCollabUpdate } from './collabUpdate';
import AdminWorkspaceModal from './shared/AdminWorkspaceModal';
import { AgentAccessButton } from './shared/AgentAccessButton';
import { AgentAccessModal } from './shared/AgentAccessModal';
import { MemberManagementButton } from './shared/MemberManagementButton';
import { MemberManagementModal, type Member } from './shared/MemberManagementModal';
import { MiniLoadingSpinner } from './shared/MiniLoadingSpinner';
import { SearchHighlightedText } from './shared/SearchHighlightedText';
import {
  isWorkspaceDeleteTaskTerminal,
  formatWorkspaceDeleteTasksStatus,
} from './shared/WorkspaceDeleteTaskUtils';
import {
  ToolSelectorDropdown,
  type ToolGroupInfo,
  type ToolSelectorFocusRequest,
  type ToolSelectorStatusBadge,
  type ToolSelectorStatusBadgeContext,
} from './shared/ToolSelectorDropdown';
import {
  defaultScheduleStartMinute,
  defaultScheduleTimezone,
  ScheduleStartTimeInput,
} from './ScheduleStartTimeInput';
import type {
  BrowseResponse,
  ChatContextReference,
  CloudOAuthProviderStatus,
  DirectoryEntry,
  MountableSource,
  UpsertUserSpaceWorkspaceEnvVarRequest,
  UpsertWorkspaceAgentGrantRequest,
  User,
  UserCloudOAuthAccount,
  UserCloudOAuthProvider,
  UserDirectoryEntry,
  UserSpaceArtifactType,
  UserSpaceAvailableTool,
  UserSpaceBrowserSurface,
  UserSpaceBridgeStatus,
  UserSpaceCollabMessage,
  UserSpaceCollabPresenceUser,
  UserSpaceFileInfo,
  UserSpaceLiveDataConnection,
  UserSpaceObjectStorageConfig,
  UserSpacePreviewWarning,
  UserSpaceRuntimeStatusResponse,
  UserSpaceShareAccessMode,
  UserSpaceSnapshot,
  UserSpaceSnapshotBranch,
  UserSpaceSnapshotDiffSummary,
  UserSpaceSnapshotFileDiff,
  UserSpaceSnapshotTimeline,
  UserSpaceWorkspace,
  UserSpaceWorkspaceCreateTask,
  UserSpaceWorkspaceCreateTaskPhase,
  UserSpaceWorkspaceDeleteTask,
  UserSpaceWorkspaceDuplicateTask,
  UserSpaceWorkspaceDuplicateTaskPhase,
  UserSpaceWorkspaceEnvVar,
  UserSpaceWorkspaceMember,
  UserSpaceWorkspaceShareLinkStatus,
  UserSpaceWorkspaceScmStatus,
  UserSpaceWorkspaceScmSyncResponse,
  UserspaceMountSource,
  WorkspaceAgentGrant,
  WorkspaceChatStateResponse,
  WorkspaceMount,
  WorkspaceMountSyncMode,
  WorkspaceMountSyncPreviewResponse,
  WorkspaceRole,
} from '@/types';
import {
  buildUserSpaceTree,
  collectFilePaths,
  getAncestorFolderPaths,
  listFolderPaths,
} from '@/utils/userspaceTree';
import {
  createBrowserPathDisplayMap,
  mergeBrowserPathDisplayMapFromBrowseResponse,
  normalizeMountBrowserPath,
  resolveSourceDisplayPath,
  sourcePathToBrowserPath,
  browserPathToSourcePath,
  browserPathToWorkspaceMountTargetPath,
  type BrowserPathDisplayMap,
} from '@/utils/mountPaths';
import { formatMountSyncInterval, MOUNT_SYNC_DEFAULT_SECONDS } from '@/utils/mountSyncIntervals';
import { useAvailableModels } from '@/contexts/AvailableModelsContext';
import { useDiffHoverTimers } from '@/utils/useDiffHoverTimers';
import { useWorkspaceChatSearch } from '@/utils/useWorkspaceChatSearch';
import {
  getWarmCacheCandidateFiles,
  runWithConcurrencyLimit,
  WARM_CACHE_PREFETCH_CONCURRENCY,
} from '@/utils/userspacePrefetch';
import { ChatPanel, type WorkspaceBuiltInToolControls } from './ChatPanel';
import { ResizeHandle } from './ResizeHandle';
import { UserSpaceArtifactPreview } from './UserSpaceArtifactPreview';
import { ConstrainedPathBrowser } from './ConstrainedPathBrowser';
import { FileDiffOverlay } from './shared/FileDiffOverlay';
import { useToast, ToastContainer } from './shared/Toast';
import { UserSpaceEnvVarsModal } from './shared/UserSpaceEnvVarsModal';
import { WorkspaceSqliteInspectorModal } from './shared/WorkspaceSqliteInspectorModal';
import { DatabaseHistoryPanel } from './shared/DatabaseHistoryPanel';
import { SnapshotRestorePanel } from './shared/SnapshotRestorePanel';
import { WorkspaceObjectStorageExplorer } from './shared/WorkspaceObjectStorageExplorer';
import { AgentAccessSection } from './shared/AgentAccessSection';
import { ExternalApiAccessSection } from './shared/ExternalApiAccessSection';
import { ConnectYourAgentPanel } from './shared/ConnectYourAgentPanel';
import { AccountCodingAgentConnectModal } from './shared/AccountCodingAgentConnectModal';
import { UserSpaceAgentOnboardingRail } from './shared/UserSpaceAgentOnboardingRail';
import type { CodingAgentClientId, CodingAgentSelectionRequest } from './shared/codingAgentClients';
import { ShareLinkModal } from './shared/ShareLinkModal';
import type { LdapGroup } from './LdapGroupSelect';
import { Popover, DisabledPopover } from './Popover';
import { FileTypeIcon } from '@/components/shared/FileTypeIcon';
import {
  UserSpaceStatusOverlay,
  type UserSpaceStatusOverlayItem,
  type UserSpaceStatusOverlayTone,
} from './UserSpaceStatusOverlay';
import { useWorkspaceScmWizardActivity, WorkspaceScmWizard } from './WorkspaceScmWizard';
import { ThemeChromeIcon } from './shared/ThemeChromeIcon';
import {
  createCodeMirrorThemeCompartment,
  createCodeMirrorThemeExtension,
  reconfigureCodeMirrorTheme,
} from '@/theme/codemirrorTheme';
import { getThemeSnapshot, subscribeToThemeChanges } from '@/theme/themeSnapshot';
import { applyTerminalTheme, readTerminalTheme } from '@/theme/terminalTheme';

interface UserSpacePanelProps {
  currentUser: User;
  userspaceGenerationEnabled?: boolean;
  debugMode?: boolean;
  openWorkspaceRequest?: { workspaceId: string; requestId: number } | null;
  onFullscreenChange?: (fullscreen: boolean) => void;
  onNavigateToTools?: (section?: string) => void;
  onPreviewWarningChange?: (warning: UserSpacePreviewWarning | null) => void;
}

interface WorkspaceChatState {
  hasLive: boolean;
  hasInterrupted: boolean;
}

interface CachedUserSpaceFile {
  content: string;
  updatedAt: string;
  artifactType: UserSpaceArtifactType | null;
  unsupportedMessage?: string;
}

type ShareLinkType = 'named' | 'anonymous' | 'subdomain';

type WorkspaceShareLinkAnalyticsUpdate = Partial<UserSpaceWorkspaceShareLinkStatus> & {
  id: string;
};

function parseWorkspaceShareLinkAnalyticsEvent(
  rawData: string,
): WorkspaceShareLinkAnalyticsUpdate[] {
  try {
    const parsed: unknown = JSON.parse(rawData);
    const links = Array.isArray(parsed)
      ? parsed
      : parsed && typeof parsed === 'object' && Array.isArray((parsed as { links?: unknown }).links)
        ? (parsed as { links: unknown[] }).links
        : [];
    return links.filter(
      (link): link is WorkspaceShareLinkAnalyticsUpdate =>
        Boolean(link) &&
        typeof link === 'object' &&
        typeof (link as { id?: unknown }).id === 'string',
    );
  } catch {
    return [];
  }
}

function mergeWorkspaceShareLinkAnalytics(
  current: UserSpaceWorkspaceShareLinkStatus[],
  updates: WorkspaceShareLinkAnalyticsUpdate[],
): UserSpaceWorkspaceShareLinkStatus[] {
  if (updates.length === 0) {
    return current;
  }
  const updatesById = new Map(updates.map((update) => [update.id, update]));
  return current.map((link) => {
    const update = updatesById.get(link.id);
    return update ? { ...link, ...update } : link;
  });
}

type MountSyncPreviewIntent = 'sync' | 'enable-auto' | 'update-auto-sync-mode';

const DEFAULT_WORKSPACE_CHAT_STATE: WorkspaceChatState = { hasLive: false, hasInterrupted: false };

function isWorkspaceCreateTaskTerminal(phase: UserSpaceWorkspaceCreateTaskPhase): boolean {
  return phase === 'completed' || phase === 'failed';
}

function formatWorkspaceCreateTaskStatus(task: UserSpaceWorkspaceCreateTask | null): string | null {
  if (!task) {
    return null;
  }

  const label = task.workspace_name?.trim() || 'workspace';
  switch (task.phase) {
    case 'queued':
      return `Preparing to create ${label}...`;
    case 'creating_workspace':
      return `Creating ${label}...`;
    case 'bootstrapping_files':
      return `Bootstrapping files for ${label}...`;
    case 'creating_conversation':
      return `Setting up conversation for ${label}...`;
    case 'failed':
      return task.error?.trim() || `Failed to create ${label}.`;
    default:
      return null;
  }
}

function formatWorkspaceCreateTasksStatus(tasks: UserSpaceWorkspaceCreateTask[]): string | null {
  if (tasks.length === 0) {
    return null;
  }
  if (tasks.length === 1) {
    return formatWorkspaceCreateTaskStatus(tasks[0]);
  }

  const queuedCount = tasks.filter((task) => task.phase === 'queued').length;
  return queuedCount > 0
    ? `Creating ${tasks.length} workspaces (${queuedCount} queued)...`
    : `Creating ${tasks.length} workspaces...`;
}

function isWorkspaceDuplicateTaskTerminal(phase: UserSpaceWorkspaceDuplicateTaskPhase): boolean {
  return phase === 'completed' || phase === 'failed';
}

function formatWorkspaceDuplicateTaskStatus(
  task: UserSpaceWorkspaceDuplicateTask | null,
): string | null {
  if (!task) {
    return null;
  }

  const label = task.workspace_name?.trim() || 'workspace';
  switch (task.phase) {
    case 'queued':
      return `Preparing to duplicate ${label}...`;
    case 'creating_workspace':
      return `Creating ${label}...`;
    case 'copying_files':
      return `Copying files into ${label}...`;
    case 'creating_conversation':
      return `Setting up conversation for ${label}...`;
    case 'failed':
      return task.error?.trim() || `Failed to duplicate ${label}.`;
    default:
      return null;
  }
}

function formatWorkspaceDuplicateTasksStatus(
  tasks: UserSpaceWorkspaceDuplicateTask[],
): string | null {
  if (tasks.length === 0) {
    return null;
  }
  if (tasks.length === 1) {
    return formatWorkspaceDuplicateTaskStatus(tasks[0]);
  }

  const queuedCount = tasks.filter((task) => task.phase === 'queued').length;
  return queuedCount > 0
    ? `Duplicating ${tasks.length} workspaces (${queuedCount} queued)...`
    : `Duplicating ${tasks.length} workspaces...`;
}

function normalizeWorkspacePath(value: string): string {
  return value
    .trim()
    .replace(/^\/+|\/+$/g, '')
    .replace(/\/+/g, '/');
}

function normalizeWorkspaceFileListPath(
  value: string,
  workspaceId: string | null | undefined,
): string {
  const normalized = normalizeWorkspacePath(value);
  if (!normalized) return '';
  if (normalized === 'workspace') return '';
  if (normalized.startsWith('workspace/')) return normalized.slice('workspace/'.length);

  if (workspaceId) {
    const workspaceFilesMarker = `workspaces/${workspaceId}/files/`;
    const workspaceFilesIndex = normalized.indexOf(workspaceFilesMarker);
    if (workspaceFilesIndex >= 0) {
      return normalized.slice(workspaceFilesIndex + workspaceFilesMarker.length);
    }
    if (normalized.endsWith(`workspaces/${workspaceId}/files`)) {
      return '';
    }
    const rootfsMarker = `workspaces/${workspaceId}/rootfs/workspace/`;
    const rootfsIndex = normalized.indexOf(rootfsMarker);
    if (rootfsIndex >= 0) {
      return normalized.slice(rootfsIndex + rootfsMarker.length);
    }
    if (normalized.endsWith(`workspaces/${workspaceId}/rootfs/workspace`)) {
      return '';
    }
  }

  return normalized;
}

function normalizeWorkspaceFileListEntries(
  entries: UserSpaceFileInfo[],
  workspaceId: string | null | undefined,
): UserSpaceFileInfo[] {
  return entries
    .map((entry) => ({
      ...entry,
      path: normalizeWorkspaceFileListPath(entry.path, workspaceId),
    }))
    .filter((entry) => entry.path.length > 0);
}

const WORKSPACE_MOUNT_SYNC_MODE_OPTIONS: Array<{
  value: WorkspaceMountSyncMode;
  label: string;
  icon: typeof ArrowRight;
  description: string;
}> = [
  {
    value: 'merge',
    label: 'Merge',
    icon: ArrowLeftRight,
    description: 'Bidirectional merge. Newer files win and nothing is deleted.',
  },
  {
    value: 'source_authoritative',
    label: 'Source',
    icon: ArrowRight,
    description: 'Remote source is authoritative. Target-only files are deleted on sync.',
  },
  {
    value: 'target_authoritative',
    label: 'Target',
    icon: ArrowLeft,
    description: 'Workspace target is authoritative. Source-only files are deleted on sync.',
  },
];

function isDestructiveMountSyncMode(syncMode: WorkspaceMountSyncMode): boolean {
  return syncMode !== 'merge';
}

function isWorkspaceMountSyncCapableSourceType(sourceType?: string | null): boolean {
  return sourceType === 'ssh' || sourceType === 'microsoft_drive' || sourceType === 'google_drive';
}

function getMountSyncModeLabel(syncMode: WorkspaceMountSyncMode): string {
  return (
    WORKSPACE_MOUNT_SYNC_MODE_OPTIONS.find((option) => option.value === syncMode)?.label ?? 'Merge'
  );
}

function getMountSyncModeIcon(syncMode: WorkspaceMountSyncMode): typeof ArrowRight {
  return (
    WORKSPACE_MOUNT_SYNC_MODE_OPTIONS.find((option) => option.value === syncMode)?.icon ??
    ArrowLeftRight
  );
}

function getMountSyncModeDescription(syncMode: WorkspaceMountSyncMode): string {
  return (
    WORKSPACE_MOUNT_SYNC_MODE_OPTIONS.find((option) => option.value === syncMode)?.description ??
    WORKSPACE_MOUNT_SYNC_MODE_OPTIONS[0].description
  );
}

const WORKSPACE_MOUNT_INTERVAL_OPTIONS = [5, 15, 30, 60, 300, 900, 3600, 86400];

function mountIntervalSelectValue(seconds: number | null | undefined): string {
  if (seconds == null) return 'inherit';
  if (WORKSPACE_MOUNT_INTERVAL_OPTIONS.includes(seconds)) return String(seconds);
  return 'custom';
}

function getMountIntervalLabel(seconds: number | null | undefined): string {
  return seconds == null
    ? `Default (${formatMountSyncInterval(MOUNT_SYNC_DEFAULT_SECONDS)})`
    : `Every ${formatMountSyncInterval(seconds)}`;
}

function formatMountSyncProgress(
  mount: Pick<
    WorkspaceMount,
    'sync_progress_files_done' | 'sync_progress_files_total' | 'sync_progress_message'
  >,
): string {
  const done = Math.max(0, mount.sync_progress_files_done ?? 0);
  const total = mount.sync_progress_files_total;
  const countText =
    typeof total === 'number' && total > 0 ? `${done}/${total}` : done > 0 ? `${done}` : '';
  const message = mount.sync_progress_message?.trim();
  if (message && countText) return `${message} (${countText})`;
  if (message) return message;
  if (countText) return `${countText} files`;
  return 'Syncing';
}

function formatMountSyncPreviewPath(path: string): string {
  return path.startsWith('/') ? path : `/${path}`;
}

function isMountBrowserPathEqualOrDescendant(path: string, candidateAncestorPath: string): boolean {
  const normalizedPath = normalizeMountBrowserPath(path);
  const normalizedAncestorPath = normalizeMountBrowserPath(candidateAncestorPath);
  return (
    normalizedPath === normalizedAncestorPath ||
    normalizedPath.startsWith(`${normalizedAncestorPath}/`)
  );
}

function resolveMountDirectoryToCreate(
  selectedBrowserPath: string,
  stagedBrowserPaths: string[],
  toRequestPath: (browserPath: string) => string,
): string | null {
  if (!selectedBrowserPath || stagedBrowserPaths.length === 0) {
    return null;
  }

  const normalizedSelectedPath = normalizeMountBrowserPath(selectedBrowserPath);
  const requiresCreation = stagedBrowserPaths.some((stagedPath) =>
    isMountBrowserPathEqualOrDescendant(normalizedSelectedPath, stagedPath),
  );
  return requiresCreation ? toRequestPath(normalizedSelectedPath) : null;
}

function getMountSourceBrowserStageKey(
  sourceScope: 'global' | 'user',
  mountSourceId: string,
  rootSourcePath: string,
): string {
  return `${sourceScope}::${mountSourceId}::${rootSourcePath}`;
}

function getExpandedFoldersStorageKey(workspaceId: string): string {
  return `userspace:expanded-folders:${workspaceId}`;
}

function fileEntriesFingerprint(entries: UserSpaceFileInfo[]): string {
  return entries.map((e) => `${e.path}:${e.updated_at ?? ''}`).join('\n');
}

/**
 * Compute an aligned side-by-side diff using LCS-based diffLines.
 * Both sides get the same number of lines with blank padding inserted
 * opposite added/deleted hunks so line numbers stay in sync.
 */
const LAST_WORKSPACE_COOKIE_PREFIX = 'userspace_last_workspace_id_';
const LAST_WORKSPACE_COOKIE_MAX_AGE_SECONDS = 60 * 60 * 24 * 365;
const CLOUD_MOUNT_PROVIDERS: readonly UserCloudOAuthProvider[] = [
  'microsoft_drive',
  'google_drive',
];

function isCloudMountProvider(value: string | null | undefined): value is UserCloudOAuthProvider {
  return value === 'microsoft_drive' || value === 'google_drive';
}
const USERSPACE_LAYOUT_COOKIE_PREFIX = 'userspace_layout_';
const USERSPACE_FULLSCREEN_COOKIE_PREFIX = 'userspace_fullscreen_';
const USERSPACE_CODEMIRROR_BASIC_SETUP = {
  lineNumbers: true,
  foldGutter: true,
  bracketMatching: true,
  closeBrackets: true,
  autocompletion: true,
  highlightActiveLine: true,
  indentOnInput: true,
  tabSize: 2,
};
const CHAT_CONTEXT_FILE_CONTENT_MAX_CHARS = 60_000;
const USERSPACE_CHANGED_FILE_STATE_MIN_INTERVAL_MS = 1000;
const USERSPACE_FILE_TREE_POLL_INTERVAL_MS = 5000;
const USERSPACE_FILE_TREE_IDLE_POLL_INTERVAL_MS = 10000;
const USERSPACE_FILE_TREE_MAX_IDLE_POLL_INTERVAL_MS = 15000;
const USERSPACE_FILE_TREE_BACKGROUND_POLL_INTERVAL_MS = 20000;
const USERSPACE_WORKSPACE_BADGE_BACKGROUND_POLL_INTERVAL_MS = 20000;
const USERSPACE_WORKSPACE_CREATE_TASK_POLL_INTERVAL_MS = 1000;
const USERSPACE_WORKSPACE_DELETE_TASK_POLL_INTERVAL_MS = 1000;
const USERSPACE_WORKSPACE_DUPLICATE_TASK_POLL_INTERVAL_MS = 1000;
const USERSPACE_MOUNT_SYNC_POLL_INTERVAL_MS = 1200;
const USERSPACE_RUNTIME_BACKGROUND_POLL_INTERVAL_MS = 30000;
const USERSPACE_BROWSER_AUTH_REFRESH_LEAD_MS = 60_000;
const USERSPACE_BRIDGE_CREDENTIAL_REFRESH_LEAD_MS = 5 * 60_000;
const USERSPACE_BRIDGE_CREDENTIAL_REFRESH_COOLDOWN_MS = 60_000;
const USERSPACE_PREVIEW_LAUNCH_REFRESH_LEAD_MS = 60_000;
const USERSPACE_PREVIEW_LAUNCH_RETRY_DELAYS_MS = [2_000, 5_000, 10_000, 30_000] as const;
const SNAPSHOT_FILE_DIFF_CACHE_MAX_ENTRIES = 20;

const setContextLineHighlightEffect = StateEffect.define<Array<{ from: number }>>();
const clearContextLineHighlightEffect = StateEffect.define<null>();
const contextLineHighlightDecoration = Decoration.line({
  class: 'userspace-context-highlight-line',
});

const contextLineHighlightField = StateField.define<DecorationSet>({
  create() {
    return Decoration.none;
  },
  update(value, transaction) {
    let decorations = value.map(transaction.changes);
    for (const effect of transaction.effects) {
      if (effect.is(setContextLineHighlightEffect)) {
        decorations = Decoration.set(
          effect.value.map(({ from }) => contextLineHighlightDecoration.range(from)),
        );
      } else if (effect.is(clearContextLineHighlightEffect)) {
        decorations = Decoration.none;
      }
    }
    return decorations;
  },
  provide: (field) => EditorView.decorations.from(field),
});

function buildChatContextReferenceId(
  reference: Pick<ChatContextReference, 'path' | 'startLine' | 'endLine' | 'source'>,
): string {
  const range = reference.startLine
    ? `${reference.startLine}-${reference.endLine ?? reference.startLine}`
    : 'file';
  return `${reference.source}:${reference.path}:${range}`;
}

function trimContextContent(content: string): { content: string; truncated: boolean } {
  if (content.length <= CHAT_CONTEXT_FILE_CONTENT_MAX_CHARS) {
    return { content, truncated: false };
  }
  return { content: content.slice(0, CHAT_CONTEXT_FILE_CONTENT_MAX_CHARS), truncated: true };
}

function getLastWorkspaceCookieName(userId: string): string {
  return `${LAST_WORKSPACE_COOKIE_PREFIX}${encodeURIComponent(userId)}`;
}

function getUserSpaceLayoutCookieName(userId: string): string {
  return `${USERSPACE_LAYOUT_COOKIE_PREFIX}${encodeURIComponent(userId)}`;
}

function getUserSpaceFullscreenCookieName(userId: string): string {
  return `${USERSPACE_FULLSCREEN_COOKIE_PREFIX}${encodeURIComponent(userId)}`;
}

function getCookieValue(name: string): string | null {
  const entries = document.cookie ? document.cookie.split('; ') : [];
  for (const entry of entries) {
    const separatorIndex = entry.indexOf('=');
    if (separatorIndex < 0) continue;
    const key = entry.slice(0, separatorIndex);
    if (key !== name) continue;
    const value = entry.slice(separatorIndex + 1);
    try {
      return decodeURIComponent(value);
    } catch {
      return value;
    }
  }
  return null;
}

function setCookieValue(name: string, value: string): void {
  document.cookie = `${name}=${encodeURIComponent(value)}; path=/; max-age=${LAST_WORKSPACE_COOKIE_MAX_AGE_SECONDS}; samesite=lax`;
}

function setSessionCookieValue(name: string, value: string): void {
  document.cookie = `${name}=${encodeURIComponent(value)}; path=/; samesite=lax`;
}

function clearCookieValue(name: string): void {
  document.cookie = `${name}=; path=/; max-age=0; samesite=lax`;
}

function parseUtcTimestamp(value: string): Date | null {
  const normalized = value.trim();
  if (!normalized) {
    return null;
  }

  const hasExplicitTimezone = /(?:Z|[+-]\d{2}:\d{2})$/i.test(normalized);
  const parsed = new Date(hasExplicitTimezone ? normalized : `${normalized}Z`);
  if (Number.isNaN(parsed.getTime())) {
    return null;
  }

  return parsed;
}

function parseUtcTimestampMs(value: string): number {
  return parseUtcTimestamp(value)?.getTime() ?? 0;
}

function formatSnapshotTimestamp(value: string): string {
  const date = parseUtcTimestamp(value);
  if (!date) {
    return value;
  }

  return date.toLocaleString([], {
    month: 'short',
    day: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
  });
}

function getBridgeCredentialRefreshAttemptKey(
  workspaceId: string,
  bridgeStatus: UserSpaceBridgeStatus,
): string {
  return [
    workspaceId,
    bridgeStatus.state,
    bridgeStatus.token_session_id,
    bridgeStatus.current_session_id,
    bridgeStatus.issued_at,
    bridgeStatus.expires_at,
  ].join('::');
}

interface BridgeCredentialAutoRefreshState {
  workspaceId: string;
  lastAttemptedAt: number;
  lastAttemptedKey: string | null;
  lastSuccessfulKey: string | null;
}

function getSnapshotDiffFileKey(snapshotId: string, filePath: string): string {
  return `${snapshotId}:${filePath}`;
}

function getDeterministicBranchColor(seed: string): string {
  let hash = 0;
  for (let i = 0; i < seed.length; i += 1) {
    hash = ((hash << 5) - hash + seed.charCodeAt(i)) | 0;
  }

  const positiveHash = Math.abs(hash);
  const hue = positiveHash % 360;
  const saturation = 62 + ((positiveHash >> 8) % 14);
  const lightness = 50 + ((positiveHash >> 16) % 10);
  return `hsl(${hue} ${saturation}% ${lightness}%)`;
}

interface StoredUserSpaceLayout {
  sidebarWidth: number;
  sidebarCollapsed: boolean;
  leftPaneFraction: number;
  rightPaneCollapsed: boolean;
  editorFraction: number;
  editorChatCollapsedSide: 'before' | 'after' | null;
}

function readStoredUserSpaceLayout(cookieName: string): StoredUserSpaceLayout | null {
  const raw = getCookieValue(cookieName);
  if (!raw) return null;

  try {
    const parsed = JSON.parse(raw) as Partial<StoredUserSpaceLayout>;
    const collapsedSide = parsed.editorChatCollapsedSide;
    return {
      sidebarWidth: typeof parsed.sidebarWidth === 'number' ? parsed.sidebarWidth : 180,
      sidebarCollapsed: Boolean(parsed.sidebarCollapsed),
      leftPaneFraction: typeof parsed.leftPaneFraction === 'number' ? parsed.leftPaneFraction : 0.5,
      rightPaneCollapsed: Boolean(parsed.rightPaneCollapsed),
      editorFraction: typeof parsed.editorFraction === 'number' ? parsed.editorFraction : 0.6,
      editorChatCollapsedSide:
        collapsedSide === 'before' || collapsedSide === 'after' ? collapsedSide : null,
    };
  } catch {
    return null;
  }
}

function readStoredUserSpaceFullscreen(cookieName: string): boolean {
  const raw = getCookieValue(cookieName);
  if (!raw) return false;

  const normalized = raw.trim().toLowerCase();
  return normalized === '1' || normalized === 'true';
}

function clampNumber(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

// Collapsed layouts drop the hidden pane's track entirely so the grid gap does not
// leave an extra gutter beside the 16px collapsed handle (matching ChatPanel's flex sashes).
function getMainSplitGridTemplate(fraction: number): string {
  if (fraction >= 1) return 'minmax(0, 1fr) 16px';
  if (fraction <= 0) return '16px minmax(0, 1fr)';
  return `minmax(0, ${fraction}fr) 4px minmax(0, ${1 - fraction}fr)`;
}

export function resolveAbsolutePaneFraction(
  nextPercent: number,
  collapseSide: 'before' | 'after' = 'after',
): number {
  if (nextPercent <= 0) {
    return collapseSide === 'before' ? 0 : 1;
  }
  return Math.min(0.9, Math.max(0.1, nextPercent / 100));
}

function extractApiErrorDetail(payload: string): string | null {
  const normalized = payload.trim();
  if (!normalized) return null;

  try {
    const parsed = JSON.parse(normalized) as { detail?: unknown };
    const detail = parsed?.detail;
    if (typeof detail === 'string' && detail.trim()) {
      return detail.trim();
    }
  } catch {
    // Ignore parse errors and try regex fallback.
  }

  const detailMatch = normalized.match(/"detail"\s*:\s*"((?:\\.|[^"\\])*)"/);
  if (detailMatch?.[1]) {
    try {
      return JSON.parse(`"${detailMatch[1]}"`).trim();
    } catch {
      return detailMatch[1].replace(/\\"/g, '"').trim();
    }
  }

  return null;
}

function formatUserSpaceErrorMessage(rawError: string | null): string | null {
  if (!rawError) return null;
  const normalized = rawError.trim();
  if (!normalized) return null;

  const payloadMatch = normalized.match(/^(.*?):\s*(\{[\s\S]*\})\s*$/);
  if (payloadMatch) {
    const prefix = payloadMatch[1].trim();
    const detail = extractApiErrorDetail(payloadMatch[2]);
    if (detail) {
      return `${prefix}: ${detail}`;
    }
  }

  const directDetail = extractApiErrorDetail(normalized);
  if (directDetail) {
    return directDetail;
  }

  return normalized;
}

function getUnsupportedEditorFileMessage(error: unknown): string | null {
  if (!(error instanceof ApiError) || error.status !== 415) {
    return null;
  }

  return (
    formatUserSpaceErrorMessage(error.detail ?? error.message) ??
    'This file cannot be opened in the text editor.'
  );
}

function getApiErrorMessage(error: unknown, fallback: string): string {
  if (error instanceof ApiError) {
    return formatUserSpaceErrorMessage(error.detail ?? error.message) ?? fallback;
  }
  if (error instanceof Error) {
    return formatUserSpaceErrorMessage(error.message) ?? fallback;
  }
  return fallback;
}

function sortWorkspaceAgentGrants(grants: WorkspaceAgentGrant[]): WorkspaceAgentGrant[] {
  return [...grants].sort((left, right) => {
    const leftLabel =
      left.target_workspace_name?.trim() ||
      left.target_workspace_id ||
      left.source_workspace_name?.trim() ||
      left.source_workspace_id;
    const rightLabel =
      right.target_workspace_name?.trim() ||
      right.target_workspace_id ||
      right.source_workspace_name?.trim() ||
      right.source_workspace_id;
    return leftLabel.localeCompare(rightLabel);
  });
}

function getWorkspaceRoleForUser(workspace: UserSpaceWorkspace, user: User): WorkspaceRole {
  if (workspace.owner_user_id === user.id) return 'owner';
  if (user.role === 'admin') return 'owner';
  return workspace.members.find((member) => member.user_id === user.id)?.role ?? 'viewer';
}

function canEditUserSpaceWorkspace(workspace: UserSpaceWorkspace, user: User): boolean {
  const role = getWorkspaceRoleForUser(workspace, user);
  return role === 'owner' || role === 'editor';
}

export function getWorkspaceToolStatusBadgeForState(
  state: ReturnType<typeof getUserSpaceToolWorkspaceWriteState>,
): ToolSelectorStatusBadge | null {
  if (state === 'enabled') {
    return {
      label: 'WORKSPACE WRITE',
      tone: 'warning',
      scope: 'workspace',
      title: 'Workspace write enabled for this workspace',
    };
  }
  if (state === 'eligible') {
    return {
      label: 'WORKSPACE READ',
      tone: 'read',
      scope: 'workspace',
      title: 'Selected for this workspace with read access.',
    };
  }
  return null;
}

export function getWorkspaceToolReadOnlyDescription(
  isAdmin: boolean,
  toolId: string,
  onNavigateToTools?: (section?: string) => void,
  isAclRestricted = false,
): ReactNode {
  if (isAclRestricted) {
    return 'This workspace only has Read access to this tool via its access policy. Ask an admin to grant Read+Write before enabling workspace writes.';
  }

  if (!isAdmin) {
    return 'Ask an admin to enable "Allow Write Operations" for this tool in Settings > Tools.';
  }

  return (
    <>
      Enable &quot;Allow Write Operations&quot; for this tool in{' '}
      <a
        href="?view=tools"
        className="btn-link"
        onClick={(event) => {
          event.preventDefault();
          event.stopPropagation();
          onNavigateToTools?.(`tool:${toolId}`);
        }}
      >
        Settings &gt; Tools
      </a>
      .
    </>
  );
}

function readDismissedOnboardingCookie(): Set<string> {
  const raw = getCookieValue('agent_onboarding_dismissed');
  if (!raw) return new Set();
  return new Set(raw.split(',').filter(Boolean));
}

function writeDismissedOnboardingCookie(ids: Set<string>): void {
  setSessionCookieValue('agent_onboarding_dismissed', [...ids].join(','));
}

function getEditorDocumentOwner(workspaceId: string, filePath: string): string {
  return JSON.stringify([workspaceId, filePath]);
}

export function UserSpacePanel({
  currentUser,
  userspaceGenerationEnabled = false,
  debugMode = false,
  openWorkspaceRequest = null,
  onFullscreenChange,
  onNavigateToTools,
  onPreviewWarningChange,
}: UserSpacePanelProps) {
  const [toasts, toast] = useToast();
  const previewEntryPath = 'dashboard/main.ts';
  const [workspaces, setWorkspaces] = useState<UserSpaceWorkspace[]>([]);
  const [workspacesTotal, setWorkspacesTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [workspaceListError, setWorkspaceListError] = useState<string | null>(null);
  const [focusAfterWorkspaceRetry, setFocusAfterWorkspaceRetry] = useState(false);
  useEffect(() => {
    if (workspaces.length > 0) setWorkspaceListError(null);
  }, [workspaces.length]);
  const [previewLaunchError, setPreviewLaunchError] = useState<string | null>(null);
  const [_success, setSuccess] = useState<string | null>(null);
  const [dismissedLiveDataWarningSignature, setDismissedLiveDataWarningSignature] = useState<
    string | null
  >(null);
  const [dismissedErrorSignature, setDismissedErrorSignature] = useState<string | null>(null);

  const [activeWorkspaceId, setActiveWorkspaceId] = useState<string | null>(null);
  const [showAccountCodingAgentConnectModal, setShowAccountCodingAgentConnectModal] =
    useState(false);
  const [activeWorkspaceConversationId, setActiveWorkspaceConversationId] = useState<string | null>(
    null,
  );
  const [activeWorkspaceChatSnapshot, setActiveWorkspaceChatSnapshot] =
    useState<WorkspaceChatStateResponse | null>(null);
  const [workspaceChatStates, setWorkspaceChatStates] = useState<
    Record<string, WorkspaceChatState>
  >({});
  const [fileBrowserEntries, setFileBrowserEntries] = useState<UserSpaceFileInfo[]>([]);
  const [files, setFiles] = useState<UserSpaceFileInfo[]>([]);
  const [snapshots, setSnapshots] = useState<UserSpaceSnapshot[]>([]);
  const [snapshotBranches, setSnapshotBranches] = useState<UserSpaceSnapshotBranch[]>([]);
  const [currentSnapshotId, setCurrentSnapshotId] = useState<string | null>(null);
  const [currentSnapshotBranchId, setCurrentSnapshotBranchId] = useState<string | null>(null);
  const [renamingSnapshotId, setRenamingSnapshotId] = useState<string | null>(null);
  const [snapshotEditValue, setSnapshotEditValue] = useState('');
  const [savingSnapshotRename, setSavingSnapshotRename] = useState(false);
  const [deletingSnapshotId, setDeletingSnapshotId] = useState<string | null>(null);
  const [deleteConfirmSnapshotId, setDeleteConfirmSnapshotId] = useState<string | null>(null);
  const [navigatingSnapshots, setNavigatingSnapshots] = useState(false);
  const [restoringSnapshotId, setRestoringSnapshotId] = useState<string | null>(null);
  const [branchRestoreSnapshotId, setBranchRestoreSnapshotId] = useState<string | null>(null);
  const [linkedSnapshotRestoreId, setLinkedSnapshotRestoreId] = useState<string | null>(null);
  const [linkedSnapshotRestoreBusy, setLinkedSnapshotRestoreBusy] = useState(false);
  const [snapshotNavigationTarget, setSnapshotNavigationTarget] = useState<{
    workspaceId: string;
    snapshotId: string;
  } | null>(null);
  const [snapshotNavigationNotice, setSnapshotNavigationNotice] = useState<string | null>(null);
  const [availableTools, setAvailableTools] = useState<UserSpaceAvailableTool[]>([]);
  const [toolGroups, setToolGroups] = useState<ToolGroupInfo[]>([]);
  const [workspaceBuiltInToolControls, setWorkspaceBuiltInToolControls] =
    useState<WorkspaceBuiltInToolControls | null>(null);
  const [pendingWorkspaceToolSelection, setPendingWorkspaceToolSelection] = useState<{
    workspaceId: string;
    selection: UserSpaceToolSelection;
  } | null>(null);
  const [savingWorkspaceToolOptions, setSavingWorkspaceToolOptions] = useState(false);
  const workspaceToolSelectionSaveTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const workspaceToolSelectionSaveSeqRef = useRef(0);

  const [selectedFilePath, setSelectedFilePath] = useState<string>('dashboard/main.ts');
  const [fileContent, setFileContent] = useState<string>('');
  const [fileContentOwner, setFileContentOwner] = useState<string | null>(null);
  const [fileDirty, setFileDirty] = useState(false);
  const [selectedFileArtifactType, setSelectedFileArtifactType] =
    useState<UserSpaceArtifactType | null>(null);
  const [fileContentCache, setFileContentCache] = useState<Record<string, CachedUserSpaceFile>>({});
  const [selectedFileUnsupportedMessage, setSelectedFileUnsupportedMessage] = useState<
    string | null
  >(null);
  const [previewLiveDataConnections, setPreviewLiveDataConnections] = useState<
    UserSpaceLiveDataConnection[]
  >([]);
  const [previewExecuting, setPreviewExecuting] = useState(false);
  const [previewNetworkActivity, setPreviewNetworkActivity] = useState(false);
  const [previewRefreshCounter, setPreviewRefreshCounter] = useState(0);
  const lastPreviewSessionExpiredRefreshRef = useRef<number>(0);
  const lastLiveDataTimeoutToastRef = useRef<string>('');
  const [previewFrameUrl, setPreviewFrameUrl] = useState<string | null>(null);
  const [chatContextReferencePaths, setChatContextReferencePaths] = useState<Set<string>>(
    new Set(),
  );
  const [previewOrigin, setPreviewOrigin] = useState<string | null>(null);
  const [previewAuthorizationPending, setPreviewAuthorizationPending] = useState(false);
  const [previewNotice, setPreviewNotice] = useState<{
    id: number;
    message: string;
    tone?: Exclude<UserSpaceStatusOverlayTone, 'status'>;
  } | null>(null);
  const [runtimeStatus, setRuntimeStatus] = useState<UserSpaceRuntimeStatusResponse | null>(null);
  const [runtimeBusy, setRuntimeBusy] = useState(false);
  const [refreshingBridgeCredentials, setRefreshingBridgeCredentials] = useState(false);
  const [activeRightTab, setActiveRightTab] = useState<'preview' | 'console'>('preview');
  const [collabReadOnly, setCollabReadOnly] = useState(false);
  const [collabVersion, setCollabVersion] = useState(0);
  const [collabPresenceCount, setCollabPresenceCount] = useState(0);
  const [collabPresenceUsers, setCollabPresenceUsers] = useState<UserSpaceCollabPresenceUser[]>([]);
  const currentDocumentOwner =
    activeWorkspaceId && selectedFilePath
      ? getEditorDocumentOwner(activeWorkspaceId, selectedFilePath)
      : null;
  const fileContentRef = useRef(fileContent);
  const fileContentOwnerRef = useRef(fileContentOwner);
  const collabUnsentEditRef = useRef(false);
  const setEditorDocument = useCallback((owner: string | null, content: string) => {
    fileContentOwnerRef.current = owner;
    fileContentRef.current = content;
    collabUnsentEditRef.current = false;
    setFileContentOwner(owner);
    setFileContent(content);
  }, []);
  const [collabPresenceLoading, setCollabPresenceLoading] = useState(false);
  const [collabPresenceError, setCollabPresenceError] = useState<string | null>(null);
  const collabPresenceWorkspaceRef = useRef<string | null>(null);
  const collabPresenceRequestRef = useRef(0);
  const codeMirrorViewRef = useRef<EditorView | null>(null);
  const activeSelectionContextIdRef = useRef<string | null>(null);
  const activeSelectionResetTimerRef = useRef<number | null>(null);
  // The chat composer registers its caret-inserter here so editor selections
  // and file actions can weave reference chips into the message in place.
  const insertContextReferenceRef = useRef<((reference: ChatContextReference) => void) | null>(
    null,
  );
  const [collabReconnectNonce, setCollabReconnectNonce] = useState(0);
  const [workspaceEventsReconnectNonce, setWorkspaceEventsReconnectNonce] = useState(0);
  const [terminalReadOnly, setTerminalReadOnly] = useState(false);
  const [terminalReconnectNonce, setTerminalReconnectNonce] = useState(0);
  const [isPageVisible, setIsPageVisible] = useState(
    typeof document === 'undefined' ? true : document.visibilityState !== 'hidden',
  );
  const [creatingWorkspaceTasks, setCreatingWorkspaceTasks] = useState<
    Record<string, UserSpaceWorkspaceCreateTask>
  >({});
  const creatingWorkspaceTasksRef = useRef<Record<string, UserSpaceWorkspaceCreateTask>>({});
  const [deletingWorkspaceTasks, setDeletingWorkspaceTasks] = useState<
    Record<string, UserSpaceWorkspaceDeleteTask>
  >({});
  const deletingWorkspaceTasksRef = useRef<Record<string, UserSpaceWorkspaceDeleteTask>>({});
  const [duplicatingWorkspaceTasks, setDuplicatingWorkspaceTasks] = useState<
    Record<string, UserSpaceWorkspaceDuplicateTask>
  >({});
  const duplicatingWorkspaceTasksRef = useRef<Record<string, UserSpaceWorkspaceDuplicateTask>>({});
  const [sharingWorkspace, setSharingWorkspace] = useState(false);
  const [shareLinkType, setShareLinkType] = useState<ShareLinkType>('anonymous');
  const [showShareModal, setShowShareModal] = useState(false);
  const [shareLinks, setShareLinks] = useState<UserSpaceWorkspaceShareLinkStatus[]>([]);
  const [selectedShareId, setSelectedShareId] = useState<string | null>(null);
  const [shareLinkStatus, setShareLinkStatus] = useState<UserSpaceWorkspaceShareLinkStatus | null>(
    null,
  );
  const [loadingShareStatus, setLoadingShareStatus] = useState(false);
  const [deletingSelectedShareLink, setDeletingSelectedShareLink] = useState(false);
  const [shareSlugDraft, setShareSlugDraft] = useState('');
  const [checkingShareSlug, setCheckingShareSlug] = useState(false);
  const [shareSlugAvailable, setShareSlugAvailable] = useState<boolean | null>(null);
  const [shareSlugEdited, setShareSlugEdited] = useState(false);
  const [shareAccessMode, setShareAccessMode] = useState<UserSpaceShareAccessMode>('token');
  const [sharePasswordDraft, setSharePasswordDraft] = useState('');
  const [shareSelectedUserIdsDraft, setShareSelectedUserIdsDraft] = useState<string[]>([]);
  const [shareSelectedLdapGroupsDraft, setShareSelectedLdapGroupsDraft] = useState<string[]>([]);
  const [shareLdapGroupDraft, setShareLdapGroupDraft] = useState('');
  const [ldapDiscoveredGroups, setLdapDiscoveredGroups] = useState<LdapGroup[]>([]);
  const [loadingLdapGroups, setLoadingLdapGroups] = useState(false);
  const [savingShareAccess, setSavingShareAccess] = useState(false);
  const [savingShareLabel, setSavingShareLabel] = useState(false);
  const shareSlugCheckRequestRef = useRef(0);
  const [isFullscreen, setIsFullscreen] = useState(false);

  const toggleFullscreen = useCallback(() => {
    const next = !isFullscreen;
    setIsFullscreen(next);
    onFullscreenChange?.(next);
  }, [isFullscreen, onFullscreenChange]);
  const [savingTreeFile, setSavingTreeFile] = useState<string | null>(null);
  const [creatingSnapshot, setCreatingSnapshot] = useState(false);
  // Per-file changed tracking: files marked changed since last snapshot baseline.
  // A file is "changed" when the user edits it in the editor.
  // A file is "acknowledged" when the user clicks the per-file Save in the tree.
  // All markers reset on snapshot create/restore.
  const [changedFiles, setChangedFiles] = useState<Set<string>>(new Set());
  const [acknowledgedFiles, setAcknowledgedFiles] = useState<Set<string>>(new Set());
  const [savingWorkspaceTools, setSavingWorkspaceTools] = useState(false);
  const [workspaceToolFocusRequest, setWorkspaceToolFocusRequest] =
    useState<ToolSelectorFocusRequest | null>(null);
  const [deleteConfirmFileId, setDeleteConfirmFileId] = useState<string | null>(null);
  const [deleteConfirmFolderPath, setDeleteConfirmFolderPath] = useState<string | null>(null);
  const [newFileName, setNewFileName] = useState<string | null>(null);
  const [newFileParentPath, setNewFileParentPath] = useState<string>('');
  const [renamingFilePath, setRenamingFilePath] = useState<string | null>(null);
  const [renamingFolderPath, setRenamingFolderPath] = useState<string | null>(null);
  const [renameValue, setRenameValue] = useState('');
  const [expandedFolders, setExpandedFolders] = useState<Set<string>>(new Set());
  const [deleteConfirmWorkspaceId, setDeleteConfirmWorkspaceId] = useState<string | null>(null);
  const [isWorkspaceMenuOpen, setIsWorkspaceMenuOpen] = useState(false);
  const [workspaceDropdownPosition, setWorkspaceDropdownPosition] = useState<{
    top: number;
    left: number;
  } | null>(null);
  const [workspacePickerSearch, setWorkspacePickerSearch] = useState('');
  const workspacePickerSearchInputRef = useRef<HTMLInputElement>(null);
  const [showMembersModal, setShowMembersModal] = useState(false);
  const [showAgentAccessModal, setShowAgentAccessModal] = useState(false);
  const [agentAccessOpenRequest, setAgentAccessOpenRequest] = useState<{
    requestId: number;
    tabId: 'coding-agent-setup';
  } | null>(null);
  const [agentSelectionRequest, setAgentSelectionRequest] =
    useState<CodingAgentSelectionRequest | null>(null);
  const [dismissedOnboardingIds, setDismissedOnboardingIds] = useState<Set<string>>(
    readDismissedOnboardingCookie,
  );
  const [showAdminWorkspacesModal, setShowAdminWorkspacesModal] = useState(false);
  const [allUsers, setAllUsers] = useState<UserDirectoryEntry[]>([]);
  const [pendingMembers, setPendingMembers] = useState<UserSpaceWorkspaceMember[]>([]);
  const [savingMembers, setSavingMembers] = useState(false);
  const [agentGrants, setAgentGrants] = useState<WorkspaceAgentGrant[]>([]);
  const [agentGrantWorkspaces, setAgentGrantWorkspaces] = useState<UserSpaceWorkspace[]>([]);
  const [agentGrantsLoading, setAgentGrantsLoading] = useState(false);
  const [savingAgentGrantTargetId, setSavingAgentGrantTargetId] = useState<string | null>(null);
  const [revokingAgentGrantTargetId, setRevokingAgentGrantTargetId] = useState<string | null>(null);
  const [showEnvVarsModal, setShowEnvVarsModal] = useState(false);
  const [envVars, setEnvVars] = useState<UserSpaceWorkspaceEnvVar[]>([]);
  const [envVarsLoading, setEnvVarsLoading] = useState(false);
  const [objectStorageConfig, setObjectStorageConfig] =
    useState<UserSpaceObjectStorageConfig | null>(null);
  const [objectStorageLoading, setObjectStorageLoading] = useState(false);
  const [savingEnvVar, setSavingEnvVar] = useState(false);
  const [showMountsModal, setShowMountsModal] = useState(false);
  const [mountsModalTab, setMountsModalTab] = useState<'mounts' | 'object-storage'>('mounts');
  const [showScmWizard, setShowScmWizard] = useState(false);
  const [mounts, setMounts] = useState<WorkspaceMount[]>([]);
  const [mountsLoading, setMountsLoading] = useState(false);
  const [mountableSources, setMountableSources] = useState<MountableSource[]>([]);
  const [cloudProviderStatuses, setCloudProviderStatuses] = useState<CloudOAuthProviderStatus[]>(
    [],
  );
  const [cloudOAuthAccounts, setCloudOAuthAccounts] = useState<UserCloudOAuthAccount[]>([]);
  const [personalMountSources, setPersonalMountSources] = useState<UserspaceMountSource[]>([]);
  const [globalCloudMountSources, setGlobalCloudMountSources] = useState<UserspaceMountSource[]>(
    [],
  );
  const [savingCloudProvider, setSavingCloudProvider] = useState<UserCloudOAuthProvider | null>(
    null,
  );
  const [deletingCloudAccountId, setDeletingCloudAccountId] = useState<string | null>(null);
  const [createMountSourceId, setCreateMountSourceId] = useState('');
  const [createMountSourceScope, setCreateMountSourceScope] = useState<'global' | 'user'>('global');
  const [createMountSourcePath, setCreateMountSourcePath] = useState('');
  const [createMountRootSourcePath, setCreateMountRootSourcePath] = useState('');
  const [createMountBrowserPath, setCreateMountBrowserPath] = useState('');
  const [createMountTargetBrowserPath, setCreateMountTargetBrowserPath] = useState('');
  const [createMountTargetPath, setCreateMountTargetPath] = useState('');
  const [createMountStagedSourceDirectories, setCreateMountStagedSourceDirectories] = useState<
    Record<string, string[]>
  >({});
  const [createMountStagedTargetDirectories, setCreateMountStagedTargetDirectories] = useState<
    string[]
  >([]);
  const [createMountDescription, setCreateMountDescription] = useState('');
  const [createMountSyncMode, setCreateMountSyncMode] = useState<WorkspaceMountSyncMode>('merge');
  const [createMountSyncIntervalSeconds, setCreateMountSyncIntervalSeconds] = useState<
    number | null
  >(null);
  const [createMountSyncStartMinute, setCreateMountSyncStartMinute] = useState<number | null>(null);
  const [createMountSyncTimezone, setCreateMountSyncTimezone] = useState<string | null>(null);
  const [createMountActiveSourceTab, setCreateMountActiveSourceTab] = useState('');
  const [createMountBrowserPathDisplayMap, setCreateMountBrowserPathDisplayMap] =
    useState<BrowserPathDisplayMap>(createBrowserPathDisplayMap());
  const [savingMount, setSavingMount] = useState(false);
  const [deletingMountId, setDeletingMountId] = useState<string | null>(null);

  const [syncingMountId, setSyncingMountId] = useState<string | null>(null);
  const [previewingMountId, setPreviewingMountId] = useState<string | null>(null);
  const [mountSyncPreview, setMountSyncPreview] =
    useState<WorkspaceMountSyncPreviewResponse | null>(null);
  const [mountSyncPreviewMount, setMountSyncPreviewMount] = useState<WorkspaceMount | null>(null);
  const [mountSyncPreviewIntent, setMountSyncPreviewIntent] =
    useState<MountSyncPreviewIntent | null>(null);
  const [mountSyncPreviewNextSyncMode, setMountSyncPreviewNextSyncMode] =
    useState<WorkspaceMountSyncMode | null>(null);
  const [expandedSyncModeInfo, setExpandedSyncModeInfo] = useState<{
    id: string | null;
    mode: 'hover' | 'pinned';
  } | null>(null);
  const [expandedMountIntervalMenuId, setExpandedMountIntervalMenuId] = useState<string | null>(
    null,
  );
  const [mountIntervalMenuRect, setMountIntervalMenuRect] = useState<{
    top: number;
    left: number;
  } | null>(null);
  const [savingMountWatchId, setSavingMountWatchId] = useState<string | null>(null);
  const [savingMountIntervalId, setSavingMountIntervalId] = useState<string | null>(null);
  const [editingMountDescriptionId, setEditingMountDescriptionId] = useState<string | null>(null);
  const [editingMountDescriptionDraft, setEditingMountDescriptionDraft] = useState('');
  const [savingMountDescriptionId, setSavingMountDescriptionId] = useState<string | null>(null);
  const [showToolPicker, setShowToolPicker] = useState(false);
  const [showSnapshots, setShowSnapshots] = useState(false);
  const [showStaleBranches, setShowStaleBranches] = useState(false);
  const [snapshotsLoadedForWorkspace, setSnapshotsLoadedForWorkspace] = useState<string | null>(
    null,
  );
  const [expandedSnapshotIds, setExpandedSnapshotIds] = useState<Set<string>>(new Set());
  const [snapshotsListHeight, setSnapshotsListHeight] = useState(280);
  const [snapshotDiffSummaries, setSnapshotDiffSummaries] = useState<
    Record<string, UserSpaceSnapshotDiffSummary>
  >({});
  const snapshotDiffSummariesRef = useRef(snapshotDiffSummaries);
  snapshotDiffSummariesRef.current = snapshotDiffSummaries;

  const { refresh: refreshAvailableModels, awaitReady: awaitAvailableModelsReady } =
    useAvailableModels();
  const [loadingSnapshotDiffSummaryIds, setLoadingSnapshotDiffSummaryIds] = useState<
    Record<string, boolean>
  >({});
  const [snapshotDiffSummaryErrors, setSnapshotDiffSummaryErrors] = useState<
    Record<string, string>
  >({});
  const snapshotFileDiffCacheRef = useRef<Map<string, UserSpaceSnapshotFileDiff>>(new Map());
  const [activeSnapshotFileDiff, setActiveSnapshotFileDiff] =
    useState<UserSpaceSnapshotFileDiff | null>(null);
  const [activeSnapshotFileDiffKey, setActiveSnapshotFileDiffKey] = useState<string | null>(null);
  const [activeSnapshotFileDiffLoading, setActiveSnapshotFileDiffLoading] = useState(false);
  const [activeSnapshotFileDiffError, setActiveSnapshotFileDiffError] = useState<string | null>(
    null,
  );
  const [activeSnapshotFileDiffTitle, setActiveSnapshotFileDiffTitle] = useState('Snapshot Diff');
  const [activeSnapshotFileDiffBeforeLabel, setActiveSnapshotFileDiffBeforeLabel] =
    useState('Snapshot');
  const [activeSnapshotFileDiffAfterLabel, setActiveSnapshotFileDiffAfterLabel] =
    useState('Current Workspace');

  const toolPickerRef = useRef<HTMLDivElement>(null);
  const workspaceToolFocusRequestIdRef = useRef(0);
  const workspaceDropdownRef = useRef<HTMLDivElement>(null);
  const selectedFilePathRef = useRef(selectedFilePath);
  const treeFileHoverSuppressRef = useRef<string | null>(null);
  const fileContentCacheRef = useRef(fileContentCache);
  const filesWorkspaceIdRef = useRef<string | null>(null);
  const activeWorkspaceIdRef = useRef<string | null>(activeWorkspaceId);
  const agentAccessRequestIdRef = useRef(0);
  const agentAccessLoadRequestIdRef = useRef(0);
  const agentAccessButtonRef = useRef<HTMLButtonElement | null>(null);
  const agentAccessLaunchTriggerRef = useRef<HTMLElement | null>(null);
  const activeWorkspaceConversationIdRef = useRef<string | null>(activeWorkspaceConversationId);
  const loadWorkspaceDataRequestIdRef = useRef(0);
  const loadChangedFileStateRequestIdRef = useRef(0);
  const loadRuntimeStatusRequestIdRef = useRef(0);
  const previewLaunchRequestIdRef = useRef(0);
  const snapshotDiffSummaryRequestIdsRef = useRef<Record<string, number>>({});
  const snapshotFileDiffRequestIdRef = useRef(0);
  const snapshotRowRefs = useRef<Map<string, HTMLDivElement>>(new Map());
  const focusedSnapshotNavigationTargetRef = useRef<string | null>(null);
  const fileDirtyRef = useRef(false);
  const selectedFileLoadRequestIdRef = useRef(0);
  const selectedFileLoadInFlightRef = useRef<string | null>(null);
  const changedFileStateInFlightRef = useRef(false);
  const changedFileStateLastStartedAtRef = useRef(0);
  const changedFileStatePendingWorkspaceIdRef = useRef<string | null>(null);
  const changedFileStateGuardTimerRef = useRef<number | null>(null);
  const collabSocketRef = useRef<WebSocket | null>(null);
  const collabReconnectTimerRef = useRef<number | null>(null);
  const collabReconnectAttemptsRef = useRef(0);
  const workspaceEventsReconnectTimerRef = useRef<number | null>(null);
  const loadWorkspaceDataDebounceRef = useRef<number | null>(null);
  const loadChangedFileStateDebounceRef = useRef<number | null>(null);
  const refreshRuntimeStatusInflightRef = useRef(false);
  const fileBrowserEntriesRef = useRef<UserSpaceFileInfo[]>([]);
  const terminalSocketRef = useRef<WebSocket | null>(null);
  const terminalReconnectTimerRef = useRef<number | null>(null);
  const terminalReadOnlyRef = useRef(false);
  const terminalContainerRef = useRef<HTMLDivElement | null>(null);
  const terminalRef = useRef<XTerm | null>(null);
  const terminalFitRef = useRef<FitAddon | null>(null);
  const terminalResizeObserverRef = useRef<ResizeObserver | null>(null);
  const browserSurfaceAuthExpiryRef = useRef<Partial<Record<UserSpaceBrowserSurface, number>>>({});
  const previewLaunchExpiresAtMsRef = useRef(0);
  const previousRuntimeDisplayStateRef = useRef<string | null>(null);
  const bridgeCredentialAutoRefreshStateRef = useRef<BridgeCredentialAutoRefreshState | null>(null);
  const refreshRuntimeStatusPendingRef = useRef(false);
  const refreshRuntimeStatusPendingIncludeRef = useRef<boolean>(true);
  const latestQueuedWorkspaceCreateTaskIdRef = useRef<string | null>(null);
  const workspacesRef = useRef(workspaces);
  const lastWorkspaceCookieNameRef = useRef('');
  const lastWorkspaceCookieName = useMemo(
    () => getLastWorkspaceCookieName(currentUser.id),
    [currentUser.id],
  );
  const userSpaceLayoutCookieName = useMemo(
    () => getUserSpaceLayoutCookieName(currentUser.id),
    [currentUser.id],
  );
  const userSpaceFullscreenCookieName = useMemo(
    () => getUserSpaceFullscreenCookieName(currentUser.id),
    [currentUser.id],
  );

  useEffect(() => {
    if (!expandedMountIntervalMenuId) {
      return;
    }
    const expandedMount = mounts.find((mount) => mount.id === expandedMountIntervalMenuId);
    if (!expandedMount || !expandedMount.auto_sync_enabled) {
      setExpandedMountIntervalMenuId(null);
    }
  }, [expandedMountIntervalMenuId, mounts]);

  const authorizeBrowserSurfaces = useCallback(
    async (
      workspaceId: string,
      surfaces: UserSpaceBrowserSurface[],
      options?: { force?: boolean },
    ) => {
      const force = options?.force === true;
      const uniqueSurfaces = Array.from(new Set(surfaces));
      const now = Date.now();
      const surfacesToAuthorize = force
        ? uniqueSurfaces
        : uniqueSurfaces.filter((surface) => {
            const expiresAtMs = browserSurfaceAuthExpiryRef.current[surface] ?? 0;
            return expiresAtMs <= now + USERSPACE_BROWSER_AUTH_REFRESH_LEAD_MS;
          });

      if (surfacesToAuthorize.length === 0) {
        return;
      }

      const response = await api.authorizeUserSpaceBrowserSurfaces(
        workspaceId,
        surfacesToAuthorize,
      );
      for (const authorization of response.authorizations) {
        browserSurfaceAuthExpiryRef.current[authorization.surface] = parseUtcTimestampMs(
          authorization.expires_at,
        );
      }
    },
    [],
  );

  const launchPreviewSurface = useCallback(
    async (
      workspaceId: string,
      options?: {
        clearOnError?: boolean;
        keepAuthorizationPendingOnError?: boolean;
        updateFrameUrl?: boolean;
      },
    ): Promise<string> => {
      const requestId = ++previewLaunchRequestIdRef.current;
      const clearOnError = options?.clearOnError !== false;
      const keepAuthorizationPendingOnError = options?.keepAuthorizationPendingOnError === true;
      // updateFrameUrl=false is used by routine session-warming refreshes so we
      // mint a fresh bootstrap grant (preview cookie) without changing the
      // iframe `src`/key, which would remount the iframe and destroy any
      // in-flight live-data executions inside the running workspace app.
      const updateFrameUrl = options?.updateFrameUrl !== false;
      let succeeded = false;
      const isCurrentRequest = () =>
        requestId === previewLaunchRequestIdRef.current &&
        activeWorkspaceIdRef.current === workspaceId;

      if (isCurrentRequest() && updateFrameUrl) {
        setPreviewAuthorizationPending(true);
      }

      try {
        const response = await api.launchUserSpacePreview(workspaceId, {
          path: '/',
          parent_origin: window.location.origin,
        });
        if (!isCurrentRequest()) {
          return '';
        }
        previewLaunchExpiresAtMsRef.current = parseUtcTimestampMs(response.expires_at);
        if (updateFrameUrl) {
          setPreviewFrameUrl(response.preview_url);
          setPreviewOrigin(response.preview_origin);
        }
        onPreviewWarningChange?.(response.preview_warning ?? null);
        succeeded = true;
        return response.preview_url;
      } catch (err) {
        previewLaunchExpiresAtMsRef.current = 0;
        if (clearOnError && updateFrameUrl && isCurrentRequest()) {
          setPreviewFrameUrl(null);
          setPreviewOrigin(null);
        }
        throw err;
      } finally {
        if (
          isCurrentRequest() &&
          updateFrameUrl &&
          (succeeded || !keepAuthorizationPendingOnError)
        ) {
          setPreviewAuthorizationPending(false);
        }
      }
    },
    [onPreviewWarningChange],
  );

  const handleSelectPreviewTab = useCallback(() => {
    if (activeRightTab === 'preview') {
      return;
    }

    setActiveRightTab('preview');
    if (!activeWorkspaceId) {
      return;
    }

    // Reopening Preview remounts the iframe. The bootstrap URL is single-use,
    // so always mint a fresh launch before the next iframe mount consumes it.
    previewLaunchExpiresAtMsRef.current = 0;
    previewLaunchRequestIdRef.current += 1;
    setError(null);
    setPreviewLaunchError(null);
    setPreviewFrameUrl(null);
    setPreviewOrigin(null);
    setPreviewAuthorizationPending(true);
    setPreviewRefreshCounter((value) => value + 1);
  }, [activeRightTab, activeWorkspaceId]);

  useEffect(() => {
    if (activeRightTab === 'preview' || previewLaunchError === null) {
      return;
    }

    setPreviewLaunchError(null);
  }, [activeRightTab, previewLaunchError]);

  const handlePreviewSessionExpired = useCallback(() => {
    const now = Date.now();
    if (now - lastPreviewSessionExpiredRefreshRef.current < 5000) {
      console.warn('[UserSpacePanel] Suppressing rapid preview session refresh');
      return;
    }
    lastPreviewSessionExpiredRefreshRef.current = now;

    if (activeWorkspaceId) {
      void launchPreviewSurface(activeWorkspaceId, {
        clearOnError: false,
        updateFrameUrl: true,
      });
    }
  }, [activeWorkspaceId, launchPreviewSurface]);

  // Resize state
  const [sidebarWidth, setSidebarWidth] = useState(180);
  const [leftPaneFraction, setLeftPaneFraction] = useState(0.5);
  const [editorFraction, setEditorFraction] = useState(0.6);
  const contentRef = useRef<HTMLDivElement>(null);
  const leftPaneRef = useRef<HTMLDivElement>(null);
  const codeEditorRef = useRef<HTMLDivElement>(null);

  // Live-value refs for drag — updated imperatively to avoid React re-renders.
  // JSX inline styles read from these refs, so streaming-chat re-renders
  // pick up the correct live width/fraction.
  const sidebarWidthLiveRef = useRef(sidebarWidth);
  const leftPaneFractionLiveRef = useRef(leftPaneFraction);
  const editorFractionLiveRef = useRef(editorFraction);

  // DOM refs for imperative style manipulation during drag
  const fileSidebarRef = useRef<HTMLDivElement>(null);
  const editorSectionRef = useRef<HTMLDivElement>(null);
  const chatSectionRef = useRef<HTMLDivElement>(null);

  // Collapse state: track which panes are collapsed + their last size for restore
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [leftPaneCollapsed, setLeftPaneCollapsed] = useState(false);
  const [rightPaneCollapsed, setRightPaneCollapsed] = useState(false);
  const [editorChatCollapsedSide, setEditorChatCollapsedSide] = useState<'before' | 'after' | null>(
    null,
  );
  const prevSidebarWidth = useRef(180);
  const prevLeftPaneFraction = useRef(0.5);
  const prevEditorFraction = useRef(0.6);
  const skipNextLayoutPersistRef = useRef(true);
  const skipNextFullscreenPersistRef = useRef(true);

  const rightPaneRef = useRef<HTMLDivElement>(null);

  const SIDEBAR_COLLAPSE_THRESHOLD = 60;
  const MAIN_COLLAPSE_LEFT_THRESHOLD = 0.08;
  const MAIN_COLLAPSE_RIGHT_THRESHOLD = 0.92;
  const EDITOR_COLLAPSE_TOP_THRESHOLD = 0.08;
  const EDITOR_COLLAPSE_BOTTOM_THRESHOLD = 0.92;

  // ── Sidebar resize ──────────────────────────────────────────
  // During drag: update live ref + DOM imperatively (no React state).
  const handleResizeSidebar = useCallback((delta: number) => {
    const prev = sidebarWidthLiveRef.current;
    let next = prev + delta;

    if (next < SIDEBAR_COLLAPSE_THRESHOLD) {
      if (prev >= SIDEBAR_COLLAPSE_THRESHOLD) prevSidebarWidth.current = prev;
      next = 0;
    } else {
      next = Math.min(400, next);
    }

    sidebarWidthLiveRef.current = next;
    const el = fileSidebarRef.current;
    if (el) {
      if (next === 0) el.style.display = 'none';
      else {
        el.style.display = '';
        el.style.width = `${next}px`;
      }
    }
    if (next === 0 && prev !== 0) {
      setSidebarCollapsed(true);
      setSidebarWidth(0);
    }
  }, []);

  const handleResizeSidebarTo = useCallback((nextValue: number) => {
    const next = nextValue <= 0 ? 0 : Math.min(400, Math.max(60, nextValue));

    if (next === 0 && sidebarWidthLiveRef.current >= SIDEBAR_COLLAPSE_THRESHOLD) {
      prevSidebarWidth.current = sidebarWidthLiveRef.current;
    }

    sidebarWidthLiveRef.current = next;
    const el = fileSidebarRef.current;
    if (el) {
      if (next === 0) {
        el.style.display = 'none';
      } else {
        el.style.display = '';
        el.style.width = `${next}px`;
      }
    }
  }, []);

  // Commit final width to React state (triggers one re-render + persist).
  const commitSidebarWidth = useCallback(() => {
    const width = sidebarWidthLiveRef.current;
    if (width === 0) {
      setSidebarCollapsed(true);
      setSidebarWidth(0);
    } else {
      setSidebarCollapsed(false);
      setSidebarWidth(width);
    }
  }, []);

  // ── Main-split resize (left pane | right pane) ──────────────
  const handleResizeMainSplit = useCallback((delta: number) => {
    const el = contentRef.current;
    if (!el) return;
    const totalWidth = el.offsetWidth;
    if (totalWidth === 0) return;
    const prev = leftPaneFractionLiveRef.current;
    let next = prev + delta / totalWidth;

    if (next > MAIN_COLLAPSE_RIGHT_THRESHOLD) {
      if (prev <= MAIN_COLLAPSE_RIGHT_THRESHOLD) prevLeftPaneFraction.current = prev;
      next = 1;
    } else if (next < MAIN_COLLAPSE_LEFT_THRESHOLD) {
      if (prev >= MAIN_COLLAPSE_LEFT_THRESHOLD) prevLeftPaneFraction.current = prev;
      next = 0;
    }

    leftPaneFractionLiveRef.current = next;
    el.style.gridTemplateColumns = getMainSplitGridTemplate(next);

    if (next === 0 && leftPaneRef.current) leftPaneRef.current.style.display = 'none';
    else if (leftPaneRef.current) leftPaneRef.current.style.display = '';

    if (next === 1 && rightPaneRef.current) rightPaneRef.current.style.display = 'none';
    else if (rightPaneRef.current) rightPaneRef.current.style.display = '';

    // Collapse as soon as the threshold is crossed (like the chat sidebar) so the
    // restore handle immediately takes its collapsed position instead of insetting
    // the remaining pane until the drag ends.
    if (next === 0 && prev !== 0) {
      setRightPaneCollapsed(false);
      setLeftPaneCollapsed(true);
      setLeftPaneFraction(0);
    } else if (next === 1 && prev !== 1) {
      setLeftPaneCollapsed(false);
      setRightPaneCollapsed(true);
      setLeftPaneFraction(1);
    }
  }, []);

  const handleResizeMainSplitTo = useCallback(
    (nextPercent: number, collapseSide: 'before' | 'after' = 'after') => {
      const el = contentRef.current;
      if (!el) return;

      const next = resolveAbsolutePaneFraction(nextPercent, collapseSide);
      leftPaneFractionLiveRef.current = next;
      el.style.gridTemplateColumns = getMainSplitGridTemplate(next);

      if (leftPaneRef.current) leftPaneRef.current.style.display = '';
      if (rightPaneRef.current) rightPaneRef.current.style.display = next === 1 ? 'none' : '';
    },
    [],
  );

  const commitMainSplitFraction = useCallback(() => {
    const fraction = leftPaneFractionLiveRef.current;
    if (fraction === 1) {
      setRightPaneCollapsed(true);
      setLeftPaneCollapsed(false);
      setLeftPaneFraction(1);
    } else if (fraction === 0) {
      setRightPaneCollapsed(false);
      setLeftPaneCollapsed(true);
      setLeftPaneFraction(0);
    } else {
      setRightPaneCollapsed(false);
      setLeftPaneCollapsed(false);
      setLeftPaneFraction(fraction);
    }
  }, []);

  // ── Editor-chat vertical split ──────────────────────────────
  const handleResizeEditorChat = useCallback((delta: number) => {
    const el = leftPaneRef.current;
    if (!el) return;
    const totalHeight = el.offsetHeight;
    if (totalHeight === 0) return;
    const prev = editorFractionLiveRef.current;
    let next = prev + delta / totalHeight;

    if (next < EDITOR_COLLAPSE_TOP_THRESHOLD) {
      if (prev >= EDITOR_COLLAPSE_TOP_THRESHOLD) prevEditorFraction.current = prev;
      next = 0;
    } else if (next > EDITOR_COLLAPSE_BOTTOM_THRESHOLD) {
      if (prev <= EDITOR_COLLAPSE_BOTTOM_THRESHOLD) prevEditorFraction.current = prev;
      next = 1;
    } else {
      next = Math.min(0.9, Math.max(0.1, next));
    }

    editorFractionLiveRef.current = next;

    // Imperatively update flex on both children
    const editorEl = editorSectionRef.current;
    const chatEl = chatSectionRef.current;
    if (next === 0) {
      if (editorEl) editorEl.style.display = 'none';
      if (chatEl) {
        chatEl.style.display = '';
        chatEl.style.flex = '1';
      }
    } else if (next === 1) {
      if (editorEl) {
        editorEl.style.display = '';
        editorEl.style.flex = '1';
      }
      if (chatEl) chatEl.style.display = 'none';
    } else {
      if (editorEl) {
        editorEl.style.display = '';
        editorEl.style.flex = String(next);
      }
      if (chatEl) {
        chatEl.style.display = '';
        chatEl.style.flex = String(1 - next);
      }
    }
  }, []);

  const handleResizeEditorChatTo = useCallback(
    (nextPercent: number, collapseSide: 'before' | 'after' = 'after') => {
      const next = resolveAbsolutePaneFraction(nextPercent, collapseSide);
      editorFractionLiveRef.current = next;

      const editorEl = editorSectionRef.current;
      const chatEl = chatSectionRef.current;
      if (editorEl) {
        editorEl.style.display = '';
        editorEl.style.flex = String(next);
      }
      if (chatEl) {
        chatEl.style.display = next === 1 ? 'none' : '';
        chatEl.style.flex = String(1 - next);
      }
    },
    [],
  );

  const commitEditorChatFraction = useCallback(() => {
    const fraction = editorFractionLiveRef.current;
    if (fraction === 0) {
      setEditorChatCollapsedSide('before');
    } else if (fraction === 1) {
      setEditorChatCollapsedSide('after');
    } else {
      setEditorChatCollapsedSide(null);
      setEditorFraction(fraction);
    }
  }, []);

  const expandChat = useCallback(() => {
    const restorePercent = Math.round(
      Math.min(0.9, Math.max(0.1, prevEditorFraction.current || 0.6)) * 100,
    );
    handleResizeEditorChatTo(restorePercent);
    setEditorChatCollapsedSide(null);
    setEditorFraction(restorePercent / 100);
  }, [handleResizeEditorChatTo]);

  const isCodeEditorFocused = useCallback(() => {
    const activeElement = document.activeElement;
    if (!activeElement || !codeEditorRef.current) {
      return false;
    }
    return codeEditorRef.current.contains(activeElement);
  }, []);

  useEffect(() => {
    skipNextLayoutPersistRef.current = true;
    const stored = readStoredUserSpaceLayout(userSpaceLayoutCookieName);

    if (!stored) {
      const defW = 180;
      sidebarWidthLiveRef.current = defW;
      leftPaneFractionLiveRef.current = 0.5;
      editorFractionLiveRef.current = 0.6;
      setSidebarWidth(defW);
      setSidebarCollapsed(false);
      setLeftPaneFraction(0.5);
      setRightPaneCollapsed(false);
      setEditorFraction(0.6);
      setEditorChatCollapsedSide(null);
      prevSidebarWidth.current = defW;
      prevLeftPaneFraction.current = 0.5;
      prevEditorFraction.current = 0.6;
      return;
    }

    const restoredSidebarWidth = clampNumber(stored.sidebarWidth, SIDEBAR_COLLAPSE_THRESHOLD, 400);
    const restoredLeftPaneFraction = clampNumber(stored.leftPaneFraction, 0.1, 0.9);
    const restoredEditorFraction = clampNumber(stored.editorFraction, 0.1, 0.9);

    sidebarWidthLiveRef.current = stored.sidebarCollapsed ? 0 : restoredSidebarWidth;
    leftPaneFractionLiveRef.current = stored.rightPaneCollapsed ? 1 : restoredLeftPaneFraction;
    editorFractionLiveRef.current =
      stored.editorChatCollapsedSide === 'before'
        ? 0
        : stored.editorChatCollapsedSide === 'after'
          ? 1
          : restoredEditorFraction;

    setSidebarCollapsed(stored.sidebarCollapsed);
    setSidebarWidth(stored.sidebarCollapsed ? 0 : restoredSidebarWidth);
    setRightPaneCollapsed(stored.rightPaneCollapsed);
    setLeftPaneFraction(stored.rightPaneCollapsed ? 1 : restoredLeftPaneFraction);
    setEditorChatCollapsedSide(stored.editorChatCollapsedSide);

    if (stored.editorChatCollapsedSide === 'before') {
      setEditorFraction(0);
    } else if (stored.editorChatCollapsedSide === 'after') {
      setEditorFraction(1);
    } else {
      setEditorFraction(restoredEditorFraction);
    }

    prevSidebarWidth.current = restoredSidebarWidth;
    prevLeftPaneFraction.current = restoredLeftPaneFraction;
    prevEditorFraction.current = restoredEditorFraction;
  }, [SIDEBAR_COLLAPSE_THRESHOLD, userSpaceLayoutCookieName]);

  useEffect(() => {
    if (skipNextLayoutPersistRef.current) {
      skipNextLayoutPersistRef.current = false;
      return;
    }

    const payload: StoredUserSpaceLayout = {
      sidebarWidth: sidebarCollapsed
        ? clampNumber(prevSidebarWidth.current || 180, SIDEBAR_COLLAPSE_THRESHOLD, 400)
        : clampNumber(sidebarWidth, SIDEBAR_COLLAPSE_THRESHOLD, 400),
      sidebarCollapsed,
      leftPaneFraction: rightPaneCollapsed
        ? clampNumber(prevLeftPaneFraction.current || 0.5, 0.1, 0.9)
        : clampNumber(leftPaneFraction, 0.1, 0.9),
      rightPaneCollapsed,
      editorFraction: editorChatCollapsedSide
        ? clampNumber(prevEditorFraction.current || 0.6, 0.1, 0.9)
        : clampNumber(editorFraction, 0.1, 0.9),
      editorChatCollapsedSide,
    };

    setSessionCookieValue(userSpaceLayoutCookieName, JSON.stringify(payload));
  }, [
    SIDEBAR_COLLAPSE_THRESHOLD,
    editorChatCollapsedSide,
    editorFraction,
    leftPaneFraction,
    rightPaneCollapsed,
    sidebarCollapsed,
    sidebarWidth,
    userSpaceLayoutCookieName,
  ]);

  useEffect(() => {
    skipNextFullscreenPersistRef.current = true;
    const stored = readStoredUserSpaceFullscreen(userSpaceFullscreenCookieName);
    setIsFullscreen(stored);
    onFullscreenChange?.(stored);
  }, [onFullscreenChange, userSpaceFullscreenCookieName]);

  useEffect(() => {
    if (skipNextFullscreenPersistRef.current) {
      skipNextFullscreenPersistRef.current = false;
      return;
    }
    setSessionCookieValue(userSpaceFullscreenCookieName, isFullscreen ? '1' : '0');
  }, [isFullscreen, userSpaceFullscreenCookieName]);
  const [editingWorkspaceNameId, setEditingWorkspaceNameId] = useState<string | null>(null);
  const [workspaceNameDraft, setWorkspaceNameDraft] = useState('');

  const activeWorkspace = useMemo(
    () => workspaces.find((workspace) => workspace.id === activeWorkspaceId) ?? null,
    [workspaces, activeWorkspaceId],
  );
  const activeWorkspaceChatState = useMemo(
    () =>
      activeWorkspaceId
        ? (workspaceChatStates[activeWorkspaceId] ?? DEFAULT_WORKSPACE_CHAT_STATE)
        : DEFAULT_WORKSPACE_CHAT_STATE,
    [activeWorkspaceId, workspaceChatStates],
  );
  const workspacePickerHasSearch = workspacePickerSearch.trim().length > 0;
  const workspacePickerIds = useMemo(
    () => workspaces.map((workspace) => workspace.id),
    [workspaces],
  );
  const workspacePickerChatSearch = useWorkspaceChatSearch({
    workspaceIds: workspacePickerIds,
    query: workspacePickerSearch,
    enabled: isWorkspaceMenuOpen && workspacePickerHasSearch,
  });
  const filteredWorkspacePickerWorkspaces = useMemo(() => {
    const needle = workspacePickerSearch.trim().toLowerCase();
    if (!needle) {
      return workspaces;
    }
    return workspaces.filter(
      (workspace) =>
        workspace.name.toLowerCase().includes(needle) ||
        workspacePickerChatSearch.matchedWorkspaceIds.has(workspace.id),
    );
  }, [workspaces, workspacePickerSearch, workspacePickerChatSearch.matchedWorkspaceIds]);

  const previewWorkspaceFiles = useMemo(() => {
    const modules: Record<string, string> = {};
    for (const file of files) {
      const cached = fileContentCache[file.path];
      if (cached) {
        modules[file.path] = cached.content;
      }
    }
    if (selectedFilePath && fileContentOwner === currentDocumentOwner) {
      modules[selectedFilePath] = fileContent;
    }
    return modules;
  }, [
    currentDocumentOwner,
    fileContent,
    fileContentCache,
    fileContentOwner,
    files,
    selectedFilePath,
  ]);

  const activeWorkspaceToolSelection = useMemo<UserSpaceToolSelection>(() => {
    const storedToolIds = activeWorkspace?.selected_tool_ids ?? [];
    const storedGroupIds = activeWorkspace?.selected_tool_group_ids ?? [];
    const storedMode = activeWorkspace?.tool_selection_mode;
    return {
      mode:
        storedMode ??
        (storedToolIds.length === 0 && storedGroupIds.length === 0 ? 'default_all' : 'custom'),
      toolIds: storedToolIds,
      toolGroupIds: storedGroupIds,
    };
  }, [
    activeWorkspace?.selected_tool_group_ids,
    activeWorkspace?.selected_tool_ids,
    activeWorkspace?.tool_selection_mode,
  ]);
  const effectiveWorkspaceToolSelection =
    pendingWorkspaceToolSelection &&
    pendingWorkspaceToolSelection.workspaceId === activeWorkspace?.id
      ? pendingWorkspaceToolSelection.selection
      : activeWorkspaceToolSelection;
  const workspaceToolOptions = useMemo(
    () => activeWorkspace?.tool_options ?? {},
    [activeWorkspace?.tool_options],
  );

  const resolvedSelectedToolIds = useMemo(
    () =>
      resolveDefaultSelectedToolIds(
        effectiveWorkspaceToolSelection.toolIds,
        effectiveWorkspaceToolSelection.toolGroupIds,
        availableTools,
        effectiveWorkspaceToolSelection.mode,
      ),
    [availableTools, effectiveWorkspaceToolSelection],
  );
  const selectedToolIds = useMemo(
    () => new Set(resolvedSelectedToolIds),
    [resolvedSelectedToolIds],
  );
  const resolvedSelectedToolGroupIds = useMemo(
    () => effectiveWorkspaceToolSelection.toolGroupIds,
    [effectiveWorkspaceToolSelection.toolGroupIds],
  );
  const selectedToolGroupIds = useMemo(
    () => new Set(resolvedSelectedToolGroupIds),
    [resolvedSelectedToolGroupIds],
  );
  useUserSpaceToolHealthEvents({
    availableTools,
    selectedToolIds,
    setAvailableTools,
    toast,
    enabled: Boolean(activeWorkspaceId),
  });
  const fileTree = useMemo(() => buildUserSpaceTree(fileBrowserEntries), [fileBrowserEntries]);
  const folderPaths = useMemo(() => listFolderPaths(fileBrowserEntries), [fileBrowserEntries]);

  /** Repo-relative paths that are mount targets (e.g. "test" for target_path "/workspace/test"). */
  const mountTargetPaths = useMemo(() => {
    const paths = new Map<
      string,
      {
        id: string;
        enabled: boolean;
        sourceType: WorkspaceMount['source_type'];
        syncStatus: WorkspaceMount['sync_status'];
        lastSyncError: string | null;
        sourceAvailable: boolean;
        progressText: string;
      }
    >();
    for (const mount of mounts) {
      const target = mount.target_path?.replace(/^\/workspace\//, '')?.replace(/^\/+|\/+$/g, '');
      if (target) {
        paths.set(target, {
          id: mount.id,
          enabled: mount.enabled,
          sourceType: mount.source_type,
          syncStatus: mount.sync_status,
          lastSyncError: mount.last_sync_error,
          sourceAvailable: mount.source_available,
          progressText: formatMountSyncProgress(mount),
        });
      }
    }
    return paths;
  }, [mounts]);
  const isPathInMountTarget = useCallback(
    (path: string) => {
      const normalized = normalizeWorkspacePath(path);
      if (!normalized) return false;
      for (const targetPath of mountTargetPaths.keys()) {
        if (normalized === targetPath || normalized.startsWith(`${targetPath}/`)) {
          return true;
        }
      }
      return false;
    },
    [mountTargetPaths],
  );
  const workspaceMountTargetBrowserCacheKey = useMemo(
    () => `${activeWorkspaceId ?? 'no-workspace'}:${fileEntriesFingerprint(fileBrowserEntries)}`,
    [activeWorkspaceId, fileBrowserEntries],
  );
  const hasActiveMountSync = useMemo(
    () =>
      mounts.some(
        (mount) =>
          mount.sync_status === 'syncing' ||
          syncingMountId === mount.id ||
          previewingMountId === mount.id,
      ),
    [mounts, previewingMountId, syncingMountId],
  );

  // Files that are changed but not yet acknowledged via per-file Save.
  const changedFilePaths = useMemo(() => {
    const paths = new Set<string>();
    for (const path of changedFiles) {
      if (!acknowledgedFiles.has(path) && !isPathInMountTarget(path)) {
        paths.add(path);
      }
    }
    return paths;
  }, [changedFiles, acknowledgedFiles, isPathInMountTarget]);

  const activeWorkspaceRole = useMemo(() => {
    if (!activeWorkspace) return 'viewer';
    return getWorkspaceRoleForUser(activeWorkspace, currentUser);
  }, [activeWorkspace, currentUser]);

  const canEditWorkspace = useMemo(() => {
    if (!activeWorkspace) return false;
    return canEditUserSpaceWorkspace(activeWorkspace, currentUser);
  }, [activeWorkspace, currentUser]);
  const isOwner = activeWorkspaceRole === 'owner';
  const canManageDatabaseHistory = isOwner || currentUser.role === 'admin';
  const snapshotDatabaseBackups = useSnapshotDatabaseHistory(
    activeWorkspaceId,
    showSnapshots,
    canManageDatabaseHistory,
  );
  const snapshotDatabaseWindows = useMemo(
    () => buildSnapshotDatabaseWindows(snapshots, snapshotDatabaseBackups),
    [snapshots, snapshotDatabaseBackups],
  );
  const showPersonalCloudDrives = currentUser.role === 'admin';
  const isAdminImpersonating =
    currentUser.role === 'admin' &&
    activeWorkspace != null &&
    activeWorkspace.owner_user_id !== currentUser.id;
  const archiveExportInProgress = Boolean(
    activeWorkspace?.archive_export_task_id &&
    activeWorkspace.archive_export_task_phase &&
    !['completed', 'failed'].includes(activeWorkspace.archive_export_task_phase),
  );
  const archiveImportInProgress = Boolean(
    activeWorkspace?.archive_import_task_id &&
    activeWorkspace.archive_import_task_phase &&
    !['completed', 'failed'].includes(activeWorkspace.archive_import_task_phase),
  );
  const workspaceScmWizardActivity = useWorkspaceScmWizardActivity(activeWorkspace);
  const scmImportInProgress = Boolean(
    workspaceScmWizardActivity && workspaceScmWizardActivity.status === 'running',
  );

  const workspaceScmWizardActivityTaskId =
    workspaceScmWizardActivity && 'taskId' in workspaceScmWizardActivity
      ? workspaceScmWizardActivity.taskId
      : null;

  useEffect(() => {
    if (!activeWorkspaceId || workspaceScmWizardActivity?.kind !== 'import-task') {
      return;
    }

    let cancelled = false;
    let inFlight = false;

    const refreshWorkspace = async () => {
      if (inFlight) return;
      inFlight = true;
      try {
        const refreshedWorkspace = await api.getUserSpaceWorkspace(activeWorkspaceId);
        if (cancelled) return;
        setWorkspaces((current) =>
          current.map((workspace) =>
            workspace.id === refreshedWorkspace.id ? refreshedWorkspace : workspace,
          ),
        );
      } catch {
        // Best-effort status refresh; the wizard poll handles detailed errors when open.
      } finally {
        inFlight = false;
      }
    };

    void refreshWorkspace();
    const intervalId = window.setInterval(() => {
      void refreshWorkspace();
    }, 1000);
    return () => {
      cancelled = true;
      window.clearInterval(intervalId);
    };
  }, [activeWorkspaceId, workspaceScmWizardActivity?.kind, workspaceScmWizardActivityTaskId]);

  const workspaceChatShareableUserIds = useMemo(() => {
    if (!activeWorkspace) return [];
    return Array.from(
      new Set([
        activeWorkspace.owner_user_id,
        ...activeWorkspace.members.map((member) => member.user_id),
      ]),
    );
  }, [activeWorkspace]);

  const snapshotsByBranch = useMemo(() => {
    const grouped = new Map<string, UserSpaceSnapshot[]>();
    for (const snapshot of snapshots) {
      const current = grouped.get(snapshot.branch_id) ?? [];
      current.push(snapshot);
      grouped.set(snapshot.branch_id, current);
    }
    for (const list of grouped.values()) {
      list.sort((a, b) => parseUtcTimestampMs(b.created_at) - parseUtcTimestampMs(a.created_at));
    }

    return snapshotBranches
      .map((branch) => ({
        branch,
        snapshots: grouped.get(branch.id) ?? [],
      }))
      .filter((group) => {
        // Always keep Main visible
        if (group.branch.name === 'Main') return true;
        // Always keep the current active branch
        if (group.branch.id === currentSnapshotBranchId) return true;
        // Hide empty branches
        if (group.snapshots.length === 0) return false;
        // Hide stale branches (shown separately in collapsed section)
        if (group.branch.is_stale) return false;
        return true;
      })
      .sort((a, b) => {
        // Main always first
        if (a.branch.name === 'Main') return -1;
        if (b.branch.name === 'Main') return 1;
        return 0;
      });
  }, [snapshotBranches, snapshots, currentSnapshotBranchId]);

  const staleBranches = useMemo(() => {
    const visibleIds = new Set(snapshotsByBranch.map(({ branch }) => branch.id));
    return snapshotBranches.filter((branch) => branch.is_stale && !visibleIds.has(branch.id));
  }, [snapshotBranches, snapshotsByBranch]);

  const snapshotTimelineRows = useMemo(() => {
    const sortedSnapshots = [...snapshots].sort((left, right) => {
      const timeDiff = parseUtcTimestampMs(right.created_at) - parseUtcTimestampMs(left.created_at);
      if (timeDiff !== 0) {
        return timeDiff;
      }
      return right.id.localeCompare(left.id);
    });

    const branchIndexById = new Map<string, number>();
    const branchById = new Map<string, UserSpaceSnapshotBranch>();
    const snapshotById = new Map<string, UserSpaceSnapshot>();
    const rowIndexBySnapshotId = new Map<string, number>();

    sortedSnapshots.forEach((snapshot, index) => {
      snapshotById.set(snapshot.id, snapshot);
      rowIndexBySnapshotId.set(snapshot.id, index);
    });

    snapshotsByBranch.forEach(({ branch }, index) => {
      branchIndexById.set(branch.id, index);
      branchById.set(branch.id, branch);
    });

    const laneMetaByBranchId = new Map<
      string,
      {
        laneIndex: number;
        startRow: number;
        endRow: number;
        forkRow: number | null;
        forkFromLaneIndex: number | null;
      }
    >();

    snapshotsByBranch.forEach(({ branch, snapshots: branchSnapshots }, index) => {
      const branchRows = branchSnapshots
        .map((snapshot) => rowIndexBySnapshotId.get(snapshot.id))
        .filter((rowIndex): rowIndex is number => typeof rowIndex === 'number')
        .sort((left, right) => left - right);

      if (branchRows.length === 0) {
        return;
      }

      const startRow = branchRows[0];
      let endRow = branchRows[branchRows.length - 1];
      let forkRow: number | null = null;
      let forkFromLaneIndex: number | null = null;

      if (branch.branched_from_snapshot_id) {
        const parentRow = rowIndexBySnapshotId.get(branch.branched_from_snapshot_id);
        const parentSnapshot = snapshotById.get(branch.branched_from_snapshot_id);
        const parentLaneIndex = parentSnapshot
          ? branchIndexById.get(parentSnapshot.branch_id)
          : undefined;
        if (typeof parentRow === 'number') {
          endRow = Math.max(endRow, parentRow);
          forkRow = parentRow;
        }
        if (typeof parentLaneIndex === 'number' && parentLaneIndex !== index) {
          forkFromLaneIndex = parentLaneIndex;
        }
      }

      laneMetaByBranchId.set(branch.id, {
        laneIndex: index,
        startRow,
        endRow,
        forkRow,
        forkFromLaneIndex,
      });
    });

    return sortedSnapshots.map((snapshot, rowIndex) => {
      const laneIndex = branchIndexById.get(snapshot.branch_id) ?? 0;
      const laneStates = snapshotsByBranch.map(({ branch }, branchIndex) => {
        const meta = laneMetaByBranchId.get(branch.id);
        const isActive = !!meta && rowIndex >= meta.startRow && rowIndex <= meta.endRow;
        return {
          branchId: branch.id,
          branchIndex,
          isActive,
          isStart: isActive && meta?.startRow === rowIndex,
          isEnd: isActive && meta?.endRow === rowIndex,
        };
      });

      const forkLinks = snapshotsByBranch
        .map(({ branch }) => {
          const meta = laneMetaByBranchId.get(branch.id);
          if (!meta || meta.forkRow !== rowIndex || meta.forkFromLaneIndex === null) {
            return null;
          }
          return {
            branchId: branch.id,
            fromLaneIndex: Math.min(meta.forkFromLaneIndex, meta.laneIndex),
            toLaneIndex: Math.max(meta.forkFromLaneIndex, meta.laneIndex),
          };
        })
        .filter(
          (value): value is { branchId: string; fromLaneIndex: number; toLaneIndex: number } =>
            value !== null,
        );

      return {
        snapshot,
        laneIndex,
        laneStates,
        forkLinks,
      };
    });
  }, [snapshots, snapshotsByBranch]);

  const snapshotBranchColorById = useMemo(() => {
    const colors = new Map<string, string>();
    for (const { branch } of snapshotsByBranch) {
      colors.set(branch.id, getDeterministicBranchColor(branch.id));
    }
    return colors;
  }, [snapshotsByBranch]);

  const snapshotUiLocked =
    navigatingSnapshots || restoringSnapshotId !== null || linkedSnapshotRestoreBusy;
  const codeMirrorLanguageExtension = useCodeMirrorLanguageExtension(selectedFilePath);
  const codeMirrorThemeCompartment = useMemo(() => createCodeMirrorThemeCompartment(), []);
  const initialCodeMirrorThemeExtension = useMemo(
    () => codeMirrorThemeCompartment.of(createCodeMirrorThemeExtension(getThemeSnapshot())),
    [codeMirrorThemeCompartment],
  );

  const handleCodeMirrorSelectionUpdate = useCallback(
    (update: ViewUpdate) => {
      if (!update.selectionSet) return;

      const selectedPath = selectedFilePathRef.current;
      if (!selectedPath || selectedFileUnsupportedMessage) return;

      const selection = update.state.selection.main;
      if (selection.empty) return;

      const selectionStart = Math.min(selection.from, selection.to);
      const selectionEnd = Math.max(selection.from, selection.to);
      const selectedText = update.state.sliceDoc(selectionStart, selectionEnd).trim();
      if (!selectedText) return;

      const startLine = update.state.doc.lineAt(selectionStart);
      const rawEndLine = update.state.doc.lineAt(selectionEnd);
      const endLineNumber =
        selectionEnd === rawEndLine.from && rawEndLine.number > startLine.number
          ? rawEndLine.number - 1
          : rawEndLine.number;
      const endLine = update.state.doc.line(Math.max(startLine.number, endLineNumber));
      const doc = update.state.doc;

      const trimmed = trimContextContent(doc.sliceString(startLine.from, endLine.to));
      const baseReference = {
        path: selectedPath,
        startLine: startLine.number,
        endLine: endLine.number,
        source: 'selection' as const,
      };
      // Coalesce a single drag gesture onto one chip id so the chip updates in
      // place while the user is still selecting, instead of spawning duplicates.
      const referenceId =
        activeSelectionContextIdRef.current ?? buildChatContextReferenceId(baseReference);
      activeSelectionContextIdRef.current = referenceId;

      insertContextReferenceRef.current?.({
        ...baseReference,
        id: referenceId,
        content: trimmed.content,
        contentTruncated: trimmed.truncated,
      });

      if (activeSelectionResetTimerRef.current !== null) {
        window.clearTimeout(activeSelectionResetTimerRef.current);
      }
      activeSelectionResetTimerRef.current = window.setTimeout(() => {
        activeSelectionContextIdRef.current = null;
        activeSelectionResetTimerRef.current = null;
      }, 700);
    },
    [selectedFileUnsupportedMessage],
  );

  const codeMirrorExtensions = useMemo(() => {
    const extensions: Extension[] = [
      initialCodeMirrorThemeExtension,
      contextLineHighlightField,
      EditorView.updateListener.of(handleCodeMirrorSelectionUpdate),
      keymap.of([
        {
          key: 'Mod-f',
          run: openSearchPanel,
          preventDefault: true,
        },
      ]),
    ];
    if (codeMirrorLanguageExtension) {
      extensions.unshift(codeMirrorLanguageExtension);
    }
    return extensions;
  }, [
    codeMirrorLanguageExtension,
    handleCodeMirrorSelectionUpdate,
    initialCodeMirrorThemeExtension,
  ]);

  const applyEditorTheme = useCallback(
    (view: EditorView | null) => {
      reconfigureCodeMirrorTheme(view, codeMirrorThemeCompartment, getThemeSnapshot());
    },
    [codeMirrorThemeCompartment],
  );

  useEffect(
    () => () => {
      if (activeSelectionResetTimerRef.current !== null) {
        window.clearTimeout(activeSelectionResetTimerRef.current);
      }
    },
    [],
  );

  useEffect(() => {
    const syncTheme = () => {
      const snapshot = getThemeSnapshot();
      reconfigureCodeMirrorTheme(codeMirrorViewRef.current, codeMirrorThemeCompartment, snapshot);
      if (terminalRef.current) {
        applyTerminalTheme(terminalRef.current, readTerminalTheme(snapshot));
      }
    };

    syncTheme();
    return subscribeToThemeChanges(syncTheme);
  }, [codeMirrorThemeCompartment]);

  const selectedFileDisplayName = useMemo(() => {
    const parts = selectedFilePath.split('/').filter(Boolean);
    return parts[parts.length - 1] ?? selectedFilePath;
  }, [selectedFilePath]);

  // Derive effective runtime display state from session_state + devserver_running
  const runtimeDisplayState = useMemo(() => {
    if (!runtimeStatus) return 'stopped';
    const { session_state, devserver_running, last_error } = runtimeStatus;
    if (session_state === 'running' && !devserver_running) {
      return last_error ? 'error' : 'starting';
    }
    return session_state;
  }, [runtimeStatus]);

  const runtimeCapSysAdminMissing = runtimeStatus?.runtime_has_cap_sys_admin === false;
  const runtimeOperationLabel = useMemo(() => {
    const phase = runtimeStatus?.runtime_operation_phase;
    if (!phase) return null;
    if (phase === 'provisioning') return 'preparing sandbox';
    if (phase === 'deps_install') return 'installing deps';
    return phase.replace(/_/g, ' ');
  }, [runtimeStatus?.runtime_operation_phase]);

  const runtimeOverlayStatus = useMemo(() => {
    if (runtimeDisplayState === 'starting') {
      return `Starting runtime${runtimeOperationLabel ? ` (${runtimeOperationLabel})` : ''}...`;
    }
    if (runtimeDisplayState === 'stopping') {
      return 'Stopping runtime...';
    }
    return null;
  }, [runtimeDisplayState, runtimeOperationLabel]);

  const activeWorkspaceCreateTasks = useMemo(
    () =>
      Object.values(creatingWorkspaceTasks)
        .filter((task) => !isWorkspaceCreateTaskTerminal(task.phase))
        .sort((left, right) => Date.parse(left.queued_at) - Date.parse(right.queued_at)),
    [creatingWorkspaceTasks],
  );

  const creatingWorkspace = activeWorkspaceCreateTasks.length > 0;
  const activeWorkspaceCreateTaskCount = activeWorkspaceCreateTasks.length;
  const creatingWorkspaceStatus = useMemo(
    () => formatWorkspaceCreateTasksStatus(activeWorkspaceCreateTasks),
    [activeWorkspaceCreateTasks],
  );

  const activeWorkspaceDeleteTasks = useMemo(
    () =>
      Object.values(deletingWorkspaceTasks)
        .filter((task) => !isWorkspaceDeleteTaskTerminal(task.phase))
        .sort((left, right) => Date.parse(left.queued_at) - Date.parse(right.queued_at)),
    [deletingWorkspaceTasks],
  );

  const activeWorkspaceDuplicateTasks = useMemo(
    () =>
      Object.values(duplicatingWorkspaceTasks)
        .filter((task) => !isWorkspaceDuplicateTaskTerminal(task.phase))
        .sort((left, right) => Date.parse(left.queued_at) - Date.parse(right.queued_at)),
    [duplicatingWorkspaceTasks],
  );

  const deletingWorkspaceId = activeWorkspaceDeleteTasks[0]?.workspace_id ?? null;
  const activeWorkspaceDeleteTaskCount = activeWorkspaceDeleteTasks.length;
  const deletingWorkspaceStatus = useMemo(
    () => formatWorkspaceDeleteTasksStatus(activeWorkspaceDeleteTasks),
    [activeWorkspaceDeleteTasks],
  );
  const duplicatingWorkspaceSourceId =
    activeWorkspaceDuplicateTasks[0]?.source_workspace_id ?? null;
  const activeWorkspaceDuplicateTaskCount = activeWorkspaceDuplicateTasks.length;
  const duplicatingWorkspaceStatus = useMemo(
    () => formatWorkspaceDuplicateTasksStatus(activeWorkspaceDuplicateTasks),
    [activeWorkspaceDuplicateTasks],
  );
  const activeWorkspaceDuplicateTaskBySourceId = useMemo(() => {
    const next: Record<string, UserSpaceWorkspaceDuplicateTask> = {};
    for (const task of activeWorkspaceDuplicateTasks) {
      if (!next[task.source_workspace_id]) {
        next[task.source_workspace_id] = task;
      }
    }
    return next;
  }, [activeWorkspaceDuplicateTasks]);

  const showStartRuntimeButton =
    runtimeDisplayState === 'stopped' || runtimeDisplayState === 'error';
  const showRestartRuntimeButton = runtimeDisplayState === 'running';
  const showStopRuntimeButton =
    runtimeDisplayState === 'running' || runtimeDisplayState === 'starting';
  const bridgeStatus = runtimeStatus?.bridge_status ?? null;
  const allUsersById = useMemo(() => new Map(allUsers.map((user) => [user.id, user])), [allUsers]);

  const formatUserLabel = useCallback(
    (user?: Pick<User, 'username' | 'display_name'> | null, fallbackId?: string) => {
      const username = user?.username?.trim() || fallbackId?.trim() || 'unknown';
      const displayName = user?.display_name?.trim();
      if (displayName && displayName !== username) {
        return `${displayName} (@${username})`;
      }
      return `@${username}`;
    },
    [],
  );

  const getCollabUserLabel = useCallback(
    (presenceUser: UserSpaceCollabPresenceUser) => {
      const fallback = allUsersById.get(presenceUser.user_id);
      return formatUserLabel(
        {
          username: presenceUser.username ?? fallback?.username ?? '',
          display_name: presenceUser.display_name ?? fallback?.display_name ?? null,
        },
        presenceUser.user_id,
      );
    },
    [allUsersById, formatUserLabel],
  );

  useEffect(() => {
    collabPresenceWorkspaceRef.current = activeWorkspaceId ?? null;
    setCollabPresenceUsers([]);
    setCollabPresenceError(null);
    setCollabPresenceLoading(false);
  }, [activeWorkspaceId]);

  const loadCollabPresence = useCallback(async () => {
    if (!activeWorkspaceId) return;
    const workspaceId = activeWorkspaceId;
    const requestId = collabPresenceRequestRef.current + 1;
    collabPresenceRequestRef.current = requestId;
    setCollabPresenceLoading(true);
    setCollabPresenceError(null);
    try {
      const response = await api.getUserSpaceWorkspaceCollabPresence(workspaceId);
      if (
        collabPresenceRequestRef.current !== requestId ||
        collabPresenceWorkspaceRef.current !== workspaceId
      ) {
        return;
      }
      setCollabPresenceUsers(response.users || []);
    } catch (err) {
      if (
        collabPresenceRequestRef.current !== requestId ||
        collabPresenceWorkspaceRef.current !== workspaceId
      ) {
        return;
      }
      setCollabPresenceError(err instanceof Error ? err.message : 'Failed to load collaborators');
      setCollabPresenceUsers([]);
    } finally {
      if (
        collabPresenceRequestRef.current === requestId &&
        collabPresenceWorkspaceRef.current === workspaceId
      ) {
        setCollabPresenceLoading(false);
      }
    }
  }, [activeWorkspaceId]);

  const updateActiveWorkspaceConversationId = useCallback((conversationId: string | null) => {
    activeWorkspaceConversationIdRef.current = conversationId;
    setActiveWorkspaceConversationId(conversationId);
  }, []);

  const selectActiveWorkspace = useCallback(
    (workspaceId: string | null) => {
      const nextWorkspaceId = workspaceId ?? null;
      const workspaceChanged = activeWorkspaceIdRef.current !== nextWorkspaceId;

      activeWorkspaceIdRef.current = nextWorkspaceId;
      if (workspaceChanged) {
        loadWorkspaceDataRequestIdRef.current += 1;
        filesWorkspaceIdRef.current = null;
        fileContentCacheRef.current = {};
        setFiles([]);
        setFileContentCache({});
        updateActiveWorkspaceConversationId(null);
        setActiveWorkspaceChatSnapshot(null);
        setRuntimeStatus(null);
      }
      setActiveWorkspaceId(nextWorkspaceId);
    },
    [updateActiveWorkspaceConversationId],
  );

  const loadWorkspaces = useCallback(
    async (append = false) => {
      if (append) {
        setLoadingMore(true);
      } else {
        setLoading(true);
      }
      try {
        const offset = append ? workspaces.length : 0;
        const page = await api.listUserSpaceWorkspaces(offset, 50);
        if (append) {
          setWorkspaces((prev) => [
            ...prev,
            ...page.items.filter(
              (workspace) => !prev.some((existing) => existing.id === workspace.id),
            ),
          ]);
        } else {
          let nextItems = page.items;

          if (
            activeWorkspaceId &&
            !nextItems.some((workspace) => workspace.id === activeWorkspaceId)
          ) {
            try {
              const activeWorkspace = await api.getUserSpaceWorkspace(activeWorkspaceId);
              nextItems = [
                activeWorkspace,
                ...nextItems.filter((workspace) => workspace.id !== activeWorkspace.id),
              ];
            } catch {
              // Ignore fetch errors for active workspace backfill.
            }
          }

          setWorkspaces(nextItems);
          if (nextItems.length === 0) {
            selectActiveWorkspace(null);
            clearCookieValue(lastWorkspaceCookieName);
          } else if (!activeWorkspaceId) {
            const lastWorkspaceId = getCookieValue(lastWorkspaceCookieName);
            const restorableWorkspaceId = lastWorkspaceId;
            const matchingWorkspace = restorableWorkspaceId
              ? nextItems.find((workspace) => workspace.id === restorableWorkspaceId)
              : null;

            if (matchingWorkspace) {
              selectActiveWorkspace(matchingWorkspace.id);
            } else if (restorableWorkspaceId) {
              try {
                const workspace = await api.getUserSpaceWorkspace(restorableWorkspaceId);
                setWorkspaces((prev) =>
                  prev.some((item) => item.id === workspace.id) ? prev : [workspace, ...prev],
                );
                selectActiveWorkspace(workspace.id);
              } catch {
                selectActiveWorkspace(nextItems[0].id);
              }
            } else {
              selectActiveWorkspace(nextItems[0].id);
            }
          }
        }
        setWorkspacesTotal(page.total);
        setWorkspaceListError(null);
        setError(null);
      } catch (err) {
        const message = err instanceof Error ? err.message : 'Failed to load User Space workspaces';
        if (!append && workspaces.length === 0) {
          setWorkspaceListError(message);
        } else {
          setError(message);
        }
      } finally {
        setLoading(false);
        setLoadingMore(false);
      }
    },
    [activeWorkspaceId, lastWorkspaceCookieName, selectActiveWorkspace, workspaces.length],
  );

  useEffect(() => {
    if (!focusAfterWorkspaceRetry || loading) return;
    const target = workspaceListError
      ? '#userspace-workspace-list-retry'
      : workspaces.length
        ? '.userspace-workspace-trigger'
        : '#userspace-account-agent-connect-empty-state-cta';
    document.querySelector<HTMLButtonElement>(target)?.focus();
    setFocusAfterWorkspaceRetry(false);
  }, [focusAfterWorkspaceRetry, loading, workspaceListError, workspaces.length]);

  useEffect(() => {
    if (!activeWorkspaceId) return;
    setCookieValue(lastWorkspaceCookieName, activeWorkspaceId);
  }, [activeWorkspaceId, lastWorkspaceCookieName]);

  useEffect(() => {
    if (!openWorkspaceRequest?.workspaceId) {
      return;
    }

    let cancelled = false;

    const selectWorkspace = async () => {
      const requestedWorkspaceId = openWorkspaceRequest.workspaceId;
      const existingWorkspace = workspacesRef.current.find(
        (workspace) => workspace.id === requestedWorkspaceId,
      );

      if (!existingWorkspace) {
        try {
          const workspace = await api.getUserSpaceWorkspace(requestedWorkspaceId);
          if (cancelled) {
            return;
          }
          setWorkspaces((prev) =>
            prev.some((item) => item.id === workspace.id) ? prev : [workspace, ...prev],
          );
        } catch (err) {
          if (!cancelled) {
            toast.error(err instanceof Error ? err.message : 'Failed to open workspace');
          }
          return;
        }
      }

      if (cancelled) {
        return;
      }

      selectActiveWorkspace(requestedWorkspaceId);
    };

    void selectWorkspace();

    return () => {
      cancelled = true;
    };
  }, [
    openWorkspaceRequest?.requestId,
    openWorkspaceRequest?.workspaceId,
    selectActiveWorkspace,
    toast,
  ]);

  useEffect(() => {
    if (
      !branchRestoreSnapshotId ||
      !activeWorkspaceId ||
      snapshotsLoadedForWorkspace !== activeWorkspaceId
    ) {
      return;
    }
    if (!snapshots.some((snapshot) => snapshot.id === branchRestoreSnapshotId)) {
      setBranchRestoreSnapshotId(null);
    }
  }, [activeWorkspaceId, branchRestoreSnapshotId, snapshots, snapshotsLoadedForWorkspace]);

  const handleConversationStateChange = useCallback(
    (hasLive: boolean, hasInterrupted: boolean) => {
      if (!activeWorkspaceId) return;
      // The active workspace should reflect the live chat state from ChatPanel
      // immediately. If a task is running, live state takes precedence over any
      // stale interrupted badge for this workspace.
      setWorkspaceChatStates((prev) => ({
        ...prev,
        [activeWorkspaceId]: {
          ...DEFAULT_WORKSPACE_CHAT_STATE,
          ...prev[activeWorkspaceId],
          hasInterrupted,
          hasLive,
        },
      }));
    },
    [activeWorkspaceId],
  );

  useEffect(() => {
    if (workspaces.length === 0) {
      setWorkspaceChatStates({});
      return;
    }

    const validWorkspaceIds = new Set(workspaces.map((workspace) => workspace.id));
    setWorkspaceChatStates((prev) => {
      let changed = false;
      const next: Record<string, WorkspaceChatState> = {};
      for (const [workspaceId, state] of Object.entries(prev)) {
        if (validWorkspaceIds.has(workspaceId)) {
          next[workspaceId] = state;
        } else {
          changed = true;
        }
      }
      return changed ? next : prev;
    });
  }, [workspaces]);

  // Track previous raw interrupted state per workspace so we can detect
  // false -> true transitions and clear stale dismiss cookies.
  const prevChatStateRef = useRef<Record<string, InterruptChatStateSnapshot>>({});

  useEffect(() => {
    if (workspaces.length === 0) return;

    let cancelled = false;
    let isPolling = false;

    const pollWorkspaceConversationStates = async () => {
      if (isPolling) return;
      isPolling = true;
      try {
        // Skip the active workspace — ChatPanel's own poller handles it
        // and reports state via onConversationStateChange.
        const workspaceIds = workspaces
          .map((workspace) => workspace.id)
          .filter((id) => id !== activeWorkspaceId);

        if (workspaceIds.length === 0) {
          isPolling = false;
          return;
        }

        const summaries = await api.getWorkspacesConversationStateSummaryLite(workspaceIds);

        const updates = summaries.map((summary) => {
          const resolved = resolveWorkspaceInterruptStateFromSummary(
            currentUser.id,
            summary,
            prevChatStateRef.current[summary.workspace_id],
          );

          if (resolved.transition.shouldClearDismiss) {
            clearInterruptDismiss(currentUser.id, resolved.workspaceId);
          }
          prevChatStateRef.current[resolved.workspaceId] = resolved.transition.nextState;

          return [resolved.workspaceId, resolved.indicator] as const;
        });

        if (cancelled) return;

        setWorkspaceChatStates((prev) => {
          const next = { ...prev };
          for (const [workspaceId, state] of updates) {
            next[workspaceId] = state;
          }
          return next;
        });
      } catch {
        // Keep existing state if a poll cycle fails; the next interval retries.
      } finally {
        isPolling = false;
      }
    };

    let timer: number | null = null;

    const scheduleNextPoll = () => {
      if (cancelled) {
        return;
      }
      timer = window.setTimeout(
        () => {
          void pollWorkspaceConversationStates();
        },
        isPageVisible ? 5000 : USERSPACE_WORKSPACE_BADGE_BACKGROUND_POLL_INTERVAL_MS,
      );
    };

    const runPollingLoop = async () => {
      await pollWorkspaceConversationStates();
      scheduleNextPoll();
    };

    void runPollingLoop();

    return () => {
      cancelled = true;
      if (timer !== null) {
        window.clearTimeout(timer);
      }
    };
  }, [workspaces, activeWorkspaceId, currentUser.id, isPageVisible]);

  const reconcileWorkspaceFileTree = useCallback(
    (nextEntries: UserSpaceFileInfo[], workspaceId: string) => {
      const normalizedEntries = normalizeWorkspaceFileListEntries(nextEntries, workspaceId);
      const nextFiles = normalizedEntries.filter((entry) => entry.entry_type !== 'directory');
      const currentSelectedPath = selectedFilePathRef.current;
      const selectedExists = nextFiles.some((file) => file.path === currentSelectedPath);
      const preferredPath = selectedExists
        ? currentSelectedPath
        : nextFiles.some((file) => file.path === previewEntryPath)
          ? previewEntryPath
          : (nextFiles[0]?.path ?? previewEntryPath);
      const workspaceFilesChanged = filesWorkspaceIdRef.current !== workspaceId;
      const treeChanged =
        workspaceFilesChanged ||
        fileEntriesFingerprint(normalizedEntries) !==
          fileEntriesFingerprint(fileBrowserEntriesRef.current);

      if (activeWorkspaceIdRef.current === workspaceId) {
        filesWorkspaceIdRef.current = workspaceId;
      }

      if (treeChanged) {
        setFileBrowserEntries(normalizedEntries);
        setFiles(nextFiles);

        const validPaths = new Set(nextFiles.map((file) => file.path));
        setFileContentCache((current) => {
          const next: Record<string, CachedUserSpaceFile> = {};
          for (const [path, value] of Object.entries(current)) {
            if (validPaths.has(path)) {
              next[path] = value;
            }
          }
          return next;
        });
      }

      if (selectedFilePathRef.current !== preferredPath) {
        selectedFilePathRef.current = preferredPath;
        setSelectedFilePath(preferredPath);
      }

      return {
        changed: treeChanged,
        nextFiles,
        preferredPath,
      };
    },
    [previewEntryPath],
  );

  const warmWorkspaceFileCache = useCallback(
    async (
      workspaceId: string,
      nextFiles: UserSpaceFileInfo[],
      options?: {
        excludePaths?: string[];
      },
    ) => {
      const staleFiles = getWarmCacheCandidateFiles(
        nextFiles,
        fileContentCacheRef.current,
        options,
      );

      if (staleFiles.length === 0) {
        return;
      }

      const fetched = await runWithConcurrencyLimit(
        staleFiles,
        WARM_CACHE_PREFETCH_CONCURRENCY,
        async (file) => {
          try {
            const loaded = await api.getUserSpaceFile(workspaceId, file.path);
            return {
              path: loaded.path,
              content: loaded.content,
              updatedAt: file.updated_at ?? '',
              artifactType: loaded.artifact_type ?? null,
            };
          } catch (err) {
            const unsupportedMessage = getUnsupportedEditorFileMessage(err);
            if (unsupportedMessage) {
              return {
                path: file.path,
                content: '',
                updatedAt: file.updated_at ?? '',
                artifactType: null,
                unsupportedMessage,
              };
            }
            throw err;
          }
        },
      );

      if (activeWorkspaceIdRef.current !== workspaceId) {
        return;
      }

      setFileContentCache((current) => {
        const next: Record<string, CachedUserSpaceFile> = { ...current };
        for (const file of fetched) {
          next[file.path] = {
            content: file.content,
            updatedAt: file.updatedAt,
            artifactType: file.artifactType,
            unsupportedMessage: file.unsupportedMessage,
          };
        }
        return next;
      });
    },
    [],
  );

  const refreshWorkspaceFileTree = useCallback(
    async (workspaceId: string) => {
      const nextEntries = await api.listUserSpaceFiles(workspaceId, {
        includeDirs: true,
      });

      const { changed } = reconcileWorkspaceFileTree(nextEntries, workspaceId);
      setError(null);
      return changed;
    },
    [reconcileWorkspaceFileTree],
  );

  const loadWorkspaceData = useCallback(
    async (
      workspaceId: string,
      options?: {
        skipSelectedFileReload?: boolean;
      },
    ) => {
      const requestId = ++loadWorkspaceDataRequestIdRef.current;

      try {
        const nextEntries = await api.listUserSpaceFiles(workspaceId, {
          includeDirs: true,
        });

        if (requestId !== loadWorkspaceDataRequestIdRef.current) {
          return;
        }

        const { changed, nextFiles, preferredPath } = reconcileWorkspaceFileTree(
          nextEntries,
          workspaceId,
        );

        if (!changed) {
          return;
        }

        const selectedExists = nextFiles.some((file) => file.path === preferredPath);
        const skipSelectedFileReload = Boolean(
          options?.skipSelectedFileReload &&
          selectedExists &&
          selectedFilePathRef.current === preferredPath,
        );

        await warmWorkspaceFileCache(workspaceId, nextFiles, {
          excludePaths: selectedExists ? [preferredPath] : [],
        });

        if (requestId !== loadWorkspaceDataRequestIdRef.current) {
          return;
        }

        if (selectedExists) {
          if (skipSelectedFileReload) {
            setError(null);
            return;
          }

          const preferredMeta = nextFiles.find((file) => file.path === preferredPath);
          const preferredUpdatedAt = preferredMeta?.updated_at ?? '';
          const cached = fileContentCacheRef.current[preferredPath];

          if (cached && cached.updatedAt === preferredUpdatedAt) {
            if (
              requestId !== loadWorkspaceDataRequestIdRef.current ||
              selectedFilePathRef.current !== preferredPath
            ) {
              return;
            }
            setEditorDocument(getEditorDocumentOwner(workspaceId, preferredPath), cached.content);
            setSelectedFileArtifactType(cached.artifactType ?? null);
            setSelectedFileUnsupportedMessage(cached.unsupportedMessage ?? null);
          } else {
            try {
              const file = await api.getUserSpaceFile(workspaceId, preferredPath);

              if (
                requestId !== loadWorkspaceDataRequestIdRef.current ||
                selectedFilePathRef.current !== preferredPath
              ) {
                return;
              }

              setEditorDocument(getEditorDocumentOwner(workspaceId, preferredPath), file.content);
              setSelectedFileArtifactType(file.artifact_type ?? null);
              setFileContentCache((current) => ({
                ...current,
                [file.path]: {
                  content: file.content,
                  updatedAt: preferredUpdatedAt,
                  artifactType: file.artifact_type ?? null,
                },
              }));
              setSelectedFileUnsupportedMessage(null);
            } catch (err) {
              if (
                requestId !== loadWorkspaceDataRequestIdRef.current ||
                selectedFilePathRef.current !== preferredPath
              ) {
                return;
              }

              const unsupportedMessage = getUnsupportedEditorFileMessage(err);
              if (!unsupportedMessage) {
                throw err;
              }

              setEditorDocument(getEditorDocumentOwner(workspaceId, preferredPath), '');
              setSelectedFileArtifactType(null);
              setSelectedFileUnsupportedMessage(unsupportedMessage);
              setFileContentCache((current) => ({
                ...current,
                [preferredPath]: {
                  content: '',
                  updatedAt: preferredUpdatedAt,
                  artifactType: null,
                  unsupportedMessage,
                },
              }));
            }
          }
        } else {
          setEditorDocument(null, '');
          setSelectedFileArtifactType(null);
          setSelectedFileUnsupportedMessage(null);
        }

        setFileDirty(false);
        setError(null);
      } catch (err) {
        if (requestId !== loadWorkspaceDataRequestIdRef.current) {
          return;
        }
        setError(err instanceof Error ? err.message : 'Failed to load workspace data');
      }
    },
    [reconcileWorkspaceFileTree, setEditorDocument, warmWorkspaceFileCache],
  );

  const loadChangedFileState = useCallback(async (workspaceId: string) => {
    if (changedFileStateInFlightRef.current) {
      changedFileStatePendingWorkspaceIdRef.current = workspaceId;
      return;
    }

    const elapsedMs = Date.now() - changedFileStateLastStartedAtRef.current;
    if (elapsedMs < USERSPACE_CHANGED_FILE_STATE_MIN_INTERVAL_MS) {
      changedFileStatePendingWorkspaceIdRef.current = workspaceId;
      const waitMs = USERSPACE_CHANGED_FILE_STATE_MIN_INTERVAL_MS - elapsedMs;
      if (changedFileStateGuardTimerRef.current !== null) {
        window.clearTimeout(changedFileStateGuardTimerRef.current);
      }
      changedFileStateGuardTimerRef.current = window.setTimeout(() => {
        changedFileStateGuardTimerRef.current = null;
        const pendingWorkspaceId = changedFileStatePendingWorkspaceIdRef.current;
        changedFileStatePendingWorkspaceIdRef.current = null;
        if (pendingWorkspaceId) {
          void loadChangedFileState(pendingWorkspaceId);
        }
      }, waitMs);
      return;
    }

    changedFileStateInFlightRef.current = true;
    changedFileStateLastStartedAtRef.current = Date.now();
    const requestId = ++loadChangedFileStateRequestIdRef.current;

    try {
      const result = await api.getUserSpaceChangedFileState(workspaceId);
      if (requestId !== loadChangedFileStateRequestIdRef.current) {
        return;
      }

      setChangedFiles(new Set(result.changed_file_paths));
      setAcknowledgedFiles(new Set(result.acknowledged_changed_file_paths));
    } catch {
      // changedFile-state bootstrap failure should not break core editor UX.
    } finally {
      changedFileStateInFlightRef.current = false;

      const pendingWorkspaceId = changedFileStatePendingWorkspaceIdRef.current;
      if (pendingWorkspaceId) {
        changedFileStatePendingWorkspaceIdRef.current = null;
        const sinceStartMs = Date.now() - changedFileStateLastStartedAtRef.current;
        const waitMs = Math.max(0, USERSPACE_CHANGED_FILE_STATE_MIN_INTERVAL_MS - sinceStartMs);

        if (changedFileStateGuardTimerRef.current !== null) {
          window.clearTimeout(changedFileStateGuardTimerRef.current);
        }
        changedFileStateGuardTimerRef.current = window.setTimeout(() => {
          changedFileStateGuardTimerRef.current = null;
          void loadChangedFileState(pendingWorkspaceId);
        }, waitMs);
      }
    }
  }, []);

  const loadSnapshots = useCallback(
    async (workspaceId: string): Promise<UserSpaceSnapshotTimeline | null> => {
      try {
        const result = await api.getUserSpaceSnapshotTimeline(workspaceId);
        setSnapshots(result.snapshots);
        setSnapshotBranches(result.branches);
        setCurrentSnapshotId(result.current_snapshot_id ?? null);
        setCurrentSnapshotBranchId(result.current_branch_id ?? null);
        setSnapshotsLoadedForWorkspace(workspaceId);
        return result;
      } catch {
        // Snapshot list is non-critical; keep UI functional.
        return null;
      }
    },
    [],
  );

  useEffect(() => {
    setLinkedSnapshotRestoreId(null);
    setLinkedSnapshotRestoreBusy(false);
    setSnapshotNavigationNotice(null);
    focusedSnapshotNavigationTargetRef.current = null;
    setSnapshotNavigationTarget(null);
  }, [activeWorkspaceId]);

  useEffect(() => {
    if (
      !snapshotNavigationTarget ||
      snapshotNavigationTarget.workspaceId !== activeWorkspaceId ||
      !showSnapshots ||
      !activeWorkspaceId
    ) {
      return;
    }

    if (snapshotsLoadedForWorkspace !== activeWorkspaceId) {
      void loadSnapshots(activeWorkspaceId);
      return;
    }

    if (!snapshots.some((snapshot) => snapshot.id === snapshotNavigationTarget.snapshotId)) {
      setSnapshotNavigationNotice('The associated snapshot is no longer available.');
      setSnapshotNavigationTarget(null);
      return;
    }

    const targetKey = `${snapshotNavigationTarget.workspaceId}:${snapshotNavigationTarget.snapshotId}`;
    if (focusedSnapshotNavigationTargetRef.current === targetKey) {
      return;
    }

    const row = snapshotRowRefs.current.get(snapshotNavigationTarget.snapshotId);
    const focusTarget = row?.querySelector<HTMLElement>('.userspace-snapshot-graph-row');
    if (!focusTarget) {
      return;
    }

    focusedSnapshotNavigationTargetRef.current = targetKey;
    const prefersReducedMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    focusTarget.focus({ preventScroll: true });
    if (typeof focusTarget.scrollIntoView === 'function') {
      focusTarget.scrollIntoView({
        behavior: prefersReducedMotion ? 'auto' : 'smooth',
        block: 'nearest',
      });
    }
  }, [
    activeWorkspaceId,
    loadSnapshots,
    showSnapshots,
    snapshotNavigationTarget,
    snapshots,
    snapshotsLoadedForWorkspace,
  ]);

  const loadSnapshotDiffSummary = useCallback(async (workspaceId: string, snapshotId: string) => {
    if (snapshotDiffSummariesRef.current[snapshotId]) {
      return snapshotDiffSummariesRef.current[snapshotId];
    }

    const requestId = (snapshotDiffSummaryRequestIdsRef.current[snapshotId] ?? 0) + 1;
    snapshotDiffSummaryRequestIdsRef.current[snapshotId] = requestId;
    setLoadingSnapshotDiffSummaryIds((current) => ({ ...current, [snapshotId]: true }));
    setSnapshotDiffSummaryErrors((current) => {
      if (!(snapshotId in current)) {
        return current;
      }
      const next = { ...current };
      delete next[snapshotId];
      return next;
    });

    try {
      const summary = await api.getUserSpaceSnapshotDiffSummary(workspaceId, snapshotId);
      if (snapshotDiffSummaryRequestIdsRef.current[snapshotId] !== requestId) {
        return null;
      }
      setSnapshotDiffSummaries((current) => ({ ...current, [snapshotId]: summary }));
      return summary;
    } catch (err) {
      if (snapshotDiffSummaryRequestIdsRef.current[snapshotId] === requestId) {
        setSnapshotDiffSummaryErrors((current) => ({
          ...current,
          [snapshotId]: err instanceof Error ? err.message : 'Failed to load snapshot changes',
        }));
      }
      return null;
    } finally {
      if (snapshotDiffSummaryRequestIdsRef.current[snapshotId] === requestId) {
        setLoadingSnapshotDiffSummaryIds((current) => ({ ...current, [snapshotId]: false }));
      }
    }
  }, []);

  const clearFileDiffState = useCallback(() => {
    setActiveSnapshotFileDiffLoading(false);
    setActiveSnapshotFileDiffError(null);
    setActiveSnapshotFileDiff(null);
    setActiveSnapshotFileDiffKey(null);
    setActiveSnapshotFileDiffTitle('Snapshot Diff');
    setActiveSnapshotFileDiffBeforeLabel('Snapshot');
    setActiveSnapshotFileDiffAfterLabel('Current Workspace');
  }, []);

  const diffHover = useDiffHoverTimers({ onDismiss: clearFileDiffState });

  const loadSnapshotFileDiff = useCallback(
    async (workspaceId: string, snapshotId: string, filePath: string) => {
      const cacheKey = getSnapshotDiffFileKey(snapshotId, filePath);
      diffHover.cancelDismiss();

      const cached = snapshotFileDiffCacheRef.current.get(cacheKey);
      setActiveSnapshotFileDiffKey(cacheKey);
      setActiveSnapshotFileDiffError(null);
      if (cached) {
        setActiveSnapshotFileDiffLoading(false);
        setActiveSnapshotFileDiff(cached);
        return cached;
      }

      const requestId = ++snapshotFileDiffRequestIdRef.current;
      setActiveSnapshotFileDiffLoading(true);
      setActiveSnapshotFileDiff(null);

      try {
        const diff = await api.getUserSpaceSnapshotFileDiff(workspaceId, snapshotId, filePath);
        if (requestId !== snapshotFileDiffRequestIdRef.current) {
          return null;
        }
        const cache = snapshotFileDiffCacheRef.current;
        cache.delete(cacheKey);
        cache.set(cacheKey, diff);
        while (cache.size > SNAPSHOT_FILE_DIFF_CACHE_MAX_ENTRIES) {
          const oldest = cache.keys().next().value;
          if (oldest !== undefined) cache.delete(oldest);
          else break;
        }
        setActiveSnapshotFileDiff(diff);
        return diff;
      } catch (err) {
        if (requestId === snapshotFileDiffRequestIdRef.current) {
          setActiveSnapshotFileDiffError(
            err instanceof Error ? err.message : 'Failed to load file diff',
          );
        }
        return null;
      } finally {
        if (requestId === snapshotFileDiffRequestIdRef.current) {
          setActiveSnapshotFileDiffLoading(false);
        }
      }
    },
    [diffHover],
  );

  const handleToggleSnapshotExpanded = useCallback(
    (snapshotId: string) => {
      setExpandedSnapshotIds((current) => {
        const next = new Set(current);
        if (next.has(snapshotId)) {
          next.delete(snapshotId);
        } else {
          next.add(snapshotId);
          if (activeWorkspaceId) {
            void loadSnapshotDiffSummary(activeWorkspaceId, snapshotId);
          }
        }
        return next;
      });
    },
    [activeWorkspaceId, loadSnapshotDiffSummary],
  );

  const SNAPSHOTS_MIN_HEIGHT = 100;
  const SNAPSHOTS_MAX_HEIGHT = 600;

  const handleSnapshotsResize = useCallback((delta: number) => {
    setSnapshotsListHeight((h) =>
      Math.max(SNAPSHOTS_MIN_HEIGHT, Math.min(SNAPSHOTS_MAX_HEIGHT, h - delta)),
    );
  }, []);

  const handleSnapshotsResizeTo = useCallback((value: number) => {
    setSnapshotsListHeight(Math.max(SNAPSHOTS_MIN_HEIGHT, Math.min(SNAPSHOTS_MAX_HEIGHT, value)));
  }, []);

  const handleSnapshotFileHoverStart = useCallback(
    (snapshotId: string, filePath: string) => {
      if (!activeWorkspaceId) return;
      diffHover.startHover(() => {
        setActiveSnapshotFileDiffTitle('Snapshot Diff');
        setActiveSnapshotFileDiffBeforeLabel('Snapshot');
        setActiveSnapshotFileDiffAfterLabel('Current Workspace');
        void loadSnapshotFileDiff(activeWorkspaceId, snapshotId, filePath);
      });
    },
    [activeWorkspaceId, diffHover, loadSnapshotFileDiff],
  );

  const handleSnapshotFileHoverEnd = useCallback(() => {
    diffHover.endHover();
  }, [diffHover]);

  const handleTreeFileHoverStart = useCallback(
    (filePath: string) => {
      if (!activeWorkspaceId) return;
      if (treeFileHoverSuppressRef.current === filePath) return;
      diffHover.startHover(() => {
        void (async () => {
          let snapshotId = currentSnapshotId;
          if (!snapshotId) {
            const timeline: UserSpaceSnapshotTimeline | null =
              await loadSnapshots(activeWorkspaceId);
            if (timeline) {
              snapshotId = timeline.current_snapshot_id ?? null;
            }
          }
          if (!snapshotId) {
            return;
          }
          setActiveSnapshotFileDiffTitle('Unsaved Changes');
          setActiveSnapshotFileDiffBeforeLabel('Last Snapshot');
          setActiveSnapshotFileDiffAfterLabel('Current');
          await loadSnapshotFileDiff(activeWorkspaceId, snapshotId, filePath);
        })();
      });
    },
    [activeWorkspaceId, currentSnapshotId, diffHover, loadSnapshotFileDiff, loadSnapshots],
  );

  const handleTreeFileHoverEnd = useCallback(() => {
    treeFileHoverSuppressRef.current = null;
    diffHover.endHover();
  }, [diffHover]);

  const debouncedLoadWorkspaceData = useCallback(
    (workspaceId: string) => {
      if (loadWorkspaceDataDebounceRef.current !== null) {
        window.clearTimeout(loadWorkspaceDataDebounceRef.current);
      }
      loadWorkspaceDataDebounceRef.current = window.setTimeout(() => {
        loadWorkspaceDataDebounceRef.current = null;
        void loadWorkspaceData(workspaceId);
      }, 300);
    },
    [loadWorkspaceData],
  );

  const debouncedLoadChangedFileState = useCallback(
    (workspaceId: string) => {
      if (loadChangedFileStateDebounceRef.current !== null) {
        window.clearTimeout(loadChangedFileStateDebounceRef.current);
      }
      loadChangedFileStateDebounceRef.current = window.setTimeout(() => {
        loadChangedFileStateDebounceRef.current = null;
        void loadChangedFileState(workspaceId);
      }, 300);
    },
    [loadChangedFileState],
  );

  useEffect(() => {
    loadWorkspaces();
  }, [loadWorkspaces]);

  useEffect(() => {
    const handleVisibilityChange = () => {
      setIsPageVisible(document.visibilityState !== 'hidden');
    };

    document.addEventListener('visibilitychange', handleVisibilityChange);
    return () => {
      document.removeEventListener('visibilitychange', handleVisibilityChange);
    };
  }, []);

  useEffect(() => {
    if (!activeWorkspaceId) {
      setPreviewLiveDataConnections([]);
      return;
    }

    if (!files.some((file) => file.path === previewEntryPath)) {
      setPreviewLiveDataConnections([]);
      return;
    }

    let cancelled = false;

    api
      .getUserSpaceFile(activeWorkspaceId, previewEntryPath)
      .then((file) => {
        if (cancelled) return;
        setPreviewLiveDataConnections(file.live_data_connections ?? []);
      })
      .catch(() => {
        if (cancelled) return;
        setPreviewLiveDataConnections([]);
      });

    return () => {
      cancelled = true;
    };
  }, [activeWorkspaceId, files, previewEntryPath]);

  const loadTools = useCallback(async () => {
    const catalog = await fetchUserSpaceToolCatalog('workspace');
    if (catalog.toolsError) {
      console.warn('Failed to load User Space tools', catalog.toolsError);
    }
    if (catalog.toolGroupsError) {
      console.warn('Failed to load User Space tool groups', catalog.toolGroupsError);
    }
    setAvailableTools(catalog.availableTools);
    setToolGroups(catalog.toolGroups);
  }, []);

  useEffect(() => {
    void loadTools();
  }, [loadTools]);

  useEffect(() => {
    if (!activeWorkspaceId || availableTools.length > 0) {
      return;
    }
    void loadTools();
  }, [activeWorkspaceId, availableTools.length, loadTools]);

  useEffect(() => {
    if (!activeWorkspaceId) return;
    setSnapshots([]);
    setSnapshotBranches([]);
    setCurrentSnapshotId(null);
    setCurrentSnapshotBranchId(null);
    setSnapshotsLoadedForWorkspace(null);
    setShowSnapshots(false);
    setExpandedSnapshotIds(new Set());
    setSnapshotsListHeight(280);
    setSnapshotDiffSummaries({});
    setLoadingSnapshotDiffSummaryIds({});
    setSnapshotDiffSummaryErrors({});
    snapshotFileDiffCacheRef.current.clear();
    diffHover.dismiss();
    setChangedFiles(new Set());
    setAcknowledgedFiles(new Set());
    void Promise.all([
      loadWorkspaceData(activeWorkspaceId),
      loadChangedFileState(activeWorkspaceId),
      api
        .listWorkspaceMounts(activeWorkspaceId)
        .then(setMounts)
        .catch(() => setMounts([])),
    ]);
  }, [activeWorkspaceId, diffHover, loadChangedFileState, loadWorkspaceData]);

  useEffect(() => {
    if (!activeWorkspaceId) return;

    let cancelled = false;
    let inFlight = false;
    let idlePollCycles = 0;
    let timer: number | null = null;

    const getNextDelay = () => {
      if (!isPageVisible) {
        return USERSPACE_FILE_TREE_BACKGROUND_POLL_INTERVAL_MS;
      }
      if (idlePollCycles >= 3) {
        return USERSPACE_FILE_TREE_MAX_IDLE_POLL_INTERVAL_MS;
      }
      if (idlePollCycles >= 1) {
        return USERSPACE_FILE_TREE_IDLE_POLL_INTERVAL_MS;
      }
      return USERSPACE_FILE_TREE_POLL_INTERVAL_MS;
    };

    const scheduleNextPoll = () => {
      if (cancelled) {
        return;
      }
      timer = window.setTimeout(() => {
        void pollWorkspaceFiles();
      }, getNextDelay());
    };

    const pollWorkspaceFiles = async () => {
      if (inFlight) return;
      inFlight = true;
      try {
        const changed = await refreshWorkspaceFileTree(activeWorkspaceId);
        idlePollCycles = changed ? 0 : Math.min(idlePollCycles + 1, 4);
      } catch {
        // Ignore polling failures; the next interval will retry.
      } finally {
        if (!cancelled) {
          inFlight = false;
          scheduleNextPoll();
        }
      }
    };

    void pollWorkspaceFiles();

    return () => {
      cancelled = true;
      if (timer !== null) {
        window.clearTimeout(timer);
      }
    };
  }, [activeWorkspaceId, isPageVisible, refreshWorkspaceFileTree]);

  useEffect(() => {
    if (!activeWorkspaceId || !hasActiveMountSync) return;

    let cancelled = false;
    let inFlight = false;
    let hadActiveSync = true;
    let timer: number | null = null;

    const pollMounts = async () => {
      if (inFlight) return;
      inFlight = true;
      try {
        const nextMounts = await api.listWorkspaceMounts(activeWorkspaceId);
        if (cancelled) return;
        const stillSyncing = nextMounts.some((mount) => mount.sync_status === 'syncing');
        setMounts(nextMounts);
        if (hadActiveSync && !stillSyncing) {
          void loadWorkspaceData(activeWorkspaceId);
        }
        hadActiveSync = stillSyncing;
      } catch {
        // Keep polling active sync state; transient API errors are harmless here.
      } finally {
        inFlight = false;
        if (!cancelled) {
          timer = window.setTimeout(pollMounts, USERSPACE_MOUNT_SYNC_POLL_INTERVAL_MS);
        }
      }
    };

    timer = window.setTimeout(pollMounts, 0);
    return () => {
      cancelled = true;
      if (timer !== null) {
        window.clearTimeout(timer);
      }
    };
  }, [activeWorkspaceId, hasActiveMountSync, loadWorkspaceData]);

  useEffect(() => {
    fileContentCacheRef.current = fileContentCache;
  }, [fileContentCache]);

  useEffect(() => {
    fileDirtyRef.current = fileDirty;
  }, [fileDirty]);

  useEffect(() => {
    fileBrowserEntriesRef.current = fileBrowserEntries;
  }, [fileBrowserEntries]);

  useEffect(() => {
    activeWorkspaceIdRef.current = activeWorkspaceId;
  }, [activeWorkspaceId]);

  useEffect(() => {
    workspacesRef.current = workspaces;
  }, [workspaces]);

  useEffect(() => {
    lastWorkspaceCookieNameRef.current = lastWorkspaceCookieName;
  }, [lastWorkspaceCookieName]);

  useEffect(() => {
    activeWorkspaceConversationIdRef.current = activeWorkspaceConversationId;
  }, [activeWorkspaceConversationId]);

  const runRefreshActiveWorkspaceState = useCallback(
    async (
      workspaceId: string | null,
      conversationId: string | null,
      includeSelectedConversation: boolean = true,
    ) => {
      if (!workspaceId) {
        setRuntimeStatus(null);
        setActiveWorkspaceChatSnapshot(null);
        return;
      }

      refreshRuntimeStatusInflightRef.current = true;
      const requestId = ++loadRuntimeStatusRequestIdRef.current;
      const requestedConversationId = conversationId ?? null;

      try {
        const state = await api.getUserSpaceWorkspaceTabState(
          workspaceId,
          conversationId,
          includeSelectedConversation,
        );

        const isCurrentWorkspaceRequest =
          requestId === loadRuntimeStatusRequestIdRef.current &&
          activeWorkspaceIdRef.current === workspaceId;
        const isCurrentConversationRequest =
          isCurrentWorkspaceRequest &&
          activeWorkspaceConversationIdRef.current === requestedConversationId;

        if (isCurrentWorkspaceRequest) {
          setRuntimeStatus(state.runtime_status);
          // Ignore tab-state chat snapshots for a conversation that is no longer selected.
          if (isCurrentConversationRequest) {
            setActiveWorkspaceChatSnapshot(state.chat_state);
          }
        }
      } catch {
        const isCurrentWorkspaceRequest =
          requestId === loadRuntimeStatusRequestIdRef.current &&
          activeWorkspaceIdRef.current === workspaceId;
        const isCurrentConversationRequest =
          isCurrentWorkspaceRequest &&
          activeWorkspaceConversationIdRef.current === requestedConversationId;

        if (isCurrentWorkspaceRequest) {
          setRuntimeStatus(null);
          if (isCurrentConversationRequest) {
            setActiveWorkspaceChatSnapshot(null);
          }
        }
      } finally {
        refreshRuntimeStatusInflightRef.current = false;

        if (refreshRuntimeStatusPendingRef.current) {
          refreshRuntimeStatusPendingRef.current = false;
          const pendingIncludeSelectedConversation = refreshRuntimeStatusPendingIncludeRef.current;
          refreshRuntimeStatusPendingIncludeRef.current = true;
          void runRefreshActiveWorkspaceState(
            activeWorkspaceIdRef.current,
            activeWorkspaceConversationIdRef.current,
            pendingIncludeSelectedConversation,
          );
        }
      }
    },
    [],
  );

  const refreshActiveWorkspaceState = useCallback(
    async (includeSelectedConversation: boolean = true) => {
      if (refreshRuntimeStatusInflightRef.current) {
        refreshRuntimeStatusPendingRef.current = true;
        refreshRuntimeStatusPendingIncludeRef.current =
          refreshRuntimeStatusPendingIncludeRef.current || includeSelectedConversation;
        return;
      }

      await runRefreshActiveWorkspaceState(
        activeWorkspaceIdRef.current,
        activeWorkspaceConversationIdRef.current,
        includeSelectedConversation,
      );
    },
    [runRefreshActiveWorkspaceState],
  );

  // SSE subscription for workspace change events (file upsert/patch/delete, snapshots).
  // Bumps previewRefreshCounter to remount the preview iframe and reloads workspace data.
  useEffect(() => {
    if (!activeWorkspaceId) return;

    if (workspaceEventsReconnectTimerRef.current !== null) {
      window.clearTimeout(workspaceEventsReconnectTimerRef.current);
      workspaceEventsReconnectTimerRef.current = null;
    }

    const source = api.subscribeWorkspaceEvents(activeWorkspaceId, 0);
    let lastGeneration = 0;
    let consecutiveErrors = 0;
    let reconnectScheduled = false;

    source.onmessage = (event) => {
      consecutiveErrors = 0; // reset on successful message
      try {
        const data = JSON.parse(event.data) as {
          generation: number;
          event_type?: string;
          path?: string;
          old_path?: string;
          new_path?: string;
        };
        if (data.generation > lastGeneration) {
          lastGeneration = data.generation;
          const eventType = data.event_type ?? 'update';
          if (eventType === 'runtime_phase') {
            void refreshActiveWorkspaceState();
            return;
          }

          // Mark files changed by agent tools (SSE events carry a path when originating from agent tools).
          if (data.path && (eventType === 'file_upsert' || eventType === 'file_patch')) {
            setChangedFiles((prev) => {
              const next = new Set(prev);
              next.add(data.path!);
              return next;
            });
            setAcknowledgedFiles((prev) => {
              const next = new Set(prev);
              next.delete(data.path!);
              return next;
            });
          }
          if (data.path && eventType === 'file_delete') {
            setChangedFiles((prev) => {
              const next = new Set(prev);
              next.delete(data.path!);
              return next;
            });
            setAcknowledgedFiles((prev) => {
              const next = new Set(prev);
              next.delete(data.path!);
              return next;
            });
          }
          if (eventType === 'file_move' && data.old_path && data.new_path) {
            setChangedFiles((prev) => {
              if (!prev.has(data.old_path!)) return prev;
              const next = new Set(prev);
              next.delete(data.old_path!);
              next.add(data.new_path!);
              return next;
            });
            setAcknowledgedFiles((prev) => {
              if (!prev.has(data.old_path!)) return prev;
              const next = new Set(prev);
              next.delete(data.old_path!);
              next.add(data.new_path!);
              return next;
            });
          }
          if (eventType === 'snapshot' || eventType === 'archive_import') {
            setChangedFiles(new Set());
            setAcknowledgedFiles(new Set());
          }

          // Avoid remounting preview on high-frequency collab doc updates.
          // Runtime HMR handles content refresh; remount only for structural events.
          const shouldRefreshPreview =
            eventType === 'file_upsert' ||
            eventType === 'file_delete' ||
            eventType === 'archive_import';
          if (shouldRefreshPreview) {
            setPreviewRefreshCounter((c) => c + 1);
          }

          // Skip full workspace reloads for collab/snapshot update events to reduce UI churn.
          const shouldReloadWorkspace = eventType !== 'update' && eventType !== 'snapshot';
          if (shouldReloadWorkspace && !fileDirtyRef.current && !isCodeEditorFocused()) {
            debouncedLoadWorkspaceData(activeWorkspaceId);
          }
          if (shouldReloadWorkspace || eventType === 'snapshot' || eventType === 'update') {
            debouncedLoadChangedFileState(activeWorkspaceId);
          }
        }
      } catch {
        // ignore malformed messages
      }
    };

    source.onerror = () => {
      consecutiveErrors++;
      // Close after repeated failures to avoid burning a connection slot
      // with an infinite auto-reconnect loop (e.g. 401/404 responses).
      if (consecutiveErrors >= 5) {
        source.close();
        if (!reconnectScheduled) {
          reconnectScheduled = true;
          workspaceEventsReconnectTimerRef.current = window.setTimeout(() => {
            workspaceEventsReconnectTimerRef.current = null;
            setWorkspaceEventsReconnectNonce((value) => value + 1);
          }, 5000);
        }
      }
    };

    return () => {
      source.close();
      if (loadWorkspaceDataDebounceRef.current !== null) {
        window.clearTimeout(loadWorkspaceDataDebounceRef.current);
        loadWorkspaceDataDebounceRef.current = null;
      }
      if (loadChangedFileStateDebounceRef.current !== null) {
        window.clearTimeout(loadChangedFileStateDebounceRef.current);
        loadChangedFileStateDebounceRef.current = null;
      }
      if (changedFileStateGuardTimerRef.current !== null) {
        window.clearTimeout(changedFileStateGuardTimerRef.current);
        changedFileStateGuardTimerRef.current = null;
      }
      if (workspaceEventsReconnectTimerRef.current !== null) {
        window.clearTimeout(workspaceEventsReconnectTimerRef.current);
        workspaceEventsReconnectTimerRef.current = null;
      }
    };
  }, [
    activeWorkspaceId,
    debouncedLoadChangedFileState,
    debouncedLoadWorkspaceData,
    isCodeEditorFocused,
    refreshActiveWorkspaceState,
    workspaceEventsReconnectNonce,
  ]);

  useEffect(() => {
    selectedFilePathRef.current = selectedFilePath;
  }, [selectedFilePath]);

  useEffect(() => {
    // The chat composer (and thus its inline reference chips) is keyed by
    // workspace and remounts on switch; just clear any editor highlight here.
    codeMirrorViewRef.current?.dispatch({ effects: clearContextLineHighlightEffect.of(null) });
  }, [activeWorkspaceId]);

  useEffect(() => {
    if (!showToolPicker) return;
    function handleClickOutside(event: MouseEvent) {
      if (toolPickerRef.current && !toolPickerRef.current.contains(event.target as Node)) {
        setShowToolPicker(false);
      }
    }
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, [showToolPicker]);

  useEffect(() => {
    if (!isWorkspaceMenuOpen) return;

    function handleClickOutside(event: MouseEvent) {
      if (
        workspaceDropdownRef.current &&
        !workspaceDropdownRef.current.contains(event.target as Node)
      ) {
        setIsWorkspaceMenuOpen(false);
      }
    }

    function handleEscape(event: KeyboardEvent) {
      if (event.key === 'Escape') {
        if (editingWorkspaceNameId) {
          setEditingWorkspaceNameId(null);
          setWorkspaceNameDraft('');
          return;
        }
        setIsWorkspaceMenuOpen(false);
      }
    }

    document.addEventListener('mousedown', handleClickOutside);
    document.addEventListener('keydown', handleEscape);
    return () => {
      document.removeEventListener('mousedown', handleClickOutside);
      document.removeEventListener('keydown', handleEscape);
    };
  }, [isWorkspaceMenuOpen, editingWorkspaceNameId]);

  useEffect(() => {
    if (!isWorkspaceMenuOpen) {
      setDeleteConfirmWorkspaceId(null);
      setEditingWorkspaceNameId(null);
      setWorkspaceNameDraft('');
      setWorkspacePickerSearch('');
      return;
    }
    // Compute fixed dropdown position so it draws over iframes without layout shift
    function computePosition() {
      if (!workspaceDropdownRef.current) return;
      const rect = workspaceDropdownRef.current.getBoundingClientRect();
      setWorkspaceDropdownPosition({ top: rect.bottom, left: rect.left });
    }
    computePosition();
    window.addEventListener('scroll', computePosition, true);
    window.addEventListener('resize', computePosition);
    // autofocus filter input when menu opens (only when search is rendered)
    window.setTimeout(() => workspacePickerSearchInputRef.current?.focus(), 0);
    return () => {
      window.removeEventListener('scroll', computePosition, true);
      window.removeEventListener('resize', computePosition);
    };
  }, [isWorkspaceMenuOpen]);

  useEffect(() => {
    if (!activeWorkspaceId) {
      setExpandedFolders(new Set());
      return;
    }

    try {
      const raw = window.localStorage.getItem(getExpandedFoldersStorageKey(activeWorkspaceId));
      if (!raw) {
        setExpandedFolders(new Set());
        return;
      }

      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed)) {
        setExpandedFolders(new Set());
        return;
      }

      setExpandedFolders(
        new Set(parsed.filter((value): value is string => typeof value === 'string')),
      );
    } catch {
      setExpandedFolders(new Set());
    }
  }, [activeWorkspaceId]);

  useEffect(() => {
    setExpandedFolders((current) => {
      const next = new Set(Array.from(current).filter((path) => folderPaths.has(path)));
      if (next.size === current.size) {
        return current;
      }
      return next;
    });
  }, [folderPaths]);

  useEffect(() => {
    if (!activeWorkspaceId) return;
    window.localStorage.setItem(
      getExpandedFoldersStorageKey(activeWorkspaceId),
      JSON.stringify(Array.from(expandedFolders)),
    );
  }, [activeWorkspaceId, expandedFolders]);

  useEffect(() => {
    if (!selectedFilePath) return;
    const ancestors = getAncestorFolderPaths(selectedFilePath);
    if (ancestors.length === 0) return;

    setExpandedFolders((current) => {
      const next = new Set(current);
      let changed = false;
      for (const folderPath of ancestors) {
        if (!next.has(folderPath)) {
          next.add(folderPath);
          changed = true;
        }
      }
      return changed ? next : current;
    });
  }, [selectedFilePath]);

  const handleCreateWorkspace = useCallback(async () => {
    setError(null);

    try {
      const task = await api.queueUserSpaceWorkspaceCreate({});
      latestQueuedWorkspaceCreateTaskIdRef.current = task.task_id;
      setCreatingWorkspaceTasks((current) => ({
        ...current,
        [task.task_id]: task,
      }));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to queue workspace creation');
    }
  }, []);

  const handleDuplicateWorkspace = useCallback(async (workspaceId: string) => {
    setError(null);

    try {
      const task = await api.queueUserSpaceWorkspaceDuplicate(workspaceId, {});
      setDuplicatingWorkspaceTasks((current) => ({
        ...current,
        [task.task_id]: task,
      }));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to queue workspace duplication');
    }
  }, []);

  useEffect(() => {
    creatingWorkspaceTasksRef.current = creatingWorkspaceTasks;
  }, [creatingWorkspaceTasks]);

  useEffect(() => {
    if (activeWorkspaceCreateTaskCount === 0) {
      return;
    }

    let cancelled = false;
    let pollInFlight = false;

    const pollCreateTasks = async () => {
      if (pollInFlight) {
        return;
      }
      const tasks = Object.values(creatingWorkspaceTasksRef.current).filter(
        (task) => !isWorkspaceCreateTaskTerminal(task.phase),
      );
      if (tasks.length === 0) {
        return;
      }
      pollInFlight = true;

      try {
        const results = await Promise.all(
          tasks.map(async (task) => {
            try {
              const status = await api.getUserSpaceWorkspaceCreateTask(task.task_id);
              return { task, status, error: null as Error | null };
            } catch (error) {
              return {
                task,
                status: null as UserSpaceWorkspaceCreateTask | null,
                error: error as Error,
              };
            }
          }),
        );

        if (cancelled) {
          return;
        }

        const terminalTaskIds = new Set<string>();
        const completedTasks: UserSpaceWorkspaceCreateTask[] = [];
        const updatedTasks: Record<string, UserSpaceWorkspaceCreateTask> = {};
        let nextError: string | null = null;

        for (const result of results) {
          if (result.status) {
            if (isWorkspaceCreateTaskTerminal(result.status.phase)) {
              terminalTaskIds.add(result.status.task_id);
              if (result.status.phase === 'completed' && result.status.workspace_id) {
                completedTasks.push(result.status);
              }
              if (result.status.phase === 'failed' && !nextError) {
                nextError =
                  result.status.error?.trim() ||
                  `Failed to create ${result.status.workspace_name || 'workspace'}`;
              }
            } else {
              updatedTasks[result.status.task_id] = result.status;
            }
            continue;
          }

          if (result.error instanceof ApiError && result.error.status === 404) {
            terminalTaskIds.add(result.task.task_id);
            continue;
          }

          if (!nextError && result.error instanceof Error) {
            nextError = result.error.message;
          }
        }

        setCreatingWorkspaceTasks((current) => {
          const next = { ...current };
          for (const taskId of terminalTaskIds) {
            delete next[taskId];
          }
          for (const [taskId, task] of Object.entries(updatedTasks)) {
            next[taskId] = task;
          }
          return next;
        });

        if (nextError) {
          setError(nextError);
        }

        if (terminalTaskIds.size > 0) {
          if (completedTasks.length > 0) setWorkspaceListError(null);
          try {
            await loadWorkspaces();
          } catch (error) {
            if (!nextError && error instanceof Error) {
              setError(error.message);
            }
          }
        }

        if (cancelled || completedTasks.length === 0) {
          return;
        }

        completedTasks.sort(
          (left, right) => Date.parse(left.queued_at) - Date.parse(right.queued_at),
        );
        const autoSelectTask =
          completedTasks.find(
            (task) => task.task_id === latestQueuedWorkspaceCreateTaskIdRef.current,
          ) ?? (!activeWorkspaceIdRef.current ? completedTasks[completedTasks.length - 1] : null);

        if (autoSelectTask?.workspace_id) {
          if (latestQueuedWorkspaceCreateTaskIdRef.current === autoSelectTask.task_id) {
            latestQueuedWorkspaceCreateTaskIdRef.current = null;
          }
          setRuntimeStatus(null);
          setPreviewLiveDataConnections([]);
          selectActiveWorkspace(autoSelectTask.workspace_id);
        }
      } finally {
        pollInFlight = false;
      }
    };

    void pollCreateTasks();
    const intervalId = window.setInterval(() => {
      void pollCreateTasks();
    }, USERSPACE_WORKSPACE_CREATE_TASK_POLL_INTERVAL_MS);

    return () => {
      cancelled = true;
      window.clearInterval(intervalId);
    };
  }, [activeWorkspaceCreateTaskCount, loadWorkspaces, selectActiveWorkspace]);

  useEffect(() => {
    duplicatingWorkspaceTasksRef.current = duplicatingWorkspaceTasks;
  }, [duplicatingWorkspaceTasks]);

  useEffect(() => {
    if (activeWorkspaceDuplicateTaskCount === 0) {
      return;
    }

    let cancelled = false;
    let pollInFlight = false;

    const pollDuplicateTasks = async () => {
      if (pollInFlight) {
        return;
      }
      const tasks = Object.values(duplicatingWorkspaceTasksRef.current).filter(
        (task) => !isWorkspaceDuplicateTaskTerminal(task.phase),
      );
      if (tasks.length === 0) {
        return;
      }
      pollInFlight = true;

      try {
        const results = await Promise.all(
          tasks.map(async (task) => {
            try {
              const status = await api.getUserSpaceWorkspaceDuplicateTask(task.task_id);
              return { task, status, error: null as Error | null };
            } catch (error) {
              return {
                task,
                status: null as UserSpaceWorkspaceDuplicateTask | null,
                error: error as Error,
              };
            }
          }),
        );

        if (cancelled) {
          return;
        }

        const terminalTaskIds = new Set<string>();
        const updatedTasks: Record<string, UserSpaceWorkspaceDuplicateTask> = {};
        let nextError: string | null = null;

        for (const result of results) {
          if (result.status) {
            if (isWorkspaceDuplicateTaskTerminal(result.status.phase)) {
              terminalTaskIds.add(result.status.task_id);
              if (result.status.phase === 'failed' && !nextError) {
                nextError =
                  result.status.error?.trim() ||
                  `Failed to duplicate ${result.status.workspace_name || 'workspace'}`;
              }
            } else {
              updatedTasks[result.status.task_id] = result.status;
            }
            continue;
          }

          if (result.error instanceof ApiError && result.error.status === 404) {
            terminalTaskIds.add(result.task.task_id);
            continue;
          }

          if (!nextError && result.error instanceof Error) {
            nextError = result.error.message;
          }
        }

        setDuplicatingWorkspaceTasks((current) => {
          const next = { ...current };
          for (const taskId of terminalTaskIds) {
            delete next[taskId];
          }
          for (const [taskId, task] of Object.entries(updatedTasks)) {
            next[taskId] = task;
          }
          return next;
        });

        if (nextError) {
          setError(nextError);
        }

        if (terminalTaskIds.size > 0) {
          try {
            await loadWorkspaces();
          } catch {
            // Best-effort refresh after duplicate.
          }
        }
      } finally {
        pollInFlight = false;
      }
    };

    void pollDuplicateTasks();
    const intervalId = window.setInterval(() => {
      void pollDuplicateTasks();
    }, USERSPACE_WORKSPACE_DUPLICATE_TASK_POLL_INTERVAL_MS);

    return () => {
      cancelled = true;
      window.clearInterval(intervalId);
    };
  }, [activeWorkspaceDuplicateTaskCount, loadWorkspaces]);

  const loadSelectedFile = useCallback(
    async (workspaceId: string, path: string) => {
      const owner = getEditorDocumentOwner(workspaceId, path);
      if (fileContentOwnerRef.current === owner || selectedFileLoadInFlightRef.current === owner) {
        return;
      }

      const requestId = ++selectedFileLoadRequestIdRef.current;
      selectedFileLoadInFlightRef.current = owner;
      const isStale = () =>
        requestId !== selectedFileLoadRequestIdRef.current ||
        selectedFilePathRef.current !== path ||
        activeWorkspaceIdRef.current !== workspaceId ||
        fileContentOwnerRef.current === owner;
      const hasWorkspaceFiles = filesWorkspaceIdRef.current === workspaceId;

      try {
        const selectedMeta = hasWorkspaceFiles
          ? files.find((file) => file.path === path)
          : undefined;
        const selectedUpdatedAt = selectedMeta?.updated_at ?? '';
        const cached = hasWorkspaceFiles ? fileContentCacheRef.current[path] : undefined;

        if (cached && cached.updatedAt === selectedUpdatedAt) {
          if (isStale()) return;
          setEditorDocument(owner, cached.content);
          setFileDirty(false);
          setSelectedFileArtifactType(cached.artifactType ?? null);
          setSelectedFileUnsupportedMessage(cached.unsupportedMessage ?? null);
          setError(null);
          return;
        }

        const file = await api.getUserSpaceFile(workspaceId, path);
        if (isStale()) return;
        setEditorDocument(owner, file.content);
        setSelectedFileArtifactType(file.artifact_type ?? null);
        setFileContentCache((current) => ({
          ...current,
          [file.path]: {
            content: file.content,
            updatedAt: selectedUpdatedAt,
            artifactType: file.artifact_type ?? null,
          },
        }));
        setFileDirty(false);
        setSelectedFileUnsupportedMessage(null);
        setError(null);
      } catch (err) {
        if (isStale()) return;
        const unsupportedMessage = getUnsupportedEditorFileMessage(err);
        if (unsupportedMessage) {
          const selectedMeta = hasWorkspaceFiles
            ? files.find((file) => file.path === path)
            : undefined;
          setEditorDocument(owner, '');
          setFileDirty(false);
          setSelectedFileArtifactType(null);
          setSelectedFileUnsupportedMessage(unsupportedMessage);
          setFileContentCache((current) => ({
            ...current,
            [path]: {
              content: '',
              updatedAt: selectedMeta?.updated_at ?? '',
              artifactType: null,
              unsupportedMessage,
            },
          }));
          setError(null);
          return;
        }

        setSelectedFileArtifactType(null);
        setSelectedFileUnsupportedMessage(null);
        setError(err instanceof Error ? err.message : 'Failed to open file');
      } finally {
        if (selectedFileLoadInFlightRef.current === owner) {
          selectedFileLoadInFlightRef.current = null;
        }
      }
    },
    [files, setEditorDocument],
  );

  const handleSelectFile = useCallback(
    async (path: string) => {
      if (!activeWorkspaceId) return;

      selectedFilePathRef.current = path;
      setSelectedFilePath(path);
      await loadSelectedFile(activeWorkspaceId, path);
    },
    [activeWorkspaceId, loadSelectedFile],
  );

  useEffect(() => {
    if (
      !activeWorkspaceId ||
      !selectedFilePath ||
      filesWorkspaceIdRef.current !== activeWorkspaceId ||
      fileContentOwner === currentDocumentOwner ||
      selectedFileLoadInFlightRef.current === currentDocumentOwner
    ) {
      return;
    }
    void loadSelectedFile(activeWorkspaceId, selectedFilePath);
  }, [
    activeWorkspaceId,
    currentDocumentOwner,
    fileContentOwner,
    loadSelectedFile,
    selectedFilePath,
  ]);

  const handleTreeFileSelect = useCallback(
    (filePath: string) => {
      treeFileHoverSuppressRef.current = filePath;
      diffHover.dismiss();
      void handleSelectFile(filePath);
    },
    [diffHover, handleSelectFile],
  );

  const handleAddFileContextReference = useCallback(
    async (path: string) => {
      if (!activeWorkspaceId) return;

      try {
        const selectedMeta = files.find((file) => file.path === path);
        const selectedUpdatedAt = selectedMeta?.updated_at ?? '';
        const cached = fileContentCacheRef.current[path];
        if (cached?.unsupportedMessage && cached.updatedAt === selectedUpdatedAt) {
          setError(cached.unsupportedMessage);
          return;
        }
        const content =
          path === selectedFilePath && fileContentOwner === currentDocumentOwner
            ? fileContent
            : cached && cached.updatedAt === selectedUpdatedAt
              ? cached.content
              : (await api.getUserSpaceFile(activeWorkspaceId, path)).content;
        const trimmed = trimContextContent(content);
        const referenceBase = {
          path,
          source: 'file' as const,
        };
        const fileReference: ChatContextReference = {
          ...referenceBase,
          id: buildChatContextReferenceId(referenceBase),
          content: trimmed.content,
          contentTruncated: trimmed.truncated,
        };

        // Focus the composer so the chip inserts at the caret, then insert. The
        // composer itself dedupes a file reference for a path already present.
        insertContextReferenceRef.current?.(fileReference);
        setError(null);
      } catch (err) {
        const unsupportedMessage = getUnsupportedEditorFileMessage(err);
        if (unsupportedMessage) {
          const selectedMeta = files.find((file) => file.path === path);
          setFileContentCache((current) => ({
            ...current,
            [path]: {
              content: '',
              updatedAt: selectedMeta?.updated_at ?? '',
              artifactType: null,
              unsupportedMessage,
            },
          }));
        }
        setError(
          unsupportedMessage ?? (err instanceof Error ? err.message : 'Failed to add file context'),
        );
      }
    },
    [
      activeWorkspaceId,
      currentDocumentOwner,
      fileContent,
      fileContentOwner,
      files,
      selectedFilePath,
    ],
  );

  const handleRegisterContextReferenceInserter = useCallback(
    (insert: ((reference: ChatContextReference) => void) | null) => {
      insertContextReferenceRef.current = insert;
    },
    [],
  );

  const handleContextReferencesChange = useCallback((refs: ChatContextReference[]) => {
    const nextPaths = new Set(refs.map((ref) => ref.path));
    setChatContextReferencePaths((current) => {
      if (current.size === nextPaths.size && [...current].every((path) => nextPaths.has(path))) {
        return current;
      }
      return nextPaths;
    });
  }, []);

  const handleOpenChatContextReference = useCallback(
    async (reference: ChatContextReference) => {
      await handleSelectFile(reference.path);

      window.requestAnimationFrame(() => {
        const view = codeMirrorViewRef.current;
        if (!view || !view.dom.isConnected || selectedFilePathRef.current !== reference.path)
          return;
        if (!reference.startLine) {
          view.dispatch({ effects: clearContextLineHighlightEffect.of(null) });
          view.focus();
          return;
        }

        const startLineNumber = Math.min(reference.startLine, view.state.doc.lines);
        const endLineNumber = Math.min(
          reference.endLine ?? reference.startLine,
          view.state.doc.lines,
        );
        const startLine = view.state.doc.line(startLineNumber);
        const endLine = view.state.doc.line(Math.max(startLineNumber, endLineNumber));
        const lineRanges = [];
        for (let lineNumber = startLine.number; lineNumber <= endLine.number; lineNumber += 1) {
          lineRanges.push({ from: view.state.doc.line(lineNumber).from });
        }

        view.dispatch({
          selection: { anchor: startLine.from, head: endLine.to },
          effects: [
            setContextLineHighlightEffect.of(lineRanges),
            EditorView.scrollIntoView(startLine.from, { y: 'center' }),
          ],
        });
        view.focus();
      });
    },
    [handleSelectFile],
  );

  const handleCreateSnapshot = useCallback(async () => {
    if (!activeWorkspaceId || !canEditWorkspace) return;
    setCreatingSnapshot(true);
    try {
      await api.createUserSpaceSnapshot(activeWorkspaceId, {
        message: 'Manual snapshot',
        ...(activeWorkspaceConversationId
          ? { conversation_id: activeWorkspaceConversationId }
          : {}),
      });
      // Reset all per-file changed/acknowledged markers after snapshot baseline resets.
      setChangedFiles(new Set());
      setAcknowledgedFiles(new Set());
      setFileDirty(false);
      // Refresh snapshots list if panel is open.
      setSnapshotsLoadedForWorkspace(null);
      await refreshActiveWorkspaceState();
      await loadChangedFileState(activeWorkspaceId);
      if (showSnapshots) {
        await loadSnapshots(activeWorkspaceId);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create snapshot');
    } finally {
      setCreatingSnapshot(false);
    }
  }, [
    activeWorkspaceId,
    activeWorkspaceConversationId,
    canEditWorkspace,
    loadChangedFileState,
    loadSnapshots,
    refreshActiveWorkspaceState,
    showSnapshots,
  ]);

  const handleSaveTreeFile = useCallback(
    async (filePath: string) => {
      if (!activeWorkspaceId || !canEditWorkspace) return;
      setSavingTreeFile(filePath);
      try {
        const selectedDocumentMatches =
          filePath === selectedFilePath && fileContentOwner === currentDocumentOwner;
        const source = selectedDocumentMatches
          ? { content: fileContent, artifactType: selectedFileArtifactType ?? undefined }
          : await api.getUserSpaceFile(activeWorkspaceId, filePath).then((file) => ({
              content: file.content,
              artifactType: file.artifact_type ?? undefined,
            }));
        await api.upsertUserSpaceFile(activeWorkspaceId, filePath, {
          content: source.content,
          artifact_type: source.artifactType,
        });
        const changedFileState = await api.acknowledgeUserSpaceChangedFilePath(activeWorkspaceId, {
          path: filePath,
        });
        setChangedFiles(new Set(changedFileState.changed_file_paths));
        setAcknowledgedFiles(new Set(changedFileState.acknowledged_changed_file_paths));
        // If saving the currently selected file, clear its editor dirty flag too.
        if (filePath === selectedFilePathRef.current) {
          setFileDirty(false);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to save file');
      } finally {
        setSavingTreeFile(null);
      }
    },
    [
      activeWorkspaceId,
      canEditWorkspace,
      currentDocumentOwner,
      fileContent,
      fileContentOwner,
      selectedFileArtifactType,
      selectedFilePath,
    ],
  );

  const handleWorkspaceToolSelectionChange = useCallback(
    (selection: UserSpaceToolSelection) => {
      if (!activeWorkspace || !canEditWorkspace) return;
      const workspaceId = activeWorkspace.id;
      setPendingWorkspaceToolSelection({ workspaceId, selection });
      setSavingWorkspaceTools(true);

      if (workspaceToolSelectionSaveTimerRef.current) {
        clearTimeout(workspaceToolSelectionSaveTimerRef.current);
      }
      const seq = ++workspaceToolSelectionSaveSeqRef.current;
      workspaceToolSelectionSaveTimerRef.current = setTimeout(() => {
        workspaceToolSelectionSaveTimerRef.current = null;
        void api
          .updateUserSpaceWorkspace(workspaceId, {
            tool_selection_mode: selection.mode,
            selected_tool_ids: selection.toolIds,
            selected_tool_group_ids: selection.toolGroupIds,
          })
          .then((updated) => {
            if (workspaceToolSelectionSaveSeqRef.current !== seq) return;
            setWorkspaces((current) =>
              current.map((workspace) => (workspace.id === updated.id ? updated : workspace)),
            );
            setPendingWorkspaceToolSelection((current) =>
              current?.workspaceId === workspaceId ? null : current,
            );
          })
          .catch((err) => {
            if (workspaceToolSelectionSaveSeqRef.current !== seq) return;
            setPendingWorkspaceToolSelection((current) =>
              current?.workspaceId === workspaceId ? null : current,
            );
            setError(err instanceof Error ? err.message : 'Failed to update tool selection');
          })
          .finally(() => {
            if (workspaceToolSelectionSaveSeqRef.current === seq) {
              setSavingWorkspaceTools(false);
            }
          });
      }, 200);
    },
    [activeWorkspace, canEditWorkspace],
  );

  const handleRequestEnableWorkspaceTool = useCallback((toolId: string) => {
    workspaceToolFocusRequestIdRef.current += 1;
    setWorkspaceToolFocusRequest({ toolId, requestId: workspaceToolFocusRequestIdRef.current });
  }, []);

  const handleToggleWorkspaceToolWriteAccess = useCallback(
    async (toolId: string, enabled: boolean) => {
      if (!activeWorkspace || !isOwner) return;
      const workspaceId = activeWorkspace.id;
      const previousOptions = activeWorkspace.tool_options;
      const nextOptions = getNextWorkspaceToolOptions(previousOptions, toolId, enabled);

      setSavingWorkspaceToolOptions(true);
      setWorkspaces((current) =>
        current.map((workspace) =>
          workspace.id === workspaceId ? { ...workspace, tool_options: nextOptions } : workspace,
        ),
      );
      try {
        const updated = await api.updateUserSpaceWorkspace(workspaceId, {
          tool_options: nextOptions,
        });
        setWorkspaces((current) =>
          current.map((workspace) => (workspace.id === updated.id ? updated : workspace)),
        );
      } catch (err) {
        setWorkspaces((current) =>
          current.map((workspace) =>
            workspace.id === workspaceId
              ? { ...workspace, tool_options: previousOptions }
              : workspace,
          ),
        );
        setError(err instanceof Error ? err.message : 'Failed to update workspace tool options');
      } finally {
        setSavingWorkspaceToolOptions(false);
      }
    },
    [activeWorkspace, isOwner],
  );

  const getWorkspaceToolMenuItems = useCallback(
    (tool: UserSpaceAvailableTool) => {
      if (!activeWorkspace) return [];
      const checked = isUserSpaceToolWriteEnabledForWorkspace(tool, workspaceToolOptions);
      const isAdmin = currentUser.role === 'admin';
      if (!isOwner && !isAdmin) {
        return [
          {
            label: 'Enable write access for this workspace',
            description: 'Only the workspace owner or an admin can change this.',
            checked,
            disabled: true,
            onChange: () => undefined,
          },
        ];
      }
      if (!canManageUserSpaceToolWriteForWorkspace(tool, isOwner, isAdmin)) {
        return [
          {
            label: 'Enable write access for this workspace',
            description: getWorkspaceToolReadOnlyDescription(
              isAdmin,
              tool.id,
              onNavigateToTools,
              true,
            ),
            checked,
            disabled: true,
            onChange: () => undefined,
          },
        ];
      }
      return [
        {
          label: 'Enable write access for this workspace',
          description:
            'Allow this workspace app to make changes to the underlying data with this tool.',
          checked,
          disabled: savingWorkspaceToolOptions,
          onChange: () => void handleToggleWorkspaceToolWriteAccess(tool.id, !checked),
        },
      ];
    },
    [
      activeWorkspace,
      handleToggleWorkspaceToolWriteAccess,
      currentUser.role,
      isOwner,
      onNavigateToTools,
      savingWorkspaceToolOptions,
      workspaceToolOptions,
    ],
  );

  const getWorkspaceToolStatusBadge = useCallback(
    (tool: UserSpaceAvailableTool, context: ToolSelectorStatusBadgeContext) => {
      if (!context.selected || !context.available) return null;
      const state = getUserSpaceToolWorkspaceWriteState(tool, workspaceToolOptions);
      return getWorkspaceToolStatusBadgeForState(state === 'enabled' ? 'enabled' : 'eligible');
    },
    [workspaceToolOptions],
  );

  const handleWorkspaceBuiltInToolsChange = useCallback(
    (controls: WorkspaceBuiltInToolControls | null) => {
      setWorkspaceBuiltInToolControls(controls);
    },
    [],
  );

  useEffect(() => {
    setWorkspaceBuiltInToolControls(null);
  }, [activeWorkspaceId]);

  useEffect(() => {
    return () => {
      if (workspaceToolSelectionSaveTimerRef.current) {
        clearTimeout(workspaceToolSelectionSaveTimerRef.current);
      }
    };
  }, []);

  const [sqliteInspectorOpen, setSqliteInspectorOpen] = useState(false);
  const [sqliteHasTables, setSqliteHasTables] = useState(false);

  const refreshSqliteHasTables = useCallback(async (workspaceId: string) => {
    try {
      const result = await api.listUserSpaceSqliteDatabases(workspaceId);
      setSqliteHasTables(
        result.databases.some(
          (database) =>
            (database as { initialized?: boolean }).initialized !== false &&
            database.table_count > 0,
        ),
      );
    } catch {
      setSqliteHasTables(false);
    }
  }, []);

  useEffect(() => {
    if (!activeWorkspaceId) {
      setSqliteHasTables(false);
      return;
    }
    void refreshSqliteHasTables(activeWorkspaceId);
  }, [activeWorkspaceId, refreshSqliteHasTables]);

  const handleOpenSqliteInspector = useCallback(() => {
    if (!activeWorkspaceId) return;
    setSqliteInspectorOpen(true);
  }, [activeWorkspaceId]);

  const handleCloseSqliteInspector = useCallback(() => {
    setSqliteInspectorOpen(false);
    if (activeWorkspaceId) {
      void refreshSqliteHasTables(activeWorkspaceId);
    }
  }, [activeWorkspaceId, refreshSqliteHasTables]);

  const handleSqlitePersistencePromoted = useCallback(
    (workspaceId: string) => {
      if (!activeWorkspaceId || workspaceId !== activeWorkspaceId) return;
      setWorkspaces((current) =>
        current.map((ws) =>
          ws.id === activeWorkspaceId ? { ...ws, sqlite_persistence_mode: 'include' } : ws,
        ),
      );
    },
    [activeWorkspaceId],
  );

  const handleWorkspaceScmSyncComplete = useCallback(
    async (response: UserSpaceWorkspaceScmSyncResponse) => {
      setWorkspaces((current) =>
        current.map((ws) =>
          ws.id === response.workspace_id
            ? { ...ws, scm: response.scm as UserSpaceWorkspaceScmStatus }
            : ws,
        ),
      );
      if (activeWorkspaceId === response.workspace_id) {
        await Promise.all([
          loadWorkspaceData(response.workspace_id),
          loadChangedFileState(response.workspace_id),
          loadSnapshots(response.workspace_id),
        ]);
      }
    },
    [activeWorkspaceId, loadChangedFileState, loadSnapshots, loadWorkspaceData],
  );

  const handleAskAgentToPrepareWorkspace = useCallback(
    async (prompt: string) => {
      if (!userspaceGenerationEnabled || !activeWorkspaceId) return;
      expandChat();
      setError(null);

      // Serialize after available-models to avoid a false-positive "no models configured" error.
      refreshAvailableModels();
      const readyState = await awaitAvailableModelsReady();

      const hasAnyModel = readyState.models.length > 0;
      if (!hasAnyModel) {
        setError('No LLM configured. Please configure an LLM in Settings.');
        return;
      }

      try {
        const conversation = await api.createConversation(undefined, activeWorkspaceId);

        updateActiveWorkspaceConversationId(conversation.id);
        setActiveWorkspaceChatSnapshot((current) => ({
          conversations: [
            conversation,
            ...(current?.conversations.filter((item) => item.id !== conversation.id) ?? []),
          ],
          interrupted_conversation_ids: current?.interrupted_conversation_ids ?? [],
          selected_conversation_id: conversation.id,
          active_task: null,
          interrupted_task: null,
        }));

        await api.sendMessageBackground(conversation.id, prompt, activeWorkspaceId);
      } catch (err) {
        setError(getApiErrorMessage(err, 'Failed to ask the agent to prepare the workspace'));
      }
    },
    [
      activeWorkspaceId,
      awaitAvailableModelsReady,
      expandChat,
      userspaceGenerationEnabled,
      refreshAvailableModels,
      updateActiveWorkspaceConversationId,
    ],
  );

  const handleUserMessageSubmitted = useCallback(
    async (_message: string) => {
      if (!activeWorkspaceId || !canEditWorkspace) return;
      await loadWorkspaceData(activeWorkspaceId);
    },
    [activeWorkspaceId, canEditWorkspace, loadWorkspaceData],
  );

  const handleLiveDataWarningChange = useCallback((warning: string | null) => {
    setRuntimeStatus((prev) => (prev ? { ...prev, live_data_warning: warning } : prev));
  }, []);

  const handleLiveDataTimeout = useCallback(
    (message: string, timeoutSeconds?: number | null) => {
      const normalized = message.trim();
      if (!normalized) return;
      const signature = `${activeWorkspaceId ?? ''}:${timeoutSeconds ?? ''}:${normalized}`;
      setRuntimeStatus((prev) => (prev ? { ...prev, live_data_warning: normalized } : prev));
      setPreviewNotice({
        id: Date.now(),
        message: normalized,
        tone: 'error',
      });
      if (lastLiveDataTimeoutToastRef.current === signature) return;
      lastLiveDataTimeoutToastRef.current = signature;

      if (currentUser.role === 'admin' && onNavigateToTools) {
        toast.error(
          <>
            {normalized}{' '}
            <a
              href="#"
              onClick={(event) => {
                event.preventDefault();
                onNavigateToTools('connections');
              }}
              style={{ color: 'inherit', textDecoration: 'underline' }}
            >
              Open Tool Connections
            </a>
          </>,
          12000,
        );
        return;
      }

      toast.error(normalized, 12000);
    },
    [activeWorkspaceId, currentUser.role, onNavigateToTools, toast],
  );

  const handlePreviewOverlayMessage = useCallback(
    (message: string, tone: Exclude<UserSpaceStatusOverlayTone, 'status'> = 'error') => {
      const normalized = message.trim();
      if (!normalized) return;
      setPreviewNotice({
        id: Date.now(),
        message: normalized,
        tone,
      });
    },
    [],
  );

  const handleRestoreSnapshot = useCallback(
    async (snapshotId: string, snapshotBranchId?: string) => {
      if (!activeWorkspaceId || !canEditWorkspace) return;
      const wait = (ms: number) => new Promise((resolve) => window.setTimeout(resolve, ms));

      const waitForRestoredCursor = async (
        workspaceId: string,
        expectedSnapshotId: string,
      ): Promise<void> => {
        const maxAttempts = 18;
        for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
          try {
            const timeline = await api.getUserSpaceSnapshotTimeline(workspaceId);
            setSnapshots(timeline.snapshots);
            setSnapshotBranches(timeline.branches);
            setCurrentSnapshotId(timeline.current_snapshot_id ?? null);
            setCurrentSnapshotBranchId(timeline.current_branch_id ?? null);
            setSnapshotsLoadedForWorkspace(workspaceId);
            if (timeline.current_snapshot_id === expectedSnapshotId) {
              return;
            }
          } catch {
            // Keep polling; final refresh happens below regardless.
          }
          await wait(250);
        }
      };

      setNavigatingSnapshots(true);
      setRestoringSnapshotId(snapshotId);
      try {
        if (snapshotBranchId && snapshotBranchId !== currentSnapshotBranchId) {
          const timeline = await api.switchUserSpaceSnapshotBranch(activeWorkspaceId, {
            branch_id: snapshotBranchId,
          });
          setSnapshots(timeline.snapshots);
          setSnapshotBranches(timeline.branches);
          setCurrentSnapshotId(timeline.current_snapshot_id ?? null);
          setCurrentSnapshotBranchId(timeline.current_branch_id ?? null);
        }

        const restoreResult = await api.restoreUserSpaceSnapshot(activeWorkspaceId, snapshotId);
        await waitForRestoredCursor(
          activeWorkspaceId,
          restoreResult.restored_snapshot_id || snapshotId,
        );
        setChangedFiles(new Set());
        setAcknowledgedFiles(new Set());
        setFileDirty(false);
        setSnapshotsLoadedForWorkspace(null);
        await Promise.all([
          loadWorkspaceData(activeWorkspaceId),
          loadChangedFileState(activeWorkspaceId),
          loadSnapshots(activeWorkspaceId),
        ]);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to restore snapshot');
      } finally {
        setRestoringSnapshotId(null);
        setNavigatingSnapshots(false);
      }
    },
    [
      activeWorkspaceId,
      canEditWorkspace,
      currentSnapshotBranchId,
      loadChangedFileState,
      loadSnapshots,
      loadWorkspaceData,
    ],
  );

  const handleMessageSnapshotRestored = useCallback(
    async (details?: { rolledBackSnapshot?: boolean; requiresRuntimeRestart?: boolean }) => {
      if (!activeWorkspaceId) return;
      // The chat panel already updated the conversation. Refresh workspace data,
      // changed-file markers, and the snapshots timeline (cursor moves).
      setChangedFiles(new Set());
      setAcknowledgedFiles(new Set());
      setFileDirty(false);
      setSnapshotsLoadedForWorkspace(null);
      if (details?.rolledBackSnapshot && details.requiresRuntimeRestart) {
        setPreviewNotice({
          id: Date.now(),
          tone: 'success',
          message: 'Snapshot rolled back. Restart the runtime container to reload the preview.',
        });
      }
      try {
        await Promise.all([
          loadWorkspaceData(activeWorkspaceId),
          loadChangedFileState(activeWorkspaceId),
          loadSnapshots(activeWorkspaceId),
        ]);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to refresh after snapshot restore');
      }
    },
    [activeWorkspaceId, loadChangedFileState, loadSnapshots, loadWorkspaceData],
  );

  const handleSnapshotNavigate = useCallback(
    (snapshotId: string) => {
      if (!activeWorkspaceId) return;
      setActiveSnapshotFileDiff(null);
      setActiveSnapshotFileDiffKey(null);
      setActiveSnapshotFileDiffLoading(false);
      setActiveSnapshotFileDiffError(null);
      focusedSnapshotNavigationTargetRef.current = null;
      setSnapshotNavigationNotice(null);
      setShowSnapshots(true);
      setSnapshotNavigationTarget({ workspaceId: activeWorkspaceId, snapshotId });
    },
    [activeWorkspaceId],
  );

  const handleSnapshotRestoreChoice = useCallback(
    (snapshot: UserSpaceSnapshot) => {
      if (isOwner && snapshot.has_sqlite_history) {
        setLinkedSnapshotRestoreId(snapshot.id);
        return;
      }
      void handleRestoreSnapshot(snapshot.id, snapshot.branch_id);
    },
    [handleRestoreSnapshot, isOwner],
  );

  const handleBranchSwitch = useCallback(
    (_branchId: string | null, associatedSnapshotId: string | null) => {
      // Switching branches MUST always prompt the user before restoring the
      // associated workspace snapshot, even when the active user can edit the
      // workspace. The snapshot restore is destructive (overwrites uncommitted
      // workspace state) so we never auto-apply it.
      if (!associatedSnapshotId) {
        setBranchRestoreSnapshotId(null);
        return;
      }
      setBranchRestoreSnapshotId(associatedSnapshotId);
      if (activeWorkspaceId && snapshotsLoadedForWorkspace !== activeWorkspaceId) {
        void loadSnapshots(activeWorkspaceId);
      }
    },
    [activeWorkspaceId, loadSnapshots, snapshotsLoadedForWorkspace],
  );

  // Triggered by the chat panel whenever something happens that may have
  // produced or moved a userspace snapshot (chat-branch auto-snapshot,
  // walkback restore, live agent `create_userspace_snapshot` tool calls).
  // We refresh the snapshots timeline only when the snapshots panel is
  // currently open, to avoid pointless network chatter.
  const handleSnapshotsMaybeChanged = useCallback(() => {
    if (!activeWorkspaceId) return;
    if (!showSnapshots) return;
    void loadSnapshots(activeWorkspaceId);
  }, [activeWorkspaceId, loadSnapshots, showSnapshots]);

  const handleConfirmBranchRestore = useCallback(() => {
    if (branchRestoreSnapshotId) {
      const snapshot = snapshots.find((candidate) => candidate.id === branchRestoreSnapshotId);
      if (snapshot) {
        handleSnapshotRestoreChoice(snapshot);
      } else {
        void handleRestoreSnapshot(branchRestoreSnapshotId);
      }
    }
    setBranchRestoreSnapshotId(null);
  }, [branchRestoreSnapshotId, handleRestoreSnapshot, handleSnapshotRestoreChoice, snapshots]);

  const handleDismissBranchRestore = useCallback(() => {
    setBranchRestoreSnapshotId(null);
  }, []);

  const handleStartSnapshotRename = useCallback(
    (snapshot: UserSpaceSnapshot) => {
      if (!canEditWorkspace) return;
      setRenamingSnapshotId(snapshot.id);
      setSnapshotEditValue(snapshot.message ?? '');
    },
    [canEditWorkspace],
  );

  const handleCancelSnapshotRename = useCallback(() => {
    setRenamingSnapshotId(null);
    setSnapshotEditValue('');
  }, []);

  const handleSaveSnapshotRename = useCallback(
    async (snapshotId: string) => {
      if (!activeWorkspaceId || !canEditWorkspace) return;
      const next = snapshotEditValue.trim();
      if (!next) {
        handleCancelSnapshotRename();
        return;
      }
      setSavingSnapshotRename(true);
      try {
        await api.updateUserSpaceSnapshot(activeWorkspaceId, snapshotId, { message: next });
        await loadSnapshots(activeWorkspaceId);
        setRenamingSnapshotId(null);
        setSnapshotEditValue('');
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to rename snapshot');
      } finally {
        setSavingSnapshotRename(false);
      }
    },
    [
      activeWorkspaceId,
      canEditWorkspace,
      handleCancelSnapshotRename,
      loadSnapshots,
      snapshotEditValue,
    ],
  );

  const handleSwitchSnapshotBranch = useCallback(
    async (branchId: string) => {
      if (!activeWorkspaceId || !canEditWorkspace) return;
      setNavigatingSnapshots(true);
      try {
        const timeline = await api.switchUserSpaceSnapshotBranch(activeWorkspaceId, {
          branch_id: branchId,
        });
        setSnapshots(timeline.snapshots);
        setSnapshotBranches(timeline.branches);
        setCurrentSnapshotId(timeline.current_snapshot_id ?? null);
        setCurrentSnapshotBranchId(timeline.current_branch_id ?? null);
        await Promise.all([
          loadWorkspaceData(activeWorkspaceId),
          loadChangedFileState(activeWorkspaceId),
        ]);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to switch snapshot branch');
      } finally {
        setNavigatingSnapshots(false);
      }
    },
    [activeWorkspaceId, canEditWorkspace, loadChangedFileState, loadWorkspaceData],
  );

  const handleCreateSnapshotBranch = useCallback(async () => {
    if (!activeWorkspaceId || !canEditWorkspace) return;
    setNavigatingSnapshots(true);
    try {
      const timeline = await api.createUserSpaceSnapshotBranch(activeWorkspaceId, {});
      setSnapshots(timeline.snapshots);
      setSnapshotBranches(timeline.branches);
      setCurrentSnapshotId(timeline.current_snapshot_id ?? null);
      setCurrentSnapshotBranchId(timeline.current_branch_id ?? null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create branch');
    } finally {
      setNavigatingSnapshots(false);
    }
  }, [activeWorkspaceId, canEditWorkspace]);

  const handlePromoteBranchToMain = useCallback(
    async (branchId: string) => {
      if (!activeWorkspaceId || !canEditWorkspace) return;
      setNavigatingSnapshots(true);
      try {
        const timeline = await api.promoteBranchToMain(activeWorkspaceId, { branch_id: branchId });
        setSnapshots(timeline.snapshots);
        setSnapshotBranches(timeline.branches);
        setCurrentSnapshotId(timeline.current_snapshot_id ?? null);
        setCurrentSnapshotBranchId(timeline.current_branch_id ?? null);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to promote branch to main');
      } finally {
        setNavigatingSnapshots(false);
      }
    },
    [activeWorkspaceId, canEditWorkspace],
  );

  const handleDeleteSnapshot = useCallback(
    async (snapshotId: string) => {
      if (!activeWorkspaceId || !canEditWorkspace) return;
      setDeletingSnapshotId(snapshotId);
      try {
        const timeline = await api.deleteUserSpaceSnapshot(activeWorkspaceId, snapshotId);
        setSnapshots(timeline.snapshots);
        setSnapshotBranches(timeline.branches);
        setCurrentSnapshotId(timeline.current_snapshot_id ?? null);
        setCurrentSnapshotBranchId(timeline.current_branch_id ?? null);
        setSnapshotsLoadedForWorkspace(activeWorkspaceId);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to delete snapshot');
      } finally {
        setDeletingSnapshotId(null);
        setDeleteConfirmSnapshotId(null);
      }
    },
    [activeWorkspaceId, canEditWorkspace],
  );

  const handleStartRuntime = useCallback(async () => {
    if (!activeWorkspaceId || !canEditWorkspace) return;
    setRuntimeBusy(true);
    setRuntimeStatus((prev) =>
      prev
        ? {
            ...prev,
            session_state: 'starting',
            runtime_operation_phase: 'queued',
            last_error: null,
          }
        : prev,
    );
    try {
      await api.startUserSpaceRuntimeSession(activeWorkspaceId);
      await refreshActiveWorkspaceState();
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to start runtime');
    } finally {
      setRuntimeBusy(false);
    }
  }, [activeWorkspaceId, canEditWorkspace, refreshActiveWorkspaceState]);

  const handleStopRuntime = useCallback(async () => {
    if (!activeWorkspaceId || !canEditWorkspace) return;
    setRuntimeBusy(true);
    setRuntimeStatus((prev) => (prev ? { ...prev, session_state: 'stopping' } : prev));
    try {
      await api.stopUserSpaceRuntimeSession(activeWorkspaceId);
      await refreshActiveWorkspaceState();
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to stop runtime');
    } finally {
      setRuntimeBusy(false);
    }
  }, [activeWorkspaceId, canEditWorkspace, refreshActiveWorkspaceState]);

  const handleRestartRuntime = useCallback(async () => {
    if (!activeWorkspaceId || !canEditWorkspace) return;
    setRuntimeBusy(true);
    setRuntimeStatus((prev) =>
      prev
        ? {
            ...prev,
            session_state: 'starting',
            runtime_operation_phase: 'queued',
            last_error: null,
          }
        : prev,
    );
    try {
      await api.restartUserSpaceRuntimeDevserver(activeWorkspaceId);
      await refreshActiveWorkspaceState();
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to restart runtime');
    } finally {
      setRuntimeBusy(false);
    }
  }, [activeWorkspaceId, canEditWorkspace, refreshActiveWorkspaceState]);

  const refreshBridgeCredentials = useCallback(async (): Promise<boolean> => {
    if (!activeWorkspaceId || !canEditWorkspace) return false;
    setRefreshingBridgeCredentials(true);
    try {
      await api.refreshUserSpaceBridgeCredentials(activeWorkspaceId);
      await refreshActiveWorkspaceState();
      return true;
    } catch {
      return false;
    } finally {
      setRefreshingBridgeCredentials(false);
    }
  }, [activeWorkspaceId, canEditWorkspace, refreshActiveWorkspaceState]);

  useEffect(() => {
    if (
      !activeWorkspaceId ||
      !canEditWorkspace ||
      !bridgeStatus ||
      runtimeStatus?.session_state !== 'running' ||
      runtimeBusy ||
      refreshingBridgeCredentials
    ) {
      return;
    }

    const now = Date.now();
    const expiresAtMs = bridgeStatus.expires_at ? parseUtcTimestampMs(bridgeStatus.expires_at) : 0;
    const shouldRefreshBridgeCredentials =
      bridgeStatus.state === 'expired' ||
      (bridgeStatus.state === 'healthy' &&
        expiresAtMs > 0 &&
        expiresAtMs <= now + USERSPACE_BRIDGE_CREDENTIAL_REFRESH_LEAD_MS);

    if (!shouldRefreshBridgeCredentials) {
      return;
    }

    const attemptKey = getBridgeCredentialRefreshAttemptKey(activeWorkspaceId, bridgeStatus);
    const workspaceRefreshState =
      bridgeCredentialAutoRefreshStateRef.current?.workspaceId === activeWorkspaceId
        ? bridgeCredentialAutoRefreshStateRef.current
        : {
            workspaceId: activeWorkspaceId,
            lastAttemptedAt: 0,
            lastAttemptedKey: null,
            lastSuccessfulKey: null,
          };

    if (workspaceRefreshState.lastSuccessfulKey === attemptKey) {
      return;
    }

    if (
      workspaceRefreshState.lastAttemptedAt > 0 &&
      now - workspaceRefreshState.lastAttemptedAt < USERSPACE_BRIDGE_CREDENTIAL_REFRESH_COOLDOWN_MS
    ) {
      return;
    }

    bridgeCredentialAutoRefreshStateRef.current = {
      ...workspaceRefreshState,
      lastAttemptedAt: now,
      lastAttemptedKey: attemptKey,
    };

    void refreshBridgeCredentials().then((succeeded) => {
      const latestWorkspaceRefreshState = bridgeCredentialAutoRefreshStateRef.current;
      if (
        !latestWorkspaceRefreshState ||
        latestWorkspaceRefreshState.workspaceId !== activeWorkspaceId ||
        latestWorkspaceRefreshState.lastAttemptedKey !== attemptKey
      ) {
        return;
      }

      if (succeeded) {
        bridgeCredentialAutoRefreshStateRef.current = {
          ...latestWorkspaceRefreshState,
          lastSuccessfulKey: attemptKey,
        };
      }
    });
  }, [
    activeWorkspaceId,
    bridgeStatus,
    canEditWorkspace,
    refreshBridgeCredentials,
    refreshingBridgeCredentials,
    runtimeBusy,
    runtimeStatus?.session_state,
  ]);

  useEffect(() => {
    void refreshActiveWorkspaceState();
    if (!activeWorkspaceId) return;
    const isTransitional = runtimeDisplayState === 'starting' || runtimeDisplayState === 'stopping';
    let cancelled = false;
    let timer: number | null = null;
    let attempt = 0;

    const nextIntervalMs = () => {
      if (!isPageVisible) {
        return USERSPACE_RUNTIME_BACKGROUND_POLL_INTERVAL_MS;
      }
      if (!isTransitional) {
        return 10000;
      }
      const transitionalBackoff = [2500, 5000, 8000, 12000];
      return transitionalBackoff[Math.min(attempt, transitionalBackoff.length - 1)];
    };

    const scheduleNextPoll = () => {
      if (cancelled) {
        return;
      }
      timer = window.setTimeout(() => {
        void runPoll();
      }, nextIntervalMs());
    };

    const runPoll = async () => {
      await refreshActiveWorkspaceState(false);
      if (isTransitional && isPageVisible) {
        attempt += 1;
      } else {
        attempt = 0;
      }
      scheduleNextPoll();
    };

    scheduleNextPoll();

    return () => {
      cancelled = true;
      if (timer !== null) {
        window.clearTimeout(timer);
      }
    };
  }, [activeWorkspaceId, isPageVisible, refreshActiveWorkspaceState, runtimeDisplayState]);

  useEffect(() => {
    if (!activeWorkspaceId) return;
    void refreshActiveWorkspaceState();
  }, [activeWorkspaceConversationId, activeWorkspaceId, refreshActiveWorkspaceState]);

  useEffect(() => {
    if (!activeWorkspaceId) {
      previewLaunchRequestIdRef.current += 1;
      previewLaunchExpiresAtMsRef.current = 0;
      browserSurfaceAuthExpiryRef.current = {};
      previousRuntimeDisplayStateRef.current = null;
      setError(null);
      setPreviewLaunchError(null);
      setRuntimeStatus(null);
      setActiveWorkspaceChatSnapshot(null);
      setPreviewFrameUrl(null);
      setPreviewOrigin(null);
      setPreviewAuthorizationPending(false);
      return;
    }

    previewLaunchRequestIdRef.current += 1;
    previewLaunchExpiresAtMsRef.current = 0;
    browserSurfaceAuthExpiryRef.current = {};
    previousRuntimeDisplayStateRef.current = null;
    setError(null);
    setPreviewLaunchError(null);
    setRuntimeStatus(null);
    setActiveWorkspaceChatSnapshot(null);
    setPreviewFrameUrl(null);
    setPreviewOrigin(null);
    setPreviewAuthorizationPending(true);
  }, [activeWorkspaceId]);

  useEffect(() => {
    if (!activeWorkspaceId || activeRightTab !== 'preview') {
      return;
    }

    let cancelled = false;
    let retryTimer: number | null = null;
    let attempt = 0;

    const scheduleRetry = () => {
      const delayMs =
        USERSPACE_PREVIEW_LAUNCH_RETRY_DELAYS_MS[
          Math.min(attempt, USERSPACE_PREVIEW_LAUNCH_RETRY_DELAYS_MS.length - 1)
        ];
      attempt += 1;
      retryTimer = window.setTimeout(() => {
        retryTimer = null;
        if (!cancelled) {
          void launchPreview();
        }
      }, delayMs);
    };

    const launchPreview = async () => {
      try {
        const previewUrl = await launchPreviewSurface(activeWorkspaceId, {
          keepAuthorizationPendingOnError: true,
        });
        if (cancelled || !previewUrl) {
          return;
        }
        setPreviewLaunchError(null);
      } catch {
        if (!cancelled) {
          setPreviewLaunchError('Preview is still starting. Retrying automatically.');
          setPreviewAuthorizationPending(true);
          scheduleRetry();
        }
      }
    };

    void launchPreview();
    return () => {
      cancelled = true;
      if (retryTimer !== null) {
        window.clearTimeout(retryTimer);
      }
    };
  }, [activeRightTab, activeWorkspaceId, launchPreviewSurface, previewRefreshCounter]);

  useEffect(() => {
    if (!activeWorkspaceId) {
      previousRuntimeDisplayStateRef.current = null;
      return;
    }

    const previousState = previousRuntimeDisplayStateRef.current;
    const nextState = runtimeDisplayState;
    previousRuntimeDisplayStateRef.current = nextState;

    if (!previousState || previousState === nextState) {
      return;
    }

    // Runtime lifecycle transitions should invalidate stale preview bootstrap URLs.
    // If a frame is already mounted, refresh preview auth in place to avoid
    // tearing down iframe state during initial dashboard boot.
    if (nextState === 'running') {
      if (previewFrameUrl) {
        void launchPreviewSurface(activeWorkspaceId, {
          clearOnError: false,
          updateFrameUrl: false,
        });
      } else {
        setPreviewRefreshCounter((value) => value + 1);
      }
      return;
    }

    if (nextState === 'stopped' || nextState === 'error') {
      previewLaunchExpiresAtMsRef.current = 0;
      setPreviewAuthorizationPending(false);
      setPreviewFrameUrl(null);
      setPreviewOrigin(null);
    }
  }, [activeWorkspaceId, launchPreviewSurface, previewFrameUrl, runtimeDisplayState]);

  useEffect(() => {
    if (!activeWorkspaceId) {
      return;
    }

    let cancelled = false;
    const refreshBrowserCapabilities = async () => {
      try {
        // Keep tab-specific browser surfaces warm to avoid reconnect failures from stale cookies.
        if (activeRightTab === 'console') {
          await authorizeBrowserSurfaces(activeWorkspaceId, ['runtime_pty']);
          return;
        }

        await authorizeBrowserSurfaces(activeWorkspaceId, ['collab']);
        if (!previewFrameUrl) {
          return;
        }

        const shouldRefreshPreviewLaunch =
          previewLaunchExpiresAtMsRef.current <=
          Date.now() + USERSPACE_PREVIEW_LAUNCH_REFRESH_LEAD_MS;
        if (shouldRefreshPreviewLaunch) {
          // Session-warming only: keep the existing iframe alive instead of
          // remounting it, which would tear down the running workspace app
          // and any in-flight live-data executions.
          await launchPreviewSurface(activeWorkspaceId, {
            clearOnError: false,
            updateFrameUrl: false,
          });
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : 'Failed to refresh workspace browser authorization',
          );
        }
      }
    };

    void refreshBrowserCapabilities();
    return () => {
      cancelled = true;
    };
  }, [
    activeRightTab,
    activeWorkspaceId,
    authorizeBrowserSurfaces,
    launchPreviewSurface,
    previewFrameUrl,
  ]);

  // Reset reconnect attempts when workspace or file changes (not on reconnect nonce)
  useEffect(() => {
    collabReconnectAttemptsRef.current = 0;
  }, [activeWorkspaceId, selectedFilePath]);

  useEffect(() => {
    if (collabReconnectTimerRef.current !== null) {
      window.clearTimeout(collabReconnectTimerRef.current);
      collabReconnectTimerRef.current = null;
    }

    collabSocketRef.current?.close();
    collabSocketRef.current = null;
    setCollabReadOnly(false);
    setCollabVersion(0);
    setCollabPresenceCount(0);

    if (!activeWorkspaceId || !selectedFilePath) return;

    let reconnectEnabled = true;
    const MAX_COLLAB_RECONNECT_ATTEMPTS = 8;
    const scheduleReconnect = () => {
      if (!reconnectEnabled || collabReconnectTimerRef.current !== null) {
        return;
      }
      if (collabReconnectAttemptsRef.current >= MAX_COLLAB_RECONNECT_ATTEMPTS) {
        return;
      }
      // Exponential backoff: 1.5s, 3s, 6s, 12s, capped at 15s
      const delay = Math.min(1500 * Math.pow(2, collabReconnectAttemptsRef.current), 15000);
      collabReconnectAttemptsRef.current++;
      collabReconnectTimerRef.current = window.setTimeout(() => {
        collabReconnectTimerRef.current = null;
        setCollabReconnectNonce((value) => value + 1);
      }, delay);
    };

    let socket: WebSocket | null = null;

    const connectCollab = async () => {
      try {
        await authorizeBrowserSurfaces(activeWorkspaceId, ['collab']);
        if (!reconnectEnabled) {
          return;
        }

        const socketUrl = api.getUserSpaceCollabWebSocketUrl(activeWorkspaceId, selectedFilePath);
        socket = new WebSocket(socketUrl);
        collabSocketRef.current = socket;

        socket.onopen = () => {
          collabReconnectAttemptsRef.current = 0;
          if (collabReconnectTimerRef.current !== null) {
            window.clearTimeout(collabReconnectTimerRef.current);
            collabReconnectTimerRef.current = null;
          }
          try {
            socket?.send(JSON.stringify({ type: 'presence' }));
          } catch {
            // ignore
          }
        };

        socket.onmessage = (event) => {
          let payload: UserSpaceCollabMessage | null = null;
          try {
            payload = JSON.parse(event.data) as UserSpaceCollabMessage;
          } catch {
            return;
          }

          if (!payload) {
            return;
          }

          if (payload.type === 'error') {
            setError(payload.message || 'Collaboration error');
            return;
          }

          if (payload.type === 'presence') {
            setCollabPresenceCount(payload.users.length);
            return;
          }

          if (payload.type === 'file_renamed') {
            if (selectedFilePath === payload.old_path) {
              const oldOwner = getEditorDocumentOwner(activeWorkspaceId, payload.old_path);
              const newOwner = getEditorDocumentOwner(activeWorkspaceId, payload.new_path);
              selectedFilePathRef.current = payload.new_path;
              setSelectedFilePath(payload.new_path);
              if (fileContentOwnerRef.current === oldOwner) {
                setEditorDocument(newOwner, fileContentRef.current);
              }
            }
            return;
          }

          if (payload.type === 'file_created') {
            void loadWorkspaceData(activeWorkspaceId);
            return;
          }

          if (payload.file_path !== selectedFilePath) {
            return;
          }

          if (payload.type === 'snapshot' || payload.type === 'update') {
            setCollabVersion(payload.version);
            setCollabReadOnly(payload.type === 'snapshot' ? payload.read_only : false);
            setEditorDocument(
              getEditorDocumentOwner(activeWorkspaceId, selectedFilePath),
              payload.content,
            );
            setFileDirty(false);
            setFileContentCache((current) => ({
              ...current,
              [selectedFilePath]: {
                content: payload.content,
                updatedAt: current[selectedFilePath]?.updatedAt ?? '',
                artifactType: current[selectedFilePath]?.artifactType ?? selectedFileArtifactType,
              },
            }));
          }
          if (payload.type === 'ack') {
            setCollabVersion(payload.version);
          }
        };

        socket.onclose = (closeEvent) => {
          setCollabPresenceCount(0);

          // Do not retry for intentional/auth/path failures.
          if ([1000, 1001, 4401, 4403, 4404].includes(closeEvent.code)) {
            return;
          }
          scheduleReconnect();
        };

        socket.onerror = () => {
          setCollabPresenceCount(0);
          // onclose usually follows and controls reconnect behavior.
        };
      } catch (err) {
        if (!reconnectEnabled) {
          return;
        }
        setError(err instanceof Error ? err.message : 'Failed to authorize collaboration access');
        scheduleReconnect();
      }
    };

    void connectCollab();

    return () => {
      reconnectEnabled = false;
      if (collabReconnectTimerRef.current !== null) {
        window.clearTimeout(collabReconnectTimerRef.current);
        collabReconnectTimerRef.current = null;
      }
      socket?.close();
      if (socket && collabSocketRef.current === socket) {
        collabSocketRef.current = null;
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- selectedFileArtifactType is read via closure and must not retrigger this workspace-load effect
  }, [
    activeWorkspaceId,
    authorizeBrowserSurfaces,
    loadWorkspaceData,
    selectedFilePath,
    collabReconnectNonce,
  ]);

  useEffect(() => {
    if (terminalReconnectTimerRef.current !== null) {
      window.clearTimeout(terminalReconnectTimerRef.current);
      terminalReconnectTimerRef.current = null;
    }

    terminalSocketRef.current?.close();
    terminalSocketRef.current = null;
    terminalResizeObserverRef.current?.disconnect();
    terminalResizeObserverRef.current = null;
    terminalFitRef.current = null;
    terminalRef.current?.dispose();
    terminalRef.current = null;
    setTerminalReadOnly(!canEditWorkspace);
    terminalReadOnlyRef.current = !canEditWorkspace;

    if (activeRightTab !== 'console' || !activeWorkspaceId) {
      return;
    }

    // The terminal should remain available whenever the runtime session exists,
    // even if preview-health checks currently mark the preview surface unhealthy.
    const runtimeSessionState = runtimeStatus?.session_state;
    if (runtimeSessionState !== 'running' && runtimeSessionState !== 'starting') {
      return;
    }

    let reconnectEnabled = true;
    let reconnectAttempts = 0;
    const scheduleReconnect = () => {
      if (!reconnectEnabled || terminalReconnectTimerRef.current !== null) {
        return;
      }
      // Exponential backoff: 1.5s, 3s, 6s, 12s, capped at 15s
      const delay = Math.min(1500 * Math.pow(2, reconnectAttempts), 15000);
      reconnectAttempts++;
      terminalReconnectTimerRef.current = window.setTimeout(() => {
        terminalReconnectTimerRef.current = null;
        setTerminalReconnectNonce((value) => value + 1);
      }, delay);
    };

    const terminalContainer = terminalContainerRef.current;
    if (!terminalContainer) {
      return;
    }

    const fitAddon = new FitAddon();
    const isReadOnlyInitial = !canEditWorkspace;
    const initialTerminalTheme = readTerminalTheme(getThemeSnapshot());
    const terminal = new XTerm({
      convertEol: true,
      cursorBlink: !isReadOnlyInitial,
      disableStdin: isReadOnlyInitial,
      fontFamily: initialTerminalTheme.fontFamily,
      fontSize: 12,
      theme: initialTerminalTheme.theme,
    });
    terminal.loadAddon(fitAddon);
    terminal.open(terminalContainer);
    fitAddon.fit();
    terminal.writeln('$ waiting for terminal output...');
    const focusTerminal = () => {
      terminal.focus();
    };
    terminalContainer.addEventListener('pointerdown', focusTerminal);

    terminalRef.current = terminal;
    terminalFitRef.current = fitAddon;

    const resizeObserver = new ResizeObserver(() => {
      try {
        fitAddon.fit();
      } catch {
        // ignore sizing errors during rapid layout changes
      }
      if (socket?.readyState === WebSocket.OPEN) {
        try {
          socket.send(JSON.stringify({ type: 'resize', cols: terminal.cols, rows: terminal.rows }));
        } catch {
          // ignore resize send failures during reconnects
        }
      }
    });
    resizeObserver.observe(terminalContainer);
    terminalResizeObserverRef.current = resizeObserver;

    let socket: WebSocket | null = null;

    const dataDisposable = terminal.onData((data) => {
      if (terminalReadOnlyRef.current) {
        return;
      }
      if (!socket || socket.readyState !== WebSocket.OPEN) {
        return;
      }
      try {
        socket.send(JSON.stringify({ type: 'input', data }));
      } catch {
        // ignore
      }
    });

    const connectTerminal = async () => {
      try {
        await authorizeBrowserSurfaces(activeWorkspaceId, ['runtime_pty']);
        if (!reconnectEnabled) {
          return;
        }

        const wsUrl = api.getUserSpaceRuntimePtyWebSocketUrl(activeWorkspaceId);
        socket = new WebSocket(wsUrl);
        terminalSocketRef.current = socket;

        socket.onopen = () => {
          terminal.clear();
          if (terminalReconnectTimerRef.current !== null) {
            window.clearTimeout(terminalReconnectTimerRef.current);
            terminalReconnectTimerRef.current = null;
          }
          try {
            fitAddon.fit();
          } catch {
            // ignore
          }
          try {
            socket?.send(
              JSON.stringify({ type: 'resize', cols: terminal.cols, rows: terminal.rows }),
            );
          } catch {
            // ignore
          }
          terminal.focus();
        };

        socket.onmessage = (event) => {
          try {
            const payload = JSON.parse(event.data) as {
              type?: string;
              data?: string;
              read_only?: boolean;
              message?: string;
            };
            if (payload.type === 'status') {
              const isReadOnly = Boolean(payload.read_only);
              terminalReadOnlyRef.current = isReadOnly;
              setTerminalReadOnly(isReadOnly);
              terminal.options.disableStdin = isReadOnly;
              terminal.options.cursorBlink = !isReadOnly;
              if (!isReadOnly) {
                setTimeout(() => terminal.focus(), 50);
              }
              const statusMessage =
                typeof payload.message === 'string' ? payload.message.trim() : '';
              if (statusMessage) {
                terminal.writeln(`[status] ${statusMessage}`);
              }
              return;
            }
            if (payload.type === 'output') {
              const workspaceRoots = [
                `/data/_userspace/workspaces/${activeWorkspaceId}/files`,
                `/data/_userspace/workspaces/${activeWorkspaceId}/rootfs/workspace`,
              ];
              const output = workspaceRoots.reduce(
                (current, workspaceRoot) => current.split(workspaceRoot).join('<workspace>'),
                payload.data ?? '',
              );
              terminal.write(output);
              return;
            }
          } catch {
            terminal.write(String(event.data ?? ''));
          }
        };

        socket.onclose = (closeEvent) => {
          if ([1000, 1001].includes(closeEvent.code)) {
            return;
          }
          if ([4401, 4403, 4404].includes(closeEvent.code)) {
            terminal.writeln(
              '\r\n[status] Terminal access was rejected. Refresh runtime access and try again.',
            );
            return;
          }
          if (reconnectEnabled) {
            terminal.writeln('\r\n[status] Terminal disconnected. Reconnecting...');
          }
          scheduleReconnect();
        };

        socket.onerror = () => {
          // onclose always fires after onerror; reconnect is handled there
        };
      } catch (err) {
        if (!reconnectEnabled) {
          return;
        }
        terminal.writeln('\r\n[status] Failed to authorize terminal access. Retrying...');
        setError(err instanceof Error ? err.message : 'Failed to authorize terminal access');
        scheduleReconnect();
      }
    };

    void connectTerminal();

    return () => {
      reconnectEnabled = false;
      if (terminalReconnectTimerRef.current !== null) {
        window.clearTimeout(terminalReconnectTimerRef.current);
        terminalReconnectTimerRef.current = null;
      }
      dataDisposable.dispose();
      socket?.close();
      if (socket && terminalSocketRef.current === socket) {
        terminalSocketRef.current = null;
      }
      if (terminalResizeObserverRef.current) {
        terminalResizeObserverRef.current.disconnect();
        terminalResizeObserverRef.current = null;
      }
      terminalContainer.removeEventListener('pointerdown', focusTerminal);
      terminalFitRef.current = null;
      terminalRef.current?.dispose();
      terminalRef.current = null;
    };
  }, [
    activeRightTab,
    activeWorkspaceId,
    authorizeBrowserSurfaces,
    canEditWorkspace,
    runtimeStatus?.session_state,
    terminalReconnectNonce,
  ]);

  useEffect(() => {
    const socket = collabSocketRef.current;
    if (!socket || socket.readyState !== WebSocket.OPEN) return;
    if (!activeWorkspaceId || !selectedFilePath) return;

    if (
      !shouldSendCollabUpdate({
        canEditWorkspace,
        collabReadOnly,
        hasUnsentEdit: collabUnsentEditRef.current,
        ownsCurrentDocument: fileContentOwner === currentDocumentOwner,
        collabVersion,
      })
    ) {
      return;
    }

    const timer = window.setTimeout(() => {
      collabUnsentEditRef.current = false;
      try {
        socket.send(
          JSON.stringify({
            type: 'update',
            workspace_id: activeWorkspaceId,
            file_path: selectedFilePath,
            version: collabVersion,
            content: fileContent,
          }),
        );
      } catch {
        collabUnsentEditRef.current = true;
        // Ignore send errors; reconnect happens on workspace/file changes.
      }
    }, 250);

    return () => window.clearTimeout(timer);
  }, [
    activeWorkspaceId,
    canEditWorkspace,
    collabReadOnly,
    collabVersion,
    currentDocumentOwner,
    fileContent,
    fileContentOwner,
    selectedFilePath,
  ]);

  const handleStartCreateFile = useCallback((parentPath = '') => {
    const normalizedParent = normalizeWorkspacePath(parentPath);
    setNewFileParentPath(normalizedParent);
    setNewFileName(normalizedParent ? `${normalizedParent}/` : '');
    setDeleteConfirmFileId(null);
    setDeleteConfirmFolderPath(null);
    setRenamingFilePath(null);
    setRenamingFolderPath(null);
  }, []);

  const handleCreateNewFile = useCallback(
    async (path: string, parentPath: string = '') => {
      if (!activeWorkspaceId || !canEditWorkspace) return;

      const normalizedParent = normalizeWorkspacePath(parentPath);
      const normalizedInput = normalizeWorkspacePath(path);
      const nextPath = (() => {
        if (!normalizedInput) return '';
        if (!normalizedParent) return normalizedInput;
        if (
          normalizedInput === normalizedParent ||
          normalizedInput.startsWith(`${normalizedParent}/`)
        ) {
          return normalizedInput;
        }
        if (!normalizedInput.includes('/')) {
          return `${normalizedParent}/${normalizedInput}`;
        }
        return normalizedInput;
      })();

      if (!nextPath) {
        setError('File path is required');
        return;
      }

      try {
        await api.upsertUserSpaceFile(activeWorkspaceId, nextPath, {
          content: '',
          artifact_type: undefined,
        });
        setFileContentCache((current) => ({
          ...current,
          [nextPath]: {
            content: '',
            updatedAt: current[nextPath]?.updatedAt ?? '',
            artifactType: current[nextPath]?.artifactType ?? null,
          },
        }));
        setNewFileName(null);
        setNewFileParentPath('');
        await loadWorkspaceData(activeWorkspaceId);
        handleSelectFile(nextPath);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to create file');
      }
    },
    [activeWorkspaceId, canEditWorkspace, handleSelectFile, loadWorkspaceData],
  );

  const handleRenameFile = useCallback(
    async (oldPath: string, newPath: string) => {
      const normalizedNewPath = normalizeWorkspacePath(newPath);
      if (
        !activeWorkspaceId ||
        !canEditWorkspace ||
        !normalizedNewPath ||
        normalizedNewPath === oldPath
      ) {
        setRenamingFilePath(null);
        return;
      }
      try {
        const file = await api.getUserSpaceFile(activeWorkspaceId, oldPath);
        await api.upsertUserSpaceFile(activeWorkspaceId, normalizedNewPath, {
          content: file.content,
          artifact_type: file.artifact_type || undefined,
        });
        await api.deleteUserSpaceFile(activeWorkspaceId, oldPath);
        setRenamingFilePath(null);
        setFileContentCache((current) => {
          const next = { ...current };
          const currentValue = next[oldPath];
          if (currentValue) {
            next[normalizedNewPath] = currentValue;
          }
          delete next[oldPath];
          return next;
        });
        // Transfer changed/acknowledged markers from old path to new path.
        setChangedFiles((prev) => {
          if (!prev.has(oldPath)) return prev;
          const next = new Set(prev);
          next.delete(oldPath);
          next.add(normalizedNewPath);
          return next;
        });
        setAcknowledgedFiles((prev) => {
          if (!prev.has(oldPath)) return prev;
          const next = new Set(prev);
          next.delete(oldPath);
          next.add(normalizedNewPath);
          return next;
        });
        if (selectedFilePathRef.current === oldPath) {
          const oldOwner = getEditorDocumentOwner(activeWorkspaceId, oldPath);
          setSelectedFilePath(normalizedNewPath);
          selectedFilePathRef.current = normalizedNewPath;
          if (fileContentOwnerRef.current === oldOwner) {
            setEditorDocument(
              getEditorDocumentOwner(activeWorkspaceId, normalizedNewPath),
              fileContentRef.current,
            );
          }
        }
        await loadWorkspaceData(activeWorkspaceId);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to rename file');
      }
    },
    [activeWorkspaceId, canEditWorkspace, loadWorkspaceData, setEditorDocument],
  );

  const handleRenameFolder = useCallback(
    async (oldFolderPath: string, newFolderPath: string) => {
      if (!activeWorkspaceId || !canEditWorkspace) {
        setRenamingFolderPath(null);
        return;
      }

      const oldPrefix = normalizeWorkspacePath(oldFolderPath);
      const newPrefix = normalizeWorkspacePath(newFolderPath);

      if (!oldPrefix || !newPrefix || oldPrefix === newPrefix) {
        setRenamingFolderPath(null);
        return;
      }

      if (newPrefix.startsWith(`${oldPrefix}/`)) {
        setError('Cannot rename a folder into one of its own descendants');
        return;
      }

      const descendants = files.filter((file) => file.path.startsWith(`${oldPrefix}/`));
      if (descendants.length === 0) {
        setError('Folder is empty; no files to rename');
        setRenamingFolderPath(null);
        return;
      }

      const descendantPaths = new Set(descendants.map((file) => file.path));
      const existingPaths = new Set(files.map((file) => file.path));
      const moves = descendants.map((file) => ({
        oldPath: file.path,
        newPath: `${newPrefix}/${file.path.slice(oldPrefix.length + 1)}`,
      }));

      const conflictingPath = moves.find(
        (move) => existingPaths.has(move.newPath) && !descendantPaths.has(move.newPath),
      );
      if (conflictingPath) {
        setError(
          `Cannot rename folder because target file already exists: ${conflictingPath.newPath}`,
        );
        return;
      }

      const createdPaths: string[] = [];
      try {
        for (const move of moves) {
          const sourceFile = await api.getUserSpaceFile(activeWorkspaceId, move.oldPath);
          await api.upsertUserSpaceFile(activeWorkspaceId, move.newPath, {
            content: sourceFile.content,
            artifact_type: sourceFile.artifact_type || undefined,
          });
          createdPaths.push(move.newPath);
        }
      } catch (err) {
        await Promise.allSettled(
          createdPaths.map((path) => api.deleteUserSpaceFile(activeWorkspaceId, path)),
        );
        setError(
          err instanceof Error
            ? `Failed to rename folder: ${err.message}`
            : 'Failed to rename folder',
        );
        return;
      }

      const deleteResults = await Promise.allSettled(
        moves.map((move) => api.deleteUserSpaceFile(activeWorkspaceId, move.oldPath)),
      );
      const deleteFailures = deleteResults.filter((result) => result.status === 'rejected').length;

      setRenamingFolderPath(null);
      setRenameValue('');
      setExpandedFolders((current) => {
        const next = new Set<string>();
        for (const path of current) {
          if (path === oldPrefix || path.startsWith(`${oldPrefix}/`)) {
            const suffix = path.slice(oldPrefix.length);
            next.add(`${newPrefix}${suffix}`);
          } else {
            next.add(path);
          }
        }
        return next;
      });

      const currentSelectedPath = selectedFilePathRef.current;
      if (currentSelectedPath.startsWith(`${oldPrefix}/`)) {
        const nextPath = `${newPrefix}/${currentSelectedPath.slice(oldPrefix.length + 1)}`;
        const oldOwner = getEditorDocumentOwner(activeWorkspaceId, currentSelectedPath);
        setSelectedFilePath(nextPath);
        selectedFilePathRef.current = nextPath;
        if (fileContentOwnerRef.current === oldOwner) {
          setEditorDocument(
            getEditorDocumentOwner(activeWorkspaceId, nextPath),
            fileContentRef.current,
          );
        }
      }

      // Transfer changed/acknowledged markers from old paths to new paths.
      setChangedFiles((prev) => {
        const next = new Set(prev);
        for (const move of moves) {
          if (next.has(move.oldPath)) {
            next.delete(move.oldPath);
            next.add(move.newPath);
          }
        }
        return next;
      });
      setAcknowledgedFiles((prev) => {
        const next = new Set(prev);
        for (const move of moves) {
          if (next.has(move.oldPath)) {
            next.delete(move.oldPath);
            next.add(move.newPath);
          }
        }
        return next;
      });

      await loadWorkspaceData(activeWorkspaceId);

      if (deleteFailures > 0) {
        setError(`Folder renamed, but ${deleteFailures} source file(s) could not be removed`);
      }
    },
    [activeWorkspaceId, canEditWorkspace, files, loadWorkspaceData, setEditorDocument],
  );

  const handleDeleteFile = useCallback(
    async (filePath: string) => {
      if (!activeWorkspaceId || !canEditWorkspace) return;
      try {
        await api.deleteUserSpaceFile(activeWorkspaceId, filePath);
        setFileContentCache((current) => {
          const next = { ...current };
          delete next[filePath];
          return next;
        });
        setDeleteConfirmFileId(null);
        setChangedFiles((prev) => {
          const next = new Set(prev);
          next.delete(filePath);
          return next;
        });
        setAcknowledgedFiles((prev) => {
          const next = new Set(prev);
          next.delete(filePath);
          return next;
        });
        if (selectedFilePath === filePath) {
          setSelectedFilePath('');
          setEditorDocument(null, '');
          setFileDirty(false);
        }
        await loadWorkspaceData(activeWorkspaceId);
      } catch (err) {
        const message = getApiErrorMessage(err, 'Failed to delete file');
        setError(message);
        toast.error(message, 8000);
      }
    },
    [
      activeWorkspaceId,
      canEditWorkspace,
      loadWorkspaceData,
      selectedFilePath,
      setEditorDocument,
      toast,
    ],
  );

  const handleDeleteFolder = useCallback(
    async (folderPath: string) => {
      if (!activeWorkspaceId || !canEditWorkspace) return;

      try {
        const normalizedFolderPath = normalizeWorkspacePath(folderPath);
        const descendants = files.filter((file) =>
          file.path.startsWith(`${normalizedFolderPath}/`),
        );
        if (descendants.length === 0) {
          setDeleteConfirmFolderPath(null);
          setError('Folder is empty; no files to delete');
          return;
        }

        const results = await Promise.allSettled(
          descendants.map((file) => api.deleteUserSpaceFile(activeWorkspaceId, file.path)),
        );
        const failures = results.filter((result) => result.status === 'rejected').length;

        setDeleteConfirmFolderPath(null);
        // Clean up changed/acknowledged markers for all deleted descendants.
        const deletedPaths = new Set(descendants.map((file) => file.path));
        setChangedFiles((prev) => {
          const next = new Set(prev);
          for (const p of deletedPaths) next.delete(p);
          return next;
        });
        setAcknowledgedFiles((prev) => {
          const next = new Set(prev);
          for (const p of deletedPaths) next.delete(p);
          return next;
        });
        if (selectedFilePath.startsWith(`${normalizedFolderPath}/`)) {
          setSelectedFilePath('');
          setEditorDocument(null, '');
          setFileDirty(false);
        }
        await loadWorkspaceData(activeWorkspaceId);

        if (failures > 0) {
          const message = `Deleted folder contents with ${failures} failure(s)`;
          setError(message);
          toast.error(message, 8000);
        }
      } catch (err) {
        const message = getApiErrorMessage(err, 'Failed to delete folder');
        setError(message);
        toast.error(message, 8000);
      }
    },
    [
      activeWorkspaceId,
      canEditWorkspace,
      files,
      loadWorkspaceData,
      selectedFilePath,
      setEditorDocument,
      toast,
    ],
  );

  const handleToggleFolder = useCallback((folderPath: string) => {
    setExpandedFolders((current) => {
      const next = new Set(current);
      if (next.has(folderPath)) {
        next.delete(folderPath);
      } else {
        next.add(folderPath);
      }
      return next;
    });
  }, []);

  const handleDeleteWorkspace = useCallback(async (workspaceId: string) => {
    setError(null);
    setDeleteConfirmWorkspaceId(null);

    try {
      const task = await api.queueUserSpaceWorkspaceDelete(workspaceId);
      setDeletingWorkspaceTasks((current) => ({
        ...current,
        [workspaceId]: task,
      }));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to queue workspace delete');
    }
  }, []);

  useEffect(() => {
    deletingWorkspaceTasksRef.current = deletingWorkspaceTasks;
  }, [deletingWorkspaceTasks]);

  useEffect(() => {
    if (activeWorkspaceDeleteTaskCount === 0) {
      return;
    }

    let cancelled = false;
    let pollInFlight = false;

    const pollDeleteTasks = async () => {
      if (pollInFlight) {
        return;
      }
      const tasks = Object.values(deletingWorkspaceTasksRef.current).filter(
        (task) => !isWorkspaceDeleteTaskTerminal(task.phase),
      );
      if (tasks.length === 0) {
        return;
      }
      pollInFlight = true;

      try {
        const results = await Promise.all(
          tasks.map(async (task) => {
            try {
              const status = await api.getUserSpaceWorkspaceDeleteTask(task.task_id);
              return { task, status, error: null as Error | null };
            } catch (error) {
              return {
                task,
                status: null as UserSpaceWorkspaceDeleteTask | null,
                error: error as Error,
              };
            }
          }),
        );

        if (cancelled) {
          return;
        }

        const terminalWorkspaceIds = new Set<string>();
        const updatedTasks: Record<string, UserSpaceWorkspaceDeleteTask> = {};
        let nextError: string | null = null;

        for (const result of results) {
          if (result.status) {
            if (isWorkspaceDeleteTaskTerminal(result.status.phase)) {
              terminalWorkspaceIds.add(result.status.workspace_id);
              if (result.status.phase === 'failed' && !nextError) {
                nextError =
                  result.status.error?.trim() || `Failed to delete ${result.status.workspace_name}`;
              }
            } else {
              updatedTasks[result.status.workspace_id] = result.status;
            }
            continue;
          }

          if (result.error instanceof ApiError && result.error.status === 404) {
            terminalWorkspaceIds.add(result.task.workspace_id);
            continue;
          }

          if (!nextError && result.error instanceof Error) {
            nextError = result.error.message;
          }
        }

        setDeletingWorkspaceTasks((current) => {
          const next = { ...current };
          for (const workspaceId of terminalWorkspaceIds) {
            delete next[workspaceId];
          }
          for (const [workspaceId, task] of Object.entries(updatedTasks)) {
            next[workspaceId] = task;
          }
          return next;
        });

        if (nextError) {
          setError(nextError);
        }

        if (terminalWorkspaceIds.size > 0) {
          if (results.some((result) => result.status?.phase === 'completed')) {
            setWorkspaceListError(null);
          }
          try {
            await loadWorkspaces();
          } catch {
            // Best-effort refresh after delete.
          }

          // Switch away from a successfully-deleted workspace only after
          // the backend confirms the delete completed (not at queue time).
          for (const deletedId of terminalWorkspaceIds) {
            if (deletedId !== activeWorkspaceIdRef.current) {
              continue;
            }
            // Check that this workspace was actually deleted (completed, not failed).
            const matchingResult = results.find(
              (r) => r.status?.workspace_id === deletedId || r.task.workspace_id === deletedId,
            );
            const wasDeleted =
              matchingResult?.status?.phase === 'completed' ||
              (matchingResult?.error instanceof ApiError && matchingResult.error.status === 404);
            if (!wasDeleted) {
              continue;
            }

            setRuntimeStatus(null);
            setPreviewLiveDataConnections([]);
            const fallback = workspacesRef.current.find((ws) => ws.id !== deletedId)?.id ?? null;
            selectActiveWorkspace(fallback);

            if (!fallback) {
              clearCookieValue(lastWorkspaceCookieNameRef.current);
              setFileBrowserEntries([]);
              setFiles([]);
              setSnapshots([]);
              setSnapshotBranches([]);
              setCurrentSnapshotId(null);
              setCurrentSnapshotBranchId(null);
              setFileContentCache({});
              setEditorDocument(null, '');
              setSelectedFilePath('');
              setFileDirty(false);
            }
            break;
          }
        }
      } finally {
        pollInFlight = false;
      }
    };

    void pollDeleteTasks();
    const intervalId = window.setInterval(() => {
      void pollDeleteTasks();
    }, USERSPACE_WORKSPACE_DELETE_TASK_POLL_INTERVAL_MS);

    return () => {
      cancelled = true;
      window.clearInterval(intervalId);
    };
  }, [activeWorkspaceDeleteTaskCount, loadWorkspaces, selectActiveWorkspace, setEditorDocument]);

  const handleOpenMembersModal = useCallback(async () => {
    if (!activeWorkspace || !isOwner) return;
    setPendingMembers(
      activeWorkspace.members.filter((m) => m.user_id !== activeWorkspace.owner_user_id),
    );
    try {
      const users = await api.listUsersDirectory();
      setAllUsers(users);
    } catch {
      setAllUsers([]);
    }
    setShowMembersModal(true);
  }, [activeWorkspace, isOwner]);

  const handleSaveMembers = useCallback(
    async (members: Member[]) => {
      if (!activeWorkspace || !isOwner) return;
      setSavingMembers(true);
      try {
        const updated = await api.updateUserSpaceWorkspaceMembers(activeWorkspace.id, { members });
        setWorkspaces((current) => current.map((ws) => (ws.id === updated.id ? updated : ws)));
        setShowMembersModal(false);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to update members');
        throw err;
      } finally {
        setSavingMembers(false);
      }
    },
    [activeWorkspace, isOwner],
  );

  useEffect(() => {
    setAgentSelectionRequest(null);
    setAgentAccessOpenRequest(null);
  }, [activeWorkspaceId]);

  const handleOpenAgentAccessModal = useCallback(
    async (selection?: CodingAgentSelectionRequest, trigger?: HTMLElement) => {
      if (!activeWorkspace) return;
      const workspaceId = activeWorkspace.id;
      const loadRequestId = ++agentAccessLoadRequestIdRef.current;
      agentAccessLaunchTriggerRef.current = trigger ?? null;
      if (selection) {
        setAgentSelectionRequest(selection);
        setAgentAccessOpenRequest({ requestId: selection.requestId, tabId: 'coding-agent-setup' });
      } else {
        setAgentSelectionRequest(null);
        setAgentAccessOpenRequest(null);
      }
      setShowAgentAccessModal(true);
      setAgentGrantsLoading(true);
      try {
        const limit = Math.max(workspacesTotal || workspaces.length || 50, 50);
        const [grants, workspacePage] = await Promise.all([
          api.listUserSpaceWorkspaceAgentGrants(workspaceId),
          api.listUserSpaceWorkspaces(0, limit),
        ]);
        if (
          activeWorkspaceIdRef.current !== workspaceId ||
          agentAccessLoadRequestIdRef.current !== loadRequestId
        ) {
          return;
        }
        setAgentGrants(sortWorkspaceAgentGrants(grants));
        setAgentGrantWorkspaces(
          workspacePage.items.filter((workspace) => workspace.id !== workspaceId),
        );
        setError(null);
      } catch (err) {
        if (
          activeWorkspaceIdRef.current === workspaceId &&
          agentAccessLoadRequestIdRef.current === loadRequestId
        ) {
          setError(err instanceof Error ? err.message : 'Failed to load agent access settings');
        }
      } finally {
        if (
          activeWorkspaceIdRef.current === workspaceId &&
          agentAccessLoadRequestIdRef.current === loadRequestId
        ) {
          setAgentGrantsLoading(false);
        }
      }
    },
    [activeWorkspace, workspaces.length, workspacesTotal],
  );

  const handleOpenAgentOnboarding = useCallback(
    (clientId: CodingAgentClientId, trigger: HTMLButtonElement) => {
      if (!activeWorkspaceId) return;
      const requestId = ++agentAccessRequestIdRef.current;
      void handleOpenAgentAccessModal(
        { requestId, clientId, workspaceId: activeWorkspaceId },
        trigger,
      );
    },
    [activeWorkspaceId, handleOpenAgentAccessModal],
  );

  const handleCloseAgentAccessModal = useCallback(() => {
    setShowAgentAccessModal(false);
    (agentAccessLaunchTriggerRef.current ?? agentAccessButtonRef.current)?.focus();
  }, []);

  const accountCodingAgentConnectToolbarRef = useRef<HTMLButtonElement | null>(null);
  const accountCodingAgentConnectTriggerRef = useRef<HTMLButtonElement | null>(null);
  const handleCloseAccountCodingAgentConnectModal = useCallback(() => {
    setShowAccountCodingAgentConnectModal(false);
    window.setTimeout(() => {
      const trigger = accountCodingAgentConnectTriggerRef.current;
      const fallback = accountCodingAgentConnectToolbarRef.current;
      if (trigger?.isConnected) {
        trigger.focus();
      } else if (fallback?.isConnected) {
        fallback.focus();
      }
    }, 0);
  }, []);
  const handleOpenAccountCodingAgentConnectModal = useCallback((trigger: HTMLButtonElement) => {
    accountCodingAgentConnectTriggerRef.current = trigger;
    setShowAccountCodingAgentConnectModal(true);
  }, []);

  const handleUpsertAgentGrant = useCallback(
    async (request: UpsertWorkspaceAgentGrantRequest) => {
      if (!activeWorkspace || !canEditWorkspace) return;
      setSavingAgentGrantTargetId(request.target_workspace_id);
      try {
        const updated = await api.upsertUserSpaceWorkspaceAgentGrant(activeWorkspace.id, request);
        setAgentGrants((current) =>
          sortWorkspaceAgentGrants([
            ...current.filter((grant) => grant.target_workspace_id !== updated.target_workspace_id),
            updated,
          ]),
        );
        setError(null);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to save agent access');
        throw err;
      } finally {
        setSavingAgentGrantTargetId(null);
      }
    },
    [activeWorkspace, canEditWorkspace],
  );

  const handleRevokeAgentGrant = useCallback(
    async (targetWorkspaceId: string) => {
      if (!activeWorkspace || !canEditWorkspace) return;
      setRevokingAgentGrantTargetId(targetWorkspaceId);
      try {
        await api.revokeUserSpaceWorkspaceAgentGrant(activeWorkspace.id, targetWorkspaceId);
        setAgentGrants((current) =>
          current.filter((grant) => grant.target_workspace_id !== targetWorkspaceId),
        );
        setError(null);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to revoke agent access');
        throw err;
      } finally {
        setRevokingAgentGrantTargetId(null);
      }
    },
    [activeWorkspace, canEditWorkspace],
  );

  const loadWorkspaceEnvVars = useCallback(async (workspaceId: string) => {
    const vars = await api.listUserSpaceWorkspaceEnvVars(workspaceId);
    setEnvVars(vars);
    return vars;
  }, []);

  const mergeWorkspaceEnvVar = useCallback(
    (envVar: UserSpaceWorkspaceEnvVar, previousKey?: string) => {
      setEnvVars((current) => {
        const keysToReplace = new Set([previousKey, envVar.key].filter(Boolean));
        const next = current.filter((item) => !keysToReplace.has(item.key));
        return [...next, envVar].sort((a, b) => a.key.localeCompare(b.key));
      });
    },
    [],
  );

  const handleOpenEnvVarsModal = useCallback(async () => {
    if (!activeWorkspaceId || !isOwner) return;
    setShowEnvVarsModal(true);
    setEnvVarsLoading(true);
    try {
      await loadWorkspaceEnvVars(activeWorkspaceId);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load environment variables');
    } finally {
      setEnvVarsLoading(false);
    }
  }, [activeWorkspaceId, isOwner, loadWorkspaceEnvVars]);

  const loadObjectStorageConfig = useCallback(async (workspaceId: string) => {
    const config = await api.getUserSpaceObjectStorageConfig(workspaceId);
    setObjectStorageConfig(config);
    return config;
  }, []);

  const handleCreateEnvVar = useCallback(
    async (request: UpsertUserSpaceWorkspaceEnvVarRequest) => {
      if (!activeWorkspaceId || !isOwner) return;
      setSavingEnvVar(true);
      try {
        const upserted = await api.upsertUserSpaceWorkspaceEnvVar(activeWorkspaceId, request);
        try {
          await loadWorkspaceEnvVars(activeWorkspaceId);
        } catch {
          mergeWorkspaceEnvVar(upserted, request.key);
        }
        setError(null);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to save environment variable');
      } finally {
        setSavingEnvVar(false);
      }
    },
    [activeWorkspaceId, isOwner, loadWorkspaceEnvVars, mergeWorkspaceEnvVar],
  );

  const handleUpdateEnvVar = useCallback(
    async (request: UpsertUserSpaceWorkspaceEnvVarRequest) => {
      if (!activeWorkspaceId || !isOwner) return;
      setSavingEnvVar(true);
      try {
        const upserted = await api.upsertUserSpaceWorkspaceEnvVar(activeWorkspaceId, request);
        try {
          await loadWorkspaceEnvVars(activeWorkspaceId);
        } catch {
          mergeWorkspaceEnvVar(upserted, request.key);
        }
        setError(null);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to update environment variable');
      } finally {
        setSavingEnvVar(false);
      }
    },
    [activeWorkspaceId, isOwner, loadWorkspaceEnvVars, mergeWorkspaceEnvVar],
  );

  const handleDeleteEnvVar = useCallback(
    async (key: string) => {
      if (!activeWorkspaceId || !isOwner) return;
      setSavingEnvVar(true);
      try {
        await api.deleteUserSpaceWorkspaceEnvVar(activeWorkspaceId, key);
        try {
          await loadWorkspaceEnvVars(activeWorkspaceId);
        } catch {
          setEnvVars((current) => current.filter((item) => item.key !== key));
        }
        setError(null);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to delete environment variable');
      } finally {
        setSavingEnvVar(false);
      }
    },
    [activeWorkspaceId, isOwner, loadWorkspaceEnvVars],
  );

  const handleOpenMountsModal = useCallback(async () => {
    if (!activeWorkspaceId || !isOwner) return;
    setShowMountsModal(true);
    setMountsModalTab('mounts');
    setMountsLoading(true);
    setCreateMountSourceId('');
    setCreateMountSourceScope('global');
    setCreateMountSourcePath('');
    setCreateMountRootSourcePath('');
    setCreateMountBrowserPath('');
    setCreateMountTargetBrowserPath('');
    setCreateMountTargetPath('');
    setCreateMountStagedSourceDirectories({});
    setCreateMountStagedTargetDirectories([]);
    setCreateMountDescription('');
    setCreateMountSyncMode('merge');
    setCreateMountActiveSourceTab('');
    setMountSyncPreview(null);
    setMountSyncPreviewMount(null);
    setMountSyncPreviewIntent(null);
    setMountSyncPreviewNextSyncMode(null);
    setObjectStorageLoading(true);
    try {
      const [
        mountList,
        sources,
        cloudProviders,
        cloudAccounts,
        userMountSources,
        globalMountSources,
      ] = await Promise.all([
        api.listWorkspaceMounts(activeWorkspaceId),
        api.listMountableSources(activeWorkspaceId),
        showPersonalCloudDrives
          ? api.listCloudOAuthProviders().catch(() => [])
          : Promise.resolve([]),
        showPersonalCloudDrives
          ? api.listUserCloudOAuthAccounts().catch(() => [])
          : Promise.resolve([]),
        showPersonalCloudDrives
          ? api.listUserUserspaceMountSources().catch(() => [])
          : Promise.resolve([]),
        showPersonalCloudDrives
          ? api.listUserspaceMountSources().catch(() => [])
          : Promise.resolve([]),
        loadObjectStorageConfig(activeWorkspaceId).catch(() => null),
      ]);
      setMounts(mountList);
      setMountableSources(sources);
      setCloudProviderStatuses(cloudProviders);
      setCloudOAuthAccounts(cloudAccounts);
      setPersonalMountSources(userMountSources);
      setGlobalCloudMountSources(
        globalMountSources.filter(
          (source) =>
            source.source_type === 'microsoft_drive' || source.source_type === 'google_drive',
        ),
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load mounts');
    } finally {
      setMountsLoading(false);
      setObjectStorageLoading(false);
    }
  }, [activeWorkspaceId, isOwner, loadObjectStorageConfig, showPersonalCloudDrives]);

  const handleCloseMountsModal = useCallback(() => {
    setShowMountsModal(false);
    setDeletingMountId(null);
    setMountSyncPreview(null);
    setMountSyncPreviewMount(null);
    setMountSyncPreviewIntent(null);
    setMountSyncPreviewNextSyncMode(null);
  }, []);

  const refreshPersonalCloudMountState = useCallback(async () => {
    if (!activeWorkspaceId || !showPersonalCloudDrives) return;
    const [sources, cloudProviders, accounts, userSources, globalMountSources] = await Promise.all([
      api.listMountableSources(activeWorkspaceId),
      api.listCloudOAuthProviders().catch(() => []),
      api.listUserCloudOAuthAccounts().catch(() => []),
      api.listUserUserspaceMountSources().catch(() => []),
      api.listUserspaceMountSources().catch(() => []),
    ]);
    setMountableSources(sources);
    setCloudProviderStatuses(cloudProviders);
    setCloudOAuthAccounts(accounts);
    setPersonalMountSources(userSources);
    setGlobalCloudMountSources(
      globalMountSources.filter(
        (source) =>
          source.source_type === 'microsoft_drive' || source.source_type === 'google_drive',
      ),
    );
  }, [activeWorkspaceId, showPersonalCloudDrives]);

  useEffect(() => {
    const listener = (event: MessageEvent) => {
      if (event.origin !== window.location.origin) return;
      if (event.data?.type === 'ragtime-cloud-oauth-complete') {
        void refreshPersonalCloudMountState();
      } else if (event.data?.type === 'ragtime-cloud-oauth-error') {
        setError(
          typeof event.data.message === 'string' ? event.data.message : 'Cloud OAuth failed',
        );
      }
    };
    window.addEventListener('message', listener);
    return () => window.removeEventListener('message', listener);
  }, [refreshPersonalCloudMountState]);

  const globalCloudOAuthAccountIds = useMemo(
    () =>
      new Set(
        globalCloudMountSources
          .map((source) => source.oauth_account_id)
          .filter((accountId): accountId is string => Boolean(accountId)),
      ),
    [globalCloudMountSources],
  );

  const configuredCloudProviders = useMemo(
    () =>
      cloudProviderStatuses
        .filter((status) => CLOUD_MOUNT_PROVIDERS.includes(status.provider) && status.configured)
        .map((status) => status.provider),
    [cloudProviderStatuses],
  );

  const configuredCloudProviderSet = useMemo(
    () => new Set(configuredCloudProviders),
    [configuredCloudProviders],
  );

  const showConfiguredCloudMountPanel =
    showPersonalCloudDrives && configuredCloudProviders.length > 0;

  const visiblePersonalCloudOAuthAccounts = useMemo(
    () =>
      cloudOAuthAccounts.filter((account) => {
        if (!configuredCloudProviderSet.has(account.provider)) {
          return false;
        }
        const hasPersonalSource = personalMountSources.some(
          (source) => source.oauth_account_id === account.id,
        );
        return hasPersonalSource || !globalCloudOAuthAccountIds.has(account.id);
      }),
    [
      cloudOAuthAccounts,
      configuredCloudProviderSet,
      globalCloudOAuthAccountIds,
      personalMountSources,
    ],
  );

  const visiblePersonalMountSources = useMemo(
    () =>
      personalMountSources.filter(
        (source) =>
          isCloudMountProvider(source.source_type) &&
          configuredCloudProviderSet.has(source.source_type),
      ),
    [configuredCloudProviderSet, personalMountSources],
  );

  const handleConnectCloudProvider = useCallback(
    async (provider: UserCloudOAuthProvider) => {
      if (!activeWorkspaceId) return;
      const configured = cloudProviderStatuses.some(
        (status) => status.provider === provider && status.configured,
      );
      if (!configured) {
        setError(
          `${provider === 'microsoft_drive' ? 'OneDrive' : 'Google Drive'} OAuth is not configured.`,
        );
        return;
      }
      setSavingCloudProvider(provider);
      try {
        const redirectUri = `${window.location.origin}/indexes/userspace/cloud-oauth/callback`;
        const response = await api.startUserCloudOAuth({
          provider,
          redirect_uri: redirectUri,
          workspace_id: activeWorkspaceId,
        });
        window.open(response.auth_url, 'ragtime-cloud-oauth', 'popup,width=720,height=820');
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to start cloud OAuth');
      } finally {
        setSavingCloudProvider(null);
      }
    },
    [activeWorkspaceId, cloudProviderStatuses],
  );

  const handleCreatePersonalCloudSource = useCallback(
    async (account: UserCloudOAuthAccount) => {
      if (!activeWorkspaceId) return;
      setSavingCloudProvider(account.provider);
      try {
        await api.createUserUserspaceMountSource({
          workspace_id: activeWorkspaceId,
          name: account.provider === 'microsoft_drive' ? 'My OneDrive' : 'My Google Drive',
          source_type: account.provider,
          oauth_account_id: account.id,
          approved_paths: account.provider === 'google_drive' ? ['my-drive'] : ['.'],
        });
        await refreshPersonalCloudMountState();
        toast.success('Personal cloud source added.');
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to add personal cloud source');
      } finally {
        setSavingCloudProvider(null);
      }
    },
    [activeWorkspaceId, refreshPersonalCloudMountState, toast],
  );

  const handleDisconnectCloudAccount = useCallback(
    async (account: UserCloudOAuthAccount) => {
      setDeletingCloudAccountId(account.id);
      try {
        await api.disconnectUserCloudOAuth(account.id);
        await refreshPersonalCloudMountState();
        toast.success('Cloud OAuth account removed.');
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to remove cloud OAuth account');
      } finally {
        setDeletingCloudAccountId(null);
      }
    },
    [refreshPersonalCloudMountState, toast],
  );

  const handleDeletePersonalCloudSource = useCallback(
    async (sourceId: string) => {
      try {
        await api.deleteUserUserspaceMountSource(sourceId);
        await refreshPersonalCloudMountState();
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to delete personal cloud source');
      }
    },
    [refreshPersonalCloudMountState],
  );

  const createMountEffectiveSourcePath = useMemo(() => {
    if (createMountSourcePath) {
      return createMountSourcePath;
    }
    if (!createMountSourceId || !createMountBrowserPath) {
      return '';
    }
    return browserPathToSourcePath(createMountBrowserPath);
  }, [createMountBrowserPath, createMountSourceId, createMountSourcePath]);

  const createMountEffectiveTargetPath = useMemo(() => {
    const trimmedTargetPath = createMountTargetPath.trim();
    if (trimmedTargetPath) {
      return trimmedTargetPath;
    }
    if (!createMountTargetBrowserPath) {
      return '';
    }
    return browserPathToWorkspaceMountTargetPath(createMountTargetBrowserPath);
  }, [createMountTargetBrowserPath, createMountTargetPath]);

  const createMountSelectedSource = useMemo(
    () =>
      mountableSources.find(
        (source) =>
          source.mount_source_id === createMountSourceId &&
          source.source_scope === createMountSourceScope &&
          source.source_path === createMountRootSourcePath,
      ) ?? null,
    [createMountRootSourcePath, createMountSourceId, createMountSourceScope, mountableSources],
  );

  const isCreateMountDisabled = useMemo(
    () =>
      savingMount ||
      !createMountSourceId ||
      !createMountEffectiveSourcePath ||
      !createMountEffectiveTargetPath ||
      createMountEffectiveTargetPath === '/workspace',
    [
      createMountEffectiveSourcePath,
      createMountEffectiveTargetPath,
      createMountSourceId,
      savingMount,
    ],
  );

  const handleCreateMount = useCallback(async () => {
    if (
      !activeWorkspaceId ||
      !isOwner ||
      !createMountSourceId ||
      !createMountEffectiveSourcePath ||
      !createMountEffectiveTargetPath
    ) {
      return;
    }
    setSavingMount(true);
    const sourceStageKey = getMountSourceBrowserStageKey(
      createMountSourceScope,
      createMountSourceId,
      createMountRootSourcePath,
    );
    const sourceDirectoryToCreate = resolveMountDirectoryToCreate(
      createMountBrowserPath,
      createMountStagedSourceDirectories[sourceStageKey] ?? [],
      browserPathToSourcePath,
    );
    const targetDirectoryToCreate = resolveMountDirectoryToCreate(
      createMountTargetBrowserPath,
      createMountStagedTargetDirectories,
      browserPathToWorkspaceMountTargetPath,
    );
    try {
      const created = await api.createWorkspaceMount(activeWorkspaceId, {
        mount_source_id: createMountSourceId,
        source_scope: createMountSourceScope,
        source_path: createMountEffectiveSourcePath,
        target_path: createMountEffectiveTargetPath,
        source_directory_to_create: sourceDirectoryToCreate,
        target_directory_to_create: targetDirectoryToCreate,
        auto_sync_enabled: false,
        sync_interval_seconds: isWorkspaceMountSyncCapableSourceType(
          createMountSelectedSource?.source_type,
        )
          ? createMountSyncIntervalSeconds
          : null,
        sync_start_minute:
          isWorkspaceMountSyncCapableSourceType(createMountSelectedSource?.source_type) &&
          createMountSyncIntervalSeconds != null
            ? (createMountSyncStartMinute ?? defaultScheduleStartMinute())
            : null,
        sync_timezone:
          isWorkspaceMountSyncCapableSourceType(createMountSelectedSource?.source_type) &&
          createMountSyncIntervalSeconds != null
            ? (createMountSyncTimezone ?? defaultScheduleTimezone())
            : null,
        sync_mode: isWorkspaceMountSyncCapableSourceType(createMountSelectedSource?.source_type)
          ? createMountSyncMode
          : 'merge',
        description: createMountDescription.trim() || null,
      });
      setMounts((prev) => [...prev, created]);
      setCreateMountSourceId('');
      setCreateMountSourceScope('global');
      setCreateMountSourcePath('');
      setCreateMountRootSourcePath('');
      setCreateMountBrowserPath('');
      setCreateMountTargetBrowserPath('');
      setCreateMountTargetPath('');
      setCreateMountStagedSourceDirectories({});
      setCreateMountStagedTargetDirectories([]);
      setCreateMountDescription('');
      setCreateMountSyncMode('merge');
      setCreateMountSyncIntervalSeconds(null);
      setCreateMountSyncStartMinute(null);
      setCreateMountSyncTimezone(null);
      setError(created.sync_notice || null);
      if (targetDirectoryToCreate) {
        await loadWorkspaceData(activeWorkspaceId);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create mount');
    } finally {
      setSavingMount(false);
    }
  }, [
    activeWorkspaceId,
    createMountBrowserPath,
    createMountDescription,
    createMountEffectiveSourcePath,
    createMountEffectiveTargetPath,
    createMountRootSourcePath,
    createMountSelectedSource?.source_type,
    createMountSourceId,
    createMountSourceScope,
    createMountStagedSourceDirectories,
    createMountStagedTargetDirectories,
    createMountSyncIntervalSeconds,
    createMountSyncMode,
    createMountSyncStartMinute,
    createMountSyncTimezone,
    createMountTargetBrowserPath,
    isOwner,
    loadWorkspaceData,
  ]);

  const handleSaveMountDescription = useCallback(async () => {
    if (!activeWorkspaceId || !isOwner || !editingMountDescriptionId) return;
    setSavingMountDescriptionId(editingMountDescriptionId);
    try {
      const updated = await api.updateWorkspaceMount(activeWorkspaceId, editingMountDescriptionId, {
        description: editingMountDescriptionDraft.trim() || null,
      });
      setMounts((prev) => prev.map((mount) => (mount.id === updated.id ? updated : mount)));
      setEditingMountDescriptionId(null);
      setEditingMountDescriptionDraft('');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to update mount description');
    } finally {
      setSavingMountDescriptionId(null);
    }
  }, [activeWorkspaceId, editingMountDescriptionDraft, editingMountDescriptionId, isOwner]);

  const handleDeleteMount = useCallback(
    async (mountId: string) => {
      if (!activeWorkspaceId || !isOwner) return;
      setDeletingMountId(mountId);
      try {
        await api.deleteWorkspaceMount(activeWorkspaceId, mountId);
        setMounts((prev) => prev.filter((m) => m.id !== mountId));
        void loadWorkspaceData(activeWorkspaceId);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to delete mount');
      } finally {
        setDeletingMountId(null);
      }
    },
    [activeWorkspaceId, isOwner, loadWorkspaceData],
  );

  const showMountUpdateError = useCallback(
    (
      mount: WorkspaceMount,
      err: unknown,
      fallback: string,
      options: { assumeGlobalSourceDisabled?: boolean } = {},
    ) => {
      const message = getApiErrorMessage(err, fallback);
      const canNavigateToGlobalSource =
        mount.mount_source_scope === 'global' && Boolean(onNavigateToTools);
      const shouldOfferToolsLink =
        err instanceof ApiError &&
        err.status === 400 &&
        canNavigateToGlobalSource &&
        (options.assumeGlobalSourceDisabled === true ||
          mount.source_unavailable_kind === 'mount_source_unavailable');

      setError(message);
      if (shouldOfferToolsLink && onNavigateToTools) {
        toast.error(
          <>
            This mount source has been disabled by an administrator.{' '}
            <a
              href="#"
              onClick={(event) => {
                event.preventDefault();
                onNavigateToTools('mount-sources');
              }}
              style={{ color: 'inherit', textDecoration: 'underline' }}
            >
              Re-enable in Tools
            </a>
          </>,
          8000,
        );
        return;
      }

      toast.error(message, 8000);
    },
    [onNavigateToTools, toast],
  );

  const handleEjectMount = useCallback(
    async (mount: WorkspaceMount) => {
      if (!activeWorkspaceId || !isOwner) return;
      setSavingMountWatchId(mount.id);
      try {
        const updated = await api.updateWorkspaceMount(activeWorkspaceId, mount.id, {
          enabled: false,
        });
        setMounts((prev) => prev.map((m) => (m.id === mount.id ? updated : m)));
        setError(null);
        void loadWorkspaceData(activeWorkspaceId);
      } catch (err) {
        showMountUpdateError(mount, err, 'Failed to eject mount');
      } finally {
        setSavingMountWatchId(null);
      }
    },
    [activeWorkspaceId, isOwner, loadWorkspaceData, showMountUpdateError],
  );

  const handleRemount = useCallback(
    async (mount: WorkspaceMount) => {
      if (!activeWorkspaceId || !isOwner) return;
      setSavingMountWatchId(mount.id);
      try {
        const updated = await api.updateWorkspaceMount(activeWorkspaceId, mount.id, {
          enabled: true,
        });
        setMounts((prev) => prev.map((m) => (m.id === mount.id ? updated : m)));
        setError(null);
        void loadWorkspaceData(activeWorkspaceId);
      } catch (err) {
        showMountUpdateError(mount, err, 'Failed to remount', {
          assumeGlobalSourceDisabled: true,
        });
      } finally {
        setSavingMountWatchId(null);
      }
    },
    [activeWorkspaceId, isOwner, loadWorkspaceData, showMountUpdateError],
  );

  const applyMountSyncFailure = useCallback((mountId: string, err: unknown, fallback: string) => {
    const message = getApiErrorMessage(err, fallback);
    setMounts((prev) =>
      prev.map((mount) =>
        mount.id === mountId
          ? {
              ...mount,
              sync_status: 'error',
              sync_notice: null,
              last_sync_error: message,
            }
          : mount,
      ),
    );
    setError(message);
  }, []);

  const handleSyncMount = useCallback(
    async (mount: WorkspaceMount) => {
      if (!activeWorkspaceId || !isOwner) return;
      if (isDestructiveMountSyncMode(mount.sync_mode)) {
        setMountSyncPreviewIntent('sync');
        setMountSyncPreviewNextSyncMode(mount.sync_mode);
        setPreviewingMountId(mount.id);
        try {
          const preview = await api.previewWorkspaceMountSync(activeWorkspaceId, mount.id);
          setMountSyncPreview(preview);
          setMountSyncPreviewMount(mount);
          setError(preview.sync_notice || null);
        } catch (err) {
          applyMountSyncFailure(mount.id, err, 'Failed to preview mount sync');
        } finally {
          setPreviewingMountId(null);
        }
        return;
      }

      setSyncingMountId(mount.id);
      try {
        const result = await api.syncWorkspaceMount(activeWorkspaceId, mount.id);
        setMounts((prev) =>
          prev.map((m) =>
            m.id === mount.id
              ? {
                  ...m,
                  sync_mode: result.sync_mode,
                  sync_status: result.sync_status,
                  sync_backend: result.sync_backend,
                  sync_notice: result.sync_notice,
                  last_sync_error: result.last_sync_error,
                }
              : m,
          ),
        );
        setError(result.last_sync_error || result.sync_notice || null);
      } catch (err) {
        applyMountSyncFailure(mount.id, err, 'Failed to sync mount');
      } finally {
        setSyncingMountId(null);
      }
    },
    [activeWorkspaceId, applyMountSyncFailure, isOwner],
  );

  const handleCloseMountSyncPreview = useCallback(() => {
    setMountSyncPreview(null);
    setMountSyncPreviewMount(null);
    setMountSyncPreviewIntent(null);
    setMountSyncPreviewNextSyncMode(null);
  }, []);

  const handleConfirmMountSyncPreview = useCallback(async () => {
    if (
      !activeWorkspaceId ||
      !isOwner ||
      !mountSyncPreview ||
      !mountSyncPreviewMount ||
      !mountSyncPreviewIntent
    )
      return;
    if (mountSyncPreviewIntent === 'sync') {
      setSyncingMountId(mountSyncPreviewMount.id);
      try {
        const result = await api.syncWorkspaceMount(activeWorkspaceId, mountSyncPreviewMount.id, {
          preview_token: mountSyncPreview.preview_token,
        });
        setMounts((prev) =>
          prev.map((m) =>
            m.id === mountSyncPreviewMount.id
              ? {
                  ...m,
                  sync_mode: result.sync_mode,
                  sync_status: result.sync_status,
                  sync_backend: result.sync_backend,
                  sync_notice: result.sync_notice,
                  last_sync_error: result.last_sync_error,
                }
              : m,
          ),
        );
        handleCloseMountSyncPreview();
        setError(result.last_sync_error || result.sync_notice || null);
      } catch (err) {
        handleCloseMountSyncPreview();
        applyMountSyncFailure(mountSyncPreviewMount.id, err, 'Failed to sync mount');
      } finally {
        setSyncingMountId(null);
      }
      return;
    }

    if (mountSyncPreviewIntent === 'enable-auto') {
      setSavingMountWatchId(mountSyncPreviewMount.id);
      try {
        const updated = await api.updateWorkspaceMount(
          activeWorkspaceId,
          mountSyncPreviewMount.id,
          {
            auto_sync_enabled: true,
            destructive_auto_sync_preview_token: mountSyncPreview.preview_token,
          },
        );
        setMounts((prev) => prev.map((m) => (m.id === mountSyncPreviewMount.id ? updated : m)));
        handleCloseMountSyncPreview();
        setError(updated.last_sync_error || updated.sync_notice || null);
      } catch (err) {
        handleCloseMountSyncPreview();
        showMountUpdateError(mountSyncPreviewMount, err, 'Failed to enable auto-sync', {
          assumeGlobalSourceDisabled: true,
        });
      } finally {
        setSavingMountWatchId(null);
      }
      return;
    }

    if (!mountSyncPreviewNextSyncMode) return;
    setSavingMountWatchId(mountSyncPreviewMount.id);
    try {
      const updated = await api.updateWorkspaceMount(activeWorkspaceId, mountSyncPreviewMount.id, {
        sync_mode: mountSyncPreviewNextSyncMode,
        destructive_auto_sync_preview_token: mountSyncPreview.preview_token,
      });
      setMounts((prev) => prev.map((m) => (m.id === mountSyncPreviewMount.id ? updated : m)));
      handleCloseMountSyncPreview();
      setError(updated.last_sync_error || updated.sync_notice || null);
    } catch (err) {
      handleCloseMountSyncPreview();
      showMountUpdateError(mountSyncPreviewMount, err, 'Failed to update mount sync mode');
    } finally {
      setSavingMountWatchId(null);
    }
  }, [
    activeWorkspaceId,
    applyMountSyncFailure,
    handleCloseMountSyncPreview,
    isOwner,
    mountSyncPreview,
    mountSyncPreviewIntent,
    mountSyncPreviewMount,
    mountSyncPreviewNextSyncMode,
    showMountUpdateError,
  ]);

  const handleToggleMountAutoSync = useCallback(
    async (mount: WorkspaceMount, enabled: boolean) => {
      if (!activeWorkspaceId || !isOwner) return;
      if (enabled && isDestructiveMountSyncMode(mount.sync_mode)) {
        setMountSyncPreviewIntent('enable-auto');
        setMountSyncPreviewNextSyncMode(mount.sync_mode);
        setPreviewingMountId(mount.id);
        try {
          const preview = await api.previewWorkspaceMountSync(activeWorkspaceId, mount.id);
          setMountSyncPreview(preview);
          setMountSyncPreviewMount(mount);
          setError(preview.sync_notice || null);
        } catch (err) {
          setMountSyncPreviewIntent(null);
          setMountSyncPreviewNextSyncMode(null);
          applyMountSyncFailure(mount.id, err, 'Failed to preview auto-sync');
        } finally {
          setPreviewingMountId(null);
        }
        return;
      }

      setSavingMountWatchId(mount.id);
      try {
        const updated = await api.updateWorkspaceMount(activeWorkspaceId, mount.id, {
          auto_sync_enabled: enabled,
        });
        setMounts((prev) => prev.map((m) => (m.id === mount.id ? updated : m)));
        setError(null);
      } catch (err) {
        showMountUpdateError(mount, err, 'Failed to update mount watch mode', {
          assumeGlobalSourceDisabled: enabled,
        });
      } finally {
        setSavingMountWatchId(null);
      }
    },
    [activeWorkspaceId, applyMountSyncFailure, isOwner, showMountUpdateError],
  );

  const handleUpdateMountSyncInterval = useCallback(
    async (
      mount: WorkspaceMount,
      intervalSeconds: number | null,
      startMinute: number | null = mount.sync_start_minute,
      timezone: string | null = mount.sync_timezone,
    ) => {
      if (!activeWorkspaceId || !isOwner) return;
      setSavingMountIntervalId(mount.id);
      try {
        const updated = await api.updateWorkspaceMount(activeWorkspaceId, mount.id, {
          sync_interval_seconds: intervalSeconds,
          sync_start_minute:
            intervalSeconds == null ? null : (startMinute ?? defaultScheduleStartMinute()),
          sync_timezone: intervalSeconds == null ? null : (timezone ?? defaultScheduleTimezone()),
        });
        setMounts((prev) => prev.map((m) => (m.id === mount.id ? updated : m)));
        setError(null);
      } catch (err) {
        showMountUpdateError(mount, err, 'Failed to update mount sync interval');
      } finally {
        setSavingMountIntervalId(null);
      }
    },
    [activeWorkspaceId, isOwner, showMountUpdateError],
  );

  const handleUpdateMountSyncMode = useCallback(
    async (mount: WorkspaceMount, syncMode: WorkspaceMountSyncMode) => {
      if (!activeWorkspaceId || !isOwner) return;
      if (mount.auto_sync_enabled && isDestructiveMountSyncMode(syncMode)) {
        setMountSyncPreviewIntent('update-auto-sync-mode');
        setMountSyncPreviewNextSyncMode(syncMode);
        setPreviewingMountId(mount.id);
        try {
          const preview = await api.previewWorkspaceMountSync(activeWorkspaceId, mount.id, {
            sync_mode: syncMode,
          });
          setMountSyncPreview(preview);
          setMountSyncPreviewMount(mount);
          setError(preview.sync_notice || null);
        } catch (err) {
          setMountSyncPreviewIntent(null);
          setMountSyncPreviewNextSyncMode(null);
          applyMountSyncFailure(mount.id, err, 'Failed to preview mount sync mode');
        } finally {
          setPreviewingMountId(null);
        }
        return;
      }

      setSavingMountWatchId(mount.id);
      try {
        const updated = await api.updateWorkspaceMount(activeWorkspaceId, mount.id, {
          sync_mode: syncMode,
        });
        setMounts((prev) => prev.map((m) => (m.id === mount.id ? updated : m)));
        setError(null);
      } catch (err) {
        showMountUpdateError(mount, err, 'Failed to update mount sync mode');
      } finally {
        setSavingMountWatchId(null);
      }
    },
    [activeWorkspaceId, applyMountSyncFailure, isOwner, showMountUpdateError],
  );

  const browseWorkspaceMountTargetPath = useCallback(
    async (browserPath: string): Promise<BrowseResponse> => {
      const normalizedBrowserPath = normalizeMountBrowserPath(browserPath);
      const relativePath = normalizedBrowserPath === '/' ? '' : normalizedBrowserPath.slice(1);

      const entries: DirectoryEntry[] = fileBrowserEntries
        .map((entry) => ({
          entry,
          normalizedEntryPath: normalizeWorkspaceFileListPath(entry.path, activeWorkspaceId),
        }))
        .filter(({ normalizedEntryPath }) => {
          if (!normalizedEntryPath) {
            return false;
          }
          const entryParentPath = normalizedEntryPath.includes('/')
            ? normalizedEntryPath.slice(0, normalizedEntryPath.lastIndexOf('/'))
            : '';
          return entryParentPath === relativePath;
        })
        .map(({ entry, normalizedEntryPath }) => {
          const entryName = normalizedEntryPath.split('/').pop() || normalizedEntryPath;
          return {
            name: entryName,
            path: sourcePathToBrowserPath(normalizedEntryPath),
            is_dir: entry.entry_type === 'directory',
            size: entry.size_bytes,
          };
        })
        .sort((left, right) => {
          if (left.is_dir !== right.is_dir) {
            return left.is_dir ? -1 : 1;
          }
          return left.name.localeCompare(right.name);
        });

      return {
        path: normalizedBrowserPath,
        entries,
        error: undefined,
      };
    },
    [activeWorkspaceId, fileBrowserEntries],
  );

  const handleStartWorkspaceRename = useCallback((workspace: UserSpaceWorkspace) => {
    setDeleteConfirmWorkspaceId(null);
    setEditingWorkspaceNameId(workspace.id);
    setWorkspaceNameDraft(workspace.name);
    setError(null);
  }, []);

  const handleCancelWorkspaceRename = useCallback(() => {
    setEditingWorkspaceNameId(null);
    setWorkspaceNameDraft('');
  }, []);

  const applyWorkspaceShareStatus = useCallback(
    (status: UserSpaceWorkspaceShareLinkStatus) => {
      setShareLinkStatus(status);
      setShareSlugDraft(status.share_slug ?? getDefaultShareSlug(activeWorkspace?.name));
      setShareSlugEdited(false);
      setShareSlugAvailable(null);
      setShareAccessMode(status.share_access_mode ?? 'token');
      setShareSelectedUserIdsDraft(status.selected_user_ids ?? []);
      setShareSelectedLdapGroupsDraft(status.selected_ldap_groups ?? []);
      setSharePasswordDraft('');
      setShareLinkType(status.active_share_style ?? 'anonymous');
    },
    [activeWorkspace?.name],
  );

  const syncWorkspaceShareSelection = useCallback(
    (
      workspaceId: string,
      links: UserSpaceWorkspaceShareLinkStatus[],
      ownerUsername: string,
      preferredShareId?: string | null,
    ) => {
      const nextSelected =
        (preferredShareId ? links.find((candidate) => candidate.id === preferredShareId) : null) ||
        (selectedShareId ? links.find((candidate) => candidate.id === selectedShareId) : null) ||
        links[0] ||
        null;

      setShareLinks(links);
      setSelectedShareId(nextSelected?.id ?? null);

      const resolvedStatus = nextSelected ?? {
        id: '',
        workspace_id: workspaceId,
        has_share_link: false,
        owner_username: ownerUsername,
        label: null,
        share_slug: null,
        share_token: null,
        share_url: null,
        anonymous_share_url: null,
        subdomain_share_url: null,
        subdomain_share_enabled: false,
        subdomain_share_disabled_reason: null,
        created_at: null,
        public_hit_count: 0,
        last_public_hit_at: null,
        share_access_mode: 'token',
        selected_user_ids: [],
        selected_ldap_groups: [],
        has_password: false,
        active_share_style: 'anonymous',
      };
      applyWorkspaceShareStatus(resolvedStatus);
      return resolvedStatus;
    },
    [applyWorkspaceShareStatus, selectedShareId],
  );

  const loadShareLinkStatus = useCallback(
    async (preferredShareId?: string | null) => {
      if (!activeWorkspaceId || !canEditWorkspace) {
        setShareLinks([]);
        setSelectedShareId(null);
        setShareLinkStatus(null);
        return null;
      }

      setLoadingShareStatus(true);
      try {
        const response = await api.listUserSpaceWorkspaceShareLinks(activeWorkspaceId);
        const status = syncWorkspaceShareSelection(
          activeWorkspaceId,
          response.links,
          response.owner_username,
          preferredShareId,
        );
        setError(null);
        return status;
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to load share link state');
        setShareLinks([]);
        setSelectedShareId(null);
        setShareLinkStatus(null);
        return null;
      } finally {
        setLoadingShareStatus(false);
      }
    },
    [activeWorkspaceId, canEditWorkspace, syncWorkspaceShareSelection],
  );

  useEffect(() => {
    if (!showShareModal) return;
    if (shareLinkStatus && shareLinkStatus.workspace_id === activeWorkspaceId) return;
    void loadShareLinkStatus();
  }, [activeWorkspaceId, loadShareLinkStatus, shareLinkStatus, showShareModal]);

  useEffect(() => {
    if (!showShareModal || !activeWorkspaceId || !canEditWorkspace) {
      return;
    }

    const source = api.subscribeUserSpaceWorkspaceShareLinkAnalytics(activeWorkspaceId);
    const handleShareLinks = (event: Event) => {
      const updates = parseWorkspaceShareLinkAnalyticsEvent((event as MessageEvent<string>).data);
      if (updates.length === 0) {
        return;
      }
      setShareLinks((current) => mergeWorkspaceShareLinkAnalytics(current, updates));
      setShareLinkStatus((current) => {
        if (!current) {
          return current;
        }
        const update = updates.find((candidate) => candidate.id === current.id);
        return update ? { ...current, ...update } : current;
      });
    };

    source.addEventListener('share_links', handleShareLinks as EventListener);
    source.onerror = () => {
      // EventSource reconnects automatically; leave the modal undisturbed.
    };

    return () => {
      source.removeEventListener('share_links', handleShareLinks as EventListener);
      source.close();
    };
  }, [activeWorkspaceId, canEditWorkspace, showShareModal]);

  const activeShareLinkStatus = useMemo(() => {
    if (!shareLinkStatus || !activeWorkspaceId) {
      return null;
    }
    return shareLinkStatus.workspace_id === activeWorkspaceId ? shareLinkStatus : null;
  }, [activeWorkspaceId, shareLinkStatus]);

  const handleSelectShare = useCallback(
    (shareId: string) => {
      const selected = shareLinks.find((candidate) => candidate.id === shareId);
      if (!selected) {
        return;
      }
      setSelectedShareId(shareId);
      applyWorkspaceShareStatus(selected);
    },
    [applyWorkspaceShareStatus, shareLinks],
  );

  const handleOpenShareModal = useCallback(async () => {
    if (!activeWorkspaceId || !canEditWorkspace) return;
    const status = await loadShareLinkStatus();
    if (!status) {
      return;
    }

    setShareSlugDraft(status.share_slug ?? getDefaultShareSlug(activeWorkspace?.name));
    setShareSlugEdited(false);
    setShareSlugAvailable(null);
    setShareAccessMode(status.share_access_mode ?? 'token');
    setShareSelectedUserIdsDraft(status.selected_user_ids ?? []);
    setShareSelectedLdapGroupsDraft(status.selected_ldap_groups ?? []);
    setSharePasswordDraft('');
    setShareLdapGroupDraft('');
    void api
      .listUsersDirectory()
      .then(setAllUsers)
      .catch(() => setAllUsers([]));
    void (async () => {
      setLoadingLdapGroups(true);
      try {
        const ldapData = await api.getLdapConfig();
        let groups = Array.isArray(ldapData.discovered_groups) ? ldapData.discovered_groups : [];

        if (groups.length === 0) {
          const discovered = await api.discoverLdapWithStoredCredentials();
          if (discovered.success && Array.isArray(discovered.groups)) {
            groups = discovered.groups;
          }
        }

        const normalized = groups
          .filter((group): group is LdapGroup => Boolean(group?.dn))
          .filter(
            (group, index, all) =>
              all.findIndex((candidate) => candidate.dn === group.dn) === index,
          );
        setLdapDiscoveredGroups(normalized);
      } catch {
        setLdapDiscoveredGroups([]);
      } finally {
        setLoadingLdapGroups(false);
      }
    })();
    setShowShareModal(true);
  }, [activeWorkspace?.name, activeWorkspaceId, canEditWorkspace, loadShareLinkStatus]);

  const resolveShareUrl = useCallback(
    (status: UserSpaceWorkspaceShareLinkStatus | null | undefined): string | null => {
      if (!status?.has_share_link) return null;
      if (
        shareLinkType === 'subdomain' &&
        status.subdomain_share_enabled &&
        status.subdomain_share_url
      ) {
        return status.subdomain_share_url;
      }
      if (shareLinkType === 'anonymous' && status.anonymous_share_url) {
        return status.anonymous_share_url;
      }
      return status.share_url;
    },
    [shareLinkType],
  );

  const effectiveShareUrl = useMemo(
    () => resolveShareUrl(activeShareLinkStatus),
    [activeShareLinkStatus, resolveShareUrl],
  );
  const shareSubdomainEnabled = Boolean(activeShareLinkStatus?.subdomain_share_enabled);
  const shareSubdomainDisabledReason =
    activeShareLinkStatus?.subdomain_share_disabled_reason ?? null;
  const showProtectedSubdomainNotice = Boolean(
    activeShareLinkStatus?.has_share_link &&
    shareLinkType === 'subdomain' &&
    shareAccessMode !== 'token',
  );

  useEffect(() => {
    if (shareLinkType === 'subdomain' && !shareSubdomainEnabled) {
      setShareLinkType('anonymous');
    }
  }, [shareLinkType, shareSubdomainEnabled]);

  const handleOpenAuthenticatedPreview = useCallback(() => {
    if (!activeWorkspaceId || !canEditWorkspace) {
      return;
    }
    const previewEntryUrl = api.getUserSpaceWorkspacePreviewEntryUrl(activeWorkspaceId, {
      path: '/',
      autoStart: true,
    });
    window.open(previewEntryUrl, '_blank', 'noopener,noreferrer');
  }, [activeWorkspaceId, canEditWorkspace]);

  const handleOpenFullPreview = useCallback(() => {
    if (!activeShareLinkStatus?.has_share_link) {
      setError('Create a share link first');
      return;
    }
    const url = resolveShareUrl(activeShareLinkStatus);
    if (!url) return;
    setError(null);
    window.open(url, '_blank', 'noopener,noreferrer');
  }, [activeShareLinkStatus, resolveShareUrl]);

  useEffect(() => {
    if (!showShareModal || !activeWorkspaceId || !canEditWorkspace) return;
    if (!shareSlugEdited) {
      shareSlugCheckRequestRef.current += 1;
      setShareSlugAvailable(null);
      setCheckingShareSlug(false);
      return;
    }
    const normalized = normalizeShareSlugInput(shareSlugDraft);
    if (!normalized) {
      shareSlugCheckRequestRef.current += 1;
      setShareSlugAvailable(false);
      setCheckingShareSlug(false);
      return;
    }

    const requestId = shareSlugCheckRequestRef.current + 1;
    shareSlugCheckRequestRef.current = requestId;
    const timer = window.setTimeout(() => {
      setCheckingShareSlug(true);
      void api
        .checkUserSpaceWorkspaceShareSlugAvailability(
          activeWorkspaceId,
          normalized,
          activeShareLinkStatus?.id || undefined,
        )
        .then((result) => {
          if (shareSlugCheckRequestRef.current !== requestId) {
            return;
          }
          setShareSlugAvailable(result.available);
        })
        .catch(() => {
          if (shareSlugCheckRequestRef.current !== requestId) {
            return;
          }
          setShareSlugAvailable(false);
        })
        .finally(() => {
          if (shareSlugCheckRequestRef.current !== requestId) {
            return;
          }
          setCheckingShareSlug(false);
        });
    }, 350);

    return () => {
      window.clearTimeout(timer);
    };
  }, [
    showShareModal,
    activeWorkspaceId,
    canEditWorkspace,
    shareSlugDraft,
    shareSlugEdited,
    activeShareLinkStatus?.id,
  ]);

  const handleToggleShareSelectedUser = useCallback((userId: string) => {
    setShareSelectedUserIdsDraft((current) =>
      current.includes(userId) ? current.filter((value) => value !== userId) : [...current, userId],
    );
  }, []);

  const handleAddShareLdapGroup = useCallback(() => {
    const groupDn = shareLdapGroupDraft.trim();
    if (!groupDn) return;
    setShareSelectedLdapGroupsDraft((current) =>
      current.includes(groupDn) ? current : [...current, groupDn],
    );
    setShareLdapGroupDraft('');
  }, [shareLdapGroupDraft]);

  const handleRemoveShareLdapGroup = useCallback((groupDn: string) => {
    setShareSelectedLdapGroupsDraft((current) => current.filter((value) => value !== groupDn));
  }, []);

  const handleSaveShareAccess = useCallback(async () => {
    if (!activeWorkspaceId || !canEditWorkspace) return;

    if (!activeShareLinkStatus?.has_share_link) {
      setError('Create a share link first');
      return;
    }

    const linkIdentityLocked = Boolean(activeShareLinkStatus?.has_share_link);
    const normalizedSlug = normalizeShareSlugInput(shareSlugDraft);
    if (!normalizedSlug) {
      setError('Share slug is required');
      return;
    }

    const currentStatus = activeShareLinkStatus;
    if (!currentStatus) {
      return;
    }

    if (
      shareAccessMode === 'password' &&
      !currentStatus.has_password &&
      !sharePasswordDraft.trim()
    ) {
      setError('Share password is required for password-protected access');
      return;
    }

    setSavingShareAccess(true);
    try {
      let status = currentStatus;
      const currentShareId = status.id;

      if (!linkIdentityLocked && (status.share_slug ?? '') !== normalizedSlug) {
        status = await api.updateUserSpaceWorkspaceShareSlug(
          activeWorkspaceId,
          currentShareId,
          normalizedSlug,
        );
      }

      const selectedUserIds = normalizeUniqueStrings(shareSelectedUserIdsDraft);
      const selectedLdapGroups = normalizeUniqueStrings(shareSelectedLdapGroupsDraft);
      const styleChanged =
        !linkIdentityLocked && shareLinkType !== (status.active_share_style ?? 'anonymous');
      const hasAccessChanges =
        shareAccessMode !== status.share_access_mode ||
        !areSameNormalizedStringArrays(selectedUserIds, status.selected_user_ids ?? []) ||
        !areSameNormalizedStringArrays(selectedLdapGroups, status.selected_ldap_groups ?? []) ||
        (shareAccessMode === 'password' && Boolean(sharePasswordDraft.trim())) ||
        styleChanged;

      if (hasAccessChanges) {
        status = await api.updateUserSpaceWorkspaceShareAccess(activeWorkspaceId, currentShareId, {
          share_access_mode: shareAccessMode,
          password: sharePasswordDraft.trim() || undefined,
          selected_user_ids: selectedUserIds,
          selected_ldap_groups: selectedLdapGroups,
          active_share_style: linkIdentityLocked ? undefined : shareLinkType,
        });
      }

      await loadShareLinkStatus(currentShareId);
      setSharePasswordDraft('');
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save share access settings');
    } finally {
      setSavingShareAccess(false);
    }
  }, [
    activeWorkspaceId,
    activeShareLinkStatus,
    canEditWorkspace,
    shareAccessMode,
    sharePasswordDraft,
    shareSlugDraft,
    shareSelectedLdapGroupsDraft,
    shareSelectedUserIdsDraft,
    shareLinkType,
    loadShareLinkStatus,
  ]);

  const handleCreateShareLink = useCallback(async () => {
    if (!activeWorkspaceId || !canEditWorkspace) return;

    setSharingWorkspace(true);
    try {
      const link = await api.createUserSpaceWorkspaceShareLink(activeWorkspaceId, {});
      await loadShareLinkStatus(link.id);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create share link');
    } finally {
      setSharingWorkspace(false);
    }
  }, [activeWorkspaceId, canEditWorkspace, loadShareLinkStatus]);

  const handleSaveShareLabel = useCallback(
    async (label: string) => {
      if (!activeWorkspaceId || !activeShareLinkStatus?.id || !canEditWorkspace) return;

      setSavingShareLabel(true);
      try {
        const updatedStatus = await api.updateUserSpaceWorkspaceShareLinkLabel(
          activeWorkspaceId,
          activeShareLinkStatus.id,
          { label },
        );
        setShareLinks((current) =>
          current.map((link) => (link.id === updatedStatus.id ? updatedStatus : link)),
        );
        setSelectedShareId(updatedStatus.id);
        applyWorkspaceShareStatus(updatedStatus);
        setError(null);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to update share link label');
      } finally {
        setSavingShareLabel(false);
      }
    },
    [activeShareLinkStatus?.id, activeWorkspaceId, applyWorkspaceShareStatus, canEditWorkspace],
  );

  const handleDeleteSelectedShareLink = useCallback(
    async (shareId: string) => {
      if (!activeWorkspaceId || !shareId || !canEditWorkspace) return;

      const previousLinks = shareLinks;
      const previousSelectedShareId = selectedShareId;
      const ownerUsername =
        previousLinks[0]?.owner_username ??
        activeShareLinkStatus?.owner_username ??
        shareLinkStatus?.owner_username ??
        currentUser.username;
      const remainingLinks = previousLinks.filter((link) => link.id !== shareId);

      setDeletingSelectedShareLink(true);
      try {
        syncWorkspaceShareSelection(activeWorkspaceId, remainingLinks, ownerUsername);
        await api.deleteUserSpaceWorkspaceShareLink(activeWorkspaceId, shareId);
        setError(null);
      } catch (err) {
        syncWorkspaceShareSelection(
          activeWorkspaceId,
          previousLinks,
          ownerUsername,
          previousSelectedShareId,
        );
        setError(err instanceof Error ? err.message : 'Failed to delete share link');
      } finally {
        setDeletingSelectedShareLink(false);
      }
    },
    [
      activeShareLinkStatus?.owner_username,
      activeWorkspaceId,
      canEditWorkspace,
      currentUser.username,
      selectedShareId,
      shareLinkStatus?.owner_username,
      shareLinks,
      syncWorkspaceShareSelection,
    ],
  );

  const shareSelectableUsers = useMemo(() => {
    if (allUsers.length > 0) {
      return allUsers;
    }
    if (!activeWorkspace) {
      return [currentUser];
    }
    const workspaceMemberIds = new Set<string>([
      activeWorkspace.owner_user_id,
      ...activeWorkspace.members.map((member) => member.user_id),
    ]);
    const fallbackUsers: UserDirectoryEntry[] = [currentUser, ...allUsers].filter(
      (user, index, list) =>
        workspaceMemberIds.has(user.id) &&
        list.findIndex((candidate) => candidate.id === user.id) === index,
    );
    return fallbackUsers;
  }, [activeWorkspace, allUsers, currentUser]);

  const shareHasUnsavedChanges = useMemo(() => {
    if (!showShareModal || !activeShareLinkStatus) {
      return false;
    }

    const slugChanged =
      normalizeShareSlugInput(shareSlugDraft) !==
      normalizeShareSlugInput(activeShareLinkStatus.share_slug ?? '');
    const accessModeChanged = shareAccessMode !== activeShareLinkStatus.share_access_mode;
    const selectedUsersChanged = !areSameNormalizedStringArrays(
      shareSelectedUserIdsDraft,
      activeShareLinkStatus.selected_user_ids ?? [],
    );
    const selectedLdapGroupsChanged = !areSameNormalizedStringArrays(
      shareSelectedLdapGroupsDraft,
      activeShareLinkStatus.selected_ldap_groups ?? [],
    );
    const pendingPasswordChange =
      shareAccessMode === 'password' && Boolean(sharePasswordDraft.trim());
    const styleChanged =
      shareLinkType !== (activeShareLinkStatus.active_share_style ?? 'anonymous');

    return (
      slugChanged ||
      accessModeChanged ||
      selectedUsersChanged ||
      selectedLdapGroupsChanged ||
      pendingPasswordChange ||
      styleChanged
    );
  }, [
    activeShareLinkStatus,
    shareAccessMode,
    sharePasswordDraft,
    shareLinkType,
    shareSelectedLdapGroupsDraft,
    shareSelectedUserIdsDraft,
    shareSlugDraft,
    showShareModal,
  ]);

  const activeShareCreatedLabel = useMemo(
    () =>
      activeShareLinkStatus?.created_at
        ? `Created ${formatSnapshotTimestamp(activeShareLinkStatus.created_at)}`
        : 'Share link active',
    [activeShareLinkStatus?.created_at],
  );

  const handleSaveWorkspaceRename = useCallback(
    async (workspace: UserSpaceWorkspace) => {
      const nextName = workspaceNameDraft.trim();
      if (!nextName) return;

      try {
        const updated = await api.updateUserSpaceWorkspace(workspace.id, { name: nextName });
        setWorkspaces((current) => current.map((ws) => (ws.id === updated.id ? updated : ws)));
        setEditingWorkspaceNameId(null);
        setWorkspaceNameDraft('');
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to rename workspace');
      }
    },
    [workspaceNameDraft],
  );

  const renderTreeNodes = useCallback(
    (nodes: ReturnType<typeof buildUserSpaceTree>, depth = 0) => {
      return nodes.flatMap((node) => {
        const indentStyle = { paddingLeft: `${depth * 14 + 6}px` };

        if (node.type === 'folder') {
          const isExpanded = expandedFolders.has(node.path);
          const isRenaming = renamingFolderPath === node.path;
          const isConfirmingDelete = deleteConfirmFolderPath === node.path;
          const rows: JSX.Element[] = [];

          if (isRenaming) {
            rows.push(
              <div
                key={`${node.path}-rename`}
                className="userspace-file-item userspace-tree-row active"
              >
                <input
                  className="userspace-file-rename-input"
                  style={indentStyle}
                  value={renameValue}
                  onChange={(event) => setRenameValue(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter') handleRenameFolder(node.path, renameValue);
                    if (event.key === 'Escape') setRenamingFolderPath(null);
                  }}
                  autoFocus
                />
                <div className="userspace-item-actions is-visible">
                  <button
                    className="chat-action-btn"
                    onClick={() => handleRenameFolder(node.path, renameValue)}
                    title="Confirm"
                  >
                    <Check size={12} />
                  </button>
                  <button
                    className="chat-action-btn"
                    onClick={() => setRenamingFolderPath(null)}
                    title="Cancel"
                  >
                    <X size={12} />
                  </button>
                </div>
              </div>,
            );
          } else {
            const mountInfo = mountTargetPaths.get(node.path);
            const isMount = !!mountInfo;
            const isMountDisabled = isMount && !mountInfo.enabled;
            const isMountDisconnected = isMount && !mountInfo.sourceAvailable;
            const isSyncCapableMount =
              isMount && isWorkspaceMountSyncCapableSourceType(mountInfo.sourceType);
            const isMountSyncInProgress =
              isSyncCapableMount &&
              !!mountInfo &&
              (mountInfo.syncStatus === 'syncing' ||
                syncingMountId === mountInfo.id ||
                previewingMountId === mountInfo.id);
            const mountStatusClass = isMountSyncInProgress
              ? 'userspace-status-pill-warning'
              : mountInfo?.syncStatus === 'synced'
                ? 'userspace-status-pill-success'
                : mountInfo?.syncStatus === 'pending'
                  ? 'userspace-status-pill-info'
                  : 'userspace-status-pill-danger';
            const mountBadgeLabel = isMountDisconnected
              ? 'disconnected'
              : isMountDisabled
                ? 'unmounted'
                : isSyncCapableMount
                  ? isMountSyncInProgress
                    ? 'syncing'
                    : mountInfo?.syncStatus === 'synced'
                      ? 'synced'
                      : mountInfo?.syncStatus === 'pending'
                        ? 'pending'
                        : 'error'
                  : 'live';
            const hasChangedFileDescendant =
              !isExpanded &&
              collectFilePaths(node).some(
                (p) => changedFilePaths.has(p) && !isPathInMountTarget(p),
              );
            rows.push(
              <div
                key={node.path}
                className={`userspace-file-item userspace-tree-row userspace-tree-folder-row${isMount ? ' userspace-tree-mount-folder' : ''}${isMountDisabled || isMountDisconnected ? ' userspace-tree-mount-disabled' : ''}`}
              >
                <button
                  className="userspace-item-content userspace-tree-content"
                  onClick={() => handleToggleFolder(node.path)}
                  style={indentStyle}
                >
                  <span className="userspace-tree-chevron" aria-hidden="true">
                    {isExpanded ? (
                      <ThemeChromeIcon
                        fallback={<ChevronDown size={12} />}
                        codicon="chevron-down"
                        size={12}
                      />
                    ) : (
                      <ThemeChromeIcon
                        fallback={<ChevronRight size={12} />}
                        codicon="chevron-right"
                        size={12}
                      />
                    )}
                  </span>
                  <span
                    className={`userspace-folder-label${isMount ? ' userspace-tree-mount-label' : ''}`}
                  >
                    {node.name}
                  </span>
                  {hasChangedFileDescendant && (
                    <span
                      className="userspace-tree-folder-changed-file-dot"
                      title="Contains changed files"
                    />
                  )}
                  {isMount && (
                    <span
                      className={`userspace-tree-mount-badge${isMountDisconnected ? ' userspace-tree-mount-badge-disconnected' : isMountDisabled ? ' userspace-tree-mount-badge-disabled' : isSyncCapableMount && (isMountSyncInProgress || mountInfo?.syncStatus !== 'synced') ? ` userspace-tree-mount-badge-sync ${mountStatusClass}` : ''}`}
                      role="button"
                      tabIndex={0}
                      title={
                        isMountDisconnected
                          ? 'Mount source is no longer available'
                          : isMountSyncInProgress
                            ? mountInfo.progressText
                            : isSyncCapableMount &&
                                mountInfo?.syncStatus === 'error' &&
                                mountInfo?.lastSyncError
                              ? mountInfo.lastSyncError
                              : 'Manage mounts'
                      }
                      onClick={(e) => {
                        e.stopPropagation();
                        void handleOpenMountsModal();
                      }}
                    >
                      {isMountSyncInProgress && (
                        <MiniLoadingSpinner variant="icon" size={11} ariaHidden />
                      )}
                      {mountBadgeLabel}
                    </span>
                  )}
                </button>
                {canEditWorkspace && !isMount && (
                  <div className="userspace-item-actions">
                    {isConfirmingDelete ? (
                      <>
                        <button
                          className="chat-action-btn confirm-delete"
                          onClick={() => handleDeleteFolder(node.path)}
                          title="Confirm"
                        >
                          <Check size={12} />
                        </button>
                        <button
                          className="chat-action-btn cancel-delete"
                          onClick={() => setDeleteConfirmFolderPath(null)}
                          title="Cancel"
                        >
                          <X size={12} />
                        </button>
                      </>
                    ) : (
                      <>
                        <button
                          className="chat-action-btn"
                          onClick={() => handleStartCreateFile(node.path)}
                          title="New file in folder"
                        >
                          <Plus size={12} />
                        </button>
                        <button
                          className="chat-action-btn"
                          onClick={() => {
                            setRenamingFolderPath(node.path);
                            setRenameValue(node.path);
                          }}
                          title="Rename folder"
                        >
                          <Pencil size={12} />
                        </button>
                        <button
                          className="chat-action-btn"
                          onClick={() => setDeleteConfirmFolderPath(node.path)}
                          title="Delete folder"
                        >
                          <Trash2 size={12} />
                        </button>
                      </>
                    )}
                  </div>
                )}
              </div>,
            );
          }

          if (isExpanded && node.children.length > 0) {
            rows.push(...renderTreeNodes(node.children, depth + 1));
          }

          return rows;
        }

        const isConfirmingDelete = deleteConfirmFileId === node.path;
        const isRenaming = renamingFilePath === node.path;

        if (isRenaming) {
          return [
            <div
              key={`${node.path}-rename`}
              className="userspace-file-item userspace-tree-row active"
            >
              <input
                className="userspace-file-rename-input"
                style={indentStyle}
                value={renameValue}
                onChange={(event) => setRenameValue(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === 'Enter') handleRenameFile(node.path, renameValue);
                  if (event.key === 'Escape') setRenamingFilePath(null);
                }}
                autoFocus
              />
              <div className="userspace-item-actions is-visible">
                <button
                  className="chat-action-btn"
                  onClick={() => handleRenameFile(node.path, renameValue)}
                  title="Confirm"
                >
                  <Check size={12} />
                </button>
                <button
                  className="chat-action-btn"
                  onClick={() => setRenamingFilePath(null)}
                  title="Cancel"
                >
                  <X size={12} />
                </button>
              </div>
            </div>,
          ];
        }

        const isFileInMount = isPathInMountTarget(node.path);
        const isFileChanged = changedFilePaths.has(node.path) && !isFileInMount;

        return [
          <div
            key={node.path}
            className={`userspace-file-item userspace-tree-row ${node.path === selectedFilePath ? 'active' : ''}`}
          >
            <button
              className="userspace-item-content userspace-tree-content"
              onClick={() => handleTreeFileSelect(node.path)}
              onMouseEnter={isFileChanged ? () => handleTreeFileHoverStart(node.path) : undefined}
              onMouseLeave={isFileChanged ? handleTreeFileHoverEnd : undefined}
              style={indentStyle}
            >
              <FileTypeIcon path={node.name} size={14} />
              <span className="userspace-tree-file-label">{node.name}</span>
              {isFileChanged && (
                <span
                  className="userspace-tree-file-changed-dot"
                  title="Changed since last snapshot"
                />
              )}
              {isFileInMount && (
                <span
                  className="userspace-tree-file-untracked-badge"
                  title="Mounted file, not tracked in snapshots"
                >
                  u
                </span>
              )}
            </button>
            <div className="userspace-item-actions">
              {!isConfirmingDelete && (
                <DisabledPopover
                  message="Already in chat context"
                  disabled={chatContextReferencePaths.has(node.path)}
                  position="right"
                >
                  <button
                    className="chat-action-btn"
                    onClick={(e) => {
                      e.stopPropagation();
                      void handleAddFileContextReference(node.path);
                    }}
                    disabled={chatContextReferencePaths.has(node.path)}
                    title={
                      chatContextReferencePaths.has(node.path)
                        ? 'Already in chat context'
                        : 'Add file to chat context'
                    }
                  >
                    <AtSign size={12} />
                  </button>
                </DisabledPopover>
              )}
              {canEditWorkspace &&
                (isConfirmingDelete ? (
                  <>
                    <button
                      className="chat-action-btn confirm-delete"
                      onClick={() => handleDeleteFile(node.path)}
                      title="Confirm"
                    >
                      <Check size={12} />
                    </button>
                    <button
                      className="chat-action-btn cancel-delete"
                      onClick={() => setDeleteConfirmFileId(null)}
                      title="Cancel"
                    >
                      <X size={12} />
                    </button>
                  </>
                ) : (
                  <>
                    {isFileChanged && (
                      <button
                        className="userspace-tree-save-btn"
                        onClick={(e) => {
                          e.stopPropagation();
                          handleSaveTreeFile(node.path);
                        }}
                        disabled={savingTreeFile === node.path}
                        title={savingTreeFile === node.path ? 'Saving...' : 'Save file'}
                      >
                        <Save
                          size={12}
                          className={savingTreeFile === node.path ? 'spinning' : undefined}
                        />
                      </button>
                    )}
                    <button
                      className="chat-action-btn"
                      onClick={() => {
                        setRenamingFilePath(node.path);
                        setRenameValue(node.path);
                      }}
                      title="Rename"
                    >
                      <Pencil size={12} />
                    </button>
                    <button
                      className="chat-action-btn"
                      onClick={() => setDeleteConfirmFileId(node.path)}
                      title="Delete"
                    >
                      <Trash2 size={12} />
                    </button>
                  </>
                ))}
            </div>
          </div>,
        ];
      });
    },
    [
      canEditWorkspace,
      changedFilePaths,
      chatContextReferencePaths,
      deleteConfirmFileId,
      deleteConfirmFolderPath,
      expandedFolders,
      handleAddFileContextReference,
      handleDeleteFile,
      handleDeleteFolder,
      handleOpenMountsModal,
      handleRenameFile,
      handleRenameFolder,
      handleSaveTreeFile,
      handleStartCreateFile,
      handleToggleFolder,
      handleTreeFileHoverEnd,
      handleTreeFileHoverStart,
      handleTreeFileSelect,
      isPathInMountTarget,
      mountTargetPaths,
      previewingMountId,
      renameValue,
      renamingFilePath,
      renamingFolderPath,
      savingTreeFile,
      selectedFilePath,
      syncingMountId,
    ],
  );

  const sqliteInspectorButtonTitle = sqliteHasTables
    ? 'Open SQLite Inspector'
    : 'Accessible SQLite databases are empty — open the inspector to initialize tables';
  const formattedError = useMemo(() => {
    const activeError = activeRightTab === 'preview' ? (previewLaunchError ?? error) : error;
    return formatUserSpaceErrorMessage(activeError);
  }, [activeRightTab, error, previewLaunchError]);
  const liveDataWarningMessage = runtimeStatus?.live_data_warning?.trim() || null;
  const visibleLiveDataWarningMessage =
    liveDataWarningMessage && previewNotice?.message.trim() !== liveDataWarningMessage
      ? liveDataWarningMessage
      : null;
  const liveDataWarningSignature = visibleLiveDataWarningMessage ?? null;
  const errorSignature =
    formattedError && !creatingWorkspace && !duplicatingWorkspaceSourceId && !deletingWorkspaceId
      ? formattedError
      : null;
  const visibleDismissibleLiveDataWarningMessage =
    visibleLiveDataWarningMessage &&
    visibleLiveDataWarningMessage !== dismissedLiveDataWarningSignature
      ? visibleLiveDataWarningMessage
      : null;
  const visibleDismissibleError =
    errorSignature && errorSignature !== dismissedErrorSignature ? errorSignature : null;

  useEffect(() => {
    if (liveDataWarningSignature === null && dismissedLiveDataWarningSignature !== null) {
      setDismissedLiveDataWarningSignature(null);
    }
  }, [dismissedLiveDataWarningSignature, liveDataWarningSignature]);

  useEffect(() => {
    if (errorSignature === null && dismissedErrorSignature !== null) {
      setDismissedErrorSignature(null);
    }
  }, [dismissedErrorSignature, errorSignature]);

  const overlayItems = useMemo<UserSpaceStatusOverlayItem[]>(() => {
    const items: UserSpaceStatusOverlayItem[] = [];

    const pushItem = (
      id: string,
      tone: UserSpaceStatusOverlayTone,
      content: ReactNode,
      dismissLabel?: string,
    ) => {
      items.push({ id, tone, content, dismissLabel });
    };

    if (loading) {
      pushItem('loading', 'status', 'Loading workspaces...');
    }
    if (creatingWorkspace) {
      pushItem(
        'creating-workspace',
        'status',
        <>
          <MiniLoadingSpinner variant="icon" size={14} />{' '}
          {creatingWorkspaceStatus || 'Bootstrapping workspace...'}
        </>,
      );
    }
    if (duplicatingWorkspaceSourceId) {
      pushItem(
        'duplicating-workspace',
        'status',
        <>
          <MiniLoadingSpinner variant="icon" size={14} />{' '}
          {duplicatingWorkspaceStatus || 'Duplicating workspace...'}
        </>,
      );
    }
    if (deletingWorkspaceId) {
      pushItem(
        'deleting-workspace',
        'status',
        <>
          <MiniLoadingSpinner variant="icon" size={14} />{' '}
          {deletingWorkspaceStatus || 'Deleting workspace...'}
        </>,
      );
    }
    if (
      runtimeOverlayStatus &&
      !creatingWorkspace &&
      !duplicatingWorkspaceSourceId &&
      !deletingWorkspaceId
    ) {
      pushItem(
        'runtime-status',
        'status',
        <>
          <MiniLoadingSpinner variant="icon" size={14} /> {runtimeOverlayStatus}
        </>,
      );
    }
    if (previewNotice) {
      pushItem(
        'preview-notice',
        previewNotice.tone ?? 'success',
        previewNotice.message,
        'Dismiss preview notice',
      );
    }
    if (visibleDismissibleLiveDataWarningMessage) {
      pushItem(
        'live-data-warning',
        'warning',
        `Possible live data query issue: ${visibleDismissibleLiveDataWarningMessage}`,
        'Dismiss live data warning',
      );
    }
    if (visibleDismissibleError) {
      pushItem('error-message', 'error', visibleDismissibleError, 'Dismiss error message');
    }

    return items;
  }, [
    creatingWorkspace,
    creatingWorkspaceStatus,
    deletingWorkspaceId,
    deletingWorkspaceStatus,
    duplicatingWorkspaceSourceId,
    duplicatingWorkspaceStatus,
    loading,
    runtimeOverlayStatus,
    visibleDismissibleError,
    visibleDismissibleLiveDataWarningMessage,
    previewNotice,
  ]);

  const handleDismissOverlayItem = useCallback(
    (id: string) => {
      if (id === 'preview-notice') {
        setPreviewNotice(null);
        return;
      }
      if (id === 'live-data-warning' && liveDataWarningSignature) {
        setDismissedLiveDataWarningSignature(liveDataWarningSignature);
        return;
      }
      if (id === 'error-message' && errorSignature) {
        setDismissedErrorSignature(errorSignature);
      }
    },
    [errorSignature, liveDataWarningSignature],
  );

  const renderUserspaceOverlay = (extraClassName = '') =>
    overlayItems.length > 0 ? (
      <UserSpaceStatusOverlay
        items={overlayItems}
        extraClassName={extraClassName}
        onDismiss={handleDismissOverlayItem}
      />
    ) : null;

  return (
    <div className={`userspace-layout${isFullscreen ? ' userspace-fullscreen' : ''}`}>
      {/* === Top toolbar === */}
      <div className="userspace-toolbar">
        <div className="userspace-toolbar-group">
          <div className="model-selector userspace-workspace-picker" ref={workspaceDropdownRef}>
            <button
              type="button"
              className="model-selector-trigger userspace-workspace-trigger"
              onClick={() => {
                if (workspaces.length > 0) {
                  setIsWorkspaceMenuOpen((open) => !open);
                }
              }}
              title="Select workspace"
              aria-haspopup="listbox"
              aria-expanded={isWorkspaceMenuOpen}
              disabled={workspaces.length === 0}
            >
              <span className="model-selector-text">
                {activeWorkspace?.name ?? 'No workspaces'}
              </span>
              {activeWorkspaceChatState.hasLive && (
                <MiniLoadingSpinner variant="icon" size={14} title="Chat in progress" />
              )}
              {!activeWorkspaceChatState.hasLive && activeWorkspaceChatState.hasInterrupted && (
                <span
                  className="userspace-workspace-trigger-state is-interrupted"
                  title="A conversation was interrupted"
                >
                  <AlertCircle size={13} />
                </span>
              )}
              <span className="model-selector-arrow">▾</span>
            </button>

            {isWorkspaceMenuOpen && workspaces.length > 0 && (
              <div
                className="model-selector-dropdown userspace-workspace-dropdown"
                style={
                  workspaceDropdownPosition
                    ? { top: workspaceDropdownPosition.top, left: workspaceDropdownPosition.left }
                    : undefined
                }
              >
                {workspaces.length > 1 && (
                  <div className="model-selector-search">
                    <input
                      ref={workspacePickerSearchInputRef}
                      type="text"
                      className="model-selector-search-input"
                      placeholder="Search workspaces..."
                      value={workspacePickerSearch}
                      onChange={(e) => setWorkspacePickerSearch(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Escape') {
                          e.preventDefault();
                          if (workspacePickerSearch) {
                            setWorkspacePickerSearch('');
                          } else {
                            setIsWorkspaceMenuOpen(false);
                          }
                        }
                      }}
                      aria-label="Filter workspaces"
                    />
                    {workspacePickerSearch && (
                      <button
                        type="button"
                        className="model-selector-search-clear"
                        onClick={() => {
                          setWorkspacePickerSearch('');
                          workspacePickerSearchInputRef.current?.focus();
                        }}
                        title="Clear search"
                        aria-label="Clear search"
                      >
                        <X size={12} />
                      </button>
                    )}
                    {workspacePickerChatSearch.loading && (
                      <span
                        className="model-selector-search-spinner"
                        title="Searching workspace chat contents"
                      >
                        <MiniLoadingSpinner variant="icon" size={12} />
                      </span>
                    )}
                  </div>
                )}
                <div
                  className="model-selector-dropdown-inner"
                  role="listbox"
                  aria-label="Workspace list"
                >
                  {(() => {
                    if (filteredWorkspacePickerWorkspaces.length === 0) {
                      if (workspacePickerChatSearch.loading) {
                        return (
                          <div className="model-selector-empty">Searching workspace chats...</div>
                        );
                      }
                      return (
                        <div className="model-selector-empty">
                          No workspaces match "{workspacePickerSearch.trim()}"
                        </div>
                      );
                    }
                    return filteredWorkspacePickerWorkspaces.map((ws) => {
                      const workspaceChatState =
                        workspaceChatStates[ws.id] ?? DEFAULT_WORKSPACE_CHAT_STATE;
                      const workspaceSearchSnippet =
                        workspacePickerChatSearch.snippetsByWorkspaceId[ws.id];
                      const canDeleteWorkspace =
                        ws.owner_user_id === currentUser.id ||
                        ws.members.some(
                          (member) => member.user_id === currentUser.id && member.role === 'owner',
                        );
                      const canRenameWorkspace =
                        currentUser.role === 'admin' ||
                        ws.owner_user_id === currentUser.id ||
                        ws.members.some(
                          (member) =>
                            member.user_id === currentUser.id &&
                            (member.role === 'owner' || member.role === 'editor'),
                        );
                      const isConfirmingDelete = deleteConfirmWorkspaceId === ws.id;
                      const isDeletingWorkspace = Boolean(deletingWorkspaceTasks[ws.id]);
                      const duplicateTask = activeWorkspaceDuplicateTaskBySourceId[ws.id] ?? null;
                      const isDuplicatingWorkspace = Boolean(duplicateTask);
                      const workspaceActionBusy = isDeletingWorkspace || isDuplicatingWorkspace;
                      const isRenamingWorkspace = editingWorkspaceNameId === ws.id;
                      return (
                        <div
                          key={ws.id}
                          className={`model-selector-item userspace-workspace-item ${ws.id === activeWorkspaceId ? 'is-selected' : ''}${isDeletingWorkspace ? ' is-deleting' : ''}${isDuplicatingWorkspace ? ' is-duplicating' : ''} ${!canDeleteWorkspace ? 'is-shared' : ''}`}
                        >
                          {isRenamingWorkspace ? (
                            <div className="userspace-workspace-inline-edit">
                              <textarea
                                ref={(el) => {
                                  if (el) {
                                    el.style.height = 'auto';
                                    el.style.height = `${el.scrollHeight}px`;
                                  }
                                }}
                                className="userspace-workspace-rename-input"
                                value={workspaceNameDraft}
                                onChange={(event) => {
                                  setWorkspaceNameDraft(event.target.value);
                                  event.target.style.height = 'auto';
                                  event.target.style.height = `${event.target.scrollHeight}px`;
                                }}
                                onClick={(event) => event.stopPropagation()}
                                onKeyDown={(event) => {
                                  event.stopPropagation();
                                  if (event.key === 'Enter' && !event.shiftKey) {
                                    event.preventDefault();
                                    void handleSaveWorkspaceRename(ws);
                                  }
                                  if (event.key === 'Escape') {
                                    event.preventDefault();
                                    handleCancelWorkspaceRename();
                                  }
                                }}
                                autoFocus
                                rows={1}
                              />
                            </div>
                          ) : (
                            <button
                              type="button"
                              role="option"
                              aria-selected={ws.id === activeWorkspaceId}
                              className="userspace-workspace-select-btn"
                              disabled={isDeletingWorkspace}
                              onClick={() => {
                                if (ws.id !== activeWorkspaceId) {
                                  setRuntimeStatus(null);
                                }
                                selectActiveWorkspace(ws.id);
                                setIsWorkspaceMenuOpen(false);
                                setDeleteConfirmWorkspaceId(null);
                              }}
                            >
                              <span className="userspace-workspace-select-copy">
                                <span className="model-selector-item-name">
                                  <SearchHighlightedText
                                    text={ws.name}
                                    query={workspacePickerSearch}
                                  />
                                </span>
                                {workspaceSearchSnippet &&
                                  !ws.name
                                    .toLowerCase()
                                    .includes(workspacePickerSearch.trim().toLowerCase()) && (
                                    <span className="chat-conversation-snippet userspace-workspace-search-snippet">
                                      <SearchHighlightedText
                                        text={workspaceSearchSnippet}
                                        query={workspacePickerSearch}
                                      />
                                    </span>
                                  )}
                              </span>
                              {!workspaceChatState.hasLive && workspaceChatState.hasInterrupted && (
                                <span
                                  className="userspace-workspace-item-state is-interrupted"
                                  title="A conversation was interrupted"
                                >
                                  <AlertCircle size={13} />
                                </span>
                              )}
                            </button>
                          )}

                          {(canDeleteWorkspace || canRenameWorkspace || isRenamingWorkspace) && (
                            <div className="userspace-workspace-item-actions">
                              {isRenamingWorkspace ? (
                                <>
                                  <button
                                    type="button"
                                    className="chat-action-btn confirm-delete"
                                    disabled={workspaceActionBusy}
                                    onClick={(event) => {
                                      event.stopPropagation();
                                      void handleSaveWorkspaceRename(ws);
                                    }}
                                    title="Save workspace name"
                                  >
                                    <Check size={12} />
                                  </button>
                                  <button
                                    type="button"
                                    className="chat-action-btn cancel-delete"
                                    disabled={isDeletingWorkspace}
                                    onClick={(event) => {
                                      event.stopPropagation();
                                      handleCancelWorkspaceRename();
                                    }}
                                    title="Cancel rename"
                                  >
                                    <X size={12} />
                                  </button>
                                </>
                              ) : isConfirmingDelete ? (
                                <>
                                  <button
                                    type="button"
                                    className="chat-action-btn confirm-delete"
                                    disabled={workspaceActionBusy}
                                    onClick={(event) => {
                                      event.stopPropagation();
                                      void handleDeleteWorkspace(ws.id);
                                    }}
                                    title="Confirm delete workspace"
                                  >
                                    {isDeletingWorkspace ? (
                                      <MiniLoadingSpinner variant="icon" size={12} />
                                    ) : (
                                      <Check size={12} />
                                    )}
                                  </button>
                                  <button
                                    type="button"
                                    className="chat-action-btn cancel-delete"
                                    disabled={isDeletingWorkspace}
                                    onClick={(event) => {
                                      event.stopPropagation();
                                      setDeleteConfirmWorkspaceId(null);
                                    }}
                                    title="Cancel"
                                  >
                                    <X size={12} />
                                  </button>
                                </>
                              ) : (
                                <>
                                  {canRenameWorkspace && (
                                    <button
                                      type="button"
                                      className="chat-action-btn"
                                      disabled={workspaceActionBusy}
                                      onClick={(event) => {
                                        event.stopPropagation();
                                        void handleDuplicateWorkspace(ws.id);
                                      }}
                                      title={
                                        isDuplicatingWorkspace
                                          ? formatWorkspaceDuplicateTaskStatus(duplicateTask) ||
                                            'Duplicating workspace...'
                                          : 'Duplicate workspace'
                                      }
                                    >
                                      {isDuplicatingWorkspace ? (
                                        <MiniLoadingSpinner variant="icon" size={12} />
                                      ) : (
                                        <CopyPlus size={12} />
                                      )}
                                    </button>
                                  )}
                                  {canRenameWorkspace && (
                                    <button
                                      type="button"
                                      className="chat-action-btn"
                                      disabled={workspaceActionBusy}
                                      onClick={(event) => {
                                        event.stopPropagation();
                                        handleStartWorkspaceRename(ws);
                                      }}
                                      title="Rename workspace"
                                    >
                                      <Pencil size={12} />
                                    </button>
                                  )}
                                  {canDeleteWorkspace && (
                                    <button
                                      type="button"
                                      className="chat-action-btn"
                                      disabled={workspaceActionBusy}
                                      onClick={(event) => {
                                        event.stopPropagation();
                                        setDeleteConfirmWorkspaceId(ws.id);
                                      }}
                                      title="Delete workspace"
                                    >
                                      {isDeletingWorkspace ? (
                                        <MiniLoadingSpinner variant="icon" size={12} />
                                      ) : (
                                        <Trash2 size={12} />
                                      )}
                                    </button>
                                  )}
                                </>
                              )}
                            </div>
                          )}

                          {!canDeleteWorkspace && (
                            <span
                              className="userspace-workspace-owner-hint"
                              title="Only workspace owners can delete workspaces"
                            >
                              Shared
                            </span>
                          )}

                          {workspaceChatState.hasLive && (
                            <span
                              className="userspace-workspace-item-state"
                              title="Chat in progress"
                            >
                              <MiniLoadingSpinner variant="icon" size={14} ariaHidden />
                            </span>
                          )}
                        </div>
                      );
                    });
                  })()}
                </div>
              </div>
            )}
          </div>
          {workspaces.length < workspacesTotal && (
            <button
              className="btn btn-secondary btn-sm"
              onClick={() => loadWorkspaces(true)}
              disabled={loadingMore}
            >
              {loadingMore ? '...' : 'More'}
            </button>
          )}
          <button
            className={`btn btn-${workspaces.length === 0 ? 'secondary' : 'primary'} btn-sm`}
            onClick={handleCreateWorkspace}
            aria-label="New workspace"
            title={
              creatingWorkspace
                ? creatingWorkspaceStatus || 'Creating workspaces...'
                : 'New workspace'
            }
          >
            {creatingWorkspace ? (
              <MiniLoadingSpinner variant="icon" size={14} />
            ) : (
              <Plus size={14} />
            )}
          </button>
          {activeWorkspaceId && (
            <button
              ref={accountCodingAgentConnectToolbarRef}
              type="button"
              className="btn btn-secondary btn-sm"
              id="userspace-account-agent-connect-toolbar"
              title="Account-wide: connect Claude, ChatGPT, GrokBot, or OpenCode to every workspace you can access"
              aria-haspopup="dialog"
              onClick={(event) => handleOpenAccountCodingAgentConnectModal(event.currentTarget)}
            >
              Connect account agent
            </button>
          )}
          {canEditWorkspace && activeWorkspaceId && (
            <button
              className="btn btn-secondary btn-sm"
              onClick={() => setShowScmWizard(true)}
              title="Backup or restore this workspace"
            >
              {archiveExportInProgress || archiveImportInProgress || scmImportInProgress ? (
                <MiniLoadingSpinner variant="icon" size={14} />
              ) : (
                <FolderGit2Icon size={14} />
              )}
            </button>
          )}
          {activeWorkspaceId && (
            <AgentAccessButton
              ref={agentAccessButtonRef}
              onClick={() => void handleOpenAgentAccessModal()}
              title="Agent access and coding agent setup"
            />
          )}
          {isOwner && (
            <>
              <MemberManagementButton onClick={handleOpenMembersModal} title="Manage members" />
              <button
                className="btn btn-secondary btn-sm"
                onClick={handleOpenEnvVarsModal}
                title="Environment variables"
              >
                <KeyRound size={14} />
              </button>
              <button
                className="btn btn-secondary btn-sm"
                onClick={handleOpenMountsModal}
                title="Filesystem mounts"
              >
                <HardDrive size={14} />
              </button>
            </>
          )}
          {currentUser.role === 'admin' && (
            <button
              className="btn btn-secondary btn-sm"
              onClick={() => setShowAdminWorkspacesModal(true)}
              title="Manage all workspaces (Admin)"
            >
              <Shield size={14} />
            </button>
          )}
        </div>

        <div className="userspace-toolbar-group userspace-toolbar-group-right">
          <div className="userspace-toolbar-status-group">
            {previewExecuting && (
              <span
                className="userspace-toolbar-live-status"
                title="Live data connection in progress"
              >
                <MiniLoadingSpinner variant="icon" size={14} ariaHidden />
                Connecting data...
              </span>
            )}
            {!previewExecuting && previewNetworkActivity && (
              <span title="Preview network request in progress">
                <MiniLoadingSpinner variant="icon" size={14} ariaHidden />
              </span>
            )}
            {activeWorkspace && !isAdminImpersonating && !isOwner && (
              <span className="userspace-status-pill userspace-status-pill-info">
                {activeWorkspaceRole}
                {!canEditWorkspace ? ' (read-only)' : ''}
              </span>
            )}
            {activeWorkspace?.scm?.connected && (
              <span
                className={`userspace-status-pill ${activeWorkspace.scm.sync_paused ? 'userspace-status-pill-warning' : 'userspace-status-pill-muted'}`}
                title={
                  activeWorkspace.scm.sync_paused
                    ? `Sync paused: ${activeWorkspace.scm.sync_paused_reason || 'conflict detected'}`
                    : activeWorkspace.scm.remote_role === 'upstream'
                      ? `Upstream: ${activeWorkspace.scm.git_url || ''} (${activeWorkspace.scm.auto_sync_policy === 'auto_push' ? 'auto-push' : 'manual push'}${activeWorkspace.scm.auto_pull_enabled ? ', auto-pull' : ''})`
                      : activeWorkspace.scm.git_url || 'Workspace SCM connection'
                }
              >
                {activeWorkspace.scm.sync_paused
                  ? `git:${activeWorkspace.scm.git_branch || 'main'} (paused)`
                  : activeWorkspace.scm.remote_role === 'upstream'
                    ? `upstream:${activeWorkspace.scm.git_branch || 'main'}`
                    : `git:${activeWorkspace.scm.git_branch || 'main'}`}
              </span>
            )}
            {archiveExportInProgress && activeWorkspace?.archive_export_task_phase && (
              <span
                className="userspace-status-pill userspace-status-pill-info"
                title="Workspace archive export status"
              >
                Archive export: {activeWorkspace.archive_export_task_phase.replace(/_/g, ' ')}
              </span>
            )}
            {archiveImportInProgress && activeWorkspace?.archive_import_task_phase && (
              <span
                className="userspace-status-pill userspace-status-pill-info"
                title="Workspace archive import status"
              >
                Archive import: {activeWorkspace.archive_import_task_phase.replace(/_/g, ' ')}
              </span>
            )}
            {scmImportInProgress && workspaceScmWizardActivity && (
              <span
                className="userspace-status-pill userspace-status-pill-info"
                title="Workspace SCM import status"
              >
                SCM:{' '}
                {workspaceScmWizardActivity.kind === 'preview'
                  ? workspaceScmWizardActivity.status === 'ready'
                    ? 'ready to pull'
                    : 'previewing'
                  : 'importing'}
              </span>
            )}
            {isAdminImpersonating && (
              <span
                className="userspace-status-pill userspace-status-pill-warning"
                title={`Viewing as admin (owner: ${activeWorkspace?.owner_display_name || activeWorkspace?.owner_username || 'unknown'})`}
              >
                {activeWorkspace?.owner_display_name ||
                  activeWorkspace?.owner_username ||
                  'unknown'}
              </span>
            )}
            {activeWorkspaceId && collabPresenceCount > 1 && (
              <Popover
                trigger="hover"
                position="bottom"
                content={
                  <div className="userspace-collab-popover">
                    <div className="userspace-collab-popover-header">
                      Collaborators viewing this workspace
                    </div>
                    {collabPresenceLoading && (
                      <div className="userspace-collab-popover-status">Loading...</div>
                    )}
                    {!collabPresenceLoading && collabPresenceError && (
                      <div className="userspace-collab-popover-status userspace-collab-popover-error">
                        {collabPresenceError}
                      </div>
                    )}
                    {!collabPresenceLoading &&
                      !collabPresenceError &&
                      collabPresenceUsers.length === 0 && (
                        <div className="userspace-collab-popover-status">
                          No active collaborators.
                        </div>
                      )}
                    {!collabPresenceLoading &&
                      !collabPresenceError &&
                      collabPresenceUsers.length > 0 && (
                        <ul className="userspace-collab-popover-list">
                          {collabPresenceUsers.map((pu) => (
                            <li key={pu.user_id} className="userspace-collab-popover-item">
                              <Users size={12} />
                              <span>{getCollabUserLabel(pu)}</span>
                            </li>
                          ))}
                        </ul>
                      )}
                  </div>
                }
              >
                <span
                  className="userspace-collab-badge"
                  title={`${collabPresenceCount} collaborators viewing this workspace`}
                  onMouseEnter={() => {
                    void loadCollabPresence();
                  }}
                >
                  <Users size={14} />
                  <span className="userspace-collab-badge-count">{collabPresenceCount}</span>
                </span>
              </Popover>
            )}
            {runtimeStatus && (
              <span
                className={`userspace-status-pill ${
                  runtimeDisplayState === 'running'
                    ? 'userspace-status-pill-success'
                    : runtimeDisplayState === 'starting' || runtimeDisplayState === 'stopping'
                      ? 'userspace-status-pill-warning'
                      : runtimeDisplayState === 'error' || runtimeDisplayState === 'stopped'
                        ? 'userspace-status-pill-danger'
                        : 'userspace-status-pill-muted'
                }`}
                title={runtimeStatus.last_error || 'Workspace runtime session state'}
              >
                {runtimeDisplayState === 'starting'
                  ? `starting runtime${runtimeOperationLabel ? ` (${runtimeOperationLabel})` : ''}...`
                  : runtimeDisplayState === 'stopping'
                    ? 'stopping runtime…'
                    : runtimeDisplayState}
              </span>
            )}
          </div>

          {activeWorkspaceId && (
            <div className="userspace-toolbar-tabs" role="tablist" aria-label="Right pane tabs">
              <button
                className={`userspace-toolbar-tab ${activeRightTab === 'preview' ? 'active' : ''}`}
                onClick={handleSelectPreviewTab}
                role="tab"
                aria-selected={activeRightTab === 'preview'}
              >
                Preview
              </button>
              <button
                className={`userspace-toolbar-tab ${activeRightTab === 'console' ? 'active' : ''}`}
                onClick={() => setActiveRightTab('console')}
                role="tab"
                aria-selected={activeRightTab === 'console'}
              >
                Console
              </button>
            </div>
          )}

          {canEditWorkspace && activeWorkspaceId && (
            <div className="userspace-toolbar-runtime-controls">
              {showStartRuntimeButton && (
                <button
                  className="btn btn-secondary btn-sm btn-icon"
                  onClick={handleStartRuntime}
                  disabled={runtimeBusy || refreshingBridgeCredentials}
                  title="Start runtime"
                >
                  {runtimeBusy ? (
                    <MiniLoadingSpinner variant="icon" size={14} />
                  ) : (
                    <Play size={14} />
                  )}
                </button>
              )}
              {showRestartRuntimeButton && (
                <button
                  className="btn btn-secondary btn-sm btn-icon"
                  onClick={handleRestartRuntime}
                  disabled={runtimeBusy || refreshingBridgeCredentials}
                  title="Restart runtime"
                >
                  {runtimeBusy ? (
                    <MiniLoadingSpinner variant="icon" size={14} />
                  ) : (
                    <RotateCw size={14} />
                  )}
                </button>
              )}
              {showStopRuntimeButton && (
                <button
                  className="btn btn-secondary btn-sm btn-icon"
                  onClick={handleStopRuntime}
                  disabled={runtimeBusy || refreshingBridgeCredentials}
                  title="Stop runtime"
                >
                  {runtimeBusy ? (
                    <MiniLoadingSpinner variant="icon" size={14} />
                  ) : (
                    <Square size={14} />
                  )}
                </button>
              )}
            </div>
          )}

          <div className="userspace-toolbar-actions" aria-label="Workspace sharing actions">
            <button
              className="btn btn-secondary btn-sm btn-icon userspace-toolbar-action-btn"
              onClick={handleOpenShareModal}
              disabled={!activeWorkspaceId || !canEditWorkspace || sharingWorkspace}
              title="Manage share link"
            >
              <Link2 size={14} />
            </button>
            <button
              className="btn btn-secondary btn-sm btn-icon userspace-toolbar-action-btn"
              onClick={handleOpenAuthenticatedPreview}
              disabled={!activeWorkspaceId || !canEditWorkspace}
              title="Open authenticated preview"
            >
              <ExternalLink size={14} />
            </button>
          </div>

          <div className="userspace-toolbar-actions" aria-label="Workspace editor actions">
            <ToolSelectorDropdown
              availableTools={availableTools}
              selectedToolIds={selectedToolIds}
              toolSelectionMode={effectiveWorkspaceToolSelection.mode}
              onSelectionChange={handleWorkspaceToolSelectionChange}
              builtInTools={workspaceBuiltInToolControls?.builtInTools ?? []}
              selectedBuiltInToolIds={workspaceBuiltInToolControls?.selectedBuiltInToolIds}
              onToggleBuiltInTool={workspaceBuiltInToolControls?.onToggleBuiltInTool}
              onBulkBuiltInToggle={workspaceBuiltInToolControls?.onBulkBuiltInToggle}
              selectedToolGroupIds={selectedToolGroupIds}
              toolGroups={toolGroups}
              disabled={!activeWorkspaceId}
              readOnly={!canEditWorkspace || workspaceBuiltInToolControls?.readOnly === true}
              saving={
                savingWorkspaceTools ||
                savingWorkspaceToolOptions ||
                workspaceBuiltInToolControls?.saving === true
              }
              title="Workspace Tools"
              workspaceBuiltInSectionLabel="Built-in"
              focusRequest={workspaceToolFocusRequest}
              getToolMenuItems={getWorkspaceToolMenuItems}
              getToolStatusBadge={getWorkspaceToolStatusBadge}
            />
            <button
              className={`btn btn-sm btn-icon userspace-toolbar-action-btn ${sqliteHasTables ? 'btn-primary' : 'btn-secondary'} ${activeWorkspace?.sqlite_persistence_mode === 'exclude' ? 'userspace-sqlite-mode-excluded' : ''}`.trim()}
              onClick={handleOpenSqliteInspector}
              disabled={!activeWorkspaceId}
              title={sqliteInspectorButtonTitle}
              aria-label="Open SQLite inspector"
            >
              <Database size={14} />
            </button>
            <button
              className="btn btn-primary btn-sm btn-icon userspace-toolbar-action-btn userspace-snapshot-btn"
              onClick={handleCreateSnapshot}
              disabled={!activeWorkspaceId || !canEditWorkspace || creatingSnapshot}
              title={creatingSnapshot ? 'Creating snapshot...' : 'Take snapshot'}
            >
              <Save size={14} className={creatingSnapshot ? 'spinning' : undefined} />
            </button>
            <button
              className="btn btn-secondary btn-sm btn-icon userspace-toolbar-action-btn"
              onClick={toggleFullscreen}
              title={isFullscreen ? 'Exit full screen' : 'Full screen'}
            >
              <ThemeChromeIcon
                fallback={isFullscreen ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
                codicon={isFullscreen ? 'screen-normal' : 'screen-full'}
                size={14}
              />
            </button>
          </div>
        </div>
      </div>

      {workspaces.length === 0 && (!loading || workspaceListError) && (
        <section
          id="userspace-account-agent-connect-empty-state"
          className="userspace-empty-state"
          aria-labelledby="userspace-empty-state-title"
        >
          <div className="userspace-empty-state-copy">
            <h3 id="userspace-empty-state-title" className="userspace-empty-state-title">
              {workspaceListError ? "Couldn't load workspaces" : 'No workspaces yet'}
            </h3>
            <p>
              {workspaceListError
                ? 'Account agent setup still works while the list is unavailable.'
                : 'Connect your account agent to create and edit workspaces from Claude, ChatGPT, GrokBot, or OpenCode. You can also create one here.'}
            </p>
          </div>
          <div className="userspace-empty-state-actions">
            <button
              id="userspace-account-agent-connect-empty-state-cta"
              type="button"
              className="btn btn-primary btn-sm"
              onClick={(event) => handleOpenAccountCodingAgentConnectModal(event.currentTarget)}
            >
              Connect account agent
            </button>
            {!workspaceListError && (
              <button
                id="userspace-empty-state-new-workspace"
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={handleCreateWorkspace}
                disabled={creatingWorkspace}
              >
                {creatingWorkspace ? 'Creating workspace…' : 'New workspace'}
              </button>
            )}
          </div>
          {workspaceListError && (
            <div
              id="userspace-workspace-list-error"
              className="userspace-empty-state-error"
              role="alert"
            >
              <span>{workspaceListError}</span>
              <button
                id="userspace-workspace-list-retry"
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={loading}
                onClick={() => {
                  setFocusAfterWorkspaceRetry(true);
                  void loadWorkspaces();
                }}
              >
                {loading ? 'Retrying…' : 'Retry'}
              </button>
            </div>
          )}
        </section>
      )}

      {rightPaneCollapsed ? renderUserspaceOverlay(' userspace-status-overlay-root') : null}

      {/* === Main content: left pane (editor+chat) | right pane (preview+snapshots) === */}
      <div
        className="userspace-content"
        ref={contentRef}
        style={{
          gridTemplateColumns: getMainSplitGridTemplate(
            rightPaneCollapsed ? 1 : leftPaneCollapsed ? 0 : leftPaneFractionLiveRef.current,
          ),
        }}
      >
        {/* Left pane */}
        <div
          className="userspace-left-pane"
          ref={leftPaneRef}
          style={{ display: leftPaneCollapsed ? 'none' : undefined }}
        >
          <div
            className="userspace-editor-section"
            ref={editorSectionRef}
            style={{
              display:
                userspaceGenerationEnabled && editorChatCollapsedSide === 'before'
                  ? 'none'
                  : undefined,
              flex: userspaceGenerationEnabled ? editorFractionLiveRef.current : 1,
            }}
          >
            {/* File sidebar */}
            {!sidebarCollapsed && (
              <div
                className="userspace-file-sidebar"
                ref={fileSidebarRef}
                style={{ width: sidebarWidthLiveRef.current }}
              >
                <div className="userspace-file-sidebar-header">
                  <h4>
                    <ThemeChromeIcon fallback={<File size={14} />} codicon="files" size={14} />
                    Files
                  </h4>
                </div>
                <div className="userspace-file-list">
                  {renderTreeNodes(fileTree)}
                  {newFileName !== null ? (
                    <div className="userspace-file-item userspace-tree-row userspace-tree-new-file-row">
                      <FileTypeIcon path={newFileName} size={14} />
                      <input
                        className="userspace-file-rename-input"
                        style={{ paddingLeft: `${newFileParentPath ? 20 : 6}px` }}
                        value={newFileName}
                        onChange={(e) => setNewFileName(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter')
                            handleCreateNewFile(newFileName, newFileParentPath);
                          if (e.key === 'Escape') {
                            setNewFileName(null);
                            setNewFileParentPath('');
                          }
                        }}
                        placeholder={
                          newFileParentPath ? `${newFileParentPath}/file.ts` : 'path/to/file.ts'
                        }
                        autoFocus
                      />
                      <div className="userspace-item-actions is-visible">
                        <button
                          className="chat-action-btn"
                          onClick={() => handleCreateNewFile(newFileName, newFileParentPath)}
                          title="Create"
                        >
                          <Check size={12} />
                        </button>
                        <button
                          className="chat-action-btn"
                          onClick={() => {
                            setNewFileName(null);
                            setNewFileParentPath('');
                          }}
                          title="Cancel"
                        >
                          <X size={12} />
                        </button>
                      </div>
                    </div>
                  ) : canEditWorkspace ? (
                    <button
                      className="userspace-new-file-btn"
                      onClick={() => handleStartCreateFile('')}
                      title="New file"
                    >
                      <Plus size={12} /> New file
                    </button>
                  ) : fileTree.length === 0 ? (
                    <p className="userspace-muted" style={{ padding: '8px' }}>
                      No files yet
                    </p>
                  ) : null}
                </div>
              </div>
            )}

            <ResizeHandle
              direction="horizontal"
              ariaLabel="Resize workspace file sidebar"
              value={sidebarCollapsed ? 0 : sidebarWidth}
              min={60}
              max={400}
              valueUnit="pixels"
              onResize={handleResizeSidebar}
              onResizeTo={handleResizeSidebarTo}
              onResizeEnd={commitSidebarWidth}
              collapsed={sidebarCollapsed ? 'before' : undefined}
              collapsible={{
                side: 'before',
                restoreValue: Math.min(400, Math.max(60, prevSidebarWidth.current || 180)),
              }}
            />

            {/* Code editor */}
            <div className="userspace-code-editor" ref={codeEditorRef}>
              {!canEditWorkspace && <div className="userspace-readonly-badge">Read-only</div>}
              {selectedFileUnsupportedMessage ? (
                <div className="userspace-nontext-file-placeholder">
                  <FileTypeIcon path={selectedFileDisplayName} size={18} />
                  <div className="userspace-nontext-file-copy">
                    <strong>{selectedFileDisplayName || 'Selected file'}</strong>
                    <p
                      className="userspace-muted"
                      style={{ margin: 0, whiteSpace: 'normal', overflowWrap: 'anywhere' }}
                    >
                      {selectedFileUnsupportedMessage}
                    </p>
                  </div>
                </div>
              ) : (
                <CodeMirror
                  // A document-specific editor state prevents cross-file undo history.
                  key={fileContentOwner ?? 'none'}
                  value={fileContent}
                  onCreateEditor={(view) => {
                    codeMirrorViewRef.current = view;
                    applyEditorTheme(view);
                  }}
                  onChange={(value) => {
                    if (fileContentOwner !== currentDocumentOwner) return;
                    fileContentRef.current = value;
                    collabUnsentEditRef.current = true;
                    setFileContent(value);
                    setFileDirty(true);
                    setChangedFiles((prev) => {
                      if (!selectedFilePath) return prev;
                      if (prev.has(selectedFilePath)) return prev;
                      const next = new Set(prev);
                      next.add(selectedFilePath);
                      return next;
                    });
                    setAcknowledgedFiles((prev) => {
                      if (!selectedFilePath || !prev.has(selectedFilePath)) return prev;
                      const next = new Set(prev);
                      next.delete(selectedFilePath);
                      return next;
                    });

                    // Re-check git-backed changed-file state after local edits settle
                    // so undo/revert transitions are reflected in the tree markers.
                    if (activeWorkspaceId) {
                      debouncedLoadChangedFileState(activeWorkspaceId);
                    }
                  }}
                  extensions={codeMirrorExtensions}
                  editable={canEditWorkspace && fileContentOwner === currentDocumentOwner}
                  readOnly={!canEditWorkspace || fileContentOwner !== currentDocumentOwner}
                  placeholder="Create dashboard/report/module source files here"
                  height="100%"
                  basicSetup={USERSPACE_CODEMIRROR_BASIC_SETUP}
                />
              )}
            </div>
          </div>

          {!userspaceGenerationEnabled &&
          activeWorkspace &&
          !dismissedOnboardingIds.has(activeWorkspace.id) ? (
            <UserSpaceAgentOnboardingRail
              onSelectClient={handleOpenAgentOnboarding}
              onDismiss={() => {
                setDismissedOnboardingIds((prev) => {
                  const next = new Set([...prev, activeWorkspace.id]);
                  writeDismissedOnboardingCookie(next);
                  return next;
                });
                requestAnimationFrame(() => agentAccessButtonRef.current?.focus());
              }}
            />
          ) : null}

          {userspaceGenerationEnabled && (
            <ResizeHandle
              direction="vertical"
              ariaLabel="Resize workspace editor and chat"
              value={Math.round(editorFraction * 100)}
              min={10}
              max={90}
              valueUnit="percent"
              onResize={handleResizeEditorChat}
              onResizeTo={handleResizeEditorChatTo}
              onResizeEnd={commitEditorChatFraction}
              collapsed={editorChatCollapsedSide ?? undefined}
              collapsible={{
                side: 'after',
                restoreValue: Math.round(
                  Math.min(0.9, Math.max(0.1, prevEditorFraction.current || 0.6)) * 100,
                ),
              }}
            />
          )}

          {/* Chat section is omitted when User Space generation is unavailable. */}
          {userspaceGenerationEnabled && (
            <div
              className="userspace-chat-section"
              ref={chatSectionRef}
              style={{
                display: editorChatCollapsedSide === 'after' ? 'none' : undefined,
                flex: editorChatCollapsedSide === 'before' ? 1 : 1 - editorFractionLiveRef.current,
              }}
            >
              {activeWorkspaceId ? (
                <ChatPanel
                  key={activeWorkspaceId}
                  currentUser={currentUser}
                  debugMode={debugMode}
                  workspaceId={activeWorkspaceId}
                  workspaceChatState={activeWorkspaceChatSnapshot}
                  workspaceAvailableTools={availableTools}
                  workspaceToolSelectionMode={effectiveWorkspaceToolSelection.mode}
                  workspaceSelectedToolIds={effectiveWorkspaceToolSelection.toolIds}
                  workspaceSelectedToolGroupIds={effectiveWorkspaceToolSelection.toolGroupIds}
                  workspaceToolGroups={toolGroups}
                  onRequestEnableWorkspaceTool={handleRequestEnableWorkspaceTool}
                  onWorkspaceBuiltInToolsChange={handleWorkspaceBuiltInToolsChange}
                  conversationShareableUserIds={workspaceChatShareableUserIds}
                  onUserMessageSubmitted={handleUserMessageSubmitted}
                  onConversationStateChange={handleConversationStateChange}
                  onActiveConversationChange={updateActiveWorkspaceConversationId}
                  onBranchSwitch={handleBranchSwitch}
                  onOpenWorkspaceFile={handleSelectFile}
                  onRegisterContextReferenceInserter={handleRegisterContextReferenceInserter}
                  onContextReferencesChange={handleContextReferencesChange}
                  onOpenContextReference={handleOpenChatContextReference}
                  onMessageSnapshotRestored={handleMessageSnapshotRestored}
                  onSnapshotsMaybeChanged={handleSnapshotsMaybeChanged}
                  embedded
                  readOnly={false}
                  allowAdminReadOnlyBypass={isAdminImpersonating}
                  inputBanner={
                    branchRestoreSnapshotId ? (
                      <div className="chat-branch-restore-banner">
                        <span>This branch has an associated code snapshot.</span>
                        {isOwner &&
                        snapshots.find((snapshot) => snapshot.id === branchRestoreSnapshotId)
                          ?.has_sqlite_history ? (
                          <SnapshotRestorePanel
                            workspaceId={activeWorkspaceId}
                            snapshotId={branchRestoreSnapshotId}
                            defaultScope="code"
                            allowCodeRestore={canEditWorkspace}
                            allowDatabaseRestore={isOwner}
                            disabled={navigatingSnapshots}
                            onBusyChange={setLinkedSnapshotRestoreBusy}
                            onCodeRestored={handleMessageSnapshotRestored}
                            onClose={handleDismissBranchRestore}
                          />
                        ) : canEditWorkspace ? (
                          <button
                            className="chat-branch-restore-btn confirm"
                            onClick={handleConfirmBranchRestore}
                          >
                            Restore
                          </button>
                        ) : (
                          <span className="chat-branch-restore-note">
                            Only workspace owners and editors can restore files.
                          </span>
                        )}
                        <button
                          className="chat-branch-restore-btn dismiss"
                          onClick={handleDismissBranchRestore}
                        >
                          Dismiss
                        </button>
                      </div>
                    ) : undefined
                  }
                />
              ) : (
                <div className="userspace-chat-placeholder">
                  <p className="userspace-muted">Select or create a workspace to start chatting</p>
                </div>
              )}
            </div>
          )}
        </div>

        <ResizeHandle
          direction="horizontal"
          ariaLabel="Resize workspace editor and preview"
          value={Math.round(leftPaneFraction * 100)}
          min={10}
          max={90}
          valueUnit="percent"
          onResize={handleResizeMainSplit}
          onResizeTo={handleResizeMainSplitTo}
          onResizeEnd={commitMainSplitFraction}
          collapsed={rightPaneCollapsed ? 'after' : leftPaneCollapsed ? 'before' : undefined}
          collapsible={{
            side: 'after',
            restoreValue: Math.round(
              Math.min(0.9, Math.max(0.1, prevLeftPaneFraction.current || 0.5)) * 100,
            ),
          }}
        />

        {/* Right pane */}
        <div
          className="userspace-right-pane"
          ref={rightPaneRef}
          style={{ display: rightPaneCollapsed ? 'none' : undefined }}
        >
          <div
            className={`userspace-preview-section${activeRightTab === 'console' ? ' userspace-preview-section-console' : ''}`}
          >
            {rightPaneCollapsed ? null : renderUserspaceOverlay()}
            {activeRightTab === 'preview' ? (
              <UserSpaceArtifactPreview
                entryPath={previewEntryPath}
                workspaceFiles={previewWorkspaceFiles}
                liveDataConnections={previewLiveDataConnections}
                runtimePreviewUrl={previewFrameUrl ?? undefined}
                runtimePreviewOrigin={previewOrigin ?? undefined}
                runtimeAuthorizationPending={
                  Boolean(activeWorkspaceId) && previewAuthorizationPending
                }
                runtimeAvailable={runtimeStatus?.devserver_running ?? false}
                runtimeError={runtimeStatus?.last_error ?? undefined}
                previewInstanceKey={`${activeWorkspaceId ?? ''}:${previewRefreshCounter}`}
                workspaceId={activeWorkspaceId ?? undefined}
                onExecutionStateChange={setPreviewExecuting}
                onNetworkActivityChange={setPreviewNetworkActivity}
                onLiveDataWarningChange={handleLiveDataWarningChange}
                onLiveDataTimeout={handleLiveDataTimeout}
                onPreviewOverlayMessage={handlePreviewOverlayMessage}
                onPreviewSessionExpired={handlePreviewSessionExpired}
              />
            ) : (
              <>
                {runtimeCapSysAdminMissing && (
                  <div
                    className="userspace-snapshot-item"
                    style={{ marginBottom: 8, alignItems: 'flex-start' }}
                  >
                    <div
                      className="userspace-snapshot-info"
                      style={{
                        flexDirection: 'column',
                        alignItems: 'flex-start',
                        gap: 4,
                        overflow: 'visible',
                      }}
                    >
                      <strong>Runtime isolation notice</strong>
                      <span
                        className="userspace-muted"
                        style={{ whiteSpace: 'normal', overflowWrap: 'anywhere' }}
                      >
                        Runtime is running without CAP_SYS_ADMIN. Console commands run with reduced
                        isolation (chroot fallback). Enable CAP_SYS_ADMIN on the runtime service for
                        full namespace + pivot_root isolation.
                      </span>
                    </div>
                  </div>
                )}
                {runtimeStatus?.last_error && (
                  <div className="userspace-snapshot-item" style={{ marginBottom: 8 }}>
                    <div className="userspace-snapshot-info">
                      <strong>Error</strong>
                      <span className="userspace-muted">{runtimeStatus.last_error}</span>
                    </div>
                  </div>
                )}
                <div className="userspace-runtime-terminal-wrap">
                  <div ref={terminalContainerRef} className="userspace-runtime-terminal" />
                </div>
                {terminalReadOnly && (
                  <div className="userspace-toolbar-actions" style={{ marginTop: 8 }}>
                    <span className="userspace-muted">
                      Terminal is read-only for your workspace role.
                    </span>
                  </div>
                )}
              </>
            )}
          </div>

          {showSnapshots && (
            <ResizeHandle
              direction="vertical"
              ariaLabel="Resize snapshots panel"
              value={snapshotsListHeight}
              min={SNAPSHOTS_MIN_HEIGHT}
              max={SNAPSHOTS_MAX_HEIGHT}
              valueUnit="pixels"
              onResize={handleSnapshotsResize}
              onResizeTo={handleSnapshotsResizeTo}
            />
          )}

          {/* Snapshots */}
          <div className="userspace-snapshots-section" style={{ marginTop: showSnapshots ? 0 : 8 }}>
            <div className="userspace-snapshots-header">
              <button
                className="userspace-snapshots-toggle"
                disabled={snapshotUiLocked}
                onClick={() => {
                  const next = !showSnapshots;
                  setShowSnapshots(next);
                  if (
                    next &&
                    activeWorkspaceId &&
                    snapshotsLoadedForWorkspace !== activeWorkspaceId
                  ) {
                    void loadSnapshots(activeWorkspaceId);
                  }
                }}
              >
                <History size={14} />
                <span>
                  Snapshots
                  {snapshotsLoadedForWorkspace === activeWorkspaceId
                    ? ` (${snapshotTimelineRows.length})`
                    : ''}
                </span>
                <ChevronDown size={14} className={showSnapshots ? '' : 'rotated'} />
              </button>
              {activeWorkspaceId && canManageDatabaseHistory && (
                <div className="userspace-snapshots-header-db-history">
                  <DatabaseHistoryPanel
                    workspaceId={activeWorkspaceId}
                    workspaceName={activeWorkspace?.name}
                    ownerOrAdmin={canManageDatabaseHistory}
                    triggerLabel="Database history"
                    iconOnly
                    hostId="workspace-snapshot-history"
                    onSnapshotNavigate={handleSnapshotNavigate}
                    onCodeRestored={handleMessageSnapshotRestored}
                    triggerDisabled={snapshotUiLocked}
                  />
                </div>
              )}
            </div>
            {showSnapshots && (
              <div className="userspace-snapshots-list" style={{ height: snapshotsListHeight }}>
                {restoringSnapshotId && (
                  <div
                    className="userspace-snapshot-busy-indicator"
                    role="status"
                    aria-live="polite"
                  >
                    Restoring snapshot {restoringSnapshotId.slice(0, 8)}...
                  </div>
                )}
                {snapshotNavigationNotice && (
                  <div className="userspace-snapshot-busy-indicator" role="status">
                    {snapshotNavigationNotice}
                  </div>
                )}
                {snapshotTimelineRows.length > 0 ? (
                  <div className="userspace-snapshot-graph">
                    {snapshotTimelineRows.length > 0 && (
                      <div className="userspace-snapshot-graph-legend">
                        {snapshotsByBranch.map(({ branch, snapshots: branchSnapshots }) => {
                          const branchColor = snapshotBranchColorById.get(branch.id);
                          const isMainBranch = branch.name === 'Main';
                          return (
                            <button
                              key={`legend-${branch.id}`}
                              type="button"
                              className={`userspace-snapshot-branch-legend ${currentSnapshotBranchId === branch.id ? 'active' : ''}`}
                              onClick={() => handleSwitchSnapshotBranch(branch.id)}
                              disabled={!canEditWorkspace || snapshotUiLocked}
                              title={branch.git_ref_name}
                              style={{ '--userspace-branch-color': branchColor } as CSSProperties}
                            >
                              <span className="userspace-snapshot-branch-legend-name">
                                {branch.name}
                              </span>
                              <span className="userspace-snapshot-branch-legend-count">
                                {branchSnapshots.length}
                              </span>
                              {branch.branched_from_snapshot_id && (
                                <span className="userspace-snapshot-branch-legend-fork">
                                  from {branch.branched_from_snapshot_id.slice(0, 8)}
                                </span>
                              )}
                              {!isMainBranch && canEditWorkspace && (
                                <span
                                  role="button"
                                  tabIndex={0}
                                  className="userspace-snapshot-branch-promote"
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    handlePromoteBranchToMain(branch.id);
                                  }}
                                  onKeyDown={(e) => {
                                    if (e.key === 'Enter' || e.key === ' ') {
                                      e.preventDefault();
                                      e.stopPropagation();
                                      handlePromoteBranchToMain(branch.id);
                                    }
                                  }}
                                  title="Promote this branch to Main"
                                >
                                  <Crown size={10} />
                                </span>
                              )}
                            </button>
                          );
                        })}
                        <button
                          type="button"
                          className="userspace-snapshot-branch-legend"
                          onClick={() => void handleCreateSnapshotBranch()}
                          disabled={!canEditWorkspace || snapshotUiLocked || !currentSnapshotId}
                          title="Create a new branch from the current snapshot"
                        >
                          <Plus size={12} />
                        </button>
                        {staleBranches.length > 0 && (
                          <button
                            type="button"
                            className="userspace-snapshot-branch-legend stale-toggle"
                            onClick={() => setShowStaleBranches((prev) => !prev)}
                            title={
                              showStaleBranches ? 'Hide stale branches' : 'Show stale branches'
                            }
                          >
                            {showStaleBranches
                              ? `Hide ${staleBranches.length} stale`
                              : `${staleBranches.length} stale`}
                            <ChevronDown size={10} className={showStaleBranches ? '' : 'rotated'} />
                          </button>
                        )}
                        {showStaleBranches &&
                          staleBranches.map((branch) => (
                            <button
                              key={`stale-legend-${branch.id}`}
                              type="button"
                              className="userspace-snapshot-branch-legend stale"
                              onClick={() => handleSwitchSnapshotBranch(branch.id)}
                              disabled={!canEditWorkspace || snapshotUiLocked}
                              title={`${branch.git_ref_name} (${branch.commits_behind ?? 0} commits behind)`}
                            >
                              <span className="userspace-snapshot-branch-legend-name">
                                {branch.name}
                              </span>
                              <span className="userspace-snapshot-branch-legend-count">
                                {branch.commits_behind ?? 0} behind
                              </span>
                              {canEditWorkspace && (
                                <span
                                  role="button"
                                  tabIndex={0}
                                  className="userspace-snapshot-branch-promote"
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    handlePromoteBranchToMain(branch.id);
                                  }}
                                  onKeyDown={(e) => {
                                    if (e.key === 'Enter' || e.key === ' ') {
                                      e.preventDefault();
                                      e.stopPropagation();
                                      handlePromoteBranchToMain(branch.id);
                                    }
                                  }}
                                  title="Promote this branch to Main"
                                >
                                  <Crown size={10} />
                                </span>
                              )}
                            </button>
                          ))}
                      </div>
                    )}

                    {snapshotTimelineRows.map((timelineRow) => {
                      const { snapshot, laneIndex, laneStates, forkLinks } = timelineRow;
                      const databaseWindow = snapshotDatabaseWindows.get(snapshot.id);
                      const isCurrentSnapshot =
                        snapshot.is_current || currentSnapshotId === snapshot.id;
                      const branchColor = snapshotBranchColorById.get(snapshot.branch_id);
                      const isExpanded = expandedSnapshotIds.has(snapshot.id);
                      const diffSummary = snapshotDiffSummaries[snapshot.id];
                      const diffSummaryLoading =
                        loadingSnapshotDiffSummaryIds[snapshot.id] === true;
                      const diffSummaryError = snapshotDiffSummaryErrors[snapshot.id];

                      return (
                        <div
                          key={snapshot.id}
                          ref={(element) => {
                            if (element) {
                              snapshotRowRefs.current.set(snapshot.id, element);
                            } else {
                              snapshotRowRefs.current.delete(snapshot.id);
                            }
                          }}
                          className={`userspace-snapshot-row-group ${isExpanded ? 'expanded' : ''} ${
                            snapshotNavigationTarget?.snapshotId === snapshot.id
                              ? 'userspace-snapshot-row-group--targeted'
                              : ''
                          }`}
                          data-snapshot-id={snapshot.id}
                        >
                          <div
                            className={`userspace-snapshot-graph-row ${isCurrentSnapshot ? 'current' : ''}`}
                            style={{ '--userspace-branch-color': branchColor } as CSSProperties}
                            onClick={() => handleToggleSnapshotExpanded(snapshot.id)}
                            role="button"
                            tabIndex={0}
                            onKeyDown={(event) => {
                              if (event.target !== event.currentTarget) {
                                return;
                              }
                              if (event.key === 'Enter' || event.key === ' ') {
                                event.preventDefault();
                                handleToggleSnapshotExpanded(snapshot.id);
                              }
                            }}
                          >
                            <div
                              className="userspace-snapshot-graph-lanes"
                              style={{
                                gridTemplateColumns: `repeat(${snapshotsByBranch.length}, 18px)`,
                              }}
                              aria-hidden="true"
                            >
                              {snapshotsByBranch.map(({ branch }, branchIndex) => {
                                const laneState = laneStates[branchIndex];
                                const laneColor = snapshotBranchColorById.get(branch.id);
                                return (
                                  <div
                                    key={`${snapshot.id}-${branch.id}`}
                                    className="userspace-snapshot-lane-cell"
                                  >
                                    <span
                                      className={`userspace-snapshot-lane-line ${laneState?.isActive ? 'active' : ''} ${laneState?.isStart ? 'start' : ''} ${laneState?.isEnd ? 'end' : ''}`}
                                      style={
                                        { '--userspace-branch-color': laneColor } as CSSProperties
                                      }
                                    />
                                    {branchIndex === laneIndex && (
                                      <span
                                        className={`userspace-snapshot-node-dot ${isCurrentSnapshot ? 'current' : ''}`}
                                      />
                                    )}
                                  </div>
                                );
                              })}
                              {forkLinks.map((forkLink) => {
                                const forkWidth = forkLink.toLaneIndex - forkLink.fromLaneIndex;
                                if (forkWidth <= 0) {
                                  return null;
                                }
                                return (
                                  <span
                                    key={`${snapshot.id}-${forkLink.branchId}`}
                                    className="userspace-snapshot-fork-link"
                                    style={
                                      {
                                        left: `${forkLink.fromLaneIndex * 18 + 9}px`,
                                        width: `${forkWidth * 18}px`,
                                        '--userspace-branch-color': snapshotBranchColorById.get(
                                          forkLink.branchId,
                                        ),
                                      } as CSSProperties
                                    }
                                  />
                                );
                              })}
                            </div>

                            <div className="userspace-snapshot-row-main">
                              <ChevronRight
                                size={12}
                                className={`userspace-snapshot-expand-chevron ${isExpanded ? 'expanded' : ''}`}
                              />
                              <code className="userspace-snapshot-hash">
                                <SearchHighlightedText
                                  text={snapshot.id.slice(0, 8)}
                                  query={
                                    snapshotNavigationTarget?.snapshotId === snapshot.id
                                      ? snapshot.id.slice(0, 8)
                                      : ''
                                  }
                                />
                              </code>
                              {renamingSnapshotId === snapshot.id ? (
                                <input
                                  className="userspace-snapshot-rename-input"
                                  value={snapshotEditValue}
                                  onChange={(event) => setSnapshotEditValue(event.target.value)}
                                  onBlur={() => void handleSaveSnapshotRename(snapshot.id)}
                                  onClick={(event) => event.stopPropagation()}
                                  onKeyDown={(event) => {
                                    event.stopPropagation();
                                    if (event.key === 'Escape') {
                                      handleCancelSnapshotRename();
                                    }
                                    if (event.key === 'Enter') {
                                      event.preventDefault();
                                      void handleSaveSnapshotRename(snapshot.id);
                                    }
                                  }}
                                  disabled={savingSnapshotRename}
                                />
                              ) : (
                                <span
                                  className="userspace-snapshot-msg"
                                  title={snapshot.message || undefined}
                                >
                                  {snapshot.message || 'No message'}
                                </span>
                              )}
                              {!renamingSnapshotId && canEditWorkspace && snapshot.can_rename && (
                                <button
                                  type="button"
                                  className="userspace-snapshot-rename-btn"
                                  title="Rename snapshot"
                                  disabled={snapshotUiLocked}
                                  onClick={(event) => {
                                    event.stopPropagation();
                                    handleStartSnapshotRename(snapshot);
                                  }}
                                >
                                  <Pencil size={10} />
                                </button>
                              )}
                              {canEditWorkspace && snapshot.can_delete && !renamingSnapshotId && (
                                <div className="userspace-snapshot-row-delete">
                                  {deleteConfirmSnapshotId === snapshot.id ? (
                                    <>
                                      <button
                                        type="button"
                                        className="userspace-snapshot-delete-confirm-btn"
                                        disabled={
                                          deletingSnapshotId === snapshot.id || snapshotUiLocked
                                        }
                                        onClick={(event) => {
                                          event.stopPropagation();
                                          void handleDeleteSnapshot(snapshot.id);
                                        }}
                                      >
                                        {deletingSnapshotId === snapshot.id ? (
                                          <MiniLoadingSpinner variant="icon" size={10} />
                                        ) : (
                                          'Confirm'
                                        )}
                                      </button>
                                      <button
                                        type="button"
                                        className="userspace-snapshot-delete-cancel-btn"
                                        disabled={deletingSnapshotId === snapshot.id}
                                        onClick={(event) => {
                                          event.stopPropagation();
                                          setDeleteConfirmSnapshotId(null);
                                        }}
                                      >
                                        <X size={10} />
                                      </button>
                                    </>
                                  ) : (
                                    <button
                                      type="button"
                                      className="userspace-snapshot-delete-btn"
                                      title="Delete snapshot"
                                      disabled={snapshotUiLocked}
                                      onClick={(event) => {
                                        event.stopPropagation();
                                        setDeleteConfirmSnapshotId(snapshot.id);
                                      }}
                                    >
                                      <Trash2 size={10} />
                                    </button>
                                  )}
                                </div>
                              )}
                              <span className="userspace-snapshot-ts">
                                {formatSnapshotTimestamp(snapshot.created_at)}
                              </span>
                              <div
                                className="userspace-snapshot-row-actions"
                                data-snapshot-actions={snapshot.id}
                                onClick={(event) => event.stopPropagation()}
                              >
                                {isCurrentSnapshot ? (
                                  <span className="userspace-snapshot-current-badge">
                                    You are here
                                  </span>
                                ) : (
                                  <button
                                    type="button"
                                    className="userspace-snapshot-restore-btn"
                                    onClick={(event) => {
                                      event.preventDefault();
                                      event.stopPropagation();
                                      handleSnapshotRestoreChoice(snapshot);
                                    }}
                                    disabled={!canEditWorkspace || snapshotUiLocked}
                                  >
                                    Restore
                                  </button>
                                )}
                                {canManageDatabaseHistory &&
                                  databaseWindow &&
                                  databaseWindow.backups.length > 0 && (
                                    <DatabaseHistoryPanel
                                      workspaceId={activeWorkspaceId ?? ''}
                                      ownerOrAdmin={canManageDatabaseHistory}
                                      captureWindow={{
                                        start: databaseWindow.start,
                                        end: databaseWindow.end,
                                      }}
                                      contextLabel={
                                        databaseWindow.end
                                          ? `Database captures from ${formatSnapshotTimestamp(databaseWindow.start)} to ${formatSnapshotTimestamp(databaseWindow.end)}`
                                          : `Database captures since ${formatSnapshotTimestamp(databaseWindow.start)}`
                                      }
                                      triggerLabel="Database history for this snapshot"
                                      iconOnly
                                      hostId={`snapshot-${snapshot.id}`}
                                      onSnapshotNavigate={handleSnapshotNavigate}
                                      onCodeRestored={handleMessageSnapshotRestored}
                                      triggerDisabled={snapshotUiLocked}
                                    />
                                  )}
                              </div>
                            </div>
                          </div>

                          {linkedSnapshotRestoreId === snapshot.id && (
                            <div
                              className="userspace-snapshot-expanded-panel"
                              data-userspace-snapshot-restore-panel={snapshot.id}
                            >
                              <SnapshotRestorePanel
                                workspaceId={activeWorkspaceId ?? ''}
                                snapshotId={snapshot.id}
                                defaultScope="code"
                                allowCodeRestore={canEditWorkspace}
                                allowDatabaseRestore={isOwner}
                                disabled={navigatingSnapshots}
                                onBusyChange={setLinkedSnapshotRestoreBusy}
                                onCodeRestored={handleMessageSnapshotRestored}
                                onClose={() => setLinkedSnapshotRestoreId(null)}
                              />
                            </div>
                          )}

                          {isExpanded && (
                            <>
                              {diffSummaryLoading ? (
                                <div className="userspace-snapshot-expanded-panel">
                                  <div className="userspace-snapshot-expanded-status">
                                    <MiniLoadingSpinner variant="icon" size={12} />
                                    <span>Loading changed files...</span>
                                  </div>
                                </div>
                              ) : diffSummaryError ? (
                                <div className="userspace-snapshot-expanded-panel">
                                  <p className="userspace-muted userspace-error">
                                    {formatUserSpaceErrorMessage(diffSummaryError)}
                                  </p>
                                </div>
                              ) : !diffSummary ? (
                                <div className="userspace-snapshot-expanded-panel">
                                  <div className="userspace-snapshot-expanded-status">
                                    <MiniLoadingSpinner variant="icon" size={12} />
                                    <span>Loading changed files...</span>
                                  </div>
                                </div>
                              ) : diffSummary.available === false ? (
                                <div
                                  className="userspace-snapshot-expanded-panel"
                                  style={{ margin: 0, padding: '2px 6px 4px' }}
                                >
                                  <p
                                    className="userspace-muted"
                                    style={{
                                      color: 'var(--color-warning, #b26a00)',
                                      margin: 0,
                                      fontSize: 12,
                                    }}
                                  >
                                    {diffSummary.warning ??
                                      'This snapshot history is unavailable in the current workspace repository.'}
                                  </p>
                                </div>
                              ) : diffSummary.files.length > 0 ? (
                                <div className="userspace-snapshot-diff-file-list">
                                  {diffSummary.is_snapshot_own_diff && (
                                    <div className="userspace-snapshot-diff-own-label userspace-muted">
                                      Snapshot contents (no changes to current workspace)
                                    </div>
                                  )}
                                  {diffSummary.files.map((file) => {
                                    const fileKey = getSnapshotDiffFileKey(snapshot.id, file.path);
                                    return (
                                      <button
                                        key={fileKey}
                                        type="button"
                                        className={`userspace-snapshot-diff-file-row ${activeSnapshotFileDiffKey === fileKey ? 'active' : ''}`}
                                        onMouseEnter={() =>
                                          handleSnapshotFileHoverStart(snapshot.id, file.path)
                                        }
                                        onMouseLeave={handleSnapshotFileHoverEnd}
                                        onFocus={() =>
                                          handleSnapshotFileHoverStart(snapshot.id, file.path)
                                        }
                                        onBlur={handleSnapshotFileHoverEnd}
                                      >
                                        <span
                                          className={`userspace-snapshot-diff-status userspace-snapshot-diff-status-${file.status.toLowerCase()}`}
                                        >
                                          {file.status}
                                        </span>
                                        <FileTypeIcon path={file.path} size={14} />
                                        <span
                                          className="userspace-snapshot-diff-path"
                                          title={
                                            file.old_path
                                              ? `${file.old_path} -> ${file.path}`
                                              : file.path
                                          }
                                        >
                                          {file.path}
                                        </span>
                                        {file.old_path && (
                                          <span className="userspace-snapshot-diff-old-path">
                                            from {file.old_path}
                                          </span>
                                        )}
                                        <span className="userspace-snapshot-diff-counts">
                                          +{file.additions} -{file.deletions}
                                        </span>
                                      </button>
                                    );
                                  })}
                                </div>
                              ) : (
                                <div className="userspace-snapshot-expanded-panel">
                                  <p className="userspace-muted">
                                    No changes from this snapshot to the current workspace.
                                  </p>
                                </div>
                              )}
                            </>
                          )}
                        </div>
                      );
                    })}
                  </div>
                ) : snapshotsLoadedForWorkspace !== activeWorkspaceId ? (
                  <p
                    className="userspace-muted"
                    style={{ padding: '8px', display: 'flex', alignItems: 'center', gap: '6px' }}
                  >
                    <MiniLoadingSpinner variant="icon" size={12} /> Loading snapshots
                  </p>
                ) : (
                  <p className="userspace-muted" style={{ padding: '8px' }}>
                    No snapshots yet
                  </p>
                )}
              </div>
            )}
          </div>
        </div>
      </div>

      <FileDiffOverlay
        diff={activeSnapshotFileDiff}
        loading={activeSnapshotFileDiffLoading}
        error={activeSnapshotFileDiffError}
        title={activeSnapshotFileDiffTitle}
        beforeLabel={activeSnapshotFileDiffBeforeLabel}
        afterLabel={activeSnapshotFileDiffAfterLabel}
        formatError={formatUserSpaceErrorMessage}
        onDismiss={diffHover.dismiss}
        onOverlayClick={diffHover.overlayClick}
        onOverlayMouseEnter={diffHover.overlayMouseEnter}
        onOverlayMouseLeave={diffHover.overlayMouseLeave}
      />

      <WorkspaceSqliteInspectorModal
        isOpen={sqliteInspectorOpen && Boolean(activeWorkspaceId)}
        workspaceId={activeWorkspaceId}
        workspaceName={activeWorkspace?.name}
        canEdit={canEditWorkspace}
        canManageHistory={isOwner}
        onClose={handleCloseSqliteInspector}
        onPersistencePromoted={handleSqlitePersistencePromoted}
        onSnapshotNavigate={handleSnapshotNavigate}
        onCodeRestored={handleMessageSnapshotRestored}
      />

      <UserSpaceEnvVarsModal
        isOpen={showEnvVarsModal && Boolean(activeWorkspaceId)}
        onClose={() => setShowEnvVarsModal(false)}
        envVars={envVars}
        loading={envVarsLoading}
        saving={savingEnvVar}
        canManage={isOwner}
        showReadonlyAsCompact
        onCreateEnvVar={handleCreateEnvVar}
        onUpdateEnvVar={handleUpdateEnvVar}
        onDeleteEnvVar={handleDeleteEnvVar}
      />

      {showScmWizard && activeWorkspace && (
        <WorkspaceScmWizard
          workspace={activeWorkspace}
          onClose={() => setShowScmWizard(false)}
          onSyncComplete={handleWorkspaceScmSyncComplete}
          onAskAgent={userspaceGenerationEnabled ? handleAskAgentToPrepareWorkspace : undefined}
          onWorkspaceChanged={async () => {
            const refreshedWorkspace = await api.getUserSpaceWorkspace(activeWorkspace.id);
            setWorkspaces((current) =>
              current.map((workspace) =>
                workspace.id === refreshedWorkspace.id ? refreshedWorkspace : workspace,
              ),
            );
            await Promise.all([
              loadWorkspaceData(activeWorkspace.id),
              loadChangedFileState(activeWorkspace.id),
              loadSnapshots(activeWorkspace.id),
            ]);
          }}
        />
      )}

      {/* === Mounts + Object Storage modal === */}
      {showMountsModal && activeWorkspaceId && (
        <div className="modal-overlay" onClick={handleCloseMountsModal}>
          <div className="modal-content modal-large" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header" style={{ display: 'flex', alignItems: 'center', gap: 0 }}>
              <div style={{ display: 'flex', gap: 0, flex: 1 }}>
                <button
                  type="button"
                  style={{
                    background: 'transparent',
                    border: 'none',
                    borderBottom:
                      mountsModalTab === 'mounts'
                        ? '2px solid var(--color-accent)'
                        : '2px solid transparent',
                    padding: '8px 16px',
                    cursor: 'pointer',
                    color:
                      mountsModalTab === 'mounts'
                        ? 'var(--color-text-primary)'
                        : 'var(--color-text-secondary)',
                    fontSize: 14,
                    fontWeight: 600,
                    transition: 'color 0.15s, border-color 0.15s',
                  }}
                  onClick={() => setMountsModalTab('mounts')}
                >
                  Filesystem Mounts
                </button>
                <button
                  type="button"
                  style={{
                    background: 'transparent',
                    border: 'none',
                    borderBottom:
                      mountsModalTab === 'object-storage'
                        ? '2px solid var(--color-accent)'
                        : '2px solid transparent',
                    padding: '8px 16px',
                    cursor: 'pointer',
                    color:
                      mountsModalTab === 'object-storage'
                        ? 'var(--color-text-primary)'
                        : 'var(--color-text-secondary)',
                    fontSize: 14,
                    fontWeight: 600,
                    transition: 'color 0.15s, border-color 0.15s',
                  }}
                  onClick={() => setMountsModalTab('object-storage')}
                >
                  Object Storage
                </button>
              </div>
              <button className="modal-close" onClick={handleCloseMountsModal}>
                &times;
              </button>
            </div>
            <div className="modal-body">
              {mountsModalTab === 'object-storage' ? (
                <WorkspaceObjectStorageExplorer
                  workspaceId={activeWorkspaceId}
                  config={objectStorageConfig}
                  loading={objectStorageLoading}
                  canManage={isOwner}
                  onConfigChange={setObjectStorageConfig}
                  onNotify={(message, tone) => {
                    if (tone === 'error') {
                      setError(message);
                    } else {
                      setSuccess(message);
                      setTimeout(() => setSuccess(null), 3000);
                    }
                  }}
                />
              ) : (
                <>
                  {!mountsLoading && mounts.length === 0 && (
                    <p className="userspace-muted" style={{ marginBottom: 12 }}>
                      Attach folders from your connected tools so apps running in this workspace can
                      read and write to them.
                    </p>
                  )}
                  {mountsLoading ? (
                    <p className="userspace-muted">Loading...</p>
                  ) : (
                    <>
                      {mounts.length > 0 && (
                        <div style={{ marginBottom: 16 }}>
                          <strong style={{ display: 'block', marginBottom: 8, fontSize: 13 }}>
                            Active mounts
                          </strong>
                          <div className="userspace-mount-list">
                            {mounts.map((mount) => {
                              const isEjected = !mount.enabled;
                              const SyncModeIcon = getMountSyncModeIcon(mount.sync_mode);
                              const displaySourcePath = resolveSourceDisplayPath(
                                mount.source_path,
                                undefined,
                                { sourceType: mount.source_type },
                              );
                              const isMountEditable = mount.editable !== false;
                              const mountCloudProvider = isCloudMountProvider(mount.source_type)
                                ? mount.source_type
                                : null;
                              const hasCloudSourceAuthIssue =
                                !isEjected &&
                                !mount.source_available &&
                                mount.source_unavailable_kind === 'cloud_auth';
                              const mountSyncErrorMessage = isEjected
                                ? null
                                : hasCloudSourceAuthIssue
                                  ? mount.source_unavailable_reason ||
                                    'Cloud connection is no longer available. Reconnect OAuth for this mount source, then sync again.'
                                  : mount.last_sync_error;
                              const shouldShowSyncNotice =
                                Boolean(mount.sync_notice) && !hasCloudSourceAuthIssue;
                              const canRunManualSync =
                                mount.source_available && !isEjected && isMountEditable;
                              const mountReadOnlyReason =
                                'Read-only: access to this source was revoked by an admin.';
                              return (
                                <div
                                  key={mount.id}
                                  className="userspace-mount-row"
                                  style={
                                    isEjected
                                      ? { opacity: 0.45, filter: 'grayscale(0.6)' }
                                      : undefined
                                  }
                                >
                                  <div className="userspace-mount-primary-row">
                                    <span className="userspace-mount-path-flow">
                                      <HardDrive
                                        size={13}
                                        className="userspace-mount-target-icon"
                                      />
                                      <span className="userspace-mount-source-path">
                                        {displaySourcePath}
                                      </span>
                                      <ArrowRight
                                        size={12}
                                        className="userspace-mount-path-arrow"
                                      />
                                      <span className="userspace-mount-target-path">
                                        {mount.target_path}
                                      </span>
                                      <span className="userspace-mount-tool-label">
                                        ({mount.source_name ?? 'Unknown source'})
                                      </span>
                                    </span>
                                    <div className="userspace-mount-controls">
                                      <span className="userspace-mount-sync-status">
                                        {isEjected && (
                                          <span
                                            className="userspace-status-pill userspace-status-pill-info"
                                            style={{ fontSize: 11 }}
                                            title="Mount is currently unmounted"
                                          >
                                            Unmounted
                                          </span>
                                        )}
                                        {!isEjected && !mount.source_available && (
                                          <span
                                            className="userspace-status-pill userspace-status-pill-danger"
                                            style={{ fontSize: 11 }}
                                            title="Mount source is no longer available"
                                          >
                                            Disconnected
                                          </span>
                                        )}
                                        {!isEjected &&
                                          mount.source_available &&
                                          isWorkspaceMountSyncCapableSourceType(
                                            mount.source_type,
                                          ) &&
                                          (syncingMountId === mount.id ||
                                            previewingMountId === mount.id) && (
                                            <span
                                              className="userspace-status-pill userspace-status-pill-warning"
                                              style={{ fontSize: 11 }}
                                            >
                                              In Progress
                                            </span>
                                          )}
                                        {!isEjected &&
                                          mount.source_available &&
                                          isWorkspaceMountSyncCapableSourceType(
                                            mount.source_type,
                                          ) &&
                                          syncingMountId !== mount.id &&
                                          previewingMountId !== mount.id &&
                                          mount.sync_status === 'synced' && (
                                            <span
                                              className="userspace-status-pill userspace-status-pill-success"
                                              style={{ fontSize: 11 }}
                                            >
                                              Synced
                                            </span>
                                          )}
                                        {!isEjected &&
                                          mount.source_available &&
                                          isWorkspaceMountSyncCapableSourceType(
                                            mount.source_type,
                                          ) &&
                                          syncingMountId !== mount.id &&
                                          previewingMountId !== mount.id &&
                                          mount.sync_status === 'pending' && (
                                            <span
                                              className="userspace-status-pill userspace-status-pill-info"
                                              style={{ fontSize: 11 }}
                                            >
                                              Pending
                                            </span>
                                          )}
                                        {!isEjected &&
                                          mount.source_available &&
                                          isWorkspaceMountSyncCapableSourceType(
                                            mount.source_type,
                                          ) &&
                                          syncingMountId !== mount.id &&
                                          previewingMountId !== mount.id &&
                                          mount.sync_status === 'error' && (
                                            <span
                                              className="userspace-status-pill userspace-status-pill-danger"
                                              style={{ fontSize: 11 }}
                                              title={mount.last_sync_error ?? undefined}
                                            >
                                              Error
                                            </span>
                                          )}
                                        {!isEjected &&
                                          mount.source_available &&
                                          !isWorkspaceMountSyncCapableSourceType(
                                            mount.source_type,
                                          ) && (
                                            <span
                                              className="userspace-status-pill userspace-status-pill-success"
                                              style={{ fontSize: 11 }}
                                            >
                                              Live
                                            </span>
                                          )}
                                      </span>
                                      <div className="userspace-mount-actions">
                                        {isWorkspaceMountSyncCapableSourceType(
                                          mount.source_type,
                                        ) && (
                                          <>
                                            <button
                                              className="btn btn-sm btn-secondary"
                                              onClick={() => {
                                                const modes = WORKSPACE_MOUNT_SYNC_MODE_OPTIONS.map(
                                                  (o) => o.value,
                                                );
                                                const currentIndex = modes.indexOf(mount.sync_mode);
                                                const nextMode =
                                                  modes[(currentIndex + 1) % modes.length];
                                                void handleUpdateMountSyncMode(mount, nextMode);
                                              }}
                                              disabled={
                                                savingMountWatchId === mount.id ||
                                                isEjected ||
                                                !isMountEditable
                                              }
                                              title={
                                                isMountEditable
                                                  ? getMountSyncModeDescription(mount.sync_mode)
                                                  : mountReadOnlyReason
                                              }
                                              style={{
                                                minWidth: 100,
                                                display: 'inline-flex',
                                                alignItems: 'center',
                                                gap: 5,
                                              }}
                                            >
                                              {savingMountWatchId === mount.id ? (
                                                <MiniLoadingSpinner variant="icon" size={12} />
                                              ) : (
                                                <>
                                                  <SyncModeIcon size={12} />{' '}
                                                  {getMountSyncModeLabel(mount.sync_mode)}
                                                </>
                                              )}
                                              <span
                                                role="button"
                                                onClick={(e) => {
                                                  e.stopPropagation();
                                                  setExpandedSyncModeInfo((v) =>
                                                    v?.id === `sync-mode-${mount.id}` &&
                                                    v.mode === 'pinned'
                                                      ? null
                                                      : {
                                                          id: `sync-mode-${mount.id}`,
                                                          mode: 'pinned',
                                                        },
                                                  );
                                                }}
                                                onMouseEnter={() =>
                                                  setExpandedSyncModeInfo((v) =>
                                                    v?.id === `sync-mode-${mount.id}`
                                                      ? v
                                                      : {
                                                          id: `sync-mode-${mount.id}`,
                                                          mode: 'hover',
                                                        },
                                                  )
                                                }
                                                onMouseLeave={() =>
                                                  setExpandedSyncModeInfo((v) =>
                                                    v?.mode === 'pinned' ? v : null,
                                                  )
                                                }
                                                title="About sync modes"
                                                style={{
                                                  display: 'inline-flex',
                                                  alignItems: 'center',
                                                  marginLeft: 2,
                                                  cursor: 'pointer',
                                                  position: 'relative',
                                                }}
                                              >
                                                <Info size={11} />
                                                {expandedSyncModeInfo?.id ===
                                                  `sync-mode-${mount.id}` && (
                                                  <>
                                                    {expandedSyncModeInfo?.mode === 'pinned' && (
                                                      <div
                                                        onClick={(e) => {
                                                          e.stopPropagation();
                                                          setExpandedSyncModeInfo(null);
                                                        }}
                                                        style={{
                                                          position: 'fixed',
                                                          inset: 0,
                                                          zIndex: 999,
                                                        }}
                                                      />
                                                    )}
                                                    <div
                                                      onMouseEnter={() =>
                                                        setExpandedSyncModeInfo((v) =>
                                                          v?.id === `sync-mode-${mount.id}`
                                                            ? { ...v, mode: 'hover' }
                                                            : v,
                                                        )
                                                      }
                                                      onMouseLeave={() =>
                                                        setExpandedSyncModeInfo((v) =>
                                                          v?.mode === 'pinned' ? v : null,
                                                        )
                                                      }
                                                      style={{
                                                        position: 'absolute',
                                                        top: '100%',
                                                        right: 0,
                                                        marginTop: 8,
                                                        padding: 12,
                                                        background: 'var(--color-bg-primary, #fff)',
                                                        border:
                                                          '1px solid var(--color-border, #ddd)',
                                                        borderRadius: 8,
                                                        boxShadow: '0 4px 16px rgba(0,0,0,0.15)',
                                                        fontSize: 12,
                                                        display: 'grid',
                                                        gap: 8,
                                                        minWidth: 280,
                                                        zIndex: 1000,
                                                        whiteSpace: 'normal',
                                                        textAlign: 'left',
                                                      }}
                                                    >
                                                      {WORKSPACE_MOUNT_SYNC_MODE_OPTIONS.map(
                                                        (option) => {
                                                          const OptionIcon = option.icon;
                                                          return (
                                                            <div
                                                              key={option.value}
                                                              style={{
                                                                display: 'flex',
                                                                gap: 8,
                                                                alignItems: 'flex-start',
                                                              }}
                                                            >
                                                              <OptionIcon
                                                                size={13}
                                                                style={{
                                                                  flexShrink: 0,
                                                                  marginTop: 1,
                                                                }}
                                                              />
                                                              <span>
                                                                <strong>{option.label}</strong>:{' '}
                                                                {option.description}
                                                              </span>
                                                            </div>
                                                          );
                                                        },
                                                      )}
                                                    </div>
                                                  </>
                                                )}
                                              </span>
                                            </button>
                                            <button
                                              className={`btn btn-sm ${mount.auto_sync_enabled ? 'btn-primary' : 'btn-secondary userspace-mount-toggle-btn-inactive'}`}
                                              onClick={() =>
                                                handleToggleMountAutoSync(
                                                  mount,
                                                  !mount.auto_sync_enabled,
                                                )
                                              }
                                              disabled={
                                                savingMountWatchId === mount.id ||
                                                isEjected ||
                                                !isMountEditable
                                              }
                                              title={
                                                isMountEditable
                                                  ? mount.auto_sync_enabled
                                                    ? 'Disable Auto Sync and switch to on-demand syncing'
                                                    : 'Enable Auto Sync to keep this mount in sync on a schedule'
                                                  : mountReadOnlyReason
                                              }
                                            >
                                              {savingMountWatchId === mount.id ? (
                                                <MiniLoadingSpinner variant="icon" size={12} />
                                              ) : (
                                                <span className="userspace-mount-toggle-icon">
                                                  Auto Sync
                                                </span>
                                              )}
                                            </button>
                                            {mount.auto_sync_enabled && (
                                              <div className="userspace-mount-interval-menu-anchor">
                                                <button
                                                  className="btn btn-sm btn-secondary userspace-mount-interval-trigger"
                                                  onClick={(e) => {
                                                    const rect =
                                                      e.currentTarget.getBoundingClientRect();
                                                    if (expandedMountIntervalMenuId === mount.id) {
                                                      setExpandedMountIntervalMenuId(null);
                                                      setMountIntervalMenuRect(null);
                                                    } else {
                                                      setMountIntervalMenuRect({
                                                        top: rect.bottom + 8,
                                                        left: rect.right,
                                                      });
                                                      setExpandedMountIntervalMenuId(mount.id);
                                                    }
                                                  }}
                                                  disabled={
                                                    savingMountIntervalId === mount.id ||
                                                    isEjected ||
                                                    !isMountEditable
                                                  }
                                                  title={
                                                    isMountEditable
                                                      ? mount.sync_interval_seconds == null
                                                        ? `Using default sync cadence (${formatMountSyncInterval(MOUNT_SYNC_DEFAULT_SECONDS)})`
                                                        : `Auto Sync checks every ${formatMountSyncInterval(mount.sync_interval_seconds)}`
                                                      : mountReadOnlyReason
                                                  }
                                                >
                                                  {savingMountIntervalId === mount.id ? (
                                                    <MiniLoadingSpinner variant="icon" size={12} />
                                                  ) : (
                                                    <>
                                                      <span>
                                                        {getMountIntervalLabel(
                                                          mount.sync_interval_seconds,
                                                        )}
                                                      </span>
                                                      <ChevronDown size={11} />
                                                    </>
                                                  )}
                                                </button>
                                                {expandedMountIntervalMenuId === mount.id &&
                                                  mountIntervalMenuRect && (
                                                    <>
                                                      <div
                                                        onClick={() => {
                                                          setExpandedMountIntervalMenuId(null);
                                                          setMountIntervalMenuRect(null);
                                                        }}
                                                        style={{
                                                          position: 'fixed',
                                                          inset: 0,
                                                          zIndex: 10000,
                                                        }}
                                                      />
                                                      <div
                                                        className="userspace-mount-interval-menu"
                                                        role="menu"
                                                        aria-label="Auto sync interval"
                                                        style={{
                                                          position: 'fixed',
                                                          top: mountIntervalMenuRect.top,
                                                          right: `calc(100vw - ${mountIntervalMenuRect.left}px)`,
                                                          left: 'auto',
                                                          bottom: 'auto',
                                                          zIndex: 10001,
                                                        }}
                                                      >
                                                        <div className="userspace-mount-interval-menu-copy">
                                                          Choose how often Auto Sync checks this
                                                          mount.
                                                        </div>
                                                        <button
                                                          type="button"
                                                          className={`userspace-mount-interval-menu-item ${mount.sync_interval_seconds == null ? 'active' : ''}`}
                                                          onClick={() => {
                                                            setExpandedMountIntervalMenuId(null);
                                                            setMountIntervalMenuRect(null);
                                                            void handleUpdateMountSyncInterval(
                                                              mount,
                                                              null,
                                                            );
                                                          }}
                                                        >
                                                          <span>
                                                            Use default (
                                                            {formatMountSyncInterval(
                                                              MOUNT_SYNC_DEFAULT_SECONDS,
                                                            )}
                                                            )
                                                          </span>
                                                          {mount.sync_interval_seconds == null && (
                                                            <Check size={11} />
                                                          )}
                                                        </button>
                                                        {WORKSPACE_MOUNT_INTERVAL_OPTIONS.map(
                                                          (seconds) => (
                                                            <button
                                                              key={seconds}
                                                              type="button"
                                                              className={`userspace-mount-interval-menu-item ${mount.sync_interval_seconds === seconds ? 'active' : ''}`}
                                                              onClick={() => {
                                                                setExpandedMountIntervalMenuId(
                                                                  null,
                                                                );
                                                                setMountIntervalMenuRect(null);
                                                                void handleUpdateMountSyncInterval(
                                                                  mount,
                                                                  seconds,
                                                                  mount.sync_start_minute,
                                                                  mount.sync_timezone,
                                                                );
                                                              }}
                                                            >
                                                              <span>
                                                                Every{' '}
                                                                {formatMountSyncInterval(seconds)}
                                                              </span>
                                                              {mount.sync_interval_seconds ===
                                                                seconds && <Check size={11} />}
                                                            </button>
                                                          ),
                                                        )}
                                                        {mount.sync_interval_seconds != null &&
                                                          !WORKSPACE_MOUNT_INTERVAL_OPTIONS.includes(
                                                            mount.sync_interval_seconds,
                                                          ) && (
                                                            <button
                                                              type="button"
                                                              className="userspace-mount-interval-menu-item active"
                                                              onClick={() => {
                                                                setExpandedMountIntervalMenuId(
                                                                  null,
                                                                );
                                                                setMountIntervalMenuRect(null);
                                                                void handleUpdateMountSyncInterval(
                                                                  mount,
                                                                  mount.sync_interval_seconds,
                                                                  mount.sync_start_minute,
                                                                  mount.sync_timezone,
                                                                );
                                                              }}
                                                            >
                                                              <span>
                                                                Every{' '}
                                                                {formatMountSyncInterval(
                                                                  mount.sync_interval_seconds,
                                                                )}
                                                              </span>
                                                              <Check size={11} />
                                                            </button>
                                                          )}
                                                      </div>
                                                    </>
                                                  )}
                                              </div>
                                            )}
                                            {mount.auto_sync_enabled &&
                                              mount.sync_interval_seconds != null && (
                                                <ScheduleStartTimeInput
                                                  enabled={true}
                                                  startMinute={mount.sync_start_minute}
                                                  timezone={mount.sync_timezone}
                                                  onStartMinuteChange={(value) =>
                                                    void handleUpdateMountSyncInterval(
                                                      mount,
                                                      mount.sync_interval_seconds,
                                                      value,
                                                      mount.sync_timezone,
                                                    )
                                                  }
                                                  onTimezoneChange={(value) =>
                                                    void handleUpdateMountSyncInterval(
                                                      mount,
                                                      mount.sync_interval_seconds,
                                                      mount.sync_start_minute,
                                                      value,
                                                    )
                                                  }
                                                  disabled={
                                                    savingMountIntervalId === mount.id ||
                                                    isEjected ||
                                                    !isMountEditable
                                                  }
                                                  label="Start Time"
                                                  style={{ marginBottom: 0, minWidth: 220 }}
                                                />
                                              )}
                                            <button
                                              className="btn btn-secondary btn-sm userspace-mount-sync-now-btn userspace-mount-icon-btn"
                                              onClick={() => handleSyncMount(mount)}
                                              disabled={
                                                syncingMountId === mount.id ||
                                                previewingMountId === mount.id ||
                                                !canRunManualSync
                                              }
                                              title={
                                                canRunManualSync
                                                  ? mount.auto_sync_enabled
                                                    ? 'Run an immediate sync now (Auto Sync remains enabled)'
                                                    : 'Run a one-time on-demand sync now'
                                                  : !mount.source_available
                                                    ? 'Reconnect OAuth for this mount source before syncing'
                                                    : mountReadOnlyReason
                                              }
                                            >
                                              {syncingMountId === mount.id ||
                                              previewingMountId === mount.id ? (
                                                <MiniLoadingSpinner variant="icon" size={12} />
                                              ) : (
                                                <ThemeChromeIcon
                                                  fallback={<RefreshCw size={12} />}
                                                  codicon="refresh"
                                                  size={12}
                                                />
                                              )}
                                            </button>
                                          </>
                                        )}
                                        {isEjected ? (
                                          <>
                                            <button
                                              className="btn btn-secondary btn-sm userspace-mount-icon-btn"
                                              onClick={() => void handleRemount(mount)}
                                              disabled={
                                                deletingMountId === mount.id ||
                                                savingMountWatchId === mount.id ||
                                                !isMountEditable
                                              }
                                              title={
                                                isMountEditable ? 'Remount' : mountReadOnlyReason
                                              }
                                            >
                                              {savingMountWatchId === mount.id ? (
                                                <MiniLoadingSpinner variant="icon" size={12} />
                                              ) : (
                                                <HardDriveDownload size={12} />
                                              )}
                                            </button>
                                            <button
                                              className="btn btn-secondary btn-sm userspace-mount-icon-btn"
                                              onClick={() => void handleDeleteMount(mount.id)}
                                              disabled={
                                                deletingMountId === mount.id || !isMountEditable
                                              }
                                              title={
                                                isMountEditable
                                                  ? 'Delete mount permanently'
                                                  : mountReadOnlyReason
                                              }
                                            >
                                              {deletingMountId === mount.id ? (
                                                <MiniLoadingSpinner variant="icon" size={12} />
                                              ) : (
                                                <Trash2 size={12} />
                                              )}
                                            </button>
                                          </>
                                        ) : (
                                          <button
                                            className="btn btn-secondary btn-sm userspace-mount-icon-btn"
                                            onClick={() => void handleEjectMount(mount)}
                                            disabled={
                                              deletingMountId === mount.id ||
                                              savingMountWatchId === mount.id ||
                                              !isMountEditable
                                            }
                                            title={
                                              isMountEditable ? 'Unmount' : mountReadOnlyReason
                                            }
                                          >
                                            {savingMountWatchId === mount.id ? (
                                              <MiniLoadingSpinner variant="icon" size={12} />
                                            ) : (
                                              <HardDriveUpload size={12} />
                                            )}
                                          </button>
                                        )}
                                      </div>
                                    </div>
                                  </div>
                                  <div className="userspace-mount-desc-row">
                                    {editingMountDescriptionId === mount.id ? (
                                      <div className="userspace-mount-desc-edit">
                                        <input
                                          type="text"
                                          className="form-input userspace-mount-desc-input"
                                          placeholder="Description for agents (optional)"
                                          value={editingMountDescriptionDraft}
                                          onChange={(e) =>
                                            setEditingMountDescriptionDraft(e.target.value)
                                          }
                                          onKeyDown={(e) => {
                                            if (e.key === 'Enter')
                                              void handleSaveMountDescription();
                                            if (e.key === 'Escape') {
                                              setEditingMountDescriptionId(null);
                                              setEditingMountDescriptionDraft('');
                                            }
                                          }}
                                          autoFocus
                                        />
                                        <button
                                          className="btn btn-primary btn-sm"
                                          onClick={() => void handleSaveMountDescription()}
                                          disabled={
                                            savingMountDescriptionId === mount.id ||
                                            !isMountEditable
                                          }
                                          title={
                                            isMountEditable
                                              ? 'Save description'
                                              : mountReadOnlyReason
                                          }
                                        >
                                          {savingMountDescriptionId === mount.id ? (
                                            <MiniLoadingSpinner variant="icon" size={12} />
                                          ) : (
                                            <Check size={12} />
                                          )}
                                        </button>
                                        <button
                                          className="btn btn-secondary btn-sm"
                                          onClick={() => {
                                            setEditingMountDescriptionId(null);
                                            setEditingMountDescriptionDraft('');
                                          }}
                                          title="Cancel"
                                        >
                                          <X size={12} />
                                        </button>
                                      </div>
                                    ) : (
                                      <div
                                        className="userspace-mount-desc-display"
                                        onClick={() => {
                                          if (!isMountEditable) return;
                                          setEditingMountDescriptionId(mount.id);
                                          setEditingMountDescriptionDraft(mount.description ?? '');
                                        }}
                                      >
                                        <span className="userspace-mount-desc-text">
                                          {mount.description || 'No description for agents'}
                                        </span>
                                        <button
                                          className="inline-edit-btn userspace-mount-desc-edit-btn"
                                          title={
                                            isMountEditable
                                              ? 'Edit description'
                                              : mountReadOnlyReason
                                          }
                                          disabled={!isMountEditable}
                                          onClick={(e) => {
                                            e.stopPropagation();
                                            if (!isMountEditable) return;
                                            setEditingMountDescriptionId(mount.id);
                                            setEditingMountDescriptionDraft(
                                              mount.description ?? '',
                                            );
                                          }}
                                        >
                                          <Pencil size={11} />
                                        </button>
                                      </div>
                                    )}
                                  </div>
                                  {mount.sync_status === 'error' && mountSyncErrorMessage && (
                                    <div
                                      style={{
                                        display: 'flex',
                                        alignItems: 'flex-start',
                                        gap: 6,
                                        marginTop: 4,
                                        color: 'var(--color-error, #c0392b)',
                                        fontSize: 12,
                                      }}
                                    >
                                      <AlertCircle
                                        size={12}
                                        style={{ flexShrink: 0, marginTop: 2 }}
                                      />
                                      <span>
                                        {mountSyncErrorMessage}
                                        {hasCloudSourceAuthIssue &&
                                          mount.mount_source_scope === 'global' &&
                                          onNavigateToTools && (
                                            <>
                                              {' '}
                                              <a
                                                href="#"
                                                onClick={(event) => {
                                                  event.preventDefault();
                                                  onNavigateToTools('mount-sources');
                                                }}
                                                style={{
                                                  color: 'inherit',
                                                  textDecoration: 'underline',
                                                }}
                                              >
                                                Open Mount Sources
                                              </a>
                                            </>
                                          )}
                                        {hasCloudSourceAuthIssue &&
                                          mount.mount_source_scope === 'user' &&
                                          showPersonalCloudDrives &&
                                          mountCloudProvider && (
                                            <>
                                              {' '}
                                              <a
                                                href="#"
                                                onClick={(event) => {
                                                  event.preventDefault();
                                                  void handleConnectCloudProvider(
                                                    mountCloudProvider,
                                                  );
                                                }}
                                                style={{
                                                  color: 'inherit',
                                                  textDecoration: 'underline',
                                                }}
                                              >
                                                Reconnect OAuth
                                              </a>
                                            </>
                                          )}
                                      </span>
                                    </div>
                                  )}
                                  {shouldShowSyncNotice && (
                                    <div
                                      style={{
                                        display: 'flex',
                                        alignItems: 'flex-start',
                                        gap: 6,
                                        marginTop: 6,
                                        color: 'var(--color-warning, #b26a00)',
                                        fontSize: 12,
                                      }}
                                    >
                                      <AlertCircle
                                        size={12}
                                        style={{ flexShrink: 0, marginTop: 2 }}
                                      />
                                      <span>{mount.sync_notice}</span>
                                    </div>
                                  )}
                                  {!isMountEditable && (
                                    <div
                                      style={{
                                        display: 'flex',
                                        alignItems: 'flex-start',
                                        gap: 6,
                                        marginTop: 6,
                                        color: 'var(--color-warning, #b26a00)',
                                        fontSize: 12,
                                      }}
                                    >
                                      <AlertCircle
                                        size={12}
                                        style={{ flexShrink: 0, marginTop: 2 }}
                                      />
                                      <span>{mountReadOnlyReason}</span>
                                    </div>
                                  )}
                                </div>
                              );
                            })}
                          </div>
                        </div>
                      )}

                      {showConfiguredCloudMountPanel && configuredCloudProviders.length > 0 && (
                        <div
                          style={{
                            border: '1px solid var(--color-border)',
                            borderRadius: 8,
                            padding: 12,
                            display: 'grid',
                            gap: 10,
                            marginBottom: 16,
                          }}
                        >
                          <div
                            style={{
                              display: 'flex',
                              alignItems: 'center',
                              gap: 8,
                              flexWrap: 'wrap',
                            }}
                          >
                            <strong style={{ fontSize: 13 }}>Personal cloud drives</strong>
                            <span style={{ marginLeft: 'auto' }} />
                            {configuredCloudProviders.map((provider) => {
                              const label =
                                provider === 'microsoft_drive' ? 'OneDrive' : 'Google Drive';
                              const hasConnectedAccount = cloudOAuthAccounts.some(
                                (account) => account.provider === provider,
                              );
                              return (
                                <button
                                  key={provider}
                                  type="button"
                                  className="btn btn-secondary btn-sm"
                                  onClick={() => void handleConnectCloudProvider(provider)}
                                  disabled={savingCloudProvider === provider}
                                  title={`Connect ${label}`}
                                >
                                  {savingCloudProvider === provider ? (
                                    <MiniLoadingSpinner variant="icon" size={12} />
                                  ) : (
                                    <ExternalLink size={12} />
                                  )}
                                  {provider === 'microsoft_drive'
                                    ? hasConnectedAccount
                                      ? 'Reconnect OneDrive'
                                      : 'Connect OneDrive'
                                    : hasConnectedAccount
                                      ? 'Reconnect Google'
                                      : 'Connect Google'}
                                </button>
                              );
                            })}
                          </div>
                          {(visiblePersonalCloudOAuthAccounts.length > 0 ||
                            visiblePersonalMountSources.length > 0) && (
                            <div style={{ display: 'grid', gap: 8 }}>
                              {visiblePersonalCloudOAuthAccounts.map((account) => {
                                const hasSource = personalMountSources.some(
                                  (source) => source.oauth_account_id === account.id,
                                );
                                return (
                                  <div
                                    key={account.id}
                                    style={{
                                      display: 'flex',
                                      alignItems: 'center',
                                      gap: 8,
                                      fontSize: 12,
                                    }}
                                  >
                                    <HardDrive size={12} />
                                    <span>
                                      {account.provider === 'microsoft_drive'
                                        ? 'OneDrive'
                                        : 'Google Drive'}
                                    </span>
                                    <span className="userspace-muted">
                                      {account.account_email ||
                                        account.account_name ||
                                        'Connected account'}
                                    </span>
                                    <span style={{ marginLeft: 'auto' }} />
                                    {!hasSource && (
                                      <button
                                        className="btn btn-secondary btn-sm"
                                        onClick={() =>
                                          void handleCreatePersonalCloudSource(account)
                                        }
                                      >
                                        <Plus size={12} />
                                        Add Source
                                      </button>
                                    )}
                                    <button
                                      className="btn btn-secondary btn-sm"
                                      onClick={() => void handleDisconnectCloudAccount(account)}
                                      disabled={deletingCloudAccountId === account.id || hasSource}
                                      title={
                                        hasSource
                                          ? 'Remove this personal source before disconnecting the account'
                                          : 'Remove OAuth account'
                                      }
                                      aria-label={`Remove ${account.account_email || account.account_name || 'OAuth account'}`}
                                    >
                                      {deletingCloudAccountId === account.id ? (
                                        <MiniLoadingSpinner variant="icon" size={12} />
                                      ) : (
                                        <Trash2 size={12} />
                                      )}
                                    </button>
                                  </div>
                                );
                              })}
                              {visiblePersonalMountSources.map((source) => {
                                const sourceCloudProvider: UserCloudOAuthProvider | null =
                                  isCloudMountProvider(source.source_type)
                                    ? source.source_type
                                    : null;
                                return (
                                  <div key={source.id} style={{ display: 'grid', gap: 4 }}>
                                    <div
                                      style={{
                                        display: 'flex',
                                        alignItems: 'center',
                                        gap: 8,
                                        fontSize: 12,
                                      }}
                                    >
                                      <Check size={12} />
                                      <span>{source.name}</span>
                                      <span className="userspace-muted">
                                        {source.source_type === 'microsoft_drive'
                                          ? 'OneDrive'
                                          : 'Google Drive'}
                                      </span>
                                      {source.source_available === false && (
                                        <span
                                          className="userspace-status-pill userspace-status-pill-danger"
                                          style={{ fontSize: 11 }}
                                          title={source.source_unavailable_reason || undefined}
                                        >
                                          Disconnected
                                        </span>
                                      )}
                                      <span style={{ marginLeft: 'auto' }} />
                                      {source.usage_count === 0 && (
                                        <button
                                          className="btn btn-secondary btn-sm"
                                          onClick={() =>
                                            void handleDeletePersonalCloudSource(source.id)
                                          }
                                          title="Delete personal source"
                                        >
                                          <Trash2 size={12} />
                                        </button>
                                      )}
                                    </div>
                                    {source.source_available === false && (
                                      <div
                                        style={{
                                          display: 'flex',
                                          alignItems: 'flex-start',
                                          gap: 6,
                                          color: 'var(--color-error, #c0392b)',
                                          fontSize: 12,
                                          marginLeft: 20,
                                        }}
                                      >
                                        <AlertCircle
                                          size={12}
                                          style={{ flexShrink: 0, marginTop: 2 }}
                                        />
                                        <span>
                                          {source.source_unavailable_reason ||
                                            'Cloud connection is no longer available.'}
                                          {source.source_unavailable_kind === 'cloud_auth' &&
                                            sourceCloudProvider && (
                                              <>
                                                {' '}
                                                <a
                                                  href="#"
                                                  onClick={(event) => {
                                                    event.preventDefault();
                                                    void handleConnectCloudProvider(
                                                      sourceCloudProvider,
                                                    );
                                                  }}
                                                  style={{
                                                    color: 'inherit',
                                                    textDecoration: 'underline',
                                                  }}
                                                >
                                                  Reconnect OAuth
                                                </a>
                                              </>
                                            )}
                                        </span>
                                      </div>
                                    )}
                                  </div>
                                );
                              })}
                            </div>
                          )}
                        </div>
                      )}

                      {mountableSources.length > 0 ? (
                        <div className="userspace-env-var-form" style={{ marginTop: 12 }}>
                          <strong className="userspace-env-var-form-title">Add mount</strong>
                          {/* Source + Target in same row */}
                          <div
                            style={{
                              display: 'grid',
                              gap: 12,
                              gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))',
                              alignItems: 'start',
                            }}
                          >
                            <div>
                              <div
                                style={{
                                  display: 'flex',
                                  alignItems: 'center',
                                  gap: 0,
                                  marginBottom: 6,
                                }}
                              >
                                <div
                                  className="userspace-muted"
                                  style={{ fontSize: 12, marginRight: 8 }}
                                >
                                  <strong>Source</strong>
                                </div>
                                {mountableSources.map((src) => {
                                  const tabKey = `${src.source_scope}::${src.mount_source_id}::${src.source_path}`;
                                  const isActive =
                                    createMountActiveSourceTab === tabKey ||
                                    (!createMountActiveSourceTab &&
                                      mountableSources[0] &&
                                      tabKey ===
                                        `${mountableSources[0].source_scope}::${mountableSources[0].mount_source_id}::${mountableSources[0].source_path}`);
                                  return (
                                    <button
                                      key={tabKey}
                                      type="button"
                                      style={{
                                        background: 'transparent',
                                        border: 'none',
                                        borderBottom: isActive
                                          ? '2px solid var(--color-accent)'
                                          : '2px solid transparent',
                                        padding: '4px 10px',
                                        cursor: 'pointer',
                                        color: isActive
                                          ? 'var(--color-text-primary)'
                                          : 'var(--color-text-secondary)',
                                        fontSize: 12,
                                        transition: 'color 0.15s, border-color 0.15s',
                                      }}
                                      onClick={() => setCreateMountActiveSourceTab(tabKey)}
                                    >
                                      <span
                                        style={{
                                          marginRight: 5,
                                          opacity: 0.5,
                                          display: 'inline-flex',
                                          verticalAlign: 'middle',
                                        }}
                                      >
                                        {src.source_type === 'ssh' ? (
                                          <Terminal size={11} />
                                        ) : (
                                          <HardDrive size={11} />
                                        )}
                                      </span>
                                      {src.source_name}
                                    </button>
                                  );
                                })}
                              </div>
                              {mountableSources.map((src) => {
                                const tabKey = `${src.source_scope}::${src.mount_source_id}::${src.source_path}`;
                                const isActiveTab =
                                  createMountActiveSourceTab === tabKey ||
                                  (!createMountActiveSourceTab &&
                                    mountableSources[0] &&
                                    tabKey ===
                                      `${mountableSources[0].source_scope}::${mountableSources[0].mount_source_id}::${mountableSources[0].source_path}`);
                                if (!isActiveTab) return null;
                                const browserRootPath = sourcePathToBrowserPath(src.source_path);
                                const isSelectedSource =
                                  src.mount_source_id === createMountSourceId &&
                                  src.source_scope === createMountSourceScope &&
                                  src.source_path === createMountRootSourcePath &&
                                  !!createMountSourcePath;
                                return (
                                  <div key={tabKey}>
                                    <ConstrainedPathBrowser
                                      currentPath={isSelectedSource ? createMountBrowserPath : ''}
                                      rootPath={browserRootPath}
                                      rootLabel={resolveSourceDisplayPath(
                                        src.source_path,
                                        createMountBrowserPathDisplayMap,
                                        { sourceType: src.source_type },
                                      )}
                                      defaultExpanded={isSelectedSource}
                                      cacheKey={`${src.mount_source_id}:${src.source_path}`}
                                      pathDisplayMap={createMountBrowserPathDisplayMap}
                                      pathDisplayOptions={{ sourceType: src.source_type }}
                                      stagedDirectories={
                                        createMountStagedSourceDirectories[
                                          getMountSourceBrowserStageKey(
                                            src.source_scope,
                                            src.mount_source_id,
                                            src.source_path,
                                          )
                                        ] ?? []
                                      }
                                      onStageDirectory={(path) => {
                                        const stageKey = getMountSourceBrowserStageKey(
                                          src.source_scope,
                                          src.mount_source_id,
                                          src.source_path,
                                        );
                                        const normalizedPath = normalizeMountBrowserPath(path);
                                        setCreateMountStagedSourceDirectories((current) => {
                                          const existingPaths = current[stageKey] ?? [];
                                          if (existingPaths.includes(normalizedPath)) {
                                            return current;
                                          }
                                          return {
                                            ...current,
                                            [stageKey]: [...existingPaths, normalizedPath].sort(
                                              (left, right) => left.localeCompare(right),
                                            ),
                                          };
                                        });
                                      }}
                                      onSelectPath={(selectedPath) => {
                                        setCreateMountSourceId(src.mount_source_id);
                                        setCreateMountSourceScope(src.source_scope);
                                        setCreateMountRootSourcePath(src.source_path);
                                        setCreateMountBrowserPath(
                                          normalizeMountBrowserPath(selectedPath),
                                        );
                                        setCreateMountSourcePath(
                                          browserPathToSourcePath(selectedPath),
                                        );
                                      }}
                                      onBrowsePath={async (path) => {
                                        const result = await api.browseWorkspaceMountSource(
                                          activeWorkspaceId,
                                          {
                                            mount_source_id: src.mount_source_id,
                                            source_scope: src.source_scope,
                                            root_source_path: src.source_path,
                                            path,
                                          },
                                        );
                                        setCreateMountBrowserPathDisplayMap((current) =>
                                          mergeBrowserPathDisplayMapFromBrowseResponse(
                                            current,
                                            result,
                                            { sourceType: src.source_type },
                                          ),
                                        );
                                        return result;
                                      }}
                                    />
                                  </div>
                                );
                              })}
                            </div>
                            <div>
                              <div
                                className="userspace-muted"
                                style={{ marginBottom: 11, fontSize: 12 }}
                              >
                                <strong>Target in workspace</strong>
                              </div>
                              <ConstrainedPathBrowser
                                currentPath={createMountTargetBrowserPath}
                                rootPath="/"
                                rootLabel="/"
                                defaultExpanded={false}
                                cacheKey={workspaceMountTargetBrowserCacheKey}
                                emptyMessage="Workspace directory is empty"
                                canSelectPath={(path) => {
                                  const normalized = normalizeMountBrowserPath(path);
                                  if (normalized === '/') return false;
                                  const asTargetPath = `/workspace${normalized}`;
                                  return !mounts.some((m) => m.target_path === asTargetPath);
                                }}
                                cannotSelectPathMessage="This path is already mounted"
                                isPathDisabled={(path) => {
                                  const asTargetPath = `/workspace${normalizeMountBrowserPath(path)}`;
                                  return mounts.some((m) => m.target_path === asTargetPath)
                                    ? 'Mounted'
                                    : null;
                                }}
                                stagedDirectories={createMountStagedTargetDirectories}
                                onStageDirectory={(path) => {
                                  const normalizedPath = normalizeMountBrowserPath(path);
                                  setCreateMountStagedTargetDirectories((current) =>
                                    current.includes(normalizedPath)
                                      ? current
                                      : [...current, normalizedPath].sort((left, right) =>
                                          left.localeCompare(right),
                                        ),
                                  );
                                }}
                                onSelectPath={(selectedPath) => {
                                  const normalizedPath = normalizeMountBrowserPath(selectedPath);
                                  setCreateMountTargetBrowserPath(normalizedPath);
                                  setCreateMountTargetPath(
                                    browserPathToWorkspaceMountTargetPath(normalizedPath),
                                  );
                                }}
                                onBrowsePath={browseWorkspaceMountTargetPath}
                              />
                            </div>
                          </div>
                          <input
                            type="text"
                            className="form-input"
                            placeholder="Description for agents (optional)"
                            value={createMountDescription}
                            onChange={(e) => setCreateMountDescription(e.target.value)}
                          />
                          {isWorkspaceMountSyncCapableSourceType(
                            createMountSelectedSource?.source_type,
                          ) &&
                            (() => {
                              const CreateSyncModeIcon = getMountSyncModeIcon(createMountSyncMode);
                              return (
                                <div style={{ display: 'grid', gap: 6 }}>
                                  <label className="userspace-muted" style={{ fontSize: 12 }}>
                                    <strong>Sync mode</strong>
                                  </label>
                                  <button
                                    className="btn btn-sm btn-secondary"
                                    type="button"
                                    onClick={() => {
                                      const modes = WORKSPACE_MOUNT_SYNC_MODE_OPTIONS.map(
                                        (o) => o.value,
                                      );
                                      const currentIndex = modes.indexOf(createMountSyncMode);
                                      setCreateMountSyncMode(
                                        modes[(currentIndex + 1) % modes.length],
                                      );
                                    }}
                                    title={getMountSyncModeDescription(createMountSyncMode)}
                                    style={{
                                      padding: '8px 10px',
                                      borderRadius: 6,
                                      textAlign: 'left',
                                      display: 'inline-flex',
                                      alignItems: 'center',
                                      gap: 6,
                                    }}
                                  >
                                    <CreateSyncModeIcon size={13} />{' '}
                                    {getMountSyncModeLabel(createMountSyncMode)}
                                    <span
                                      role="button"
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        setExpandedSyncModeInfo((v) =>
                                          v?.id === 'sync-mode-add-mount' && v.mode === 'pinned'
                                            ? null
                                            : { id: 'sync-mode-add-mount', mode: 'pinned' },
                                        );
                                      }}
                                      onMouseEnter={() =>
                                        setExpandedSyncModeInfo((v) =>
                                          v?.id === 'sync-mode-add-mount'
                                            ? v
                                            : { id: 'sync-mode-add-mount', mode: 'hover' },
                                        )
                                      }
                                      onMouseLeave={() =>
                                        setExpandedSyncModeInfo((v) =>
                                          v?.mode === 'pinned' ? v : null,
                                        )
                                      }
                                      title="About sync modes"
                                      style={{
                                        display: 'inline-flex',
                                        alignItems: 'center',
                                        marginLeft: 2,
                                        cursor: 'pointer',
                                        position: 'relative',
                                      }}
                                    >
                                      <Info size={11} />
                                      {expandedSyncModeInfo?.id === 'sync-mode-add-mount' && (
                                        <>
                                          {expandedSyncModeInfo?.mode === 'pinned' && (
                                            <div
                                              onClick={(e) => {
                                                e.stopPropagation();
                                                setExpandedSyncModeInfo(null);
                                              }}
                                              style={{ position: 'fixed', inset: 0, zIndex: 999 }}
                                            />
                                          )}
                                          <div
                                            onMouseEnter={() =>
                                              setExpandedSyncModeInfo((v) =>
                                                v?.id === 'sync-mode-add-mount'
                                                  ? { ...v, mode: 'hover' }
                                                  : v,
                                              )
                                            }
                                            onMouseLeave={() =>
                                              setExpandedSyncModeInfo((v) =>
                                                v?.mode === 'pinned' ? v : null,
                                              )
                                            }
                                            style={{
                                              position: 'absolute',
                                              top: '100%',
                                              left: 0,
                                              marginTop: 8,
                                              padding: 12,
                                              background: 'var(--color-bg-primary, #fff)',
                                              border: '1px solid var(--color-border, #ddd)',
                                              borderRadius: 8,
                                              boxShadow: '0 4px 16px rgba(0,0,0,0.15)',
                                              fontSize: 12,
                                              display: 'grid',
                                              gap: 8,
                                              minWidth: 280,
                                              zIndex: 1000,
                                              whiteSpace: 'normal',
                                              textAlign: 'left',
                                            }}
                                          >
                                            {WORKSPACE_MOUNT_SYNC_MODE_OPTIONS.map((option) => {
                                              const OptionIcon = option.icon;
                                              return (
                                                <div
                                                  key={option.value}
                                                  style={{
                                                    display: 'flex',
                                                    gap: 8,
                                                    alignItems: 'flex-start',
                                                  }}
                                                >
                                                  <OptionIcon
                                                    size={13}
                                                    style={{ flexShrink: 0, marginTop: 1 }}
                                                  />
                                                  <span>
                                                    <strong>{option.label}</strong>:{' '}
                                                    {option.description}
                                                  </span>
                                                </div>
                                              );
                                            })}
                                          </div>
                                        </>
                                      )}
                                    </span>
                                  </button>
                                  <label
                                    className="userspace-muted"
                                    style={{ fontSize: 12, display: 'grid', gap: 6 }}
                                  >
                                    <strong>Auto Sync cadence</strong>
                                    <select
                                      className="form-input"
                                      value={mountIntervalSelectValue(
                                        createMountSyncIntervalSeconds,
                                      )}
                                      onChange={(e) => {
                                        const value = e.target.value;
                                        if (value === 'custom') return;
                                        setCreateMountSyncIntervalSeconds(
                                          value === 'inherit' ? null : parseInt(value, 10),
                                        );
                                        if (value === 'inherit') {
                                          setCreateMountSyncStartMinute(null);
                                          setCreateMountSyncTimezone(null);
                                        } else {
                                          setCreateMountSyncStartMinute(
                                            (current) => current ?? defaultScheduleStartMinute(),
                                          );
                                          setCreateMountSyncTimezone(
                                            (current) => current ?? defaultScheduleTimezone(),
                                          );
                                        }
                                      }}
                                      title="How often Auto Sync checks this mount"
                                      style={{
                                        width: '100%',
                                        maxWidth: 168,
                                        height: 30,
                                        minHeight: 30,
                                        padding: '4px 8px',
                                        fontSize: 12,
                                        lineHeight: '16px',
                                      }}
                                    >
                                      <option value="inherit">
                                        Use default (
                                        {formatMountSyncInterval(MOUNT_SYNC_DEFAULT_SECONDS)})
                                      </option>
                                      {WORKSPACE_MOUNT_INTERVAL_OPTIONS.map((seconds) => (
                                        <option key={seconds} value={seconds}>
                                          Every {formatMountSyncInterval(seconds)}
                                        </option>
                                      ))}
                                    </select>
                                    <ScheduleStartTimeInput
                                      enabled={createMountSyncIntervalSeconds != null}
                                      startMinute={createMountSyncStartMinute}
                                      timezone={createMountSyncTimezone}
                                      onStartMinuteChange={setCreateMountSyncStartMinute}
                                      onTimezoneChange={setCreateMountSyncTimezone}
                                      label="Start Time"
                                    />
                                  </label>
                                </div>
                              );
                            })()}
                          <div className="userspace-env-var-form-actions">
                            <button
                              className="btn btn-primary btn-sm"
                              onClick={handleCreateMount}
                              disabled={isCreateMountDisabled}
                              title={
                                createMountEffectiveTargetPath === '/workspace'
                                  ? 'Select a folder under /workspace before adding the mount'
                                  : undefined
                              }
                            >
                              {savingMount ? (
                                <MiniLoadingSpinner variant="icon" size={14} />
                              ) : (
                                <Plus size={14} />
                              )}
                              Add
                            </button>
                          </div>
                        </div>
                      ) : (
                        <p className="userspace-muted" style={{ marginTop: 12 }}>
                          No mount sources are configured.{' '}
                          {onNavigateToTools ? (
                            <a
                              href="#"
                              onClick={(e) => {
                                e.preventDefault();
                                handleCloseMountsModal();
                                onNavigateToTools('mount-sources');
                              }}
                              style={{ color: 'var(--color-accent)' }}
                            >
                              Add a source in Tools
                            </a>
                          ) : (
                            'Add a mount source in Tools'
                          )}
                          , then attach it here.
                        </p>
                      )}
                    </>
                  )}
                </>
              )}
            </div>
          </div>
        </div>
      )}

      {mountSyncPreview && mountSyncPreviewMount && (
        <div className="modal-overlay" onClick={handleCloseMountSyncPreview}>
          <div className="modal-content modal-small" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h3>
                {mountSyncPreviewIntent === 'sync'
                  ? 'Review Destructive Sync'
                  : 'Confirm Destructive Auto-Sync'}
              </h3>
              <button className="modal-close" onClick={handleCloseMountSyncPreview}>
                &times;
              </button>
            </div>
            <div
              className="modal-body"
              style={{ display: 'grid', gap: 14, maxHeight: '70vh', overflowY: 'auto' }}
            >
              <div style={{ display: 'grid', gap: 6 }}>
                <div className="userspace-muted" style={{ fontSize: 12 }}>
                  <strong>{mountSyncPreviewMount.source_name ?? 'Mount source'}</strong>{' '}
                  {mountSyncPreviewMount.source_path === '.'
                    ? '/'
                    : formatMountSyncPreviewPath(mountSyncPreviewMount.source_path)}{' '}
                  <ArrowRight size={11} style={{ verticalAlign: 'middle' }} />{' '}
                  {mountSyncPreviewMount.target_path}
                </div>
                <div className="userspace-muted" style={{ fontSize: 12 }}>
                  <strong>Mode:</strong> {getMountSyncModeLabel(mountSyncPreview.sync_mode)}
                </div>
                {mountSyncPreview.sync_backend && (
                  <div className="userspace-muted" style={{ fontSize: 12 }}>
                    <strong>Backend:</strong> {mountSyncPreview.sync_backend}
                  </div>
                )}
                {mountSyncPreview.sync_notice && (
                  <div
                    style={{
                      display: 'flex',
                      gap: 6,
                      color: 'var(--color-warning, #b26a00)',
                      fontSize: 12,
                    }}
                  >
                    <AlertCircle size={12} style={{ flexShrink: 0, marginTop: 2 }} />
                    <span>{mountSyncPreview.sync_notice}</span>
                  </div>
                )}
                {mountSyncPreviewIntent !== 'sync' && (
                  <div
                    style={{
                      display: 'flex',
                      gap: 6,
                      color: 'var(--color-warning, #b26a00)',
                      fontSize: 12,
                    }}
                  >
                    <AlertCircle size={12} style={{ flexShrink: 0, marginTop: 2 }} />
                    <span>
                      Auto-sync will keep using this destructive mode until Auto is disabled or the
                      sync mode changes.
                    </span>
                  </div>
                )}
              </div>

              <div style={{ display: 'grid', gap: 10 }}>
                {/* Source deletions */}
                <div
                  style={{
                    padding: 12,
                    borderRadius: 8,
                    border: '1px solid var(--color-border)',
                    background: 'var(--color-bg-tertiary)',
                  }}
                >
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'baseline',
                    }}
                  >
                    <strong>
                      Deletes from source: {mountSyncPreview.delete_from_source_count}
                    </strong>
                    {mountSyncPreview.delete_from_source_count >
                      mountSyncPreview.delete_from_source_paths.length && (
                      <span className="userspace-muted" style={{ fontSize: 11 }}>
                        showing {mountSyncPreview.delete_from_source_paths.length} of{' '}
                        {mountSyncPreview.delete_from_source_count}
                      </span>
                    )}
                  </div>
                  {mountSyncPreview.delete_from_source_paths.length > 0 ? (
                    <>
                      <div className="userspace-muted" style={{ fontSize: 12, marginTop: 4 }}>
                        Files or folders that will be removed from the remote source.
                      </div>
                      <div
                        style={{
                          marginTop: 8,
                          maxHeight: 250,
                          overflowY: 'auto',
                          borderRadius: 4,
                          border: '1px solid var(--color-border)',
                        }}
                      >
                        {mountSyncPreview.delete_from_source_paths.map((path, i) => (
                          <div
                            key={`source:${path}`}
                            title={formatMountSyncPreviewPath(path)}
                            style={{
                              fontSize: 12,
                              fontFamily: 'var(--font-mono)',
                              padding: '4px 8px',
                              overflowWrap: 'anywhere',
                              background: i % 2 === 0 ? 'transparent' : 'rgba(255,255,255,0.03)',
                            }}
                          >
                            {formatMountSyncPreviewPath(path)}
                          </div>
                        ))}
                      </div>
                    </>
                  ) : (
                    <div className="userspace-muted" style={{ fontSize: 12, marginTop: 4 }}>
                      No source deletions detected.
                    </div>
                  )}
                </div>

                {/* Target deletions */}
                <div
                  style={{
                    padding: 12,
                    borderRadius: 8,
                    border: '1px solid var(--color-border)',
                    background: 'var(--color-bg-tertiary)',
                  }}
                >
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'baseline',
                    }}
                  >
                    <strong>
                      Deletes from target: {mountSyncPreview.delete_from_target_count}
                    </strong>
                    {mountSyncPreview.delete_from_target_count >
                      mountSyncPreview.delete_from_target_paths.length && (
                      <span className="userspace-muted" style={{ fontSize: 11 }}>
                        showing {mountSyncPreview.delete_from_target_paths.length} of{' '}
                        {mountSyncPreview.delete_from_target_count}
                      </span>
                    )}
                  </div>
                  {mountSyncPreview.delete_from_target_paths.length > 0 ? (
                    <>
                      <div className="userspace-muted" style={{ fontSize: 12, marginTop: 4 }}>
                        Files or folders that will be removed from the workspace target.
                      </div>
                      <div
                        style={{
                          marginTop: 8,
                          maxHeight: 250,
                          overflowY: 'auto',
                          borderRadius: 4,
                          border: '1px solid var(--color-border)',
                        }}
                      >
                        {mountSyncPreview.delete_from_target_paths.map((path, i) => (
                          <div
                            key={`target:${path}`}
                            title={formatMountSyncPreviewPath(path)}
                            style={{
                              fontSize: 12,
                              fontFamily: 'var(--font-mono)',
                              padding: '4px 8px',
                              overflowWrap: 'anywhere',
                              background: i % 2 === 0 ? 'transparent' : 'rgba(255,255,255,0.03)',
                            }}
                          >
                            {formatMountSyncPreviewPath(path)}
                          </div>
                        ))}
                      </div>
                    </>
                  ) : (
                    <div className="userspace-muted" style={{ fontSize: 12, marginTop: 4 }}>
                      No target deletions detected.
                    </div>
                  )}
                </div>

                {(mountSyncPreview.delete_from_source_count >
                  mountSyncPreview.delete_from_source_paths.length ||
                  mountSyncPreview.delete_from_target_count >
                    mountSyncPreview.delete_from_target_paths.length) && (
                  <div className="userspace-muted" style={{ fontSize: 12 }}>
                    Full list truncated. Run preview again right before syncing if the source or
                    target changes.
                  </div>
                )}
              </div>
            </div>
            <div className="modal-footer" style={{ justifyContent: 'space-between' }}>
              <button className="btn btn-secondary" onClick={handleCloseMountSyncPreview}>
                Cancel
              </button>
              <button
                className="btn btn-danger"
                onClick={() => void handleConfirmMountSyncPreview()}
                disabled={
                  syncingMountId === mountSyncPreviewMount.id ||
                  savingMountWatchId === mountSyncPreviewMount.id
                }
              >
                {mountSyncPreviewIntent === 'sync'
                  ? syncingMountId === mountSyncPreviewMount.id
                    ? 'Syncing...'
                    : 'Confirm Sync'
                  : savingMountWatchId === mountSyncPreviewMount.id
                    ? 'Saving...'
                    : mountSyncPreviewIntent === 'enable-auto'
                      ? 'Enable Auto'
                      : 'Confirm Mode Change'}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* === Admin workspaces modal === */}
      {showAdminWorkspacesModal && (
        <AdminWorkspaceModal
          isOpen={showAdminWorkspacesModal}
          onClose={() => setShowAdminWorkspacesModal(false)}
          currentUser={currentUser}
          onSelectWorkspace={(ws) => {
            setWorkspaces((prev) => {
              if (prev.some((w) => w.id === ws.id)) return prev;
              return [...prev, ws];
            });
            selectActiveWorkspace(ws.id);
            setRuntimeStatus(null);
          }}
          onWorkspaceDeleted={(wsId) => {
            setWorkspaceListError(null);
            setWorkspaces((prev) => prev.filter((w) => w.id !== wsId));
            setWorkspacesTotal((prev) => Math.max(0, prev - 1));
            if (activeWorkspaceId === wsId) {
              selectActiveWorkspace(workspaces.find((w) => w.id !== wsId)?.id ?? null);
            }
          }}
        />
      )}

      {/* === Members modal === */}
      {showMembersModal && activeWorkspace && (
        <MemberManagementModal
          isOpen={showMembersModal}
          onClose={() => setShowMembersModal(false)}
          members={pendingMembers}
          onSave={handleSaveMembers}
          allUsers={allUsers}
          ownerId={activeWorkspace.owner_user_id}
          entityType="workspace"
          formatUserLabel={formatUserLabel}
          saving={savingMembers}
        />
      )}

      {showAgentAccessModal && activeWorkspace && (
        <AgentAccessModal
          key={`agent-access-${activeWorkspace.id}`}
          isOpen={showAgentAccessModal}
          onClose={handleCloseAgentAccessModal}
          sourceWorkspace={activeWorkspace}
          availableWorkspaces={agentGrantWorkspaces.map((workspace) => ({
            ...workspace,
            canGrantReadWrite: canEditUserSpaceWorkspace(workspace, currentUser),
            canGrantSqlite: workspace.owner_user_id === currentUser?.id,
          }))}
          grants={agentGrants}
          onUpsert={handleUpsertAgentGrant}
          onRevoke={handleRevokeAgentGrant}
          loading={agentGrantsLoading}
          savingTargetId={savingAgentGrantTargetId}
          revokingTargetId={revokingAgentGrantTargetId}
          agentCollaborationSection={
            isOwner ? <AgentAccessSection workspaceId={activeWorkspace.id} /> : undefined
          }
          connectAgentSection={
            <ConnectYourAgentPanel
              workspaceId={activeWorkspace.id}
              canManage={isOwner || currentUser.role === 'admin'}
              selectionRequest={agentSelectionRequest ?? undefined}
            />
          }
          openRequest={agentAccessOpenRequest}
        />
      )}

      {showAccountCodingAgentConnectModal && (
        <AccountCodingAgentConnectModal
          isOpen={showAccountCodingAgentConnectModal}
          onClose={handleCloseAccountCodingAgentConnectModal}
          mcpUrl={`${window.location.origin}/mcp`}
        />
      )}

      <ShareLinkModal
        key={activeWorkspaceId}
        isOpen={showShareModal && Boolean(activeWorkspace)}
        loadingShareStatus={loadingShareStatus}
        shareLinkType={shareLinkType}
        shareStatus={activeShareLinkStatus}
        shareLinks={shareLinks}
        selectedShareId={selectedShareId}
        shareSlugDraft={shareSlugDraft}
        shareSlugAvailable={shareSlugAvailable}
        shareAccessMode={shareAccessMode}
        sharePasswordDraft={sharePasswordDraft}
        shareSelectableUsers={shareSelectableUsers}
        shareSelectedUserIdsDraft={shareSelectedUserIdsDraft}
        shareSelectedLdapGroupsDraft={shareSelectedLdapGroupsDraft}
        shareLdapGroupDraft={shareLdapGroupDraft}
        ldapDiscoveredGroups={ldapDiscoveredGroups}
        loadingLdapGroups={loadingLdapGroups}
        shareSubdomainEnabled={shareSubdomainEnabled}
        shareSubdomainDisabledReason={shareSubdomainDisabledReason}
        showProtectedSubdomainNotice={showProtectedSubdomainNotice}
        effectiveShareUrl={effectiveShareUrl}
        activeShareCreatedLabel={activeShareCreatedLabel}
        savingShareAccess={savingShareAccess}
        sharingWorkspace={sharingWorkspace}
        checkingShareSlug={checkingShareSlug}
        shareHasUnsavedChanges={shareHasUnsavedChanges}
        creatingShareLink={sharingWorkspace}
        updatingShareLabel={savingShareLabel}
        deletingSelectedShareLink={deletingSelectedShareLink}
        apiAccessSection={
          isOwner && activeWorkspace ? (
            <ExternalApiAccessSection
              workspaceId={activeWorkspace.id}
              previewOrigin={previewOrigin}
            />
          ) : undefined
        }
        onClose={() => setShowShareModal(false)}
        onSelectShare={handleSelectShare}
        onCreateShareLink={() => {
          void handleCreateShareLink();
        }}
        onSaveShareLabel={(label) => {
          void handleSaveShareLabel(label);
        }}
        onDeleteSelectedShareLink={(shareId) => {
          void handleDeleteSelectedShareLink(shareId);
        }}
        onShareSlugChange={(value: string) => {
          setShareSlugEdited(true);
          setShareSlugDraft(normalizeShareSlugInput(value));
          setShareSlugAvailable(null);
        }}
        onShareAccessModeChange={setShareAccessMode}
        onSharePasswordDraftChange={setSharePasswordDraft}
        onToggleShareSelectedUser={handleToggleShareSelectedUser}
        onShareLdapGroupDraftChange={setShareLdapGroupDraft}
        onAddShareLdapGroup={handleAddShareLdapGroup}
        onRemoveShareLdapGroup={handleRemoveShareLdapGroup}
        onSaveShareAccess={() => {
          void handleSaveShareAccess();
        }}
        onOpenFullPreview={() => {
          void handleOpenFullPreview();
        }}
        onShareUrlInlineCopySuccess={() => {
          setError(null);
          toast.success('Share URL copied');
        }}
        onShareUrlInlineCopyError={(error: Error) => setError(error.message)}
        formatUserLabel={formatUserLabel}
      />

      <ToastContainer toasts={toasts} onDismiss={toast.dismiss} />
    </div>
  );
}
