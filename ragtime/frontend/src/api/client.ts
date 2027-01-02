/**
 * API client for Ragtime Indexer
 */

import type {
  IndexJob,
  IndexResourceStatus,
  IndexInfo,
  GitWebhookConfig,
  GitWebhookDelivery,
  GitWebhookEnableResponse,
  CreateIndexRequest,
  ImportFaissIndexResponse,
  AppSettings,
  GetSettingsResponse,
  EmbeddingStatus,
  SearchMode,
  UpdateSettingsRequest,
  OllamaTestRequest,
  OllamaTestResponse,
  OllamaVisionModelsRequest,
  OllamaVisionModelsResponse,
  VisionModelsRequest,
  VisionModelsResponse,
  LLMModelsRequest,
  LLMModelsResponse,
  ModelCatalogProvider,
  EmbeddingModelsRequest,
  EmbeddingModelsResponse,
  LmStudioModelLoadRequest,
  LmStudioModelUnloadRequest,
  LmStudioModelActionResponse,
  ToolConfig,
  CreateToolConfigRequest,
  UpdateToolConfigRequest,
  InstructionSkill,
  InstructionSkillOwner,
  InstructionSkillSummary,
  CreateInstructionSkillRequest,
  UpdateInstructionSkillRequest,
  InstructionSkillProposal,
  PublishInstructionSkillProposalRequest,
  PublishedInstructionSkillProposal,
  ReorderToolsRequest,
  ExportToolConfigRequest,
  ImportToolConfigRequest,
  ToolTestRequest,
  ToolTestResponse,
  HttpApiOAuthDiscoveryRequest,
  HttpApiOAuthDiscoveryResponse,
  HttpApiEditConfigResponse,
  HttpApiOAuthPollRequest,
  HttpApiOAuthPollResponse,
  HttpApiOAuthStartRequest,
  HttpApiOAuthStartResponse,
  ToolGroup,
  CreateToolGroupRequest,
  UpdateToolGroupRequest,
  ReorderToolGroupsRequest,
  PostgresDiscoverRequest,
  PostgresDiscoverResponse,
  MssqlDiscoverRequest,
  MssqlDiscoverResponse,
  MysqlDiscoverRequest,
  MysqlDiscoverResponse,
  InfluxdbDiscoverRequest,
  InfluxdbDiscoverResponse,
  PdmDiscoverRequest,
  PdmDiscoverResponse,
  SSHKeyPairResponse,
  RemotePairingResponse,
  RemotePairingCreatedResponse,
  HeartbeatResponse,
  Conversation,
  ConversationMessageWindow,
  ConversationWindowEntry,
  ConversationSummary,
  ReceivedConversationShare,
  ConversationCountResponse,
  CreateConversationRequest,
  SendMessageRequest,
  ConversationMessageQueue,
  QueueDispatchResponse,
  QueueMessageResponse,
  QueuedMessageItem,
  UiThemeContext,
  ChatMessage,
  AvailableModelsResponse,
  LoginRequest,
  LoginResponse,
  ModelPreferenceRequest,
  ModelPreferenceResponse,
  AuthStatus,
  User,
  UpdateUserGenerationPolicyRequest,
  WorkspaceDevelopmentCredential,
  WorkspaceDevelopmentCredentialSecretResponse,
  LdapConfig,
  LdapDiscoverRequest,
  LdapDiscoverResponse,
  LdapBindDnLookupRequest,
  LdapBindDnLookupResponse,
  AnalyzeIndexRequest,
  IndexAnalysisResult,
  CheckRepoVisibilityRequest,
  RepoVisibilityResponse,
  FetchBranchesRequest,
  FetchBranchesResponse,
  McpRouteConfig,
  CreateMcpRouteRequest,
  UpdateMcpRouteRequest,
  McpRouteListResponse,
  HealthResponse,
  UserSpaceWorkspace,
  CreateUserSpaceWorkspaceRequest,
  DuplicateUserSpaceWorkspaceRequest,
  UpdateUserSpaceWorkspaceRequest,
  UpdateUserSpaceWorkspaceMembersRequest,
  WorkspaceAgentGrant,
  UpsertWorkspaceAgentGrantRequest,
  RevokeWorkspaceAgentGrantResponse,
  UserSpaceWorkspaceEnvVar,
  UpsertUserSpaceWorkspaceEnvVarRequest,
  DeleteUserSpaceWorkspaceEnvVarResponse,
  UpsertUserSpaceGlobalEnvVarRequest,
  DeleteUserSpaceGlobalEnvVarResponse,
  UserSpaceCodeIndexAdminActionResponse,
  UserSpaceCodeIndexAdminItem,
  UserSpaceCodeIndexJob,
  UserSpaceCodeIndexReconcileResponse,
  UserSpaceObjectStorageConfig,
  CreateUserSpaceObjectStorageBucketRequest,
  UpdateUserSpaceObjectStorageBucketRequest,
  DeleteUserSpaceObjectStorageBucketResponse,
  UserSpaceObjectStorageListResponse,
  UploadUserSpaceObjectStorageObjectResponse,
  RenameUserSpaceObjectStorageObjectRequest,
  DeleteUserSpaceObjectStorageObjectResponse,
  ObjectStorageAdminSettings,
  ObjectStorageMigrationJob,
  UpdateObjectStorageAdminSettingsRequest,
  UserspaceMountSource,
  CreateUserspaceMountSourceRequest,
  UpdateUserspaceMountSourceRequest,
  BrowseUserspaceMountSourceRequest,
  BrowseCloudMountSourceRequest,
  CreateCloudMountSourceDirectoryRequest,
  DeleteUserspaceMountSourceResponse,
  CreateUserUserspaceMountSourceRequest,
  UpdateUserUserspaceMountSourceRequest,
  UserCloudOAuthAccount,
  CloudOAuthProviderStatus,
  CloudOAuthStartRequest,
  CloudOAuthStartResponse,
  CloudOAuthCallbackRequest,
  WorkspaceMount,
  MountableSource,
  BrowseWorkspaceMountSourceRequest,
  WorkspaceMountBrowseResponse,
  WorkspaceMountDirectoryEntry,
  CreateWorkspaceMountRequest,
  UpdateWorkspaceMountRequest,
  DeleteWorkspaceMountResponse,
  WorkspaceMountSyncPreviewRequest,
  WorkspaceMountSyncPreviewResponse,
  WorkspaceMountSyncRequest,
  WorkspaceMountSyncResponse,
  MountSourceAffectedWorkspacesResponse,
  UserSpaceFileInfo,
  UserSpaceFile,
  UpsertUserSpaceFileRequest,
  UserSpaceSnapshot,
  UserSpaceSnapshotDiffSummary,
  UserSpaceSnapshotFileDiff,
  UserSpaceSnapshotTimeline,
  CreateUserSpaceSnapshotRequest,
  UpdateUserSpaceSnapshotRequest,
  SwitchUserSpaceSnapshotBranchRequest,
  CreateUserSpaceSnapshotBranchRequest,
  PromoteUserSpaceSnapshotBranchRequest,
  RestoreUserSpaceSnapshotResponse,
  UserSpaceAvailableTool,
  PaginatedWorkspacesResponse,
  ExecuteComponentRequest,
  ExecuteComponentResponse,
  UserSpaceWorkspaceCreateTask,
  UserSpaceWorkspaceDeleteTask,
  UserSpaceWorkspaceDuplicateTask,
  UserSpaceWorkspaceArchiveExportRequest,
  UserSpaceWorkspaceArchiveExportTask,
  UserSpaceWorkspaceArchiveImportTask,
  UserSpaceWorkspaceArchiveExportListResponse,
  DeleteUserSpaceWorkspaceArchiveExportResponse,
  ToolAccessPolicy,
  AccessPolicyPreviewRequest,
  AccessPolicyPreviewResponse,
  IndexAccessPolicy,
  ToolAccessEntry,
  UserSpaceRuntimeRestartBatchTask,
  WorkspaceAgentAccessStatus,
  WorkspaceExternalApiManifestResponse,
  WorkspaceExternalApiEndpointListResponse,
  WorkspaceExternalApiEndpointItem,
  WorkspaceExternalApiCredentialListResponse,
  WorkspaceExternalApiCredentialItem,
  WorkspaceExternalApiCredentialSecretResponse,
  WorkspaceExternalApiRequestHistoryResponse,
  CreateWorkspaceExternalApiCredentialRequest,
  UserSpaceWorkspaceShareLink,
  UserSpaceWorkspaceShareLinkStatus,
  UserSpaceWorkspaceShareLinkListResponse,
  CreateWorkspaceShareLinkRequest,
  UpdateWorkspaceShareLinkRequest,
  WorkspaceShareSlugAvailabilityResponse,
  UpdateUserSpaceWorkspaceShareAccessRequest,
  ConversationMember,
  UpdateConversationMembersRequest,
  UpdateConversationToolsRequest,
  ConversationToolsResponse,
  UserSpaceRuntimeSessionResponse,
  UserSpaceRuntimeStatusResponse,
  UserSpaceRuntimeActionResponse,
  UserSpaceCapabilityTokenResponse,
  UserSpaceBrowserAuthResponse,
  UserSpaceBrowserSurface,
  UserSpacePreviewLaunchRequest,
  UserSpacePreviewLaunchResponse,
  UserSpaceWorkspaceTabStateResponse,
  WorkspaceConversationSearchResponse,
  ConversationBranchSearchResponse,
  ProviderPromptDebugListResponse,
  ProviderPromptDebugRecord,
  UserSpaceBridgeStatus,
  CopilotAuthStatusResponse,
  CopilotDevicePollRequest,
  CopilotDevicePollResponse,
  CopilotDeviceStartRequest,
  CopilotDeviceStartResponse,
  LlmProviderWire,
  UserSpaceAcknowledgeChangedFilePathRequest,
  UserSpaceChangedFileState,
  UserSpacePreviewSettingsResponse,
  UserSpaceWorkspaceScmConnectionRequest,
  UserSpaceWorkspaceScmConnectionResponse,
  UserSpaceWorkspaceScmPreviewRequest,
  UserSpaceWorkspaceScmPreviewResponse,
  UserSpaceWorkspaceScmImportRequest,
  UserSpaceWorkspaceScmExportRequest,
  UserSpaceWorkspaceScmSyncResponse,
  UserSpaceWorkspaceScmSettingsRequest,
  UserSpaceWorkspaceSqliteImportTask,
  UserSpaceCollabPresenceResponse,
  ConversationShareLink,
  ConversationShareLinkStatus,
  ConversationShareLinkListResponse,
  CreateConversationShareLinkRequest,
  UpdateConversationShareLinkRequest,
  ConversationShareSlugAvailabilityResponse,
  UpdateConversationShareAccessRequest,
  SharedConversationResponse,
  PublicShareTargetResponse,
  CreateServerBackupJobRequest,
  ServerBackupExportListResponse,
  ServerDeploymentEnvironmentRecovery,
  ServerBackupJob,
  ServerBackupRestoreActiveJobsResponse,
  UploadedServerBackupArchive,
  CreateServerRestoreJobRequest,
  ServerRestoreJob,
  CommitServerRestoreJobRequest,
  PublicErrorDetail,
} from '@/types';
import { getThemeSnapshot } from '@/theme/themeSnapshot';
import { ArtifactRequestError, type ModelArtifact } from '@/utils/modelArtifact';
import type { BuiltinInstructionSkill } from '@/utils/instructionSkills';
import {
  clampIndexPreviewDraft,
  indexPolicyToToolAccessPolicy,
  stripEmptyAccessEntries,
  toolAccessPolicyToIndexUpdate,
} from '@/utils/toolAccessOptions';
import { formatPublicErrorDetail, getPublicErrorDetail } from './publicErrorDetail';
import {
  sessionLifecycle,
  type AuthPurpose,
  type RequestAuthContext,
} from '@/auth/sessionLifecycle';
import { desktopFetch, isDesktop, isDesktopDeliveryUnconfirmed } from './desktopTransport';

import type {
  AuthProviderConfig,
  UpdateAuthProviderConfigRequest,
  LocalUserCreateRequest,
  LocalUserUpdateRequest,
  AuthGroup,
  AuthGroupListResponse,
  AuthGroupUpsertRequest,
  SetUserGroupsRequest,
  LdapUserSearchRequest,
  LdapUserProfile,
  LdapUserImportResponse,
  LdapUserTypeaheadRequest,
  LdapUserTypeaheadResponse,
  MfaEnrollCompleteResponse,
  MfaEnrollStartResponse,
  MfaMethod,
  MfaStatusResponse,
  AdminSecurityVerification,
  RecoveryPassStatus,
  RecoveryPassRedeemResponse,
  RecoveryWebauthnStartResponse,
  RecoveryCodesResponse,
  UserDirectoryEntry,
  WebauthnAuthenticateStartResponse,
  WebauthnCredentialSummary,
  WebauthnRegisterCompleteResponse,
  WebauthnRegisterStartResponse,
} from '@/types';
import type {
  ClaudeCodeAuthCompleteResponse,
  ClaudeCodeAuthStartResponse,
  ClaudeCodeAuthStatusResponse,
  OpenAICodexAuthStatusResponse,
  OpenAICodexDevicePollRequest,
  OpenAICodexDevicePollResponse,
  OpenAICodexDeviceStartRequest,
  OpenAICodexDeviceStartResponse,
} from '@/types';
import type { UserSpaceWorkspaceScmImportTask } from '@/types';

import type {
  SqliteInspectorDatabaseListResponse,
  SqliteInspectorInitializeRequest,
  SqliteInspectorInitializeResponse,
  SqliteInspectorDeleteDatabaseResponse,
  SqliteInspectorTableListResponse,
  SqliteInspectorCreateTableRequest,
  SqliteInspectorCreateTableResponse,
  SqliteInspectorTableSchemaResponse,
  SqliteInspectorAlterTableRequest,
  SqliteInspectorAlterTableResponse,
  SqliteInspectorDropTableResponse,
  SqliteInspectorRowPage,
  SqliteInspectorRowListParams,
  SqliteInspectorRowMutationRequest,
  SqliteInspectorRowMutationResponse,
  SqliteInspectorRowUpdateRequest,
  SqliteInspectorRowDeleteRequest,
  SqliteInspectorRowDeleteResponse,
  SqliteInspectorImportDatabaseResponse,
  SqliteInspectorImportTableResponse,
  SqliteInspectorSqlQueryRequest,
  SqliteInspectorSqlQueryResponse,
  SqliteHistoryBackup,
  SqliteBackupJob,
  SqliteHistoryConflictPolicy,
  SqliteHistoryListResponse,
  SqliteHistoryMaintenanceRecoveryResponse,
  SqliteHistoryPreview,
  SqliteHistoryRestoreMode,
  SqliteHistoryRestoreResponse,
} from '@/types';

const API_BASE = '/indexes';
const AUTH_BASE = '/auth';

function toAccessEntryPayload({
  principal_id,
  chat_access,
  workspace_access,
  mcp_access,
}: ToolAccessEntry) {
  return {
    principal_id,
    chat_access,
    workspace_access,
    mcp_access: mcp_access ?? null,
  };
}

function searchAdoption(mode?: SearchMode) {
  return mode ? { search_mode: mode, adopt_search_settings: true } : {};
}

function toolIndexBody(fullReindex = false, mode?: SearchMode): string {
  if (mode && !fullReindex) throw new Error('Changing search mode requires a full reindex.');
  return JSON.stringify({ full_reindex: fullReindex, ...searchAdoption(mode) });
}

export type SshCleanupMode = 'disable_ssh' | 'pairing_only';
export type ToolCleanupStepStatus = 'confirmed' | 'failed' | 'unconfirmed' | 'not_requested';

export interface ToolDeletionCleanup {
  mode: SshCleanupMode;
  steps: {
    pairing_cleanup: ToolCleanupStepStatus;
    ssh_service: ToolCleanupStepStatus;
  };
  warnings: string[];
  local_removal_command?: string;
  local_removal_instructions?: string;
}

export interface DeleteToolConfigOptions {
  sshCleanup?: SshCleanupMode;
  confirmMachineWide?: boolean;
}

export interface DeleteToolConfigResponse {
  cleanup?: ToolDeletionCleanup;
}

function encodeFilePath(path: string): string {
  return path
    .split('/')
    .map((segment) => encodeURIComponent(segment))
    .join('/');
}

function withWorkspaceQuery(url: string, workspaceId?: string): string {
  if (!workspaceId) return url;
  const separator = url.includes('?') ? '&' : '?';
  return `${url}${separator}workspace_id=${encodeURIComponent(workspaceId)}`;
}

function buildClientClockContext(): SendMessageRequest['client_clock'] {
  const now = new Date();
  let timezone: string | null = null;
  try {
    timezone = Intl.DateTimeFormat().resolvedOptions().timeZone || null;
  } catch {
    timezone = null;
  }

  return {
    epoch_ms: now.getTime(),
    timezone,
    utc_offset_minutes: -now.getTimezoneOffset(),
  };
}

function buildUiThemeContext(): UiThemeContext | undefined {
  try {
    const snapshot = getThemeSnapshot();
    return { mode: snapshot.mode, pack: snapshot.pack };
  } catch {
    return undefined;
  }
}

function withClientClock(request: SendMessageRequest): SendMessageRequest {
  return {
    ...request,
    client_clock: request.client_clock ?? buildClientClockContext(),
    ui_theme: request.ui_theme ?? buildUiThemeContext(),
  };
}

type GitWebhookWireProvider = GitWebhookConfig['provider'] | null | undefined;

interface GitWebhookConfigWire {
  enabled: boolean;
  paused?: boolean | null;
  webhook_url: string | null;
  provider?: GitWebhookWireProvider;
  branch?: string | null;
  created_at: string | null;
}

interface GitWebhookEnableResponseWire extends GitWebhookConfigWire {
  secret?: string | null;
}

function normalizeGitWebhookProvider(
  provider: GitWebhookWireProvider,
): GitWebhookConfig['provider'] {
  if (provider === 'github' || provider === 'gitlab' || provider === 'generic') {
    return provider;
  }
  return 'generic';
}

function normalizeGitWebhookConfig(config: GitWebhookConfigWire): GitWebhookConfig {
  return {
    enabled: Boolean(config.enabled),
    paused: Boolean(config.paused),
    webhook_url: typeof config.webhook_url === 'string' ? config.webhook_url : null,
    provider: normalizeGitWebhookProvider(config.provider),
    branch: typeof config.branch === 'string' ? config.branch : '',
    created_at: typeof config.created_at === 'string' ? config.created_at : null,
  };
}

function normalizeGitWebhookEnableResponse(
  config: GitWebhookEnableResponseWire,
): GitWebhookEnableResponse {
  return {
    ...normalizeGitWebhookConfig(config),
    secret: typeof config.secret === 'string' ? config.secret : null,
  };
}

class ApiError extends Error {
  public readonly detail?: string;
  public readonly structuredDetail?: unknown;
  public readonly publicDetail?: PublicErrorDetail;

  constructor(
    message: unknown,
    public status: number,
    detail?: unknown,
  ) {
    const publicDetail = getPublicErrorDetail(detail) ?? getPublicErrorDetail(message);
    const fallback = typeof message === 'string' && message.trim() ? message : 'Request failed';
    super(formatPublicErrorDetail(detail ?? message, fallback));
    this.name = 'ApiError';
    this.detail = typeof detail === 'string' ? detail : undefined;
    this.structuredDetail = detail;
    this.publicDetail = publicDetail ?? undefined;
  }

  /**
   * Check if this is an authentication error (401)
   */
  isAuthError(): boolean {
    return this.status === 401;
  }

  /**
   * Check if this is a permission error (403)
   */
  isPermissionError(): boolean {
    return this.status === 403;
  }
}

/**
 * Wrapper for fetch that includes credentials and handles common options
 */
const responseContexts = new WeakMap<Response, RequestAuthContext>();

/** Fetch with browser auth provenance. Endpoint methods must explicitly classify exceptions. */
export async function apiFetch(
  url: string,
  options: RequestInit = {},
  purpose: AuthPurpose = 'session',
): Promise<Response> {
  const context = sessionLifecycle.capture(purpose);
  if (isDesktop()) {
    const response = await desktopFetch(url, options);
    responseContexts.set(response, context);
    return response;
  }
  const headers = new Headers(options.headers ?? undefined);
  if (typeof window !== 'undefined' && window.location.origin) {
    headers.set('X-Ragtime-Browser-Origin', window.location.origin);
  }
  const response = await fetch(url, {
    ...options,
    headers,
    credentials: 'include',
  });
  responseContexts.set(response, context);
  if (response.status === 401) sessionLifecycle.expire(context);
  return response;
}

export function getResponseAuthContext(response: Response): RequestAuthContext | undefined {
  return responseContexts.get(response);
}

export function isResponseAuthContextCurrent(response: Response): boolean {
  const context = responseContexts.get(response);
  return context !== undefined && sessionLifecycle.isCurrent(context);
}

/** Accept a terminal credential exchange before handing its result to UI callers. */
export function beginResponseSessionEstablishment(response: Response): RequestAuthContext | null {
  const context = responseContexts.get(response);
  return context ? sessionLifecycle.beginEstablishment(context) : null;
}

function obsoleteCredentialResult(): Error {
  return new DOMException('Authentication result is no longer current', 'AbortError');
}

function requireTerminalEstablishment(response: Response): void {
  if (!beginResponseSessionEstablishment(response)) throw obsoleteCredentialResult();
}

function requireCurrentResponse(response: Response): void {
  if (!isResponseAuthContextCurrent(response)) throw obsoleteCredentialResult();
}

function requestRevalidationAfterChallenge401(response: Response): void {
  if (response.status !== 401) return;
  const context = responseContexts.get(response);
  if (context) sessionLifecycle.revalidate(context);
}

async function handleResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const data = await response.json().catch((error) => {
      if (isDesktopDeliveryUnconfirmed(error)) throw error;
      return {};
    });
    throw new ApiError(
      data.detail || `Request failed with status ${response.status}`,
      response.status,
      data.detail,
    );
  }
  return response.json();
}

async function downloadBlobResponse(
  response: Response,
  fallbackFilename: string,
  errorMessage: string,
): Promise<void> {
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new ApiError(data.detail || errorMessage, response.status, data.detail);
  }
  const contentDisposition = response.headers.get('content-disposition') || '';
  const filenameMatch = contentDisposition.match(/filename="?([^";]+)"?/);
  const filename = filenameMatch ? filenameMatch[1] : fallbackFilename;
  const blob = await response.blob();
  const url = window.URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  window.URL.revokeObjectURL(url);
}

function withSqliteOwner(path: string, ownerWorkspaceId?: string): string {
  if (!ownerWorkspaceId) return path;
  const params = new URLSearchParams({ owner_workspace_id: ownerWorkspaceId });
  return `${path}?${params.toString()}`;
}

function startNativeDownload(url: string): void {
  const iframe = document.createElement('iframe');
  iframe.hidden = true;
  iframe.setAttribute('aria-hidden', 'true');
  iframe.src = url;
  document.body.appendChild(iframe);
  window.setTimeout(() => {
    iframe.remove();
  }, 60_000);
}

/**
 * A single Server-Sent Event payload yielded by {@link api.streamChatTask}.
 * The backend stream is dynamically shaped; all fields are optional and an
 * index signature covers forward-compatible keys.
 */
export interface ChatTaskStreamEvent {
  type?: string;
  completed?: boolean;
  status?: string;
  error?: string | PublicErrorDetail;
  code?: string;
  reason?: string;
  next_step?: string;
  request_id?: string;
  reason_code?: string;
  state?: ChatTaskStreamEvent;
  content?: string;
  events?: unknown[];
  version?: number;
  hit_max_iterations?: boolean;
  [key: string]: unknown;
}

function instructionSkillsPath(owner: InstructionSkillOwner): string {
  const ownerSegment = owner.kind === 'tool' ? 'tools' : 'mcp-routes';
  return `${API_BASE}/${ownerSegment}/${encodeURIComponent(owner.id)}/skills`;
}

/** Metadata served by `GET /indexes/solidworks/artifacts/{id}`. */
export interface ModelArtifactMetadata extends ModelArtifact {
  sha256?: string;
  expired: boolean;
  tool_config_name: string | null;
}

export const api = {
  getConversationEventsUrl(conversationId: string, workspaceId?: string): string {
    return withWorkspaceQuery(`${API_BASE}/conversations/${conversationId}/events`, workspaceId);
  },

  /**
   * Artifact metadata for the standalone page. Rejects with ArtifactRequestError carrying the
   * HTTP status (401, 403, 404, 410); `expired` is reported in the body while the file exists.
   */
  async getModelArtifact(artifactId: string): Promise<ModelArtifactMetadata> {
    const response = await apiFetch(
      `${API_BASE}/solidworks/artifacts/${encodeURIComponent(artifactId)}`,
    );
    if (!response.ok) throw new ArtifactRequestError(response.status);
    return response.json() as Promise<ModelArtifactMetadata>;
  },

  async discoverHttpApiOAuth(
    request: HttpApiOAuthDiscoveryRequest,
  ): Promise<HttpApiOAuthDiscoveryResponse> {
    const response = await apiFetch(`${API_BASE}/tools/http-api/oauth/discover`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<HttpApiOAuthDiscoveryResponse>(response);
  },

  async startHttpApiOAuth(request: HttpApiOAuthStartRequest): Promise<HttpApiOAuthStartResponse> {
    const response = await apiFetch(`${API_BASE}/tools/http-api/oauth/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<HttpApiOAuthStartResponse>(response);
  },

  async pollHttpApiOAuth(request: HttpApiOAuthPollRequest): Promise<HttpApiOAuthPollResponse> {
    const response = await apiFetch(`${API_BASE}/tools/http-api/oauth/poll`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<HttpApiOAuthPollResponse>(response);
  },

  async getHttpApiEditConfig(toolId: string): Promise<HttpApiEditConfigResponse> {
    const response = await apiFetch(
      `${API_BASE}/tools/${encodeURIComponent(toolId)}/http-api-edit-config`,
    );
    return handleResponse<HttpApiEditConfigResponse>(response);
  },

  // ===========================================================================
  // Authentication
  // ===========================================================================

  /**
   * Get authentication status
   */
  async getAuthStatus(): Promise<AuthStatus> {
    const response = await apiFetch(`${AUTH_BASE}/status`, { cache: 'no-store' }, 'public');
    return handleResponse<AuthStatus>(response);
  },

  /**
   * Get the current debug TOTP code for the pre-filled MFA field (DEBUG_MODE
   * only). Returns null when debug mode is off or no debug code is available.
   */
  async getDebugTotpCode(): Promise<{ code: string | null }> {
    const response = await apiFetch(`${AUTH_BASE}/debug/totp`, { cache: 'no-store' }, 'public');
    return handleResponse<{ code: string | null }>(response);
  },

  /**
   * Login with username and password
   */
  async login(request: LoginRequest): Promise<LoginResponse> {
    const response = await apiFetch(
      `${AUTH_BASE}/login`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
        // Include cookies
      },
      'challenge',
    );
    const result = await handleResponse<LoginResponse>(response);
    requireCurrentResponse(response);
    if (result.success && !result.mfa_required && !result.mfa_enrollment_required) {
      requireTerminalEstablishment(response);
    }
    return result;
  },

  /**
   * Logout current session
   */
  async logout(): Promise<void> {
    const response = await apiFetch(
      `${AUTH_BASE}/logout`,
      {
        method: 'POST',
      },
      'public',
    );
    if (response.status !== 401) await handleResponse<{ success: boolean }>(response);
  },

  /**
   * Get current user info
   */
  async getCurrentUser(): Promise<User> {
    const response = await apiFetch(`${AUTH_BASE}/me`, {});
    const user = await handleResponse<User>(response);
    requireCurrentResponse(response);
    return user;
  },

  async getModelPreferences(workspaceId?: string): Promise<ModelPreferenceResponse> {
    const response = await apiFetch(
      withWorkspaceQuery(`${API_BASE}/chat/model-preferences`, workspaceId),
      { cache: 'no-store' },
    );
    return handleResponse<ModelPreferenceResponse>(response);
  },

  async updateModelPreference(
    model: string | null,
    workspaceId?: string,
  ): Promise<ModelPreferenceResponse> {
    const request: ModelPreferenceRequest = {
      workspace_id: workspaceId ?? null,
      default_chat_model: model,
    };
    const response = await apiFetch(`${API_BASE}/chat/model-preferences`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<ModelPreferenceResponse>(response);
  },

  /**
   * Update the current user's own theme pack preference.
   * Pass null to clear the personal choice and inherit the global default.
   */
  async updateMyThemePack(themePack: string | null): Promise<User> {
    const response = await apiFetch(`${AUTH_BASE}/me`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ theme_pack: themePack }),
    });
    return handleResponse<User>(response);
  },

  async getMfaStatus(): Promise<MfaStatusResponse> {
    const response = await apiFetch(`${AUTH_BASE}/mfa/status`, {});
    return handleResponse<MfaStatusResponse>(response);
  },

  async setPreferredMfaMethod(method: MfaMethod | null): Promise<MfaStatusResponse> {
    const response = await apiFetch(`${AUTH_BASE}/mfa/preferred-method`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ method }),
    });
    return handleResponse<MfaStatusResponse>(response);
  },

  async startMfaEnrollment(mfaChallengeToken?: string): Promise<MfaEnrollStartResponse> {
    const response = await apiFetch(
      `${AUTH_BASE}/mfa/enroll/start`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mfa_challenge_token: mfaChallengeToken ?? null }),
      },
      mfaChallengeToken ? 'challenge' : 'session',
    );
    return handleResponse<MfaEnrollStartResponse>(response);
  },

  async completeMfaEnrollment(request: {
    code: string;
    enrollment_token: string;
    mfa_challenge_token?: string | null;
    remember_device?: boolean;
  }): Promise<MfaEnrollCompleteResponse> {
    const renewal = request.mfa_challenge_token
      ? null
      : sessionLifecycle.beginRenewal(sessionLifecycle.capture('session'));
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 30_000);
    try {
      const response = await apiFetch(
        `${AUTH_BASE}/mfa/enroll/complete`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(request),
          signal: controller.signal,
        },
        'challenge',
      );
      requestRevalidationAfterChallenge401(response);
      const result = await handleResponse<MfaEnrollCompleteResponse>(response);
      requireCurrentResponse(response);
      if (result.success) {
        if (request.mfa_challenge_token) {
          requireTerminalEstablishment(response);
        } else if (
          !result.user ||
          !sessionLifecycle.renewSession(getResponseAuthContext(response)!, result.user.id)
        ) {
          throw obsoleteCredentialResult();
        }
      } else if (renewal) {
        // A tokenless response that declines enrollment has no later error
        // path to abandon the renewal fence.
        sessionLifecycle.abandonRenewal(renewal);
      }
      return result;
    } catch (error) {
      if (renewal) sessionLifecycle.abandonRenewal(renewal);
      throw error;
    } finally {
      window.clearTimeout(timeout);
    }
  },

  async startTotpRotation(verificationCode: string): Promise<MfaEnrollStartResponse> {
    const response = await apiFetch(
      `${AUTH_BASE}/mfa/totp/rotate/start`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ verification_code: verificationCode }),
      },
      'challenge',
    );
    requestRevalidationAfterChallenge401(response);
    return handleResponse<MfaEnrollStartResponse>(response);
  },

  async completeTotpRotation(request: {
    enrollment_token: string;
    code: string;
  }): Promise<MfaEnrollCompleteResponse> {
    const response = await apiFetch(
      `${AUTH_BASE}/mfa/totp/rotate/complete`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
      'challenge',
    );
    requestRevalidationAfterChallenge401(response);
    return handleResponse<MfaEnrollCompleteResponse>(response);
  },

  async regenerateRecoveryCodes(verificationCode: string): Promise<RecoveryCodesResponse> {
    const response = await apiFetch(
      `${AUTH_BASE}/mfa/recovery-codes/regenerate`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ verification_code: verificationCode }),
      },
      'challenge',
    );
    requestRevalidationAfterChallenge401(response);
    return handleResponse<RecoveryCodesResponse>(response);
  },

  async verifyMfaChallenge(request: {
    mfa_challenge_token: string;
    code: string;
    remember_device?: boolean;
  }): Promise<LoginResponse> {
    const response = await apiFetch(
      `${AUTH_BASE}/mfa/verify`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
      'challenge',
    );
    const result = await handleResponse<LoginResponse>(response);
    requireCurrentResponse(response);
    if (result.success && !result.mfa_required && !result.mfa_enrollment_required) {
      requireTerminalEstablishment(response);
    }
    return result;
  },

  async startWebauthnRegistration(
    mfaChallengeToken?: string,
  ): Promise<WebauthnRegisterStartResponse> {
    const response = await apiFetch(
      `${AUTH_BASE}/mfa/webauthn/register/start`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mfa_challenge_token: mfaChallengeToken ?? null }),
      },
      mfaChallengeToken ? 'challenge' : 'session',
    );
    return handleResponse<WebauthnRegisterStartResponse>(response);
  },

  async completeWebauthnRegistration(request: {
    registration_token: string;
    credential: Record<string, unknown>;
    name?: string;
    mfa_challenge_token?: string;
    remember_device?: boolean;
  }): Promise<WebauthnRegisterCompleteResponse> {
    const response = await apiFetch(
      `${AUTH_BASE}/mfa/webauthn/register/complete`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
      request.mfa_challenge_token ? 'challenge' : 'session',
    );
    const result = await handleResponse<WebauthnRegisterCompleteResponse>(response);
    requireCurrentResponse(response);
    if (result.success && request.mfa_challenge_token) requireTerminalEstablishment(response);
    return result;
  },

  async startWebauthnAuthentication(
    mfaChallengeToken: string,
  ): Promise<WebauthnAuthenticateStartResponse> {
    const response = await apiFetch(
      `${AUTH_BASE}/mfa/webauthn/authenticate/start`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mfa_challenge_token: mfaChallengeToken }),
      },
      'challenge',
    );
    return handleResponse<WebauthnAuthenticateStartResponse>(response);
  },

  async completeWebauthnAuthentication(request: {
    mfa_challenge_token: string;
    authentication_token: string;
    credential: Record<string, unknown>;
    remember_device?: boolean;
  }): Promise<LoginResponse> {
    const response = await apiFetch(
      `${AUTH_BASE}/mfa/webauthn/authenticate/complete`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
      'challenge',
    );
    const result = await handleResponse<LoginResponse>(response);
    requireCurrentResponse(response);
    if (result.success && !result.mfa_required && !result.mfa_enrollment_required) {
      requireTerminalEstablishment(response);
    }
    return result;
  },

  async listWebauthnCredentials(): Promise<{ credentials: WebauthnCredentialSummary[] }> {
    const response = await apiFetch(`${AUTH_BASE}/mfa/webauthn/credentials`, {});
    return handleResponse<{ credentials: WebauthnCredentialSummary[] }>(response);
  },

  async renameWebauthnCredential(id: string, name: string): Promise<WebauthnCredentialSummary> {
    const response = await apiFetch(
      `${AUTH_BASE}/mfa/webauthn/credentials/${encodeURIComponent(id)}`,
      {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name }),
      },
    );
    return handleResponse<WebauthnCredentialSummary>(response);
  },

  async deleteWebauthnCredential(id: string): Promise<void> {
    const response = await apiFetch(
      `${AUTH_BASE}/mfa/webauthn/credentials/${encodeURIComponent(id)}`,
      { method: 'DELETE' },
    );
    await handleResponse<{ success: boolean }>(response);
  },

  async resetUserMfa(userId: string, verificationToken: string): Promise<void> {
    const response = await apiFetch(`${AUTH_BASE}/users/${encodeURIComponent(userId)}/mfa`, {
      method: 'DELETE',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ verification_token: verificationToken }),
    });
    await handleResponse<{ success: boolean }>(response);
  },

  async verifyAdminSecurity(password: string): Promise<AdminSecurityVerification> {
    const response = await apiFetch(
      `${AUTH_BASE}/admin/security/verify`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ password }),
      },
      'challenge',
    );
    return handleResponse<AdminSecurityVerification>(response);
  },

  async getRecoveryPass(userId: string): Promise<RecoveryPassStatus | null> {
    const response = await apiFetch(
      `${AUTH_BASE}/users/${encodeURIComponent(userId)}/mfa/recovery-pass`,
      {},
    );
    const data = await handleResponse<{ grant: RecoveryPassStatus | null }>(response);
    return data.grant;
  },

  async issueRecoveryPass(
    userId: string,
    verificationToken: string,
  ): Promise<{ pass: string; grant: RecoveryPassStatus }> {
    const response = await apiFetch(
      `${AUTH_BASE}/users/${encodeURIComponent(userId)}/mfa/recovery-pass`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ verification_token: verificationToken }),
      },
    );
    return handleResponse<{ pass: string; grant: RecoveryPassStatus }>(response);
  },

  async revokeRecoveryPass(userId: string, verificationToken: string): Promise<void> {
    const response = await apiFetch(
      `${AUTH_BASE}/users/${encodeURIComponent(userId)}/mfa/recovery-pass`,
      {
        method: 'DELETE',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ verification_token: verificationToken }),
      },
    );
    await handleResponse<{ success: boolean }>(response);
  },

  async redeemRecoveryPass(request: {
    mfa_challenge_token: string;
    pass: string;
  }): Promise<RecoveryPassRedeemResponse> {
    const response = await apiFetch(
      `${AUTH_BASE}/mfa/recovery-pass/redeem`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
      'challenge',
    );
    return handleResponse<RecoveryPassRedeemResponse>(response);
  },

  async startRecoveryTotp(recoveryToken: string): Promise<MfaEnrollStartResponse> {
    const response = await apiFetch(
      `${AUTH_BASE}/mfa/recovery-pass/totp/start`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ recovery_token: recoveryToken }),
      },
      'challenge',
    );
    return handleResponse<MfaEnrollStartResponse>(response);
  },

  async completeRecoveryTotp(request: {
    recovery_token: string;
    enrollment_token: string;
    code: string;
  }): Promise<RecoveryCodesResponse> {
    const response = await apiFetch(
      `${AUTH_BASE}/mfa/recovery-pass/totp/complete`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
      'challenge',
    );
    return handleResponse<RecoveryCodesResponse>(response);
  },

  async startRecoveryWebauthn(recoveryToken: string): Promise<RecoveryWebauthnStartResponse> {
    const response = await apiFetch(
      `${AUTH_BASE}/mfa/recovery-pass/webauthn/start`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ recovery_token: recoveryToken }),
      },
      'challenge',
    );
    return handleResponse<RecoveryWebauthnStartResponse>(response);
  },

  async completeRecoveryWebauthn(request: {
    recovery_token: string;
    registration_token: string;
    credential: Record<string, unknown>;
    name: string;
  }): Promise<RecoveryCodesResponse> {
    const response = await apiFetch(
      `${AUTH_BASE}/mfa/recovery-pass/webauthn/complete`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
      'challenge',
    );
    return handleResponse<RecoveryCodesResponse>(response);
  },

  /**
   * Get LDAP configuration (admin only)
   */
  async getLdapConfig(): Promise<LdapConfig> {
    const response = await apiFetch(`${AUTH_BASE}/ldap/config`, {});
    return handleResponse<LdapConfig>(response);
  },

  /**
   * Discover LDAP structure (admin only)
   */
  async discoverLdap(request: LdapDiscoverRequest): Promise<LdapDiscoverResponse> {
    const response = await apiFetch(`${AUTH_BASE}/ldap/discover`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<LdapDiscoverResponse>(response);
  },

  /**
   * Discover LDAP structure using stored credentials (admin only)
   */
  async discoverLdapWithStoredCredentials(): Promise<LdapDiscoverResponse> {
    const response = await apiFetch(`${AUTH_BASE}/ldap/discover`, {
      method: 'GET',
    });
    return handleResponse<LdapDiscoverResponse>(response);
  },

  /**
   * Look up bind DN from username (admin only)
   */
  async lookupBindDn(request: LdapBindDnLookupRequest): Promise<LdapBindDnLookupResponse> {
    const response = await apiFetch(`${AUTH_BASE}/ldap/lookup-bind-dn`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<LdapBindDnLookupResponse>(response);
  },

  /**
   * Update LDAP configuration (admin only)
   */
  async updateLdapConfig(
    config: Partial<LdapConfig> & { bind_password?: string },
  ): Promise<LdapConfig> {
    const response = await apiFetch(`${AUTH_BASE}/ldap/config`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    });
    return handleResponse<LdapConfig>(response);
  },

  async searchLdapUser(request: LdapUserSearchRequest): Promise<LdapUserProfile> {
    const response = await apiFetch(`${AUTH_BASE}/ldap/search-user`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<LdapUserProfile>(response);
  },

  async searchLdapUsers(request: LdapUserTypeaheadRequest): Promise<LdapUserTypeaheadResponse> {
    const response = await apiFetch(`${AUTH_BASE}/ldap/search-users`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<LdapUserTypeaheadResponse>(response);
  },

  async importLdapUser(request: LdapUserSearchRequest): Promise<LdapUserImportResponse> {
    const response = await apiFetch(`${AUTH_BASE}/ldap/import-user`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<LdapUserImportResponse>(response);
  },

  async getAuthProviderConfig(): Promise<AuthProviderConfig> {
    const response = await apiFetch(`${AUTH_BASE}/provider/config`, {});
    return handleResponse<AuthProviderConfig>(response);
  },

  async updateAuthProviderConfig(
    request: UpdateAuthProviderConfigRequest,
  ): Promise<AuthProviderConfig> {
    const response = await apiFetch(`${AUTH_BASE}/provider/config`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<AuthProviderConfig>(response);
  },

  async createLocalUser(request: LocalUserCreateRequest): Promise<User> {
    const response = await apiFetch(`${AUTH_BASE}/local/users`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<User>(response);
  },

  async updateLocalUser(userId: string, request: LocalUserUpdateRequest): Promise<User> {
    const response = await apiFetch(`${AUTH_BASE}/local/users/${userId}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<User>(response);
  },

  async listAuthGroups(): Promise<AuthGroup[]> {
    const response = await apiFetch(`${AUTH_BASE}/groups`, {});
    const data = await handleResponse<AuthGroupListResponse>(response);
    return data.groups;
  },

  async createAuthGroup(request: AuthGroupUpsertRequest): Promise<AuthGroup> {
    const response = await apiFetch(`${AUTH_BASE}/groups`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<AuthGroup>(response);
  },

  async updateAuthGroup(groupId: string, request: AuthGroupUpsertRequest): Promise<AuthGroup> {
    const response = await apiFetch(`${AUTH_BASE}/groups/${groupId}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<AuthGroup>(response);
  },

  async deleteAuthGroup(groupId: string): Promise<void> {
    const response = await apiFetch(`${AUTH_BASE}/groups/${groupId}`, {
      method: 'DELETE',
    });
    await handleResponse(response);
  },

  async setUserGroups(userId: string, request: SetUserGroupsRequest): Promise<User> {
    const response = await apiFetch(`${AUTH_BASE}/users/${userId}/groups`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<User>(response);
  },

  /**
   * List all users
   */
  async listUsers(): Promise<User[]> {
    const take = 500;
    const users = new Map<string, User>();
    let skip = 0;
    for (;;) {
      const response = await apiFetch(`${AUTH_BASE}/users?skip=${skip}&take=${take}`, {});
      const data = await handleResponse<{ users: User[]; total?: number } | User[]>(response);
      // Older servers return a bare array. It is already their complete response.
      if (Array.isArray(data)) return data;
      const page = data.users ?? [];
      const before = users.size;
      page.forEach((user) => users.set(user.id, user));
      if (page.length < take || users.size === before) break;
      // Advance by the response length, not a possibly stale total.
      skip += page.length;
    }
    return [...users.values()];
  },

  /** Get the canonical current representation of one user. */
  async getUser(userId: string): Promise<User> {
    const response = await apiFetch(`${AUTH_BASE}/users/${encodeURIComponent(userId)}`, {});
    return handleResponse<User>(response);
  },

  async updateUserGenerationPolicy(
    userId: string,
    request: UpdateUserGenerationPolicyRequest,
  ): Promise<User> {
    const response = await apiFetch(
      `${AUTH_BASE}/users/${encodeURIComponent(userId)}/generation-policy`,
      {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<User>(response);
  },

  async listWorkspaceDevelopmentCredentials(
    workspaceId: string,
  ): Promise<WorkspaceDevelopmentCredential[]> {
    const response = await apiFetch(
      `${API_BASE}/userspace/development/workspaces/${encodeURIComponent(workspaceId)}/credentials`,
      { cache: 'no-store' },
    );
    const data = await handleResponse<{ items: WorkspaceDevelopmentCredential[] }>(response);
    return data.items;
  },

  async createWorkspaceDevelopmentCredential(
    workspaceId: string,
    request: { name: string; scopes?: string[]; expires_at?: string | null },
  ): Promise<WorkspaceDevelopmentCredentialSecretResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/development/workspaces/${encodeURIComponent(workspaceId)}/credentials`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<WorkspaceDevelopmentCredentialSecretResponse>(response);
  },

  async rotateWorkspaceDevelopmentCredential(
    workspaceId: string,
    credentialId: string,
  ): Promise<WorkspaceDevelopmentCredentialSecretResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/development/workspaces/${encodeURIComponent(workspaceId)}/credentials/${encodeURIComponent(credentialId)}/rotate`,
      { method: 'POST' },
    );
    return handleResponse<WorkspaceDevelopmentCredentialSecretResponse>(response);
  },

  async revokeWorkspaceDevelopmentCredential(
    workspaceId: string,
    credentialId: string,
  ): Promise<WorkspaceDevelopmentCredential> {
    const response = await apiFetch(
      `${API_BASE}/userspace/development/workspaces/${encodeURIComponent(workspaceId)}/credentials/${encodeURIComponent(credentialId)}`,
      { method: 'DELETE' },
    );
    return handleResponse<WorkspaceDevelopmentCredential>(response);
  },

  async deleteWorkspaceDevelopmentCredential(
    workspaceId: string,
    credentialId: string,
  ): Promise<void> {
    const response = await apiFetch(
      `${API_BASE}/userspace/development/workspaces/${encodeURIComponent(workspaceId)}/credentials/${encodeURIComponent(credentialId)}/record`,
      { method: 'DELETE' },
    );
    if (response.status !== 204) {
      if (!response.ok) await handleResponse<never>(response);
      throw new ApiError(`Request failed with status ${response.status}`, response.status);
    }
  },

  async executeWorkspaceDevelopmentOperation<T>(
    workspaceId: string,
    operation: string,
    arguments_: Record<string, unknown> = {},
  ): Promise<T> {
    const response = await apiFetch(
      `${API_BASE}/userspace/development/workspaces/${encodeURIComponent(workspaceId)}/operations/${encodeURIComponent(operation)}`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ arguments: arguments_ }),
      },
    );
    return handleResponse<T>(response);
  },

  /**
   * List all users for member-picker purposes (available to all authenticated users).
   */
  async listUsersDirectory(): Promise<UserDirectoryEntry[]> {
    const response = await apiFetch(`${AUTH_BASE}/users/directory`, {});
    const data = await handleResponse<{ users: UserDirectoryEntry[] } | UserDirectoryEntry[]>(
      response,
    );
    return Array.isArray(data) ? data : ((data as { users: UserDirectoryEntry[] }).users ?? []);
  },

  async getUsageSummary(days = 30): Promise<import('../types/api').UsageSummaryResponse> {
    const response = await apiFetch(`${AUTH_BASE}/usage/summary?days=${days}`, {});
    return handleResponse(response);
  },

  async getUsageProviders(days = 30): Promise<import('../types/api').ProviderBreakdownResponse> {
    const response = await apiFetch(`${AUTH_BASE}/usage/providers?days=${days}`, {});
    return handleResponse(response);
  },

  async getUsageDaily(days = 30): Promise<import('../types/api').DailyTrendResponse> {
    const response = await apiFetch(`${AUTH_BASE}/usage/daily?days=${days}`, {});
    return handleResponse(response);
  },

  async getUsageUsersDaily(days = 30): Promise<import('../types/api').UserDailySeriesResponse> {
    const response = await apiFetch(`${AUTH_BASE}/usage/users/daily?days=${days}`, {});
    return handleResponse(response);
  },

  async getUsageRange(): Promise<import('../types/api').UsageRangeResponse> {
    const response = await apiFetch(`${AUTH_BASE}/usage/range`, {});
    return handleResponse(response);
  },

  async getUsageProviderDailyFailures(
    days = 30,
  ): Promise<import('../types/api').ProviderDailyFailuresResponse> {
    const response = await apiFetch(`${AUTH_BASE}/usage/providers/daily-failures?days=${days}`, {});
    return handleResponse(response);
  },

  async getUsageApi(days = 30): Promise<import('../types/api').ApiUsageResponse> {
    const response = await apiFetch(`${AUTH_BASE}/usage/api?days=${days}`, {});
    return handleResponse(response);
  },

  async getUsageMcp(days = 30): Promise<import('../types/api').McpUsageResponse> {
    const response = await apiFetch(`${AUTH_BASE}/usage/mcp?days=${days}`, {});
    return handleResponse(response);
  },

  async deleteUser(userId: string): Promise<void> {
    const response = await apiFetch(`${AUTH_BASE}/users/${userId}`, {
      method: 'DELETE',
    });
    await handleResponse(response);
  },

  async updateUserRole(userId: string, role: 'admin' | 'user'): Promise<void> {
    const response = await apiFetch(`${AUTH_BASE}/users/${userId}/role`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ role }),
    });
    await handleResponse(response);
  },

  async resetUserRoleOverride(
    userId: string,
  ): Promise<{ success: boolean; role: 'admin' | 'user'; role_manually_set: boolean }> {
    const response = await apiFetch(`${AUTH_BASE}/users/${userId}/role/reset`, {
      method: 'POST',
    });
    return handleResponse(response);
  },

  // ===========================================================================
  // Indexes
  // ===========================================================================

  /**
   * List all available indexes
   */
  async listIndexes(): Promise<IndexInfo[]> {
    const response = await apiFetch(API_BASE, {});
    return handleResponse<IndexInfo[]>(response);
  },

  /**
   * Analyze a git repository before indexing
   * Returns estimated file counts, chunk counts, size, and suggested exclusions
   */
  async analyzeRepository(request: AnalyzeIndexRequest): Promise<IndexAnalysisResult> {
    const response = await apiFetch(`${API_BASE}/analyze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<IndexAnalysisResult>(response);
  },

  /**
   * Analyze an uploaded archive before indexing
   * Returns estimated file counts, chunk counts, size, and suggested exclusions
   */
  async analyzeUpload(formData: FormData): Promise<IndexAnalysisResult> {
    const response = await apiFetch(`${API_BASE}/upload/analyze`, {
      method: 'POST',
      body: formData,
    });
    return handleResponse<IndexAnalysisResult>(response);
  },

  /**
   * Check if a Git repository is publicly accessible.
   * Used to determine whether a token is needed for re-indexing.
   */
  async checkRepoVisibility(request: CheckRepoVisibilityRequest): Promise<RepoVisibilityResponse> {
    const response = await apiFetch(`${API_BASE}/check-visibility`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<RepoVisibilityResponse>(response);
  },

  /**
   * Fetch branches from a Git repository.
   * Uses stored token from existing index if available.
   */
  async fetchBranches(request: FetchBranchesRequest): Promise<FetchBranchesResponse> {
    const response = await apiFetch(`${API_BASE}/fetch-branches`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<FetchBranchesResponse>(response);
  },

  /**
   * List all indexing jobs
   */
  async listJobs(): Promise<IndexJob[]> {
    const response = await apiFetch(`${API_BASE}/jobs`, {});
    return handleResponse<IndexJob[]>(response);
  },

  async getIndexResourceStatus(): Promise<IndexResourceStatus> {
    const response = await apiFetch(`${API_BASE}/resources`, { cache: 'no-store' });
    return handleResponse<IndexResourceStatus>(response);
  },

  /**
   * Get a specific job by ID
   */
  async getJob(jobId: string): Promise<IndexJob> {
    const response = await apiFetch(`${API_BASE}/jobs/${jobId}`, {});
    return handleResponse<IndexJob>(response);
  },

  /**
   * Cancel a pending or processing job
   */
  async cancelJob(jobId: string): Promise<void> {
    const response = await apiFetch(`${API_BASE}/jobs/${jobId}/cancel`, {
      method: 'POST',
    });
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new ApiError(data.detail || 'Cancel failed', response.status, data.detail);
    }
  },

  /**
   * Retry a failed or stuck job
   */
  async retryJob(jobId: string, gitToken?: string): Promise<IndexJob> {
    const response = await apiFetch(`${API_BASE}/jobs/${jobId}/retry`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ git_token: gitToken }),
    });
    return handleResponse<IndexJob>(response);
  },

  /**
   * Upload an archive and create an index
   */
  async uploadAndIndex(formData: FormData): Promise<IndexJob> {
    const response = await apiFetch(`${API_BASE}/upload`, {
      method: 'POST',
      body: formData,
    });
    return handleResponse<IndexJob>(response);
  },

  /**
   * Create an index from a git repository
   */
  async indexFromGit(request: CreateIndexRequest): Promise<IndexJob> {
    const response = await apiFetch(`${API_BASE}/git`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<IndexJob>(response);
  },

  /**
   * Delete an index by name
   */
  async deleteIndex(name: string): Promise<void> {
    const response = await apiFetch(`${API_BASE}/${encodeURIComponent(name)}`, {
      method: 'DELETE',
    });
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new ApiError(data.detail || 'Delete failed', response.status, data.detail);
    }
  },

  /**
   * Toggle an index's enabled status for RAG context
   */
  async toggleIndex(name: string, enabled: boolean): Promise<{ enabled: boolean }> {
    const response = await apiFetch(`${API_BASE}/${encodeURIComponent(name)}/toggle`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled }),
    });
    return handleResponse<{ enabled: boolean }>(response);
  },

  /**
   * Update an index's description for AI context
   */
  async updateIndexDescription(
    name: string,
    description: string,
  ): Promise<{ description: string }> {
    const response = await apiFetch(`${API_BASE}/${encodeURIComponent(name)}/description`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ description }),
    });
    return handleResponse<{ description: string }>(response);
  },

  /**
   * Update an index's search weight for result prioritization
   */
  async updateIndexWeight(name: string, weight: number): Promise<{ weight: number }> {
    const response = await apiFetch(`${API_BASE}/${encodeURIComponent(name)}/weight`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ weight }),
    });
    return handleResponse<{ weight: number }>(response);
  },

  /**
   * Update an index's configuration for next re-index (git indexes only)
   */
  async updateIndexConfig(
    name: string,
    config: import('@/types').UpdateIndexConfigRequest,
  ): Promise<{ git_branch: string; config_snapshot: import('@/types').IndexConfigSnapshot }> {
    const response = await apiFetch(`${API_BASE}/${encodeURIComponent(name)}/config`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    });
    return handleResponse<{
      git_branch: string;
      config_snapshot: import('@/types').IndexConfigSnapshot;
    }>(response);
  },

  /**
   * Rename a git-based index
   */
  async renameIndex(name: string, newName: string): Promise<import('@/types').RenameIndexResponse> {
    const response = await apiFetch(`${API_BASE}/${encodeURIComponent(name)}/rename`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ new_name: newName }),
    });
    return handleResponse<import('@/types').RenameIndexResponse>(response);
  },

  /**
   * Re-index a git-based index by pulling latest changes
   */
  async reindexFromGit(name: string, gitToken?: string, mode?: SearchMode): Promise<IndexJob> {
    const response = await apiFetch(`${API_BASE}/${encodeURIComponent(name)}/reindex`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ git_token: gitToken, ...searchAdoption(mode) }),
    });
    return handleResponse<IndexJob>(response);
  },

  async getIndexWebhook(name: string): Promise<GitWebhookConfig> {
    const response = await apiFetch(`${API_BASE}/${encodeURIComponent(name)}/webhook`);
    const data = await handleResponse<GitWebhookConfigWire>(response);
    return normalizeGitWebhookConfig(data);
  },

  async enableIndexWebhook(name: string): Promise<GitWebhookEnableResponse> {
    const response = await apiFetch(`${API_BASE}/${encodeURIComponent(name)}/webhook`, {
      method: 'POST',
    });
    const data = await handleResponse<GitWebhookEnableResponseWire>(response);
    return normalizeGitWebhookEnableResponse(data);
  },

  async rotateIndexWebhookSecret(name: string): Promise<GitWebhookEnableResponse> {
    const response = await apiFetch(`${API_BASE}/${encodeURIComponent(name)}/webhook/rotate`, {
      method: 'POST',
    });
    const data = await handleResponse<GitWebhookEnableResponseWire>(response);
    return normalizeGitWebhookEnableResponse(data);
  },

  async pauseIndexWebhook(name: string): Promise<GitWebhookConfig> {
    const response = await apiFetch(`${API_BASE}/${encodeURIComponent(name)}/webhook/pause`, {
      method: 'POST',
    });
    const data = await handleResponse<GitWebhookConfigWire>(response);
    return normalizeGitWebhookConfig(data);
  },

  async resumeIndexWebhook(name: string): Promise<GitWebhookConfig> {
    const response = await apiFetch(`${API_BASE}/${encodeURIComponent(name)}/webhook/resume`, {
      method: 'POST',
    });
    const data = await handleResponse<GitWebhookConfigWire>(response);
    return normalizeGitWebhookConfig(data);
  },

  async disableIndexWebhook(name: string): Promise<void> {
    const response = await apiFetch(`${API_BASE}/${encodeURIComponent(name)}/webhook`, {
      method: 'DELETE',
    });
    if (response.status === 204) {
      return;
    }
    await handleResponse<{ status: string }>(response);
  },

  async listIndexWebhookDeliveries(
    name: string,
    limit: number = 10,
  ): Promise<GitWebhookDelivery[]> {
    const response = await apiFetch(
      `${API_BASE}/${encodeURIComponent(name)}/webhook/deliveries?limit=${limit}`,
    );
    return handleResponse<GitWebhookDelivery[]>(response);
  },

  /**
   * Download a FAISS index as a zip file
   */
  async downloadIndex(name: string): Promise<void> {
    const response = await apiFetch(`${API_BASE}/${encodeURIComponent(name)}/download`);
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new ApiError(data.detail || 'Download failed', response.status, data.detail);
    }

    // Get the filename from the Content-Disposition header
    const contentDisposition = response.headers.get('content-disposition') || '';
    const filenameMatch = contentDisposition.match(/filename=([^;]+)/);
    const filename = filenameMatch ? filenameMatch[1] : `${name}_index.zip`;

    // Get the blob and create a download link
    const blob = await response.blob();
    const url = window.URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.URL.revokeObjectURL(url);
  },

  /**
   * Download a filesystem FAISS index as a zip file
   */
  async downloadFilesystemFaissIndex(indexName: string): Promise<void> {
    const response = await apiFetch(
      `${API_BASE}/filesystem/${encodeURIComponent(indexName)}/download`,
    );
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new ApiError(data.detail || 'Download failed', response.status, data.detail);
    }

    // Get the filename from the Content-Disposition header
    const contentDisposition = response.headers.get('content-disposition') || '';
    const filenameMatch = contentDisposition.match(/filename=([^;]+)/);
    const filename = filenameMatch ? filenameMatch[1] : `filesystem_${indexName}_index.zip`;

    // Get the blob and create a download link
    const blob = await response.blob();
    const url = window.URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.URL.revokeObjectURL(url);
  },

  /**
   * Import a previously-exported FAISS index zip.
   *
   * The zip should have been produced by downloadIndex (it contains
   * index.faiss, index.pkl, and an optional metadata.json with the
   * original description, source, and config_snapshot).
   *
   * Returns the metadata for the newly restored index.
   */
  async importFaissIndex(formData: FormData): Promise<ImportFaissIndexResponse> {
    const response = await apiFetch(`${API_BASE}/import-faiss`, {
      method: 'POST',
      body: formData,
    });
    return handleResponse<ImportFaissIndexResponse>(response);
  },

  // ===========================================================================
  // Health / System Status
  // ===========================================================================

  /**
   * Get health and memory status
   * Includes real-time memory usage and index loading progress
   */
  async getHealth(): Promise<HealthResponse> {
    const response = await apiFetch('/health');
    return handleResponse<HealthResponse>(response);
  },

  // ===========================================================================
  // Settings
  // ===========================================================================

  /**
   * Get application settings with configuration warnings
   */
  async getSettings(): Promise<GetSettingsResponse> {
    const response = await apiFetch(`${API_BASE}/settings`, { cache: 'no-store' });
    return handleResponse<GetSettingsResponse>(response);
  },

  async getEmbeddingStatus(): Promise<EmbeddingStatus> {
    const response = await apiFetch(`${API_BASE}/settings/embedding-status`, { cache: 'no-store' });
    return handleResponse<EmbeddingStatus>(response);
  },

  async retryEmbeddingStatus(): Promise<EmbeddingStatus> {
    const response = await apiFetch(`${API_BASE}/settings/embedding-status/retry`, {
      method: 'POST',
    });
    return handleResponse<EmbeddingStatus>(response);
  },

  /**
   * Get public preview sandbox settings for User Space iframes.
   */
  async getUserSpacePreviewSettings(): Promise<UserSpacePreviewSettingsResponse> {
    const response = await apiFetch(`${API_BASE}/settings/userspace-preview`);
    return handleResponse<UserSpacePreviewSettingsResponse>(response);
  },

  /**
   * Update application settings
   */
  async updateSettings(settings: UpdateSettingsRequest): Promise<AppSettings> {
    const response = await apiFetch(`${API_BASE}/settings`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(settings),
    });
    // Backend returns {settings: AppSettings, embedding_warning: string | null}
    const result = await handleResponse<{
      settings: AppSettings;
      embedding_warning: string | null;
    }>(response);
    return result.settings;
  },

  async createServerBackupJob(request: CreateServerBackupJobRequest): Promise<ServerBackupJob> {
    const response = await apiFetch(`${API_BASE}/server-backups/jobs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<ServerBackupJob>(response);
  },

  async getActiveServerBackupJobs(): Promise<ServerBackupRestoreActiveJobsResponse> {
    const response = await apiFetch(`${API_BASE}/server-backups/active-jobs`, {
      cache: 'no-store',
    });
    return handleResponse<ServerBackupRestoreActiveJobsResponse>(response);
  },

  async getServerBackupJob(jobId: string): Promise<ServerBackupJob> {
    const response = await apiFetch(
      `${API_BASE}/server-backups/jobs/${encodeURIComponent(jobId)}`,
      {
        cache: 'no-store',
      },
    );
    return handleResponse<ServerBackupJob>(response);
  },

  async cancelServerBackupJob(jobId: string): Promise<void> {
    const response = await apiFetch(
      `${API_BASE}/server-backups/jobs/${encodeURIComponent(jobId)}/cancel`,
      {
        method: 'POST',
      },
    );
    await handleResponse<Record<string, never>>(response);
  },

  async downloadServerBackup(jobId: string): Promise<void> {
    startNativeDownload(`${API_BASE}/server-backups/jobs/${encodeURIComponent(jobId)}/download`);
  },

  async listServerBackupExports(): Promise<ServerBackupExportListResponse> {
    const response = await apiFetch(`${API_BASE}/server-backups/exports`, {
      cache: 'no-store',
    });
    return handleResponse<ServerBackupExportListResponse>(response);
  },

  async deleteServerBackupJob(jobId: string): Promise<{ success: true; job_id: string }> {
    const response = await apiFetch(
      `${API_BASE}/server-backups/jobs/${encodeURIComponent(jobId)}`,
      {
        method: 'DELETE',
      },
    );
    return handleResponse<{ success: true; job_id: string }>(response);
  },

  async uploadServerBackupArchive(file: File): Promise<UploadedServerBackupArchive> {
    const formData = new FormData();
    formData.append('file', file);
    const response = await apiFetch(`${API_BASE}/server-backups/uploads`, {
      method: 'POST',
      body: formData,
    });
    return handleResponse<UploadedServerBackupArchive>(response);
  },

  async createServerRestoreJob(request: CreateServerRestoreJobRequest): Promise<ServerRestoreJob> {
    const response = await apiFetch(`${API_BASE}/server-backups/restore-jobs`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<ServerRestoreJob>(response);
  },

  async getServerRestoreJob(jobId: string): Promise<ServerRestoreJob> {
    const response = await apiFetch(
      `${API_BASE}/server-backups/restore-jobs/${encodeURIComponent(jobId)}`,
      { cache: 'no-store' },
    );
    return handleResponse<ServerRestoreJob>(response);
  },

  async recoverServerDeploymentEnvironment(
    jobId: string,
  ): Promise<ServerDeploymentEnvironmentRecovery> {
    const response = await apiFetch(
      `${API_BASE}/server-backups/restore-jobs/${encodeURIComponent(jobId)}/deployment-environment`,
      {
        method: 'POST',
        cache: 'no-store',
      },
    );
    return handleResponse<ServerDeploymentEnvironmentRecovery>(response);
  },

  async commitServerRestoreJob(
    jobId: string,
    request: CommitServerRestoreJobRequest,
  ): Promise<ServerRestoreJob> {
    const response = await apiFetch(
      `${API_BASE}/server-backups/restore-jobs/${encodeURIComponent(jobId)}/commit`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<ServerRestoreJob>(response);
  },

  /**
   * Test Ollama server connection and get available models
   */
  async testOllamaConnection(request: OllamaTestRequest): Promise<OllamaTestResponse> {
    const response = await apiFetch(`${API_BASE}/ollama/test`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<OllamaTestResponse>(response);
  },

  /**
   * Get vision-capable models from an Ollama server
   */
  async getOllamaVisionModels(
    request: OllamaVisionModelsRequest,
  ): Promise<OllamaVisionModelsResponse> {
    const response = await apiFetch(`${API_BASE}/ollama/vision-models`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<OllamaVisionModelsResponse>(response);
  },

  /**
   * Get vision-capable OCR models from a provider
   */
  async getVisionModels(request: VisionModelsRequest): Promise<VisionModelsResponse> {
    const response = await apiFetch(`${API_BASE}/vision-models`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<VisionModelsResponse>(response);
  },

  /**
   * Fetch available models from an LLM provider
   */
  async fetchLLMModels(request: LLMModelsRequest): Promise<LLMModelsResponse> {
    const response = await apiFetch(`${API_BASE}/llm/models`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<LLMModelsResponse>(response);
  },

  /** List optional models.dev catalog references for compatible endpoints. */
  async listModelCatalogProviders(): Promise<ModelCatalogProvider[]> {
    const response = await apiFetch(`${API_BASE}/llm/model-catalog-providers`);
    return handleResponse<ModelCatalogProvider[]>(response);
  },

  /**
   * Start GitHub Copilot OAuth device authorization flow.
   */
  async startCopilotDeviceFlow(
    request: CopilotDeviceStartRequest,
  ): Promise<CopilotDeviceStartResponse> {
    const response = await apiFetch(`${API_BASE}/github-copilot/device/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<CopilotDeviceStartResponse>(response);
  },

  /**
   * Poll GitHub Copilot OAuth device authorization status.
   */
  async pollCopilotDeviceFlow(
    request: CopilotDevicePollRequest,
  ): Promise<CopilotDevicePollResponse> {
    const response = await apiFetch(`${API_BASE}/github-copilot/device/poll`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<CopilotDevicePollResponse>(response);
  },

  /**
   * Get current GitHub Copilot auth status.
   */
  async getCopilotAuthStatus(): Promise<CopilotAuthStatusResponse> {
    const response = await apiFetch(`${API_BASE}/github-copilot/auth/status`);
    return handleResponse<CopilotAuthStatusResponse>(response);
  },

  /**
   * Clear stored GitHub Copilot auth credentials.
   */
  async clearCopilotAuth(): Promise<{ success: boolean; message: string }> {
    const response = await apiFetch(`${API_BASE}/github-copilot/auth/clear`, {
      method: 'POST',
    });
    return handleResponse<{ success: boolean; message: string }>(response);
  },

  /**
   * Start OpenAI Codex OAuth device authorization flow.
   */
  async startOpenAICodexDeviceFlow(
    request: OpenAICodexDeviceStartRequest = {},
  ): Promise<OpenAICodexDeviceStartResponse> {
    const response = await apiFetch(`${API_BASE}/openai-codex/device/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<OpenAICodexDeviceStartResponse>(response);
  },

  /**
   * Poll OpenAI Codex OAuth device authorization status.
   */
  async pollOpenAICodexDeviceFlow(
    request: OpenAICodexDevicePollRequest,
  ): Promise<OpenAICodexDevicePollResponse> {
    const response = await apiFetch(`${API_BASE}/openai-codex/device/poll`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<OpenAICodexDevicePollResponse>(response);
  },

  /**
   * Get current OpenAI Codex auth status.
   */
  async getOpenAICodexAuthStatus(): Promise<OpenAICodexAuthStatusResponse> {
    const response = await apiFetch(`${API_BASE}/openai-codex/auth/status`);
    return handleResponse<OpenAICodexAuthStatusResponse>(response);
  },

  /**
   * Clear stored OpenAI Codex auth credentials.
   */
  async clearOpenAICodexAuth(): Promise<{ success: boolean; message: string }> {
    const response = await apiFetch(`${API_BASE}/openai-codex/auth/clear`, {
      method: 'POST',
    });
    return handleResponse<{ success: boolean; message: string }>(response);
  },

  async getClaudeCodeAuthStatus(): Promise<ClaudeCodeAuthStatusResponse> {
    const response = await apiFetch(`${API_BASE}/claude-code/auth/status`);
    return handleResponse<ClaudeCodeAuthStatusResponse>(response);
  },

  async startClaudeCodeAuth(): Promise<ClaudeCodeAuthStartResponse> {
    const response = await apiFetch(`${API_BASE}/claude-code/auth/start`, {
      method: 'POST',
    });
    return handleResponse<ClaudeCodeAuthStartResponse>(response);
  },

  async completeClaudeCodeAuth(request: {
    request_id: string;
    code: string;
  }): Promise<ClaudeCodeAuthCompleteResponse> {
    const response = await apiFetch(`${API_BASE}/claude-code/auth/complete`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<ClaudeCodeAuthCompleteResponse>(response);
  },

  async cancelClaudeCodeAuth(request: {
    request_id: string;
  }): Promise<ClaudeCodeAuthCompleteResponse> {
    const response = await apiFetch(`${API_BASE}/claude-code/auth/cancel`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<ClaudeCodeAuthCompleteResponse>(response);
  },

  async loadLmstudioModel(request: LmStudioModelLoadRequest): Promise<LmStudioModelActionResponse> {
    const response = await apiFetch(`${API_BASE}/lmstudio/models/load`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<LmStudioModelActionResponse>(response);
  },

  async unloadLmstudioModel(
    request: LmStudioModelUnloadRequest,
  ): Promise<LmStudioModelActionResponse> {
    const response = await apiFetch(`${API_BASE}/lmstudio/models/unload`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<LmStudioModelActionResponse>(response);
  },

  /**
   * Fetch available embedding models from a provider (OpenAI only)
   */
  async fetchEmbeddingModels(request: EmbeddingModelsRequest): Promise<EmbeddingModelsResponse> {
    const response = await apiFetch(`${API_BASE}/embedding/models`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<EmbeddingModelsResponse>(response);
  },

  // =========================================================================
  // Tool Configuration API
  // =========================================================================

  /**
   * List all tool configurations
   */
  async listToolConfigs(enabledOnly: boolean = false): Promise<ToolConfig[]> {
    const params = enabledOnly ? '?enabled_only=true' : '';
    const response = await apiFetch(`${API_BASE}/tools${params}`);
    return handleResponse<ToolConfig[]>(response);
  },

  /**
   * Create a new tool configuration
   */
  async createToolConfig(config: CreateToolConfigRequest): Promise<ToolConfig> {
    const response = await apiFetch(`${API_BASE}/tools`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    });
    return handleResponse<ToolConfig>(response);
  },

  async createRemotePairing(
    toolType: 'ssh_shell' | 'windows_shell' | 'solidworks',
    toolId?: string,
  ): Promise<RemotePairingCreatedResponse> {
    const response = await apiFetch(`${API_BASE}/remote/pairings`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ tool_type: toolType, ...(toolId ? { tool_id: toolId } : {}) }),
    });
    return handleResponse<RemotePairingCreatedResponse>(response);
  },

  async getRemotePairing(pairingId: string): Promise<RemotePairingResponse> {
    const response = await apiFetch(`${API_BASE}/remote/pairings/${encodeURIComponent(pairingId)}`);
    return handleResponse<RemotePairingResponse>(response);
  },

  async regenerateRemotePairing(pairingId: string): Promise<RemotePairingCreatedResponse> {
    const response = await apiFetch(
      `${API_BASE}/remote/pairings/${encodeURIComponent(pairingId)}/regenerate`,
      { method: 'POST' },
    );
    return handleResponse<RemotePairingCreatedResponse>(response);
  },

  async completeRemotePairingOffline(
    pairingId: string,
    blob: string,
  ): Promise<RemotePairingResponse> {
    const response = await apiFetch(
      `${API_BASE}/remote/pairings/${encodeURIComponent(pairingId)}/complete-offline`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ blob }),
      },
    );
    return handleResponse<RemotePairingResponse>(response);
  },

  /**
   * Get a specific tool configuration
   */
  async getToolConfig(toolId: string): Promise<ToolConfig> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}`);
    return handleResponse<ToolConfig>(response);
  },

  /**
   * Update a tool configuration
   */
  async updateToolConfig(toolId: string, updates: UpdateToolConfigRequest): Promise<ToolConfig> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(updates),
    });
    return handleResponse<ToolConfig>(response);
  },

  async getToolAccessPolicy(toolId: string): Promise<ToolAccessPolicy> {
    const response = await apiFetch(`${API_BASE}/tools/${encodeURIComponent(toolId)}/access`);
    return handleResponse<ToolAccessPolicy>(response);
  },

  async updateToolAccessPolicy(
    toolId: string,
    policy: ToolAccessPolicy,
  ): Promise<ToolAccessPolicy> {
    const response = await apiFetch(`${API_BASE}/tools/${encodeURIComponent(toolId)}/access`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        default_chat_access: policy.default_chat_access,
        default_workspace_access: policy.default_workspace_access,
        default_mcp_access: policy.default_mcp_access ?? 'deny',
        users: stripEmptyAccessEntries(policy.users).map(toAccessEntryPayload),
        groups: stripEmptyAccessEntries(policy.groups).map(toAccessEntryPayload),
      }),
    });
    return handleResponse<ToolAccessPolicy>(response);
  },

  async previewToolAccessPolicy(
    toolId: string,
    request: AccessPolicyPreviewRequest,
  ): Promise<AccessPolicyPreviewResponse> {
    const response = await apiFetch(
      `${API_BASE}/tools/${encodeURIComponent(toolId)}/access/preview`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<AccessPolicyPreviewResponse>(response);
  },

  async getIndexAccessPolicy(indexName: string): Promise<ToolAccessPolicy> {
    const response = await apiFetch(`${API_BASE}/${encodeURIComponent(indexName)}/access`);
    const indexPolicy = await handleResponse<IndexAccessPolicy>(response);
    return indexPolicyToToolAccessPolicy(indexPolicy);
  },

  async updateIndexAccessPolicy(
    indexName: string,
    policy: ToolAccessPolicy,
  ): Promise<ToolAccessPolicy> {
    const response = await apiFetch(`${API_BASE}/${encodeURIComponent(indexName)}/access`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(toolAccessPolicyToIndexUpdate(policy)),
    });
    const indexPolicy = await handleResponse<IndexAccessPolicy>(response);
    return indexPolicyToToolAccessPolicy(indexPolicy);
  },

  async previewIndexAccessPolicy(
    indexName: string,
    request: AccessPolicyPreviewRequest,
  ): Promise<AccessPolicyPreviewResponse> {
    const response = await apiFetch(`${API_BASE}/${encodeURIComponent(indexName)}/access/preview`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...request, policy: clampIndexPreviewDraft(request.policy) }),
    });
    return handleResponse<AccessPolicyPreviewResponse>(response);
  },

  /**
   * Delete a tool configuration
   */
  async deleteToolConfig(
    toolId: string,
    options: DeleteToolConfigOptions = {},
  ): Promise<DeleteToolConfigResponse> {
    const query = new URLSearchParams();
    if (options.sshCleanup) query.set('ssh_cleanup', options.sshCleanup);
    if (options.confirmMachineWide !== undefined) {
      query.set('confirm_machine_wide', String(options.confirmMachineWide));
    }
    const queryString = query.toString();
    const suffix = queryString ? `?${queryString}` : '';
    const response = await apiFetch(`${API_BASE}/tools/${encodeURIComponent(toolId)}${suffix}`, {
      method: 'DELETE',
    });
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new ApiError(data.detail || 'Delete failed', response.status, data.detail);
    }
    return response.json().catch(() => ({}));
  },

  /**
   * Toggle a tool's enabled status
   */
  async toggleToolConfig(toolId: string, enabled: boolean): Promise<{ enabled: boolean }> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}/toggle?enabled=${enabled}`, {
      method: 'POST',
    });
    return handleResponse<{ enabled: boolean }>(response);
  },

  /**
   * Reorder tools by submitting their IDs in the desired display order
   */
  async reorderTools(request: ReorderToolsRequest): Promise<void> {
    const response = await apiFetch(`${API_BASE}/tools/reorder`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    await handleResponse<{ message: string }>(response);
  },

  /**
   * Export a tool configuration as a password-encrypted file.
   */
  async exportToolConfig(toolId: string, password: string): Promise<void> {
    const response = await apiFetch(`${API_BASE}/tools/${encodeURIComponent(toolId)}/export`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ password } satisfies ExportToolConfigRequest),
    });
    await downloadBlobResponse(response, 'tool-config.json', 'Export failed');
  },

  /**
   * Import a tool configuration from a password-encrypted export file.
   */
  async importToolConfig(request: ImportToolConfigRequest): Promise<ToolConfig> {
    const response = await apiFetch(`${API_BASE}/tools/import`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<ToolConfig>(response);
  },

  /**
   * Clear undecryptable credential fields for a tool after an encryption key mismatch.
   * Returns the updated tool configuration so the fields can be re-entered.
   */
  async clearToolUndecryptableCredentials(toolId: string): Promise<ToolConfig> {
    const response = await apiFetch(
      `${API_BASE}/tools/${encodeURIComponent(toolId)}/clear-undecryptable-credentials`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
      },
    );
    return handleResponse<ToolConfig>(response);
  },

  async listInstructionSkills(owner: InstructionSkillOwner): Promise<InstructionSkill[]> {
    const response = await apiFetch(instructionSkillsPath(owner));
    return handleResponse<InstructionSkill[]>(response);
  },

  async listBuiltinInstructionSkills(toolId: string): Promise<BuiltinInstructionSkill[]> {
    const response = await apiFetch(
      `${API_BASE}/tools/${encodeURIComponent(toolId)}/skills/builtin`,
    );
    return handleResponse<BuiltinInstructionSkill[]>(response);
  },

  async createInstructionSkill(
    owner: InstructionSkillOwner,
    request: CreateInstructionSkillRequest,
  ): Promise<InstructionSkill> {
    const response = await apiFetch(instructionSkillsPath(owner), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<InstructionSkill>(response);
  },

  async updateInstructionSkill(
    owner: InstructionSkillOwner,
    skillId: string,
    updates: UpdateInstructionSkillRequest,
  ): Promise<InstructionSkill> {
    const response = await apiFetch(
      `${instructionSkillsPath(owner)}/${encodeURIComponent(skillId)}`,
      {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(updates),
      },
    );
    return handleResponse<InstructionSkill>(response);
  },

  async deleteInstructionSkill(owner: InstructionSkillOwner, skillId: string): Promise<void> {
    const response = await apiFetch(
      `${instructionSkillsPath(owner)}/${encodeURIComponent(skillId)}`,
      { method: 'DELETE' },
    );
    await handleResponse<{ message: string }>(response);
  },

  async reorderInstructionSkills(
    owner: InstructionSkillOwner,
    skillIds: string[],
  ): Promise<InstructionSkill[]> {
    const response = await apiFetch(`${instructionSkillsPath(owner)}/order`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ skill_ids: skillIds }),
    });
    return handleResponse<InstructionSkill[]>(response);
  },

  async copyToolInstructionSkills(
    targetToolId: string,
    sourceToolId: string,
  ): Promise<InstructionSkill[]> {
    const response = await apiFetch(
      `${API_BASE}/tools/${encodeURIComponent(targetToolId)}/skills/copy`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ source_tool_id: sourceToolId }),
      },
    );
    return handleResponse<InstructionSkill[]>(response);
  },

  async getInstructionSkillSummary(): Promise<InstructionSkillSummary> {
    const response = await apiFetch(`${API_BASE}/skills/summary`);
    return handleResponse<InstructionSkillSummary>(response);
  },

  /** Pending proposals for a tool; the server omits published and rejected ones. */
  async listInstructionSkillProposals(toolId: string): Promise<InstructionSkillProposal[]> {
    const response = await apiFetch(
      `${API_BASE}/tools/${encodeURIComponent(toolId)}/skill-proposals`,
    );
    return handleResponse<InstructionSkillProposal[]>(response);
  },

  async publishInstructionSkillProposal(
    toolId: string,
    proposalId: string,
    overrides: PublishInstructionSkillProposalRequest = {},
  ): Promise<PublishedInstructionSkillProposal> {
    const response = await apiFetch(
      `${API_BASE}/tools/${encodeURIComponent(toolId)}/skill-proposals/${encodeURIComponent(proposalId)}/publish`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(overrides),
      },
    );
    return handleResponse<PublishedInstructionSkillProposal>(response);
  },

  async rejectInstructionSkillProposal(
    toolId: string,
    proposalId: string,
  ): Promise<InstructionSkillProposal> {
    const response = await apiFetch(
      `${API_BASE}/tools/${encodeURIComponent(toolId)}/skill-proposals/${encodeURIComponent(proposalId)}/reject`,
      { method: 'POST' },
    );
    return handleResponse<InstructionSkillProposal>(response);
  },

  /**
   * Test a tool connection (without saving)
   */
  async testToolConnection(request: ToolTestRequest): Promise<ToolTestResponse> {
    const response = await apiFetch(`${API_BASE}/tools/test`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<ToolTestResponse>(response);
  },

  // =========================================================================
  // Tool Group API
  // =========================================================================

  async listToolGroups(): Promise<ToolGroup[]> {
    const response = await apiFetch(`${API_BASE}/tool-groups`);
    return handleResponse<ToolGroup[]>(response);
  },

  async createToolGroup(request: CreateToolGroupRequest): Promise<ToolGroup> {
    const response = await apiFetch(`${API_BASE}/tool-groups`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<ToolGroup>(response);
  },

  async reorderToolGroups(request: ReorderToolGroupsRequest): Promise<void> {
    const response = await apiFetch(`${API_BASE}/tool-groups/reorder`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    await handleResponse<{ message: string }>(response);
  },

  async updateToolGroup(groupId: string, request: UpdateToolGroupRequest): Promise<ToolGroup> {
    const response = await apiFetch(`${API_BASE}/tool-groups/${groupId}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<ToolGroup>(response);
  },

  async deleteToolGroup(groupId: string): Promise<void> {
    const response = await apiFetch(`${API_BASE}/tool-groups/${groupId}`, {
      method: 'DELETE',
    });
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new ApiError(data.detail || 'Delete failed', response.status, data.detail);
    }
  },

  /**
   * Discover available databases on a PostgreSQL server
   */
  async discoverPostgresDatabases(
    request: PostgresDiscoverRequest,
  ): Promise<PostgresDiscoverResponse> {
    const response = await apiFetch(`${API_BASE}/tools/postgres/discover`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<PostgresDiscoverResponse>(response);
  },

  /**
   * Discover available databases on an MSSQL server
   */
  async discoverMssqlDatabases(request: MssqlDiscoverRequest): Promise<MssqlDiscoverResponse> {
    const response = await apiFetch(`${API_BASE}/tools/mssql/discover`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<MssqlDiscoverResponse>(response);
  },

  /**
   * Discover available databases on a MySQL/MariaDB server
   */
  async discoverMysqlDatabases(request: MysqlDiscoverRequest): Promise<MysqlDiscoverResponse> {
    const response = await apiFetch(`${API_BASE}/tools/mysql/discover`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<MysqlDiscoverResponse>(response);
  },

  /**
   * Discover available buckets on an InfluxDB server
   */
  async discoverInfluxdbBuckets(
    request: InfluxdbDiscoverRequest,
  ): Promise<InfluxdbDiscoverResponse> {
    const response = await apiFetch(`${API_BASE}/tools/influxdb/discover`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<InfluxdbDiscoverResponse>(response);
  },

  /**
   * Discover PDM schema metadata (file extensions and variable names)
   */
  async discoverPdmSchema(request: PdmDiscoverRequest): Promise<PdmDiscoverResponse> {
    const response = await apiFetch(`${API_BASE}/tools/pdm/discover`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<PdmDiscoverResponse>(response);
  },

  /**
   * Test a saved tool's connection
   */
  async testSavedToolConnection(toolId: string): Promise<ToolTestResponse> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}/test`, {
      method: 'POST',
    });
    return handleResponse<ToolTestResponse>(response);
  },

  /**
   * Get cached heartbeat status for all enabled tools.
   * Pass refresh=true only for explicit admin-triggered checks.
   */
  async getToolHeartbeats(refresh = false): Promise<HeartbeatResponse> {
    const response = await apiFetch(`${API_BASE}/tools/heartbeat${refresh ? '?refresh=true' : ''}`);
    return handleResponse<HeartbeatResponse>(response);
  },

  subscribeToolHealthEvents(): EventSource {
    return new EventSource(`${API_BASE}/tools/health/events`, { withCredentials: true });
  },

  /**
   * Generate a new SSH keypair
   */
  async generateSSHKeypair(comment?: string, passphrase?: string): Promise<SSHKeyPairResponse> {
    const response = await apiFetch(`${API_BASE}/tools/ssh/generate-keypair`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ...(comment ? { comment } : {}),
        ...(passphrase ? { passphrase } : {}),
      }),
    });
    return handleResponse<SSHKeyPairResponse>(response);
  },

  // =========================================================================
  // MCP Routes API
  // =========================================================================

  /**
   * List all MCP route configurations
   */
  async listMcpRoutes(): Promise<McpRouteListResponse> {
    const response = await apiFetch('/mcp-routes');
    return handleResponse<McpRouteListResponse>(response);
  },

  /**
   * Get a specific MCP route configuration
   */
  async getMcpRoute(routeId: string): Promise<McpRouteConfig> {
    const response = await apiFetch(`/mcp-routes/${routeId}`);
    return handleResponse<McpRouteConfig>(response);
  },

  /**
   * Create a new MCP route configuration
   */
  async createMcpRoute(config: CreateMcpRouteRequest): Promise<McpRouteConfig> {
    const response = await apiFetch('/mcp-routes', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    });
    return handleResponse<McpRouteConfig>(response);
  },

  /**
   * Update an MCP route configuration
   */
  async updateMcpRoute(routeId: string, updates: UpdateMcpRouteRequest): Promise<McpRouteConfig> {
    const response = await apiFetch(`/mcp-routes/${routeId}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(updates),
    });
    return handleResponse<McpRouteConfig>(response);
  },

  /**
   * Delete an MCP route configuration
   */
  async deleteMcpRoute(routeId: string): Promise<void> {
    const response = await apiFetch(`/mcp-routes/${routeId}`, {
      method: 'DELETE',
    });
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new ApiError(data.detail || 'Delete failed', response.status, data.detail);
    }
  },

  /**
   * Toggle an MCP route's enabled status
   */
  async toggleMcpRoute(routeId: string, enabled: boolean): Promise<McpRouteConfig> {
    const response = await apiFetch(`/mcp-routes/${routeId}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled }),
    });
    return handleResponse<McpRouteConfig>(response);
  },

  // =========================================================================
  // MCP Default Route Filters API (LDAP group-based tool filtering)
  // =========================================================================

  /**
   * List all default route filters
   */
  async listMcpDefaultFilters(): Promise<import('@/types').McpDefaultRouteFilterListResponse> {
    const response = await apiFetch('/mcp-routes/default-filters');
    return handleResponse<import('@/types').McpDefaultRouteFilterListResponse>(response);
  },

  /**
   * Get a specific default route filter
   */
  async getMcpDefaultFilter(filterId: string): Promise<import('@/types').McpDefaultRouteFilter> {
    const response = await apiFetch(`/mcp-routes/default-filters/${filterId}`);
    return handleResponse<import('@/types').McpDefaultRouteFilter>(response);
  },

  /**
   * Create a new default route filter
   */
  async createMcpDefaultFilter(
    config: import('@/types').CreateMcpDefaultRouteFilterRequest,
  ): Promise<import('@/types').McpDefaultRouteFilter> {
    const response = await apiFetch('/mcp-routes/default-filters', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    });
    return handleResponse<import('@/types').McpDefaultRouteFilter>(response);
  },

  /**
   * Update a default route filter
   */
  async updateMcpDefaultFilter(
    filterId: string,
    updates: import('@/types').UpdateMcpDefaultRouteFilterRequest,
  ): Promise<import('@/types').McpDefaultRouteFilter> {
    const response = await apiFetch(`/mcp-routes/default-filters/${filterId}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(updates),
    });
    return handleResponse<import('@/types').McpDefaultRouteFilter>(response);
  },

  /**
   * Delete a default route filter
   */
  async deleteMcpDefaultFilter(filterId: string): Promise<void> {
    const response = await apiFetch(`/mcp-routes/default-filters/${filterId}`, {
      method: 'DELETE',
    });
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new ApiError(data.detail || 'Delete failed', response.status, data.detail);
    }
  },

  /**
   * Toggle a default route filter's enabled status
   */
  async toggleMcpDefaultFilter(filterId: string, enabled: boolean): Promise<void> {
    const response = await apiFetch(
      `/mcp-routes/default-filters/${filterId}/toggle?enabled=${enabled}`,
      {
        method: 'POST',
      },
    );
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new ApiError(data.detail || 'Toggle failed', response.status, data.detail);
    }
  },

  // =========================================================================
  // Filesystem Indexer API
  // =========================================================================

  /**
   * Get filesystem indexing jobs for a tool
   */
  async getFilesystemJobs(toolId: string): Promise<import('@/types').FilesystemIndexJob[]> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}/filesystem/jobs`);
    return handleResponse<import('@/types').FilesystemIndexJob[]>(response);
  },

  /**
   * Get filesystem index stats for a tool
   */
  async getFilesystemStats(toolId: string): Promise<import('@/types').FilesystemIndexStats> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}/filesystem/stats`);
    return handleResponse<import('@/types').FilesystemIndexStats>(response);
  },

  /**
   * Start filesystem analysis for a tool (returns job for polling)
   */
  async startFilesystemAnalysis(toolId: string): Promise<import('@/types').FilesystemAnalysisJob> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}/filesystem/analyze`, {
      method: 'POST',
    });
    return handleResponse<import('@/types').FilesystemAnalysisJob>(response);
  },

  /**
   * Get filesystem analysis job status and results
   */
  async getFilesystemAnalysisJob(
    toolId: string,
    jobId: string,
  ): Promise<import('@/types').FilesystemAnalysisJob> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}/filesystem/analyze/${jobId}`);
    return handleResponse<import('@/types').FilesystemAnalysisJob>(response);
  },

  /**
   * Trigger filesystem indexing for a tool
   */
  async triggerFilesystemIndex(
    toolId: string,
    fullReindex?: boolean,
    mode?: SearchMode,
  ): Promise<import('@/types').FilesystemIndexJob> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}/filesystem/index`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: toolIndexBody(fullReindex, mode),
    });
    return handleResponse<import('@/types').FilesystemIndexJob>(response);
  },

  /**
   * Cancel an active filesystem indexing job
   */
  async cancelFilesystemJob(
    toolId: string,
    jobId: string,
  ): Promise<{ success: boolean; message: string }> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}/filesystem/jobs/${jobId}/cancel`, {
      method: 'POST',
    });
    return handleResponse<{ success: boolean; message: string }>(response);
  },

  /**
   * Retry a failed or cancelled filesystem indexing job
   */
  async retryFilesystemJob(
    toolId: string,
    jobId: string,
  ): Promise<import('@/types').FilesystemIndexJob> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}/filesystem/jobs/${jobId}/retry`, {
      method: 'POST',
    });
    return handleResponse<import('@/types').FilesystemIndexJob>(response);
  },

  /**
   * Delete filesystem index for a tool
   */
  async deleteFilesystemIndex(
    toolId: string,
  ): Promise<{ success: boolean; deleted_count: number }> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}/filesystem/index`, {
      method: 'DELETE',
    });
    return handleResponse<{ success: boolean; deleted_count: number }>(response);
  },

  /**
   * Discover current volume mounts in the container
   *
   * @param context - 'indexing' (default) inspects the ragtime container for
   *   filesystem indexer source paths. 'userspace_mount' inspects the runtime
   *   container for paths bind-mounted into User Space sandboxes.
   */
  async discoverMounts(
    context?: 'indexing' | 'userspace_mount',
  ): Promise<import('@/types').MountDiscoveryResponse> {
    const query = context ? `?context=${encodeURIComponent(context)}` : '';
    const response = await apiFetch(`${API_BASE}/filesystem/mounts${query}`);
    return handleResponse<import('@/types').MountDiscoveryResponse>(response);
  },

  /**
   * Check container capabilities for mounting filesystems (SMB/NFS)
   * Returns whether the container has sufficient privileges for mount operations.
   */
  async checkContainerCapabilities(): Promise<import('@/types').ContainerCapabilitiesResponse> {
    const response = await apiFetch(`${API_BASE}/filesystem/capabilities`);
    return handleResponse<import('@/types').ContainerCapabilitiesResponse>(response);
  },

  /**
   * Browse a directory in the container filesystem
   */
  async browseFilesystem(path: string): Promise<import('@/types').BrowseResponse> {
    const response = await apiFetch(
      `${API_BASE}/filesystem/browse?path=${encodeURIComponent(path)}`,
    );
    return handleResponse<import('@/types').BrowseResponse>(response);
  },

  /**
   * Browse a remote SSH filesystem
   */
  async browseSSHFilesystem(
    config: import('@/types').SSHShellConnectionConfig,
    path: string,
  ): Promise<import('@/types').BrowseResponse> {
    const response = await apiFetch(`${API_BASE}/filesystem/ssh/browse`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        host: config.host,
        user: config.user,
        port: config.port,
        password: config.password,
        key_path: config.key_path,
        key_content: config.key_content,
        key_passphrase: config.key_passphrase,
        pairing_id: config.pairing_id,
        shell: config.shell,
        path,
      }),
    });
    return handleResponse<import('@/types').BrowseResponse>(response);
  },

  /**
   * Discover NFS exports from a server
   */
  async discoverNfsExports(host: string): Promise<import('@/types').NFSDiscoveryResponse> {
    const response = await apiFetch(
      `${API_BASE}/filesystem/nfs/discover?host=${encodeURIComponent(host)}`,
    );
    return handleResponse<import('@/types').NFSDiscoveryResponse>(response);
  },

  /**
   * Browse an NFS export
   */
  async browseNfsExport(
    host: string,
    exportPath: string,
    path: string = '',
  ): Promise<import('@/types').BrowseResponse> {
    const params = new URLSearchParams({ host, export_path: exportPath });
    if (path) params.set('path', path);
    const response = await apiFetch(`${API_BASE}/filesystem/nfs/browse?${params}`);
    return handleResponse<import('@/types').BrowseResponse>(response);
  },

  /**
   * Discover SMB shares from a server
   */
  async discoverSmbShares(
    host: string,
    user?: string,
    password?: string,
    domain?: string,
  ): Promise<import('@/types').SMBDiscoveryResponse> {
    const params = new URLSearchParams({ host });
    if (user) params.set('user', user);
    if (password) params.set('password', password);
    if (domain) params.set('domain', domain);
    const response = await apiFetch(`${API_BASE}/filesystem/smb/discover?${params}`);
    return handleResponse<import('@/types').SMBDiscoveryResponse>(response);
  },

  /**
   * Browse an SMB share
   */
  async browseSmbShare(
    host: string,
    share: string,
    path: string = '',
    user?: string,
    password?: string,
    domain?: string,
  ): Promise<import('@/types').BrowseResponse> {
    const params = new URLSearchParams({ host, share });
    if (path) params.set('path', path);
    if (user) params.set('user', user);
    if (password) params.set('password', password);
    if (domain) params.set('domain', domain);
    const response = await apiFetch(`${API_BASE}/filesystem/smb/browse?${params}`);
    return handleResponse<import('@/types').BrowseResponse>(response);
  },

  /**
   * Discover Docker networks and containers
   */
  async discoverDocker(sshConfig?: Partial<DockerSSHConfig>): Promise<DockerDiscoveryResponse> {
    if (sshConfig?.docker_ssh_host) {
      const response = await apiFetch(`${API_BASE}/docker/discover`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(sshConfig),
      });
      return handleResponse<DockerDiscoveryResponse>(response);
    }
    const response = await apiFetch(`${API_BASE}/docker/discover`);
    return handleResponse<DockerDiscoveryResponse>(response);
  },

  /**
   * Connect ragtime container to a Docker network
   */
  async connectToNetwork(networkName: string): Promise<{ success: boolean; message: string }> {
    const response = await apiFetch(
      `${API_BASE}/docker/connect-network?network_name=${encodeURIComponent(networkName)}`,
      {
        method: 'POST',
      },
    );
    return handleResponse<{ success: boolean; message: string }>(response);
  },

  /**
   * Disconnect ragtime container from a Docker network
   */
  async disconnectFromNetwork(networkName: string): Promise<{ success: boolean; message: string }> {
    const response = await apiFetch(
      `${API_BASE}/docker/disconnect-network?network_name=${encodeURIComponent(networkName)}`,
      {
        method: 'POST',
      },
    );
    return handleResponse<{ success: boolean; message: string }>(response);
  },

  // =========================================================================
  // Schema Indexer API (SQL Database Schema Indexing)
  // =========================================================================

  /**
   * Trigger schema indexing for a SQL database tool
   */
  async triggerSchemaIndex(
    toolId: string,
    fullReindex?: boolean,
    mode?: SearchMode,
  ): Promise<import('@/types').SchemaIndexJob> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}/schema/index`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: toolIndexBody(fullReindex, mode),
    });
    return handleResponse<import('@/types').SchemaIndexJob>(response);
  },

  /**
   * Get schema index status for a tool
   */
  async getSchemaIndexStatus(toolId: string): Promise<import('@/types').SchemaIndexStatusResponse> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}/schema/status`);
    return handleResponse<import('@/types').SchemaIndexStatusResponse>(response);
  },

  /**
   * Get a specific schema index job
   */
  async getSchemaIndexJob(
    toolId: string,
    jobId: string,
  ): Promise<import('@/types').SchemaIndexJob> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}/schema/job/${jobId}`);
    return handleResponse<import('@/types').SchemaIndexJob>(response);
  },

  /**
   * Cancel an active schema indexing job
   */
  async cancelSchemaIndexJob(
    toolId: string,
    jobId: string,
  ): Promise<{ success: boolean; message: string }> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}/schema/job/${jobId}/cancel`, {
      method: 'POST',
    });
    return handleResponse<{ success: boolean; message: string }>(response);
  },

  /**
   * Delete schema index for a tool
   */
  async deleteSchemaIndex(toolId: string): Promise<{ success: boolean; deleted_count: number }> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}/schema/index`, {
      method: 'DELETE',
    });
    return handleResponse<{ success: boolean; deleted_count: number }>(response);
  },

  /**
   * Get schema index stats for a tool
   */
  async getSchemaIndexStats(toolId: string): Promise<import('@/types').SchemaIndexStats> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}/schema/stats`);
    return handleResponse<import('@/types').SchemaIndexStats>(response);
  },

  /**
   * List all schema indexing jobs across all tools
   */
  async listSchemaJobs(limit?: number): Promise<import('@/types').SchemaIndexJob[]> {
    const params = limit ? `?limit=${limit}` : '';
    const response = await apiFetch(`${API_BASE}/schema/jobs${params}`);
    return handleResponse<import('@/types').SchemaIndexJob[]>(response);
  },

  /**
   * Retry a failed/cancelled schema indexing job
   */
  async retrySchemaJob(toolId: string, jobId: string): Promise<import('@/types').SchemaIndexJob> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}/schema/job/${jobId}/retry`, {
      method: 'POST',
    });
    return handleResponse<import('@/types').SchemaIndexJob>(response);
  },

  // =========================================================================
  // SolidWorks PDM Indexer API (PDM Database Document Indexing)
  // =========================================================================

  /**
   * Trigger PDM document indexing for a SolidWorks PDM tool
   */
  async triggerPdmIndex(
    toolId: string,
    fullReindex?: boolean,
    mode?: SearchMode,
  ): Promise<import('@/types').PdmIndexJob> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}/pdm/index`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: toolIndexBody(fullReindex, mode),
    });
    return handleResponse<import('@/types').PdmIndexJob>(response);
  },

  /**
   * Get PDM index status for a tool: the latest job (`/pdm/status`, null before the first index)
   * combined with the index counts (`/pdm/stats`).
   */
  async getPdmIndexStatus(toolId: string): Promise<import('@/types').PdmIndexStatusResponse> {
    const [job, stats] = await Promise.all([
      apiFetch(`${API_BASE}/tools/${toolId}/pdm/status`).then((response) =>
        handleResponse<import('@/types').PdmIndexJob | null>(response),
      ),
      this.getPdmIndexStats(toolId),
    ]);
    return {
      last_indexed: stats.last_indexed_at,
      document_count: stats.document_count,
      embedding_count: stats.embedding_count,
      current_job: job,
    };
  },

  /**
   * Get a specific PDM index job
   */
  async getPdmIndexJob(toolId: string, jobId: string): Promise<import('@/types').PdmIndexJob> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}/pdm/job/${jobId}`);
    return handleResponse<import('@/types').PdmIndexJob>(response);
  },

  /**
   * Cancel an active PDM indexing job
   */
  async cancelPdmIndexJob(
    toolId: string,
    jobId: string,
  ): Promise<{ success: boolean; message: string }> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}/pdm/job/${jobId}/cancel`, {
      method: 'POST',
    });
    return handleResponse<{ success: boolean; message: string }>(response);
  },

  /**
   * Delete PDM index for a tool
   */
  async deletePdmIndex(toolId: string): Promise<{ success: boolean; deleted_count: number }> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}/pdm/index`, {
      method: 'DELETE',
    });
    return handleResponse<{ success: boolean; deleted_count: number }>(response);
  },

  /**
   * Get PDM index stats for a tool
   */
  async getPdmIndexStats(toolId: string): Promise<import('@/types').PdmIndexStats> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}/pdm/stats`);
    return handleResponse<import('@/types').PdmIndexStats>(response);
  },

  async getPdmWebhook(toolId: string): Promise<import('@/types').PdmWebhookConfig> {
    const response = await apiFetch(`${API_BASE}/tools/${encodeURIComponent(toolId)}/pdm/webhook`);
    return handleResponse<import('@/types').PdmWebhookConfig>(response);
  },

  async enablePdmWebhook(toolId: string): Promise<import('@/types').PdmWebhookEnableResponse> {
    const response = await apiFetch(`${API_BASE}/tools/${encodeURIComponent(toolId)}/pdm/webhook`, {
      method: 'POST',
    });
    return handleResponse<import('@/types').PdmWebhookEnableResponse>(response);
  },

  async rotatePdmWebhookSecret(
    toolId: string,
  ): Promise<import('@/types').PdmWebhookEnableResponse> {
    const response = await apiFetch(
      `${API_BASE}/tools/${encodeURIComponent(toolId)}/pdm/webhook/rotate`,
      { method: 'POST' },
    );
    return handleResponse<import('@/types').PdmWebhookEnableResponse>(response);
  },

  async pausePdmWebhook(toolId: string): Promise<import('@/types').PdmWebhookConfig> {
    const response = await apiFetch(
      `${API_BASE}/tools/${encodeURIComponent(toolId)}/pdm/webhook/pause`,
      { method: 'POST' },
    );
    return handleResponse<import('@/types').PdmWebhookConfig>(response);
  },

  async resumePdmWebhook(toolId: string): Promise<import('@/types').PdmWebhookConfig> {
    const response = await apiFetch(
      `${API_BASE}/tools/${encodeURIComponent(toolId)}/pdm/webhook/resume`,
      { method: 'POST' },
    );
    return handleResponse<import('@/types').PdmWebhookConfig>(response);
  },

  async disablePdmWebhook(toolId: string): Promise<import('@/types').PdmWebhookConfig> {
    const response = await apiFetch(`${API_BASE}/tools/${encodeURIComponent(toolId)}/pdm/webhook`, {
      method: 'DELETE',
    });
    return handleResponse<import('@/types').PdmWebhookConfig>(response);
  },

  /**
   * List all PDM indexing jobs across all tools
   */
  async listPdmJobs(limit?: number): Promise<import('@/types').PdmIndexJob[]> {
    const params = limit ? `?limit=${limit}` : '';
    const response = await apiFetch(`${API_BASE}/pdm/jobs${params}`);
    return handleResponse<import('@/types').PdmIndexJob[]>(response);
  },

  /**
   * Retry a failed/cancelled PDM indexing job
   */
  async retryPdmJob(toolId: string, jobId: string): Promise<import('@/types').PdmIndexJob> {
    const response = await apiFetch(`${API_BASE}/tools/${toolId}/pdm/job/${jobId}/retry`, {
      method: 'POST',
    });
    return handleResponse<import('@/types').PdmIndexJob>(response);
  },

  // =========================================================================
  // Chat/Conversation API
  // =========================================================================

  /**
   * Get available models from all configured LLM providers (filtered by allowed_chat_models)
   */
  async getAvailableModels(): Promise<AvailableModelsResponse> {
    const response = await apiFetch(`${API_BASE}/chat/available-models`);
    return handleResponse<AvailableModelsResponse>(response);
  },

  /**
   * Get ALL models from all configured LLM providers (unfiltered, for settings UI)
   */
  async getAllModels(): Promise<AvailableModelsResponse> {
    const response = await apiFetch(`${API_BASE}/chat/all-models`);
    return handleResponse<AvailableModelsResponse>(response);
  },

  /**
   * List all conversations.
   *
   * Optional ``since`` / ``until`` are ISO-8601 timestamps that filter the
   * server response by ``updated_at``. ``since`` is inclusive, ``until`` is
   * exclusive — pass both to load only the "archive" window.
   */
  async listConversations(
    workspaceId?: string,
    options?: {
      since?: string | null;
      until?: string | null;
      limit?: number | null;
      cursorUpdatedAt?: string | null;
      cursorId?: string | null;
    },
    signal?: AbortSignal,
  ): Promise<Conversation[]> {
    let url = withWorkspaceQuery(`${API_BASE}/conversations`, workspaceId);
    const extra: string[] = [];
    if (options?.since) extra.push(`since=${encodeURIComponent(options.since)}`);
    if (options?.until) extra.push(`until=${encodeURIComponent(options.until)}`);
    if (typeof options?.limit === 'number')
      extra.push(`limit=${encodeURIComponent(String(options.limit))}`);
    if (options?.cursorUpdatedAt)
      extra.push(`cursor_updated_at=${encodeURIComponent(options.cursorUpdatedAt)}`);
    if (options?.cursorId) extra.push(`cursor_id=${encodeURIComponent(options.cursorId)}`);
    if (extra.length) {
      url += url.includes('?') ? `&${extra.join('&')}` : `?${extra.join('&')}`;
    }
    const response = await apiFetch(url, signal ? { signal } : {});
    return handleResponse<Conversation[]>(response);
  },

  async listConversationSummaries(
    workspaceId?: string,
    options?: {
      since?: string | null;
      until?: string | null;
      limit?: number | null;
      cursorUpdatedAt?: string | null;
      cursorId?: string | null;
      owner_scope?: 'all' | 'self' | 'others';
    },
    signal?: AbortSignal,
  ): Promise<ConversationSummary[]> {
    let url = withWorkspaceQuery(`${API_BASE}/conversations/summaries`, workspaceId);
    const extra: string[] = [];
    if (options?.since) extra.push(`since=${encodeURIComponent(options.since)}`);
    if (options?.until) extra.push(`until=${encodeURIComponent(options.until)}`);
    if (typeof options?.limit === 'number')
      extra.push(`limit=${encodeURIComponent(String(options.limit))}`);
    if (options?.cursorUpdatedAt)
      extra.push(`cursor_updated_at=${encodeURIComponent(options.cursorUpdatedAt)}`);
    if (options?.cursorId) extra.push(`cursor_id=${encodeURIComponent(options.cursorId)}`);
    if (options?.owner_scope) extra.push(`owner_scope=${encodeURIComponent(options.owner_scope)}`);
    if (extra.length) {
      url += url.includes('?') ? `&${extra.join('&')}` : `?${extra.join('&')}`;
    }
    const response = await apiFetch(url, signal ? { signal } : {});
    return handleResponse<ConversationSummary[]>(response);
  },

  async listReceivedConversationShares(
    options?: {
      limit?: number | null;
      cursorCreatedAt?: string | null;
      cursorId?: string | null;
    },
    signal?: AbortSignal,
  ): Promise<ReceivedConversationShare[]> {
    const params: string[] = [];
    if (typeof options?.limit === 'number')
      params.push(`limit=${encodeURIComponent(String(options.limit))}`);
    if (options?.cursorCreatedAt)
      params.push(`cursor_created_at=${encodeURIComponent(options.cursorCreatedAt)}`);
    if (options?.cursorId) params.push(`cursor_id=${encodeURIComponent(options.cursorId)}`);
    const url = `${API_BASE}/conversations/shared-with-me${params.length ? `?${params.join('&')}` : ''}`;
    const response = await apiFetch(url, signal ? { signal } : {});
    return handleResponse<ReceivedConversationShare[]>(response);
  },

  async countConversations(
    workspaceId?: string,
    options?: { since?: string | null; until?: string | null },
  ): Promise<ConversationCountResponse> {
    let url = withWorkspaceQuery(`${API_BASE}/conversations/count`, workspaceId);
    const extra: string[] = [];
    if (options?.since) extra.push(`since=${encodeURIComponent(options.since)}`);
    if (options?.until) extra.push(`until=${encodeURIComponent(options.until)}`);
    if (extra.length) {
      url += url.includes('?') ? `&${extra.join('&')}` : `?${extra.join('&')}`;
    }
    const response = await apiFetch(url);
    return handleResponse<ConversationCountResponse>(response);
  },

  /**
   * Get combined workspace conversation polling state.
   */
  async getWorkspaceConversationState(
    workspaceId: string,
  ): Promise<import('@/types').ConversationWorkspaceStateResponse> {
    const response = await apiFetch(
      `${API_BASE}/conversations/workspace/${workspaceId}/conversation-state`,
    );
    return handleResponse<import('@/types').ConversationWorkspaceStateResponse>(response);
  },

  /**
   * Get live/interrupted summary for multiple workspaces in one request.
   */
  async getWorkspacesConversationStateSummary(
    workspaceIds: string[],
  ): Promise<import('@/types').WorkspaceConversationStateSummaryItem[]> {
    const response = await apiFetch(`${API_BASE}/conversations/workspaces/state-summary`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ workspace_ids: workspaceIds }),
    });
    return handleResponse<import('@/types').WorkspaceConversationStateSummaryItem[]>(response);
  },

  /**
   * Get live/interrupted summary for multiple workspaces in one lightweight request.
   */
  async getWorkspacesConversationStateSummaryLite(
    workspaceIds: string[],
  ): Promise<import('@/types').WorkspaceConversationStateSummaryItem[]> {
    const response = await apiFetch(`${API_BASE}/conversations/workspaces/state-summary-lite`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ workspace_ids: workspaceIds }),
    });
    return handleResponse<import('@/types').WorkspaceConversationStateSummaryItem[]>(response);
  },

  async searchWorkspaceConversations(
    workspaceIds: string[],
    query: string,
  ): Promise<WorkspaceConversationSearchResponse> {
    const response = await apiFetch(`${API_BASE}/conversations/workspaces/search`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ workspace_ids: workspaceIds, query }),
    });
    return handleResponse<WorkspaceConversationSearchResponse>(response);
  },

  async searchConversationBranches(
    conversationIds: string[],
    query: string,
    signal?: AbortSignal,
  ): Promise<ConversationBranchSearchResponse> {
    const response = await apiFetch(`${API_BASE}/conversations/branches/search`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ conversation_ids: conversationIds, query }),
      ...(signal ? { signal } : {}),
    });
    return handleResponse<ConversationBranchSearchResponse>(response);
  },

  /**
   * Create a new conversation
   */
  async createConversation(
    request?: CreateConversationRequest,
    workspaceId?: string,
  ): Promise<Conversation> {
    const payload = { ...(request || {}) };
    if (workspaceId) {
      (payload as CreateConversationRequest).workspace_id = workspaceId;
    }
    const response = await apiFetch(`${API_BASE}/conversations`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    return handleResponse<Conversation>(response);
  },

  /**
   * Get a specific conversation by ID
   */
  async getConversation(
    conversationId: string,
    workspaceId?: string,
    signal?: AbortSignal,
  ): Promise<Conversation> {
    const response = await apiFetch(
      withWorkspaceQuery(`${API_BASE}/conversations/${conversationId}`, workspaceId),
      signal ? { signal } : {},
    );
    return handleResponse<Conversation>(response);
  },

  async getConversationLatestExchange(
    conversationId: string,
    workspaceId?: string,
    options?: { signal?: AbortSignal },
  ): Promise<ConversationMessageWindow> {
    const response = await apiFetch(
      withWorkspaceQuery(
        `${API_BASE}/conversations/${encodeURIComponent(conversationId)}/latest-exchange`,
        workspaceId,
      ),
      options?.signal ? { signal: options.signal } : {},
    );
    return handleResponse<ConversationMessageWindow>(response);
  },

  async getConversationMessageWindow(
    conversationId: string,
    params: { cursor: string; limit?: number },
    workspaceId?: string,
    options?: { signal?: AbortSignal },
  ): Promise<ConversationMessageWindow> {
    const query = new URLSearchParams({ cursor: params.cursor });
    if (typeof params.limit === 'number') query.set('limit', String(params.limit));
    const response = await apiFetch(
      withWorkspaceQuery(
        `${API_BASE}/conversations/${encodeURIComponent(conversationId)}/message-window?${query.toString()}`,
        workspaceId,
      ),
      options?.signal ? { signal: options.signal } : {},
    );
    return handleResponse<ConversationMessageWindow>(response);
  },

  async getConversationWindowMessage(
    conversationId: string,
    messageIndex: number,
    revision: string,
    workspaceId?: string,
    options?: { signal?: AbortSignal },
  ): Promise<ConversationWindowEntry> {
    const url = `${API_BASE}/conversations/${encodeURIComponent(conversationId)}/messages/${encodeURIComponent(String(messageIndex))}?revision=${encodeURIComponent(revision)}`;
    const response = await apiFetch(
      withWorkspaceQuery(url, workspaceId),
      options?.signal ? { signal: options.signal } : {},
    );
    return handleResponse<ConversationWindowEntry>(response);
  },

  /**
   * List lightweight summaries for child subagent conversations of a parent conversation.
   */
  async getSubagentConversationSummaries(
    parentConversationId: string,
    workspaceId?: string,
  ): Promise<ConversationSummary[]> {
    const response = await apiFetch(
      withWorkspaceQuery(
        `${API_BASE}/conversations/${parentConversationId}/subagents/summaries`,
        workspaceId,
      ),
    );
    return handleResponse<ConversationSummary[]>(response);
  },

  /**
   * List DEBUG-mode provider prompt records for a conversation (admin only).
   */
  async getConversationProviderDebugPrompts(
    conversationId: string,
    messageIndex: number,
    workspaceId?: string,
    limit: number = 100,
  ): Promise<ProviderPromptDebugRecord[]> {
    const url = `${API_BASE}/conversations/${conversationId}/provider-debug-prompts?limit=${Math.max(1, Math.min(limit, 200))}&message_index=${messageIndex}`;
    const response = await apiFetch(withWorkspaceQuery(url, workspaceId));
    const payload = await handleResponse<ProviderPromptDebugListResponse>(response);
    return payload.records || [];
  },

  /**
   * Delete a conversation
   */
  async deleteConversation(conversationId: string, workspaceId?: string): Promise<void> {
    const response = await apiFetch(
      withWorkspaceQuery(`${API_BASE}/conversations/${conversationId}`, workspaceId),
      {
        method: 'DELETE',
      },
    );
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new ApiError(data.detail || 'Delete failed', response.status, data.detail);
    }
  },

  /**
   * Update conversation title
   */
  async updateConversationTitle(
    conversationId: string,
    title: string,
    workspaceId?: string,
  ): Promise<Conversation> {
    const response = await apiFetch(
      withWorkspaceQuery(`${API_BASE}/conversations/${conversationId}/title`, workspaceId),
      {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title }),
      },
    );
    return handleResponse<Conversation>(response);
  },

  /**
   * Update conversation model
   */
  async updateConversationModel(
    conversationId: string,
    model: string,
    workspaceId?: string,
    provider?: LlmProviderWire,
    options?: { onlyIfEmpty?: boolean; expectedModel?: string },
  ): Promise<Conversation> {
    const body = options?.onlyIfEmpty
      ? {
          model,
          provider,
          only_if_empty: true,
          expected_model: options.expectedModel ?? '',
        }
      : { model, provider };
    const response = await apiFetch(
      withWorkspaceQuery(`${API_BASE}/conversations/${conversationId}/model`, workspaceId),
      {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      },
    );
    return handleResponse<Conversation>(response);
  },

  /**
   * Update a conversation's tool output mode
   */
  async updateConversationToolOutputMode(
    conversationId: string,
    toolOutputMode: import('@/types').ToolOutputMode,
    workspaceId?: string,
  ): Promise<Conversation> {
    const response = await apiFetch(
      withWorkspaceQuery(
        `${API_BASE}/conversations/${conversationId}/tool-output-mode`,
        workspaceId,
      ),
      {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ tool_output_mode: toolOutputMode }),
      },
    );
    return handleResponse<Conversation>(response);
  },

  /**
   * Send a message to a conversation (non-streaming)
   */
  async sendMessage(
    conversationId: string,
    request: SendMessageRequest,
    workspaceId?: string,
  ): Promise<{ message: ChatMessage; conversation: Conversation }> {
    const response = await apiFetch(
      withWorkspaceQuery(`${API_BASE}/conversations/${conversationId}/messages`, workspaceId),
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(withClientClock(request)),
      },
    );
    return handleResponse<{ message: ChatMessage; conversation: Conversation }>(response);
  },

  async getConversationMessageQueue(
    conversationId: string,
    workspaceId?: string,
  ): Promise<ConversationMessageQueue> {
    const response = await apiFetch(
      withWorkspaceQuery(`${API_BASE}/conversations/${conversationId}/queue`, workspaceId),
    );
    return handleResponse<ConversationMessageQueue>(response);
  },

  async enqueueConversationMessage(
    conversationId: string,
    request: SendMessageRequest & { segments?: unknown[] },
    workspaceId?: string,
  ): Promise<QueueMessageResponse> {
    const response = await apiFetch(
      withWorkspaceQuery(`${API_BASE}/conversations/${conversationId}/queue`, workspaceId),
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(withClientClock(request)),
      },
    );
    return handleResponse<QueueMessageResponse>(response);
  },

  async deleteConversationMessageQueueItem(
    conversationId: string,
    itemId: string,
    workspaceId?: string,
  ): Promise<QueuedMessageItem> {
    const response = await apiFetch(
      withWorkspaceQuery(
        `${API_BASE}/conversations/${conversationId}/queue/${itemId}`,
        workspaceId,
      ),
      { method: 'DELETE' },
    );
    return handleResponse<QueuedMessageItem>(response);
  },

  async dispatchConversationMessageQueue(
    conversationId: string,
    workspaceId?: string,
  ): Promise<QueueDispatchResponse> {
    const response = await apiFetch(
      withWorkspaceQuery(`${API_BASE}/conversations/${conversationId}/queue/dispatch`, workspaceId),
      { method: 'POST' },
    );
    return handleResponse<QueueDispatchResponse>(response);
  },

  /**
   * Send a message with streaming response
   * Returns an async generator that yields structured stream events
   */
  async *sendMessageStream(
    conversationId: string,
    message: string,
    signal?: AbortSignal,
    workspaceId?: string,
  ): AsyncGenerator<import('@/types').StreamEvent, void, unknown> {
    const response = await apiFetch(
      withWorkspaceQuery(
        `${API_BASE}/conversations/${conversationId}/messages/stream`,
        workspaceId,
      ),
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(withClientClock({ message })),
        signal,
      },
    );

    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new ApiError(
        data.detail || `Request failed with status ${response.status}`,
        response.status,
        data.detail,
      );
    }

    const reader = response.body?.getReader();
    if (!reader) {
      throw new ApiError('No response body', 500);
    }

    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        if (line.startsWith('data: ')) {
          const data = line.slice(6);
          if (data === '[DONE]') {
            return;
          }
          try {
            const parsed = JSON.parse(data);
            const delta = parsed.choices?.[0]?.delta;

            // Check for tool call events
            if (delta?.tool_call) {
              const tc = delta.tool_call;
              if (tc.type === 'start') {
                yield {
                  type: 'tool_start',
                  toolCall: {
                    tool: tc.tool,
                    input: tc.input,
                    connection: tc.connection,
                  },
                };
              } else if (tc.type === 'end') {
                yield {
                  type: 'tool_end',
                  toolCall: {
                    tool: tc.tool,
                    output: tc.output,
                    connection: tc.connection,
                  },
                };
              }
            }
            // Check for reasoning/thinking tokens
            else if (
              delta?.reasoning ||
              delta?.reasoning_text ||
              delta?.reasoning_content ||
              delta?.reasoning_summary ||
              delta?.reasoning_summary_text ||
              delta?.reasoning_details ||
              delta?.thinking
            ) {
              const reasoning =
                delta.reasoning ||
                delta.reasoning_text ||
                delta.reasoning_content ||
                delta.reasoning_summary ||
                delta.reasoning_summary_text ||
                delta.reasoning_details ||
                delta.thinking;
              yield {
                type: 'reasoning',
                content: reasoning,
                reasoning,
              };
            }
            // Check for content tokens
            else if (delta?.content) {
              yield {
                type: 'content',
                content: delta.content,
              };
            }
            // Check for error finish_reason
            else if (parsed.choices?.[0]?.finish_reason === 'error') {
              yield {
                type: 'error',
                error: delta?.content || 'Unknown error occurred',
              };
            }
          } catch {
            // Skip invalid JSON
          }
        }
      }
    }
  },

  /**
   * Truncate conversation messages to keep only the first N messages.
   * Used when editing/resending a message.
   */
  async truncateConversation(
    conversationId: string,
    keepCount: number,
    workspaceId?: string,
  ): Promise<Conversation> {
    const response = await apiFetch(
      withWorkspaceQuery(
        `${API_BASE}/conversations/${conversationId}/truncate?keep_count=${keepCount}`,
        workspaceId,
      ),
      {
        method: 'POST',
      },
    );
    return handleResponse<Conversation>(response);
  },

  /**
   * Compact older conversation history for future model calls while keeping
   * the full visible chat transcript intact.
   */
  async compactConversation(
    conversationId: string,
    workspaceId?: string,
    keepRecentPairs = 4,
    options?: {
      replaceMessageId?: string;
      replaceMessageIndex?: number;
      createRevisionBranch?: boolean;
    },
  ): Promise<import('@/types').ChatTask> {
    const response = await apiFetch(
      withWorkspaceQuery(`${API_BASE}/conversations/${conversationId}/compact`, workspaceId),
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          keep_recent_pairs: keepRecentPairs,
          replace_message_id: options?.replaceMessageId,
          replace_message_index: options?.replaceMessageIndex,
          create_revision_branch: options?.createRevisionBranch,
        }),
      },
    );
    return handleResponse<import('@/types').ChatTask>(response);
  },

  /**
   * Update a persisted compaction marker summary.
   */
  async updateConversationCompactionMarker(
    conversationId: string,
    request: import('@/types').UpdateConversationCompactionRequest,
    workspaceId?: string,
  ): Promise<Conversation> {
    const response = await apiFetch(
      withWorkspaceQuery(
        `${API_BASE}/conversations/${conversationId}/compaction-marker`,
        workspaceId,
      ),
      {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<Conversation>(response);
  },

  /**
   * Restore the workspace snapshot anchored to a chat message and rewind the
   * chat to the link's stored restore_message_count.
   */
  async restoreConversationMessageSnapshot(
    conversationId: string,
    messageId: string,
    workspaceId?: string,
  ): Promise<import('@/types').MessageSnapshotRestoreResponse> {
    const response = await apiFetch(
      withWorkspaceQuery(
        `${API_BASE}/conversations/${conversationId}/messages/${messageId}/restore-snapshot`,
        workspaceId,
      ),
      { method: 'POST' },
    );
    return handleResponse<import('@/types').MessageSnapshotRestoreResponse>(response);
  },

  /**
   * List branch points for a conversation (branches grouped by message index).
   */
  async getConversationBranchPoints(
    conversationId: string,
    workspaceId?: string,
  ): Promise<import('@/types').ConversationBranchPointInfo[]> {
    const response = await apiFetch(
      withWorkspaceQuery(`${API_BASE}/conversations/${conversationId}/branch-points`, workspaceId),
    );
    return handleResponse<import('@/types').ConversationBranchPointInfo[]>(response);
  },

  /**
   * Create a conversation branch at a message edit point.
   */
  async createConversationBranch(
    conversationId: string,
    request: import('@/types').CreateConversationBranchRequest,
    workspaceId?: string,
  ): Promise<import('@/types').ConversationBranchSummary> {
    const response = await apiFetch(
      withWorkspaceQuery(`${API_BASE}/conversations/${conversationId}/branches`, workspaceId),
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<import('@/types').ConversationBranchSummary>(response);
  },

  /**
   * Atomically branch, replace a user message, and start its background task.
   */
  async editResendConversationMessage(
    conversationId: string,
    request: import('@/types').EditResendRequest,
    workspaceId?: string,
  ): Promise<import('@/types').EditResendResponse> {
    const response = await apiFetch(
      withWorkspaceQuery(
        `${API_BASE}/conversations/${conversationId}/branches/edit-resend`,
        workspaceId,
      ),
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(withClientClock(request)),
      },
    );
    return handleResponse<import('@/types').EditResendResponse>(response);
  },

  /**
   * Switch to a different conversation branch.
   */
  async switchConversationBranch(
    conversationId: string,
    branchId: string,
    workspaceId?: string,
  ): Promise<Conversation> {
    const response = await apiFetch(
      withWorkspaceQuery(
        `${API_BASE}/conversations/${conversationId}/branches/switch`,
        workspaceId,
      ),
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ branch_id: branchId }),
      },
    );
    return handleResponse<Conversation>(response);
  },

  /**
   * Release the active branch and return to the live path.
   * Stashes current downstream into the active branch so the user can
   * toggle between the restored state and the post-delete "Current" state.
   */
  async releaseConversationBranch(
    conversationId: string,
    workspaceId?: string,
  ): Promise<Conversation> {
    const response = await apiFetch(
      withWorkspaceQuery(
        `${API_BASE}/conversations/${conversationId}/branches/release`,
        workspaceId,
      ),
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
      },
    );
    return handleResponse<Conversation>(response);
  },

  /**
   * Delete a conversation branch.
   */
  async deleteConversationBranch(
    conversationId: string,
    branchId: string,
    workspaceId?: string,
  ): Promise<void> {
    const response = await apiFetch(
      withWorkspaceQuery(
        `${API_BASE}/conversations/${conversationId}/branches/${branchId}`,
        workspaceId,
      ),
      {
        method: 'DELETE',
      },
    );
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new ApiError(data.detail || 'Delete failed', response.status, data.detail);
    }
  },

  /**
   * Get conversation members
   */
  async getConversationMembers(conversationId: string): Promise<ConversationMember[]> {
    const response = await apiFetch(`${API_BASE}/conversations/${conversationId}/members`);
    return handleResponse<ConversationMember[]>(response);
  },

  /**
   * Update conversation members
   */
  async updateConversationMembers(
    conversationId: string,
    request: UpdateConversationMembersRequest,
  ): Promise<void> {
    const response = await apiFetch(`${API_BASE}/conversations/${conversationId}/members`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new ApiError(data.detail || 'Update failed', response.status, data.detail);
    }
  },

  /**
   * Get conversation tools
   */
  async getConversationTools(conversationId: string): Promise<ConversationToolsResponse> {
    const response = await apiFetch(`${API_BASE}/conversations/${conversationId}/tools`);
    const data = await handleResponse<{
      tool_config_ids: string[];
      tool_group_ids?: string[];
      tool_selection_mode?: 'default_all' | 'custom';
      disabled_builtin_tool_ids?: string[];
      subagents_enabled?: boolean;
      tool_options?: Record<
        string,
        { write_access_enabled?: boolean; read_only_enabled?: boolean }
      >;
    }>(response);
    return {
      tool_config_ids: data.tool_config_ids || [],
      tool_group_ids: data.tool_group_ids || [],
      tool_selection_mode: data.tool_selection_mode || 'custom',
      disabled_builtin_tool_ids: data.disabled_builtin_tool_ids || [],
      subagents_enabled: data.subagents_enabled !== false,
      tool_options: data.tool_options || {},
    };
  },

  /**
   * Update conversation tools
   */
  async updateConversationTools(
    conversationId: string,
    request: UpdateConversationToolsRequest,
  ): Promise<void> {
    const response = await apiFetch(`${API_BASE}/conversations/${conversationId}/tools`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new ApiError(data.detail || 'Update failed', response.status, data.detail);
    }
  },

  // ===========================================================================
  // Background Task API
  // ===========================================================================

  /**
   * Send a message to be processed in the background.
   * Returns a task object that can be polled for status.
   */
  async sendMessageBackground(
    conversationId: string,
    message: string,
    workspaceId?: string,
  ): Promise<import('@/types').ChatTask> {
    const response = await apiFetch(
      withWorkspaceQuery(
        `${API_BASE}/conversations/${conversationId}/messages/background`,
        workspaceId,
      ),
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(withClientClock({ message })),
      },
    );
    return handleResponse<import('@/types').ChatTask>(response);
  },

  async uploadConversationChatAttachment(
    conversationId: string,
    file: File,
    workspaceId?: string,
  ): Promise<import('@/types').ChatAttachmentUploadResponse> {
    const formData = new FormData();
    formData.append('file', file, file.name);
    const response = await apiFetch(
      withWorkspaceQuery(`${API_BASE}/conversations/${conversationId}/attachments`, workspaceId),
      {
        method: 'POST',
        body: formData,
      },
    );
    return handleResponse<import('@/types').ChatAttachmentUploadResponse>(response);
  },

  /**
   * Get the active task for a conversation, if any.
   */
  async getConversationActiveTask(
    conversationId: string,
    workspaceId?: string,
  ): Promise<import('@/types').ChatTask | null> {
    const response = await apiFetch(
      withWorkspaceQuery(`${API_BASE}/conversations/${conversationId}/task`, workspaceId),
    );
    if (response.status === 204 || response.status === 404) {
      return null;
    }
    const data = await handleResponse<import('@/types').ChatTask | null>(response);
    return data;
  },

  /**
   * Get combined active/interrupted task state for a conversation.
   */
  async getConversationTaskState(
    conversationId: string,
    workspaceId?: string,
  ): Promise<import('@/types').ConversationTaskStateResponse> {
    const response = await apiFetch(
      withWorkspaceQuery(`${API_BASE}/conversations/${conversationId}/task-state`, workspaceId),
    );
    return handleResponse<import('@/types').ConversationTaskStateResponse>(response);
  },

  async getWorkspaceChatState(
    workspaceId: string,
    selectedConversationId?: string | null,
    includeSelectedConversation: boolean = true,
  ): Promise<import('@/types').WorkspaceChatStateResponse> {
    const params = new URLSearchParams();
    if (selectedConversationId) {
      params.set('selected_conversation_id', selectedConversationId);
    }
    if (includeSelectedConversation === false) {
      params.set('include_selected_conversation', 'false');
    }
    const queryString = params.toString();
    const response = await apiFetch(
      `${API_BASE}/conversations/workspace/${workspaceId}/chat-state${queryString ? `?${queryString}` : ''}`,
    );
    return handleResponse<import('@/types').WorkspaceChatStateResponse>(response);
  },

  /**
   * Get the last interrupted task for a conversation, if any.
   * Used to show Continue button after server restart.
   */
  async getConversationInterruptedTask(
    conversationId: string,
    workspaceId?: string,
  ): Promise<import('@/types').ChatTask | null> {
    const response = await apiFetch(
      withWorkspaceQuery(
        `${API_BASE}/conversations/${conversationId}/interrupted-task`,
        workspaceId,
      ),
    );
    if (response.status === 204 || response.status === 404) {
      return null;
    }
    const data = await handleResponse<import('@/types').ChatTask | null>(response);
    return data;
  },

  /**
   * Get conversation IDs that have interrupted tasks in a workspace (batch).
   */
  async getWorkspaceInterruptedConversationIds(workspaceId: string): Promise<string[]> {
    const response = await apiFetch(
      `${API_BASE}/conversations/workspace/${workspaceId}/interrupted-conversation-ids`,
    );
    return handleResponse<string[]>(response);
  },

  /**
   * Get a chat task by ID.
   * Use this to poll for task status and streaming state.
   * @param taskId The task ID to fetch
   * @param sinceVersion Optional version to enable delta polling - if provided and
   *                     version hasn't changed, streaming_state will be null to reduce data transfer
   */
  async getChatTask(
    taskId: string,
    sinceVersion?: number,
    workspaceId?: string,
  ): Promise<import('@/types').ChatTask> {
    const url =
      sinceVersion !== undefined
        ? `${API_BASE}/tasks/${taskId}?since_version=${sinceVersion}`
        : `${API_BASE}/tasks/${taskId}`;
    const response = await apiFetch(withWorkspaceQuery(url, workspaceId));
    return handleResponse<import('@/types').ChatTask>(response);
  },

  /**
   * Stream updates for a chat task via SSE.
   */
  async *streamChatTask(
    taskId: string,
    sinceVersion?: number,
    signal?: AbortSignal,
    workspaceId?: string,
  ): AsyncGenerator<ChatTaskStreamEvent, void, unknown> {
    const url =
      sinceVersion !== undefined
        ? `${API_BASE}/tasks/${taskId}/stream?since_version=${sinceVersion}`
        : `${API_BASE}/tasks/${taskId}/stream`;

    const response = await apiFetch(withWorkspaceQuery(url, workspaceId), {
      method: 'GET',
      signal,
    });

    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new ApiError(
        data.detail || `Stream failed: ${response.status}`,
        response.status,
        data.detail,
      );
    }

    const reader = response.body?.getReader();
    if (!reader) throw new ApiError('No response body', 500);

    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        if (line.trim().startsWith('data: ')) {
          const data = line.trim().slice(6);
          try {
            yield JSON.parse(data);
          } catch {
            // Ignore malformed SSE data lines.
          }
        }
      }
    }
  },

  /**
   * Cancel a running chat task.
   */
  async cancelChatTask(taskId: string, workspaceId?: string): Promise<import('@/types').ChatTask> {
    const response = await apiFetch(
      withWorkspaceQuery(`${API_BASE}/tasks/${taskId}/cancel`, workspaceId),
      {
        method: 'POST',
      },
    );
    return handleResponse<import('@/types').ChatTask>(response);
  },

  // =========================================================================
  // User Space API
  // =========================================================================

  async listUserSpaceWorkspaces(
    offset = 0,
    limit = 50,
    includeAll = false,
  ): Promise<PaginatedWorkspacesResponse> {
    const params = new URLSearchParams({ offset: String(offset), limit: String(limit) });
    if (includeAll) params.set('include_all', 'true');
    const response = await apiFetch(`${API_BASE}/userspace/workspaces?${params}`);
    return handleResponse<PaginatedWorkspacesResponse>(response);
  },

  async listUserSpaceAvailableTools(
    surface?: 'chat' | 'workspace',
  ): Promise<UserSpaceAvailableTool[]> {
    const params = new URLSearchParams();
    if (surface) {
      params.set('surface', surface);
    }
    const response = await apiFetch(
      `${API_BASE}/userspace/tools${params.size > 0 ? `?${params.toString()}` : ''}`,
    );
    return handleResponse<UserSpaceAvailableTool[]>(response);
  },

  async listUserSpaceToolGroups(): Promise<ToolGroup[]> {
    const response = await apiFetch(`${API_BASE}/userspace/tool-groups`);
    return handleResponse<ToolGroup[]>(response);
  },

  async createUserSpaceWorkspace(
    request: CreateUserSpaceWorkspaceRequest,
  ): Promise<UserSpaceWorkspace> {
    const response = await apiFetch(`${API_BASE}/userspace/workspaces`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<UserSpaceWorkspace>(response);
  },

  async queueUserSpaceWorkspaceCreate(
    request: CreateUserSpaceWorkspaceRequest,
  ): Promise<UserSpaceWorkspaceCreateTask> {
    const response = await apiFetch(`${API_BASE}/userspace/workspaces/create-task`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<UserSpaceWorkspaceCreateTask>(response);
  },

  async getUserSpaceWorkspaceCreateTask(taskId: string): Promise<UserSpaceWorkspaceCreateTask> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspace-create-tasks/${encodeURIComponent(taskId)}`,
    );
    return handleResponse<UserSpaceWorkspaceCreateTask>(response);
  },

  async queueUserSpaceWorkspaceDuplicate(
    workspaceId: string,
    request: DuplicateUserSpaceWorkspaceRequest = {},
  ): Promise<UserSpaceWorkspaceDuplicateTask> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/duplicate-task`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<UserSpaceWorkspaceDuplicateTask>(response);
  },

  async getUserSpaceWorkspaceDuplicateTask(
    taskId: string,
  ): Promise<UserSpaceWorkspaceDuplicateTask> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspace-duplicate-tasks/${encodeURIComponent(taskId)}`,
    );
    return handleResponse<UserSpaceWorkspaceDuplicateTask>(response);
  },

  async queueUserSpaceWorkspaceArchiveExport(
    workspaceId: string,
    request: UserSpaceWorkspaceArchiveExportRequest,
  ): Promise<UserSpaceWorkspaceArchiveExportTask> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/archive/export-task`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<UserSpaceWorkspaceArchiveExportTask>(response);
  },

  async getUserSpaceWorkspaceArchiveExportTask(
    taskId: string,
  ): Promise<UserSpaceWorkspaceArchiveExportTask> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspace-archive-export-tasks/${encodeURIComponent(taskId)}`,
    );
    return handleResponse<UserSpaceWorkspaceArchiveExportTask>(response);
  },

  async downloadUserSpaceWorkspaceArchiveExportTask(taskId: string): Promise<void> {
    const downloadUrl = `${API_BASE}/userspace/workspace-archive-export-tasks/${encodeURIComponent(taskId)}/download`;

    // Check readiness with HEAD request
    const response = await apiFetch(downloadUrl, { method: 'HEAD' });
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new ApiError(data.detail || 'Archive download failed', response.status, data.detail);
    }

    // Download via native iframe (streamed, no buffering)
    startNativeDownload(downloadUrl);
  },

  async listUserSpaceWorkspaceArchiveExports(
    workspaceId: string,
  ): Promise<UserSpaceWorkspaceArchiveExportListResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/archive-exports`,
    );
    return handleResponse<UserSpaceWorkspaceArchiveExportListResponse>(response);
  },

  async deleteUserSpaceWorkspaceArchiveExportTask(
    taskId: string,
  ): Promise<DeleteUserSpaceWorkspaceArchiveExportResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspace-archive-export-tasks/${encodeURIComponent(taskId)}`,
      {
        method: 'DELETE',
      },
    );
    return handleResponse<DeleteUserSpaceWorkspaceArchiveExportResponse>(response);
  },

  async queueUserSpaceWorkspaceArchiveImport(
    workspaceId: string,
    formData: FormData,
  ): Promise<UserSpaceWorkspaceArchiveImportTask> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/archive/import-task`,
      {
        method: 'POST',
        body: formData,
      },
    );
    return handleResponse<UserSpaceWorkspaceArchiveImportTask>(response);
  },

  async getUserSpaceWorkspaceArchiveImportTask(
    taskId: string,
  ): Promise<UserSpaceWorkspaceArchiveImportTask> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspace-archive-import-tasks/${encodeURIComponent(taskId)}`,
    );
    return handleResponse<UserSpaceWorkspaceArchiveImportTask>(response);
  },

  async queueUserSpaceWorkspaceScmImport(
    workspaceId: string,
    request: UserSpaceWorkspaceScmImportRequest,
  ): Promise<UserSpaceWorkspaceScmImportTask> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/scm/import-task`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<UserSpaceWorkspaceScmImportTask>(response);
  },

  async queueUserSpaceWorkspaceScmPreviewImport(
    workspaceId: string,
    request: UserSpaceWorkspaceScmPreviewRequest,
  ): Promise<UserSpaceWorkspaceScmImportTask> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/scm/preview-import-task`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<UserSpaceWorkspaceScmImportTask>(response);
  },

  async getUserSpaceWorkspaceScmImportTask(
    taskId: string,
  ): Promise<UserSpaceWorkspaceScmImportTask> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspace-scm-import-tasks/${encodeURIComponent(taskId)}`,
    );
    return handleResponse<UserSpaceWorkspaceScmImportTask>(response);
  },

  async getUserSpaceWorkspace(workspaceId: string): Promise<UserSpaceWorkspace> {
    const response = await apiFetch(`${API_BASE}/userspace/workspaces/${workspaceId}`);
    return handleResponse<UserSpaceWorkspace>(response);
  },

  async getUserSpaceWorkspaceCollabPresence(
    workspaceId: string,
  ): Promise<UserSpaceCollabPresenceResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/collab/presence`,
    );
    return handleResponse<UserSpaceCollabPresenceResponse>(response);
  },

  async updateUserSpaceWorkspace(
    workspaceId: string,
    request: UpdateUserSpaceWorkspaceRequest,
  ): Promise<UserSpaceWorkspace> {
    const response = await apiFetch(`${API_BASE}/userspace/workspaces/${workspaceId}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<UserSpaceWorkspace>(response);
  },

  async queueUserSpaceWorkspaceDelete(workspaceId: string): Promise<UserSpaceWorkspaceDeleteTask> {
    const response = await apiFetch(`${API_BASE}/userspace/workspaces/${workspaceId}/delete-task`, {
      method: 'POST',
    });
    return handleResponse<UserSpaceWorkspaceDeleteTask>(response);
  },

  async getUserSpaceWorkspaceDeleteTask(taskId: string): Promise<UserSpaceWorkspaceDeleteTask> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspace-delete-tasks/${encodeURIComponent(taskId)}`,
    );
    return handleResponse<UserSpaceWorkspaceDeleteTask>(response);
  },

  async getUserSpaceWorkspaceScm(
    workspaceId: string,
  ): Promise<UserSpaceWorkspaceScmConnectionResponse> {
    const response = await apiFetch(`${API_BASE}/userspace/workspaces/${workspaceId}/scm`);
    return handleResponse<UserSpaceWorkspaceScmConnectionResponse>(response);
  },

  async updateUserSpaceWorkspaceScm(
    workspaceId: string,
    request: UserSpaceWorkspaceScmConnectionRequest,
  ): Promise<UserSpaceWorkspaceScmConnectionResponse> {
    const response = await apiFetch(`${API_BASE}/userspace/workspaces/${workspaceId}/scm`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<UserSpaceWorkspaceScmConnectionResponse>(response);
  },

  async disconnectUserSpaceWorkspaceScm(
    workspaceId: string,
  ): Promise<UserSpaceWorkspaceScmConnectionResponse> {
    const response = await apiFetch(`${API_BASE}/userspace/workspaces/${workspaceId}/scm`, {
      method: 'DELETE',
    });
    return handleResponse<UserSpaceWorkspaceScmConnectionResponse>(response);
  },

  async checkUserSpaceWorkspaceScmRepoVisibility(
    workspaceId: string,
    request: CheckRepoVisibilityRequest,
  ): Promise<RepoVisibilityResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/scm/check-visibility`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<RepoVisibilityResponse>(response);
  },

  async fetchUserSpaceWorkspaceScmBranches(
    workspaceId: string,
    request: FetchBranchesRequest,
  ): Promise<FetchBranchesResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/scm/fetch-branches`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<FetchBranchesResponse>(response);
  },

  async previewUserSpaceWorkspaceScmSync(
    workspaceId: string,
    request: UserSpaceWorkspaceScmPreviewRequest,
  ): Promise<UserSpaceWorkspaceScmPreviewResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/scm/preview-sync`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<UserSpaceWorkspaceScmPreviewResponse>(response);
  },

  async previewUserSpaceWorkspaceScmImport(
    workspaceId: string,
    request: UserSpaceWorkspaceScmPreviewRequest,
  ): Promise<UserSpaceWorkspaceScmPreviewResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/scm/preview-import`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<UserSpaceWorkspaceScmPreviewResponse>(response);
  },

  async importUserSpaceWorkspaceFromScm(
    workspaceId: string,
    request: UserSpaceWorkspaceScmImportRequest,
  ): Promise<UserSpaceWorkspaceScmSyncResponse> {
    const response = await apiFetch(`${API_BASE}/userspace/workspaces/${workspaceId}/scm/import`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<UserSpaceWorkspaceScmSyncResponse>(response);
  },

  async previewUserSpaceWorkspaceScmExport(
    workspaceId: string,
    request: UserSpaceWorkspaceScmPreviewRequest,
  ): Promise<UserSpaceWorkspaceScmPreviewResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/scm/preview-export`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<UserSpaceWorkspaceScmPreviewResponse>(response);
  },

  async exportUserSpaceWorkspaceToScm(
    workspaceId: string,
    request: UserSpaceWorkspaceScmExportRequest,
  ): Promise<UserSpaceWorkspaceScmSyncResponse> {
    const response = await apiFetch(`${API_BASE}/userspace/workspaces/${workspaceId}/scm/export`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<UserSpaceWorkspaceScmSyncResponse>(response);
  },

  async updateUserSpaceWorkspaceScmSettings(
    workspaceId: string,
    request: UserSpaceWorkspaceScmSettingsRequest,
  ): Promise<UserSpaceWorkspaceScmConnectionResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/scm/settings`,
      {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<UserSpaceWorkspaceScmConnectionResponse>(response);
  },

  async getUserSpaceWorkspaceScmWebhook(workspaceId: string): Promise<GitWebhookConfig> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/scm/webhook`,
    );
    const data = await handleResponse<GitWebhookConfigWire>(response);
    return normalizeGitWebhookConfig(data);
  },

  async enableUserSpaceWorkspaceScmWebhook(workspaceId: string): Promise<GitWebhookEnableResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/scm/webhook`,
      {
        method: 'POST',
      },
    );
    const data = await handleResponse<GitWebhookEnableResponseWire>(response);
    return normalizeGitWebhookEnableResponse(data);
  },

  async rotateUserSpaceWorkspaceScmWebhookSecret(
    workspaceId: string,
  ): Promise<GitWebhookEnableResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/scm/webhook/rotate`,
      {
        method: 'POST',
      },
    );
    const data = await handleResponse<GitWebhookEnableResponseWire>(response);
    return normalizeGitWebhookEnableResponse(data);
  },

  async pauseUserSpaceWorkspaceScmWebhook(workspaceId: string): Promise<GitWebhookConfig> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/scm/webhook/pause`,
      {
        method: 'POST',
      },
    );
    const data = await handleResponse<GitWebhookConfigWire>(response);
    return normalizeGitWebhookConfig(data);
  },

  async resumeUserSpaceWorkspaceScmWebhook(workspaceId: string): Promise<GitWebhookConfig> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/scm/webhook/resume`,
      {
        method: 'POST',
      },
    );
    const data = await handleResponse<GitWebhookConfigWire>(response);
    return normalizeGitWebhookConfig(data);
  },

  async disableUserSpaceWorkspaceScmWebhook(workspaceId: string): Promise<void> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/scm/webhook`,
      {
        method: 'DELETE',
      },
    );
    if (response.status === 204) {
      return;
    }
    await handleResponse<{ status: string }>(response);
  },

  async listUserSpaceWorkspaceScmWebhookDeliveries(
    workspaceId: string,
    limit: number = 10,
  ): Promise<GitWebhookDelivery[]> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/scm/webhook/deliveries?limit=${limit}`,
    );
    return handleResponse<GitWebhookDelivery[]>(response);
  },

  async importSqlToWorkspaceSqlite(
    workspaceId: string,
    formData: FormData,
  ): Promise<UserSpaceWorkspaceSqliteImportTask> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/sqlite-import`,
      {
        method: 'POST',
        body: formData,
      },
    );
    return handleResponse<UserSpaceWorkspaceSqliteImportTask>(response);
  },

  async getUserSpaceWorkspaceSqliteImportTask(
    taskId: string,
  ): Promise<UserSpaceWorkspaceSqliteImportTask> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspace-sqlite-import-tasks/${taskId}`,
    );
    return handleResponse<UserSpaceWorkspaceSqliteImportTask>(response);
  },

  async getLatestUserSpaceWorkspaceSqliteImportTask(
    workspaceId: string,
  ): Promise<UserSpaceWorkspaceSqliteImportTask | null> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/sqlite-import-task`,
    );
    return handleResponse<UserSpaceWorkspaceSqliteImportTask | null>(response);
  },

  async updateUserSpaceWorkspaceMembers(
    workspaceId: string,
    request: UpdateUserSpaceWorkspaceMembersRequest,
  ): Promise<UserSpaceWorkspace> {
    const response = await apiFetch(`${API_BASE}/userspace/workspaces/${workspaceId}/members`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<UserSpaceWorkspace>(response);
  },

  async listUserSpaceWorkspaceAgentGrants(
    workspaceId: string,
    direction: 'source' | 'target' = 'source',
  ): Promise<WorkspaceAgentGrant[]> {
    const params = new URLSearchParams({ direction });
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/agent-grants?${params.toString()}`,
    );
    return handleResponse<WorkspaceAgentGrant[]>(response);
  },

  async upsertUserSpaceWorkspaceAgentGrant(
    workspaceId: string,
    request: UpsertWorkspaceAgentGrantRequest,
  ): Promise<WorkspaceAgentGrant> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/agent-grants`,
      {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<WorkspaceAgentGrant>(response);
  },

  async revokeUserSpaceWorkspaceAgentGrant(
    workspaceId: string,
    targetWorkspaceId: string,
  ): Promise<RevokeWorkspaceAgentGrantResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/agent-grants/${encodeURIComponent(targetWorkspaceId)}`,
      {
        method: 'DELETE',
      },
    );
    return handleResponse<RevokeWorkspaceAgentGrantResponse>(response);
  },

  async listUserSpaceWorkspaceEnvVars(workspaceId: string): Promise<UserSpaceWorkspaceEnvVar[]> {
    const response = await apiFetch(`${API_BASE}/userspace/workspaces/${workspaceId}/env-vars`);
    return handleResponse<UserSpaceWorkspaceEnvVar[]>(response);
  },

  async upsertUserSpaceWorkspaceEnvVar(
    workspaceId: string,
    request: UpsertUserSpaceWorkspaceEnvVarRequest,
  ): Promise<UserSpaceWorkspaceEnvVar> {
    const response = await apiFetch(`${API_BASE}/userspace/workspaces/${workspaceId}/env-vars`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<UserSpaceWorkspaceEnvVar>(response);
  },

  async deleteUserSpaceWorkspaceEnvVar(
    workspaceId: string,
    key: string,
  ): Promise<DeleteUserSpaceWorkspaceEnvVarResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/env-vars/${encodeURIComponent(key)}`,
      {
        method: 'DELETE',
      },
    );
    return handleResponse<DeleteUserSpaceWorkspaceEnvVarResponse>(response);
  },

  async listUserSpaceGlobalEnvVars(): Promise<UserSpaceWorkspaceEnvVar[]> {
    const response = await apiFetch(`${API_BASE}/userspace/admin/env-vars`);
    return handleResponse<UserSpaceWorkspaceEnvVar[]>(response);
  },

  async upsertUserSpaceGlobalEnvVar(
    request: UpsertUserSpaceGlobalEnvVarRequest,
  ): Promise<UserSpaceWorkspaceEnvVar> {
    const response = await apiFetch(`${API_BASE}/userspace/admin/env-vars`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<UserSpaceWorkspaceEnvVar>(response);
  },

  async deleteUserSpaceGlobalEnvVar(key: string): Promise<DeleteUserSpaceGlobalEnvVarResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/admin/env-vars/${encodeURIComponent(key)}`,
      {
        method: 'DELETE',
      },
    );
    return handleResponse<DeleteUserSpaceGlobalEnvVarResponse>(response);
  },

  async listUserSpaceCodeIndexes(): Promise<UserSpaceCodeIndexAdminItem[]> {
    const response = await apiFetch(`${API_BASE}/userspace/code-indexes`);
    return handleResponse<UserSpaceCodeIndexAdminItem[]>(response);
  },

  async listUserSpaceCodeIndexJobs(): Promise<UserSpaceCodeIndexJob[]> {
    const response = await apiFetch(`${API_BASE}/userspace/code-indexes/jobs`);
    return handleResponse<UserSpaceCodeIndexJob[]>(response);
  },

  async reindexUserSpaceCodeIndex(
    workspaceId: string,
    mode?: SearchMode,
  ): Promise<UserSpaceCodeIndexAdminActionResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/code-indexes/${encodeURIComponent(workspaceId)}/reindex`,
      {
        method: 'POST',
        ...(mode && {
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(searchAdoption(mode)),
        }),
      },
    );
    return handleResponse<UserSpaceCodeIndexAdminActionResponse>(response);
  },

  async deleteUserSpaceCodeIndex(
    workspaceId: string,
  ): Promise<UserSpaceCodeIndexAdminActionResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/code-indexes/${encodeURIComponent(workspaceId)}`,
      {
        method: 'DELETE',
      },
    );
    return handleResponse<UserSpaceCodeIndexAdminActionResponse>(response);
  },

  async reconcileUserSpaceCodeIndexes(): Promise<UserSpaceCodeIndexReconcileResponse> {
    const response = await apiFetch(`${API_BASE}/userspace/code-indexes/reconcile-now`, {
      method: 'POST',
    });
    return handleResponse<UserSpaceCodeIndexReconcileResponse>(response);
  },

  /**
   * Cancel a pending or indexing User Space code index job.
   */
  async cancelUserSpaceCodeIndexJob(jobId: string): Promise<void> {
    const response = await apiFetch(
      `${API_BASE}/userspace/code-indexes/jobs/${encodeURIComponent(jobId)}/cancel`,
      {
        method: 'POST',
      },
    );
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new ApiError(data.detail || 'Cancel failed', response.status, data.detail);
    }
  },

  async getLatestUserSpaceRuntimeRestartTask(): Promise<UserSpaceRuntimeRestartBatchTask> {
    const response = await apiFetch(`${API_BASE}/userspace/admin/runtime-restart-task`);
    return handleResponse<UserSpaceRuntimeRestartBatchTask>(response);
  },

  // ----- Workspace SQLite inspector -----

  async listUserSpaceSqliteHistory(
    workspaceId: string,
    options: { databaseName?: string; snapshotId?: string } = {},
  ): Promise<SqliteHistoryListResponse> {
    const search = new URLSearchParams();
    if (options.databaseName) search.set('database_name', options.databaseName);
    if (options.snapshotId) search.set('snapshot_id', options.snapshotId);
    const query = search.toString();
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/sqlite-history${query ? `?${query}` : ''}`,
      { cache: 'no-store' },
    );
    return handleResponse<SqliteHistoryListResponse>(response);
  },

  subscribeUserSpaceSqliteHistoryEvents(
    workspaceId: string,
    options: { databaseName?: string; snapshotId?: string } = {},
  ): EventSource {
    const search = new URLSearchParams();
    if (options.databaseName) search.set('database_name', options.databaseName);
    if (options.snapshotId) search.set('snapshot_id', options.snapshotId);
    const query = search.toString();
    return new EventSource(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/sqlite-history/events${query ? `?${query}` : ''}`,
      { withCredentials: true },
    );
  },

  async captureUserSpaceSqliteHistory(
    workspaceId: string,
    databaseName: string,
    requestId?: string,
  ): Promise<{ backup: SqliteHistoryBackup }> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/sqlite-history`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          database_name: databaseName,
          ...(requestId ? { request_id: requestId } : {}),
        }),
      },
    );
    return handleResponse<{ backup: SqliteHistoryBackup }>(response);
  },

  async enqueueUserSpaceSqliteBackup(
    workspaceId: string,
    databaseName: string,
    requestId?: string,
  ): Promise<{ job: SqliteBackupJob }> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/sqlite-history/capture-jobs`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          database_name: databaseName,
          ...(requestId ? { request_id: requestId } : {}),
        }),
      },
    );
    return handleResponse<{ job: SqliteBackupJob }>(response);
  },

  async listUserSpaceSqliteBackupJobs(
    workspaceId: string,
    options: { databaseName?: string; snapshotId?: string } = {},
  ): Promise<{ jobs: SqliteBackupJob[] }> {
    const search = new URLSearchParams();
    if (options.databaseName) search.set('database_name', options.databaseName);
    if (options.snapshotId) search.set('snapshot_id', options.snapshotId);
    const query = search.toString();
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/sqlite-history/capture-jobs${query ? `?${query}` : ''}`,
      { cache: 'no-store' },
    );
    return handleResponse<{ jobs: SqliteBackupJob[] }>(response);
  },

  async getUserSpaceSqliteBackupJob(
    workspaceId: string,
    jobId: string,
  ): Promise<{ job: SqliteBackupJob }> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/sqlite-history/capture-jobs/${encodeURIComponent(jobId)}`,
      { cache: 'no-store' },
    );
    return handleResponse<{ job: SqliteBackupJob }>(response);
  },

  async cancelUserSpaceSqliteBackupJob(
    workspaceId: string,
    jobId: string,
  ): Promise<{ job: SqliteBackupJob }> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/sqlite-history/capture-jobs/${encodeURIComponent(jobId)}/cancel`,
      { method: 'POST' },
    );
    return handleResponse<{ job: SqliteBackupJob }>(response);
  },

  async downloadUserSpaceSqliteHistory(workspaceId: string, backupId: string): Promise<void> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/sqlite-history/${encodeURIComponent(backupId)}/download`,
    );
    await downloadBlobResponse(response, `${backupId}.sqlite3`, 'Database history download failed');
  },

  async deleteUserSpaceSqliteHistory(workspaceId: string, backupId: string): Promise<void> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/sqlite-history/${encodeURIComponent(backupId)}`,
      { method: 'DELETE' },
    );
    await handleResponse<{ success: boolean }>(response);
  },

  async previewUserSpaceSqliteHistory(
    workspaceId: string,
    backupId: string,
    request: {
      mode: SqliteHistoryRestoreMode;
      conflict_policy: SqliteHistoryConflictPolicy;
      table_policies?: Record<string, SqliteHistoryConflictPolicy>;
    },
  ): Promise<SqliteHistoryPreview> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/sqlite-history/${encodeURIComponent(backupId)}/preview`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<SqliteHistoryPreview>(response);
  },

  async restoreUserSpaceSqliteHistory(
    workspaceId: string,
    previewId: string,
  ): Promise<SqliteHistoryRestoreResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/sqlite-history/restore`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ preview_id: previewId }),
      },
    );
    return handleResponse<SqliteHistoryRestoreResponse>(response);
  },

  async recoverUserSpaceSqliteHistoryMaintenance(
    workspaceId: string,
    operationId: string,
    action: 'complete' | 'abort',
  ): Promise<SqliteHistoryMaintenanceRecoveryResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/sqlite-history/maintenance/${encodeURIComponent(operationId)}/recover`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action }),
      },
    );
    return handleResponse<SqliteHistoryMaintenanceRecoveryResponse>(response);
  },

  async listUserSpaceSqliteDatabases(
    workspaceId: string,
  ): Promise<SqliteInspectorDatabaseListResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/sqlite/databases`,
    );
    return handleResponse<SqliteInspectorDatabaseListResponse>(response);
  },

  async initializeUserSpaceSqliteDatabase(
    workspaceId: string,
    request: SqliteInspectorInitializeRequest = {},
    ownerWorkspaceId?: string,
  ): Promise<SqliteInspectorInitializeResponse> {
    const response = await apiFetch(
      withSqliteOwner(
        `${API_BASE}/userspace/workspaces/${workspaceId}/sqlite/databases`,
        ownerWorkspaceId,
      ),
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<SqliteInspectorInitializeResponse>(response);
  },

  async deleteUserSpaceSqliteDatabase(
    workspaceId: string,
    databaseName: string,
    ownerWorkspaceId?: string,
  ): Promise<SqliteInspectorDeleteDatabaseResponse> {
    const response = await apiFetch(
      withSqliteOwner(
        `${API_BASE}/userspace/workspaces/${workspaceId}/sqlite/databases/${encodeURIComponent(databaseName)}`,
        ownerWorkspaceId,
      ),
      { method: 'DELETE' },
    );
    return handleResponse<SqliteInspectorDeleteDatabaseResponse>(response);
  },

  async exportUserSpaceSqliteDatabase(
    workspaceId: string,
    databaseName: string,
    ownerWorkspaceId?: string,
  ): Promise<void> {
    const response = await apiFetch(
      withSqliteOwner(
        `${API_BASE}/userspace/workspaces/${workspaceId}/sqlite/databases/${encodeURIComponent(databaseName)}/export`,
        ownerWorkspaceId,
      ),
    );
    await downloadBlobResponse(response, `${databaseName}.sqlite3`, 'Database export failed');
  },

  async importUserSpaceSqliteDatabase(
    workspaceId: string,
    databaseName: string,
    formData: FormData,
    ownerWorkspaceId?: string,
  ): Promise<SqliteInspectorImportDatabaseResponse> {
    const response = await apiFetch(
      withSqliteOwner(
        `${API_BASE}/userspace/workspaces/${workspaceId}/sqlite/databases/${encodeURIComponent(databaseName)}/import`,
        ownerWorkspaceId,
      ),
      { method: 'POST', body: formData },
    );
    return handleResponse<SqliteInspectorImportDatabaseResponse>(response);
  },

  async listUserSpaceSqliteTables(
    workspaceId: string,
    databaseName: string,
    ownerWorkspaceId?: string,
  ): Promise<SqliteInspectorTableListResponse> {
    const response = await apiFetch(
      withSqliteOwner(
        `${API_BASE}/userspace/workspaces/${workspaceId}/sqlite/databases/${encodeURIComponent(databaseName)}/tables`,
        ownerWorkspaceId,
      ),
    );
    return handleResponse<SqliteInspectorTableListResponse>(response);
  },

  async createUserSpaceSqliteTable(
    workspaceId: string,
    databaseName: string,
    request: SqliteInspectorCreateTableRequest,
    ownerWorkspaceId?: string,
  ): Promise<SqliteInspectorCreateTableResponse> {
    const response = await apiFetch(
      withSqliteOwner(
        `${API_BASE}/userspace/workspaces/${workspaceId}/sqlite/databases/${encodeURIComponent(databaseName)}/tables`,
        ownerWorkspaceId,
      ),
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<SqliteInspectorCreateTableResponse>(response);
  },

  async getUserSpaceSqliteTableSchema(
    workspaceId: string,
    databaseName: string,
    tableName: string,
    ownerWorkspaceId?: string,
  ): Promise<SqliteInspectorTableSchemaResponse> {
    const response = await apiFetch(
      withSqliteOwner(
        `${API_BASE}/userspace/workspaces/${workspaceId}/sqlite/databases/${encodeURIComponent(databaseName)}/tables/${encodeURIComponent(tableName)}/schema`,
        ownerWorkspaceId,
      ),
    );
    return handleResponse<SqliteInspectorTableSchemaResponse>(response);
  },

  async alterUserSpaceSqliteTable(
    workspaceId: string,
    databaseName: string,
    tableName: string,
    request: SqliteInspectorAlterTableRequest,
    ownerWorkspaceId?: string,
  ): Promise<SqliteInspectorAlterTableResponse> {
    const response = await apiFetch(
      withSqliteOwner(
        `${API_BASE}/userspace/workspaces/${workspaceId}/sqlite/databases/${encodeURIComponent(databaseName)}/tables/${encodeURIComponent(tableName)}/schema`,
        ownerWorkspaceId,
      ),
      {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<SqliteInspectorAlterTableResponse>(response);
  },

  async dropUserSpaceSqliteTable(
    workspaceId: string,
    databaseName: string,
    tableName: string,
    ownerWorkspaceId?: string,
  ): Promise<SqliteInspectorDropTableResponse> {
    const response = await apiFetch(
      withSqliteOwner(
        `${API_BASE}/userspace/workspaces/${workspaceId}/sqlite/databases/${encodeURIComponent(databaseName)}/tables/${encodeURIComponent(tableName)}`,
        ownerWorkspaceId,
      ),
      { method: 'DELETE' },
    );
    return handleResponse<SqliteInspectorDropTableResponse>(response);
  },

  async exportUserSpaceSqliteTable(
    workspaceId: string,
    databaseName: string,
    tableName: string,
    ownerWorkspaceId?: string,
  ): Promise<void> {
    const response = await apiFetch(
      withSqliteOwner(
        `${API_BASE}/userspace/workspaces/${workspaceId}/sqlite/databases/${encodeURIComponent(databaseName)}/tables/${encodeURIComponent(tableName)}/export`,
        ownerWorkspaceId,
      ),
    );
    await downloadBlobResponse(response, `${tableName}.csv`, 'Table export failed');
  },

  async importUserSpaceSqliteTable(
    workspaceId: string,
    databaseName: string,
    tableName: string,
    formData: FormData,
    ownerWorkspaceId?: string,
  ): Promise<SqliteInspectorImportTableResponse> {
    const response = await apiFetch(
      withSqliteOwner(
        `${API_BASE}/userspace/workspaces/${workspaceId}/sqlite/databases/${encodeURIComponent(databaseName)}/tables/${encodeURIComponent(tableName)}/import`,
        ownerWorkspaceId,
      ),
      { method: 'POST', body: formData },
    );
    return handleResponse<SqliteInspectorImportTableResponse>(response);
  },

  async listUserSpaceSqliteRows(
    workspaceId: string,
    databaseName: string,
    tableName: string,
    params: SqliteInspectorRowListParams = {},
    ownerWorkspaceId?: string,
  ): Promise<SqliteInspectorRowPage> {
    const search = new URLSearchParams();
    if (params.limit !== undefined) search.set('limit', String(params.limit));
    if (params.offset !== undefined) search.set('offset', String(params.offset));
    if (params.order_by) search.set('order_by', params.order_by);
    if (params.order_direction) search.set('order_direction', params.order_direction);
    if (ownerWorkspaceId) search.set('owner_workspace_id', ownerWorkspaceId);
    const qs = search.toString();
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/sqlite/databases/${encodeURIComponent(databaseName)}/tables/${encodeURIComponent(tableName)}/rows${qs ? `?${qs}` : ''}`,
    );
    return handleResponse<SqliteInspectorRowPage>(response);
  },

  async insertUserSpaceSqliteRow(
    workspaceId: string,
    databaseName: string,
    tableName: string,
    request: SqliteInspectorRowMutationRequest,
    ownerWorkspaceId?: string,
  ): Promise<SqliteInspectorRowMutationResponse> {
    const response = await apiFetch(
      withSqliteOwner(
        `${API_BASE}/userspace/workspaces/${workspaceId}/sqlite/databases/${encodeURIComponent(databaseName)}/tables/${encodeURIComponent(tableName)}/rows`,
        ownerWorkspaceId,
      ),
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<SqliteInspectorRowMutationResponse>(response);
  },

  async updateUserSpaceSqliteRow(
    workspaceId: string,
    databaseName: string,
    tableName: string,
    request: SqliteInspectorRowUpdateRequest,
    ownerWorkspaceId?: string,
  ): Promise<SqliteInspectorRowMutationResponse> {
    const response = await apiFetch(
      withSqliteOwner(
        `${API_BASE}/userspace/workspaces/${workspaceId}/sqlite/databases/${encodeURIComponent(databaseName)}/tables/${encodeURIComponent(tableName)}/rows`,
        ownerWorkspaceId,
      ),
      {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<SqliteInspectorRowMutationResponse>(response);
  },

  async deleteUserSpaceSqliteRow(
    workspaceId: string,
    databaseName: string,
    tableName: string,
    request: SqliteInspectorRowDeleteRequest,
    ownerWorkspaceId?: string,
  ): Promise<SqliteInspectorRowDeleteResponse> {
    const response = await apiFetch(
      withSqliteOwner(
        `${API_BASE}/userspace/workspaces/${workspaceId}/sqlite/databases/${encodeURIComponent(databaseName)}/tables/${encodeURIComponent(tableName)}/rows`,
        ownerWorkspaceId,
      ),
      {
        method: 'DELETE',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<SqliteInspectorRowDeleteResponse>(response);
  },

  async queryUserSpaceSqliteDatabase(
    workspaceId: string,
    databaseName: string,
    request: SqliteInspectorSqlQueryRequest,
    ownerWorkspaceId?: string,
  ): Promise<SqliteInspectorSqlQueryResponse> {
    const response = await apiFetch(
      withSqliteOwner(
        `${API_BASE}/userspace/workspaces/${workspaceId}/sqlite/databases/${encodeURIComponent(databaseName)}/query`,
        ownerWorkspaceId,
      ),
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<SqliteInspectorSqlQueryResponse>(response);
  },

  async queueUserSpaceRuntimeRestartTask(): Promise<UserSpaceRuntimeRestartBatchTask> {
    const response = await apiFetch(`${API_BASE}/userspace/admin/runtime-restart-task`, {
      method: 'POST',
    });
    return handleResponse<UserSpaceRuntimeRestartBatchTask>(response);
  },

  async getUserSpaceRuntimeRestartTask(taskId: string): Promise<UserSpaceRuntimeRestartBatchTask> {
    const response = await apiFetch(
      `${API_BASE}/userspace/admin/runtime-restart-task/${encodeURIComponent(taskId)}`,
    );
    return handleResponse<UserSpaceRuntimeRestartBatchTask>(response);
  },

  async getUserSpaceObjectStorageConfig(
    workspaceId: string,
  ): Promise<UserSpaceObjectStorageConfig> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/object-storage`,
    );
    return handleResponse<UserSpaceObjectStorageConfig>(response);
  },

  async getObjectStorageAdminSettings(): Promise<ObjectStorageAdminSettings> {
    const response = await apiFetch(`${API_BASE}/userspace/admin/object-storage`, {
      cache: 'no-store',
    });
    return handleResponse<ObjectStorageAdminSettings>(response);
  },

  async updateObjectStorageAdminSettings(
    request: UpdateObjectStorageAdminSettingsRequest,
  ): Promise<ObjectStorageAdminSettings> {
    const response = await apiFetch(`${API_BASE}/userspace/admin/object-storage`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<ObjectStorageAdminSettings>(response);
  },

  async testObjectStorageAdminSettings(
    request: UpdateObjectStorageAdminSettingsRequest,
  ): Promise<{ success: true }> {
    const response = await apiFetch(`${API_BASE}/userspace/admin/object-storage/test`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<{ success: true }>(response);
  },

  async listObjectStorageMigrations(): Promise<{ jobs: ObjectStorageMigrationJob[] }> {
    const response = await apiFetch(`${API_BASE}/userspace/admin/object-storage/migrations`, {
      cache: 'no-store',
    });
    return handleResponse<{ jobs: ObjectStorageMigrationJob[] }>(response);
  },

  async startObjectStorageMigration(): Promise<{ jobs: ObjectStorageMigrationJob[] }> {
    const response = await apiFetch(`${API_BASE}/userspace/admin/object-storage/migrations`, {
      method: 'POST',
    });
    return handleResponse<{ jobs: ObjectStorageMigrationJob[] }>(response);
  },

  async retryObjectStorageMigration(jobId: string): Promise<{ jobs: ObjectStorageMigrationJob[] }> {
    const response = await apiFetch(
      `${API_BASE}/userspace/admin/object-storage/migrations/${encodeURIComponent(jobId)}/retry`,
      { method: 'POST' },
    );
    return handleResponse<{ jobs: ObjectStorageMigrationJob[] }>(response);
  },

  async createUserSpaceObjectStorageBucket(
    workspaceId: string,
    request: CreateUserSpaceObjectStorageBucketRequest,
  ): Promise<UserSpaceObjectStorageConfig> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/object-storage/buckets`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<UserSpaceObjectStorageConfig>(response);
  },

  async updateUserSpaceObjectStorageBucket(
    workspaceId: string,
    bucketName: string,
    request: UpdateUserSpaceObjectStorageBucketRequest,
  ): Promise<UserSpaceObjectStorageConfig> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/object-storage/buckets/${encodeURIComponent(bucketName)}`,
      {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<UserSpaceObjectStorageConfig>(response);
  },

  async deleteUserSpaceObjectStorageBucket(
    workspaceId: string,
    bucketName: string,
  ): Promise<DeleteUserSpaceObjectStorageBucketResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/object-storage/buckets/${encodeURIComponent(bucketName)}`,
      {
        method: 'DELETE',
      },
    );
    return handleResponse<DeleteUserSpaceObjectStorageBucketResponse>(response);
  },

  // ----- Object storage explorer (browse/upload/download/delete/rename) -----

  async listUserSpaceObjectStorageObjects(
    workspaceId: string,
    bucketName: string,
    prefix = '',
    continuationToken?: string | null,
    maxKeys = 100,
  ): Promise<UserSpaceObjectStorageListResponse> {
    const search = new URLSearchParams();
    if (prefix) search.set('prefix', prefix);
    if (continuationToken) search.set('continuation_token', continuationToken);
    search.set('max_keys', String(maxKeys));
    const qs = search.toString();
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/object-storage/buckets/${encodeURIComponent(bucketName)}/objects${qs ? `?${qs}` : ''}`,
    );
    return handleResponse<UserSpaceObjectStorageListResponse>(response);
  },

  async uploadUserSpaceObjectStorageObject(
    workspaceId: string,
    bucketName: string,
    file: File,
    prefix = '',
  ): Promise<UploadUserSpaceObjectStorageObjectResponse> {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('prefix', prefix);
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/object-storage/buckets/${encodeURIComponent(bucketName)}/objects/upload`,
      { method: 'POST', body: formData },
    );
    return handleResponse<UploadUserSpaceObjectStorageObjectResponse>(response);
  },

  async downloadUserSpaceObjectStorageObject(
    workspaceId: string,
    bucketName: string,
    objectKey: string,
  ): Promise<void> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/object-storage/buckets/${encodeURIComponent(bucketName)}/objects/${encodeFilePath(objectKey)}/download`,
    );
    const fallback = objectKey.split('/').pop() || 'object';
    await downloadBlobResponse(response, fallback, 'Object download failed');
  },

  async renameUserSpaceObjectStorageObject(
    workspaceId: string,
    bucketName: string,
    objectKey: string,
    request: RenameUserSpaceObjectStorageObjectRequest,
  ): Promise<UploadUserSpaceObjectStorageObjectResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/object-storage/buckets/${encodeURIComponent(bucketName)}/objects/${encodeFilePath(objectKey)}`,
      {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<UploadUserSpaceObjectStorageObjectResponse>(response);
  },

  async deleteUserSpaceObjectStorageObject(
    workspaceId: string,
    bucketName: string,
    objectKey: string,
  ): Promise<DeleteUserSpaceObjectStorageObjectResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/object-storage/buckets/${encodeURIComponent(bucketName)}/objects/${encodeFilePath(objectKey)}`,
      { method: 'DELETE' },
    );
    return handleResponse<DeleteUserSpaceObjectStorageObjectResponse>(response);
  },

  async listUserspaceMountSources(): Promise<UserspaceMountSource[]> {
    const response = await apiFetch(`${API_BASE}/userspace/mount-sources`);
    return handleResponse<UserspaceMountSource[]>(response);
  },

  async createUserspaceMountSource(
    request: CreateUserspaceMountSourceRequest,
  ): Promise<UserspaceMountSource> {
    const response = await apiFetch(`${API_BASE}/userspace/mount-sources`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<UserspaceMountSource>(response);
  },

  async updateUserspaceMountSource(
    mountSourceId: string,
    request: UpdateUserspaceMountSourceRequest,
  ): Promise<UserspaceMountSource> {
    const response = await apiFetch(
      `${API_BASE}/userspace/mount-sources/${encodeURIComponent(mountSourceId)}`,
      {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<UserspaceMountSource>(response);
  },

  async getMountSourceAffectedWorkspaces(
    mountSourceId: string,
  ): Promise<MountSourceAffectedWorkspacesResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/mount-sources/${encodeURIComponent(mountSourceId)}/affected-workspaces`,
    );
    return handleResponse<MountSourceAffectedWorkspacesResponse>(response);
  },

  async deleteUserspaceMountSource(
    mountSourceId: string,
  ): Promise<DeleteUserspaceMountSourceResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/mount-sources/${encodeURIComponent(mountSourceId)}`,
      {
        method: 'DELETE',
      },
    );
    return handleResponse<DeleteUserspaceMountSourceResponse>(response);
  },

  async browseUserspaceMountSource(
    mountSourceId: string,
    request: BrowseUserspaceMountSourceRequest,
  ): Promise<WorkspaceMountBrowseResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/mount-sources/${encodeURIComponent(mountSourceId)}/browse`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<WorkspaceMountBrowseResponse>(response);
  },

  async browseToolConfig(
    toolConfigId: string,
    request: BrowseUserspaceMountSourceRequest,
  ): Promise<WorkspaceMountBrowseResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/tool-configs/${encodeURIComponent(toolConfigId)}/browse`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<WorkspaceMountBrowseResponse>(response);
  },

  async createUserspaceMountSourceDirectory(
    mountSourceId: string,
    request: BrowseUserspaceMountSourceRequest,
  ): Promise<WorkspaceMountDirectoryEntry> {
    const response = await apiFetch(
      `${API_BASE}/userspace/mount-sources/${encodeURIComponent(mountSourceId)}/directory`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
      'challenge',
    );
    requestRevalidationAfterChallenge401(response);
    return handleResponse<WorkspaceMountDirectoryEntry>(response);
  },

  async browseCloudMountSource(
    request: BrowseCloudMountSourceRequest,
  ): Promise<WorkspaceMountBrowseResponse> {
    const response = await apiFetch(`${API_BASE}/userspace/cloud-mount-sources/browse`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<WorkspaceMountBrowseResponse>(response);
  },

  async createCloudMountSourceDirectory(
    request: CreateCloudMountSourceDirectoryRequest,
  ): Promise<WorkspaceMountDirectoryEntry> {
    const response = await apiFetch(
      `${API_BASE}/userspace/cloud-mount-sources/directory`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
      'challenge',
    );
    requestRevalidationAfterChallenge401(response);
    return handleResponse<WorkspaceMountDirectoryEntry>(response);
  },

  async listCloudOAuthProviders(): Promise<CloudOAuthProviderStatus[]> {
    const response = await apiFetch(`${API_BASE}/userspace/cloud-oauth/providers`);
    return handleResponse<CloudOAuthProviderStatus[]>(response);
  },

  async listUserCloudOAuthAccounts(): Promise<UserCloudOAuthAccount[]> {
    const response = await apiFetch(`${API_BASE}/userspace/cloud-oauth/accounts`);
    return handleResponse<UserCloudOAuthAccount[]>(response);
  },

  async startUserCloudOAuth(request: CloudOAuthStartRequest): Promise<CloudOAuthStartResponse> {
    const response = await apiFetch(`${API_BASE}/userspace/cloud-oauth/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<CloudOAuthStartResponse>(response);
  },

  async completeUserCloudOAuth(request: CloudOAuthCallbackRequest): Promise<UserCloudOAuthAccount> {
    const response = await apiFetch(`${API_BASE}/userspace/cloud-oauth/callback`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<UserCloudOAuthAccount>(response);
  },

  async disconnectUserCloudOAuth(accountId: string): Promise<DeleteUserspaceMountSourceResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/cloud-oauth/accounts/${encodeURIComponent(accountId)}`,
      {
        method: 'DELETE',
      },
    );
    return handleResponse<DeleteUserspaceMountSourceResponse>(response);
  },

  async listUserUserspaceMountSources(): Promise<UserspaceMountSource[]> {
    const response = await apiFetch(`${API_BASE}/userspace/user-mount-sources`);
    return handleResponse<UserspaceMountSource[]>(response);
  },

  async createUserUserspaceMountSource(
    request: CreateUserUserspaceMountSourceRequest,
  ): Promise<UserspaceMountSource> {
    const response = await apiFetch(`${API_BASE}/userspace/user-mount-sources`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<UserspaceMountSource>(response);
  },

  async updateUserUserspaceMountSource(
    mountSourceId: string,
    request: UpdateUserUserspaceMountSourceRequest,
  ): Promise<UserspaceMountSource> {
    const response = await apiFetch(
      `${API_BASE}/userspace/user-mount-sources/${encodeURIComponent(mountSourceId)}`,
      {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<UserspaceMountSource>(response);
  },

  async deleteUserUserspaceMountSource(
    mountSourceId: string,
  ): Promise<DeleteUserspaceMountSourceResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/user-mount-sources/${encodeURIComponent(mountSourceId)}`,
      {
        method: 'DELETE',
      },
    );
    return handleResponse<DeleteUserspaceMountSourceResponse>(response);
  },

  async browseUserUserspaceMountSource(
    mountSourceId: string,
    request: BrowseUserspaceMountSourceRequest,
  ): Promise<WorkspaceMountBrowseResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/user-mount-sources/${encodeURIComponent(mountSourceId)}/browse`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<WorkspaceMountBrowseResponse>(response);
  },

  // ── Workspace Mounts ────────────────────────────────────────────────

  async listWorkspaceMounts(workspaceId: string): Promise<WorkspaceMount[]> {
    const response = await apiFetch(`${API_BASE}/userspace/workspaces/${workspaceId}/mounts`);
    return handleResponse<WorkspaceMount[]>(response);
  },

  async listMountableSources(workspaceId: string): Promise<MountableSource[]> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/mountable-sources`,
    );
    return handleResponse<MountableSource[]>(response);
  },

  async browseWorkspaceMountSource(
    workspaceId: string,
    request: BrowseWorkspaceMountSourceRequest,
  ): Promise<WorkspaceMountBrowseResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/mounts/browse`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<WorkspaceMountBrowseResponse>(response);
  },

  async createWorkspaceMount(
    workspaceId: string,
    request: CreateWorkspaceMountRequest,
  ): Promise<WorkspaceMount> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/mounts`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
      'challenge',
    );
    requestRevalidationAfterChallenge401(response);
    return handleResponse<WorkspaceMount>(response);
  },

  async updateWorkspaceMount(
    workspaceId: string,
    mountId: string,
    request: UpdateWorkspaceMountRequest,
  ): Promise<WorkspaceMount> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/mounts/${encodeURIComponent(mountId)}`,
      {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<WorkspaceMount>(response);
  },

  async deleteWorkspaceMount(
    workspaceId: string,
    mountId: string,
  ): Promise<DeleteWorkspaceMountResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/mounts/${encodeURIComponent(mountId)}`,
      {
        method: 'DELETE',
      },
    );
    return handleResponse<DeleteWorkspaceMountResponse>(response);
  },

  async previewWorkspaceMountSync(
    workspaceId: string,
    mountId: string,
    request?: WorkspaceMountSyncPreviewRequest,
  ): Promise<WorkspaceMountSyncPreviewResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/mounts/${encodeURIComponent(mountId)}/sync-preview`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request ?? {}),
      },
      'challenge',
    );
    requestRevalidationAfterChallenge401(response);
    return handleResponse<WorkspaceMountSyncPreviewResponse>(response);
  },

  async syncWorkspaceMount(
    workspaceId: string,
    mountId: string,
    request?: WorkspaceMountSyncRequest,
  ): Promise<WorkspaceMountSyncResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/mounts/${encodeURIComponent(mountId)}/sync`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request ?? {}),
      },
    );
    return handleResponse<WorkspaceMountSyncResponse>(response);
  },

  async listUserSpaceFiles(
    workspaceId: string,
    options?: { includeDirs?: boolean },
  ): Promise<UserSpaceFileInfo[]> {
    const params = new URLSearchParams();
    if (options?.includeDirs) {
      params.set('include_dirs', 'true');
    }
    const query = params.toString();
    const querySuffix = query ? `?${query}` : '';
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/files${querySuffix}`,
    );
    const data = await handleResponse<UserSpaceFileInfo[]>(response);
    return data;
  },

  async getUserSpaceFile(workspaceId: string, filePath: string): Promise<UserSpaceFile> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/files/${encodeFilePath(filePath)}`,
    );
    return handleResponse<UserSpaceFile>(response);
  },

  async upsertUserSpaceFile(
    workspaceId: string,
    filePath: string,
    request: UpsertUserSpaceFileRequest,
  ): Promise<UserSpaceFile> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/files/${encodeFilePath(filePath)}`,
      {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<UserSpaceFile>(response);
  },

  async deleteUserSpaceFile(workspaceId: string, filePath: string): Promise<void> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/files/${encodeFilePath(filePath)}`,
      {
        method: 'DELETE',
      },
    );
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new ApiError(data.detail || 'Delete failed', response.status, data.detail);
    }
  },

  async getUserSpaceChangedFileState(workspaceId: string): Promise<UserSpaceChangedFileState> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/changed-file-state`,
    );
    return handleResponse<UserSpaceChangedFileState>(response);
  },

  async acknowledgeUserSpaceChangedFilePath(
    workspaceId: string,
    request: UserSpaceAcknowledgeChangedFilePathRequest,
  ): Promise<UserSpaceChangedFileState> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/changed-file-acknowledgements`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<UserSpaceChangedFileState>(response);
  },

  async clearUserSpaceChangedFileAcknowledgement(
    workspaceId: string,
    filePath: string,
  ): Promise<UserSpaceChangedFileState> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/changed-file-acknowledgements/${encodeFilePath(filePath)}`,
      {
        method: 'DELETE',
      },
    );
    return handleResponse<UserSpaceChangedFileState>(response);
  },

  async clearUserSpaceChangedFileAcknowledgements(
    workspaceId: string,
  ): Promise<UserSpaceChangedFileState> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/changed-file-acknowledgements`,
      {
        method: 'DELETE',
      },
    );
    return handleResponse<UserSpaceChangedFileState>(response);
  },

  async listUserSpaceSnapshots(workspaceId: string): Promise<UserSpaceSnapshot[]> {
    const response = await apiFetch(`${API_BASE}/userspace/workspaces/${workspaceId}/snapshots`);
    return handleResponse<UserSpaceSnapshot[]>(response);
  },

  async createUserSpaceSnapshot(
    workspaceId: string,
    request: CreateUserSpaceSnapshotRequest,
  ): Promise<UserSpaceSnapshot> {
    const response = await apiFetch(`${API_BASE}/userspace/workspaces/${workspaceId}/snapshots`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<UserSpaceSnapshot>(response);
  },

  async getUserSpaceSnapshotTimeline(workspaceId: string): Promise<UserSpaceSnapshotTimeline> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/snapshots/timeline`,
    );
    return handleResponse<UserSpaceSnapshotTimeline>(response);
  },

  async getUserSpaceSnapshotDiffSummary(
    workspaceId: string,
    snapshotId: string,
  ): Promise<UserSpaceSnapshotDiffSummary> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/snapshots/${snapshotId}/diff-summary`,
    );
    return handleResponse<UserSpaceSnapshotDiffSummary>(response);
  },

  async getUserSpaceSnapshotFileDiff(
    workspaceId: string,
    snapshotId: string,
    filePath: string,
  ): Promise<UserSpaceSnapshotFileDiff> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/snapshots/${snapshotId}/file-diff?file_path=${encodeURIComponent(filePath)}`,
    );
    return handleResponse<UserSpaceSnapshotFileDiff>(response);
  },

  async updateUserSpaceSnapshot(
    workspaceId: string,
    snapshotId: string,
    request: UpdateUserSpaceSnapshotRequest,
  ): Promise<UserSpaceSnapshot> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/snapshots/${snapshotId}`,
      {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<UserSpaceSnapshot>(response);
  },

  async restoreUserSpaceSnapshot(
    workspaceId: string,
    snapshotId: string,
  ): Promise<RestoreUserSpaceSnapshotResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/snapshots/${snapshotId}/restore`,
      {
        method: 'POST',
      },
    );
    return handleResponse<RestoreUserSpaceSnapshotResponse>(response);
  },

  async restorePreviousUserSpaceSnapshot(
    workspaceId: string,
  ): Promise<RestoreUserSpaceSnapshotResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/snapshots/previous`,
      {
        method: 'POST',
      },
    );
    return handleResponse<RestoreUserSpaceSnapshotResponse>(response);
  },

  async restoreNextUserSpaceSnapshot(
    workspaceId: string,
  ): Promise<RestoreUserSpaceSnapshotResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/snapshots/next`,
      {
        method: 'POST',
      },
    );
    return handleResponse<RestoreUserSpaceSnapshotResponse>(response);
  },

  async switchUserSpaceSnapshotBranch(
    workspaceId: string,
    request: SwitchUserSpaceSnapshotBranchRequest,
  ): Promise<UserSpaceSnapshotTimeline> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/snapshots/switch-branch`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<UserSpaceSnapshotTimeline>(response);
  },

  async createUserSpaceSnapshotBranch(
    workspaceId: string,
    request: CreateUserSpaceSnapshotBranchRequest,
  ): Promise<UserSpaceSnapshotTimeline> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/snapshots/create-branch`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<UserSpaceSnapshotTimeline>(response);
  },

  async promoteBranchToMain(
    workspaceId: string,
    request: PromoteUserSpaceSnapshotBranchRequest,
  ): Promise<UserSpaceSnapshotTimeline> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/snapshots/promote-branch`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<UserSpaceSnapshotTimeline>(response);
  },

  async deleteUserSpaceSnapshot(
    workspaceId: string,
    snapshotId: string,
  ): Promise<UserSpaceSnapshotTimeline> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/snapshots/${snapshotId}`,
      {
        method: 'DELETE',
      },
    );
    return handleResponse<UserSpaceSnapshotTimeline>(response);
  },

  async executeWorkspaceComponent(
    workspaceId: string,
    request: ExecuteComponentRequest,
  ): Promise<ExecuteComponentResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/execute-component`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<ExecuteComponentResponse>(response);
  },

  async execWorkspaceCommand(
    workspaceId: string,
    command: string,
    timeoutSeconds = 30,
    cwd?: string,
  ): Promise<Record<string, unknown>> {
    const response = await apiFetch(`${API_BASE}/userspace/workspaces/${workspaceId}/exec`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ command, timeout_seconds: timeoutSeconds, cwd }),
    });
    return handleResponse<Record<string, unknown>>(response);
  },

  async retryTerminalToolCall(
    conversationId: string,
    request: import('@/types').RetryTerminalToolRequest,
    workspaceId?: string,
  ): Promise<import('@/types').RetryTerminalToolResponse> {
    const suffix = workspaceId ? `?workspace_id=${encodeURIComponent(workspaceId)}` : '';
    const response = await apiFetch(
      `${API_BASE}/conversations/${conversationId}/retry-terminal-tool${suffix}`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<import('@/types').RetryTerminalToolResponse>(response);
  },

  async retryVisualization(
    conversationId: string,
    request: import('@/types').RetryVisualizationRequest,
    workspaceId?: string,
  ): Promise<import('@/types').RetryVisualizationResponse> {
    const suffix = workspaceId ? `?workspace_id=${encodeURIComponent(workspaceId)}` : '';
    const response = await apiFetch(
      `${API_BASE}/conversations/${conversationId}/retry-visualization${suffix}`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<import('@/types').RetryVisualizationResponse>(response);
  },

  async refreshLiveVisualization(
    conversationId: string,
    request: import('@/types').RefreshLiveVisualizationRequest,
    workspaceId?: string,
  ): Promise<import('@/types').RefreshLiveVisualizationResponse> {
    const suffix = workspaceId ? `?workspace_id=${encodeURIComponent(workspaceId)}` : '';
    const response = await apiFetch(
      `${API_BASE}/conversations/${conversationId}/visualizations/refresh-live-data${suffix}`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<import('@/types').RefreshLiveVisualizationResponse>(response);
  },

  /** Persist user-edited markup for an inline html component as a new visualization version. */
  async updateHtmlComponent(
    conversationId: string,
    request: import('@/types').UpdateHtmlComponentRequest,
    workspaceId?: string,
  ): Promise<import('@/types').RefreshLiveVisualizationResponse> {
    const suffix = workspaceId ? `?workspace_id=${encodeURIComponent(workspaceId)}` : '';
    const response = await apiFetch(
      `${API_BASE}/conversations/${conversationId}/visualizations/html-component${suffix}`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<import('@/types').RefreshLiveVisualizationResponse>(response);
  },

  async createConversationExport(
    conversationId: string,
    request: import('@/types').CreateConversationExportRequest,
    workspaceId?: string,
  ): Promise<import('@/types').CreateConversationExportResponse> {
    const suffix = workspaceId ? `?workspace_id=${encodeURIComponent(workspaceId)}` : '';
    const response = await apiFetch(
      `${API_BASE}/conversations/${conversationId}/exports${suffix}`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<import('@/types').CreateConversationExportResponse>(response);
  },

  async downloadConversationExport(
    conversationId: string,
    request: import('@/types').CreateConversationExportRequest,
    workspaceId?: string,
  ): Promise<void> {
    const exportInfo = await this.createConversationExport(conversationId, request, workspaceId);
    const response = await apiFetch(exportInfo.download_url);
    await downloadBlobResponse(response, exportInfo.filename, 'Failed to download export');
  },

  async listVisualizationBranches(
    conversationId: string,
    request: import('@/types').RefreshLiveVisualizationRequest,
    workspaceId?: string,
  ): Promise<import('@/types').ListVisualizationBranchesResponse> {
    const params = new URLSearchParams({
      tool_type: request.tool_type,
      event_index: String(request.event_index),
    });
    if (request.message_id) params.set('message_id', request.message_id);
    if (typeof request.message_index === 'number')
      params.set('message_index', String(request.message_index));
    if (workspaceId) params.set('workspace_id', workspaceId);
    const response = await apiFetch(
      `${API_BASE}/conversations/${conversationId}/visualizations/branches?${params.toString()}`,
    );
    return handleResponse<import('@/types').ListVisualizationBranchesResponse>(response);
  },

  async switchVisualizationBranch(
    conversationId: string,
    request: import('@/types').SwitchVisualizationBranchRequest,
    workspaceId?: string,
  ): Promise<import('@/types').SwitchVisualizationBranchResponse> {
    const suffix = workspaceId ? `?workspace_id=${encodeURIComponent(workspaceId)}` : '';
    const response = await apiFetch(
      `${API_BASE}/conversations/${conversationId}/visualizations/branches/switch${suffix}`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<import('@/types').SwitchVisualizationBranchResponse>(response);
  },

  async getWorkspaceAgentAccess(workspaceId: string): Promise<WorkspaceAgentAccessStatus> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/agent-access`,
      { cache: 'no-store' },
    );
    return handleResponse<WorkspaceAgentAccessStatus>(response);
  },

  async enableWorkspaceAgentAccess(
    workspaceId: string,
    allowTaskSubmission = true,
    allowRuntimeRestart = false,
  ): Promise<WorkspaceAgentAccessStatus> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/agent-access/enable`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          allow_task_submission: allowTaskSubmission,
          allow_runtime_restart: allowRuntimeRestart,
        }),
      },
    );
    return handleResponse<WorkspaceAgentAccessStatus>(response);
  },

  async getOpenRouterCreditStatus(): Promise<import('@/types').OpenRouterCreditStatus> {
    const response = await apiFetch(`${API_BASE}/settings/openrouter-credits`, {
      cache: 'no-store',
    });
    return handleResponse<import('@/types').OpenRouterCreditStatus>(response);
  },

  async getMountHealth(): Promise<import('@/types').MountHealthStatus> {
    const response = await apiFetch(`${API_BASE}/system/mount-health`, { cache: 'no-store' });
    return handleResponse<import('@/types').MountHealthStatus>(response);
  },

  async recheckMountHealth(): Promise<import('@/types').MountHealthStatus> {
    const response = await apiFetch(`${API_BASE}/system/mount-health/recheck`, {
      method: 'POST',
    });
    return handleResponse<import('@/types').MountHealthStatus>(response);
  },

  async disableWorkspaceAgentAccess(workspaceId: string): Promise<WorkspaceAgentAccessStatus> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/agent-access/disable`,
      { method: 'POST' },
    );
    return handleResponse<WorkspaceAgentAccessStatus>(response);
  },

  async rotateWorkspaceAgentAccess(workspaceId: string): Promise<WorkspaceAgentAccessStatus> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/agent-access/rotate`,
      { method: 'POST' },
    );
    return handleResponse<WorkspaceAgentAccessStatus>(response);
  },

  async getWorkspaceExternalApiManifest(
    workspaceId: string,
  ): Promise<WorkspaceExternalApiManifestResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/external-api/manifest`,
      { cache: 'no-store' },
    );
    return handleResponse<WorkspaceExternalApiManifestResponse>(response);
  },

  async listWorkspaceExternalApiEndpoints(
    workspaceId: string,
  ): Promise<WorkspaceExternalApiEndpointListResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/external-api/endpoints`,
      { cache: 'no-store' },
    );
    return handleResponse<WorkspaceExternalApiEndpointListResponse>(response);
  },

  async createWorkspaceExternalApiEndpoint(
    workspaceId: string,
    key: string,
  ): Promise<WorkspaceExternalApiEndpointItem> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/external-api/endpoints/${encodeURIComponent(key)}/publish`,
      { method: 'POST' },
    );
    return handleResponse<WorkspaceExternalApiEndpointItem>(response);
  },

  async deleteWorkspaceExternalApiEndpoint(
    workspaceId: string,
    endpointId: string,
  ): Promise<WorkspaceExternalApiEndpointItem> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/external-api/endpoints/${encodeURIComponent(endpointId)}`,
      { method: 'DELETE' },
    );
    return handleResponse<WorkspaceExternalApiEndpointItem>(response);
  },

  async listWorkspaceExternalApiCredentials(
    workspaceId: string,
  ): Promise<WorkspaceExternalApiCredentialListResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/external-api/credentials`,
      { cache: 'no-store' },
    );
    return handleResponse<WorkspaceExternalApiCredentialListResponse>(response);
  },

  async createWorkspaceExternalApiCredential(
    workspaceId: string,
    request: CreateWorkspaceExternalApiCredentialRequest,
  ): Promise<WorkspaceExternalApiCredentialSecretResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/external-api/credentials`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<WorkspaceExternalApiCredentialSecretResponse>(response);
  },

  async rotateWorkspaceExternalApiCredential(
    workspaceId: string,
    credentialId: string,
  ): Promise<WorkspaceExternalApiCredentialSecretResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/external-api/credentials/${encodeURIComponent(credentialId)}/rotate`,
      { method: 'POST' },
    );
    return handleResponse<WorkspaceExternalApiCredentialSecretResponse>(response);
  },

  async revokeWorkspaceExternalApiCredential(
    workspaceId: string,
    credentialId: string,
  ): Promise<WorkspaceExternalApiCredentialItem> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/external-api/credentials/${encodeURIComponent(credentialId)}`,
      { method: 'DELETE' },
    );
    return handleResponse<WorkspaceExternalApiCredentialItem>(response);
  },

  async deleteWorkspaceExternalApiCredential(
    workspaceId: string,
    credentialId: string,
  ): Promise<void> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/external-api/credentials/${encodeURIComponent(credentialId)}/record`,
      { method: 'DELETE' },
    );
    if (response.status === 204) {
      return;
    }
    await handleResponse<Record<string, never>>(response);
  },

  async listWorkspaceExternalApiRequests(
    workspaceId: string,
  ): Promise<WorkspaceExternalApiRequestHistoryResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/external-api/requests`,
      { cache: 'no-store' },
    );
    return handleResponse<WorkspaceExternalApiRequestHistoryResponse>(response);
  },

  async listUserSpaceWorkspaceShareLinks(
    workspaceId: string,
  ): Promise<UserSpaceWorkspaceShareLinkListResponse> {
    const response = await apiFetch(`${API_BASE}/userspace/workspaces/${workspaceId}/share-links`);
    return handleResponse<UserSpaceWorkspaceShareLinkListResponse>(response);
  },

  subscribeUserSpaceWorkspaceShareLinkAnalytics(workspaceId: string): EventSource {
    return new EventSource(
      `${API_BASE}/userspace/workspaces/${encodeURIComponent(workspaceId)}/share-links/events`,
      { withCredentials: true },
    );
  },

  async createUserSpaceWorkspaceShareLink(
    workspaceId: string,
    request: CreateWorkspaceShareLinkRequest = {},
  ): Promise<UserSpaceWorkspaceShareLink> {
    const response = await apiFetch(`${API_BASE}/userspace/workspaces/${workspaceId}/share-links`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<UserSpaceWorkspaceShareLink>(response);
  },

  async getUserSpaceWorkspaceShareLinkStatus(
    workspaceId: string,
  ): Promise<UserSpaceWorkspaceShareLinkStatus> {
    const response = await apiFetch(`${API_BASE}/userspace/workspaces/${workspaceId}/share-link`);
    return handleResponse<UserSpaceWorkspaceShareLinkStatus>(response);
  },

  async deleteUserSpaceWorkspaceShareLink(workspaceId: string, shareId: string): Promise<void> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/share-links/${shareId}`,
      {
        method: 'DELETE',
      },
    );
    if (!response.ok) {
      await handleResponse<unknown>(response);
    }
  },

  async updateUserSpaceWorkspaceShareLinkLabel(
    workspaceId: string,
    shareId: string,
    request: UpdateWorkspaceShareLinkRequest,
  ): Promise<UserSpaceWorkspaceShareLinkStatus> {
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/share-links/${shareId}`,
      {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<UserSpaceWorkspaceShareLinkStatus>(response);
  },

  async updateUserSpaceWorkspaceShareSlug(
    workspaceId: string,
    shareIdOrSlug: string,
    slug?: string,
  ): Promise<UserSpaceWorkspaceShareLinkStatus> {
    let resolvedShareId: string;
    let resolvedSlug: string;
    if (slug === undefined) {
      const status = await this.getUserSpaceWorkspaceShareLinkStatus(workspaceId);
      if (!status.id) {
        throw new Error('No share link available to update');
      }
      resolvedShareId = status.id;
      resolvedSlug = shareIdOrSlug;
    } else {
      resolvedShareId = shareIdOrSlug;
      resolvedSlug = slug;
    }
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/share-links/${resolvedShareId}/slug`,
      {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ slug: resolvedSlug }),
      },
    );
    return handleResponse<UserSpaceWorkspaceShareLinkStatus>(response);
  },

  async checkUserSpaceWorkspaceShareSlugAvailability(
    workspaceId: string,
    slug: string,
    shareId?: string,
  ): Promise<WorkspaceShareSlugAvailabilityResponse> {
    const params = new URLSearchParams({ slug });
    if (shareId) params.set('share_id', shareId);
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/share-links/availability?${params.toString()}`,
    );
    return handleResponse<WorkspaceShareSlugAvailabilityResponse>(response);
  },

  async updateUserSpaceWorkspaceShareAccess(
    workspaceId: string,
    shareIdOrRequest: string | UpdateUserSpaceWorkspaceShareAccessRequest,
    request?: UpdateUserSpaceWorkspaceShareAccessRequest,
  ): Promise<UserSpaceWorkspaceShareLinkStatus> {
    let resolvedShareId: string;
    let resolvedRequest: UpdateUserSpaceWorkspaceShareAccessRequest;
    if (typeof shareIdOrRequest === 'string') {
      resolvedShareId = shareIdOrRequest;
      resolvedRequest = request as UpdateUserSpaceWorkspaceShareAccessRequest;
    } else {
      const status = await this.getUserSpaceWorkspaceShareLinkStatus(workspaceId);
      if (!status.id) {
        throw new Error('No share link available to update');
      }
      resolvedShareId = status.id;
      resolvedRequest = shareIdOrRequest;
    }
    const response = await apiFetch(
      `${API_BASE}/userspace/workspaces/${workspaceId}/share-links/${resolvedShareId}/access`,
      {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(resolvedRequest),
      },
    );
    return handleResponse<UserSpaceWorkspaceShareLinkStatus>(response);
  },

  async listConversationShareLinks(
    conversationId: string,
  ): Promise<ConversationShareLinkListResponse> {
    const response = await apiFetch(`${API_BASE}/conversations/${conversationId}/share-links`);
    return handleResponse<ConversationShareLinkListResponse>(response);
  },

  // Backward-compat helpers operating on the primary (oldest) share link.
  async getConversationShareLinkStatus(
    conversationId: string,
  ): Promise<ConversationShareLinkStatus> {
    const list = await this.listConversationShareLinks(conversationId);
    if (list.links.length > 0) {
      return list.links[0];
    }
    return {
      id: '',
      conversation_id: conversationId,
      has_share_link: false,
      owner_username: list.owner_username,
      share_slug: null,
      share_token: null,
      share_url: null,
      anonymous_share_url: null,
      created_at: null,
      public_hit_count: 0,
      last_public_hit_at: null,
      share_access_mode: 'token',
      selected_user_ids: [],
      selected_ldap_groups: [],
      has_password: false,
      granted_role: 'viewer',
      active_share_style: 'named',
    };
  },

  subscribeConversationShareLinkAnalytics(conversationId: string): EventSource {
    return new EventSource(
      `${API_BASE}/conversations/${encodeURIComponent(conversationId)}/share-links/events`,
      { withCredentials: true },
    );
  },

  async createConversationShareLink(
    conversationId: string,
    request: CreateConversationShareLinkRequest = {},
  ): Promise<ConversationShareLink> {
    const response = await apiFetch(`${API_BASE}/conversations/${conversationId}/share-links`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(request),
    });
    return handleResponse<ConversationShareLink>(response);
  },

  async deleteConversationShareLink(conversationId: string, shareId: string): Promise<void> {
    const response = await apiFetch(
      `${API_BASE}/conversations/${conversationId}/share-links/${shareId}`,
      {
        method: 'DELETE',
      },
    );
    if (!response.ok) {
      await handleResponse<unknown>(response);
    }
  },

  async updateConversationShareLinkMetadata(
    conversationId: string,
    shareId: string,
    request: UpdateConversationShareLinkRequest,
  ): Promise<ConversationShareLinkStatus> {
    const response = await apiFetch(
      `${API_BASE}/conversations/${conversationId}/share-links/${shareId}`,
      {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<ConversationShareLinkStatus>(response);
  },

  async updateConversationShareSlug(
    conversationId: string,
    shareIdOrSlug: string,
    slug?: string,
  ): Promise<ConversationShareLinkStatus> {
    // Backward compatible: if called with two args, resolve primary share id.
    let resolvedShareId: string;
    let resolvedSlug: string;
    if (slug === undefined) {
      const status = await this.getConversationShareLinkStatus(conversationId);
      if (!status.id) {
        throw new Error('No share link available to update');
      }
      resolvedShareId = status.id;
      resolvedSlug = shareIdOrSlug;
    } else {
      resolvedShareId = shareIdOrSlug;
      resolvedSlug = slug;
    }
    const response = await apiFetch(
      `${API_BASE}/conversations/${conversationId}/share-links/${resolvedShareId}/slug`,
      {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ slug: resolvedSlug }),
      },
    );
    return handleResponse<ConversationShareLinkStatus>(response);
  },

  async checkConversationShareSlugAvailability(
    conversationId: string,
    slug: string,
    shareId?: string,
  ): Promise<ConversationShareSlugAvailabilityResponse> {
    const params = new URLSearchParams({ slug });
    if (shareId) params.set('share_id', shareId);
    const response = await apiFetch(
      `${API_BASE}/conversations/${conversationId}/share-links/availability?${params.toString()}`,
    );
    return handleResponse<ConversationShareSlugAvailabilityResponse>(response);
  },

  async updateConversationShareAccess(
    conversationId: string,
    shareIdOrRequest: string | UpdateConversationShareAccessRequest,
    request?: UpdateConversationShareAccessRequest,
  ): Promise<ConversationShareLinkStatus> {
    let resolvedShareId: string;
    let resolvedRequest: UpdateConversationShareAccessRequest;
    if (typeof shareIdOrRequest === 'string') {
      resolvedShareId = shareIdOrRequest;
      resolvedRequest = request as UpdateConversationShareAccessRequest;
    } else {
      const status = await this.getConversationShareLinkStatus(conversationId);
      if (!status.id) {
        throw new Error('No share link available to update');
      }
      resolvedShareId = status.id;
      resolvedRequest = shareIdOrRequest;
    }
    const response = await apiFetch(
      `${API_BASE}/conversations/${conversationId}/share-links/${resolvedShareId}/access`,
      {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(resolvedRequest),
      },
    );
    return handleResponse<ConversationShareLinkStatus>(response);
  },

  async resolvePublicShareTarget(shareToken: string): Promise<PublicShareTargetResponse> {
    const response = await apiFetch(
      `${API_BASE}/public-shares/${encodeURIComponent(shareToken)}/target`,
      {},
      'public',
    );
    return handleResponse<PublicShareTargetResponse>(response);
  },

  async resolvePublicShareTargetBySlug(
    ownerUsername: string,
    shareSlug: string,
  ): Promise<PublicShareTargetResponse> {
    const response = await apiFetch(
      `${API_BASE}/public-shares/${encodeURIComponent(ownerUsername)}/${encodeURIComponent(shareSlug)}/target`,
      {},
      'public',
    );
    return handleResponse<PublicShareTargetResponse>(response);
  },

  async getSharedConversation(
    shareToken: string,
    password?: string,
  ): Promise<SharedConversationResponse> {
    const suffix = password ? `?password=${encodeURIComponent(password)}` : '';
    const response = await apiFetch(
      `${API_BASE}/shared-conversations/${encodeURIComponent(shareToken)}${suffix}`,
      {},
      'public',
    );
    return handleResponse<SharedConversationResponse>(response);
  },

  async getSharedConversationBySlug(
    ownerUsername: string,
    shareSlug: string,
    password?: string,
  ): Promise<SharedConversationResponse> {
    const suffix = password ? `?password=${encodeURIComponent(password)}` : '';
    const response = await apiFetch(
      `${API_BASE}/shared-conversations/${encodeURIComponent(ownerUsername)}/${encodeURIComponent(shareSlug)}${suffix}`,
      {},
      'public',
    );
    return handleResponse<SharedConversationResponse>(response);
  },

  getSharedConversationEventsUrl(shareToken: string, password?: string): string {
    const suffix = password ? `?password=${encodeURIComponent(password)}` : '';
    return `${API_BASE}/shared-conversations/${encodeURIComponent(shareToken)}/events${suffix}`;
  },

  getSharedConversationEventsUrlBySlug(
    ownerUsername: string,
    shareSlug: string,
    password?: string,
  ): string {
    const suffix = password ? `?password=${encodeURIComponent(password)}` : '';
    return `${API_BASE}/shared-conversations/${encodeURIComponent(ownerUsername)}/${encodeURIComponent(shareSlug)}/events${suffix}`;
  },

  async joinSharedConversation(
    shareToken: string,
    password?: string,
  ): Promise<SharedConversationResponse> {
    const suffix = password ? `?password=${encodeURIComponent(password)}` : '';
    const response = await apiFetch(
      `${API_BASE}/shared-conversations/${encodeURIComponent(shareToken)}/join${suffix}`,
      {
        method: 'POST',
      },
      'challenge',
    );
    requestRevalidationAfterChallenge401(response);
    return handleResponse<SharedConversationResponse>(response);
  },

  async joinSharedConversationBySlug(
    ownerUsername: string,
    shareSlug: string,
    password?: string,
  ): Promise<SharedConversationResponse> {
    const suffix = password ? `?password=${encodeURIComponent(password)}` : '';
    const response = await apiFetch(
      `${API_BASE}/shared-conversations/${encodeURIComponent(ownerUsername)}/${encodeURIComponent(shareSlug)}/join${suffix}`,
      {
        method: 'POST',
      },
      'challenge',
    );
    requestRevalidationAfterChallenge401(response);
    return handleResponse<SharedConversationResponse>(response);
  },

  async sendSharedConversationMessage(
    shareToken: string,
    request: SendMessageRequest,
    password?: string,
  ): Promise<{
    message: ChatMessage;
    conversation: Conversation;
    task?: import('@/types').ChatTask | null;
  }> {
    const suffix = password ? `?password=${encodeURIComponent(password)}` : '';
    const response = await apiFetch(
      `${API_BASE}/shared-conversations/${encodeURIComponent(shareToken)}/messages${suffix}`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(withClientClock(request)),
      },
      'public',
    );
    return handleResponse<{
      message: ChatMessage;
      conversation: Conversation;
      task?: import('@/types').ChatTask | null;
    }>(response);
  },

  async sendSharedConversationMessageBySlug(
    ownerUsername: string,
    shareSlug: string,
    request: SendMessageRequest,
    password?: string,
  ): Promise<{
    message: ChatMessage;
    conversation: Conversation;
    task?: import('@/types').ChatTask | null;
  }> {
    const suffix = password ? `?password=${encodeURIComponent(password)}` : '';
    const response = await apiFetch(
      `${API_BASE}/shared-conversations/${encodeURIComponent(ownerUsername)}/${encodeURIComponent(shareSlug)}/messages${suffix}`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(withClientClock(request)),
      },
      'public',
    );
    return handleResponse<{
      message: ChatMessage;
      conversation: Conversation;
      task?: import('@/types').ChatTask | null;
    }>(response);
  },

  async executeUserSpaceSharedComponent(
    shareToken: string,
    request: ExecuteComponentRequest,
  ): Promise<ExecuteComponentResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/shared/${encodeURIComponent(shareToken)}/execute-component`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
      'public',
    );
    return handleResponse<ExecuteComponentResponse>(response);
  },

  async executeUserSpaceSharedComponentBySlug(
    ownerUsername: string,
    shareSlug: string,
    request: ExecuteComponentRequest,
  ): Promise<ExecuteComponentResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/shared/${encodeURIComponent(ownerUsername)}/${encodeURIComponent(shareSlug)}/execute-component`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
      'public',
    );
    return handleResponse<ExecuteComponentResponse>(response);
  },

  async getUserSpaceRuntimeSession(workspaceId: string): Promise<UserSpaceRuntimeSessionResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/runtime/workspaces/${workspaceId}/session`,
    );
    return handleResponse<UserSpaceRuntimeSessionResponse>(response);
  },

  async startUserSpaceRuntimeSession(workspaceId: string): Promise<UserSpaceRuntimeActionResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/runtime/workspaces/${workspaceId}/session/start`,
      {
        method: 'POST',
      },
    );
    return handleResponse<UserSpaceRuntimeActionResponse>(response);
  },

  async stopUserSpaceRuntimeSession(workspaceId: string): Promise<UserSpaceRuntimeActionResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/runtime/workspaces/${workspaceId}/session/stop`,
      {
        method: 'POST',
      },
    );
    return handleResponse<UserSpaceRuntimeActionResponse>(response);
  },

  async getUserSpaceRuntimeDevserverStatus(
    workspaceId: string,
  ): Promise<UserSpaceRuntimeStatusResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/runtime/workspaces/${workspaceId}/devserver/status`,
    );
    return handleResponse<UserSpaceRuntimeStatusResponse>(response);
  },

  async getUserSpaceWorkspaceTabState(
    workspaceId: string,
    selectedConversationId?: string | null,
    includeSelectedConversation: boolean = true,
  ): Promise<UserSpaceWorkspaceTabStateResponse> {
    const params = new URLSearchParams();
    if (selectedConversationId) {
      params.set('selected_conversation_id', selectedConversationId);
    }
    if (includeSelectedConversation === false) {
      params.set('include_selected_conversation', 'false');
    }
    const queryString = params.toString();
    const response = await apiFetch(
      `${API_BASE}/userspace/runtime/workspaces/${workspaceId}/tab-state${queryString ? `?${queryString}` : ''}`,
    );
    return handleResponse<UserSpaceWorkspaceTabStateResponse>(response);
  },

  async getUserSpaceBridgeCredentialStatus(workspaceId: string): Promise<UserSpaceBridgeStatus> {
    const response = await apiFetch(
      `${API_BASE}/userspace/runtime/workspaces/${encodeURIComponent(workspaceId)}/bridge-credentials/status`,
    );
    return handleResponse<UserSpaceBridgeStatus>(response);
  },

  async refreshUserSpaceBridgeCredentials(workspaceId: string): Promise<UserSpaceBridgeStatus> {
    const response = await apiFetch(
      `${API_BASE}/userspace/runtime/workspaces/${encodeURIComponent(workspaceId)}/bridge-credentials/refresh`,
      {
        method: 'POST',
      },
    );
    return handleResponse<UserSpaceBridgeStatus>(response);
  },

  async restartUserSpaceRuntimeDevserver(
    workspaceId: string,
  ): Promise<UserSpaceRuntimeActionResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/runtime/workspaces/${workspaceId}/devserver/restart`,
      {
        method: 'POST',
      },
    );
    return handleResponse<UserSpaceRuntimeActionResponse>(response);
  },

  async refreshUserSpaceRuntimeMount(
    workspaceId: string,
    mountId: string,
  ): Promise<UserSpaceRuntimeActionResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/runtime/workspaces/${workspaceId}/mounts/${mountId}/refresh`,
      {
        method: 'POST',
      },
    );
    return handleResponse<UserSpaceRuntimeActionResponse>(response);
  },

  /**
   * Subscribe to workspace change events via SSE.
   * Returns an EventSource that emits 'message' events with JSON payload
   * at minimum { generation: number } and optionally { event_type, runtime }.
   */
  subscribeWorkspaceEvents(workspaceId: string, afterGeneration: number = 0): EventSource {
    const url = `${API_BASE}/userspace/runtime/workspaces/${encodeURIComponent(workspaceId)}/events?after=${afterGeneration}`;
    return new EventSource(url, { withCredentials: true });
  },

  async issueUserSpaceCapabilityToken(
    workspaceId: string,
    capabilities: string[],
    sessionId?: string,
  ): Promise<UserSpaceCapabilityTokenResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/runtime/workspaces/${workspaceId}/capability-token`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ capabilities, session_id: sessionId }),
      },
    );
    return handleResponse<UserSpaceCapabilityTokenResponse>(response);
  },

  async authorizeUserSpaceBrowserSurfaces(
    workspaceId: string,
    surfaces: UserSpaceBrowserSurface[],
  ): Promise<UserSpaceBrowserAuthResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/runtime/workspaces/${workspaceId}/browser-auth`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ surfaces }),
      },
    );
    return handleResponse<UserSpaceBrowserAuthResponse>(response);
  },

  async launchUserSpacePreview(
    workspaceId: string,
    request: UserSpacePreviewLaunchRequest,
  ): Promise<UserSpacePreviewLaunchResponse> {
    const response = await apiFetch(
      `${API_BASE}/userspace/runtime/workspaces/${workspaceId}/preview-launch`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request),
      },
    );
    return handleResponse<UserSpacePreviewLaunchResponse>(response);
  },

  getUserSpaceWorkspacePreviewEntryUrl(
    workspaceId: string,
    options?: { path?: string; autoStart?: boolean },
  ): string {
    const params = new URLSearchParams();
    params.set('path', options?.path ?? '/');
    if (options?.autoStart) {
      params.set('auto_start', 'true');
    }
    return `${API_BASE}/userspace/runtime/workspaces/${encodeURIComponent(workspaceId)}/preview-entry?${params.toString()}`;
  },

  async launchUserSpaceSharedPreview(
    shareToken: string,
    request: UserSpacePreviewLaunchRequest,
    password?: string,
  ): Promise<UserSpacePreviewLaunchResponse> {
    const headers: Record<string, string> = { 'Content-Type': 'application/json' };
    if (password) {
      headers['X-UserSpace-Share-Password'] = password;
    }
    const response = await apiFetch(
      `${API_BASE}/userspace/shared/${encodeURIComponent(shareToken)}/preview-launch`,
      {
        method: 'POST',
        headers,
        body: JSON.stringify(request),
      },
      'public',
    );
    return handleResponse<UserSpacePreviewLaunchResponse>(response);
  },

  async launchUserSpaceSharedPreviewBySlug(
    ownerUsername: string,
    shareSlug: string,
    request: UserSpacePreviewLaunchRequest,
    password?: string,
  ): Promise<UserSpacePreviewLaunchResponse> {
    const headers: Record<string, string> = { 'Content-Type': 'application/json' };
    if (password) {
      headers['X-UserSpace-Share-Password'] = password;
    }
    const response = await apiFetch(
      `${API_BASE}/userspace/shared/${encodeURIComponent(ownerUsername)}/${encodeURIComponent(shareSlug)}/preview-launch`,
      {
        method: 'POST',
        headers,
        body: JSON.stringify(request),
      },
      'public',
    );
    return handleResponse<UserSpacePreviewLaunchResponse>(response);
  },

  getUserSpaceCollabWebSocketUrl(workspaceId: string, filePath: string): string {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const encodedPath = encodeFilePath(filePath);
    return `${protocol}//${window.location.host}${API_BASE}/userspace/collab/workspaces/${encodeURIComponent(workspaceId)}/files/${encodedPath}`;
  },

  getUserSpaceRuntimePtyWebSocketUrl(workspaceId: string): string {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    return `${protocol}//${window.location.host}${API_BASE}/userspace/runtime/workspaces/${encodeURIComponent(workspaceId)}/pty`;
  },

  async createUserSpaceCollabFile(
    workspaceId: string,
    filePath: string,
    content: string = '',
  ): Promise<{ success: boolean; workspace_id: string; file_path: string; version: number }> {
    const capability = await this.issueUserSpaceCapabilityToken(workspaceId, [
      'userspace.collab_mutate',
    ]);
    const response = await apiFetch(
      `${API_BASE}/userspace/collab/workspaces/${workspaceId}/files/create`,
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${capability.token}`,
        },
        body: JSON.stringify({ file_path: filePath, content }),
      },
    );
    return handleResponse(response);
  },

  async renameUserSpaceCollabFile(
    workspaceId: string,
    oldPath: string,
    newPath: string,
  ): Promise<{ old_path: string; new_path: string; success: boolean }> {
    const capability = await this.issueUserSpaceCapabilityToken(workspaceId, [
      'userspace.collab_mutate',
    ]);
    const response = await apiFetch(
      `${API_BASE}/userspace/collab/workspaces/${workspaceId}/files/rename`,
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${capability.token}`,
        },
        body: JSON.stringify({ old_path: oldPath, new_path: newPath }),
      },
    );
    return handleResponse(response);
  },

  async deleteUserSpaceCollabFile(
    workspaceId: string,
    filePath: string,
  ): Promise<{ file_path: string; success: boolean }> {
    const capability = await this.issueUserSpaceCapabilityToken(workspaceId, [
      'userspace.collab_mutate',
    ]);
    const response = await apiFetch(
      `${API_BASE}/userspace/collab/workspaces/${workspaceId}/files/delete`,
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${capability.token}`,
        },
        body: JSON.stringify({ file_path: filePath }),
      },
    );
    return handleResponse(response);
  },
};

// Docker discovery types
export interface DockerSSHConfig {
  docker_ssh_enabled?: boolean;
  docker_ssh_host?: string;
  docker_ssh_port?: number;
  docker_ssh_user?: string;
  docker_ssh_password?: string;
  docker_ssh_key_path?: string;
  docker_ssh_key_content?: string;
  docker_ssh_key_passphrase?: string;
  docker_ssh_public_key?: string;
}

export interface DockerNetwork {
  name: string;
  driver: string;
  scope: string;
  containers: string[];
}

export interface DockerContainer {
  name: string;
  image: string;
  status: string;
  networks: string[];
  has_odoo: boolean;
}

export interface DockerDiscoveryResponse {
  success: boolean;
  message: string;
  networks: DockerNetwork[];
  containers: DockerContainer[];
  current_network: string | null;
  current_container: string | null;
}

export { ApiError };
