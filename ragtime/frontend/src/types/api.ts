/**
 * API Types for Ragtime Indexer
 * These types mirror the Python Pydantic models in app/indexer/models.py
 */

import type { SolidworksConnectionConfig } from '../api/solidworks';

// =============================================================================
// Authentication Types
// =============================================================================

export type UserRole = 'user' | 'admin';
export type AuthProvider = 'ldap' | 'local' | 'local_managed';

export interface User {
  id: string;
  username: string;
  display_name: string | null;
  email: string | null;
  role: UserRole;
  auth_provider: AuthProvider;
  /** Per-user app theme pack id; null/undefined means inherit the global default. */
  theme_pack?: string | null;
  role_manually_set?: boolean;
  source_provider?: AuthProvider | null;
  source_synced_at?: string | null;
  source_expires_at?: string | null;
  cached_groups?: string[];
  manual_group_ids?: string[];
  ldap_group_ids?: string[];
  /** Deprecated alias for manual_group_ids. */
  local_group_ids?: string[];
  mfa_enabled?: boolean;
  /** Enrolled factors when supplied by newer auth servers. */
  mfa_methods?: MfaMethod[];
  mfa_required?: boolean;
  recovery_codes_remaining?: number;
  /** Null inherits the server-wide Chat generation policy. */
  chat_enabled?: boolean | null;
  chat_enabled_effective?: boolean;
  /** Null inherits the server-wide User Space generation policy. */
  userspace_generation_enabled?: boolean | null;
  userspace_generation_enabled_effective?: boolean;
}

export interface UpdateUserGenerationPolicyRequest {
  chat_enabled?: boolean | null;
  userspace_generation_enabled?: boolean | null;
}

export type TotpPolicy = 'optional' | 'required_all' | 'required_admins_groups';

export type MfaMethod = 'totp' | 'webauthn';

export interface WebauthnCredentialSummary {
  id: string;
  name: string;
  created_at: string;
  last_used_at: string | null;
  transports: string[];
}

export interface WebauthnRegisterStartResponse {
  options: Record<string, unknown>;
  registration_token: string;
}

export interface WebauthnRegisterCompleteResponse {
  success: boolean;
  credential_id: string;
  name: string;
  recovery_codes?: string[];
}

export interface WebauthnAuthenticateStartResponse {
  options: Record<string, unknown>;
  authentication_token: string;
}

/** Minimal user info available to all authenticated users for member-picker purposes. */
export interface UserDirectoryEntry {
  id: string;
  username: string;
  display_name: string | null;
}

export interface WorkspaceDevelopmentCredential {
  id: string;
  workspace_id: string;
  user_id: string;
  name: string;
  scopes: string[];
  expires_at: string | null;
  revoked_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface WorkspaceDevelopmentCredentialSecretResponse extends WorkspaceDevelopmentCredential {
  token: string;
}

export interface AuthProviderConfig {
  local_users_enabled: boolean;
  ldap_lazy_sync_enabled: boolean;
  manual_role_override_wins: boolean;
  cache_ttl_minutes: number;
  totp_policy: TotpPolicy;
  totp_required_group_ids: string[];
  totp_remember_device_days: number;
  mfa_allowed_methods: MfaMethod[];
  mfa_default_method?: MfaMethod | null;
  web_session_hours: number | null;
  effective_web_session_hours: number;
  mcp_access_token_minutes: number;
  mcp_authorization_days: number;
}

export interface UpdateAuthProviderConfigRequest {
  local_users_enabled?: boolean;
  ldap_lazy_sync_enabled?: boolean;
  manual_role_override_wins?: boolean;
  cache_ttl_minutes?: number;
  totp_policy?: TotpPolicy;
  totp_required_group_ids?: string[];
  totp_remember_device_days?: number;
  mfa_allowed_methods?: MfaMethod[];
  mfa_default_method?: MfaMethod | null;
  web_session_hours?: number | null;
  mcp_access_token_minutes?: number;
  mcp_authorization_days?: number;
}

export interface LocalUserCreateRequest {
  username: string;
  password: string;
  display_name?: string | null;
  email?: string | null;
  role?: UserRole;
}

export interface LocalUserUpdateRequest {
  password?: string;
  /** Fresh admin security verification required when changing a password. */
  verification_token?: string;
  display_name?: string | null;
  email?: string | null;
  role?: UserRole;
}

export interface AuthGroup {
  id: string;
  key: string;
  display_name: string;
  description: string;
  provider: AuthProvider;
  source_id?: string | null;
  source_dn?: string | null;
  role?: UserRole | null;
  member_count: number;
  manual_member_count: number;
  ldap_member_count: number;
  member_previews: AuthGroupMemberPreview[];
  is_logon_group: boolean;
}

export interface AuthGroupMemberPreview {
  username: string;
  display_name: string;
}

export interface AuthGroupListResponse {
  groups: AuthGroup[];
}

export interface AuthGroupUpsertRequest {
  key?: string;
  display_name: string;
  description?: string;
  role?: UserRole | null;
  is_logon_group?: boolean;
}

export interface SetUserGroupsRequest {
  group_ids: string[];
}

export interface LdapUserSearchRequest {
  username: string;
}

export interface LdapUserTypeaheadRequest {
  query: string;
  limit?: number;
}

export interface LdapUserProfile {
  username: string;
  source_dn?: string | null;
  display_name?: string | null;
  email?: string | null;
  role: UserRole;
  groups: string[];
}

export interface LdapUserImportResponse {
  user: User;
}

export interface LdapUserTypeaheadResponse {
  users: LdapUserProfile[];
}

export interface LoginRequest {
  username?: string;
  password?: string;
  mfa_challenge_token?: string;
  totp_code?: string;
  remember_device?: boolean;
}

export interface LoginResponse {
  success: boolean;
  user_id?: string;
  username?: string;
  display_name?: string;
  email?: string;
  role: UserRole;
  error?: string;
  mfa_required?: boolean;
  mfa_enrollment_required?: boolean;
  mfa_challenge_token?: string | null;
  mfa_methods?: MfaMethod[];
  mfa_enroll_methods?: MfaMethod[];
  mfa_preferred_method?: MfaMethod | null;
}

export interface MfaEnrollStartResponse {
  secret: string;
  otpauth_uri: string;
  enrollment_token: string;
}

export interface MfaEnrollCompleteResponse {
  success: boolean;
  recovery_codes: string[];
  user?: User | null;
}

export interface RecoveryCodesResponse {
  recovery_codes: string[];
}

export interface MfaStatusResponse {
  enabled: boolean;
  required: boolean;
  recovery_codes_remaining: number;
  methods_enrolled?: MfaMethod[];
  allowed_methods?: MfaMethod[];
  webauthn_credential_count?: number;
  preferred_method?: MfaMethod | null;
  default_method?: MfaMethod | null;
}

export type RecoveryPassState = 'issued' | 'redeemed' | 'completed' | 'revoked' | 'expired';

export interface RecoveryPassStatus {
  id: string;
  status: RecoveryPassState;
  created_at: string;
  expires_at: string;
  redeemed_at: string | null;
  completed_at: string | null;
}

export interface AdminSecurityVerification {
  verification_token: string;
  expires_at: string;
}

export interface RecoveryPassRedeemResponse {
  recovery_token: string;
  expires_at: string;
  allowed_methods: MfaMethod[];
}

export interface RecoveryWebauthnStartResponse {
  options: Record<string, unknown>;
  registration_token: string;
}

export interface ModelPreferenceRequest {
  workspace_id?: string | null;
  default_chat_model?: string | null;
}

export interface ModelPreferenceResponse {
  user_default_chat_model?: string | null;
  workspace_id?: string | null;
  workspace_default_chat_model?: string | null;
  global_default_chat_model: string;
  effective_default_chat_model: string;
}

export type AuthMethodAvailability = 'available' | 'unavailable' | 'not_configured';

export interface AuthMethodStatus {
  key: string;
  label: string;
  configured: boolean;
  available: boolean;
  status: AuthMethodAvailability;
  detail?: string | null;
}

export interface AuthStatus {
  authenticated: boolean;
  ldap_configured: boolean;
  local_admin_enabled: boolean;
  debug_mode: boolean;
  debug_username?: string;
  debug_password?: string;
  debug_totp_code?: string | null;
  cookie_warning?: string;
  // Security status for UI banner
  api_key_configured: boolean;
  session_cookie_secure: boolean;
  allowed_origins_open: boolean; // True if ALLOWED_ORIGINS=*
  // True when RUNTIME_AUTH_TOKEN is missing, a generic default, or legacy vars are in use
  runtime_auth_token_warning?: boolean;
  auth_methods?: AuthMethodStatus[];
  server_name?: string;
  default_theme_pack?: string;
  authenticated_webgl_background_enabled?: boolean;
  chat_compaction_threshold_percent?: number;
  chat_auto_compaction_threshold_percent?: number;
  /** Effective current-user Chat generation capability. */
  chat_enabled: boolean;
  /** Effective current-user User Space generation capability. */
  userspace_generation_enabled: boolean;
}

// =============================================================================
// MCP Route Configuration Types
// =============================================================================

export interface McpRouteConfig {
  id: string;
  name: string;
  route_path: string;
  description: string;
  enabled: boolean;
  require_auth: boolean;
  has_password: boolean;
  auth_password?: string; // Decrypted password for admin display
  auth_client_id?: string;
  auth_method: 'password' | 'oauth2' | 'client_credentials';
  allowed_ldap_group: string | null;
  include_knowledge_search: boolean;
  include_git_history: boolean;
  selected_document_indexes: string[];
  selected_filesystem_indexes: string[];
  selected_schema_indexes: string[];
  tool_config_ids: string[];
  created_at: string;
  updated_at: string;
}

export interface CreateMcpRouteRequest {
  name: string;
  route_path: string;
  description?: string;
  require_auth?: boolean;
  auth_password?: string;
  auth_client_id?: string;
  auth_method?: 'password' | 'oauth2' | 'client_credentials';
  allowed_ldap_group?: string;
  include_knowledge_search?: boolean;
  include_git_history?: boolean;
  selected_document_indexes?: string[];
  selected_filesystem_indexes?: string[];
  selected_schema_indexes?: string[];
  tool_config_ids?: string[];
}

export interface UpdateMcpRouteRequest {
  name?: string;
  description?: string;
  enabled?: boolean;
  require_auth?: boolean;
  auth_password?: string;
  auth_client_id?: string;
  clear_password?: boolean;
  clear_auth_client_id?: boolean;
  auth_method?: 'password' | 'oauth2' | 'client_credentials';
  allowed_ldap_group?: string;
  clear_allowed_ldap_group?: boolean;
  include_knowledge_search?: boolean;
  include_git_history?: boolean;
  selected_document_indexes?: string[];
  selected_filesystem_indexes?: string[];
  selected_schema_indexes?: string[];
  tool_config_ids?: string[];
}

export interface McpRouteListResponse {
  routes: McpRouteConfig[];
  count: number;
}

// =============================================================================
// MCP Default Route Filter Types (LDAP group-based tool filtering)
// =============================================================================

export interface McpDefaultRouteFilter {
  id: string;
  name: string;
  description: string;
  enabled: boolean;
  priority: number;
  ldap_group_dn: string;
  include_knowledge_search: boolean;
  include_git_history: boolean;
  selected_document_indexes: string[];
  selected_filesystem_indexes: string[];
  selected_schema_indexes: string[];
  tool_config_ids: string[];
  created_at: string;
  updated_at: string;
}

export interface CreateMcpDefaultRouteFilterRequest {
  name: string;
  ldap_group_dn: string;
  description?: string;
  priority?: number;
  include_knowledge_search?: boolean;
  include_git_history?: boolean;
  selected_document_indexes?: string[];
  selected_filesystem_indexes?: string[];
  selected_schema_indexes?: string[];
  tool_config_ids?: string[];
}

export interface UpdateMcpDefaultRouteFilterRequest {
  name?: string;
  description?: string;
  enabled?: boolean;
  priority?: number;
  include_knowledge_search?: boolean;
  include_git_history?: boolean;
  selected_document_indexes?: string[];
  selected_filesystem_indexes?: string[];
  selected_schema_indexes?: string[];
  tool_config_ids?: string[];
}

export interface McpDefaultRouteFilterListResponse {
  filters: McpDefaultRouteFilter[];
  count: number;
}

// =============================================================================
// LDAP Configuration Types
// =============================================================================

export interface LdapConfig {
  server_url: string;
  bind_dn: string;
  allow_self_signed: boolean;
  base_dn: string;
  user_search_base: string;
  user_search_filter: string;
  admin_group_dns: string[];
  user_group_dns: string[];
  discovered_ous: string[];
  discovered_groups: LdapGroupSummary[];
}

export interface LdapGroupSummary {
  dn: string;
  name: string;
  display_name?: string | null;
  displayName?: string | null;
}

export interface LdapDiscoverRequest {
  server_url: string;
  bind_dn: string;
  bind_password: string;
  allow_self_signed?: boolean;
}

export interface LdapDiscoverResponse {
  success: boolean;
  base_dn?: string;
  user_ous: string[];
  groups: LdapGroupSummary[];
  error?: string;
}

export interface LdapBindDnLookupRequest {
  server_url: string;
  username: string;
  password: string;
}

export interface LdapBindDnLookupResponse {
  success: boolean;
  bind_dn?: string;
  display_name?: string;
  error?: string;
}

// =============================================================================
// Index Types
// =============================================================================

export type IndexStatus = 'pending' | 'processing' | 'completed' | 'failed' | 'interrupted';
export type IndexJobPhase =
  | 'preparing'
  | 'cloning'
  | 'scanning'
  | 'loading'
  | 'chunking'
  | 'embedding'
  | 'finalizing'
  | 'completed'
  | 'failed'
  | 'cancelled';
export type OcrMode = 'disabled' | 'tesseract' | 'vision';
export type OcrProvider =
  | 'ollama'
  | 'anthropic'
  | 'claude_code'
  | 'openai'
  | 'openai_codex'
  | 'openrouter'
  | 'omlx'
  | 'lmstudio'
  | 'llama_cpp';

export type SearchMode = 'hybrid' | 'text';

export interface IndexConfig {
  search_mode?: SearchMode | null;
  adopt_search_settings?: boolean;
  name: string;
  description?: string;
  file_patterns: string[];
  exclude_patterns: string[];
  chunk_size: number;
  chunk_overlap: number;
  max_file_size_kb?: number; // Max file size in KB (default 500)
  embedding_model?: string;
  vector_store_type?: VectorStoreType; // Vector store backend: faiss (default) or pgvector
  ocr_mode?: OcrMode; // OCR mode: disabled, tesseract, or vision
  ocr_provider?: OcrProvider | null; // Provider for semantic vision OCR
  ocr_vision_model?: string | null; // Vision model for OCR
  git_clone_timeout_minutes?: number; // Max time for git clone (default 5 min)
  git_history_depth?: number; // 1=shallow (default), 0=full history
  reindex_interval_hours?: number; // Hours between auto pull & re-index (0=manual)
  reindex_start_minute?: number | null;
  reindex_timezone?: string | null;
}

export interface IndexJob {
  id: string;
  name: string;
  status: IndexStatus;
  phase: IndexJobPhase;
  progress_percent: number;
  clone_progress?: number | null; // 0.0-1.0 git clone progress while cloning
  total_files: number;
  processed_files: number;
  total_chunks: number;
  processed_chunks: number;
  error_message: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
  vector_store_type?: VectorStoreType; // Vector store backend used
  warnings?: IndexingWarnings | null;
}

export interface IndexingWarnings {
  count: number;
  items: Array<{
    source: string;
    category: string;
  }>;
}

export type IndexResourceStage =
  | 'loading'
  | 'chunking'
  | 'embedding'
  | 'finalizing'
  | 'index_loading';
export type IndexResourceReason =
  | 'none'
  | 'memory_headroom'
  | 'memory_budget'
  | 'cpu_capacity'
  | 'provider_limit'
  | 'user_limit'
  | 'memory_pressure'
  | 'metrics_unavailable';

/** Cached, admin-only indexing scheduler telemetry. */
export interface IndexResourceStatus {
  sampled_at: string;
  stale: boolean;
  memory_source: 'cgroup_v2' | 'cgroup_v1' | 'system' | 'unavailable';
  system_available_bytes: number | null;
  container_limit_bytes: number | null;
  container_usage_bytes: number | null;
  application_rss_bytes: number | null;
  effective_budget_bytes: number;
  committed_bytes: number;
  effective_cpu_capacity: number;
  event_loop_lag_ms: number | null;
  worker_limit: number;
  worker_target: number;
  workers_active: number;
  workers_live: number;
  active_jobs: number;
  waiting_jobs: number;
  limiting_reason: IndexResourceReason;
  jobs: Array<{
    job_id: string;
    stage: IndexResourceStage;
    state: 'running' | 'waiting';
    reason: IndexResourceReason;
    committed_bytes: number;
  }>;
}

export interface IndexConfigSnapshot {
  search_mode?: SearchMode | null;
  file_patterns: string[];
  exclude_patterns: string[];
  chunk_size: number;
  chunk_overlap: number;
  max_file_size_kb: number;
  ocr_mode?: OcrMode; // OCR mode: disabled, tesseract, or vision
  ocr_provider?: OcrProvider | null; // Provider for semantic vision OCR
  ocr_vision_model?: string | null; // Vision model for OCR
  enable_ocr?: boolean; // Legacy - for backward compatibility
  git_clone_timeout_minutes?: number; // May be absent for older indexes
  git_history_depth?: number; // 1=shallow (default), 0=full history
  reindex_interval_hours?: number; // Hours between auto pull & re-index (0=manual)
  reindex_start_minute?: number | null;
  reindex_timezone?: string | null;
}

export interface IndexInfo {
  search_mode?: SearchMode | null;
  name: string; // Safe tool name (lowercase, alphanumeric with underscores)
  display_name: string | null; // Human-readable name for UI display
  path: string;
  size_mb: number;
  document_count: number;
  chunk_count: number; // Number of chunks/vectors for memory calculation
  description: string;
  enabled: boolean;
  search_weight: number; // 0.0-10.0, default 1.0
  source_type: 'upload' | 'git';
  source: string | null; // git URL or original filename
  git_branch: string | null; // branch for git sources
  has_stored_token: boolean; // True if a git token is stored for re-indexing
  config_snapshot: IndexConfigSnapshot | null; // Configuration used for indexing
  created_at: string | null;
  last_modified: string | null;
  // Git history info
  git_repo_size_mb: number | null; // Size of .git_repo directory (disk)
  has_git_history: boolean; // True if .git_repo exists with history
  // Vector store backend
  vector_store_type?: VectorStoreType; // faiss (default) or pgvector
  access_summary?: AccessSummaryMode | null;
}

export type GitWebhookDeliveryStatus =
  | 'pending'
  | 'processing'
  | 'completed'
  | 'failed'
  | 'skipped'
  | 'ignored';

export interface GitWebhookConfig {
  enabled: boolean;
  paused: boolean;
  webhook_url: string | null;
  provider: 'github' | 'gitlab' | 'generic';
  branch: string;
  created_at: string | null;
}

export interface GitWebhookEnableResponse extends GitWebhookConfig {
  secret: string | null;
}

export interface GitWebhookDelivery {
  id: string;
  event_name: string;
  branch: string | null;
  head_commit: string | null;
  status: GitWebhookDeliveryStatus;
  message: string | null;
  received_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface UpdateIndexConfigRequest {
  git_branch?: string;
  git_token?: string | null;
  file_patterns?: string[];
  exclude_patterns?: string[];
  chunk_size?: number;
  chunk_overlap?: number;
  max_file_size_kb?: number;
  ocr_mode?: OcrMode;
  ocr_provider?: OcrProvider | null;
  ocr_vision_model?: string | null;
  git_clone_timeout_minutes?: number;
  git_history_depth?: number;
  reindex_interval_hours?: number;
  reindex_start_minute?: number | null;
  reindex_timezone?: string | null;
}

export interface RenameIndexRequest {
  new_name: string;
}

export interface RenameIndexResponse {
  old_name: string;
  new_name: string; // Safe tool name
  display_name: string; // Human-readable name
  message: string;
}

export interface CreateIndexRequest {
  search_mode?: SearchMode | null;
  name: string;
  git_url?: string;
  git_branch?: string;
  git_token?: string;
  config?: Partial<IndexConfig>;
}

// Response from importing an exported FAISS zip
export interface ImportFaissIndexResponse {
  name: string;
  display_name: string | null;
  description: string;
  document_count: number;
  chunk_count: number;
  size_bytes: number;
  source_type: string;
  vector_store_type: string;
  message: string;
  loaded: boolean;
  load_error: string | null;
}

// Index Analysis Types (pre-indexing estimation)
export interface FileTypeStats {
  extension: string;
  file_count: number;
  total_size_bytes: number;
  estimated_chunks: number;
  sample_files: string[];
}

export interface CommitHistorySample {
  depth: number;
  date: string;
  hash: string;
}

export interface DeleteUserspaceMountSourceResponse {
  success: boolean;
  mount_source_id: string;
}

export interface CommitHistoryInfo {
  total_commits: number;
  samples: CommitHistorySample[];
  oldest_date: string | null;
  newest_date: string | null;
}

export interface MemoryDimensionBreakdown {
  dimension: number;
  steady_memory_mb: number;
  peak_memory_mb: number;
  examples: string[];
}

export interface MemoryEstimate {
  embedding_dimension: number;
  steady_memory_mb: number;
  peak_memory_mb: number;
  dimension_breakdown?: MemoryDimensionBreakdown[];
}

export interface IndexAnalysisResult {
  total_files: number;
  total_size_bytes: number;
  total_size_mb: number;
  estimated_chunks: number;
  estimated_index_size_mb: number;
  memory_estimate?: MemoryEstimate;
  total_memory_with_existing_mb?: number;
  file_type_stats: FileTypeStats[];
  suggested_exclusions: string[];
  matched_file_patterns: string[];
  warnings: string[];
  chunk_size: number;
  chunk_overlap: number;
  commit_history?: CommitHistoryInfo;
}

export interface AnalyzeIndexRequest {
  index_name?: string;
  git_url: string;
  git_branch: string;
  git_token?: string;
  file_patterns: string[];
  exclude_patterns: string[];
  chunk_size: number;
  chunk_overlap: number;
  max_file_size_kb?: number;
  ocr_mode?: OcrMode;
  ocr_provider?: OcrProvider | null;
  ocr_vision_model?: string | null;
}

// =============================================================================
// Git Repository Visibility
// =============================================================================

export type RepoVisibility = 'public' | 'private' | 'not_found' | 'error';

export interface CheckRepoVisibilityRequest {
  git_url: string;
  index_name?: string;
}

export interface RepoVisibilityResponse {
  visibility: RepoVisibility;
  has_stored_token: boolean;
  needs_token: boolean;
  message: string;
}

export interface FetchBranchesRequest {
  git_url: string;
  git_token?: string;
  index_name?: string;
}

export interface FetchBranchesResponse {
  branches: string[];
  error: string | null;
  needs_token: boolean;
}

export interface UploadFormData {
  search_mode?: SearchMode | null;
  adopt_search_settings?: boolean;
  name: string;
  file: File;
  file_patterns: string;
  exclude_patterns: string;
  chunk_size: number;
  chunk_overlap: number;
}

export interface GitFormData {
  search_mode?: SearchMode | null;
  adopt_search_settings?: boolean;
  name: string;
  git_url: string;
  git_branch: string;
  file_patterns: string;
  exclude_patterns: string;
}

// Application Settings
export interface ConfigurationWarning {
  level: 'info' | 'warning' | 'error';
  category: string;
  message: string;
  recommendation?: string | null;
}

export type ServerBackupScope = 'full' | 'database' | 'files';

export interface ServerBackupManifest {
  format: string;
  version: number | string;
  created_at: string;
  scope: ServerBackupScope;
  ragtime_version?: string | null;
  schema_version?: string | null;
  encrypted?: boolean;
  includes_managed_key?: boolean;
  legacy_embedded_key?: boolean;
  deployment_environment_variables?: string[];
}

export interface ServerDeploymentEnvironmentRecovery {
  variables: Record<string, string>;
  variable_names: string[];
  warnings: string[];
}

export interface CreateServerBackupJobRequest {
  scope: ServerBackupScope;
  encrypt: boolean;
  password?: string;
}

export interface ServerBackupJob {
  id: string;
  status: string;
  phase?: string | null;
  progress?: number | null;
  message?: string | null;
  details?: ServerBackupJobDetails | null;
  scope?: ServerBackupScope;
  encrypt?: boolean;
  delivered_at?: string | null;
  manifest?: ServerBackupManifest | null;
  error?: string | null;
}

export interface ServerBackupJobDetails {
  item_count?: number | null;
  data_item_count?: number | null;
  current_item?: string | null;
  processed_items?: number | null;
  total_items?: number | null;
  scope?: string | null;
  encrypted?: boolean | null;
  format?: string | null;
}

export interface ServerBackupExportListItem {
  job_id: string;
  file_name: string;
  size_bytes: number;
  created_at: string;
  scope?: ServerBackupScope | null;
  encrypted?: boolean | null;
  delivered_at?: string | null;
}

export interface ServerBackupExportListResponse {
  exports: ServerBackupExportListItem[];
}

export interface UploadedServerBackupArchive {
  upload_id: string;
  filename: string;
  size_bytes?: number;
}

export interface CreateServerRestoreJobRequest {
  upload_id: string;
  password?: string;
  scope_override?: ServerBackupScope;
  skip_migrations: boolean;
  postgres_data_only: boolean;
  replace_data: boolean;
  mirror_local_admin_access: boolean;
  mirror_local_admin_from: string;
  local_admin_username?: string;
}

export type ServerRestoreScopeSelection = 'archive' | ServerBackupScope;

export interface CommitServerRestoreJobRequest {
  confirmation_text: string;
  acknowledge_legacy_key: boolean;
}

export interface ServerRestoreJob {
  id: string;
  status: string;
  phase?: string | null;
  progress?: number | null;
  message?: string | null;
  details?: ServerBackupJobDetails | null;
  manifest?: ServerBackupManifest | null;
  required_confirmation?: string | null;
  requires_legacy_key_acknowledgement?: boolean;
  restart_required?: boolean;
  restart_state?: string | null;
  error?: string | null;
}

export interface ServerBackupRestoreActiveJobsResponse {
  backup_job: ServerBackupJob | null;
  restore_job: ServerRestoreJob | null;
}

export interface GetSettingsResponse {
  settings: AppSettings;
  configuration_warnings: ConfigurationWarning[];
}

export interface UserSpacePreviewSettingsResponse {
  userspace_preview_sandbox_flags: string[];
  userspace_preview_sandbox_default_flags: string[];
  userspace_preview_sandbox_flag_options: UserSpacePreviewSandboxFlagOption[];
  userspace_sqlite_import_max_bytes: number;
  userspace_primitive_upload_max_bytes: number;
  userspace_primitive_archive_max_entries: number;
}

export interface UserSpacePreviewSandboxFlagOption {
  value: string;
  label: string;
  description: string;
}

// Canonical providers used by current UI flows.
export type LlmProvider =
  | 'openai'
  | 'anthropic'
  | 'openrouter'
  | 'ollama'
  | 'llama_cpp'
  | 'lmstudio'
  | 'omlx'
  | 'openai_compatible'
  | 'github_copilot'
  | 'openai_codex'
  | 'claude_code';
// Legacy wire compatibility for older persisted/provider values.
export type LlmProviderWire = LlmProvider | 'github_models';

export interface EmbeddingStatus {
  state: 'idle' | 'loading' | 'ready' | 'unavailable' | 'disabled';
  device: string | null;
  message: string | null;
}

export interface AppSettings {
  id: string;
  // Server branding
  server_name: string;
  default_theme_pack: string;
  authenticated_webgl_background_enabled: boolean;
  chat_enabled: boolean;
  userspace_generation_enabled: boolean;
  openapi_model_prefix_enabled: boolean;
  show_tool_card_footer_actions: boolean;
  export_password_min_length?: number;
  export_password_require_uppercase?: boolean;
  export_password_require_lowercase?: boolean;
  export_password_require_number?: boolean;
  export_password_require_special?: boolean;
  search_mode: SearchMode;
  embedding_provider:
    | 'builtin'
    | 'ollama'
    | 'openai'
    | 'openai_codex'
    | 'openrouter'
    | 'llama_cpp'
    | 'lmstudio'
    | 'omlx'
    | 'openai_compatible';
  embedding_model: string;
  embedding_dimensions?: number | null;
  // Ollama connection settings for embeddings (separate fields)
  ollama_protocol: 'http' | 'https';
  ollama_host: string;
  ollama_port: number;
  ollama_base_url: string;
  llama_cpp_protocol: 'http' | 'https';
  llama_cpp_host: string;
  llama_cpp_port: number;
  llama_cpp_base_url: string;
  lmstudio_protocol: 'http' | 'https';
  lmstudio_host: string;
  lmstudio_port: number;
  lmstudio_base_url: string;
  lmstudio_api_key: string;
  omlx_protocol: 'http' | 'https';
  omlx_host: string;
  omlx_port: number;
  omlx_base_url: string;
  omlx_api_key: string;
  openai_compatible_base_url?: string;
  openai_compatible_api_key?: string;
  openai_compatible_provider_name?: string;
  openai_compatible_catalog_provider?: string;
  openai_compatible_model_limits?: Record<string, ModelLimitOverride>;
  // LLM Configuration (for chat/RAG responses)
  llm_provider: LlmProviderWire;
  llm_model: string;
  llm_max_tokens?: number;
  image_payload_max_width?: number;
  image_payload_max_height?: number;
  image_payload_max_pixels?: number;
  image_payload_max_bytes?: number;
  // Ollama LLM connection settings (separate from embedding Ollama)
  llm_ollama_protocol: 'http' | 'https';
  llm_ollama_host: string;
  llm_ollama_port: number;
  llm_ollama_base_url: string;
  llm_llama_cpp_protocol: 'http' | 'https';
  llm_llama_cpp_host: string;
  llm_llama_cpp_port: number;
  llm_llama_cpp_base_url: string;
  llm_lmstudio_protocol: 'http' | 'https';
  llm_lmstudio_host: string;
  llm_lmstudio_port: number;
  llm_lmstudio_base_url: string;
  llm_omlx_protocol: 'http' | 'https';
  llm_omlx_host: string;
  llm_omlx_port: number;
  llm_omlx_base_url: string;
  openai_api_key: string;
  anthropic_api_key: string;
  openrouter_api_key: string;
  typesafe_api_key: string;
  github_models_api_token: string;
  github_copilot_access_token: string;
  github_copilot_refresh_token: string;
  github_copilot_token_expires_at?: string | null;
  github_copilot_enterprise_url?: string | null;
  github_copilot_base_url: string;
  include_copilot_third_party_models: boolean;
  has_github_copilot_auth: boolean;
  openai_codex_base_url?: string;
  has_openai_codex_auth?: boolean;
  has_claude_code_auth?: boolean;
  allowed_chat_models: string[];
  default_chat_model?: string | null;
  userspace_build_model?: string | null;
  openrouter_credit_monitor_enabled?: boolean;
  openrouter_low_credit_threshold_usd?: number;
  openrouter_management_api_key?: string;
  has_openrouter_management_api_key?: boolean;
  // OpenAPI-compatible endpoint model configuration
  allowed_openapi_models: string[];
  openapi_sync_chat_models: boolean;
  available_models_cache_enabled: boolean;
  max_iterations: number;
  chat_compaction_threshold_percent: number;
  chat_auto_compaction_threshold_percent: number;
  // Token optimization settings
  tool_skills_enabled: boolean;
  max_tool_output_chars: number;
  scratchpad_window_size: number;
  // Search Configuration
  search_results_k: number;
  aggregate_search: boolean;
  faiss_search_concurrency_mode: 'per_index' | 'global';
  // Advanced Search Settings
  search_use_mmr: boolean;
  search_mmr_lambda: number;
  context_token_budget: number;
  chat_attachment_token_budget: number;
  chunking_use_tokens: boolean;
  ivfflat_lists: number;
  // Embedding dimension tracking (pgvector)
  embedding_dimension?: number | null;
  embedding_config_hash?: string | null;
  // OCR Configuration
  default_ocr_mode: OcrMode;
  default_ocr_provider?: OcrProvider | null;
  default_ocr_vision_model?: string | null;
  ocr_concurrency_limit: number;
  ollama_embedding_timeout_seconds: number;
  // Performance / Memory Configuration
  sequential_index_loading: boolean;
  chunking_max_workers: number;
  chunking_max_batch_size: number;
  indexing_memory_budget_mb?: number;
  // API Tool Output Configuration
  tool_output_mode: ToolOutputMode;
  // MCP Configuration
  mcp_enabled: boolean;
  mcp_default_route_auth: boolean;
  mcp_default_route_auth_method: 'password' | 'oauth2' | 'client_credentials';
  mcp_default_route_allowed_group: string | null;
  mcp_default_route_client_id?: string | null;
  has_mcp_default_password: boolean;
  mcp_default_route_password?: string;
  // Tool Configuration
  enabled_tools: string[];
  odoo_container: string;
  postgres_container: string;
  postgres_host: string;
  postgres_port: number;
  postgres_user: string;
  postgres_password: string;
  postgres_database: string;
  max_query_results: number;
  query_timeout: number;
  http_proxy_safe_timeout_seconds: number;
  enable_write_ops: boolean;
  snapshot_retention_days: number;
  snapshot_stale_branch_threshold: number;
  userspace_preview_sandbox_flags: string[];
  userspace_duplicate_copy_files_default: boolean;
  userspace_duplicate_copy_metadata_default: boolean;
  userspace_duplicate_copy_chats_default: boolean;
  userspace_duplicate_copy_mounts_default: boolean;
  userspace_mount_sync_interval_seconds: number;
  userspace_mount_sync_start_minute: number | null;
  userspace_mount_sync_timezone: string | null;
  userspace_sqlite_import_max_bytes: number;
  userspace_primitive_upload_max_bytes: number;
  userspace_primitive_archive_max_entries: number;
  // User Space Code Index Settings
  userspace_code_index_enabled: boolean;
  userspace_code_index_debounce_seconds: number;
  userspace_code_index_reconcile_interval_seconds: number;
  userspace_code_index_max_attempts: number;
  userspace_code_index_max_concurrency: number;
  userspace_exec_timeout_default_seconds?: number;
  userspace_exec_timeout_max_seconds?: number;
  // Index Archive Extraction Limits
  archive_max_total_size_bytes: number;
  archive_max_file_count: number;
  updated_at: string | null;
}

export interface UpdateSettingsRequest {
  // Server branding
  server_name?: string;
  default_theme_pack?: string;
  authenticated_webgl_background_enabled?: boolean;
  chat_enabled?: boolean;
  userspace_generation_enabled?: boolean;
  openapi_model_prefix_enabled?: boolean;
  show_tool_card_footer_actions?: boolean;
  export_password_min_length?: number;
  export_password_require_uppercase?: boolean;
  export_password_require_lowercase?: boolean;
  export_password_require_number?: boolean;
  export_password_require_special?: boolean;
  // Embedding settings
  search_mode?: SearchMode;
  embedding_provider?: AppSettings['embedding_provider'];
  embedding_model?: string;
  embedding_dimensions?: number | null;
  ollama_protocol?: 'http' | 'https';
  ollama_host?: string;
  ollama_port?: number;
  ollama_base_url?: string;
  llama_cpp_protocol?: 'http' | 'https';
  llama_cpp_host?: string;
  llama_cpp_port?: number;
  llama_cpp_base_url?: string;
  lmstudio_protocol?: 'http' | 'https';
  lmstudio_host?: string;
  lmstudio_port?: number;
  lmstudio_base_url?: string;
  lmstudio_api_key?: string;
  omlx_protocol?: 'http' | 'https';
  omlx_host?: string;
  omlx_port?: number;
  omlx_base_url?: string;
  omlx_api_key?: string;
  openai_compatible_base_url?: string;
  openai_compatible_api_key?: string;
  openai_compatible_provider_name?: string;
  openai_compatible_catalog_provider?: string;
  openai_compatible_model_limits?: Record<string, ModelLimitOverride>;
  // LLM settings
  llm_provider?: LlmProviderWire;
  llm_model?: string;
  llm_max_tokens?: number;
  image_payload_max_width?: number;
  image_payload_max_height?: number;
  image_payload_max_pixels?: number;
  image_payload_max_bytes?: number;
  // LLM Ollama connection settings
  llm_ollama_protocol?: 'http' | 'https';
  llm_ollama_host?: string;
  llm_ollama_port?: number;
  llm_ollama_base_url?: string;
  llm_llama_cpp_protocol?: 'http' | 'https';
  llm_llama_cpp_host?: string;
  llm_llama_cpp_port?: number;
  llm_llama_cpp_base_url?: string;
  llm_lmstudio_protocol?: 'http' | 'https';
  llm_lmstudio_host?: string;
  llm_lmstudio_port?: number;
  llm_lmstudio_base_url?: string;
  llm_omlx_protocol?: 'http' | 'https';
  llm_omlx_host?: string;
  llm_omlx_port?: number;
  llm_omlx_base_url?: string;
  openai_api_key?: string;
  anthropic_api_key?: string;
  openrouter_api_key?: string;
  typesafe_api_key?: string;
  github_models_api_token?: string;
  github_copilot_access_token?: string;
  github_copilot_refresh_token?: string;
  github_copilot_token_expires_at?: string | null;
  github_copilot_enterprise_url?: string | null;
  github_copilot_base_url?: string;
  include_copilot_third_party_models?: boolean;
  openai_codex_base_url?: string;
  allowed_chat_models?: string[];
  default_chat_model?: string | null;
  userspace_build_model?: string | null;
  openrouter_credit_monitor_enabled?: boolean;
  openrouter_low_credit_threshold_usd?: number;
  openrouter_management_api_key?: string;
  allowed_openapi_models?: string[];
  openapi_sync_chat_models?: boolean;
  available_models_cache_enabled?: boolean;
  max_iterations?: number;
  chat_compaction_threshold_percent?: number;
  chat_auto_compaction_threshold_percent?: number;
  // Token optimization settings
  tool_skills_enabled?: boolean;
  max_tool_output_chars?: number;
  scratchpad_window_size?: number;
  // Search settings
  search_results_k?: number;
  aggregate_search?: boolean;
  faiss_search_concurrency_mode?: 'per_index' | 'global';
  // Advanced Search Settings
  search_use_mmr?: boolean;
  search_mmr_lambda?: number;
  context_token_budget?: number;
  chat_attachment_token_budget?: number;
  chunking_use_tokens?: boolean;
  ivfflat_lists?: number;
  // Performance / Memory settings
  sequential_index_loading?: boolean;
  chunking_max_workers?: number;
  chunking_max_batch_size?: number;
  indexing_memory_budget_mb?: number;
  // OCR settings
  default_ocr_mode?: OcrMode;
  default_ocr_provider?: OcrProvider | null;
  default_ocr_vision_model?: string | null;
  ocr_concurrency_limit?: number;
  ollama_embedding_timeout_seconds?: number;
  // API Tool Output settings
  tool_output_mode?: ToolOutputMode;
  // MCP settings
  mcp_enabled?: boolean;
  mcp_default_route_auth?: boolean;
  mcp_default_route_auth_method?: 'password' | 'oauth2' | 'client_credentials';
  mcp_default_route_allowed_group?: string | null;
  mcp_default_route_client_id?: string | null;
  mcp_default_route_password?: string;
  // Tool settings
  enabled_tools?: string[];
  odoo_container?: string;
  postgres_container?: string;
  postgres_host?: string;
  postgres_port?: number;
  postgres_user?: string;
  postgres_password?: string;
  postgres_database?: string;
  max_query_results?: number;
  query_timeout?: number;
  http_proxy_safe_timeout_seconds?: number;
  enable_write_ops?: boolean;
  snapshot_retention_days?: number;
  snapshot_stale_branch_threshold?: number;
  userspace_preview_sandbox_flags?: string[];
  userspace_duplicate_copy_files_default?: boolean;
  userspace_duplicate_copy_metadata_default?: boolean;
  userspace_duplicate_copy_chats_default?: boolean;
  userspace_duplicate_copy_mounts_default?: boolean;
  userspace_mount_sync_interval_seconds?: number;
  userspace_mount_sync_start_minute?: number | null;
  userspace_mount_sync_timezone?: string | null;
  userspace_sqlite_import_max_bytes?: number;
  userspace_primitive_upload_max_bytes?: number;
  userspace_primitive_archive_max_entries?: number;
  userspace_code_index_enabled?: boolean;
  userspace_code_index_debounce_seconds?: number;
  userspace_code_index_reconcile_interval_seconds?: number;
  userspace_code_index_max_attempts?: number;
  userspace_code_index_max_concurrency?: number;
  userspace_exec_timeout_default_seconds?: number;
  userspace_exec_timeout_max_seconds?: number;
  // Index Archive Extraction Limits
  archive_max_total_size_bytes?: number;
  archive_max_file_count?: number;
}

export interface UserSpaceCodeIndexAdminItem {
  search_mode?: SearchMode | null;
  workspace_id: string;
  workspace_name: string;
  index_name: string;
  status: string;
  file_count: number;
  chunk_count: number;
  symbol_count: number;
  dirty_path_count: number;
  last_indexed_at: string | null;
  last_reconciled_at: string | null;
  last_error: string | null;
  created_at: string;
  updated_at: string;
}

export type UserSpaceCodeIndexJobPhase =
  | 'collecting'
  | 'loading_files'
  | 'chunking'
  | 'embedding'
  | 'indexing_symbols'
  | 'finalizing';

export interface UserSpaceCodeIndexJob {
  id: string;
  workspace_id: string;
  workspace_name: string;
  index_name: string;
  status: 'pending' | 'indexing' | 'completed' | 'failed' | 'cancelled';
  phase: UserSpaceCodeIndexJobPhase | null;
  progress_percent: number;
  total_files: number;
  processed_files: number;
  total_chunks: number;
  processed_chunks: number;
  current_file: string | null;
  error_message: string | null;
  waiting_for_job_id?: string | null;
  cancel_requested?: boolean;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface UserSpaceCodeIndexAdminActionResponse {
  workspace_id: string;
  success: boolean;
}

export interface UserSpaceCodeIndexReconcileResponse {
  scheduled_count: number;
}

// Ollama Connection Testing
export interface OllamaTestRequest {
  protocol: 'http' | 'https';
  host: string;
  port: number;
  /** If true, only return models capable of generating embeddings */
  embeddings_only?: boolean;
}

export interface OllamaModel {
  name: string;
  id?: string;
  modified_at?: string;
  size?: number;
  dimensions?: number;
  context_limit?: number;
  is_embedding_model?: boolean;
  loaded?: boolean;
}

export interface OllamaTestResponse {
  success: boolean;
  message: string;
  models: OllamaModel[];
  base_url: string;
}

// Vision OCR Models
export interface VisionModel {
  name: string;
  provider?: OcrProvider | string;
  modified_at?: string;
  size?: number;
  family?: string;
  parameter_size?: string;
  capabilities?: string[];
  context_limit?: number;
  loaded?: boolean;
}

export type OllamaVisionModel = VisionModel;

export interface OllamaVisionModelsRequest {
  protocol: 'http' | 'https';
  host: string;
  port: number;
}

export interface OllamaVisionModelsResponse {
  success: boolean;
  message: string;
  models: OllamaVisionModel[];
  base_url: string;
}

export interface VisionModelsRequest {
  provider: OcrProvider;
  protocol?: 'http' | 'https';
  host?: string;
  port?: number;
  base_url?: string;
  api_key?: string;
  candidate_models?: string[];
}

export interface VisionModelsResponse {
  success: boolean;
  message: string;
  models: VisionModel[];
  provider: OcrProvider | string;
  base_url: string;
}

// LLM Provider Model Fetching
export interface LLMModelsRequest {
  provider: Extract<
    LlmProvider,
    | 'openai'
    | 'anthropic'
    | 'openrouter'
    | 'llama_cpp'
    | 'lmstudio'
    | 'omlx'
    | 'openai_compatible'
    | 'github_copilot'
    | 'openai_codex'
    | 'claude_code'
  >;
  api_key?: string;
  base_url?: string;
  auth_mode?: 'oauth' | 'pat';
  include_directory_models?: boolean;
  include_anthropic_models?: boolean;
  include_google_models?: boolean;
  catalog_provider?: string;
  provider_name?: string;
  model_limits?: Record<string, ModelLimitOverride>;
}

export interface ModelLimitOverride {
  context_limit?: number | null;
  max_output_tokens?: number | null;
}

export interface ModelCatalogProvider {
  id: string;
  name: string;
  api: string;
}

export interface LLMModel {
  id: string;
  name: string;
  created?: number;
  group?: string;
  model_provider?: string;
  model_provider_label?: string;
  model_family?: string;
  display_name?: string;
  selector_label?: string;
  host_provider_label?: string;
  model_variant?: string;
  freshness_rank?: number;
  is_latest?: boolean;
  max_output_tokens?: number | null;
  context_limit?: number | null;
  context_limit_source?: string | null;
  output_limit_source?: string | null;
  tool_call_supported?: boolean | null;
  capabilities?: string[];
  supported_endpoints?: string[];
  reasoning_supported?: boolean;
  thinking_budget_supported?: boolean;
  effort_levels?: string[];
  loaded?: boolean;
  loaded_instances?: Record<string, unknown>[];
  state?: string;
  architecture?: string;
  quantization?: string;
  format?: string;
}

export interface LLMModelsResponse {
  success: boolean;
  message: string;
  models: LLMModel[];
  default_model?: string;
}

export interface CopilotDeviceStartRequest {
  deployment_type?: 'github.com' | 'enterprise';
  enterprise_url?: string;
}

export interface CopilotDeviceStartResponse {
  success: boolean;
  request_id: string;
  verification_uri: string;
  verification_uri_complete?: string | null;
  user_code: string;
  interval: number;
  expires_in: number;
  deployment_type: 'github.com' | 'enterprise';
  enterprise_url?: string | null;
}

export interface CopilotDevicePollRequest {
  request_id: string;
}

export interface CopilotDevicePollResponse {
  success: boolean;
  status: 'pending' | 'connected' | 'expired' | 'failed';
  message: string;
  retry_after_seconds?: number;
}

export interface CopilotAuthStatusResponse {
  connected: boolean;
  deployment_type: 'github.com' | 'enterprise';
  enterprise_url?: string | null;
  base_url: string;
  token_expires_at?: string | null;
}

export interface OpenAICodexDeviceStartRequest {
  deployment_type?: 'openai.com' | 'enterprise';
  enterprise_url?: string;
}

export interface OpenAICodexDeviceStartResponse {
  success: boolean;
  request_id: string;
  verification_uri: string;
  verification_uri_complete?: string | null;
  user_code: string;
  interval: number;
  expires_in: number;
  deployment_type?: 'openai.com' | 'enterprise';
  enterprise_url?: string | null;
}

export interface OpenAICodexDevicePollRequest {
  request_id: string;
}

export interface OpenAICodexDevicePollResponse {
  success: boolean;
  status: 'pending' | 'connected' | 'expired' | 'failed';
  message: string;
  retry_after_seconds?: number;
}

export interface OpenAICodexAuthStatusResponse {
  connected: boolean;
  deployment_type?: 'openai.com' | 'enterprise';
  enterprise_url?: string | null;
  base_url?: string;
  token_expires_at?: string | null;
}

export interface ClaudeCodeAuthStatusResponse {
  connected: boolean;
  installed: boolean;
  command?: string | null;
  version?: string | null;
  has_oauth_token: boolean;
  has_cli_auth: boolean;
  auth_method?: string | null;
  subscription_type?: string | null;
  error?: string | null;
}

export interface ClaudeCodeAuthStartResponse {
  success: boolean;
  request_id: string;
  authorization_url: string;
  state?: string | null;
  expires_in: number;
  message: string;
}

export interface ClaudeCodeAuthCompleteResponse {
  success: boolean;
  status: 'pending' | 'connected' | 'expired' | 'failed';
  message: string;
}

// Embedding Provider Model Fetching
export interface EmbeddingModelsRequest {
  provider:
    | 'openai'
    | 'openai_codex'
    | 'openrouter'
    | 'llama_cpp'
    | 'lmstudio'
    | 'omlx'
    | 'openai_compatible';
  api_key?: string;
  base_url?: string;
  model?: string;
}

export interface EmbeddingModel {
  id: string;
  name: string;
  dimensions?: number;
  context_limit?: number;
  loaded?: boolean;
  loaded_instances?: Record<string, unknown>[];
  state?: string;
  architecture?: string;
  quantization?: string;
  format?: string;
}

export interface LmStudioModelLoadRequest {
  base_url?: string;
  model: string;
  context_length?: number;
}

export interface LmStudioModelUnloadRequest {
  base_url?: string;
  instance_id?: string;
  model?: string;
}

export interface LmStudioModelActionResponse {
  success: boolean;
  message: string;
  data?: Record<string, unknown> | null;
}

export interface EmbeddingModelsResponse {
  success: boolean;
  message: string;
  models: EmbeddingModel[];
  default_model?: string;
}

// Tool Configuration Types
export type ToolType =
  | 'postgres'
  | 'mysql'
  | 'mssql'
  | 'influxdb'
  | 'http_api'
  | 'odoo_shell'
  | 'ssh_shell'
  | 'windows_shell'
  | 'filesystem_indexer'
  | 'solidworks'
  | 'solidworks_pdm';

// Mount type for filesystem indexer
export type FilesystemMountType = 'docker_volume' | 'smb' | 'nfs' | 'local';

// Vector store type for indexes (document and filesystem)
export type VectorStoreType = 'pgvector' | 'faiss';

// SSH Tunnel configuration (shared across database tools)
export interface SSHTunnelConfig {
  ssh_tunnel_enabled?: boolean;
  ssh_tunnel_host?: string;
  ssh_tunnel_port?: number;
  ssh_tunnel_user?: string;
  ssh_tunnel_password?: string;
  ssh_tunnel_key_path?: string;
  ssh_tunnel_key_content?: string;
  ssh_tunnel_key_passphrase?: string;
  ssh_tunnel_public_key?: string;
}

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

export interface PostgresConnectionConfig extends SSHTunnelConfig, DockerSSHConfig {
  search_mode?: SearchMode | null;
  host?: string;
  port?: number;
  user?: string;
  password?: string;
  database?: string;
  container?: string;
  docker_network?: string;
  // Schema indexing options
  schema_index_enabled?: boolean;
  schema_index_interval_hours?: number;
  schema_index_start_minute?: number | null;
  schema_index_timezone?: string | null;
  last_schema_indexed_at?: string | null;
  schema_hash?: string | null;
}

export interface MssqlConnectionConfig extends SSHTunnelConfig {
  search_mode?: SearchMode | null;
  host: string;
  port?: number;
  user: string;
  password: string;
  database: string;
  // Schema indexing options
  schema_index_enabled?: boolean;
  schema_index_interval_hours?: number;
  schema_index_start_minute?: number | null;
  schema_index_timezone?: string | null;
  last_schema_indexed_at?: string | null;
  schema_hash?: string | null;
}

export interface MysqlConnectionConfig extends SSHTunnelConfig, DockerSSHConfig {
  search_mode?: SearchMode | null;
  host?: string;
  port?: number;
  user?: string;
  password?: string;
  database?: string;
  container?: string;
  docker_network?: string;
  // Schema indexing options
  schema_index_enabled?: boolean;
  schema_index_interval_hours?: number;
  schema_index_start_minute?: number | null;
  schema_index_timezone?: string | null;
  last_schema_indexed_at?: string | null;
  schema_hash?: string | null;
}

export interface InfluxdbConnectionConfig extends SSHTunnelConfig {
  host?: string;
  port?: number;
  use_https?: boolean;
  token?: string;
  org?: string;
  bucket?: string;
}

export type HttpApiAuthMode =
  | 'none'
  | 'api_key'
  | 'basic'
  | 'bearer'
  | 'headers'
  | 'login_exchange'
  | 'token_exchange'
  | 'oauth2';
export type HttpApiOAuthFlow = 'device_code' | 'authorization_code_pkce';
export type HttpApiOAuthClientAuthMethod = 'none' | 'client_secret_post' | 'client_secret_basic';
export type HttpApiBodyFormat = 'json' | 'form' | 'multipart';
export type HttpApiMethodPolicy = 'disabled' | 'read' | 'write';
export type HttpApiHttpMethod = 'GET' | 'HEAD' | 'OPTIONS' | 'POST' | 'PUT' | 'PATCH' | 'DELETE';
export type HttpApiApiKeyLocation = 'header' | 'query';
export const HTTP_API_SECRET_FIELDS = [
  'api_key',
  'basic_password',
  'bearer_token',
  'login_password',
  'oauth_client_secret',
  'oauth_access_token',
  'oauth_refresh_token',
] as const;
export type HttpApiFixedSecretField = (typeof HTTP_API_SECRET_FIELDS)[number];
export type HttpApiScopedSecretField =
  | `request_headers.${string}`
  | `token_request_headers.${string}`
  | `token_request_fields.${string}`
  | `request_body_fields.${string}`;
export type HttpApiSecretField = HttpApiFixedSecretField | HttpApiScopedSecretField;

export interface HttpApiConfiguredHeader {
  name: string;
  value: string;
}

export interface HttpApiTokenField {
  name: string;
  value: string;
  secret: boolean;
}

export interface OpenApiCatalogOperation {
  operation_id: string;
  method: HttpApiHttpMethod;
  path: string;
  summary: string;
  description: string;
  tags: string[];
}

export interface OpenApiCatalog {
  title: string;
  version: string;
  operations: OpenApiCatalogOperation[];
}

export const HTTP_API_METHODS: HttpApiHttpMethod[] = [
  'GET',
  'HEAD',
  'OPTIONS',
  'POST',
  'PUT',
  'PATCH',
  'DELETE',
];

export const DEFAULT_HTTP_API_METHOD_POLICIES: Record<HttpApiHttpMethod, HttpApiMethodPolicy> = {
  GET: 'read',
  HEAD: 'read',
  OPTIONS: 'read',
  POST: 'disabled',
  PUT: 'disabled',
  PATCH: 'disabled',
  DELETE: 'disabled',
};

export interface HttpApiConnectionConfig {
  base_url?: string;
  token_url?: string;
  auth_mode?: HttpApiAuthMode;
  api_key_location?: HttpApiApiKeyLocation;
  api_key_name?: string;
  api_key_prefix?: string;
  api_key?: string;
  basic_username?: string;
  basic_password?: string;
  bearer_token?: string;
  login_path?: string;
  login_method?: HttpApiHttpMethod;
  login_body_format?: 'json' | 'form';
  login_username?: string;
  login_password?: string;
  login_username_field?: string;
  login_password_field?: string;
  request_headers?: HttpApiConfiguredHeader[];
  token_request_headers?: HttpApiConfiguredHeader[];
  token_request_fields?: HttpApiTokenField[];
  request_body_format?: HttpApiBodyFormat;
  request_body_fields?: HttpApiTokenField[];
  send_api_key_to_login?: boolean;
  send_api_key_to_requests?: boolean;
  token_response_path?: string;
  token_expires_in_path?: string;
  token_header_name?: string;
  token_prefix?: string;
  oauth_flow?: HttpApiOAuthFlow;
  oauth_issuer_url?: string;
  oauth_authorization_url?: string;
  oauth_device_authorization_url?: string;
  oauth_token_url?: string;
  oauth_client_id?: string;
  oauth_client_secret?: string;
  oauth_client_auth_method?: HttpApiOAuthClientAuthMethod;
  oauth_scopes?: string[];
  oauth_access_token?: string;
  oauth_refresh_token?: string;
  oauth_token_type?: string;
  oauth_token_expires_at?: string;
  oauth_session_id?: string;
  documentation_url?: string;
  openapi_source_url?: string;
  openapi_source_name?: string;
  openapi_source_hash?: string;
  openapi_catalog?: OpenApiCatalog | null;
  approved_request_headers?: string[];
  method_policies?: Partial<Record<HttpApiHttpMethod, HttpApiMethodPolicy>>;
  default_response_selector?: string;
}

export interface HttpApiEditConfigResponse {
  connection_config: HttpApiConnectionConfig;
}

export interface HttpApiOAuthDiscoveryRequest {
  issuer_url: string;
}

export interface HttpApiOAuthDiscoveryResponse {
  issuer: string;
  authorization_endpoint?: string | null;
  device_authorization_endpoint?: string | null;
  token_endpoint?: string | null;
  grant_types_supported: string[];
  code_challenge_methods_supported: string[];
  scopes_supported: string[];
  token_endpoint_auth_methods_supported: string[];
}

export interface HttpApiOAuthStartRequest {
  connection_config: HttpApiConnectionConfig;
  tool_id?: string;
}

export type HttpApiOAuthSessionStatus = 'pending' | 'connected' | 'expired' | 'failed';

export interface HttpApiOAuthStartResponse {
  status: HttpApiOAuthSessionStatus;
  session_id: string;
  authorization_url?: string | null;
  callback_url?: string | null;
  verification_uri?: string | null;
  verification_uri_complete?: string | null;
  user_code?: string | null;
  interval?: number | null;
  expires_in?: number | null;
  retry_after_seconds?: number | null;
  message?: string | null;
}

export interface HttpApiOAuthPollRequest {
  session_id: string;
}

export type HttpApiOAuthPollResponse = HttpApiOAuthStartResponse;

export interface OdooShellConnectionConfig extends DockerSSHConfig {
  mode?: 'docker' | 'ssh';
  // Docker mode
  container?: string;
  docker_network?: string;
  // SSH mode
  ssh_host?: string;
  ssh_port?: number;
  ssh_user?: string;
  ssh_key_path?: string;
  ssh_key_content?: string;
  ssh_public_key?: string;
  ssh_key_passphrase?: string;
  ssh_password?: string;
  // Common Odoo fields
  database?: string;
  odoo_bin_path?: string;
  config_path?: string;
  working_directory?: string;
  run_as_user?: string;
}

export interface SSHShellConnectionConfig {
  host: string;
  port?: number;
  user: string;
  key_path?: string;
  key_content?: string;
  public_key?: string;
  key_passphrase?: string;
  password?: string;
  command_prefix?: string;
  working_directory?: string;
  shell?: 'posix' | 'powershell';
  host_keys?: string[] | null;
  pairing_id?: string | null;
  transport?: 'direct' | 'tunnel' | null;
}

export type RemotePairingStatus =
  | 'pending'
  | 'consumed'
  | 'paired'
  | 'failed'
  | 'expired'
  | 'revoked';

export interface RemotePairingFacts {
  os: 'linux' | 'macos' | 'windows';
  username: string;
  hostname: string;
  addresses: string[];
  sshd_port: number;
  host_keys: string[];
  shared_admin_keyfile: boolean;
  errors: string[];
  python_available: boolean;
}

export interface RemotePairingResponse {
  id: string;
  tool_id: string;
  status: RemotePairingStatus;
  expires_at: string;
  facts?: RemotePairingFacts | null;
  transport?: 'direct' | 'tunnel' | null;
  error?: string | null;
  connection_config: SSHShellConnectionConfig;
  /** Computed by the server for tunnel pairings; never stored. */
  tunnel_client?: TunnelClientState | null;
}

export interface RemotePairingCreatedResponse extends RemotePairingResponse {
  public_key: string;
  commands: Record<'sh' | 'powershell' | 'offline_sh' | 'offline_powershell', string>;
}

export interface FilesystemConnectionConfig {
  search_mode?: SearchMode | null;
  // Mount configuration
  mount_type: FilesystemMountType;
  base_path: string;

  // Docker volume settings
  volume_name?: string;

  // SMB settings
  smb_host?: string;
  smb_share?: string;
  smb_user?: string;
  smb_password?: string;
  smb_domain?: string;

  // NFS settings
  nfs_host?: string;
  nfs_export?: string;
  nfs_options?: string;

  // Indexing configuration
  index_name: string;
  file_patterns?: string[];
  exclude_patterns?: string[];
  recursive?: boolean;
  chunk_size?: number;
  chunk_overlap?: number;

  // Vector store backend selection
  vector_store_type?: VectorStoreType;

  // Safety limits
  max_file_size_mb?: number;
  max_total_files?: number;
  ocr_mode?: OcrMode; // OCR mode: disabled, tesseract, or vision
  ocr_provider?: OcrProvider | null; // Provider for semantic vision OCR
  ocr_vision_model?: string | null; // Vision model for OCR

  // Re-indexing schedule
  reindex_interval_hours?: number;
  reindex_start_minute?: number | null;
  reindex_timezone?: string | null;
  last_indexed_at?: string | null;
}

export interface SolidworksPdmConnectionConfig extends SSHTunnelConfig {
  search_mode?: SearchMode | null;
  // MSSQL Connection (same as MssqlConnectionConfig)
  host: string;
  port?: number;
  user: string;
  password: string;
  database: string;

  // Document filtering
  file_extensions?: string[];
  exclude_deleted?: boolean;

  // Metadata extraction
  variable_names?: string[];
  include_bom?: boolean;
  include_folder_path?: boolean;
  include_configurations?: boolean;

  // Indexing options
  max_documents?: number | null;
  reindex_interval_hours?: number;
  reindex_start_minute?: number | null;
  reindex_timezone?: string | null;

  // Last indexed info
  last_indexed_at?: string | null;
}

export interface PdmWebhookConfig {
  enabled: boolean;
  paused: boolean;
  webhook_id: string | null;
  webhook_url: string | null;
  created_at: string | null;
  last_received_at: string | null;
  pending: boolean;
  active_job_id: string | null;
  last_attempt_at: string | null;
  last_success_at: string | null;
  last_error: string | null;
}

export interface PdmWebhookEnableResponse extends PdmWebhookConfig {
  secret: string | null;
}

export interface CloudMountConnectionConfig {
  provider?: 'microsoft_drive' | 'google_drive';
  auth_mode?: 'oauth';
  access_token?: string;
  refresh_token?: string;
  oauth_account_id?: string;
  account_email?: string;
  drive_id?: string;
  site_id?: string;
  root_id?: string;
}

export type ConnectionConfig =
  | PostgresConnectionConfig
  | MysqlConnectionConfig
  | MssqlConnectionConfig
  | InfluxdbConnectionConfig
  | HttpApiConnectionConfig
  | OdooShellConnectionConfig
  | SSHShellConnectionConfig
  | SolidworksConnectionConfig
  | FilesystemConnectionConfig
  | SolidworksPdmConnectionConfig
  | CloudMountConnectionConfig;
export type UserspaceMountSourceType = 'ssh' | 'filesystem' | 'microsoft_drive' | 'google_drive';
export type UserspaceMountSourceScope = 'global' | 'user';
export type UserCloudOAuthProvider = 'microsoft_drive' | 'google_drive';
export type UserspaceMountBackend =
  | 'ssh'
  | 'docker_volume'
  | 'smb'
  | 'nfs'
  | 'local'
  | 'cloud_virtual';

export type SolidworksHostAutoUpdateState =
  | 'current'
  | 'newer'
  | 'off'
  | 'pending'
  | 'updating'
  | 'failed';
export type SolidworksHostAutoUpdateReason =
  | 'in_use'
  | 'documents_open'
  | 'logged_off'
  | 'not_running'
  | 'busy';

/** Computed by the server for SolidWorks tools; never stored. */
export interface SolidworksHostAutoUpdate {
  enabled: boolean;
  state: SolidworksHostAutoUpdateState;
  installed_version: string | null;
  target_version: string | null;
  reason: SolidworksHostAutoUpdateReason | null;
  last_attempt_at: string | null;
  next_attempt_at: string | null;
  message: string | null;
}

/** Computed by the server for tunnel tools; never stored. */
export interface TunnelClientState {
  connected: boolean;
  version: number | null;
  current_version: number;
  outdated: boolean;
}

export interface ToolConfigPdmLinkSummary {
  tool_id: string;
  tool_name: string | null;
  database?: string | null;
  sql_user?: string | null;
  enabled: boolean;
  exists: boolean;
  allow_write: boolean;
  approved_folders: string[];
}

export interface ToolConfig {
  id: string;
  name: string;
  tool_type: ToolType;
  enabled: boolean;
  description: string;
  connection_config: ConnectionConfig;
  max_results: number;
  timeout_max_seconds: number;
  allow_write: boolean;
  sort_order: number;
  group_id?: string | null;
  group_name?: string | null;
  /** Computed by the server for SolidWorks tools that link a PDM tool; never stored. */
  pdm_link?: {
    tool_id: string;
    tool_name: string | null;
    enabled: boolean;
    exists: boolean;
  } | null;
  pdm_links?: ToolConfigPdmLinkSummary[] | null;
  /** Computed by the server for SolidWorks tools; never stored. */
  solidworks_host_update?: SolidworksHostAutoUpdate | null;
  /** Computed by the server for tunnel tools; never stored. */
  tunnel_client?: TunnelClientState | null;
  disabled_reason?: string;
  /** Credential field names that are encrypted but cannot be decrypted with the current server key. */
  undecryptable_fields: string[];
  configured_secret_fields: string[];
  last_test_at: string | null;
  last_test_result: boolean | null;
  last_test_error: string | null;
  access_summary?: AccessSummaryMode | null;
  created_at: string;
  updated_at: string;
}

export type InstructionSkillMode = 'always' | 'on_demand';
export type InstructionSkillOwnerKind = 'tool' | 'route';

export interface InstructionSkillOwner {
  kind: InstructionSkillOwnerKind;
  id: string;
}

export interface InstructionSkill {
  id: string;
  owner_kind: InstructionSkillOwnerKind;
  owner_id: string;
  name: string;
  description: string;
  content: string;
  mode: InstructionSkillMode;
  enabled: boolean;
  sort_order: number;
  /** Stable skill:// URI of this skill's SKILL.md, as the model sees it. */
  uri: string;
  created_at: string;
  updated_at: string;
}

export interface CreateInstructionSkillRequest {
  name: string;
  description: string;
  content: string;
  mode: InstructionSkillMode;
  enabled?: boolean;
}

export type UpdateInstructionSkillRequest = Partial<CreateInstructionSkillRequest>;

export type InstructionSkillProposalKind = 'new' | 'revision';
export type InstructionSkillProposalStatus = 'pending' | 'published' | 'rejected';
export type InstructionSkillProposalSource = 'mcp' | 'chat';

export interface InstructionSkillProposal {
  id: string;
  tool_id: string;
  kind: InstructionSkillProposalKind;
  status: InstructionSkillProposalStatus;
  name: string;
  description: string;
  content: string;
  reason: string;
  source: InstructionSkillProposalSource;
  source_route: string | null;
  proposed_by_id: string | null;
  proposed_by_name: string;
  target_skill_id: string | null;
  target_changed: boolean;
  reviewed_by_name: string | null;
  reviewed_at: string | null;
  published_skill_id: string | null;
  created_at: string;
}

export type PublishInstructionSkillProposalRequest = Partial<CreateInstructionSkillRequest>;

export interface PublishedInstructionSkillProposal {
  skill: InstructionSkill;
  proposal: InstructionSkillProposal;
}

export interface InstructionSkillCount {
  total: number;
  enabled: number;
}

export interface InstructionSkillSummary {
  tools: Record<string, InstructionSkillCount>;
  routes: Record<string, InstructionSkillCount>;
  /** Pending proposal count per tool id. */
  proposals?: Record<string, number>;
}

export const INSTRUCTION_SKILL_LIMITS = {
  nameMaxLength: 64,
  descriptionMaxLength: 1024,
  contentMaxLength: 48000,
  alwaysIncludeBudgetChars: 32000,
  maxSkillsPerOwner: 50,
} as const;

export const INSTRUCTION_SKILL_NAME_PATTERN = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;

export interface ToolGroup {
  id: string;
  name: string;
  description: string;
  sort_order: number;
  created_at: string;
  updated_at: string;
}

export type ToolAccessLevel = 'deny' | 'read' | 'read_write';
export type IndexAccessLevel = 'deny' | 'read';
export type AccessSummaryMode = 'admins_only' | 'everyone' | 'custom';

export interface ToolAccessEntryUpdate {
  principal_id: string;
  chat_access: ToolAccessLevel | null;
  workspace_access: ToolAccessLevel | null;
  mcp_access?: ToolAccessLevel | null;
}

export interface ToolAccessEntry extends ToolAccessEntryUpdate {
  display_name?: string | null;
  principal_detail?: string | null;
  member_count?: number | null;
  orphaned?: boolean;
}

export interface ToolAccessPolicy {
  tool_id: string;
  default_chat_access: ToolAccessLevel;
  default_workspace_access: ToolAccessLevel;
  default_mcp_access?: ToolAccessLevel;
  users: ToolAccessEntry[];
  groups: ToolAccessEntry[];
}

export interface IndexAccessEntryUpdate {
  principal_id: string;
  chat_access: IndexAccessLevel | null;
  workspace_access: IndexAccessLevel | null;
  mcp_access: IndexAccessLevel | null;
}

export interface IndexAccessPolicyUpdateRequest {
  default_chat_access: IndexAccessLevel;
  default_workspace_access: IndexAccessLevel;
  default_mcp_access: IndexAccessLevel;
  users: IndexAccessEntryUpdate[];
  groups: IndexAccessEntryUpdate[];
}

export interface IndexAccessPolicy {
  index_id: string;
  index_name: string;
  default_chat_access: IndexAccessLevel;
  default_workspace_access: IndexAccessLevel;
  default_mcp_access: IndexAccessLevel;
  users: ToolAccessEntry[];
  groups: ToolAccessEntry[];
}

export type AccessPolicyPreviewSubjectKind = 'user' | 'shared_credential';

export interface AccessPolicyPreviewDraft {
  default_chat_access: ToolAccessLevel;
  default_workspace_access: ToolAccessLevel;
  default_mcp_access: ToolAccessLevel;
  users: ToolAccessEntryUpdate[];
  groups: ToolAccessEntryUpdate[];
}

export interface AccessPolicyPreviewRequest {
  subject_kind: AccessPolicyPreviewSubjectKind;
  /** Required when subject_kind is 'user'; must be null for 'shared_credential'. */
  user_id: string | null;
  policy: AccessPolicyPreviewDraft;
}

export interface AccessPolicyPreviewRuleMatch {
  principal_kind: 'user' | 'group';
  principal_id: string;
  display_name: string;
  provider: string | null;
  level: ToolAccessLevel;
}

export interface AccessPolicyPreviewSurfaceResult {
  effective_level: ToolAccessLevel | 'not_applicable';
  source:
    | 'admin'
    | 'shared_credential_default'
    | 'not_applicable'
    | 'explicit_deny'
    | 'explicit_grant'
    | 'default';
  default_level: ToolAccessLevel;
  write_disabled_on_tool: boolean;
  winning_rules: AccessPolicyPreviewRuleMatch[];
  overridden_rules: AccessPolicyPreviewRuleMatch[];
}

export interface AccessPolicyPreviewResponse {
  subject_kind: AccessPolicyPreviewSubjectKind;
  user_id: string | null;
  is_admin: boolean;
  supports_write: boolean;
  chat: AccessPolicyPreviewSurfaceResult;
  workspace: AccessPolicyPreviewSurfaceResult;
  mcp: AccessPolicyPreviewSurfaceResult;
}

export interface CreateToolGroupRequest {
  name: string;
  description?: string;
  sort_order?: number;
}

export interface UpdateToolGroupRequest {
  name?: string;
  description?: string;
  sort_order?: number;
}

export interface ReorderToolGroupsRequest {
  group_ids: string[];
}

export interface CreateToolConfigRequest {
  name: string;
  tool_type: ToolType;
  enabled?: boolean;
  description?: string;
  connection_config: ConnectionConfig;
  max_results?: number;
  timeout_max_seconds?: number;
  allow_write?: boolean;
  group_id?: string | null;
  skip_indexing?: boolean;
}

export interface UpdateToolConfigRequest {
  name?: string;
  enabled?: boolean;
  description?: string;
  connection_config?: ConnectionConfig;
  max_results?: number;
  timeout_max_seconds?: number;
  allow_write?: boolean;
  sort_order?: number;
  group_id?: string | null;
}

export interface ReorderToolsRequest {
  tool_ids: string[];
}

export interface ExportToolConfigRequest {
  password: string;
}

export interface ImportToolConfigRequest {
  password: string;
  file_content: string;
}

export interface ToolTestRequest {
  tool_type: ToolType;
  connection_config: ConnectionConfig;
}

export interface ToolTestResponse {
  success: boolean;
  message: string;
  details?: Record<string, unknown>;
}

export interface DatabaseDiscoverOption {
  name: string;
  accessible: boolean;
  access_error?: string;
}

// PostgreSQL Database Discovery
export interface PostgresDiscoverRequest {
  host: string;
  port: number;
  user: string;
  password: string;
  // SSH tunnel fields
  ssh_tunnel_enabled?: boolean;
  ssh_tunnel_host?: string;
  ssh_tunnel_port?: number;
  ssh_tunnel_user?: string;
  ssh_tunnel_password?: string;
  ssh_tunnel_key_path?: string;
  ssh_tunnel_key_content?: string;
  ssh_tunnel_key_passphrase?: string;
}

export interface PostgresDiscoverResponse {
  success: boolean;
  databases: string[];
  database_options?: DatabaseDiscoverOption[];
  error?: string;
}

// MSSQL Database Discovery
export interface MssqlDiscoverRequest {
  host: string;
  port: number;
  user: string;
  password: string;
  // SSH tunnel fields
  ssh_tunnel_enabled?: boolean;
  ssh_tunnel_host?: string;
  ssh_tunnel_port?: number;
  ssh_tunnel_user?: string;
  ssh_tunnel_password?: string;
  ssh_tunnel_key_path?: string;
  ssh_tunnel_key_content?: string;
  ssh_tunnel_key_passphrase?: string;
}

export interface MssqlDiscoverResponse {
  success: boolean;
  databases: string[];
  database_options?: DatabaseDiscoverOption[];
  error?: string;
}

// MySQL Database Discovery
export interface MysqlDiscoverRequest {
  host?: string;
  port?: number;
  user?: string;
  password?: string;
  container?: string;
  docker_network?: string;
  // SSH tunnel fields
  ssh_tunnel_enabled?: boolean;
  ssh_tunnel_host?: string;
  ssh_tunnel_port?: number;
  ssh_tunnel_user?: string;
  ssh_tunnel_password?: string;
  ssh_tunnel_key_path?: string;
  ssh_tunnel_key_content?: string;
  ssh_tunnel_key_passphrase?: string;
}

export interface MysqlDiscoverResponse {
  success: boolean;
  databases: string[];
  database_options?: DatabaseDiscoverOption[];
  error?: string;
}

// InfluxDB Bucket Discovery
export interface InfluxdbDiscoverRequest {
  host: string;
  port?: number;
  use_https?: boolean;
  token: string;
  org: string;
  // SSH tunnel fields
  ssh_tunnel_enabled?: boolean;
  ssh_tunnel_host?: string;
  ssh_tunnel_port?: number;
  ssh_tunnel_user?: string;
  ssh_tunnel_password?: string;
  ssh_tunnel_key_path?: string;
  ssh_tunnel_key_content?: string;
  ssh_tunnel_key_passphrase?: string;
}

export interface InfluxdbDiscoverResponse {
  success: boolean;
  buckets: string[];
  database_options?: DatabaseDiscoverOption[];
  error?: string;
}

// PDM Schema Discovery
export interface PdmDiscoverRequest {
  host: string;
  port: number;
  user: string;
  password: string;
  database: string;
  // SSH tunnel fields
  ssh_tunnel_enabled?: boolean;
  ssh_tunnel_host?: string;
  ssh_tunnel_port?: number;
  ssh_tunnel_user?: string;
  ssh_tunnel_password?: string;
  ssh_tunnel_key_path?: string;
  ssh_tunnel_key_content?: string;
  ssh_tunnel_key_passphrase?: string;
}

export interface PdmDiscoverResponse {
  success: boolean;
  file_extensions: string[];
  variable_names: string[];
  document_count: number;
  error?: string;
}

// SSH Keypair Generation
export interface SSHKeyPairResponse {
  private_key: string;
  public_key: string;
  fingerprint: string;
}

// Heartbeat Status Types
export interface HeartbeatStatus {
  tool_id: string;
  alive: boolean;
  available?: boolean | null;
  latency_ms: number | null;
  error: string | null;
  reason?: string | null;
  checked_at: string;
}

export interface HeartbeatResponse {
  statuses: Record<string, HeartbeatStatus>;
}

// Tool type metadata for the wizard UI
export const TOOL_TYPE_INFO: Record<
  ToolType,
  { name: string; description: string; icon: string; recommended?: boolean }
> = {
  postgres: {
    name: 'PostgreSQL Database',
    description: 'Connect to a PostgreSQL database to execute SQL queries',
    icon: 'database',
  },
  mysql: {
    name: 'MySQL / MariaDB',
    description: 'Connect to a MySQL or MariaDB database to execute SQL queries',
    icon: 'database',
  },
  mssql: {
    name: 'MSSQL / SQL Server',
    description: 'Connect to Microsoft SQL Server or Azure SQL database',
    icon: 'database',
  },
  influxdb: {
    name: 'InfluxDB (Flux)',
    description: 'Connect to InfluxDB 2.x to execute Flux queries',
    icon: 'database',
  },
  http_api: {
    name: 'HTTP API',
    description: 'Connect to an HTTP or HTTPS API through a Ragtime-managed credential broker',
    icon: 'globe',
  },
  odoo_shell: {
    name: 'Odoo Shell',
    description: 'Connect to an Odoo instance via Docker to run ORM commands',
    icon: 'terminal',
  },
  ssh_shell: {
    name: 'SSH Shell',
    description: 'Connect to a remote server via SSH to run shell commands',
    icon: 'server',
  },
  windows_shell: {
    name: 'Windows Remote',
    description: 'Connect to a Windows host via SSH and run PowerShell commands',
    icon: 'terminal',
    recommended: true,
  },
  filesystem_indexer: {
    name: 'Filesystem Indexer',
    description:
      'Index files from a filesystem path (Docker volume, SMB, NFS, or local) for semantic search',
    icon: 'folder',
  },
  solidworks: {
    name: 'SolidWorks',
    description:
      'Read features, sketches, dimensions, mates and mass properties from SolidWorks on a Windows machine',
    icon: 'box',
  },
  solidworks_pdm: {
    name: 'SolidWorks PDM',
    description: 'Index SolidWorks PDM documents with metadata for semantic search',
    icon: 'folder',
  },
};

// Filesystem mount type metadata for the wizard UI
// Note: 'local' type exists in backend but hidden from UI since Docker Volume handles it
export const MOUNT_TYPE_INFO: Record<
  string,
  { name: string; description: string; recommended?: boolean }
> = {
  docker_volume: {
    name: 'Docker Volume',
    description: 'Browse files from mounted Docker volumes',
  },
  smb: {
    name: 'SMB/CIFS Share',
    description: 'Windows network share (requires credentials)',
  },
  nfs: {
    name: 'NFS Mount',
    description: 'Unix/Linux network filesystem mount',
  },
};

// Filesystem indexer types
export type FilesystemIndexStatus = 'pending' | 'indexing' | 'completed' | 'failed' | 'cancelled';

export interface FilesystemIndexJob {
  id: string;
  tool_config_id: string;
  status: FilesystemIndexStatus;
  index_name: string;
  progress_percent: number;
  total_files: number;
  processed_files: number;
  skipped_files: number;
  total_chunks: number;
  processed_chunks: number;
  error_message: string | null;
  cancel_requested: boolean;
  // Collection phase progress (for slow network filesystems)
  files_scanned: number;
  dirs_scanned: number;
  current_directory: string | null;
  // Timing
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
  warnings?: IndexingWarnings | null;
}

export interface FilesystemTestResponse {
  success: boolean;
  message: string;
  file_count?: number;
  sample_files?: string[];
}

export interface FilesystemIndexStats {
  index_name: string;
  embedding_count: number;
  file_count: number;
  last_indexed: string | null;
  // Memory usage (FAISS RAM estimate)
  chunk_count?: number;
  estimated_memory_mb?: number;
  // pgvector disk storage size
  pgvector_size_mb?: number;
  // Vector store info
  vector_store_type?: 'pgvector' | 'faiss' | 'auto';
  pgvector_count?: number;
  faiss_count?: number;
}

export interface TriggerFilesystemIndexRequest {
  search_mode?: SearchMode | null;
  adopt_search_settings?: boolean;
  full_reindex?: boolean;
}

// Filesystem Analysis Types
export type FilesystemAnalysisStatus =
  | 'pending'
  | 'scanning'
  | 'analyzing'
  | 'completed'
  | 'failed';

export interface FilesystemAnalysisResult {
  total_files: number;
  total_size_bytes: number;
  total_size_mb: number;
  estimated_chunks: number;
  estimated_index_size_mb: number;
  file_type_stats: FileTypeStats[];
  suggested_exclusions: string[];
  warnings: string[];
  chunk_size: number;
  chunk_overlap: number;
  analysis_duration_seconds: number;
  directories_scanned: number;
}

export interface FilesystemAnalysisJob {
  id: string;
  tool_config_id: string;
  status: FilesystemAnalysisStatus;
  progress_percent: number;
  files_scanned: number;
  dirs_scanned: number;
  total_dirs_to_scan: number;
  current_directory: string;
  error_message: string | null;
  created_at: string;
  completed_at: string | null;
  result: FilesystemAnalysisResult | null;
}

// Mount discovery types
export interface MountInfo {
  container_path: string;
  host_path: string;
  read_only: boolean;
  mount_type: string;
}

export interface DirectoryEntry {
  name: string;
  path: string;
  is_dir: boolean;
  size?: number;
}

export interface BrowseResponse {
  path: string;
  entries: DirectoryEntry[];
  error?: string;
}

export interface MountDiscoveryResponse {
  mounts: MountInfo[];
  suggested_paths: string[];
  docker_compose_example: string;
}

// Container Capabilities Response
export interface ContainerCapabilitiesResponse {
  /** Whether the container is running in privileged mode */
  privileged: boolean;
  /** Whether the container has CAP_SYS_ADMIN capability */
  has_sys_admin: boolean;
  /** Whether the container can perform mount operations (SMB/NFS) */
  can_mount: boolean;
  /** Human-readable explanation of the capabilities status */
  message: string;
}

// NFS Discovery Types
export interface NFSExport {
  export_path: string;
  allowed_hosts: string;
}

export interface NFSDiscoveryResponse {
  success: boolean;
  exports: NFSExport[];
  error?: string;
}

// SMB Discovery Types
export interface SMBShare {
  name: string;
  share_type: string;
  comment: string;
}

export interface SMBDiscoveryResponse {
  success: boolean;
  shares: SMBShare[];
  error?: string;
}

// =============================================================================
// Schema Indexer Types (SQL Database Schema Indexing)
// =============================================================================

export type SchemaIndexStatus = 'pending' | 'indexing' | 'completed' | 'failed' | 'cancelled';

export interface SchemaIndexJob {
  id: string;
  tool_config_id: string;
  status: SchemaIndexStatus;
  index_name: string;
  progress_percent: number;
  total_tables: number;
  processed_tables: number;
  introspected_tables: number;
  total_chunks: number;
  processed_chunks: number;
  error_message: string | null;
  cancel_requested: boolean;
  status_detail: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface SchemaIndexStatusResponse {
  enabled: boolean;
  last_indexed: string | null;
  schema_hash: string | null;
  interval_hours: number;
  embedding_count: number;
  current_job: SchemaIndexJob | null;
}

export interface SchemaIndexStats {
  embedding_count: number;
  table_count: number;
  last_indexed: string | null;
  schema_hash: string | null;
  // Memory estimation for schema index (pgvector storage, not process RAM)
  embedding_dimension?: number;
  estimated_memory_mb?: number;
}

// =============================================================================
// SolidWorks PDM Indexer Types
// =============================================================================

export type PdmIndexStatus = 'pending' | 'indexing' | 'completed' | 'failed' | 'cancelled';

export interface PdmIndexJob {
  id: string;
  tool_config_id: string;
  status: PdmIndexStatus;
  index_name: string;
  progress_percent: number;
  total_documents: number;
  processed_documents: number;
  skipped_documents: number;
  total_chunks: number;
  processed_chunks: number;
  error_message: string | null;
  cancel_requested: boolean;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface PdmIndexStatusResponse {
  last_indexed: string | null;
  document_count: number;
  embedding_count: number;
  current_job: PdmIndexJob | null;
}

export interface PdmIndexStats {
  document_count: number;
  embedding_count: number;
  last_indexed_at: string | null;
}

// =============================================================================
// Chat Types
// =============================================================================

export interface ToolCallRecord {
  tool: string;
  input?: Record<string, unknown>;
  output?: string;
  connection?: ToolConnectionRef;
  presentation?: ToolPresentation;
  mcp?: ToolMcpMetadata;
}

export interface ToolMcpMetadata {
  ok?: boolean;
  server_id?: string;
  server_name?: string;
  tool_name?: string;
  request?: Record<string, unknown>;
  response?: Record<string, unknown>;
}

export interface ToolConnectionRef {
  tool_config_id: string;
  tool_config_name?: string;
  tool_type?: string;
  connection_mode?: string;
}

export interface ToolPresentation {
  kind?: string;
  rerun_kind?: string;
  [key: string]: string | undefined;
}

export interface ContentEvent {
  type: 'content';
  channel?: 'final';
  content: string;
}

export interface ToolCallEvent {
  type: 'tool';
  channel?: 'commentary';
  tool: string;
  input?: Record<string, unknown>;
  output?: string;
  connection?: ToolConnectionRef;
  presentation?: ToolPresentation;
  mcp?: ToolMcpMetadata;
}

export interface ReasoningEvent {
  type: 'reasoning';
  channel?: 'analysis';
  content: string;
  duration_seconds?: number;
}

export interface ErrorMessageEvent {
  type: 'error';
  channel?: 'final';
  content: string;
  code?: string;
  message?: string;
  reason?: string;
  next_step?: string;
  request_id?: string;
  reason_code?: string;
}

export interface ContentProtectionDenialEvent {
  type: 'content_protection_denial';
  channel: 'final';
  code: string;
  public_reason: string;
  request_id: string;
  timestamp: string;
}

export type MessageEvent =
  | ContentEvent
  | ToolCallEvent
  | ReasoningEvent
  | ErrorMessageEvent
  | ContentProtectionDenialEvent;

/** Public, user-safe detail returned for a content-protection refusal. */
export interface PublicErrorDetail {
  code: string;
  message: string;
  reason: string;
  next_step: string;
  request_id: string;
  reason_code?: string;
  denial_message_id?: string;
}

// Multimodal content types
export interface TextContent {
  type: 'text';
  text: string;
}

export interface ImageUrl {
  url: string;
  detail?: 'auto' | 'low' | 'high';
}

export interface ImageContent {
  type: 'image_url';
  image_url: ImageUrl;
}

export interface FileContent {
  type: 'file';
  file_path?: string;
  filename: string;
  mime_type?: string;
  attachment_id?: string;
  attachment_source?: 'chat_upload' | 'userspace_path';
  size_bytes?: number;
  expires_at?: string;
}

export type ContentPart = TextContent | ImageContent | FileContent;

export interface ChatAttachmentUploadResponse {
  attachment_id: string;
  attachment_source: 'chat_upload';
  filename: string;
  mime_type: string;
  size_bytes: number;
  expires_at: string;
}

export interface MessageSnapshotRestore {
  snapshot_id: string;
  restore_message_count: number;
  created_at: string;
}

export interface ChatMessage {
  role: 'user' | 'assistant' | 'system' | 'compaction';
  content: string | ContentPart[]; // Support both simple string and multimodal array
  timestamp: string;
  message_id?: string; // Stable per-message identifier (post-upgrade only)
  tool_calls?: ToolCallRecord[]; // Compatibility mirror derived from events when available
  events?: MessageEvent[]; // Preferred: chronological events
  snapshot_restore?: MessageSnapshotRestore; // Per-message snapshot link (when present)
}

export interface UpdateConversationCompactionRequest {
  message_id?: string;
  message_index?: number;
  summary: string;
  create_revision_branch?: boolean;
}

// Streaming event types
export type StreamEventType = 'content' | 'tool_start' | 'tool_end' | 'reasoning' | 'error';

export interface ToolCallInfo {
  tool: string;
  input?: Record<string, unknown>;
  output?: string;
  connection?: ToolConnectionRef;
}

export interface StreamEvent {
  type: StreamEventType;
  content?: string; // For 'content' events
  toolCall?: ToolCallInfo; // For 'tool_start' and 'tool_end' events
  reasoning?: string; // For 'reasoning' events (thinking/reasoning content)
  error?: string; // For 'error' events
}

export type ToolOutputMode = 'default' | 'show' | 'hide' | 'auto';

export interface Conversation {
  id: string;
  title: string;
  model: string;
  user_id?: string;
  workspace_id?: string | null;
  workspaceId?: string | null;
  username?: string;
  display_name?: string;
  messages: ChatMessage[];
  message_count?: number | null;
  total_tokens: number;
  active_task_id: string | null; // ID of currently running background task
  active_branch_id?: string | null; // ID of currently active chat branch
  disabled_builtin_tool_ids?: string[];
  subagents_enabled?: boolean;
  parent_conversation_id?: string | null;
  subagent_role?: string | null;
  subagent_index?: number | null;
  subagent_conversation_ids?: string[];
  is_subagent?: boolean;
  read_only?: boolean;
  tool_selection_mode?: ToolSelectionMode;
  tool_output_mode: ToolOutputMode; // Per-conversation tool output preference
  created_at: string;
  updated_at: string;
  last_denial_message_id?: string | null;
}

export type ConversationWindowMetadata = Omit<Conversation, 'messages'>;

export interface ConversationMessagePreview {
  role: string;
  content: string;
  timestamp: string;
  message_id?: string | null;
  content_truncated: boolean;
  has_details: boolean;
  /** Safe denial events may be included so an initial window can render a notice. */
  events?: MessageEvent[] | null;
}

export type ConversationWindowEntry = {
  index: number;
  key: string;
} & (
  | { state: 'ready'; message: ChatMessage; preview: null }
  | { state: 'deferred'; message: null; preview: ConversationMessagePreview }
);

export interface ConversationMessageWindow {
  conversation: ConversationWindowMetadata;
  revision: string;
  total_message_count: number;
  entries: ConversationWindowEntry[];
  next_cursor: string | null;
  has_more: boolean;
  legacy_conversation: Conversation | null;
}

export interface ConversationSummary {
  id: string;
  title: string;
  model: string;
  user_id?: string | null;
  workspace_id?: string | null;
  workspaceId?: string | null;
  username?: string | null;
  display_name?: string | null;
  message_count: number;
  total_tokens: number;
  active_task_id: string | null;
  active_branch_id?: string | null;
  subagents_enabled?: boolean;
  parent_conversation_id?: string | null;
  subagent_role?: string | null;
  subagent_index?: number | null;
  subagent_conversation_ids?: string[];
  is_subagent?: boolean;
  read_only?: boolean;
  created_at: string;
  updated_at: string;
  last_denial_message_id?: string | null;
}

/** Metadata for a selected-user conversation share received by the current user. */
export interface ReceivedConversationShare {
  id: string;
  conversation_id: string;
  title: string;
  owner_username: string;
  owner_display_name: string | null;
  share_token: string;
  label: string | null;
  granted_role: 'viewer' | 'editor';
  scope_anchor_message_idx: number | null;
  scope_direction: 'forward' | 'backward' | null;
  /** Immutable share creation timestamp used for keyset pagination. */
  created_at: string;
}

export interface ConversationCountResponse {
  count: number;
}

export type ConversationBranchKind = 'edit' | 'delete' | 'replay';

export interface ConversationBranchSummary {
  id: string;
  conversation_id: string;
  parent_branch_id?: string | null;
  branch_point_index: number;
  branch_kind?: ConversationBranchKind | null;
  message_count: number;
  associated_snapshot_id?: string | null;
  created_by_user_id?: string | null;
  created_by_username?: string | null;
  created_at: string;
}

export interface ConversationBranchPointInfo {
  branch_point_index: number;
  branches: ConversationBranchSummary[];
  active_branch_id?: string | null;
}

export interface CreateConversationBranchRequest {
  from_message_index: number;
  branch_kind?: ConversationBranchKind | null;
  auto_snapshot?: boolean;
}

export interface EditResendRequest extends SendMessageRequest {
  from_message_index: number;
  branch_kind?: ConversationBranchKind;
  auto_snapshot?: boolean;
}

export interface EditResendResponse {
  branch: ConversationBranchSummary;
  conversation: Conversation;
  task: ChatTask;
}

export interface MessageSnapshotRestoreResponse {
  conversation: Conversation;
  restored_snapshot_id: string;
  restored_message_count: number;
}

export interface SwitchConversationBranchRequest {
  branch_id: string;
}

export interface ConversationWorkspaceStateResponse {
  conversations: Conversation[];
  interrupted_conversation_ids: string[];
}

export interface WorkspaceConversationStateSummaryRequest {
  workspace_ids: string[];
}

export interface WorkspaceConversationStateSummaryItem {
  workspace_id: string;
  has_live_task: boolean;
  has_interrupted_task: boolean;
}

export interface WorkspaceConversationSearchRequest {
  workspace_ids: string[];
  query: string;
}

export interface WorkspaceConversationSearchMatch {
  workspace_id: string;
  conversation_id: string;
  conversation_title: string;
  snippet?: string | null;
}

export interface WorkspaceConversationSearchResponse {
  matches: WorkspaceConversationSearchMatch[];
}

export interface ConversationBranchSearchRequest {
  conversation_ids: string[];
  query: string;
}

export interface ConversationBranchSearchMatch {
  conversation_id: string;
  branch_id: string;
  branch_kind?: ConversationBranchKind | null;
  branch_point_index: number;
  snippet?: string | null;
  preserved_messages?: ChatMessage[];
}

export interface ConversationBranchSearchResponse {
  matches: ConversationBranchSearchMatch[];
}

export interface WorkspaceChatStateResponse {
  conversations: Conversation[];
  interrupted_conversation_ids: string[];
  selected_conversation_id: string | null;
  active_task: ChatTask | null;
  interrupted_task: ChatTask | null;
}

export interface CreateConversationRequest {
  title?: string;
  model?: string;
  workspace_id?: string;
}

export interface SendMessageRequest {
  message: string;
  stream?: boolean;
  client_clock?: ClientClockContext;
  ui_theme?: UiThemeContext;
}

export type QueuedMessageSegment =
  | { type: 'text'; text: string }
  | { type: 'ref'; reference: ChatContextReference };

export interface QueuedMessageItem {
  id: string;
  conversation_id: string;
  message: string;
  segments: QueuedMessageSegment[];
  request_context: Record<string, unknown>;
  seq: string;
  dispatch_error: string | null;
  created_at: string;
}

export interface ConversationMessageQueue {
  items: QueuedMessageItem[];
  active_task_id: string | null;
  held: boolean;
}

export type QueueMessageResponse =
  | { status: 'started'; task: ChatTask }
  | { status: 'queued'; item: QueuedMessageItem };

export type QueueDispatchResponse =
  | { status: 'started'; task: ChatTask }
  | { status: 'busy' | 'empty' };

export interface ChatContextReference {
  id: string;
  path: string;
  startLine?: number;
  endLine?: number;
  content?: string;
  contentTruncated?: boolean;
  source: 'selection' | 'file';
}

/** Browser color mode + theme pack, sent with each turn so HTML components can match the UI. */
export interface UiThemeContext {
  mode: 'light' | 'dark';
  pack: string;
}

export interface ClientClockContext {
  epoch_ms: number;
  timezone?: string | null;
  utc_offset_minutes: number;
}

export interface SendMessageResponse {
  message: ChatMessage;
  conversation: Conversation;
}

export interface ConversationMember {
  user_id: string;
  role: WorkspaceRole; // Reuse existing WorkspaceRole type
}

export interface UpdateConversationMembersRequest {
  members: ConversationMember[];
}

export interface ConversationToolOptionState {
  write_access_enabled?: boolean;
  read_only_enabled?: boolean;
}

export interface WorkspaceToolOptionState {
  write_access_enabled?: boolean;
}

export interface UpdateConversationToolsRequest {
  tool_config_ids: string[];
  tool_group_ids?: string[];
  tool_selection_mode?: ToolSelectionMode;
  disabled_builtin_tool_ids?: string[];
  subagents_enabled?: boolean;
  tool_options?: Record<string, ConversationToolOptionState>;
}

export interface ConversationToolsResponse {
  tool_config_ids: string[];
  tool_group_ids: string[];
  tool_selection_mode: 'default_all' | 'custom';
  disabled_builtin_tool_ids: string[];
  subagents_enabled: boolean;
  tool_options?: Record<string, ConversationToolOptionState>;
}

// =============================================================================
// User Space Types
// =============================================================================

export type WorkspaceRole = 'owner' | 'editor' | 'viewer';
export type UserSpaceArtifactType = 'module_ts';
export type SqlitePersistenceMode = 'include' | 'exclude';
export type UserSpaceWorkspaceDeletionPhase = 'queued' | 'deleting' | 'refreshing' | 'failed';
export type UserSpaceWorkspaceDeleteTaskPhase =
  | 'queued'
  | 'stopping_runtime'
  | 'deleting_conversations'
  | 'deleting_workspace'
  | 'completed'
  | 'failed';
export type UserSpaceWorkspaceCreateTaskPhase =
  | 'queued'
  | 'creating_workspace'
  | 'bootstrapping_files'
  | 'creating_conversation'
  | 'completed'
  | 'failed';
export type UserSpaceWorkspaceDuplicateTaskPhase =
  | 'queued'
  | 'creating_workspace'
  | 'copying_files'
  | 'creating_conversation'
  | 'completed'
  | 'failed';
export type UserSpaceWorkspaceArchiveFormat = 'zip' | 'tar.gz';
export type UserSpaceWorkspaceArchiveExportTaskPhase =
  | 'queued'
  | 'collecting_workspace'
  | 'building_archive'
  | 'completed'
  | 'failed';
export type UserSpaceWorkspaceArchiveImportTaskPhase =
  | 'queued'
  | 'extracting_archive'
  | 'importing_files'
  | 'importing_metadata'
  | 'importing_snapshots'
  | 'importing_chats'
  | 'completed'
  | 'failed';
export type UserSpaceWorkspaceScmImportTaskPhase =
  | 'queued'
  | 'previewing'
  | 'preview_ready'
  | 'cloning'
  | 'importing'
  | 'backfilling'
  | 'completed'
  | 'failed';
export type UserSpaceRuntimeRestartBatchTaskPhase =
  | 'queued'
  | 'restarting'
  | 'completed'
  | 'completed_with_failures'
  | 'failed';
export type UserSpaceRuntimeRestartWorkspacePhase =
  | 'queued'
  | 'restarting'
  | 'completed'
  | 'skipped'
  | 'failed';

export interface UserSpaceWorkspaceMember {
  user_id: string;
  role: WorkspaceRole;
}

export type UserSpaceWorkspaceScmProvider = 'github' | 'gitlab' | 'generic';
export type UserSpaceWorkspaceScmDirection = 'import' | 'export';
export type UserSpaceWorkspaceScmRemoteRole = 'upstream' | 'publish';
export type UserSpaceWorkspaceScmAutoSyncPolicy = 'manual' | 'auto_push';
export type UserSpaceWorkspaceScmPreviewState =
  | 'missing_remote'
  | 'missing_branch'
  | 'up_to_date'
  | 'safe'
  | 'destructive';

export interface UserSpaceWorkspaceScmStatus {
  connected: boolean;
  git_url?: string | null;
  git_branch?: string | null;
  provider?: UserSpaceWorkspaceScmProvider | null;
  repo_visibility?: RepoVisibility | null;
  has_stored_token: boolean;
  remote_role?: UserSpaceWorkspaceScmRemoteRole | null;
  auto_sync_policy?: UserSpaceWorkspaceScmAutoSyncPolicy | null;
  auto_pull_enabled?: boolean;
  auto_push_interval_seconds?: number;
  auto_push_start_minute?: number | null;
  auto_push_timezone?: string | null;
  auto_pull_interval_seconds?: number;
  auto_pull_start_minute?: number | null;
  auto_pull_timezone?: string | null;
  sync_paused?: boolean;
  sync_paused_reason?: string | null;
  connected_at?: string | null;
  last_sync_at?: string | null;
  last_sync_direction?: UserSpaceWorkspaceScmDirection | null;
  last_sync_status?: string | null;
  last_sync_message?: string | null;
  last_remote_commit_hash?: string | null;
  last_synced_snapshot_id?: string | null;
  last_setup_prompt?: string | null;
}

export interface UserSpaceWorkspace {
  id: string;
  name: string;
  description?: string | null;
  sqlite_persistence_mode: SqlitePersistenceMode;
  owner_user_id: string;
  owner_username?: string | null;
  owner_display_name?: string | null;
  tool_selection_mode?: ToolSelectionMode;
  selected_tool_ids: string[];
  selected_tool_group_ids: string[];
  tool_options?: Record<string, WorkspaceToolOptionState>;
  conversation_ids: string[];
  members: UserSpaceWorkspaceMember[];
  scm?: UserSpaceWorkspaceScmStatus | null;
  archive_export_task_id?: string | null;
  archive_export_task_phase?: UserSpaceWorkspaceArchiveExportTaskPhase | null;
  archive_import_task_id?: string | null;
  archive_import_task_phase?: UserSpaceWorkspaceArchiveImportTaskPhase | null;
  scm_import_task_id?: string | null;
  scm_import_task_phase?: UserSpaceWorkspaceScmImportTaskPhase | null;
  created_at: string;
  updated_at: string;
}

export interface UserSpaceWorkspaceScmConnectionRequest {
  git_url: string;
  git_branch?: string;
  git_token?: string;
  repo_visibility?: RepoVisibility;
}

export interface UserSpaceWorkspaceScmConnectionResponse {
  workspace_id: string;
  scm: UserSpaceWorkspaceScmStatus;
}

export interface UserSpaceWorkspaceScmPreviewRequest {
  git_url?: string;
  git_branch?: string;
  git_token?: string;
  create_repo_if_missing?: boolean;
  create_repo_private?: boolean;
  create_repo_description?: string;
  force_overwrite?: boolean;
}

export interface UserSpaceWorkspaceScmPreviewResponse {
  workspace_id: string;
  direction: UserSpaceWorkspaceScmDirection;
  state: UserSpaceWorkspaceScmPreviewState;
  summary: string;
  state_explanation?: string | null;
  git_url: string;
  git_branch: string;
  provider: UserSpaceWorkspaceScmProvider;
  repo_visibility?: RepoVisibility | null;
  local_changed: boolean;
  remote_changed: boolean;
  local_has_uncommitted_changes: boolean;
  will_overwrite_local: boolean;
  will_overwrite_remote: boolean;
  can_proceed_without_force: boolean;
  workspace_head_commit_hash?: string | null;
  remote_head_commit_hash?: string | null;
  last_synced_remote_commit_hash?: string | null;
  head_commits_match: boolean;
  local_commit_hash?: string | null;
  remote_commit_hash?: string | null;
  current_snapshot_id?: string | null;
  changed_files_sample: string[];
  preview_token?: string | null;
  preview_expires_at?: string | null;
}

export interface UserSpaceWorkspaceScmImportRequest extends UserSpaceWorkspaceScmPreviewRequest {
  overwrite_preview_token?: string;
}

export interface UserSpaceWorkspaceScmExportRequest extends UserSpaceWorkspaceScmPreviewRequest {
  overwrite_preview_token?: string;
}

export interface UserSpaceWorkspaceScmSyncResponse {
  workspace_id: string;
  direction: UserSpaceWorkspaceScmDirection;
  state: string;
  summary: string;
  scm: UserSpaceWorkspaceScmStatus;
  snapshot?: UserSpaceSnapshot | null;
  remote_commit_hash?: string | null;
  suggested_setup_prompt?: string | null;
}

export interface UserSpaceWorkspaceScmSettingsRequest {
  remote_role?: UserSpaceWorkspaceScmRemoteRole;
  auto_sync_policy?: UserSpaceWorkspaceScmAutoSyncPolicy;
  auto_pull_enabled?: boolean;
  auto_push_interval_seconds?: number;
  auto_push_start_minute?: number | null;
  auto_push_timezone?: string | null;
  auto_pull_interval_seconds?: number;
  auto_pull_start_minute?: number | null;
  auto_pull_timezone?: string | null;
  clear_sync_paused?: boolean;
  clear_git_token?: boolean;
}

export interface UserSpaceWorkspaceArchiveExportRequest {
  archive_format?: UserSpaceWorkspaceArchiveFormat;
  include_snapshots?: boolean;
  include_chat_history?: boolean;
}

export interface UserSpaceWorkspaceDeleteTask {
  task_id: string;
  workspace_id: string;
  workspace_name: string;
  phase: UserSpaceWorkspaceDeleteTaskPhase;
  error?: string | null;
  queued_at: string;
  updated_at: string;
}

export interface UserSpaceWorkspaceCreateTask {
  task_id: string;
  workspace_id?: string | null;
  workspace_name?: string | null;
  phase: UserSpaceWorkspaceCreateTaskPhase;
  error?: string | null;
  queued_at: string;
  updated_at: string;
}

export interface UserSpaceWorkspaceDuplicateTask {
  task_id: string;
  source_workspace_id: string;
  source_workspace_name: string;
  workspace_id?: string | null;
  workspace_name?: string | null;
  phase: UserSpaceWorkspaceDuplicateTaskPhase;
  error?: string | null;
  queued_at: string;
  updated_at: string;
}

export interface UserSpaceWorkspaceArchiveExportTask {
  task_id: string;
  workspace_id: string;
  workspace_name: string;
  archive_format: UserSpaceWorkspaceArchiveFormat;
  include_snapshots: boolean;
  include_chat_history: boolean;
  phase: UserSpaceWorkspaceArchiveExportTaskPhase;
  warnings: string[];
  archive_file_name?: string | null;
  archive_size_bytes?: number | null;
  total_files: number;
  processed_files: number;
  total_bytes: number;
  processed_bytes: number;
  current_file_path?: string | null;
  error?: string | null;
  queued_at: string;
  updated_at: string;
}

export interface UserSpaceWorkspaceArchiveExportListItem {
  task_id: string;
  workspace_id: string;
  workspace_name: string;
  archive_format: UserSpaceWorkspaceArchiveFormat;
  include_snapshots: boolean;
  include_chat_history: boolean;
  archive_file_name: string;
  archive_size_bytes: number;
  created_at: string;
  warnings: string[];
}

export interface UserSpaceWorkspaceArchiveExportListResponse {
  workspace_id: string;
  exports: UserSpaceWorkspaceArchiveExportListItem[];
}

export interface DeleteUserSpaceWorkspaceArchiveExportResponse {
  success: boolean;
  task_id: string;
}

export interface UserSpaceWorkspaceArchiveImportTask {
  task_id: string;
  workspace_id: string;
  workspace_name: string;
  archive_format?: UserSpaceWorkspaceArchiveFormat | null;
  include_snapshots: boolean;
  include_chat_history: boolean;
  phase: UserSpaceWorkspaceArchiveImportTaskPhase;
  warnings: string[];
  imported_chat_count: number;
  imported_snapshot_count: number;
  error?: string | null;
  queued_at: string;
  updated_at: string;
}

export interface UserSpaceWorkspaceScmImportTask {
  task_id: string;
  workspace_id: string;
  workspace_name: string;
  git_url: string;
  git_branch: string;
  phase: UserSpaceWorkspaceScmImportTaskPhase;
  progress: number;
  error?: string | null;
  scm?: UserSpaceWorkspaceScmStatus | null;
  suggested_setup_prompt?: string | null;
  remote_commit_hash?: string | null;
  summary?: string | null;
  preview?: UserSpaceWorkspaceScmPreviewResponse | null;
  queued_at: string;
  updated_at: string;
}

export interface UserSpaceRuntimeRestartWorkspaceTask {
  workspace_id: string;
  workspace_name: string;
  phase: UserSpaceRuntimeRestartWorkspacePhase;
  error?: string | null;
  runtime_operation_phase?: UserSpaceRuntimeOperationPhase | null;
  started_at?: string | null;
  updated_at: string;
}

export interface UserSpaceRuntimeRestartBatchTask {
  task_id: string;
  phase: UserSpaceRuntimeRestartBatchTaskPhase;
  total_workspaces: number;
  completed_workspaces: number;
  failed_workspaces: number;
  skipped_workspaces: number;
  current_workspace_id?: string | null;
  current_workspace_name?: string | null;
  error?: string | null;
  queued_at: string;
  started_at?: string | null;
  updated_at: string;
  workspace_results: UserSpaceRuntimeRestartWorkspaceTask[];
}

export interface UserSpaceAvailableTool {
  id: string;
  name: string;
  tool_type: string;
  description?: string | null;
  group_id?: string | null;
  group_name?: string | null;
  available?: boolean;
  disabled_reason?: string | null;
  allow_write?: boolean;
  access_level?: 'deny' | 'read' | 'read_write';
}

export type ToolSelectionMode = 'default_all' | 'custom';

export interface CreateUserSpaceWorkspaceRequest {
  name?: string;
  description?: string;
  sqlite_persistence_mode?: SqlitePersistenceMode;
  tool_selection_mode?: ToolSelectionMode;
  selected_tool_ids?: string[];
  selected_tool_group_ids?: string[];
}

export interface DuplicateUserSpaceWorkspaceRequest {
  name?: string;
  copy_files?: boolean;
  copy_metadata?: boolean;
  copy_chats?: boolean;
  copy_mounts?: boolean;
}

export interface UpdateUserSpaceWorkspaceRequest {
  name?: string;
  description?: string;
  sqlite_persistence_mode?: SqlitePersistenceMode;
  tool_selection_mode?: ToolSelectionMode;
  selected_tool_ids?: string[];
  selected_tool_group_ids?: string[];
  tool_options?: Record<string, WorkspaceToolOptionState>;
  owner_user_id?: string;
}

export interface UpdateUserSpaceWorkspaceMembersRequest {
  members: UserSpaceWorkspaceMember[];
}

export type WorkspaceAgentGrantMode = 'read' | 'read_write';
export type WorkspaceSqliteGrantMode = 'none' | 'read' | 'read_write';

export interface WorkspaceAgentGrant {
  id: string;
  source_workspace_id: string;
  source_workspace_name?: string | null;
  target_workspace_id: string;
  target_workspace_name?: string | null;
  access_mode: WorkspaceAgentGrantMode;
  sqlite_access_mode: WorkspaceSqliteGrantMode;
  granted_by_user_id: string;
  granted_by_username?: string | null;
  expires_at?: string | null;
  created_at: string;
  updated_at: string;
}

export interface UpsertWorkspaceAgentGrantRequest {
  target_workspace_id: string;
  access_mode: WorkspaceAgentGrantMode;
  sqlite_access_mode?: WorkspaceSqliteGrantMode;
}

export interface RevokeWorkspaceAgentGrantResponse {
  source_workspace_id: string;
  target_workspace_id: string;
  revoked: boolean;
}

export interface UserSpaceWorkspaceEnvVar {
  key: string;
  has_value: boolean;
  description?: string | null;
  source?: 'workspace' | 'global';
  read_only?: boolean;
  inherited?: boolean;
  created_at: string;
  updated_at: string;
}

export interface UpsertUserSpaceWorkspaceEnvVarRequest {
  key: string;
  value?: string;
  new_key?: string;
  description?: string;
}

export interface DeleteUserSpaceWorkspaceEnvVarResponse {
  success: boolean;
  key: string;
}

export interface UpsertUserSpaceGlobalEnvVarRequest {
  key: string;
  value?: string;
  new_key?: string;
  description?: string;
}

export interface DeleteUserSpaceGlobalEnvVarResponse {
  success: boolean;
  key: string;
}

export interface UserSpaceObjectStorageBucket {
  id?: string;
  backend_id?: string;
  name: string;
  description?: string | null;
  public_prefix: string;
  private_prefix: string;
  is_default: boolean;
  created_at: string;
  updated_at: string;
}

export interface UserSpaceObjectStorageConfig {
  workspace_id: string;
  region: string;
  endpoint_env_key: string;
  access_key_env_key: string;
  secret_key_env_key: string;
  default_bucket_name?: string | null;
  public_object_search_paths: string[];
  private_object_dir?: string | null;
  buckets: UserSpaceObjectStorageBucket[];
}

export interface CreateUserSpaceObjectStorageBucketRequest {
  name: string;
  description?: string | null;
  make_default?: boolean;
}

export interface UpdateUserSpaceObjectStorageBucketRequest {
  description?: string | null;
  make_default?: boolean | null;
  new_name?: string | null;
}

export interface DeleteUserSpaceObjectStorageBucketResponse {
  success: boolean;
  bucket_name: string;
  workspace_id: string;
}

export type UserSpaceObjectStorageEntryType = 'object' | 'prefix';

export interface UserSpaceObjectStorageEntry {
  name: string;
  key: string;
  entry_type: UserSpaceObjectStorageEntryType;
  size_bytes: number;
  updated_at?: string | null;
  content_type?: string | null;
  object_count: number;
}

export interface UserSpaceObjectStorageListResponse {
  workspace_id: string;
  bucket_name: string;
  prefix: string;
  parent_prefix?: string | null;
  entries: UserSpaceObjectStorageEntry[];
  total_objects: number | null;
  total_bytes: number | null;
  next_continuation_token: string | null;
  is_truncated: boolean;
}

export type ObjectStorageMigrationState =
  | 'pending'
  | 'copying'
  | 'verifying'
  | 'completed'
  | 'failed';

export interface ObjectStorageMigrationJob {
  id: string;
  workspace_id: string;
  state: ObjectStorageMigrationState;
  objects_copied: number;
  bytes_copied: number;
  error?: string | null;
}

export interface ObjectStorageAdminSettings {
  mode: 'local' | 'external';
  default_backend_id: string;
  endpoint?: string | null;
  region?: string | null;
  bucket?: string | null;
  access_key_configured: boolean;
  secret_key_configured: boolean;
  existing_local_workspaces: number;
  migrations: ObjectStorageMigrationJob[];
}

export interface UpdateObjectStorageAdminSettingsRequest {
  mode: 'local' | 'external';
  endpoint?: string;
  region?: string;
  bucket?: string;
  access_key_id?: string;
  secret_access_key?: string;
  create_bucket?: boolean;
}

export interface UploadUserSpaceObjectStorageObjectResponse {
  workspace_id: string;
  bucket_name: string;
  key: string;
  size_bytes: number;
  content_type?: string | null;
}

export interface RenameUserSpaceObjectStorageObjectRequest {
  new_key: string;
}

export interface DeleteUserSpaceObjectStorageObjectResponse {
  success: boolean;
  workspace_id: string;
  bucket_name: string;
  key: string;
}

// ── Workspace Mounts ──────────────────────────────────────────────────

export type MountSyncStatus = 'pending' | 'syncing' | 'synced' | 'error';
export type WorkspaceMountSyncMode = 'merge' | 'source_authoritative' | 'target_authoritative';
export type MountSourceUnavailableKind =
  | 'cloud_auth'
  | 'cloud_unavailable'
  | 'filesystem_unavailable'
  | 'mount_source_unavailable';

export interface UserspaceMountSource {
  id: string;
  name: string;
  description: string | null;
  enabled: boolean;
  source_scope: UserspaceMountSourceScope;
  owner_user_id: string | null;
  source_type: UserspaceMountSourceType;
  mount_backend: UserspaceMountBackend;
  tool_config_id: string | null;
  tool_name: string | null;
  oauth_account_id: string | null;
  account_email: string | null;
  connection_config: ConnectionConfig;
  approved_paths: string[];
  access_user_ids: string[];
  access_group_identifiers: string[];
  sync_interval_seconds: number | null;
  sync_start_minute: number | null;
  sync_timezone: string | null;
  source_available?: boolean;
  source_unavailable_reason?: string | null;
  source_unavailable_kind?: MountSourceUnavailableKind | null;
  usage_count: number;
  created_at: string;
  updated_at: string;
}

export interface CreateUserspaceMountSourceRequest {
  name: string;
  description?: string | null;
  enabled?: boolean;
  tool_config_id?: string;
  source_type?: UserspaceMountSourceType;
  connection_config?: ConnectionConfig;
  approved_paths?: string[];
  access_user_ids?: string[];
  access_group_identifiers?: string[];
  sync_interval_seconds?: number | null;
  sync_start_minute?: number | null;
  sync_timezone?: string | null;
}

export interface UpdateUserspaceMountSourceRequest {
  name?: string;
  description?: string | null;
  enabled?: boolean;
  connection_config?: ConnectionConfig;
  approved_paths?: string[];
  access_user_ids?: string[] | null;
  access_group_identifiers?: string[] | null;
  sync_interval_seconds?: number | null;
  sync_start_minute?: number | null;
  sync_timezone?: string | null;
}

export interface CreateUserUserspaceMountSourceRequest {
  workspace_id?: string | null;
  name: string;
  description?: string | null;
  enabled?: boolean;
  source_type: UserCloudOAuthProvider;
  oauth_account_id?: string | null;
  connection_config?: CloudMountConnectionConfig;
  approved_paths?: string[];
  sync_start_minute?: number | null;
  sync_timezone?: string | null;
}

export interface BrowseCloudMountSourceRequest {
  source_type: UserCloudOAuthProvider;
  oauth_account_id?: string | null;
  connection_config?: CloudMountConnectionConfig;
  path: string;
}

export interface CreateCloudMountSourceDirectoryRequest {
  source_type: UserCloudOAuthProvider;
  oauth_account_id?: string | null;
  connection_config?: CloudMountConnectionConfig;
  path: string;
}

export interface UpdateUserUserspaceMountSourceRequest {
  name?: string;
  description?: string | null;
  enabled?: boolean;
  oauth_account_id?: string | null;
  connection_config?: CloudMountConnectionConfig;
  approved_paths?: string[];
  sync_start_minute?: number | null;
  sync_timezone?: string | null;
}

export interface UserCloudOAuthAccount {
  id: string;
  provider: UserCloudOAuthProvider;
  account_email: string | null;
  account_name: string | null;
  scopes: string[];
  metadata: Record<string, unknown>;
  expires_at: string | null;
  connected: boolean;
  created_at: string;
  updated_at: string;
}

export interface CloudOAuthProviderStatus {
  provider: UserCloudOAuthProvider;
  configured: boolean;
  auth_url_available: boolean;
}

export interface CloudOAuthStartRequest {
  provider: UserCloudOAuthProvider;
  redirect_uri?: string | null;
  workspace_id?: string | null;
}

export interface CloudOAuthStartResponse {
  provider: UserCloudOAuthProvider;
  auth_url: string;
  state: string;
  expires_at: string;
}

export interface CloudOAuthCallbackRequest {
  provider: UserCloudOAuthProvider;
  code?: string | null;
  state?: string | null;
  redirect_uri?: string | null;
}

export interface MountSourceAffectedWorkspace {
  workspace_id: string;
  workspace_name: string;
  owner_user_id: string;
  mount_count: number;
}

export interface MountSourceAffectedWorkspacesResponse {
  mount_source_id: string;
  mount_source_name: string;
  source_type: UserspaceMountSourceType;
  total_mounts: number;
  workspaces: MountSourceAffectedWorkspace[];
}

export interface WorkspaceMount {
  id: string;
  workspace_id: string;
  mount_source_id: string;
  source_path: string;
  target_path: string;
  mount_source_scope: UserspaceMountSourceScope;
  description: string | null;
  enabled: boolean;
  sync_mode: WorkspaceMountSyncMode;
  sync_status: MountSyncStatus;
  sync_backend: string | null;
  sync_notice: string | null;
  sync_progress_files_done: number;
  sync_progress_files_total: number | null;
  sync_progress_message: string | null;
  sync_started_at: string | null;
  last_sync_at: string | null;
  last_sync_error: string | null;
  auto_sync_enabled: boolean;
  sync_interval_seconds: number | null;
  sync_start_minute: number | null;
  sync_timezone: string | null;
  source_name: string | null;
  source_type: UserspaceMountSourceType | null;
  mount_backend: UserspaceMountBackend | null;
  source_available: boolean;
  source_unavailable_reason: string | null;
  source_unavailable_kind: MountSourceUnavailableKind | null;
  editable: boolean;
  created_at: string;
  updated_at: string;
}

export interface MountableSource {
  mount_source_id: string;
  source_scope: UserspaceMountSourceScope;
  source_name: string;
  source_type: UserspaceMountSourceType;
  mount_backend: UserspaceMountBackend;
  source_path: string;
}

export interface BrowseUserspaceMountSourceRequest {
  path: string;
}

export interface BrowseWorkspaceMountSourceRequest {
  mount_source_id: string;
  source_scope?: UserspaceMountSourceScope;
  root_source_path: string;
  path: string;
}

export interface CreateWorkspaceMountRequest {
  mount_source_id: string;
  source_scope?: UserspaceMountSourceScope;
  source_path: string;
  target_path: string;
  source_directory_to_create?: string | null;
  target_directory_to_create?: string | null;
  auto_sync_enabled?: boolean;
  sync_interval_seconds?: number | null;
  sync_start_minute?: number | null;
  sync_timezone?: string | null;
  sync_mode?: WorkspaceMountSyncMode;
  description?: string | null;
}

export interface UpdateWorkspaceMountRequest {
  target_path?: string;
  description?: string | null;
  enabled?: boolean;
  auto_sync_enabled?: boolean;
  sync_interval_seconds?: number | null;
  sync_start_minute?: number | null;
  sync_timezone?: string | null;
  sync_mode?: WorkspaceMountSyncMode;
  destructive_auto_sync_preview_token?: string;
}

export interface DeleteWorkspaceMountResponse {
  success: boolean;
  mount_id: string;
}

export interface WorkspaceMountDirectoryEntry {
  name: string;
  path: string;
  is_dir: boolean;
  size?: number;
}

export interface WorkspaceMountBrowseResponse {
  path: string;
  entries: WorkspaceMountDirectoryEntry[];
  error?: string;
}

export interface WorkspaceMountSyncResponse {
  mount_id: string;
  sync_mode: WorkspaceMountSyncMode;
  sync_status: MountSyncStatus;
  files_synced: number;
  sync_backend: string | null;
  sync_notice: string | null;
  sync_progress_files_done: number;
  sync_progress_files_total: number | null;
  sync_progress_message: string | null;
  sync_started_at: string | null;
  last_sync_error: string | null;
}

export interface WorkspaceMountSyncRequest {
  preview_token?: string;
}

export interface WorkspaceMountSyncPreviewRequest {
  sync_mode?: WorkspaceMountSyncMode;
}

export interface WorkspaceMountSyncPreviewResponse {
  mount_id: string;
  sync_mode: WorkspaceMountSyncMode;
  sync_backend: string | null;
  sync_notice: string | null;
  requires_confirmation: boolean;
  preview_token: string;
  preview_expires_at: string;
  delete_from_source_count: number;
  delete_from_target_count: number;
  delete_from_source_paths: string[];
  delete_from_target_paths: string[];
  sample_limit: number;
  last_sync_error: string | null;
}

export interface UserSpaceFileInfo {
  path: string;
  size_bytes: number;
  updated_at: string;
  entry_type?: 'file' | 'directory';
}

export interface UserSpaceAcknowledgeChangedFilePathRequest {
  path: string;
}

export interface UserSpaceChangedFileState {
  workspace_id: string;
  generation: number;
  changed_file_paths: string[];
  acknowledged_changed_file_paths: string[];
}

export interface UserSpaceLiveDataConnection {
  component_kind: 'tool_config';
  component_id: string;
  request: Record<string, unknown> | string;
  component_name?: string | null;
  component_type?: string | null;
  refresh_interval_seconds?: number | null;
}

export interface UserSpaceLiveDataCheck {
  component_id: string;
  connection_check_passed: boolean;
  transformation_check_passed: boolean;
  input_row_count?: number | null;
  output_row_count?: number | null;
  note?: string | null;
}

export interface UserSpaceFile {
  path: string;
  content: string;
  artifact_type?: UserSpaceArtifactType | null;
  live_data_connections?: UserSpaceLiveDataConnection[] | null;
  live_data_checks?: UserSpaceLiveDataCheck[] | null;
  updated_at: string;
}

export interface UpsertUserSpaceFileRequest {
  content: string;
  artifact_type?: UserSpaceArtifactType;
  live_data_requested?: boolean;
  live_data_connections?: UserSpaceLiveDataConnection[];
  live_data_checks?: UserSpaceLiveDataCheck[];
}

export interface UserSpaceSnapshot {
  id: string;
  workspace_id: string;
  branch_id: string;
  branch_name: string;
  parent_snapshot_id?: string | null;
  is_current: boolean;
  can_rename: boolean;
  can_delete: boolean;
  git_commit_hash?: string | null;
  remote_commit_hash?: string | null; // When set, snapshot is backed by remote commit (source of truth)
  message?: string | null;
  created_at: string;
  file_count: number;
  has_sqlite_history?: boolean; // True when at least one SQLite backup exists for this snapshot
}

export type UserSpaceSnapshotDiffStatus = 'A' | 'D' | 'M' | 'R';

export interface UserSpaceSnapshotDiffFileSummary {
  path: string;
  status: UserSpaceSnapshotDiffStatus;
  old_path?: string | null;
  additions: number;
  deletions: number;
  is_binary: boolean;
}

export interface UserSpaceSnapshotDiffSummary {
  workspace_id: string;
  snapshot_id: string;
  snapshot_commit_hash?: string | null;
  files: UserSpaceSnapshotDiffFileSummary[];
  is_snapshot_own_diff?: boolean;
  available?: boolean;
  warning?: string | null;
}

export interface UserSpaceSnapshotFileDiff {
  workspace_id: string;
  snapshot_id: string;
  path: string;
  status: UserSpaceSnapshotDiffStatus;
  old_path?: string | null;
  before_path?: string | null;
  after_path?: string | null;
  before_content: string;
  after_content: string;
  additions: number;
  deletions: number;
  is_binary: boolean;
  is_deleted_in_current: boolean;
  is_untracked_in_current: boolean;
  is_snapshot_own_diff?: boolean;
  is_truncated?: boolean;
  message?: string | null;
  starting_before_line?: number | null;
  starting_after_line?: number | null;
}

export interface UserSpaceSnapshotBranch {
  id: string;
  workspace_id: string;
  name: string;
  git_ref_name: string;
  base_snapshot_id?: string | null;
  branched_from_snapshot_id?: string | null;
  is_active: boolean;
  commits_behind: number;
  is_stale: boolean;
  created_at: string;
}

export interface UserSpaceSnapshotTimeline {
  workspace_id: string;
  current_snapshot_id?: string | null;
  current_branch_id?: string | null;
  has_previous: boolean;
  has_next: boolean;
  snapshots: UserSpaceSnapshot[];
  branches: UserSpaceSnapshotBranch[];
}

export interface CreateUserSpaceSnapshotRequest {
  message?: string;
  conversation_id?: string;
}

export interface UpdateUserSpaceSnapshotRequest {
  message: string;
}

export interface SwitchUserSpaceSnapshotBranchRequest {
  branch_id: string;
}

export interface CreateUserSpaceSnapshotBranchRequest {
  name?: string | null;
}

export interface PromoteUserSpaceSnapshotBranchRequest {
  branch_id: string;
}

export interface RestoreUserSpaceSnapshotResponse {
  restored_snapshot_id: string;
  file_count: number;
  current_branch_id?: string | null;
  has_previous: boolean;
  has_next: boolean;
}

export interface PaginatedWorkspacesResponse {
  items: UserSpaceWorkspace[];
  total: number;
  offset: number;
  limit: number;
}

export interface ExecuteComponentRequest {
  component_id: string;
  request: Record<string, unknown> | string;
}

export interface ExecuteComponentResponse {
  component_id: string;
  rows: Record<string, unknown>[];
  columns: string[];
  row_count: number;
  error?: string | null;
  error_kind?: 'timeout' | null;
  timeout_seconds?: number | null;
  admin_action?: string | null;
}

export interface WorkspaceAgentAccessStatus {
  workspace_id: string;
  enabled: boolean;
  allow_task_submission: boolean;
  allow_runtime_restart: boolean;
  token: string | null;
  agent_url: string | null;
  created_at: string | null;
  last_used_at: string | null;
  hit_count: number;
}

export interface OpenRouterCreditStatus {
  enabled: boolean;
  state: 'disabled' | 'unconfigured' | 'ok' | 'low' | 'exhausted' | 'unknown' | 'error';
  key_remaining_usd: number | null;
  wallet_remaining_usd: number | null;
  threshold_usd: number;
  checked_at: string | null;
  stale: boolean;
  warning: string | null;
}

export interface MountProblem {
  container: 'ragtime' | 'runtime';
  mount_point: string;
  fstype: string;
  source: string;
  state: 'failed' | 'unresponsive';
  error: string | null;
  failing_since: string | null;
}

export interface MountHealthStatus {
  status: 'ok' | 'degraded' | 'unknown';
  checked_at: string | null;
  runtime_checked: boolean;
  problems: MountProblem[];
}

export type WorkspaceExternalApiMethod = 'GET' | 'HEAD';

export interface WorkspaceExternalApiManifestCandidate {
  key: string;
  label: string;
  description: string;
  method: WorkspaceExternalApiMethod;
  path: string;
  valid: boolean;
  errors: string[];
}

export interface WorkspaceExternalApiManifestResponse {
  preview_origin: string | null;
  version: number | null;
  valid: boolean;
  errors: string[];
  candidates: WorkspaceExternalApiManifestCandidate[];
}

export interface WorkspaceExternalApiEndpointItem {
  id: string;
  key: string;
  label: string;
  description: string;
  method: WorkspaceExternalApiMethod;
  path: string;
  enabled: boolean;
  stale: boolean;
  definition_hash: string;
  approved_at: string | null;
}

export interface WorkspaceExternalApiEndpointListResponse {
  preview_origin: string | null;
  items: WorkspaceExternalApiEndpointItem[];
}

export interface CreateWorkspaceExternalApiCredentialRequest {
  label: string;
  endpoint_keys: string[];
  expires_at?: string | null;
}

export interface WorkspaceExternalApiCredentialItem {
  id: string;
  label: string;
  token_prefix: string;
  enabled: boolean;
  expires_at: string | null;
  last_used_at: string | null;
  request_count: number;
  revoked_at: string | null;
  endpoint_keys: string[];
}

export interface WorkspaceExternalApiCredentialListResponse {
  items: WorkspaceExternalApiCredentialItem[];
}

export interface WorkspaceExternalApiCredentialSecretResponse {
  id: string;
  label: string;
  token: string;
  token_prefix: string;
  enabled: boolean;
  expires_at: string | null;
  endpoint_keys: string[];
}

export interface WorkspaceExternalApiRequestHistoryItem {
  id: string;
  credential_id: string | null;
  credential_label: string | null;
  endpoint_key: string | null;
  endpoint_label: string | null;
  method: string;
  path_template: string;
  status_code: number;
  duration_ms: number;
  created_at: string;
}

export interface WorkspaceExternalApiRequestHistoryResponse {
  cursor: string | null;
  limit: number;
  items: WorkspaceExternalApiRequestHistoryItem[];
}

export interface UserSpaceWorkspaceShareLink {
  id: string;
  workspace_id: string;
  share_token: string;
  owner_username: string;
  share_slug: string;
  share_url: string;
  anonymous_share_url: string | null;
  subdomain_share_url: string | null;
  subdomain_share_enabled: boolean;
  subdomain_share_disabled_reason: string | null;
  label?: string | null;
}

export interface UserSpaceWorkspaceShareLinkStatus {
  id: string;
  workspace_id: string;
  has_share_link: boolean;
  owner_username: string;
  label?: string | null;
  share_slug: string | null;
  share_token: string | null;
  share_url: string | null;
  anonymous_share_url: string | null;
  subdomain_share_url: string | null;
  subdomain_share_enabled: boolean;
  subdomain_share_disabled_reason: string | null;
  created_at: string | null;
  public_hit_count: number;
  last_public_hit_at: string | null;
  share_access_mode: UserSpaceShareAccessMode;
  selected_user_ids: string[];
  selected_ldap_groups: string[];
  has_password: boolean;
  active_share_style: ShareLinkStyle;
}

export interface UserSpaceWorkspaceShareLinkListResponse {
  workspace_id: string;
  owner_username: string;
  links: UserSpaceWorkspaceShareLinkStatus[];
}

export interface CreateWorkspaceShareLinkRequest {
  label?: string | null;
}

export interface UpdateWorkspaceShareLinkRequest {
  label?: string | null;
}

export type UserSpaceShareAccessMode =
  | 'token'
  | 'password'
  | 'authenticated_users'
  | 'selected_users'
  | 'ldap_groups';

export type ShareLinkStyle = 'named' | 'anonymous' | 'subdomain';

export interface UpdateUserSpaceWorkspaceShareAccessRequest {
  share_access_mode: UserSpaceShareAccessMode;
  password?: string | null;
  selected_user_ids?: string[];
  selected_ldap_groups?: string[];
  active_share_style?: ShareLinkStyle;
}

export interface WorkspaceShareSlugAvailabilityResponse {
  slug: string;
  available: boolean;
}

export type ConversationShareRole = 'viewer' | 'editor';

export type ConversationShareAccessMode =
  | 'token'
  | 'password'
  | 'authenticated_users'
  | 'selected_users'
  | 'ldap_groups';

export interface ConversationShareLink {
  id: string;
  conversation_id: string;
  share_token: string;
  owner_username: string;
  share_slug: string;
  share_url: string;
  anonymous_share_url: string | null;
  label?: string | null;
  scope_anchor_message_idx?: number | null;
  scope_direction?: 'forward' | 'backward' | null;
}

export interface ConversationShareLinkStatus {
  id: string;
  conversation_id: string;
  has_share_link: boolean;
  owner_username: string;
  label?: string | null;
  share_slug: string | null;
  share_token: string | null;
  share_url: string | null;
  anonymous_share_url: string | null;
  created_at: string | null;
  public_hit_count: number;
  last_public_hit_at: string | null;
  share_access_mode: ConversationShareAccessMode;
  selected_user_ids: string[];
  selected_ldap_groups: string[];
  has_password: boolean;
  granted_role: ConversationShareRole;
  scope_anchor_message_idx?: number | null;
  scope_direction?: 'forward' | 'backward' | null;
  active_share_style: ShareLinkStyle;
}

export interface ConversationShareLinkListResponse {
  conversation_id: string;
  owner_username: string;
  links: ConversationShareLinkStatus[];
}

export interface CreateConversationShareLinkRequest {
  label?: string | null;
  scope_anchor_message_idx?: number | null;
  scope_direction?: 'forward' | 'backward' | null;
}

export interface UpdateConversationShareLinkRequest {
  label?: string | null;
  scope_anchor_message_idx?: number | null;
  scope_direction?: 'forward' | 'backward' | null;
}

export interface UpdateConversationShareAccessRequest {
  share_access_mode: ConversationShareAccessMode;
  password?: string | null;
  selected_user_ids?: string[];
  selected_ldap_groups?: string[];
  granted_role?: ConversationShareRole;
  active_share_style?: ShareLinkStyle;
}

export interface ConversationShareSlugAvailabilityResponse {
  slug: string;
  available: boolean;
}

export interface SharedConversationResponse {
  conversation: Conversation;
  active_task?: ChatTask | null;
  owner_username: string;
  owner_display_name?: string | null;
  share_access_mode: ConversationShareAccessMode;
  granted_role: ConversationShareRole;
  can_edit: boolean;
  is_authenticated: boolean;
  current_user_member_role?: WorkspaceRole | null;
  context_limit?: number | null;
  scope_anchor_message_idx?: number | null;
  scope_direction?: 'forward' | 'backward' | null;
}

export interface PublicShareTargetResponse {
  target_type: 'workspace' | 'conversation' | 'unknown';
}

export interface UserSpaceSharedPreviewResponse {
  workspace_id: string;
  workspace_name: string;
  entry_path: string;
  workspace_files: Record<string, string>;
  live_data_connections?: UserSpaceLiveDataConnection[] | null;
}

export type UserSpaceRuntimeSessionState =
  | 'starting'
  | 'running'
  | 'stopping'
  | 'stopped'
  | 'error';
export type UserSpaceRuntimeOperationPhase =
  | 'queued'
  | 'provisioning'
  | 'bootstrapping'
  | 'deps_install'
  | 'launching'
  | 'probing'
  | 'ready'
  | 'failed'
  | 'stopped';

export interface UserSpaceRuntimeSession {
  id: string;
  workspace_id: string;
  leased_by_user_id: string;
  state: UserSpaceRuntimeSessionState;
  runtime_provider: string;
  provider_session_id?: string | null;
  preview_internal_url?: string | null;
  created_at: string;
  updated_at: string;
  last_heartbeat_at?: string | null;
  idle_expires_at?: string | null;
  ttl_expires_at?: string | null;
  last_error?: string | null;
}

export interface UserSpaceRuntimeSessionResponse {
  workspace_id: string;
  session?: UserSpaceRuntimeSession | null;
}

export type UserSpaceBridgeStatusState =
  | 'healthy'
  | 'not_running'
  | 'missing'
  | 'expired'
  | 'invalid'
  | 'session_mismatch'
  | 'unavailable';

export interface UserSpaceBridgeStatus {
  state: UserSpaceBridgeStatusState;
  bridge_url?: string | null;
  token_session_id?: string | null;
  current_session_id?: string | null;
  issued_at?: string | null;
  expires_at?: string | null;
  last_success_at?: string | null;
  detail?: string | null;
}

export interface UserSpaceRuntimeStatusResponse {
  workspace_id: string;
  session_state: UserSpaceRuntimeSessionState;
  session_id?: string | null;
  devserver_running: boolean;
  devserver_port: number;
  runtime_capabilities?: Record<string, unknown> | null;
  runtime_has_cap_sys_admin?: boolean | null;
  preview_url?: string | null;
  last_error?: string | null;
  live_data_warning?: string | null;
  runtime_operation_id?: string | null;
  runtime_operation_phase?: UserSpaceRuntimeOperationPhase | null;
  runtime_operation_started_at?: string | null;
  runtime_operation_updated_at?: string | null;
  bridge_status?: UserSpaceBridgeStatus | null;
}

export interface UserSpaceWorkspaceTabStateResponse {
  workspace_id: string;
  runtime_status: UserSpaceRuntimeStatusResponse;
  chat_state: WorkspaceChatStateResponse;
}

export interface UserSpaceRuntimeActionResponse {
  workspace_id: string;
  session_id: string;
  state: UserSpaceRuntimeSessionState;
  success: boolean;
  runtime_operation_id?: string | null;
  runtime_operation_phase?: UserSpaceRuntimeOperationPhase | null;
  runtime_operation_started_at?: string | null;
  runtime_operation_updated_at?: string | null;
}

export interface UserSpaceCapabilityTokenResponse {
  token: string;
  expires_at: string;
  workspace_id: string;
  session_id?: string | null;
  capabilities: string[];
}

export interface UserSpacePreviewLaunchRequest {
  path: string;
  parent_origin?: string | null;
  prefer_root_proxy?: boolean;
}

export type UserSpacePreviewRoutingMode = 'subdomain' | 'root_proxy';
export type UserSpacePreviewWarningSource = 'configured' | 'derived' | 'debug_default';
export type UserSpacePreviewWarningCode =
  | 'preview_dns_unresolvable'
  | 'preview_host_unreachable'
  | 'preview_dev_domain_outside_debug';

export interface UserSpacePreviewWarning {
  issue_code: UserSpacePreviewWarningCode;
  title: string;
  warnings: string[];
  dismiss_key: string;
  preview_routing_mode: UserSpacePreviewRoutingMode;
  resolved_base_domain?: string | null;
  preview_host?: string | null;
  source: UserSpacePreviewWarningSource;
}

export interface UserSpacePreviewLaunchResponse {
  workspace_id: string;
  preview_url: string;
  preview_origin: string;
  expires_at: string;
  preview_warning?: UserSpacePreviewWarning | null;
}

export type UserSpaceBrowserSurface = 'collab' | 'runtime_pty';

export interface UserSpaceBrowserAuthRequest {
  surfaces: UserSpaceBrowserSurface[];
}

export interface UserSpaceBrowserAuthorization {
  surface: UserSpaceBrowserSurface;
  expires_at: string;
}

export interface UserSpaceBrowserAuthResponse {
  workspace_id: string;
  authorizations: UserSpaceBrowserAuthorization[];
}

export interface UserSpaceCollabSnapshotMessage {
  type: 'snapshot';
  workspace_id: string;
  file_path: string;
  version: number;
  content: string;
  read_only: boolean;
}

export interface UserSpaceCollabUpdateMessage {
  type: 'update';
  workspace_id: string;
  file_path: string;
  version: number;
  content: string;
}

export interface UserSpaceCollabAckMessage {
  type: 'ack';
  workspace_id: string;
  file_path: string;
  version: number;
}

export interface UserSpaceCollabErrorMessage {
  type: 'error';
  message: string;
}

export interface UserSpaceCollabPresenceMessage {
  type: 'presence';
  workspace_id: string;
  file_path: string;
  users: Array<{
    user_id: string;
    cursor?: unknown;
    selection?: unknown;
    updated_at?: string;
  }>;
}

export interface UserSpaceCollabFileCreatedMessage {
  type: 'file_created';
  workspace_id: string;
  file_path: string;
  version: number;
}

export interface UserSpaceCollabFileRenamedMessage {
  type: 'file_renamed';
  workspace_id: string;
  old_path: string;
  new_path: string;
}

export type UserSpaceCollabMessage =
  | UserSpaceCollabSnapshotMessage
  | UserSpaceCollabUpdateMessage
  | UserSpaceCollabAckMessage
  | UserSpaceCollabErrorMessage
  | UserSpaceCollabPresenceMessage
  | UserSpaceCollabFileCreatedMessage
  | UserSpaceCollabFileRenamedMessage;

export interface UserSpaceCollabPresenceUser {
  user_id: string;
  username: string | null;
  display_name: string | null;
  updated_at: string | null;
}

export interface UserSpaceCollabPresenceResponse {
  workspace_id: string;
  users: UserSpaceCollabPresenceUser[];
}

// Retry visualization request/response
export interface RetryVisualizationRequest {
  tool_type: 'datatable' | 'chart';
  source_data?: {
    columns?: string[];
    rows?: unknown[][];
    labels?: string[];
    datasets?: unknown[];
    chart_type?: string;
  };
  title?: string;
  allow_ai_repair?: boolean;
  allow_source_rerun?: boolean;
  failed_tool_input?: Record<string, unknown>;
  failed_tool_output?: string;
  context_events?: Array<{
    type?: string;
    tool?: string;
    input?: Record<string, unknown>;
    output?: string;
    connection?: ToolConnectionRef;
  }>;
  // When persistence info is provided, a successful repair is written back to
  // the conversation message so the rendered visualization survives a refresh.
  // Either message_id (preferred) or message_index (fallback for legacy
  // messages without a stable id) must accompany event_index.
  message_id?: string;
  message_index?: number;
  event_index?: number;
}

export interface RetryVisualizationResponse {
  success: boolean;
  output?: string;
  error?: string;
  repair_used?: boolean;
  repair_strategy?: string | null;
  source_rerun_used?: boolean;
}

export type VisualizationToolType = 'datatable' | 'chart' | 'html_component';

export interface UpdateHtmlComponentRequest {
  message_id?: string | null;
  message_index?: number | null;
  event_index: number;
  html: string;
}

export interface RefreshLiveVisualizationRequest {
  tool_type: VisualizationToolType;
  message_id?: string | null;
  message_index?: number | null;
  event_index: number;
}

export interface ConversationExportTableData {
  columns: unknown[];
  rows: unknown[];
}

export type ConversationExportSourceKind =
  | 'table'
  | 'chart'
  | 'datatable'
  | 'live_table'
  | 'content'
  | 'binary';

export interface CreateConversationExportRequest {
  filename: string;
  format: string;
  title?: string | null;
  source_kind?: ConversationExportSourceKind;
  table?: ConversationExportTableData | null;
  visualization_payload?: Record<string, unknown> | null;
  data_connection?: Record<string, unknown> | null;
  text?: string | null;
  content_base64?: string | null;
  mime_type?: string | null;
  expires_in_seconds?: number;
}

export interface CreateConversationExportResponse {
  export_id: string;
  filename: string;
  format: string;
  download_url: string;
  markdown_link: string;
  expires_at: string;
  source_kind: string;
}

export interface VisualizationBranchSummary {
  id: string;
  conversation_id: string;
  message_id?: string | null;
  message_index: number;
  event_index: number;
  tool_name: string;
  sequence: number;
  active: boolean;
  created_by_user_id?: string | null;
  created_by_username?: string | null;
  created_at: string;
}

export interface ListVisualizationBranchesResponse {
  branches: VisualizationBranchSummary[];
  active_branch_id?: string | null;
}

export interface SwitchVisualizationBranchRequest {
  branch_id: string;
}

export interface SwitchVisualizationBranchResponse {
  success: boolean;
  output?: string | null;
  error?: string | null;
  conversation?: Conversation | null;
  branches: VisualizationBranchSummary[];
  active_branch_id?: string | null;
}

export interface RefreshLiveVisualizationResponse {
  success: boolean;
  output?: string | null;
  error?: string | null;
  conversation?: Conversation | null;
  branches: VisualizationBranchSummary[];
  active_branch_id?: string | null;
}

export interface RetryTerminalToolRequest {
  tool_config_id?: string;
  builtin_tool_id?: string;
  input: Record<string, unknown>;
}

export interface RetryTerminalToolResponse {
  success: boolean;
  output?: string;
  error?: string;
}

// Available model for chat
export interface AvailableModel {
  id: string;
  name: string;
  provider: LlmProviderWire;
  context_limit: number | null; // Max context window tokens, when known
  max_output_tokens?: number | null; // Max output tokens for this model
  context_limit_source?: string | null;
  output_limit_source?: string | null;
  tool_call_supported?: boolean | null;
  group?: string; // Optional group for UI organization
  model_provider?: string;
  model_provider_label?: string;
  model_family?: string;
  display_name?: string;
  selector_label?: string;
  host_provider_label?: string;
  model_variant?: string;
  freshness_rank?: number;
  is_latest?: boolean; // Whether this model is considered the latest in its group
  capabilities?: string[];
  supported_endpoints?: string[];
  reasoning_supported?: boolean;
  thinking_budget_supported?: boolean;
  effort_levels?: string[];
  loaded?: boolean;
  loaded_instances?: Record<string, unknown>[];
  state?: string;
  architecture?: string;
  quantization?: string;
  format?: string;
}

export interface ProviderModelState {
  provider: LlmProviderWire;
  base_url?: string | null;
  has_key?: boolean;
  configured: boolean;
  connected: boolean;
  loading: boolean;
  available: boolean;
  error?: string | null;
}

// Response with all available models
export interface AvailableModelsResponse {
  models: AvailableModel[];
  default_model: string | null;
  automatic_default_model?: string | null;
  current_model: string | null;
  discovered_model_identifiers?: string[];
  allowed_models: string[]; // List of allowed model IDs (for settings UI)
  allowed_openapi_models: string[]; // Separately curated OpenAPI model list
  models_loading?: boolean;
  copilot_refresh_in_progress?: boolean;
  provider_states?: ProviderModelState[];
}

// =============================================================================
// Background Chat Task Types
// =============================================================================
// Health Check / Memory Monitoring Types
// =============================================================================

export interface MemoryStats {
  rss_mb: number; // Resident Set Size (actual RAM used)
  vms_mb: number; // Virtual Memory Size
  percent: number; // Percentage of total system RAM
  available_mb: number; // Available system RAM
  total_mb: number; // Total system RAM
}

export interface IndexLoadingDetail {
  name: string;
  status: 'pending' | 'loading' | 'loaded' | 'error';
  type?: 'document' | 'filesystem_faiss' | null;
  size_mb?: number | null;
  chunk_count?: number | null;
  load_time_seconds?: number | null;
  error?: string | null;
}

export interface HealthResponse {
  status: string;
  version: string;
  indexes_loaded: string[];
  model: string;
  llm_provider: string;
  indexes_ready?: boolean;
  indexes_loading?: boolean;
  indexes_total?: number;
  indexes_loaded_count?: number;
  memory?: MemoryStats;
  index_details?: IndexLoadingDetail[];
  sequential_loading?: boolean;
  loading_index?: string | null;
}

// =============================================================================
// Chat Task Types
// =============================================================================

export type ChatTaskStatus =
  | 'pending'
  | 'running'
  | 'completed'
  | 'failed'
  | 'cancelled'
  | 'interrupted';

export interface ChatTaskStreamingState {
  content: string;
  events: MessageEvent[];
  tool_calls: ToolCallRecord[];
  hit_max_iterations?: boolean;
  version: number; // Increments on each update for efficient polling
  content_length: number; // Quick change detection
}

export interface ChatTask {
  id: string;
  conversation_id: string;
  status: ChatTaskStatus;
  user_message: string;
  streaming_state: ChatTaskStreamingState | null;
  response_content: string | null;
  error_message: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
  last_update_at: string;
}

export interface ConversationTaskStateResponse {
  active_task: ChatTask | null;
  interrupted_task: ChatTask | null;
}

export interface ProviderPromptDebugRecord {
  id: string;
  conversation_id: string;
  chat_task_id?: string | null;
  user_id?: string | null;
  provider: 'openai' | 'anthropic' | 'ollama' | string;
  model: string;
  mode: 'chat' | 'userspace' | string;
  request_kind: 'agent_executor' | 'direct_llm' | string;
  rendered_system_prompt: string;
  rendered_user_input: string;
  rendered_provider_messages: Record<string, unknown>[];
  rendered_chat_history: Record<string, unknown>[];
  tool_scope_prompt: string;
  prompt_additions: string;
  turn_reminders: string;
  debug_metadata?: Record<string, unknown> | null;
  prompt_token_count?: number | null;
  message_index?: number | null;
  created_at: string;
}

export interface ProviderPromptDebugListResponse {
  records: ProviderPromptDebugRecord[];
}

export interface SqliteImportResponse {
  success: boolean;
  dialect_detected: string;
  tables_created: number;
  rows_inserted: number;
  statements_executed: number;
  errors: string[];
  warnings: string[];
  message: string;
}

export type UserSpaceWorkspaceSqliteImportTaskPhase =
  | 'queued'
  | 'staging_upload'
  | 'waiting_for_slot'
  | 'restoring_dump'
  | 'transpiling_sql'
  | 'importing_sql'
  | 'finalizing_sqlite'
  | 'completed'
  | 'failed';

export interface UserSpaceWorkspaceSqliteImportTask {
  task_id: string;
  workspace_id: string;
  workspace_name: string;
  filename: string;
  phase: UserSpaceWorkspaceSqliteImportTaskPhase;
  progress: number;
  dialect_detected: string;
  total_bytes: number;
  processed_bytes: number;
  total_statements: number;
  statements_executed: number;
  tables_created: number;
  rows_inserted: number;
  warnings: string[];
  errors: string[];
  message?: string | null;
  error?: string | null;
  queued_at: string;
  updated_at: string;
}

// =============================================================================
// Usage Dashboard Types
// =============================================================================

export interface UserUsageSummary {
  user_id: string;
  username: string;
  display_name: string | null;
  total_requests: number;
  total_input_tokens: number;
  total_output_tokens: number;
  total_tokens: number;
  completed_count: number;
  failed_count: number;
  cancelled_count: number;
  interrupted_count: number;
  started_count: number;
}

export interface ProviderModelBreakdown {
  provider: string;
  model: string;
  request_source: string;
  total_requests: number;
  total_input_tokens: number;
  total_output_tokens: number;
  total_tokens: number;
}

export interface DailyUsageTrend {
  date: string;
  total_requests: number;
  total_input_tokens: number;
  total_output_tokens: number;
  total_tokens: number;
  completed_count: number;
  failed_count: number;
}

export interface UserDailyUsageSeriesPoint {
  user_id: string;
  username: string;
  display_name: string | null;
  date: string;
  total_requests: number;
  total_input_tokens: number;
  total_output_tokens: number;
  total_tokens: number;
}

export interface UsageSummaryResponse {
  users: UserUsageSummary[];
  days: number;
}

export interface ProviderBreakdownResponse {
  providers: ProviderModelBreakdown[];
  days: number;
}

export interface DailyTrendResponse {
  daily: DailyUsageTrend[];
  days: number;
}

export interface UserDailySeriesResponse {
  series: UserDailyUsageSeriesPoint[];
  days: number;
}

export interface UsageRangeResponse {
  earliest_date: string | null;
}

export interface ProviderDailyFailureCell {
  date: string;
  provider: string;
  model: string;
  failed_count: number;
  interrupted_count: number;
}

export interface ProviderDailyFailuresResponse {
  cells: ProviderDailyFailureCell[];
  days: number;
}

// =============================================================================
// MCP Usage Types
// =============================================================================

export interface McpUserUsage {
  user_id: string;
  username: string;
  display_name: string | null;
  auth_method: string;
  route_name: string;
  total_requests: number;
  success_count: number;
  error_count: number;
}

export interface McpDailyTrend {
  date: string;
  total_requests: number;
  success_count: number;
  error_count: number;
  unique_users: number;
}

export interface McpRouteUsage {
  route_name: string;
  total_requests: number;
  success_count: number;
  error_count: number;
  unique_users: number;
}

export interface McpUsageResponse {
  users: McpUserUsage[];
  daily: McpDailyTrend[];
  routes: McpRouteUsage[];
  days: number;
}

// =============================================================================
// API Usage Types
// =============================================================================

export interface ApiDailyTrend {
  date: string;
  total_requests: number;
  success_count: number;
  error_count: number;
  unique_users: number;
}

export interface ApiUsageResponse {
  daily: ApiDailyTrend[];
  days: number;
}

// ---------------------------------------------------------------------------
// SQLite Inspector (workspace-managed databases)
// ---------------------------------------------------------------------------

export type SqliteInspectorColumnType = 'TEXT' | 'INTEGER' | 'REAL' | 'NUMERIC' | 'BLOB';
export type SqliteInspectorAlterationOp =
  | 'rename_table'
  | 'add_column'
  | 'rename_column'
  | 'drop_column'
  | 'change_column_type';

export interface SqliteInspectorColumnSpec {
  name: string;
  type: SqliteInspectorColumnType;
  not_null?: boolean;
  primary_key?: boolean;
  default_value?: string | null;
}

export interface SqliteInspectorColumnInfo {
  name: string;
  type: string;
  not_null: boolean;
  primary_key: boolean;
  primary_key_position?: number;
  default_value?: string | null;
}

export interface SqliteInspectorIndexInfo {
  name: string;
  unique: boolean;
  origin: string;
  columns: string[];
}

export interface SqliteInspectorForeignKeyInfo {
  id: number;
  seq: number;
  from_column: string;
  to_table: string;
  to_column: string;
  on_update: string;
  on_delete: string;
}

export interface SqliteInspectorDatabaseSummary {
  name: string;
  relative_path: string;
  size_bytes: number;
  table_count: number;
  last_modified_ms: number | null;
  owner_workspace_id: string;
  owner_workspace_name: string;
  ownership: SqliteInspectorDatabaseOwnership;
  access_mode: SqliteInspectorDatabaseAccessMode;
  persistence_mode: 'include' | 'exclude';
  initialized: boolean;
}

export type SqliteInspectorDatabaseOwnership = 'owned' | 'linked';
export type SqliteInspectorDatabaseAccessMode = 'read' | 'read_write';

export interface SqliteInspectorDatabaseListResponse {
  workspace_id: string;
  databases: SqliteInspectorDatabaseSummary[];
  total_bytes: number;
  default_database_name: string;
  persistence_mode: 'include' | 'exclude';
}

export interface SqliteInspectorTableSummary {
  name: string;
  type: string;
  row_count: number;
}

export interface SqliteInspectorTableListResponse {
  workspace_id: string;
  database: SqliteInspectorDatabaseSummary;
  tables: SqliteInspectorTableSummary[];
  persistence_mode: 'include' | 'exclude';
  mode_promoted: boolean;
}

export interface SqliteInspectorTableSchema {
  name: string;
  type: string;
  columns: SqliteInspectorColumnInfo[];
  indexes: SqliteInspectorIndexInfo[];
  foreign_keys: SqliteInspectorForeignKeyInfo[];
  sql?: string | null;
}

export interface SqliteInspectorTableSchemaResponse {
  workspace_id: string;
  database_name: string;
  schema: SqliteInspectorTableSchema;
}

export interface SqliteInspectorRowPage {
  workspace_id: string;
  database_name: string;
  table_name: string;
  columns: SqliteInspectorColumnInfo[];
  rows: Array<Record<string, unknown>>;
  total: number;
  limit: number;
  offset: number;
  elapsed_ms?: number | null;
}

export interface SqliteInspectorInitializeRequest {
  database_name?: string;
}

export interface SqliteInspectorInitializeResponse {
  workspace_id: string;
  database: SqliteInspectorDatabaseSummary;
  mode_promoted: boolean;
  persistence_mode: 'include' | 'exclude';
}

export interface SqliteInspectorDeleteDatabaseResponse {
  workspace_id: string;
  database_name: string;
  deleted: boolean;
}

export interface SqliteInspectorCreateTableRequest {
  name: string;
  columns: SqliteInspectorColumnSpec[];
  without_rowid?: boolean;
}

export interface SqliteInspectorCreateTableResponse {
  workspace_id: string;
  database_name: string;
  table: SqliteInspectorTableSummary;
  mode_promoted: boolean;
}

export interface SqliteInspectorAlterationStep {
  op: SqliteInspectorAlterationOp;
  new_table_name?: string | null;
  column?: SqliteInspectorColumnSpec | null;
  column_name?: string | null;
  new_column_name?: string | null;
}

export interface SqliteInspectorAlterTableRequest {
  alterations: SqliteInspectorAlterationStep[];
}

export interface SqliteInspectorAlterTableResponse {
  workspace_id: string;
  database_name: string;
  schema: SqliteInspectorTableSchema;
  mode_promoted: boolean;
}

export interface SqliteInspectorDropTableResponse {
  workspace_id: string;
  database_name: string;
  table_name: string;
  dropped: boolean;
  mode_promoted: boolean;
}

export interface SqliteInspectorImportDatabaseResponse {
  workspace_id: string;
  database: SqliteInspectorDatabaseSummary;
  mode_promoted: boolean;
}

export interface SqliteInspectorImportTableResponse {
  workspace_id: string;
  database_name: string;
  table: SqliteInspectorTableSummary;
  mode_promoted: boolean;
}

export interface SqliteInspectorSqlQueryRequest {
  sql: string;
  max_rows?: number;
}

export interface SqliteInspectorSqlQueryResponse {
  workspace_id: string;
  database_name: string;
  columns: string[];
  rows: Array<Record<string, unknown>>;
  row_count: number;
  truncated: boolean;
}

export interface SqliteInspectorRowMutationRequest {
  values: Record<string, unknown>;
}

export interface SqliteInspectorRowUpdateRequest {
  row_key: Record<string, unknown>;
  values: Record<string, unknown>;
}

export interface SqliteInspectorRowDeleteRequest {
  row_key: Record<string, unknown>;
}

export interface SqliteInspectorRowMutationResponse {
  workspace_id: string;
  database_name: string;
  table_name: string;
  row: Record<string, unknown>;
  mode_promoted: boolean;
}

export interface SqliteInspectorRowDeleteResponse {
  workspace_id: string;
  database_name: string;
  table_name: string;
  deleted: boolean;
  mode_promoted: boolean;
}

export interface SqliteInspectorRowListParams {
  limit?: number;
  offset?: number;
  order_by?: string;
  order_direction?: 'asc' | 'desc';
}

// ---------------------------------------------------------------------------
// SQLite database history and recovery
// ---------------------------------------------------------------------------

export type SqliteHistoryBackupTrigger = 'manual' | 'snapshot' | 'scheduled' | 'pre_restore';
export type SqliteHistoryBackupStatus = 'ready' | 'failed';
export type SqliteHistoryRestoreMode = 'merge' | 'overwrite';
export type SqliteHistoryConflictPolicy = 'keep_current' | 'use_backup';

export interface SqliteHistoryBackup {
  id: string;
  workspace_id: string;
  database_name: string;
  created_at: string;
  trigger: SqliteHistoryBackupTrigger;
  snapshot_id: string | null;
  snapshot_git_commit_hash: string | null;
  status: SqliteHistoryBackupStatus;
  size_bytes: number;
  sha256: string | null;
  error: string | null;
  can_restore: boolean;
  can_delete: boolean;
  capture_job_id?: string | null;
}

export type SqliteBackupJobStatus =
  | 'pending'
  | 'running'
  | 'completed'
  | 'failed'
  | 'cancelled'
  | 'interrupted';

export interface SqliteBackupJob {
  id: string;
  workspace_id: string;
  trigger: 'manual' | 'snapshot' | 'scheduled';
  database_names: string[];
  snapshot_id: string | null;
  snapshot_git_commit_hash: string | null;
  status: SqliteBackupJobStatus;
  created_at: string;
  available_at: string;
  started_at: string | null;
  finished_at: string | null;
  updated_at: string;
  completed_databases: number;
  total_databases: number;
  backup_ids: string[];
  error_message: string | null;
  cancel_requested: boolean;
}

export interface SqliteHistoryTableReport {
  name: string;
  inserted: number;
  updated: number;
  deleted: number;
  unchanged: number;
  conflicts: number;
  conflict_samples: Array<{ key: Record<string, unknown>; current: unknown; backup: unknown }>;
}

export interface SqliteHistoryPreview {
  preview_id: string | null;
  backup_id: string;
  database_name: string;
  mode: SqliteHistoryRestoreMode;
  conflict_policy: SqliteHistoryConflictPolicy;
  tables: SqliteHistoryTableReport[];
  migrations_applied: string[];
  warnings: string[];
  blockers: string[];
  can_apply: boolean;
  expires_at: string | null;
}

/** Recovery state is advisory: an active operation has no recoverable operation ID. */
export type SqliteHistoryMaintenanceState =
  | 'active'
  | 'interrupted'
  | 'invalid'
  | 'release_pending'
  | (string & {});

export interface SqliteHistoryMaintenanceStateResponse {
  state: SqliteHistoryMaintenanceState;
  operation_id: string | null;
  detail?: string | null;
  can_complete?: boolean;
  can_abort?: boolean;
}

export interface SqliteHistoryListResponse {
  workspace_id: string;
  backups: SqliteHistoryBackup[];
  can_manage: boolean;
  capture_unavailable_reason?: string | null;
  interrupted_maintenance?: SqliteHistoryMaintenanceStateResponse | null;
}

export interface SqliteHistoryRestoreResponse {
  operation_id: string;
  restored_backup_id: string;
  safety_backup_id: string | null;
  runtime_stopped: true;
  status: 'completed';
}

export interface SqliteHistoryMaintenanceRecoveryResponse {
  operation_id: string;
  status: string;
  runtime_stopped?: boolean;
}
