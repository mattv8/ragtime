import { useState, useEffect, useCallback, useMemo, useRef } from 'react';
import { Lock, LockOpen, Info, ExternalLink, KeyRound, Pencil } from 'lucide-react';
import { api } from '@/api';
import { generateCredentialValue } from '@/utils/credentialGenerator';
import type {
  AppSettings,
  UpdateSettingsRequest,
  OllamaModel,
  VisionModel,
  LLMModel,
  ModelCatalogProvider,
  EmbeddingModel,
  AvailableModel,
  LdapConfig,
  McpRouteConfig,
  AuthStatus,
  AuthProviderConfig,
  AuthGroup,
  MfaMethod,
  LdapUserProfile,
  CopilotAuthStatusResponse,
  OpenAICodexAuthStatusResponse,
  ClaudeCodeAuthStatusResponse,
  UserSpacePreviewSettingsResponse,
  LlmProviderWire,
  UpsertUserSpaceWorkspaceEnvVarRequest,
  UserSpaceWorkspaceEnvVar,
  User,
  OcrMode,
  OcrProvider,
  CloudOAuthProviderStatus,
  ServerBackupJob,
  ServerRestoreJob,
} from '@/types';
import { MCPRoutesPanel } from './MCPRoutesPanel';
import { OllamaConnectionForm } from './OllamaConnectionForm';
import { Popover } from './Popover';
import { InlineCopyButton } from './shared/InlineCopyButton';
import { FetchableModelField } from './shared/FetchableModelField';
import { UserSpaceCodeIndexesModal } from './shared/UserSpaceCodeIndexesModal';
import { UserSpaceEnvVarsModal } from './shared/UserSpaceEnvVarsModal';
import { UserSpaceRuntimeRestartPanel } from './shared/UserSpaceRuntimeRestartPanel';
import {
  ObjectStorageSettings,
  type ObjectStorageSettingsHandle,
} from './shared/ObjectStorageSettings';
import { AuthAdminModalHost } from './shared/AuthAdminModals';
import { AccessLevelsModal } from './shared/AccessLevelsModal';
import { ModelFilterModal } from './ModelFilterModal';
import { ModelSelector } from './ModelSelector';
import { CheckboxDropdown } from './shared/CheckboxDropdown';
import {
  SearchFilterBar,
  normalizeSearchFilterText,
  searchFilterTextMatchesQuery,
  useUrlSearchFilterState,
} from './shared/SearchFilterBar';
import { OCR_PROVIDER_LABELS } from './OcrVectorStoreFields';
import {
  hasAuthenticatedSecurityPosture,
  renderApiKeySecurityWarning,
  renderHttpSecurityWarning,
} from './shared/securityWarnings';
import { useToast, ToastContainer } from './shared/Toast';
import {
  defaultScheduleStartMinute,
  defaultScheduleTimezone,
  ScheduleStartTimeInput,
} from './ScheduleStartTimeInput';

import { useAvailableModels } from '@/contexts/AvailableModelsContext';
import {
  getUserSpacePreviewSandboxFlagValues,
  normalizeUserSpacePreviewSandboxFlags,
} from '@/utils/userspacePreview/sandbox';
import { formatBytes } from '@/utils';
import {
  SQLITE_IMPORT_DEFAULT_MAX_BYTES,
  sqliteImportBytesToSlider,
  sliderToSqliteImportBytes,
} from '@/utils/sqliteImport';
import {
  MOUNT_SYNC_DEFAULT_SECONDS,
  formatMountSyncInterval,
  mountSyncIntervalToSlider,
  sliderToMountSyncInterval,
} from '@/utils/mountSyncIntervals';
import { formatProviderDisplayName, parseScopedModelIdentifier } from '@/utils/modelDisplay';
import {
  PROVIDER_CONNECTIONS,
  buildProviderBaseUrl,
  normalizeProviderAlias,
  providersSame,
  toProviderScopedModelKey,
  type ProviderConnectionDescriptor,
} from '@/utils/modelProviders';
import { type ThemePackId, resolveThemePackId, applyThemePack } from '@/theme';
import { SettingsAccordionSection } from './settings/SettingsAccordionSection';
import { useSearchTextHighlights } from './shared/useSearchTextHighlights';
import { SearchSettingsSection } from './settings/SearchSettingsSection';
import { SecuritySettingsSection } from './settings/SecuritySettingsSection';
import { AppearanceSettingsSection } from './settings/AppearanceSettingsSection';
import { ChatSettingsSection } from './settings/ChatSettingsSection';
import { AgentBehaviorSettingsSection } from './settings/AgentBehaviorSettingsSection';
import { ContentProtectionSettingsSection } from './settings/ContentProtectionSettingsSection';
import { McpSettingsSection } from './settings/McpSettingsSection';
import { MasterToggle } from './settings/MasterToggle';
import { ServerBackupRestoreSettingsSection } from './settings/ServerBackupRestoreSettingsSection';
import { IndexingResourcesSettings } from './settings/IndexingResourcesSettings';
import { useIndexResourceStatus } from '@/hooks/useIndexResourceStatus';
import { getLdapGroupDisplayName, type LdapGroup } from './LdapGroupSelect';
import {
  applySettingsAccordionSearch,
  clearSettingsAccordionSearch,
  createSettingsAccordionViewState,
  getSettingsAccordionVisibleState,
  openSettingsAccordionNavigation,
  toggleSettingsAccordionSection,
  type SettingsAccordionSectionId,
  type SettingsAccordionViewState,
} from './settings/settingsAccordionState';
import {
  getSettingsAccordionPreference,
  setSettingsAccordionPreference,
} from '@/utils/settingsAccordionPreferences';
import { getUnconfiguredCloudOAuthProviders } from './settings/cloudOAuthSetupHelp';
import { AuthenticationTimeouts } from './settings/AuthenticationTimeouts';

/**
 * Format a DN for display like Active Directory tree view.
 * E.g., "OU=Users,OU=NYC,DC=example,DC=com" -> "NYC / Users"
 */
function formatDnForDisplay(dn: string, baseDn: string): string {
  // Parse DN components
  const parts = dn.split(',').map((p) => p.trim());

  // Find the relative path from base DN
  const baseParts = baseDn.split(',').map((p) => p.trim());
  const baseLength = baseParts.length;

  // If this is the base DN itself, show it specially
  if (dn === baseDn) {
    // Extract domain from DC components: DC=example,DC=com -> example.com
    const dcParts = baseParts.filter((p) => p.toUpperCase().startsWith('DC='));
    const domain = dcParts.map((p) => p.substring(3)).join('.');
    return `[Root] ${domain}`;
  }

  // Get the relative path (parts before the base DN)
  const relativeParts = parts.slice(0, parts.length - baseLength);

  // Build display string: show OU/CN names in reverse order (top to bottom)
  const names = relativeParts
    .map((part) => {
      const [_type, ...valueParts] = part.split('=');
      return valueParts.join('='); // Handle values with = in them
    })
    .reverse();

  // Show path from parent to child
  return names.join(' / ');
}

function generateMcpClientId(): string {
  return `cid-${generateCredentialValue(12).toLowerCase()}`;
}

function generateMcpSecret(): string {
  return generateCredentialValue(32);
}

function getCloudOAuthCallbackUrl(): string {
  return new URL('/indexes/userspace/cloud-oauth/callback', window.location.origin).toString();
}

function renderCloudDriveOAuthSetupPopover(callbackUrl: string): JSX.Element {
  return (
    <div className="cloud-oauth-setup-popover">
      <strong className="cloud-oauth-setup-popover-title">Cloud drive OAuth setup</strong>
      <span>Register provider OAuth apps with this redirect URI:</span>
      <div className="cloud-oauth-callback-row">
        <code className="cloud-oauth-callback-code">{callbackUrl}</code>
        <InlineCopyButton
          copyText={callbackUrl}
          className="cloud-oauth-callback-copy"
          title="Copy redirect URI"
          ariaLabel="Copy redirect URI"
          copiedTitle="Redirect URI copied"
          copiedAriaLabel="Redirect URI copied"
          iconSize={12}
        />
      </div>
      <span>
        <strong>Google Drive:</strong> enable the Google Drive API (
        <code>drive.googleapis.com</code>) for the OAuth client project and add scopes{' '}
        <code>https://www.googleapis.com/auth/drive</code> and{' '}
        <code>https://www.googleapis.com/auth/userinfo.email</code>.
      </span>
      <span>
        <strong>OneDrive/SharePoint:</strong> set <code>CLOUD_MOUNT_MICROSOFT_TENANT_ID</code> to
        your Azure Directory tenant ID or primary tenant domain for single-tenant apps, then add
        Microsoft Graph delegated permissions <code>offline_access</code>, <code>User.Read</code>,{' '}
        <code>Files.ReadWrite.All</code>, and <code>Sites.ReadWrite.All</code>. Tenant policy may
        require admin consent.
      </span>
      <div className="cloud-oauth-setup-popover-links">
        <a
          href="https://portal.azure.com/#view/Microsoft_AAD_RegisteredApps/ApplicationsListBlade"
          target="_blank"
          rel="noreferrer"
        >
          Microsoft apps
        </a>
        <a
          href="https://console.cloud.google.com/apis/credentials"
          target="_blank"
          rel="noreferrer"
        >
          Google credentials
        </a>
        <a
          href="https://console.cloud.google.com/apis/library/drive.googleapis.com"
          target="_blank"
          rel="noreferrer"
        >
          Google Drive API
        </a>
      </div>
    </div>
  );
}

function isSettingsSaveControlButton(button: HTMLButtonElement): boolean {
  return normalizeSearchFilterText(button.textContent || '').includes('save');
}

const SETTINGS_SEARCH_COMPLETION_SELECTOR = [
  '.settings-accordion-title',
  'fieldset > legend',
  'fieldset .form-group > label',
  'fieldset details > summary',
  '[data-settings-filter-card="true"] > strong',
  '[data-settings-filter-card="true"] > div > strong',
  '[data-settings-filter-card="true"] h3',
  '[data-settings-filter-card="true"] h4',
].join(', ');

const SETTINGS_SEARCH_HIGHLIGHT_INCLUDE_SELECTOR = [
  '.settings-accordion-title',
  'fieldset > legend',
  'fieldset label',
  'fieldset summary',
  '.api-info-box',
  '.field-help',
  '.fieldset-help',
  'h3',
  'h4',
].join(', ');

const SETTINGS_SEARCH_HIGHLIGHT_EXCLUDE_SELECTOR = [
  'input',
  'select',
  'textarea',
  'option',
  'button:not(.settings-accordion-header)',
  'code',
  'pre',
  'kbd',
  '.settings-filter-search',
  '[aria-hidden="true"]',
  '[aria-live]',
].join(', ');

function collectSettingsSearchCompletionCandidates(root: HTMLElement): string[] {
  const candidates: string[] = [];
  const seen = new Set<string>();

  root.querySelectorAll<HTMLElement>(SETTINGS_SEARCH_COMPLETION_SELECTOR).forEach((element) => {
    const text = element.textContent?.replace(/\s+/g, ' ').trim() || '';
    const normalized = normalizeSearchFilterText(text);
    if (!normalized || seen.has(normalized)) {
      return;
    }
    seen.add(normalized);
    candidates.push(text);
  });

  return candidates;
}

const DEFAULT_OLLAMA_PORT = PROVIDER_CONNECTIONS.ollamaEmbedding.defaultPort;
const DEFAULT_OLLAMA_HOST = PROVIDER_CONNECTIONS.ollamaEmbedding.defaultHost;
const DEFAULT_OLLAMA_PROTOCOL = PROVIDER_CONNECTIONS.ollamaEmbedding.defaultProtocol;
const DEFAULT_OLLAMA_BASE_URL = PROVIDER_CONNECTIONS.ollamaEmbedding.defaultBaseUrl;
const DEFAULT_LLAMA_CPP_CHAT_PORT = PROVIDER_CONNECTIONS.llamaCppLlm.defaultPort;
const DEFAULT_LLAMA_CPP_EMBEDDING_PORT = PROVIDER_CONNECTIONS.llamaCppEmbedding.defaultPort;
const DEFAULT_LLAMA_CPP_HOST = PROVIDER_CONNECTIONS.llamaCppLlm.defaultHost;
const DEFAULT_LLAMA_CPP_PROTOCOL = PROVIDER_CONNECTIONS.llamaCppLlm.defaultProtocol;
const DEFAULT_LMSTUDIO_PORT = PROVIDER_CONNECTIONS.lmstudioLlm.defaultPort;
const DEFAULT_LMSTUDIO_HOST = PROVIDER_CONNECTIONS.lmstudioLlm.defaultHost;
const DEFAULT_LMSTUDIO_PROTOCOL = PROVIDER_CONNECTIONS.lmstudioLlm.defaultProtocol;
const DEFAULT_OMLX_PORT = PROVIDER_CONNECTIONS.omlxLlm.defaultPort;
const DEFAULT_OMLX_HOST = PROVIDER_CONNECTIONS.omlxLlm.defaultHost;
const DEFAULT_OMLX_PROTOCOL = PROVIDER_CONNECTIONS.omlxLlm.defaultProtocol;

const COPILOT_MODEL_FETCH_OPTIONS = {
  includeDirectoryModels: true,
  includeAnthropicModels: true,
  includeGoogleModels: true,
} as const;

function normalizeLlmProvider(
  provider: LlmProviderWire | null | undefined,
): Exclude<LlmProviderWire, 'github_models'> | null | undefined {
  return normalizeProviderAlias(provider) as
    | Exclude<LlmProviderWire, 'github_models'>
    | null
    | undefined;
}

function buildOllamaBaseUrl(
  protocol?: 'http' | 'https' | null,
  host?: string | null,
  port?: number | null,
): string {
  return buildProviderBaseUrl(PROVIDER_CONNECTIONS.ollamaEmbedding, protocol, host, port);
}

function buildLocalBaseUrl(
  protocol: 'http' | 'https' | null | undefined,
  host: string | null | undefined,
  port: number | null | undefined,
  connection: ProviderConnectionDescriptor,
): string {
  return buildProviderBaseUrl(connection, protocol, host, port);
}

function normalizeCompatibleBaseUrl(value: string | null | undefined): string {
  const trimmed = (value || '').trim();
  if (!trimmed) return '';
  try {
    const parsed = new URL(trimmed);
    if ((parsed.protocol === 'http:' || parsed.protocol === 'https:') && parsed.host) {
      return `${parsed.protocol}//${parsed.host}${parsed.pathname.replace(/\/+$/, '')}`;
    }
  } catch {
    // The server owns URL validation; retain an invalid draft for correction.
  }
  return trimmed.replace(/\/+$/, '');
}

function isUnsetDefaultOllamaConnection(
  protocol: string | null | undefined,
  host: string | null | undefined,
  port: number | null | undefined,
  baseUrl: string | null | undefined,
): boolean {
  return (
    (host || '').trim() === DEFAULT_OLLAMA_HOST &&
    (protocol || DEFAULT_OLLAMA_PROTOCOL) === DEFAULT_OLLAMA_PROTOCOL &&
    (port || DEFAULT_OLLAMA_PORT) === DEFAULT_OLLAMA_PORT &&
    (baseUrl || DEFAULT_OLLAMA_BASE_URL) === DEFAULT_OLLAMA_BASE_URL
  );
}

function sanitizeOllamaDefaults(settings: AppSettings): AppSettings {
  const sanitized = { ...settings };

  if (
    isUnsetDefaultOllamaConnection(
      settings.ollama_protocol,
      settings.ollama_host,
      settings.ollama_port,
      settings.ollama_base_url,
    )
  ) {
    sanitized.ollama_host = '';
  }

  if (
    isUnsetDefaultOllamaConnection(
      settings.llm_ollama_protocol,
      settings.llm_ollama_host,
      settings.llm_ollama_port,
      settings.llm_ollama_base_url,
    )
  ) {
    sanitized.llm_ollama_host = '';
  }

  return sanitized;
}

function clampNumber(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) {
    return min;
  }
  return Math.max(min, Math.min(max, value));
}

const USERSPACE_EXEC_TIMEOUT_DEFAULT_SECONDS = 120;
const USERSPACE_EXEC_TIMEOUT_MAX_SECONDS = 600;

function toUserspaceExecTimeoutDraft(value: unknown, fallback: number): string {
  return typeof value === 'number' ? String(value) : String(fallback);
}

function parseUserspaceExecTimeoutDraft(value: string): number | null {
  if (!/^\d+$/.test(value)) {
    return null;
  }
  const parsed = Number(value);
  return Number.isSafeInteger(parsed) ? parsed : null;
}

function logSliderToValue(sliderValue: number, minValue: number, maxValue: number): number {
  const slider = clampNumber(sliderValue, 0, 100);
  const scale = Math.log(maxValue / minValue);
  return Math.round(minValue * Math.exp((slider / 100) * scale));
}

function valueToLogSlider(value: number, minValue: number, maxValue: number): number {
  const clampedValue = clampNumber(value, minValue, maxValue);
  const scale = Math.log(maxValue / minValue);
  return Math.round((Math.log(clampedValue / minValue) / scale) * 100);
}

function zeroableLogSliderToValue(sliderValue: number, minValue: number, maxValue: number): number {
  const slider = clampNumber(sliderValue, 0, 100);
  if (slider <= 0) {
    return 0;
  }
  const scale = Math.log(maxValue / minValue);
  return Math.round(minValue * Math.exp(((slider - 1) / 99) * scale));
}

function valueToZeroableLogSlider(value: number, minValue: number, maxValue: number): number {
  if (!Number.isFinite(value) || value <= 0) {
    return 0;
  }
  const clampedValue = clampNumber(value, minValue, maxValue);
  const scale = Math.log(maxValue / minValue);
  return Math.max(1, Math.round((Math.log(clampedValue / minValue) / scale) * 99 + 1));
}

function parseLdapServerUrl(serverUrl: string | null | undefined): {
  protocol: 'ldap' | 'ldaps';
  host: string;
  port: number;
} {
  const defaults = { protocol: 'ldaps' as const, host: '', port: 636 };
  if (!serverUrl) {
    return defaults;
  }

  const match = serverUrl.match(/^(ldaps?):\/\/([^:]+)(?::(\d+))?$/);
  if (!match) {
    return defaults;
  }

  const protocol = match[1] as 'ldap' | 'ldaps';
  return {
    protocol,
    host: match[2],
    port: match[3] ? parseInt(match[3], 10) : protocol === 'ldaps' ? 636 : 389,
  };
}

function getScopedModelId(selectionKey: string): string {
  const delimiter = selectionKey.indexOf('::');
  return delimiter >= 0 ? selectionKey.slice(delimiter + 2) : selectionKey;
}

function toggleScopedModelSelection(
  currentSelection: Set<string>,
  model: AvailableModel,
): Set<string> {
  const selectionKey = toScopedModelIdentifier(model);
  const nextSelection = new Set(currentSelection);

  if (nextSelection.has(selectionKey)) {
    nextSelection.delete(selectionKey);
    return nextSelection;
  }

  for (const key of Array.from(nextSelection)) {
    if (getScopedModelId(key) === model.id) {
      nextSelection.delete(key);
    }
  }

  nextSelection.add(selectionKey);
  return nextSelection;
}

const AUTH_PROVIDER_OPTIONS = [
  {
    value: 'local_managed',
    label: 'Internal Users',
    description:
      'Manage users and groups stored in the local database. Authentication uses local password hashes.',
  },
  {
    value: 'ldap',
    label: 'LDAP / Active Directory',
    description:
      'Configure the LDAP/AD server connection, lazy-sync behavior, and optionally pre-import LDAP identities into the local cache.',
  },
] as const;

function toScopedModelIdentifier(model: AvailableModel): string {
  return `${model.provider}::${model.id}`;
}

function compactModelLabelKey(value: string | null | undefined): string {
  return (value || '').toLowerCase().replace(/[^a-z0-9]/g, '');
}

function availableModelHostLabel(model: AvailableModel): string {
  return model.host_provider_label || formatProviderDisplayName(model.provider);
}

function availableModelSettingsLabel(model: AvailableModel): string {
  const label = model.selector_label || model.display_name || model.name || model.id;
  const hostLabel = availableModelHostLabel(model);
  const labelKey = compactModelLabelKey(label);
  const hostKey = compactModelLabelKey(hostLabel);
  if (hostLabel && hostKey && !labelKey.startsWith(hostKey) && !label.endsWith(`(${hostLabel})`)) {
    return `${label} (${hostLabel})`;
  }
  return label;
}

type SharedLlmEmbeddingProvider =
  | 'openai'
  | 'openrouter'
  | 'openai_codex'
  | 'ollama'
  | 'llama_cpp'
  | 'lmstudio'
  | 'omlx'
  | 'openai_compatible';

function getDefaultEmbeddingModelForProvider(provider: SharedLlmEmbeddingProvider): string {
  if (provider === 'ollama') {
    return 'nomic-embed-text';
  }
  if (provider === 'openai') {
    return 'text-embedding-3-small';
  }
  return '';
}

function isNonEmptyString(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0;
}

function normalizeProviderFailureMessage(error: unknown, fallback: string): string {
  if (typeof error === 'string') {
    const message = error.trim();
    return message && message.toLowerCase() !== 'unknown' ? message : fallback;
  }
  if (error instanceof Error) {
    const message = error.message.trim();
    return message && message.toLowerCase() !== 'unknown' ? message : fallback;
  }
  return fallback;
}

function normalizeProviderPayloadMessage(message: unknown, fallback: string): string {
  if (!isNonEmptyString(message)) {
    return fallback;
  }
  return message.trim().toLowerCase() === 'unknown' ? fallback : message.trim();
}

function isValidClaudeCodeAuthStatusResponse(
  status: ClaudeCodeAuthStatusResponse | null | undefined,
): status is ClaudeCodeAuthStatusResponse {
  return (
    status != null && typeof status.connected === 'boolean' && typeof status.installed === 'boolean'
  );
}

function formatModelIdentifierForDisplay(
  identifier: string | null | undefined,
  models: AvailableModel[],
): string {
  const { provider, modelId } = parseScopedModelIdentifier(identifier);
  if (!modelId) {
    return 'not configured';
  }

  const exactMatch = models.find(
    (m) => m.id === modelId && provider && providersSame(m.provider, provider),
  );
  if (exactMatch) {
    return availableModelSettingsLabel(exactMatch);
  }

  const unscopedMatch = models.find((m) => m.id === modelId);
  if (unscopedMatch) {
    return availableModelSettingsLabel(unscopedMatch);
  }

  if (provider) {
    const label = formatProviderDisplayName(provider);
    return `${modelId} (${label})`;
  }
  return modelId;
}

function getEmbeddingSettingsFormData(
  data: AppSettings,
): Pick<
  UpdateSettingsRequest,
  | 'embedding_provider'
  | 'embedding_model'
  | 'embedding_dimensions'
  | 'ollama_protocol'
  | 'ollama_host'
  | 'ollama_port'
  | 'ollama_base_url'
  | 'llama_cpp_protocol'
  | 'llama_cpp_host'
  | 'llama_cpp_port'
  | 'llama_cpp_base_url'
  | 'lmstudio_protocol'
  | 'lmstudio_host'
  | 'lmstudio_port'
  | 'lmstudio_base_url'
  | 'lmstudio_api_key'
  | 'openrouter_api_key'
  | 'omlx_protocol'
  | 'omlx_host'
  | 'omlx_port'
  | 'omlx_base_url'
  | 'omlx_api_key'
  | 'ollama_embedding_timeout_seconds'
  | 'default_ocr_mode'
  | 'default_ocr_provider'
  | 'default_ocr_vision_model'
  | 'ocr_concurrency_limit'
> {
  return {
    embedding_provider: data.embedding_provider,
    embedding_model: data.embedding_model,
    embedding_dimensions: data.embedding_dimensions,
    ollama_protocol: data.ollama_protocol,
    ollama_host: data.ollama_host,
    ollama_port: data.ollama_port,
    ollama_base_url: data.ollama_base_url,
    llama_cpp_protocol: data.llama_cpp_protocol,
    llama_cpp_host: data.llama_cpp_host,
    llama_cpp_port: data.llama_cpp_port,
    llama_cpp_base_url: data.llama_cpp_base_url,
    lmstudio_protocol: data.lmstudio_protocol,
    lmstudio_host: data.lmstudio_host,
    lmstudio_port: data.lmstudio_port,
    lmstudio_base_url: data.lmstudio_base_url,
    lmstudio_api_key: data.lmstudio_api_key,
    openrouter_api_key: data.openrouter_api_key,
    omlx_protocol: data.omlx_protocol,
    omlx_host: data.omlx_host,
    omlx_port: data.omlx_port,
    omlx_base_url: data.omlx_base_url,
    omlx_api_key: data.omlx_api_key,
    ollama_embedding_timeout_seconds: data.ollama_embedding_timeout_seconds,
    default_ocr_mode: data.default_ocr_mode,
    default_ocr_provider: data.default_ocr_provider,
    default_ocr_vision_model: data.default_ocr_vision_model,
    ocr_concurrency_limit: data.ocr_concurrency_limit,
  };
}

interface SettingsPanelProps {
  currentUser?: User | null;
  onServerNameChange?: (name: string) => void;
  onAuthenticatedWebglBackgroundChange?: (enabled: boolean) => void;
  onChatCompactionThresholdChange?: (threshold: number) => void;
  onChatAutoCompactionThresholdChange?: (threshold: number) => void;
  onSettingsSaved?: () => Promise<void> | void;
  /** Setting ID to highlight and scroll to (e.g., 'sequential_index_loading') */
  highlightSetting?: string | null;
  /** Called after highlight animation completes to clear the param */
  onHighlightComplete?: () => void;
  /** Auth status for security warnings */
  authStatus?: AuthStatus | null;
  onEncryptedArtifactDelivered?: () => void;
  onServerBackupJobObserved?: (job: ServerBackupJob) => void;
  onServerRestoreJobObserved?: (job: ServerRestoreJob) => void;
  onServerOperationError?: (message: string) => void;
  onNavigateToSetting?: (settingId: string) => void;
}

export function SettingsPanel({
  currentUser,
  onServerNameChange,
  onAuthenticatedWebglBackgroundChange,
  onChatCompactionThresholdChange,
  onChatAutoCompactionThresholdChange,
  onSettingsSaved,
  highlightSetting,
  onHighlightComplete,
  authStatus,
  onEncryptedArtifactDelivered,
  onServerBackupJobObserved,
  onServerRestoreJobObserved,
  onServerOperationError,
  onNavigateToSetting,
}: SettingsPanelProps) {
  const settingsPanelRef = useRef<HTMLDivElement | null>(null);
  const hasAuthenticatedPosture = hasAuthenticatedSecurityPosture(authStatus);
  const showApiKeyWarning = hasAuthenticatedPosture && !authStatus.api_key_configured;
  const showHttpWarning = window.location.protocol === 'http:';
  const { refresh: refreshModels } = useAvailableModels();
  const [settings, setSettings] = useState<AppSettings | null>(null);
  const [userspacePreviewSettings, setUserspacePreviewSettings] =
    useState<UserSpacePreviewSettingsResponse | null>(null);
  const [cloudOAuthProviderStatuses, setCloudOAuthProviderStatuses] = useState<
    CloudOAuthProviderStatus[]
  >([]);
  const [cloudOAuthProvidersLoaded, setCloudOAuthProvidersLoaded] = useState(false);
  const [loading, setLoading] = useState(true);
  const [defaultThemePack, setDefaultThemePack] = useState<ThemePackId>('default');
  const [toasts, toast] = useToast();
  const settingsFilter = useUrlSearchFilterState();
  const [settingsFilterHasMatches, setSettingsFilterHasMatches] = useState(true);
  const [settingsFilterCompletionCandidates, setSettingsFilterCompletionCandidates] = useState<
    string[]
  >([]);
  const [settingsFilterMatchCount, setSettingsFilterMatchCount] = useState(0);
  const settingsFilterInputRef = useRef<HTMLInputElement | null>(null);
  const [activeAuthProviderValue, setActiveAuthProviderValue] =
    useState<(typeof AUTH_PROVIDER_OPTIONS)[number]['value']>('local_managed');

  const accordionOwnerRef = useRef<string | null>(currentUser?.id ?? null);
  const [accordionView, setAccordionView] = useState<SettingsAccordionViewState>(() =>
    createSettingsAccordionViewState(getSettingsAccordionPreference(currentUser?.id)),
  );
  const openAccordionSections = getSettingsAccordionVisibleState(accordionView);

  const updateAccordionView = useCallback(
    (
      transition: (view: SettingsAccordionViewState) => SettingsAccordionViewState,
      persist = true,
    ) => {
      setAccordionView((current) => {
        const next = transition(current);
        if (persist && accordionOwnerRef.current === currentUser?.id) {
          setSettingsAccordionPreference(currentUser?.id, next.remembered);
        }
        return next;
      });
    },
    [currentUser?.id],
  );

  const handleToggleAccordionSection = useCallback(
    (id: SettingsAccordionSectionId) => {
      updateAccordionView((current) => {
        const toggled = toggleSettingsAccordionSection(current, id);
        return settingsFilter.queries.length > 0 ? toggled : clearSettingsAccordionSearch(toggled);
      });
    },
    [settingsFilter.queries.length, updateAccordionView],
  );

  useEffect(() => {
    const userId = currentUser?.id ?? null;
    accordionOwnerRef.current = userId;
    setAccordionView(createSettingsAccordionViewState(getSettingsAccordionPreference(userId)));
  }, [currentUser?.id]);

  useEffect(() => {
    const openContentProtection = () => {
      if (window.location.hash.startsWith('#content-protection')) {
        updateAccordionView((current) =>
          openSettingsAccordionNavigation(current, ['content-protection']),
        );
      }
    };
    openContentProtection();
    window.addEventListener('hashchange', openContentProtection);
    return () => window.removeEventListener('hashchange', openContentProtection);
  }, [updateAccordionView]);

  useEffect(() => {
    let highlightFrame: number | undefined;
    let highlightTimer: number | undefined;
    let highlighted: HTMLElement | null = null;
    const clearHighlight = () => {
      if (highlightFrame !== undefined) window.cancelAnimationFrame(highlightFrame);
      if (highlightTimer !== undefined) window.clearTimeout(highlightTimer);
      highlighted?.classList.remove('highlight-setting');
    };
    const highlightSettings = (event: Event) => {
      const targetId = (event as CustomEvent<string>).detail;
      if (targetId !== 'setting-openrouter-api-key') return;
      clearHighlight();
      updateAccordionView((current) => openSettingsAccordionNavigation(current, ['llm-providers']));
      highlightFrame = window.requestAnimationFrame(() => {
        highlighted =
          document.getElementById(targetId) || document.getElementById('setting-llm_provider');
        highlighted?.classList.add('highlight-setting');
        highlighted?.scrollIntoView({ behavior: 'smooth', block: 'center' });
        highlightTimer = window.setTimeout(clearHighlight, 3000);
      });
    };
    window.addEventListener('highlight-settings', highlightSettings);
    return () => {
      window.removeEventListener('highlight-settings', highlightSettings);
      clearHighlight();
    };
  }, [updateAccordionView]);

  const savedThemePackRef = useRef<ThemePackId>('default');
  const unconfiguredCloudOAuthProviders = useMemo(
    () => getUnconfiguredCloudOAuthProviders(cloudOAuthProviderStatuses),
    [cloudOAuthProviderStatuses],
  );

  useEffect(() => {
    savedThemePackRef.current = resolveThemePackId(
      currentUser?.theme_pack,
      settings?.default_theme_pack,
    );
  }, [currentUser?.theme_pack, settings?.default_theme_pack]);

  useEffect(() => {
    if (!loading) {
      applyThemePack(resolveThemePackId(currentUser?.theme_pack, defaultThemePack));
    }
  }, [currentUser?.theme_pack, defaultThemePack, loading]);

  useEffect(() => {
    return () => {
      applyThemePack(savedThemePackRef.current);
    };
  }, []);

  useEffect(() => {
    if (loading) {
      return;
    }

    const frame = window.requestAnimationFrame(() => {
      settingsFilterInputRef.current?.focus();
    });

    return () => {
      window.cancelAnimationFrame(frame);
    };
  }, [loading]);

  useEffect(() => {
    if (loading) {
      return;
    }

    const root = settingsPanelRef.current;
    if (!root) {
      return;
    }

    const nextCandidates = collectSettingsSearchCompletionCandidates(root);
    setSettingsFilterCompletionCandidates((current) =>
      current.length === nextCandidates.length &&
      current.every((value, index) => value === nextCandidates[index])
        ? current
        : nextCandidates,
    );
  }, [activeAuthProviderValue, cloudOAuthProvidersLoaded, loading]);

  // Section-specific saving states
  const [embeddingSaving, setEmbeddingSaving] = useState(false);
  const indexingResources = useIndexResourceStatus(currentUser?.role === 'admin');
  const [llmSaving, setLlmSaving] = useState(false);
  const [agentBehaviorSaving, setAgentBehaviorSaving] = useState(false);

  // Scroll to and highlight setting when highlightSetting changes
  useEffect(() => {
    if (highlightSetting && !loading) {
      const element = document.getElementById(`setting-${highlightSetting}`);
      if (element) {
        const sectionWrapper = element.closest<HTMLElement>('[data-settings-accordion-section]');

        // Open any ancestor details elements so nested highlighted settings are visible.
        let ancestor: HTMLElement | null = element;
        while (sectionWrapper && ancestor && ancestor !== sectionWrapper) {
          if (ancestor.tagName === 'DETAILS') {
            (ancestor as HTMLDetailsElement).open = true;
          }
          ancestor = ancestor.parentElement;
        }

        // If the highlighted setting sits inside a collapsed accordion section, open it.
        if (sectionWrapper) {
          const sectionId = sectionWrapper.dataset
            .settingsAccordionSection as SettingsAccordionSectionId;
          updateAccordionView((current) => openSettingsAccordionNavigation(current, [sectionId]));
        }

        // Add highlight class and scroll after the accordion body has had a frame to expand.
        const timer = setTimeout(() => {
          element.classList.remove('highlight-setting');
          onHighlightComplete?.();
        }, 2000);
        const frame = window.requestAnimationFrame(() => {
          element.classList.add('highlight-setting');
          element.scrollIntoView({ behavior: 'smooth', block: 'center' });
        });
        return () => {
          clearTimeout(timer);
          window.cancelAnimationFrame(frame);
        };
      } else {
        // If the element is not found, call onHighlightComplete to clear the URL param
        onHighlightComplete?.();
      }
    }
  }, [highlightSetting, loading, onHighlightComplete, updateAccordionView]);

  // Ollama connection state (for embeddings)
  const [ollamaConnecting, setOllamaConnecting] = useState(false);
  const [ollamaConnected, setOllamaConnected] = useState(false);
  const [ollamaError, setOllamaError] = useState<string | null>(null);
  const [ollamaModels, setOllamaModels] = useState<OllamaModel[]>([]);

  // LLM Ollama connection state (separate from embedding Ollama)
  const [llmOllamaConnecting, setLlmOllamaConnecting] = useState(false);
  const [llmOllamaConnected, setLlmOllamaConnected] = useState(false);
  const [llmOllamaError, setLlmOllamaError] = useState<string | null>(null);
  const [llmOllamaModels, setLlmOllamaModels] = useState<OllamaModel[]>([]);

  // LLM provider model fetching state
  const [llmModelsFetching, setLlmModelsFetching] = useState(false);
  const [llmModelsError, setLlmModelsError] = useState<string | null>(null);
  const [llmModels, setLlmModels] = useState<LLMModel[]>([]);
  const [llmModelsLoaded, setLlmModelsLoaded] = useState(false);
  const [modelCatalogProviders, setModelCatalogProviders] = useState<ModelCatalogProvider[]>([]);
  const [modelCatalogProvidersError, setModelCatalogProvidersError] = useState<string | null>(null);
  const [modelCatalogProvidersLoading, setModelCatalogProvidersLoading] = useState(false);
  const [openAiCompatibleLoadedKey, setOpenAiCompatibleLoadedKey] = useState('');

  // GitHub Copilot auth state
  const [copilotAuthStatus, setCopilotAuthStatus] = useState<CopilotAuthStatusResponse | null>(
    null,
  );
  const [copilotConnecting, setCopilotConnecting] = useState(false);
  const [copilotDeviceCode, setCopilotDeviceCode] = useState<string>('');
  const [copilotVerificationUri, setCopilotVerificationUri] = useState<string>('');
  const [copilotRequestId, setCopilotRequestId] = useState<string | null>(null);
  const [copilotCodeCopied, setCopilotCodeCopied] = useState(false);
  const [copilotWizardVisible, setCopilotWizardVisible] = useState(false);
  const [copilotWizardStep, setCopilotWizardStep] = useState<1 | 2 | 3>(1);
  const [copilotAuthMode, setCopilotAuthMode] = useState<'oauth' | 'pat'>('oauth');
  const copilotPollTimerRef = useRef<number | null>(null);
  const copilotPollGenerationRef = useRef(0);

  // OpenAI Codex auth state
  const [openAiCodexAuthStatus, setOpenAiCodexAuthStatus] =
    useState<OpenAICodexAuthStatusResponse | null>(null);
  const [openAiCodexConnecting, setOpenAiCodexConnecting] = useState(false);
  const [openAiCodexDeviceCode, setOpenAiCodexDeviceCode] = useState<string>('');
  const [openAiCodexVerificationUri, setOpenAiCodexVerificationUri] = useState<string>('');
  const [openAiCodexRequestId, setOpenAiCodexRequestId] = useState<string | null>(null);
  const [openAiCodexCodeCopied, setOpenAiCodexCodeCopied] = useState(false);
  const [openAiCodexWizardVisible, setOpenAiCodexWizardVisible] = useState(false);
  const [openAiCodexWizardStep, setOpenAiCodexWizardStep] = useState<1 | 2 | 3>(1);
  const openAiCodexPollTimerRef = useRef<number | null>(null);
  const openAiCodexPollGenerationRef = useRef(0);

  const [claudeCodeAuthStatus, setClaudeCodeAuthStatus] =
    useState<ClaudeCodeAuthStatusResponse | null>(null);
  const [subscriptionStatusError, setSubscriptionStatusError] = useState<string | null>(null);
  const [claudeCodeStatusError, setClaudeCodeStatusError] = useState<string | null>(null);
  const [claudeCodeConnecting, setClaudeCodeConnecting] = useState(false);
  const [claudeCodeRequestId, setClaudeCodeRequestId] = useState<string | null>(null);
  const [claudeCodeAuthorizationUrl, setClaudeCodeAuthorizationUrl] = useState<string>('');
  const [claudeCodeCallbackCode, setClaudeCodeCallbackCode] = useState<string>('');
  const [claudeCodeWizardVisible, setClaudeCodeWizardVisible] = useState(false);

  // OpenAI embedding model fetching state
  const [embeddingModelsFetching, setEmbeddingModelsFetching] = useState(false);
  const [embeddingModelsError, setEmbeddingModelsError] = useState<string | null>(null);
  const [embeddingModels, setEmbeddingModels] = useState<EmbeddingModel[]>([]);
  const [embeddingModelsLoaded, setEmbeddingModelsLoaded] = useState(false);
  const embeddingModelsRequestGeneration = useRef(0);
  const [lmstudioModelActionLoading, setLmstudioModelActionLoading] = useState(false);

  // Model filter modal state (chat)
  const [showModelFilterModal, setShowModelFilterModal] = useState(false);
  const [allAvailableModels, setAllAvailableModels] = useState<AvailableModel[]>([]);
  const [selectedModels, setSelectedModels] = useState<Set<string>>(new Set());
  const [modelsLoading, setModelsLoading] = useState(false);
  const [filteredChatModels, setFilteredChatModels] = useState<AvailableModel[]>([]);
  const [automaticDefaultChatModel, setAutomaticDefaultChatModel] = useState<string | null>(null);
  const [chatModelsLoading, setChatModelsLoading] = useState(false);

  const reportLlmModelsFailure = useCallback(
    (message: string) => {
      setLlmModelsError(message);
      toast.error(message);
    },
    [toast],
  );

  const openAuthorizationPopup = useCallback(
    (url: string, blockedMessage: string) => {
      const popup = window.open('', '_blank');
      if (!popup) {
        reportLlmModelsFailure(blockedMessage);
        return false;
      }
      popup.opener = null;
      popup.location.href = url;
      return true;
    },
    [reportLlmModelsFailure],
  );

  // OpenAPI model filter modal state
  const [showOpenapiModelModal, setShowOpenapiModelModal] = useState(false);
  const [selectedOpenapiModels, setSelectedOpenapiModels] = useState<Set<string>>(new Set());
  const [openapiModelsLoading, setOpenapiModelsLoading] = useState(false);
  const [openapiAvailableModels, setOpenapiAvailableModels] = useState<AvailableModel[]>([]);

  // MCP Routes panel state
  const [showMcpRoutesPanel, setShowMcpRoutesPanel] = useState(
    () => window.location.hash === '#manage-mcp-routes',
  );
  const [mcpRoutes, setMcpRoutes] = useState<McpRouteConfig[]>([]);

  // LDAP configuration state
  const [ldapConfig, setLdapConfig] = useState<LdapConfig | null>(null);
  const [ldapFormData, setLdapFormData] = useState({
    ldap_protocol: 'ldaps' as 'ldap' | 'ldaps',
    ldap_host: '',
    ldap_port: 636,
    allow_self_signed: false,
    bind_dn: '',
    bind_password: '',
    user_search_base: '',
    user_search_filter: '(uid={username})',
    admin_group_dns: [] as string[],
    user_group_dns: [] as string[],
  });
  const [ldapTesting, setLdapTesting] = useState(false);
  const [ldapTestResult, setLdapTestResult] = useState<{
    success: boolean;
    message: string;
  } | null>(null);
  const [ldapDiscoveredOus, setLdapDiscoveredOus] = useState<string[]>([]);
  const [ldapDiscoveredGroups, setLdapDiscoveredGroups] = useState<LdapGroup[]>([]);
  const [authProviderConfig, setAuthProviderConfig] = useState<AuthProviderConfig | null>(null);
  const [authProviderConfigSaving, setAuthProviderConfigSaving] = useState(false);
  const [authTimeoutsValid, setAuthTimeoutsValid] = useState(true);
  const [authGroups, setAuthGroups] = useState<AuthGroup[]>([]);
  const [showCreateLocalUserModal, setShowCreateLocalUserModal] = useState(false);
  const [showManageAuthGroupsModal, setShowManageAuthGroupsModal] = useState(false);
  const [showAccessLevelsModal, setShowAccessLevelsModal] = useState(false);
  const [contentProtectionRefreshKey, setContentProtectionRefreshKey] = useState(0);
  const [ldapUserSearchName, setLdapUserSearchName] = useState('');
  const [ldapUserSearching, setLdapUserSearching] = useState(false);
  const [ldapUserSearchResults, setLdapUserSearchResults] = useState<LdapUserProfile[]>([]);
  const [showLdapUserSearchResults, setShowLdapUserSearchResults] = useState(false);
  const [suppressLdapUserSearchDropdown, setSuppressLdapUserSearchDropdown] = useState(false);
  const [ldapUserImporting, setLdapUserImporting] = useState(false);
  const [ldapUserPreview, setLdapUserPreview] = useState<LdapUserProfile | null>(null);
  const ldapUserSearchRequestSeqRef = useRef(0);
  const ldapUserSearchContainerRef = useRef<HTMLDivElement | null>(null);

  // Form state
  const [formData, setFormData] = useState<UpdateSettingsRequest>({});
  const [userspaceExecTimeoutDefaultDraft, setUserspaceExecTimeoutDefaultDraft] = useState(
    String(USERSPACE_EXEC_TIMEOUT_DEFAULT_SECONDS),
  );
  const [userspaceExecTimeoutMaxDraft, setUserspaceExecTimeoutMaxDraft] = useState(
    String(USERSPACE_EXEC_TIMEOUT_MAX_SECONDS),
  );
  const settingsFormRef = useRef<HTMLFormElement | null>(null);

  useEffect(() => {
    const root = settingsPanelRef.current;
    if (!root || loading) return;
    const nextCandidates = collectSettingsSearchCompletionCandidates(root);
    setSettingsFilterCompletionCandidates((current) =>
      current.length === nextCandidates.length &&
      current.every((value, index) => value === nextCandidates[index])
        ? current
        : nextCandidates,
    );
  }, [formData.chat_enabled, formData.userspace_generation_enabled, loading]);

  const userspaceExecTimeoutError = useMemo(() => {
    const defaultSeconds = parseUserspaceExecTimeoutDraft(userspaceExecTimeoutDefaultDraft);
    const maxSeconds = parseUserspaceExecTimeoutDraft(userspaceExecTimeoutMaxDraft);
    if (defaultSeconds === null || maxSeconds === null) {
      return 'Enter whole-number timeout values.';
    }
    if (maxSeconds < 30 || maxSeconds > 3600) {
      return 'Maximum command timeout must be between 30 and 3600 seconds.';
    }
    if (defaultSeconds < 1 || defaultSeconds > maxSeconds) {
      return 'Default command timeout must be at least 1 second and no greater than the maximum.';
    }
    return null;
  }, [userspaceExecTimeoutDefaultDraft, userspaceExecTimeoutMaxDraft]);

  // Track if we've already auto-tested Ollama
  const hasAutoTestedOllama = useRef(false);
  const hasAutoTestedLlmOllama = useRef(false);

  const resetEmbeddingOllamaState = useCallback(() => {
    setOllamaConnected(false);
    setOllamaError(null);
    setOllamaModels([]);
  }, []);

  const resetLlmOllamaState = useCallback(() => {
    setLlmOllamaConnected(false);
    setLlmOllamaError(null);
    setLlmOllamaModels([]);
  }, []);

  const resetLlmModelsState = useCallback(() => {
    setLlmModels([]);
    setLlmModelsError(null);
    setLlmModelsLoaded(false);
  }, []);

  const resetEmbeddingModelsState = useCallback(() => {
    embeddingModelsRequestGeneration.current += 1;
    setEmbeddingModelsFetching(false);
    setEmbeddingModels([]);
    setEmbeddingModelsError(null);
    setEmbeddingModelsLoaded(false);
  }, []);

  // Test Ollama connection (for embeddings)
  const testOllamaConnection = useCallback(
    async (protocol: 'http' | 'https', host: string, port: number) => {
      setOllamaConnecting(true);
      setOllamaError(null);
      setOllamaConnected(false);
      setOllamaModels([]);

      try {
        const response = await api.testOllamaConnection({
          protocol: protocol || 'http',
          host: host || 'localhost',
          port: port || DEFAULT_OLLAMA_PORT,
          embeddings_only: true, // Filter to embedding models only
        });

        if (response.success) {
          setOllamaConnected(true);
          setOllamaModels(response.models);
          setFormData((prev) => ({
            ...prev,
            ollama_base_url: response.base_url,
          }));
        } else {
          setOllamaError(response.message);
        }
      } catch (err) {
        setOllamaError(err instanceof Error ? err.message : 'Connection test failed');
      } finally {
        setOllamaConnecting(false);
      }
    },
    [],
  );

  // Test LLM Ollama connection (separate from embeddings)
  const testLlmOllamaConnection = useCallback(
    async (protocol: 'http' | 'https', host: string, port: number) => {
      setLlmOllamaConnecting(true);
      setLlmOllamaError(null);
      setLlmOllamaConnected(false);
      setLlmOllamaModels([]);

      try {
        const response = await api.testOllamaConnection({
          protocol: protocol || 'http',
          host: host || 'localhost',
          port: port || DEFAULT_OLLAMA_PORT,
        });

        if (response.success) {
          setLlmOllamaConnected(true);
          setLlmOllamaModels(response.models);
          setFormData((prev) => ({
            ...prev,
            llm_ollama_base_url: response.base_url,
          }));
        } else {
          setLlmOllamaError(response.message);
        }
      } catch (err) {
        setLlmOllamaError(err instanceof Error ? err.message : 'Connection test failed');
      } finally {
        setLlmOllamaConnecting(false);
      }
    },
    [],
  );

  // Fetch LLM models from provider API
  const fetchLlmModels = useCallback(
    async (
      provider:
        | 'openai'
        | 'anthropic'
        | 'openrouter'
        | 'llama_cpp'
        | 'lmstudio'
        | 'omlx'
        | 'openai_compatible'
        | 'github_copilot'
        | 'openai_codex'
        | 'claude_code',
      apiKey?: string,
      options?: {
        authMode?: 'oauth' | 'pat';
        includeDirectoryModels?: boolean;
        includeAnthropicModels?: boolean;
        includeGoogleModels?: boolean;
        baseUrl?: string;
        catalogProvider?: string;
        providerName?: string;
        modelLimits?: UpdateSettingsRequest['openai_compatible_model_limits'];
        userTriggered?: boolean;
      },
    ) => {
      if (
        (provider === 'openai' || provider === 'anthropic' || provider === 'openrouter') &&
        (!apiKey || apiKey.length < 10)
      ) {
        setLlmModelsError('Please enter a valid API key first');
        return;
      }

      setLlmModelsFetching(true);
      setLlmModelsError(null);
      setLlmModels([]);
      setLlmModelsLoaded(false);

      try {
        const response = await api.fetchLLMModels({
          provider,
          api_key: apiKey,
          auth_mode: options?.authMode,
          base_url: options?.baseUrl,
          include_directory_models: options?.includeDirectoryModels,
          include_anthropic_models: options?.includeAnthropicModels,
          include_google_models: options?.includeGoogleModels,
          catalog_provider: options?.catalogProvider,
          provider_name: options?.providerName,
          model_limits: options?.modelLimits,
        });

        if (response.success) {
          setLlmModels(response.models);
          setLlmModelsLoaded(true);
          // Auto-select a default model without capturing formData in callback deps.
          if (response.default_model) {
            setFormData((prev) => {
              const currentModel = prev.llm_model;
              const modelExists = response.models.some((m) => m.id === currentModel);
              if (!currentModel || !modelExists) {
                return {
                  ...prev,
                  llm_model: response.default_model,
                };
              }
              return prev;
            });
          }
        } else {
          const message = normalizeProviderPayloadMessage(
            response.message,
            `Failed to fetch ${formatProviderDisplayName(provider)} models`,
          );
          if (options?.userTriggered) {
            reportLlmModelsFailure(message);
          } else {
            setLlmModelsError(message);
          }
        }
      } catch (err) {
        const message = normalizeProviderFailureMessage(
          err,
          `Failed to fetch ${formatProviderDisplayName(provider)} models`,
        );
        if (options?.userTriggered) {
          reportLlmModelsFailure(message);
        } else {
          setLlmModelsError(message);
        }
      } finally {
        setLlmModelsFetching(false);
      }
    },
    [reportLlmModelsFailure],
  );

  const fetchLocalLlmModels = useCallback(
    async (
      provider: 'llama_cpp' | 'lmstudio' | 'omlx',
      connection: ProviderConnectionDescriptor,
      protocol: 'http' | 'https' | null | undefined,
      host: string | null | undefined,
      port: number | null | undefined,
      apiKey?: string,
    ) => {
      await fetchLlmModels(provider, apiKey, {
        baseUrl: buildLocalBaseUrl(protocol, host, port, connection),
      });
    },
    [fetchLlmModels],
  );

  const loadModelCatalogProviders = useCallback(async () => {
    setModelCatalogProvidersLoading(true);
    setModelCatalogProvidersError(null);
    try {
      setModelCatalogProviders(await api.listModelCatalogProviders());
    } catch {
      setModelCatalogProvidersError('Catalog references are unavailable right now.');
    } finally {
      setModelCatalogProvidersLoading(false);
    }
  }, []);

  useEffect(() => {
    if (formData.llm_provider !== 'openai_compatible' || modelCatalogProviders.length) return;
    let cancelled = false;
    void loadModelCatalogProviders().then(() => {
      if (cancelled) return;
    });
    return () => {
      cancelled = true;
    };
  }, [formData.llm_provider, loadModelCatalogProviders, modelCatalogProviders.length]);

  const fetchLlamaCppLlmModels = useCallback(async () => {
    await fetchLocalLlmModels(
      'llama_cpp',
      PROVIDER_CONNECTIONS.llamaCppLlm,
      formData.llm_llama_cpp_protocol,
      formData.llm_llama_cpp_host,
      formData.llm_llama_cpp_port,
    );
  }, [
    fetchLocalLlmModels,
    formData.llm_llama_cpp_host,
    formData.llm_llama_cpp_port,
    formData.llm_llama_cpp_protocol,
  ]);

  const fetchLmstudioLlmModels = useCallback(async () => {
    await fetchLocalLlmModels(
      'lmstudio',
      PROVIDER_CONNECTIONS.lmstudioLlm,
      formData.llm_lmstudio_protocol,
      formData.llm_lmstudio_host,
      formData.llm_lmstudio_port,
      formData.lmstudio_api_key,
    );
  }, [
    fetchLocalLlmModels,
    formData.llm_lmstudio_host,
    formData.llm_lmstudio_port,
    formData.llm_lmstudio_protocol,
    formData.lmstudio_api_key,
  ]);

  const fetchOmlxLlmModels = useCallback(async () => {
    await fetchLocalLlmModels(
      'omlx',
      PROVIDER_CONNECTIONS.omlxLlm,
      formData.llm_omlx_protocol,
      formData.llm_omlx_host,
      formData.llm_omlx_port,
      formData.omlx_api_key,
    );
  }, [
    fetchLocalLlmModels,
    formData.llm_omlx_host,
    formData.llm_omlx_port,
    formData.llm_omlx_protocol,
    formData.omlx_api_key,
  ]);

  const fetchCopilotModels = useCallback(
    async (userTriggered = false) => {
      await fetchLlmModels('github_copilot', undefined, {
        authMode: copilotAuthMode,
        ...COPILOT_MODEL_FETCH_OPTIONS,
        userTriggered,
      });
    },
    [copilotAuthMode, fetchLlmModels],
  );

  const refreshCopilotStatus = useCallback(
    async (options?: { quiet?: boolean }) => {
      try {
        const status = await api.getCopilotAuthStatus();
        setCopilotAuthStatus(status);
        setFormData((prev) => ({
          ...prev,
          github_copilot_base_url: status.base_url,
          github_copilot_enterprise_url: status.enterprise_url ?? null,
        }));
        return status;
      } catch (err) {
        setCopilotAuthStatus(null);
        if (!options?.quiet) {
          reportLlmModelsFailure(
            normalizeProviderFailureMessage(err, 'Failed to check GitHub Copilot status'),
          );
        }
        return null;
      }
    },
    [reportLlmModelsFailure],
  );

  const clearCopilotPollTimer = useCallback(() => {
    copilotPollGenerationRef.current += 1;
    if (copilotPollTimerRef.current !== null) {
      window.clearTimeout(copilotPollTimerRef.current);
      copilotPollTimerRef.current = null;
    }
  }, []);

  const pollCopilotDeviceFlow = useCallback(
    async (requestId: string, delaySeconds: number, generation: number) => {
      clearCopilotPollTimer();
      copilotPollGenerationRef.current = generation;
      copilotPollTimerRef.current = window.setTimeout(
        async () => {
          if (copilotPollGenerationRef.current !== generation) {
            return;
          }

          try {
            const response = await api.pollCopilotDeviceFlow({ request_id: requestId });
            if (response.status === 'pending') {
              await pollCopilotDeviceFlow(requestId, response.retry_after_seconds || 5, generation);
              return;
            }

            if (response.status === 'connected') {
              clearCopilotPollTimer();
              setCopilotConnecting(false);
              setCopilotRequestId(null);
              setCopilotDeviceCode('');
              setCopilotVerificationUri('');
              setCopilotCodeCopied(false);
              setCopilotWizardVisible(false);
              setCopilotWizardStep(1);
              await refreshCopilotStatus({ quiet: true });
              toast.success('GitHub Copilot connected successfully');
              const selectedProvider = formData.llm_provider || 'openai';
              if (selectedProvider === 'github_copilot') {
                await fetchCopilotModels(true);
              }
              return;
            }

            clearCopilotPollTimer();
            setCopilotConnecting(false);
            setCopilotRequestId(null);
            setCopilotDeviceCode('');
            setCopilotVerificationUri('');
            setCopilotCodeCopied(false);
            setCopilotWizardVisible(false);
            setCopilotWizardStep(1);
            reportLlmModelsFailure(
              normalizeProviderPayloadMessage(
                response.message,
                'GitHub Copilot authorization failed',
              ),
            );
          } catch (err) {
            clearCopilotPollTimer();
            setCopilotConnecting(false);
            setCopilotRequestId(null);
            setCopilotDeviceCode('');
            setCopilotVerificationUri('');
            setCopilotCodeCopied(false);
            setCopilotWizardVisible(false);
            setCopilotWizardStep(1);
            const status =
              typeof err === 'object' && err !== null && 'status' in err
                ? (err as { status?: number }).status
                : undefined;
            if (status === 404) {
              reportLlmModelsFailure(
                'GitHub Copilot authorization session expired or server reloaded. Click Connect again.',
              );
            } else {
              reportLlmModelsFailure(
                normalizeProviderFailureMessage(err, 'GitHub Copilot authorization failed'),
              );
            }
          }
        },
        Math.max(delaySeconds, 1) * 1000,
      );
    },
    [
      clearCopilotPollTimer,
      fetchCopilotModels,
      formData.llm_provider,
      refreshCopilotStatus,
      reportLlmModelsFailure,
      toast,
    ],
  );

  const startCopilotDeviceFlow = useCallback(async () => {
    setLlmModelsError(null);
    setCopilotConnecting(true);
    clearCopilotPollTimer();
    setCopilotCodeCopied(false);
    setCopilotWizardVisible(false);
    setCopilotWizardStep(1);

    try {
      const response = await api.startCopilotDeviceFlow({ deployment_type: 'github.com' });
      if (!isNonEmptyString(response.request_id)) {
        throw new Error('GitHub Copilot did not return an authorization request ID');
      }
      if (!isNonEmptyString(response.user_code)) {
        throw new Error('GitHub Copilot did not return a device code');
      }
      if (!isNonEmptyString(response.verification_uri)) {
        throw new Error('GitHub did not return an authorization URL');
      }
      setCopilotRequestId(response.request_id);
      setCopilotDeviceCode(response.user_code);
      setCopilotVerificationUri(response.verification_uri);
      setCopilotWizardVisible(true);
      setCopilotWizardStep(1);
      const pollGeneration = copilotPollGenerationRef.current + 1;
      copilotPollGenerationRef.current = pollGeneration;
      await pollCopilotDeviceFlow(response.request_id, response.interval || 5, pollGeneration);
    } catch (err) {
      setCopilotConnecting(false);
      setCopilotRequestId(null);
      setCopilotWizardVisible(false);
      setCopilotWizardStep(1);
      reportLlmModelsFailure(
        normalizeProviderFailureMessage(err, 'Failed to start GitHub Copilot authorization'),
      );
    }
  }, [clearCopilotPollTimer, pollCopilotDeviceFlow, reportLlmModelsFailure]);

  const clearCopilotAuth = useCallback(async () => {
    clearCopilotPollTimer();
    setCopilotConnecting(false);
    setCopilotRequestId(null);
    setCopilotDeviceCode('');
    setCopilotVerificationUri('');
    setCopilotCodeCopied(false);
    setCopilotWizardVisible(false);
    setCopilotWizardStep(1);
    try {
      await api.clearCopilotAuth();
      await refreshCopilotStatus({ quiet: true });
      resetLlmModelsState();
      toast.success('GitHub Copilot connection removed');
    } catch (err) {
      reportLlmModelsFailure(
        normalizeProviderFailureMessage(err, 'Failed to clear GitHub Copilot auth'),
      );
    }
  }, [
    clearCopilotPollTimer,
    refreshCopilotStatus,
    reportLlmModelsFailure,
    resetLlmModelsState,
    toast,
  ]);

  const handleCopilotDeviceCodeCopied = useCallback(() => {
    toast.success('Device code copied');
    setCopilotCodeCopied(true);
    window.setTimeout(() => setCopilotCodeCopied(false), 2000);
  }, [toast]);

  const handleCopilotDeviceCodeCopyError = useCallback(() => {
    setLlmModelsError('Unable to copy device code. Please copy it manually.');
  }, []);

  const openCopilotAuthorizationPage = useCallback(() => {
    if (!copilotVerificationUri) {
      return;
    }
    if (
      !openAuthorizationPopup(
        copilotVerificationUri,
        'GitHub Copilot authorization popup was blocked. Allow popups and try again.',
      )
    ) {
      return;
    }
    setCopilotWizardStep(3);
  }, [copilotVerificationUri, openAuthorizationPopup]);

  const fetchOpenAiCodexModels = useCallback(
    async (userTriggered = false) => {
      await fetchLlmModels('openai_codex', undefined, { userTriggered });
    },
    [fetchLlmModels],
  );

  const fetchClaudeCodeModels = useCallback(
    async (userTriggered = false) => {
      await fetchLlmModels('claude_code', undefined, { userTriggered });
    },
    [fetchLlmModels],
  );

  const refreshOpenAiCodexStatus = useCallback(
    async (options?: { quiet?: boolean }) => {
      try {
        const status = await api.getOpenAICodexAuthStatus();
        setOpenAiCodexAuthStatus(status);
        setSubscriptionStatusError(null);
        setFormData((prev) => ({
          ...prev,
          openai_codex_base_url: status.base_url,
        }));
        return status;
      } catch (err) {
        setOpenAiCodexAuthStatus(null);
        setSubscriptionStatusError(
          normalizeProviderFailureMessage(err, 'Failed to check OpenAI Codex status'),
        );
        if (!options?.quiet) {
          reportLlmModelsFailure(
            normalizeProviderFailureMessage(err, 'Failed to check OpenAI Codex status'),
          );
        }
        return null;
      }
    },
    [reportLlmModelsFailure],
  );

  const clearOpenAiCodexPollTimer = useCallback(() => {
    openAiCodexPollGenerationRef.current += 1;
    if (openAiCodexPollTimerRef.current !== null) {
      window.clearTimeout(openAiCodexPollTimerRef.current);
      openAiCodexPollTimerRef.current = null;
    }
  }, []);

  const pollOpenAiCodexDeviceFlow = useCallback(
    async (requestId: string, delaySeconds: number, generation: number) => {
      clearOpenAiCodexPollTimer();
      openAiCodexPollGenerationRef.current = generation;
      openAiCodexPollTimerRef.current = window.setTimeout(
        async () => {
          if (openAiCodexPollGenerationRef.current !== generation) {
            return;
          }

          try {
            const response = await api.pollOpenAICodexDeviceFlow({ request_id: requestId });
            if (response.status === 'pending') {
              await pollOpenAiCodexDeviceFlow(
                requestId,
                response.retry_after_seconds || 5,
                generation,
              );
              return;
            }

            if (response.status === 'connected') {
              clearOpenAiCodexPollTimer();
              setOpenAiCodexConnecting(false);
              setOpenAiCodexRequestId(null);
              setOpenAiCodexDeviceCode('');
              setOpenAiCodexVerificationUri('');
              setOpenAiCodexCodeCopied(false);
              setOpenAiCodexWizardVisible(false);
              setOpenAiCodexWizardStep(1);
              await refreshOpenAiCodexStatus({ quiet: true });
              toast.success('OpenAI Codex connected successfully');
              const selectedProvider = formData.llm_provider || 'openai';
              if (selectedProvider === 'openai_codex') {
                await fetchOpenAiCodexModels(true);
              }
              return;
            }

            clearOpenAiCodexPollTimer();
            setOpenAiCodexConnecting(false);
            setOpenAiCodexRequestId(null);
            setOpenAiCodexDeviceCode('');
            setOpenAiCodexVerificationUri('');
            setOpenAiCodexCodeCopied(false);
            setOpenAiCodexWizardVisible(false);
            setOpenAiCodexWizardStep(1);
            reportLlmModelsFailure(
              normalizeProviderPayloadMessage(
                response.message,
                'OpenAI Codex authorization failed',
              ),
            );
          } catch (err) {
            clearOpenAiCodexPollTimer();
            setOpenAiCodexConnecting(false);
            setOpenAiCodexRequestId(null);
            setOpenAiCodexDeviceCode('');
            setOpenAiCodexVerificationUri('');
            setOpenAiCodexCodeCopied(false);
            setOpenAiCodexWizardVisible(false);
            setOpenAiCodexWizardStep(1);
            const status =
              typeof err === 'object' && err !== null && 'status' in err
                ? (err as { status?: number }).status
                : undefined;
            if (status === 404) {
              reportLlmModelsFailure(
                'OpenAI Codex authorization session expired or server reloaded. Click Connect again.',
              );
            } else {
              reportLlmModelsFailure(
                normalizeProviderFailureMessage(err, 'OpenAI Codex authorization failed'),
              );
            }
          }
        },
        Math.max(delaySeconds, 1) * 1000,
      );
    },
    [
      clearOpenAiCodexPollTimer,
      fetchOpenAiCodexModels,
      formData.llm_provider,
      reportLlmModelsFailure,
      refreshOpenAiCodexStatus,
      toast,
    ],
  );

  const startOpenAiCodexDeviceFlow = useCallback(async () => {
    setLlmModelsError(null);
    setOpenAiCodexConnecting(true);
    clearOpenAiCodexPollTimer();
    setOpenAiCodexCodeCopied(false);
    setOpenAiCodexWizardVisible(false);
    setOpenAiCodexWizardStep(1);

    try {
      const response = await api.startOpenAICodexDeviceFlow({ deployment_type: 'openai.com' });
      if (!isNonEmptyString(response.request_id)) {
        throw new Error('OpenAI Codex did not return an authorization request ID');
      }
      if (!isNonEmptyString(response.user_code)) {
        throw new Error('OpenAI Codex did not return a device code');
      }
      if (!isNonEmptyString(response.verification_uri)) {
        throw new Error('OpenAI did not return an authorization URL');
      }
      setOpenAiCodexRequestId(response.request_id);
      setOpenAiCodexDeviceCode(response.user_code);
      setOpenAiCodexVerificationUri(response.verification_uri);
      setOpenAiCodexWizardVisible(true);
      setOpenAiCodexWizardStep(1);
      const pollGeneration = openAiCodexPollGenerationRef.current + 1;
      openAiCodexPollGenerationRef.current = pollGeneration;
      await pollOpenAiCodexDeviceFlow(response.request_id, response.interval || 5, pollGeneration);
    } catch (err) {
      setOpenAiCodexConnecting(false);
      setOpenAiCodexRequestId(null);
      setOpenAiCodexWizardVisible(false);
      setOpenAiCodexWizardStep(1);
      reportLlmModelsFailure(
        normalizeProviderFailureMessage(err, 'Failed to start OpenAI Codex authorization'),
      );
    }
  }, [clearOpenAiCodexPollTimer, pollOpenAiCodexDeviceFlow, reportLlmModelsFailure]);

  const clearOpenAiCodexAuth = useCallback(async () => {
    clearOpenAiCodexPollTimer();
    setOpenAiCodexConnecting(false);
    setOpenAiCodexRequestId(null);
    setOpenAiCodexDeviceCode('');
    setOpenAiCodexVerificationUri('');
    setOpenAiCodexCodeCopied(false);
    setOpenAiCodexWizardVisible(false);
    setOpenAiCodexWizardStep(1);
    try {
      await api.clearOpenAICodexAuth();
      await refreshOpenAiCodexStatus({ quiet: true });
      resetLlmModelsState();
      toast.success('OpenAI Codex connection removed');
    } catch (err) {
      reportLlmModelsFailure(
        normalizeProviderFailureMessage(err, 'Failed to clear OpenAI Codex auth'),
      );
    }
  }, [
    clearOpenAiCodexPollTimer,
    refreshOpenAiCodexStatus,
    reportLlmModelsFailure,
    resetLlmModelsState,
    toast,
  ]);

  const handleOpenAiCodexDeviceCodeCopied = useCallback(() => {
    toast.success('Device code copied');
    setOpenAiCodexCodeCopied(true);
    window.setTimeout(() => setOpenAiCodexCodeCopied(false), 2000);
  }, [toast]);

  const handleOpenAiCodexDeviceCodeCopyError = useCallback(() => {
    setLlmModelsError('Unable to copy device code. Please copy it manually.');
  }, []);

  const openOpenAiCodexAuthorizationPage = useCallback(() => {
    if (!openAiCodexVerificationUri) {
      return;
    }
    if (
      !openAuthorizationPopup(
        openAiCodexVerificationUri,
        'OpenAI Codex authorization popup was blocked. Allow popups and try again.',
      )
    ) {
      return;
    }
    setOpenAiCodexWizardStep(3);
  }, [openAiCodexVerificationUri, openAuthorizationPopup]);

  const refreshClaudeCodeStatus = useCallback(
    async (options?: { quiet?: boolean }) => {
      try {
        const status = await api.getClaudeCodeAuthStatus();
        if (!isValidClaudeCodeAuthStatusResponse(status)) {
          throw new Error('Failed to check Claude Code status');
        }
        setClaudeCodeAuthStatus(status);
        setClaudeCodeStatusError(null);
        return status;
      } catch (err) {
        setClaudeCodeAuthStatus(null);
        setClaudeCodeStatusError(
          normalizeProviderFailureMessage(err, 'Failed to check Claude Code status'),
        );
        if (!options?.quiet) {
          reportLlmModelsFailure(
            normalizeProviderFailureMessage(err, 'Failed to check Claude Code status'),
          );
        }
        return null;
      }
    },
    [reportLlmModelsFailure],
  );

  const startClaudeCodeAuth = useCallback(async () => {
    setLlmModelsError(null);
    setClaudeCodeConnecting(true);
    setClaudeCodeRequestId(null);
    setClaudeCodeAuthorizationUrl('');
    setClaudeCodeCallbackCode('');
    setClaudeCodeWizardVisible(false);
    try {
      const response = await api.startClaudeCodeAuth();
      if (!isNonEmptyString(response.request_id)) {
        throw new Error('Claude Code did not return an authorization request ID');
      }
      if (!isNonEmptyString(response.authorization_url)) {
        throw new Error('Claude Code did not return an authorization URL');
      }
      setClaudeCodeRequestId(response.request_id);
      setClaudeCodeAuthorizationUrl(response.authorization_url);
      setClaudeCodeWizardVisible(true);
      openAuthorizationPopup(
        response.authorization_url,
        'Claude Code authorization popup was blocked. Allow popups and try again.',
      );
    } catch (err) {
      setClaudeCodeRequestId(null);
      setClaudeCodeWizardVisible(false);
      reportLlmModelsFailure(
        normalizeProviderFailureMessage(err, 'Failed to start Claude Code authorization'),
      );
    } finally {
      // Authorization has started; we're now waiting on the user to paste the
      // code, so stop the connecting state to re-enable the input field.
      setClaudeCodeConnecting(false);
    }
  }, [openAuthorizationPopup, reportLlmModelsFailure]);

  const completeClaudeCodeAuth = useCallback(
    async (codeOverride?: string) => {
      if (!claudeCodeRequestId) {
        setLlmModelsError('Start Claude Code authorization first.');
        return;
      }
      const code = (codeOverride ?? claudeCodeCallbackCode).trim();
      if (!code) {
        setLlmModelsError('Paste the Claude authorization code.');
        return;
      }
      setClaudeCodeConnecting(true);
      setLlmModelsError(null);
      try {
        const response = await api.completeClaudeCodeAuth({
          request_id: claudeCodeRequestId,
          code,
        });
        if (!response.success || response.status !== 'connected') {
          throw new Error(
            normalizeProviderPayloadMessage(response.message, 'Claude Code authorization failed'),
          );
        }
        setClaudeCodeRequestId(null);
        setClaudeCodeAuthorizationUrl('');
        setClaudeCodeCallbackCode('');
        setClaudeCodeWizardVisible(false);
        await refreshClaudeCodeStatus({ quiet: true });
        toast.success('Claude Code connected successfully');
        if ((formData.llm_provider || 'openai') === 'claude_code') {
          await fetchClaudeCodeModels(true);
        }
      } catch (err) {
        reportLlmModelsFailure(
          normalizeProviderFailureMessage(err, 'Claude Code authorization failed'),
        );
      } finally {
        setClaudeCodeConnecting(false);
      }
    },
    [
      claudeCodeCallbackCode,
      claudeCodeRequestId,
      fetchClaudeCodeModels,
      formData.llm_provider,
      reportLlmModelsFailure,
      refreshClaudeCodeStatus,
      toast,
    ],
  );

  const openClaudeCodeAuthorizationPage = useCallback(() => {
    if (!claudeCodeAuthorizationUrl) {
      return;
    }
    openAuthorizationPopup(
      claudeCodeAuthorizationUrl,
      'Claude Code authorization popup was blocked. Allow popups and try again.',
    );
  }, [claudeCodeAuthorizationUrl, openAuthorizationPopup]);

  const cancelClaudeCodeAuth = useCallback(async () => {
    const requestId = claudeCodeRequestId;
    setClaudeCodeRequestId(null);
    setClaudeCodeAuthorizationUrl('');
    setClaudeCodeCallbackCode('');
    setClaudeCodeWizardVisible(false);
    setClaudeCodeConnecting(false);
    if (requestId) {
      try {
        await api.cancelClaudeCodeAuth({ request_id: requestId });
      } catch (err) {
        reportLlmModelsFailure(
          normalizeProviderFailureMessage(err, 'Failed to cancel Claude Code authorization'),
        );
      }
    }
  }, [claudeCodeRequestId, reportLlmModelsFailure]);

  // Fetch embedding models from hosted provider APIs
  const fetchEmbeddingModels = useCallback(
    async (
      provider: 'openai' | 'openai_codex' | 'openrouter' | 'openai_compatible',
      apiKey: string,
      baseUrl?: string,
    ) => {
      const providerLabel =
        provider === 'openrouter'
          ? 'OpenRouter'
          : provider === 'openai_codex'
            ? 'OpenAI Codex'
            : provider === 'openai_compatible'
              ? 'OpenAI-compatible'
              : 'OpenAI';
      if (
        provider !== 'openai_codex' &&
        provider !== 'openai_compatible' &&
        (!apiKey || apiKey.length < 10)
      ) {
        setEmbeddingModelsError(`Please enter a valid ${providerLabel} API key first`);
        return;
      }

      setEmbeddingModelsFetching(true);
      setEmbeddingModelsError(null);
      setEmbeddingModels([]);
      setEmbeddingModelsLoaded(false);
      const generation = ++embeddingModelsRequestGeneration.current;

      try {
        const response = await api.fetchEmbeddingModels({
          provider,
          api_key: provider === 'openai_codex' ? '' : apiKey,
          base_url: baseUrl,
          model:
            provider === 'openai_compatible' ? formData.embedding_model || undefined : undefined,
        });
        if (generation !== embeddingModelsRequestGeneration.current) return;

        if (response.success) {
          setEmbeddingModels(response.models);
          setEmbeddingModelsLoaded(true);
          // Auto-select the default model if none is currently set or the current one isn't in the list
          if (response.default_model) {
            setFormData((prev) => {
              const currentModel = prev.embedding_model;
              return !currentModel || !response.models.some((m) => m.id === currentModel)
                ? { ...prev, embedding_model: response.default_model }
                : prev;
            });
          }
        } else {
          if (generation === embeddingModelsRequestGeneration.current) {
            setEmbeddingModelsError(response.message);
          }
        }
      } catch (err) {
        if (generation === embeddingModelsRequestGeneration.current)
          setEmbeddingModelsError(
            err instanceof Error ? err.message : 'Failed to fetch embedding models',
          );
      } finally {
        if (generation === embeddingModelsRequestGeneration.current)
          setEmbeddingModelsFetching(false);
      }
    },
    [formData.embedding_model],
  );

  const fetchLocalEmbeddingModels = useCallback(
    async (
      provider: 'llama_cpp' | 'lmstudio' | 'omlx',
      connection: ProviderConnectionDescriptor,
      protocol: 'http' | 'https' | null | undefined,
      host: string | null | undefined,
      port: number | null | undefined,
      apiKey?: string,
    ) => {
      setEmbeddingModelsFetching(true);
      setEmbeddingModelsError(null);
      setEmbeddingModels([]);
      setEmbeddingModelsLoaded(false);
      const generation = ++embeddingModelsRequestGeneration.current;

      try {
        const response = await api.fetchEmbeddingModels({
          provider,
          api_key: apiKey,
          base_url: buildLocalBaseUrl(protocol, host, port, connection),
          model: formData.embedding_model || undefined,
        });
        if (generation !== embeddingModelsRequestGeneration.current) return;

        if (response.success) {
          setEmbeddingModels(response.models);
          setEmbeddingModelsLoaded(true);
          if (response.default_model)
            setFormData((prev) => ({
              ...prev,
              embedding_model: prev.embedding_model || response.default_model,
            }));
        } else {
          if (generation === embeddingModelsRequestGeneration.current)
            setEmbeddingModelsError(response.message);
        }
      } catch (err) {
        if (generation === embeddingModelsRequestGeneration.current)
          setEmbeddingModelsError(
            err instanceof Error ? err.message : 'Failed to fetch embedding models',
          );
      } finally {
        if (generation === embeddingModelsRequestGeneration.current)
          setEmbeddingModelsFetching(false);
      }
    },
    [formData.embedding_model],
  );

  const fetchLlamaCppEmbeddingModels = useCallback(async () => {
    await fetchLocalEmbeddingModels(
      'llama_cpp',
      PROVIDER_CONNECTIONS.llamaCppEmbedding,
      formData.llama_cpp_protocol,
      formData.llama_cpp_host,
      formData.llama_cpp_port,
    );
  }, [
    fetchLocalEmbeddingModels,
    formData.llama_cpp_host,
    formData.llama_cpp_port,
    formData.llama_cpp_protocol,
  ]);

  const fetchLmstudioEmbeddingModels = useCallback(async () => {
    await fetchLocalEmbeddingModels(
      'lmstudio',
      PROVIDER_CONNECTIONS.lmstudioEmbedding,
      formData.lmstudio_protocol,
      formData.lmstudio_host,
      formData.lmstudio_port,
      formData.lmstudio_api_key,
    );
  }, [
    fetchLocalEmbeddingModels,
    formData.lmstudio_host,
    formData.lmstudio_port,
    formData.lmstudio_protocol,
    formData.lmstudio_api_key,
  ]);

  const fetchOmlxEmbeddingModels = useCallback(async () => {
    await fetchLocalEmbeddingModels(
      'omlx',
      PROVIDER_CONNECTIONS.omlxEmbedding,
      formData.omlx_protocol,
      formData.omlx_host,
      formData.omlx_port,
      formData.omlx_api_key,
    );
  }, [
    fetchLocalEmbeddingModels,
    formData.omlx_host,
    formData.omlx_port,
    formData.omlx_protocol,
    formData.omlx_api_key,
  ]);

  const getLmstudioChatBaseUrl = useCallback(
    () =>
      buildLocalBaseUrl(
        formData.llm_lmstudio_protocol,
        formData.llm_lmstudio_host,
        formData.llm_lmstudio_port,
        PROVIDER_CONNECTIONS.lmstudioLlm,
      ),
    [formData.llm_lmstudio_host, formData.llm_lmstudio_port, formData.llm_lmstudio_protocol],
  );

  const getLmstudioEmbeddingBaseUrl = useCallback(
    () =>
      buildLocalBaseUrl(
        formData.lmstudio_protocol,
        formData.lmstudio_host,
        formData.lmstudio_port,
        PROVIDER_CONNECTIONS.lmstudioEmbedding,
      ),
    [formData.lmstudio_host, formData.lmstudio_port, formData.lmstudio_protocol],
  );

  const loadSelectedLmstudioModel = useCallback(
    async (role: 'llm' | 'embedding') => {
      const model = ((role === 'llm' ? formData.llm_model : formData.embedding_model) || '').trim();
      if (!model) {
        const message =
          role === 'llm'
            ? 'Select an LM Studio chat model first'
            : 'Select an LM Studio embedding model first';
        if (role === 'llm') {
          setLlmModelsError(message);
        } else {
          setEmbeddingModelsError(message);
        }
        return;
      }

      setLmstudioModelActionLoading(true);
      if (role === 'llm') {
        setLlmModelsError(null);
      } else {
        setEmbeddingModelsError(null);
      }
      try {
        const response = await api.loadLmstudioModel({
          base_url: role === 'llm' ? getLmstudioChatBaseUrl() : getLmstudioEmbeddingBaseUrl(),
          model,
        });
        if (!response.success) {
          throw new Error(response.message);
        }
        toast.success('LM Studio model load requested');
        if (role === 'llm') {
          await fetchLmstudioLlmModels();
        } else {
          await fetchLmstudioEmbeddingModels();
        }
      } catch (err) {
        const message = err instanceof Error ? err.message : 'Failed to load LM Studio model';
        if (role === 'llm') {
          setLlmModelsError(message);
        } else {
          setEmbeddingModelsError(message);
        }
      } finally {
        setLmstudioModelActionLoading(false);
      }
    },
    [
      fetchLmstudioEmbeddingModels,
      fetchLmstudioLlmModels,
      formData.embedding_model,
      formData.llm_model,
      getLmstudioChatBaseUrl,
      getLmstudioEmbeddingBaseUrl,
      toast,
    ],
  );

  const unloadSelectedLmstudioModel = useCallback(
    async (role: 'llm' | 'embedding') => {
      const model = ((role === 'llm' ? formData.llm_model : formData.embedding_model) || '').trim();
      const modelInfo =
        role === 'llm'
          ? llmModels.find((item) => item.id === model)
          : embeddingModels.find((item) => item.id === model);
      const hasLoadedInstance = !!(
        modelInfo?.loaded_instances && modelInfo.loaded_instances.length > 0
      );
      if (!model && !hasLoadedInstance) {
        const message =
          role === 'llm'
            ? 'Select a loaded LM Studio chat model first'
            : 'Select a loaded LM Studio embedding model first';
        if (role === 'llm') {
          setLlmModelsError(message);
        } else {
          setEmbeddingModelsError(message);
        }
        return;
      }

      setLmstudioModelActionLoading(true);
      if (role === 'llm') {
        setLlmModelsError(null);
      } else {
        setEmbeddingModelsError(null);
      }
      try {
        // Pass only the model name so the backend unloads every instance of it.
        // (LM Studio supports multiple concurrent instances of the same model.)
        const response = await api.unloadLmstudioModel({
          base_url: role === 'llm' ? getLmstudioChatBaseUrl() : getLmstudioEmbeddingBaseUrl(),
          instance_id: undefined,
          model: model || undefined,
        });
        if (!response.success) {
          throw new Error(response.message);
        }
        toast.success('LM Studio model unload requested');
        if (role === 'llm') {
          await fetchLmstudioLlmModels();
        } else {
          await fetchLmstudioEmbeddingModels();
        }
      } catch (err) {
        const message = err instanceof Error ? err.message : 'Failed to unload LM Studio model';
        if (role === 'llm') {
          setLlmModelsError(message);
        } else {
          setEmbeddingModelsError(message);
        }
      } finally {
        setLmstudioModelActionLoading(false);
      }
    },
    [
      embeddingModels,
      fetchLmstudioEmbeddingModels,
      fetchLmstudioLlmModels,
      formData.embedding_model,
      formData.llm_model,
      getLmstudioChatBaseUrl,
      getLmstudioEmbeddingBaseUrl,
      llmModels,
      toast,
    ],
  );

  // --- Shared model-fetching helpers for Chat & OpenAPI modal ---
  const fetchModelsForModal = useCallback(async (): Promise<{
    models: AvailableModel[];
    response: Awaited<ReturnType<typeof api.getAllModels>>;
  }> => {
    const response = await api.getAllModels();
    let models: AvailableModel[] = response.models.map((model) => ({
      ...model,
      provider: normalizeLlmProvider(model.provider) as AvailableModel['provider'],
    }));

    const copilotPatToken = (
      formData.github_models_api_token ||
      settings?.github_models_api_token ||
      ''
    ).trim();
    const copilotConnected = Boolean(
      copilotAuthStatus?.connected || settings?.has_github_copilot_auth,
    );
    const hasSelectedAuth = copilotAuthMode === 'pat' ? Boolean(copilotPatToken) : copilotConnected;
    if (hasSelectedAuth) {
      const githubResponse = await api.fetchLLMModels({
        provider: 'github_copilot',
        auth_mode: copilotAuthMode,
        include_directory_models: COPILOT_MODEL_FETCH_OPTIONS.includeDirectoryModels,
        include_anthropic_models: COPILOT_MODEL_FETCH_OPTIONS.includeAnthropicModels,
        include_google_models: COPILOT_MODEL_FETCH_OPTIONS.includeGoogleModels,
      });
      if (githubResponse.success) {
        const contextLimitById = new Map(models.map((m) => [m.id, m.context_limit]));
        const nonGithubModels = models.filter((m) => m.provider !== 'github_copilot');
        const githubModels: AvailableModel[] = githubResponse.models.map((m) => ({
          ...m,
          provider: 'github_copilot',
          context_limit: contextLimitById.get(m.id) ?? 200000,
        }));
        models = [...nonGithubModels, ...githubModels];
      }
    }

    if (openAiCodexAuthStatus?.connected || settings?.has_openai_codex_auth) {
      const codexResponse = await api.fetchLLMModels({ provider: 'openai_codex' });
      if (codexResponse.success) {
        const contextLimitById = new Map(models.map((m) => [m.id, m.context_limit]));
        const nonCodexModels = models.filter((m) => m.provider !== 'openai_codex');
        const codexModels: AvailableModel[] = codexResponse.models.map((m) => ({
          ...m,
          provider: 'openai_codex',
          context_limit: contextLimitById.get(m.id) ?? m.context_limit ?? 200000,
        }));
        models = [...nonCodexModels, ...codexModels];
      }
    }

    if (claudeCodeAuthStatus?.connected || settings?.has_claude_code_auth) {
      const claudeCodeResponse = await api.fetchLLMModels({ provider: 'claude_code' });
      if (claudeCodeResponse.success) {
        const contextLimitById = new Map(models.map((m) => [m.id, m.context_limit]));
        const nonClaudeCodeModels = models.filter((m) => m.provider !== 'claude_code');
        const claudeCodeModels: AvailableModel[] = claudeCodeResponse.models.map((m) => ({
          ...m,
          provider: 'claude_code',
          context_limit: contextLimitById.get(m.id) ?? m.context_limit ?? 200000,
        }));
        models = [...nonClaudeCodeModels, ...claudeCodeModels];
      }
    }

    return { models, response };
  }, [
    copilotAuthMode,
    copilotAuthStatus?.connected,
    formData.github_models_api_token,
    settings?.github_models_api_token,
    settings?.has_github_copilot_auth,
    openAiCodexAuthStatus?.connected,
    settings?.has_openai_codex_auth,
    claudeCodeAuthStatus?.connected,
    settings?.has_claude_code_auth,
  ]);

  const initSelectedFromAllowed = (
    models: AvailableModel[],
    allowedModels: string[],
  ): Set<string> => {
    const toScopedKey = (model: AvailableModel): string => `${model.provider}::${model.id}`;
    const modelIdVariants = (modelId: string): Set<string> => {
      const raw = modelId.trim().replace(/^\/+/, '').toLowerCase();
      if (!raw) return new Set();
      const variants = new Set([raw]);
      if (raw.includes('/')) {
        variants.add(raw.split('/').slice(1).join('/'));
      }
      return variants;
    };
    const scopedAllowedMatchesModel = (allowed: string, model: AvailableModel): boolean => {
      const [allowedProvider, allowedModelId] = allowed.trim().split('::', 2);
      if (
        normalizeLlmProvider(allowedProvider as LlmProviderWire) !== model.provider ||
        !allowedModelId
      )
        return false;
      const allowedVariants = modelIdVariants(allowedModelId);
      return [...modelIdVariants(model.id)].some((variant) => allowedVariants.has(variant));
    };
    if (allowedModels.length > 0) {
      const hasScopedEntries = allowedModels.some((value) => value.includes('::'));
      if (hasScopedEntries) {
        return new Set(
          models
            .filter((model) =>
              allowedModels.some((allowed) => scopedAllowedMatchesModel(allowed, model)),
            )
            .map((model) => toScopedKey(model)),
        );
      }
      const legacyIds = new Set(
        allowedModels.map((value) => value.trim().toLowerCase()).filter(Boolean),
      );
      return new Set(
        models
          .filter((model) =>
            [...modelIdVariants(model.id)].some((variant) => legacyIds.has(variant)),
          )
          .map((model) => toScopedKey(model)),
      );
    }
    return new Set(models.map((m) => toScopedKey(m)));
  };

  // Open model filter modal and load all available models
  const openModelFilterModal = useCallback(async () => {
    setModelsLoading(true);
    setShowModelFilterModal(true);

    try {
      const { models, response } = await fetchModelsForModal();
      setAllAvailableModels(models);
      const allowedModels = response.allowed_models || [];
      setSelectedModels(initSelectedFromAllowed(models, allowedModels));
    } catch (err) {
      console.error('Failed to load models:', err);
    } finally {
      setModelsLoading(false);
    }
  }, [fetchModelsForModal]);

  const toggleModel = (model: AvailableModel) => {
    setSelectedModels((prev) => toggleScopedModelSelection(prev, model));
  };

  const selectAllModels = () => {
    setSelectedModels(new Set(allAvailableModels.map((m) => `${m.provider}::${m.id}`)));
  };

  const deselectAllModels = () => {
    setSelectedModels(new Set());
  };

  const saveModelFilter = async () => {
    // If all models are selected, save empty array (means all allowed)
    const allSelected = selectedModels.size === allAvailableModels.length;
    const allowedModels = allSelected ? [] : Array.from(selectedModels);

    try {
      await api.updateSettings({ allowed_chat_models: allowedModels });
      setFormData((previous) => ({ ...previous, allowed_chat_models: allowedModels }));
      setShowModelFilterModal(false);
      toast.success('Model filter saved');
      refreshModels();
      await refreshDefaultChatModelPreview();
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to save model filter');
    }
  };

  const openOpenapiModelModal = useCallback(async () => {
    setOpenapiModelsLoading(true);
    setShowOpenapiModelModal(true);

    try {
      const { models, response } = await fetchModelsForModal();
      setOpenapiAvailableModels(models);
      const allowedOpenapiModels = response.allowed_openapi_models || [];
      setSelectedOpenapiModels(initSelectedFromAllowed(models, allowedOpenapiModels));
    } catch (err) {
      console.error('Failed to load models:', err);
    } finally {
      setOpenapiModelsLoading(false);
    }
  }, [fetchModelsForModal]);

  const toggleOpenapiModel = (model: AvailableModel) => {
    setSelectedOpenapiModels((prev) => toggleScopedModelSelection(prev, model));
  };

  const selectAllOpenapiModels = () => {
    setSelectedOpenapiModels(new Set(openapiAvailableModels.map((m) => `${m.provider}::${m.id}`)));
  };

  const deselectAllOpenapiModels = () => {
    setSelectedOpenapiModels(new Set());
  };

  const saveOpenapiModelFilter = async () => {
    const allSelected = selectedOpenapiModels.size === openapiAvailableModels.length;
    const allowedModels = allSelected ? [] : Array.from(selectedOpenapiModels);

    try {
      await api.updateSettings({ allowed_openapi_models: allowedModels });
      setShowOpenapiModelModal(false);
      toast.success('OpenAPI model filter saved');
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to save OpenAPI model filter');
    }
  };

  const refreshDefaultChatModelPreview = useCallback(async () => {
    setChatModelsLoading(true);
    try {
      const [availableResponse, allResponse] = await Promise.all([
        api.getAvailableModels(),
        api.getAllModels(),
      ]);
      setFilteredChatModels(allResponse.models || []);
      setAutomaticDefaultChatModel(availableResponse.automatic_default_model || null);
    } catch {
      setFilteredChatModels([]);
      setAutomaticDefaultChatModel(null);
    } finally {
      setChatModelsLoading(false);
    }
  }, []);

  const loadSettings = useCallback(async () => {
    try {
      setLoading(true);
      const [{ settings: rawSettings }, previewSettings, providerConfig, groups] =
        await Promise.all([
          api.getSettings(),
          api.getUserSpacePreviewSettings(),
          api.getAuthProviderConfig(),
          api.listAuthGroups(),
        ]);
      const data = {
        ...sanitizeOllamaDefaults(rawSettings),
        tool_skills_enabled: rawSettings.tool_skills_enabled === true,
      };
      setSettings(data);
      setUserspaceExecTimeoutDefaultDraft(
        toUserspaceExecTimeoutDraft(
          data.userspace_exec_timeout_default_seconds,
          USERSPACE_EXEC_TIMEOUT_DEFAULT_SECONDS,
        ),
      );
      setUserspaceExecTimeoutMaxDraft(
        toUserspaceExecTimeoutDraft(
          data.userspace_exec_timeout_max_seconds,
          USERSPACE_EXEC_TIMEOUT_MAX_SECONDS,
        ),
      );
      setDefaultThemePack(resolveThemePackId(data.default_theme_pack, null));
      setUserspacePreviewSettings(previewSettings);
      setAuthProviderConfig(providerConfig);
      setAuthGroups(groups);
      const normalizedLlmProvider = normalizeLlmProvider(data.llm_provider);
      setFormData({
        // Server branding
        server_name: data.server_name,
        authenticated_webgl_background_enabled: data.authenticated_webgl_background_enabled ?? true,
        openapi_model_prefix_enabled: data.openapi_model_prefix_enabled ?? true,
        show_tool_card_footer_actions: data.show_tool_card_footer_actions ?? false,
        // Embedding settings
        ...getEmbeddingSettingsFormData(data),
        // LLM settings
        llm_provider: normalizedLlmProvider ?? undefined,
        llm_model: data.llm_model,
        llm_max_tokens: data.llm_max_tokens,
        image_payload_max_width: data.image_payload_max_width,
        image_payload_max_height: data.image_payload_max_height,
        image_payload_max_pixels: data.image_payload_max_pixels,
        image_payload_max_bytes: data.image_payload_max_bytes,
        llm_ollama_protocol: data.llm_ollama_protocol,
        llm_ollama_host: data.llm_ollama_host,
        llm_ollama_port: data.llm_ollama_port,
        llm_ollama_base_url: data.llm_ollama_base_url,
        llm_llama_cpp_protocol: data.llm_llama_cpp_protocol,
        llm_llama_cpp_host: data.llm_llama_cpp_host,
        llm_llama_cpp_port: data.llm_llama_cpp_port,
        llm_llama_cpp_base_url: data.llm_llama_cpp_base_url,
        llm_lmstudio_protocol: data.llm_lmstudio_protocol,
        llm_lmstudio_host: data.llm_lmstudio_host,
        llm_lmstudio_port: data.llm_lmstudio_port,
        llm_lmstudio_base_url: data.llm_lmstudio_base_url,
        llm_omlx_protocol: data.llm_omlx_protocol,
        llm_omlx_host: data.llm_omlx_host,
        llm_omlx_port: data.llm_omlx_port,
        llm_omlx_base_url: data.llm_omlx_base_url,
        openai_api_key: data.openai_api_key,
        openai_compatible_base_url: data.openai_compatible_base_url || '',
        openai_compatible_api_key: data.openai_compatible_api_key || '',
        openai_compatible_provider_name: data.openai_compatible_provider_name || '',
        openai_compatible_catalog_provider: data.openai_compatible_catalog_provider || '',
        openai_compatible_model_limits: data.openai_compatible_model_limits || {},
        anthropic_api_key: data.anthropic_api_key,
        openrouter_api_key: data.openrouter_api_key,
        github_models_api_token: data.github_models_api_token,
        github_copilot_base_url: data.github_copilot_base_url,
        github_copilot_enterprise_url: data.github_copilot_enterprise_url,
        openai_codex_base_url: data.openai_codex_base_url,
        default_chat_model: data.default_chat_model ?? null,
        allowed_chat_models: data.allowed_chat_models ?? [],
        chat_enabled: data.chat_enabled !== false,
        userspace_generation_enabled: data.userspace_generation_enabled !== false,
        userspace_build_model: data.userspace_build_model ?? null,
        openrouter_credit_monitor_enabled: data.openrouter_credit_monitor_enabled ?? false,
        openrouter_low_credit_threshold_usd: data.openrouter_low_credit_threshold_usd ?? 5,
        openrouter_management_api_key: undefined,
        max_iterations: data.max_iterations,
        chat_compaction_threshold_percent: data.chat_compaction_threshold_percent,
        chat_auto_compaction_threshold_percent: data.chat_auto_compaction_threshold_percent,
        // Token optimization settings
        tool_skills_enabled: data.tool_skills_enabled === true,
        max_tool_output_chars: data.max_tool_output_chars,
        scratchpad_window_size: data.scratchpad_window_size,
        userspace_exec_timeout_default_seconds: data.userspace_exec_timeout_default_seconds,
        userspace_exec_timeout_max_seconds: data.userspace_exec_timeout_max_seconds,
        // Search settings
        search_results_k: data.search_results_k,
        aggregate_search: data.aggregate_search,
        faiss_search_concurrency_mode: data.faiss_search_concurrency_mode,
        // Advanced search settings
        search_use_mmr: data.search_use_mmr,
        search_mmr_lambda: data.search_mmr_lambda,
        context_token_budget: data.context_token_budget,
        chat_attachment_token_budget: data.chat_attachment_token_budget,
        chunking_use_tokens: data.chunking_use_tokens,
        ivfflat_lists: data.ivfflat_lists,
        // API Tool Output settings
        tool_output_mode: data.tool_output_mode,
        // MCP settings
        mcp_enabled: data.mcp_enabled,
        mcp_default_route_auth: data.mcp_default_route_auth,
        mcp_default_route_auth_method: data.mcp_default_route_auth_method,
        mcp_default_route_allowed_group: data.mcp_default_route_allowed_group,
        mcp_default_route_client_id: data.mcp_default_route_client_id ?? '',
        mcp_default_route_password: undefined,
        // OCR settings
        default_ocr_mode: data.default_ocr_mode,
        default_ocr_provider: data.default_ocr_provider,
        default_ocr_vision_model: data.default_ocr_vision_model,
        ocr_concurrency_limit: data.ocr_concurrency_limit,
        userspace_preview_sandbox_flags: data.userspace_preview_sandbox_flags,
        userspace_duplicate_copy_files_default: data.userspace_duplicate_copy_files_default,
        userspace_duplicate_copy_metadata_default: data.userspace_duplicate_copy_metadata_default,
        userspace_duplicate_copy_chats_default: data.userspace_duplicate_copy_chats_default,
        userspace_duplicate_copy_mounts_default: data.userspace_duplicate_copy_mounts_default,
        userspace_mount_sync_interval_seconds: data.userspace_mount_sync_interval_seconds,
        userspace_mount_sync_start_minute: data.userspace_mount_sync_start_minute,
        userspace_mount_sync_timezone: data.userspace_mount_sync_timezone,
        userspace_sqlite_import_max_bytes: data.userspace_sqlite_import_max_bytes,
        userspace_primitive_upload_max_bytes: data.userspace_primitive_upload_max_bytes,
        userspace_primitive_archive_max_entries: data.userspace_primitive_archive_max_entries,
        userspace_code_index_debounce_seconds: data.userspace_code_index_debounce_seconds,
        userspace_code_index_reconcile_interval_seconds:
          data.userspace_code_index_reconcile_interval_seconds,
        userspace_code_index_max_attempts: data.userspace_code_index_max_attempts,
        userspace_code_index_max_concurrency: data.userspace_code_index_max_concurrency,
        archive_max_total_size_bytes: data.archive_max_total_size_bytes,
        archive_max_file_count: data.archive_max_file_count,

        // OpenAPI model settings
        openapi_sync_chat_models: data.openapi_sync_chat_models,
        available_models_cache_enabled: data.available_models_cache_enabled,
      });
      // Reset Ollama connection state (for embeddings)
      resetEmbeddingOllamaState();
      resetLlmOllamaState();
      resetLlmModelsState();
      setOpenAiCompatibleLoadedKey(data.openai_compatible_api_key || '');
      clearCopilotPollTimer();
      clearOpenAiCodexPollTimer();
      setCopilotConnecting(false);
      setCopilotRequestId(null);
      setCopilotDeviceCode('');
      setCopilotVerificationUri('');
      setOpenAiCodexConnecting(false);
      setOpenAiCodexRequestId(null);
      setOpenAiCodexDeviceCode('');
      setOpenAiCodexVerificationUri('');
      toast.clear();
      setCopilotAuthMode(data.github_models_api_token ? 'pat' : 'oauth');

      // Form is ready — show the page immediately; remaining fetches are lazy.
      setLoading(false);

      // --- Lazy background fetches (non-blocking) ---

      // Copilot auth status + model list
      refreshCopilotStatus({ quiet: true })
        .then((copilotStatus) => {
          if (normalizedLlmProvider === 'github_copilot') {
            if (data.github_models_api_token || copilotStatus?.connected) {
              fetchLlmModels('github_copilot', undefined, {
                authMode: data.github_models_api_token ? 'pat' : 'oauth',
                ...COPILOT_MODEL_FETCH_OPTIONS,
              });
            }
          }
        })
        .catch(() => {
          /* copilot status is best-effort */
        });

      refreshOpenAiCodexStatus({ quiet: true })
        .then((codexStatus) => {
          if (normalizedLlmProvider === 'openai_codex' && codexStatus?.connected) {
            fetchLlmModels('openai_codex');
          }
        })
        .catch(() => {
          /* OpenAI Codex status is best-effort */
        });

      // Auto-test Ollama if using ollama embedding provider
      if (data.embedding_provider === 'ollama' && !hasAutoTestedOllama.current) {
        hasAutoTestedOllama.current = true;
        if (data.ollama_host?.trim()) {
          testOllamaConnection(
            data.ollama_protocol || DEFAULT_OLLAMA_PROTOCOL,
            data.ollama_host,
            data.ollama_port || DEFAULT_OLLAMA_PORT,
          );
        }
      }

      // Auto-test LLM Ollama if using ollama LLM provider
      if (data.llm_provider === 'ollama' && !hasAutoTestedLlmOllama.current) {
        hasAutoTestedLlmOllama.current = true;
        if (data.llm_ollama_host?.trim()) {
          testLlmOllamaConnection(
            data.llm_ollama_protocol || DEFAULT_OLLAMA_PROTOCOL,
            data.llm_ollama_host,
            data.llm_ollama_port || DEFAULT_OLLAMA_PORT,
          );
        }
      }

      // Chat model preview (available-models)
      refreshDefaultChatModelPreview();

      // MCP routes (for summary display)
      api
        .listMcpRoutes()
        .then((routesRes) => setMcpRoutes(routesRes.routes))
        .catch(() => setMcpRoutes([]));

      // Cloud Drive OAuth provider setup state
      setCloudOAuthProvidersLoaded(false);
      api
        .listCloudOAuthProviders()
        .then((providerStatuses) => setCloudOAuthProviderStatuses(providerStatuses))
        .catch(() => setCloudOAuthProviderStatuses([]))
        .finally(() => setCloudOAuthProvidersLoaded(true));

      // LDAP configuration
      api
        .getLdapConfig()
        .then((ldapData) => {
          setLdapConfig(ldapData);

          const { protocol, host, port } = parseLdapServerUrl(ldapData.server_url);

          setLdapFormData({
            ldap_protocol: protocol,
            ldap_host: host,
            ldap_port: port,
            allow_self_signed: ldapData.allow_self_signed || false,
            bind_dn: ldapData.bind_dn || '',
            bind_password: '', // Never returned from server
            user_search_base: ldapData.user_search_base || '',
            user_search_filter: ldapData.user_search_filter || '(uid={username})',
            admin_group_dns: ldapData.admin_group_dns || [],
            user_group_dns: ldapData.user_group_dns || [],
          });

          // Auto-discover LDAP structure in background
          if (ldapData.server_url && ldapData.bind_dn) {
            api
              .discoverLdapWithStoredCredentials()
              .then((discovery) => {
                if (discovery.success) {
                  setLdapDiscoveredOus(discovery.user_ous);
                  setLdapDiscoveredGroups(discovery.groups);
                  setLdapTestResult({
                    success: true,
                    message: `Connected. Found ${discovery.user_ous.length} OUs and ${discovery.groups.length} groups.`,
                  });
                }
              })
              .catch(() => {
                // Silent fail - user can still test connection manually
              });
          }
        })
        .catch(() => {
          // LDAP config may not exist yet, that's OK
          setLdapConfig(null);
        });
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to load settings');
      setLoading(false);
    }
  }, [
    clearCopilotPollTimer,
    clearOpenAiCodexPollTimer,
    fetchLlmModels,
    refreshDefaultChatModelPreview,
    refreshCopilotStatus,
    refreshOpenAiCodexStatus,
    resetEmbeddingOllamaState,
    resetLlmModelsState,
    resetLlmOllamaState,
    testLlmOllamaConnection,
    testOllamaConnection,
    toast,
  ]);

  useEffect(() => {
    loadSettings();
  }, [loadSettings]);

  useEffect(() => {
    const normalizedProvider = normalizeLlmProvider(formData.llm_provider);
    if (normalizedProvider !== 'github_copilot') {
      return;
    }

    const copilotPatToken = (
      formData.github_models_api_token ||
      settings?.github_models_api_token ||
      ''
    ).trim();
    const hasCopilotAuth =
      copilotAuthMode === 'pat'
        ? Boolean(copilotPatToken)
        : Boolean(copilotAuthStatus?.connected || settings?.has_github_copilot_auth);
    if (!hasCopilotAuth) {
      return;
    }

    void fetchCopilotModels();

    if (showModelFilterModal) {
      void openModelFilterModal();
    }
  }, [
    copilotAuthMode,
    copilotAuthStatus?.connected,
    fetchCopilotModels,
    formData.github_models_api_token,
    formData.llm_provider,
    openModelFilterModal,
    settings?.github_models_api_token,
    settings?.has_github_copilot_auth,
    showModelFilterModal,
  ]);

  useEffect(() => {
    const normalizedProvider = normalizeLlmProvider(formData.llm_provider);
    if (normalizedProvider !== 'openai_codex') {
      return;
    }

    if (!openAiCodexAuthStatus?.connected && !settings?.has_openai_codex_auth) {
      return;
    }

    void fetchOpenAiCodexModels();

    if (showModelFilterModal) {
      void openModelFilterModal();
    }
  }, [
    fetchOpenAiCodexModels,
    formData.llm_provider,
    openAiCodexAuthStatus?.connected,
    openModelFilterModal,
    settings?.has_openai_codex_auth,
    showModelFilterModal,
  ]);

  useEffect(() => {
    return () => {
      clearCopilotPollTimer();
      clearOpenAiCodexPollTimer();
    };
  }, [clearCopilotPollTimer, clearOpenAiCodexPollTimer]);

  const handleTestOllamaConnection = async () => {
    await testOllamaConnection(
      formData.ollama_protocol || 'http',
      formData.ollama_host || 'localhost',
      formData.ollama_port || DEFAULT_OLLAMA_PORT,
    );
  };

  // Helper to build server URL from components
  const buildServerUrl = () => {
    const { ldap_protocol, ldap_host, ldap_port } = ldapFormData;
    if (!ldap_host) return '';
    return `${ldap_protocol}://${ldap_host}:${ldap_port}`;
  };

  // LDAP connection test and discovery
  const handleTestLdapConnection = async () => {
    const serverUrl = buildServerUrl();
    const normalizedBindDn = ldapFormData.bind_dn.trim();
    const typedBindPassword = ldapFormData.bind_password;
    const canReuseStoredCredentials = Boolean(
      !typedBindPassword &&
      ldapConfig?.server_url &&
      ldapConfig?.bind_dn &&
      ldapConfig.server_url === serverUrl &&
      ldapConfig.bind_dn.trim().toLowerCase() === normalizedBindDn.toLowerCase(),
    );

    if (!serverUrl || !normalizedBindDn) {
      setLdapTestResult({ success: false, message: 'Server and Bind DN are required' });
      return;
    }

    if (!typedBindPassword && !canReuseStoredCredentials) {
      setLdapTestResult({
        success: false,
        message: 'Bind Password is required unless testing with unchanged saved LDAP credentials.',
      });
      return;
    }

    setLdapTesting(true);
    setLdapTestResult(null);

    try {
      const response = canReuseStoredCredentials
        ? await api.discoverLdapWithStoredCredentials()
        : await api.discoverLdap({
            server_url: serverUrl,
            bind_dn: normalizedBindDn,
            bind_password: typedBindPassword,
            allow_self_signed: ldapFormData.allow_self_signed,
          });

      setLdapDiscoveredOus(response.user_ous);
      setLdapDiscoveredGroups(response.groups);
      setLdapTestResult({
        success: true,
        message: `Connected. Found ${response.user_ous.length} OUs and ${response.groups.length} groups.`,
      });
    } catch (err) {
      setLdapTestResult({
        success: false,
        message: err instanceof Error ? err.message : 'Connection failed',
      });
      setLdapDiscoveredOus([]);
      setLdapDiscoveredGroups([]);
    } finally {
      setLdapTesting(false);
    }
  };

  const saveLdapConfig = async () => {
    const serverUrl = buildServerUrl();
    const updated = await api.updateLdapConfig({
      server_url: serverUrl || undefined,
      allow_self_signed: ldapFormData.allow_self_signed,
      bind_dn: ldapFormData.bind_dn || undefined,
      bind_password: ldapFormData.bind_password || undefined,
      user_search_base: ldapFormData.user_search_base || undefined,
      user_search_filter: ldapFormData.user_search_filter || undefined,
      admin_group_dns: ldapFormData.admin_group_dns,
      user_group_dns: ldapFormData.user_group_dns,
    });
    setLdapConfig(updated);
    setAuthGroups(await api.listAuthGroups());
  };

  const refreshAuthGroups = useCallback(async () => {
    try {
      setAuthGroups(await api.listAuthGroups());
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to load Group Memberships');
    }
  }, [toast]);

  const openManageAuthGroupsModal = useCallback(() => {
    setShowManageAuthGroupsModal(true);
    void refreshAuthGroups();
  }, [refreshAuthGroups]);

  const closeManageAuthGroupsModal = useCallback(() => {
    setShowManageAuthGroupsModal(false);
  }, []);

  const handleSaveAuthProviderConfig = async () => {
    if (!authTimeoutsValid) {
      toast.error('Correct the authentication lifetime values before saving.');
      return;
    }
    setAuthProviderConfigSaving(true);
    try {
      await saveLdapConfig();

      if (authProviderConfig) {
        const {
          effective_web_session_hours: _effectiveWebSessionHours,
          ...authProviderConfigUpdate
        } = authProviderConfig;
        const updated = await api.updateAuthProviderConfig(authProviderConfigUpdate);
        setAuthProviderConfig(updated);
      }

      toast.success('Authentication settings saved');
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to save authentication settings');
    } finally {
      setAuthProviderConfigSaving(false);
    }
  };

  const handleSelectLdapUserSuggestion = useCallback((profile: LdapUserProfile) => {
    setLdapUserPreview(profile);
    setLdapUserSearchName(profile.username || profile.email || '');
    setShowLdapUserSearchResults(false);
    setSuppressLdapUserSearchDropdown(true);
  }, []);

  const ldapUserSearchEnabled = Boolean(
    ldapFormData.ldap_host.trim() || ldapConfig?.server_url?.trim(),
  );

  useEffect(() => {
    const query = ldapUserSearchName.trim();
    if (suppressLdapUserSearchDropdown) {
      setShowLdapUserSearchResults(false);
      setLdapUserSearching(false);
      return;
    }

    if (!ldapUserSearchEnabled || query.length < 2) {
      setLdapUserSearchResults([]);
      setShowLdapUserSearchResults(false);
      setLdapUserSearching(false);
      return;
    }

    const requestSeq = ldapUserSearchRequestSeqRef.current + 1;
    ldapUserSearchRequestSeqRef.current = requestSeq;
    setLdapUserSearching(true);

    const timer = window.setTimeout(async () => {
      try {
        const response = await api.searchLdapUsers({ query, limit: 8 });
        if (ldapUserSearchRequestSeqRef.current !== requestSeq) {
          return;
        }
        setLdapUserSearchResults(response.users || []);
        setShowLdapUserSearchResults(true);
      } catch {
        if (ldapUserSearchRequestSeqRef.current !== requestSeq) {
          return;
        }
        setLdapUserSearchResults([]);
        setShowLdapUserSearchResults(true);
      } finally {
        if (ldapUserSearchRequestSeqRef.current === requestSeq) {
          setLdapUserSearching(false);
        }
      }
    }, 250);

    return () => {
      window.clearTimeout(timer);
    };
  }, [ldapUserSearchEnabled, ldapUserSearchName, suppressLdapUserSearchDropdown]);

  useEffect(() => {
    if (!showLdapUserSearchResults) {
      return;
    }

    const handleClickOutside = (event: MouseEvent) => {
      const target = event.target as Node | null;
      if (!target) {
        return;
      }
      if (!ldapUserSearchContainerRef.current?.contains(target)) {
        setShowLdapUserSearchResults(false);
      }
    };

    window.addEventListener('mousedown', handleClickOutside);
    return () => {
      window.removeEventListener('mousedown', handleClickOutside);
    };
  }, [showLdapUserSearchResults]);

  const handleImportLdapUser = async () => {
    setLdapUserImporting(true);
    try {
      const targetUsername = (ldapUserPreview?.username || ldapUserSearchName || '').trim();
      if (!targetUsername) {
        toast.error('Select an LDAP user first');
        return;
      }
      await api.importLdapUser({ username: targetUsername });
      toast.success('LDAP user imported into local cache');
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to import LDAP user');
    } finally {
      setLdapUserImporting(false);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
  };

  // Save Server Branding
  const [brandingSaving, setBrandingSaving] = useState(false);
  const handleSaveBranding = async () => {
    setBrandingSaving(true);

    try {
      const normalizedServerName = (formData.server_name || '').trim();
      if (!normalizedServerName) {
        toast.error('Server name cannot be empty');
        return;
      }

      const dataToSave = {
        default_theme_pack: defaultThemePack,
        server_name: normalizedServerName,
        authenticated_webgl_background_enabled:
          formData.authenticated_webgl_background_enabled ??
          settings?.authenticated_webgl_background_enabled ??
          true,
        openapi_model_prefix_enabled:
          formData.openapi_model_prefix_enabled ?? settings?.openapi_model_prefix_enabled ?? true,
        show_tool_card_footer_actions:
          formData.show_tool_card_footer_actions ??
          settings?.show_tool_card_footer_actions ??
          false,
      };
      const updated = await api.updateSettings(dataToSave);
      setSettings(updated);
      setDefaultThemePack(resolveThemePackId(updated.default_theme_pack, null));
      setFormData((prev) => ({
        ...prev,
        server_name: normalizedServerName,
        authenticated_webgl_background_enabled:
          updated.authenticated_webgl_background_enabled ?? true,
        openapi_model_prefix_enabled: updated.openapi_model_prefix_enabled ?? true,
        show_tool_card_footer_actions: updated.show_tool_card_footer_actions ?? false,
      }));
      // Show restart guidance in the dismissable security banner.
      sessionStorage.setItem('ragtime_branding_restart_notice', 'true');
      const dismissedNoticesKey = 'ragtime_security_banner_dismissed_notices';
      const legacyDismissKey = 'ragtime_security_banner_dismissed';
      const brandingNoticeId = 'branding-restart';
      const existingDismissedNoticesRaw = sessionStorage.getItem(dismissedNoticesKey);
      if (existingDismissedNoticesRaw) {
        try {
          const existingDismissedNotices = JSON.parse(existingDismissedNoticesRaw);
          if (Array.isArray(existingDismissedNotices)) {
            const nextDismissedNotices = existingDismissedNotices.filter(
              (n) => n !== brandingNoticeId,
            );
            sessionStorage.setItem(dismissedNoticesKey, JSON.stringify(nextDismissedNotices));
          }
        } catch {
          // Ignore invalid session storage payload.
        }
      }
      sessionStorage.removeItem(legacyDismissKey);
      window.dispatchEvent(new CustomEvent('ragtime:branding-notice-updated'));
      // Notify parent component of name change
      if (onServerNameChange && updated.server_name) {
        onServerNameChange(updated.server_name);
      }
      onAuthenticatedWebglBackgroundChange?.(
        updated.authenticated_webgl_background_enabled ?? true,
      );
      await onSettingsSaved?.();
      toast.success('Appearance settings saved');
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to save appearance settings');
    } finally {
      setBrandingSaving(false);
    }
  };

  // Save Embedding Configuration
  const handleSaveEmbedding = async () => {
    if (
      formData.default_ocr_mode === 'vision' &&
      (!formData.default_ocr_provider || !formData.default_ocr_vision_model?.trim())
    ) {
      toast.error('Choose a vision OCR provider and model before saving vision OCR.');
      return;
    }
    setEmbeddingSaving(true);

    try {
      const dataToSave: UpdateSettingsRequest = {
        embedding_provider: formData.embedding_provider,
        embedding_model: formData.embedding_model,
        embedding_dimensions: formData.embedding_dimensions ?? null,
        ollama_protocol: formData.ollama_protocol,
        ollama_host: formData.ollama_host,
        ollama_port: formData.ollama_port,
        ollama_base_url: buildOllamaBaseUrl(
          formData.ollama_protocol,
          formData.ollama_host,
          formData.ollama_port,
        ),
        llama_cpp_protocol: formData.llama_cpp_protocol,
        llama_cpp_host: formData.llama_cpp_host,
        llama_cpp_port: formData.llama_cpp_port,
        llama_cpp_base_url: buildLocalBaseUrl(
          formData.llama_cpp_protocol,
          formData.llama_cpp_host,
          formData.llama_cpp_port,
          PROVIDER_CONNECTIONS.llamaCppEmbedding,
        ),
        lmstudio_protocol: formData.lmstudio_protocol,
        lmstudio_host: formData.lmstudio_host,
        lmstudio_port: formData.lmstudio_port,
        lmstudio_base_url: buildLocalBaseUrl(
          formData.lmstudio_protocol,
          formData.lmstudio_host,
          formData.lmstudio_port,
          PROVIDER_CONNECTIONS.lmstudioEmbedding,
        ),
        lmstudio_api_key: formData.lmstudio_api_key,
        openrouter_api_key: formData.openrouter_api_key,
        omlx_protocol: formData.omlx_protocol,
        omlx_host: formData.omlx_host,
        omlx_port: formData.omlx_port,
        omlx_base_url: buildLocalBaseUrl(
          formData.omlx_protocol,
          formData.omlx_host,
          formData.omlx_port,
          PROVIDER_CONNECTIONS.omlxEmbedding,
        ),
        omlx_api_key: formData.omlx_api_key,
        ollama_embedding_timeout_seconds: formData.ollama_embedding_timeout_seconds,
        sequential_index_loading: formData.sequential_index_loading,
        chunking_max_workers: formData.chunking_max_workers,
        chunking_max_batch_size: formData.chunking_max_batch_size,
        indexing_memory_budget_mb: formData.indexing_memory_budget_mb,
        default_ocr_mode: formData.default_ocr_mode,
        default_ocr_provider: formData.default_ocr_provider,
        default_ocr_vision_model: formData.default_ocr_vision_model,
        ocr_concurrency_limit: formData.ocr_concurrency_limit,
      };
      if (formData.embedding_provider === 'openai_compatible') {
        dataToSave.openai_compatible_base_url = formData.openai_compatible_base_url;
        dataToSave.openai_compatible_api_key = formData.openai_compatible_api_key;
        dataToSave.openai_compatible_provider_name =
          formData.openai_compatible_provider_name?.trim() || '';
      }
      const updated = await api.updateSettings(dataToSave);
      setSettings(updated);
      setFormData((prev) => ({
        ...prev,
        ...getEmbeddingSettingsFormData(updated),
        openai_compatible_base_url: updated.openai_compatible_base_url || '',
        openai_compatible_api_key: updated.openai_compatible_api_key || '',
        openai_compatible_provider_name: updated.openai_compatible_provider_name || '',
      }));
      if (formData.embedding_provider === 'openai_compatible') {
        setOpenAiCompatibleLoadedKey(updated.openai_compatible_api_key || '');
        refreshModels();
        await refreshDefaultChatModelPreview();
      }
      await onSettingsSaved?.();
      toast.success('Embedding configuration saved');
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to save embedding settings');
    } finally {
      setEmbeddingSaving(false);
    }
  };

  // Save LLM Configuration
  const handleSaveLlm = async (enableSelectedCompatibleModel = false) => {
    setLlmSaving(true);

    try {
      const normalizedProvider = normalizeLlmProvider(formData.llm_provider);
      const dataToSave: Record<string, unknown> = {
        llm_provider: normalizedProvider,
        llm_model: formData.llm_model,
        llm_max_tokens: formData.llm_max_tokens,
        image_payload_max_width: formData.image_payload_max_width,
        image_payload_max_height: formData.image_payload_max_height,
        image_payload_max_pixels: formData.image_payload_max_pixels,
        image_payload_max_bytes: formData.image_payload_max_bytes,
        openai_api_key: formData.openai_api_key,
        anthropic_api_key: formData.anthropic_api_key,
        openrouter_api_key: formData.openrouter_api_key,
        github_models_api_token: formData.github_models_api_token,
        github_copilot_base_url: formData.github_copilot_base_url,
        github_copilot_enterprise_url: formData.github_copilot_enterprise_url,
        openai_codex_base_url: formData.openai_codex_base_url,
        openrouter_credit_monitor_enabled: formData.openrouter_credit_monitor_enabled,
        openrouter_low_credit_threshold_usd: formData.openrouter_low_credit_threshold_usd,
        // OpenAPI model settings
        openapi_sync_chat_models: formData.openapi_sync_chat_models,
        available_models_cache_enabled: formData.available_models_cache_enabled,
        // Token optimization settings
        context_token_budget: formData.context_token_budget,
        chat_attachment_token_budget: formData.chat_attachment_token_budget,
        // API output settings
        tool_output_mode: formData.tool_output_mode,
      };
      dataToSave.default_chat_model = formData.default_chat_model;
      const selectedCompatibleModel = formData.llm_model?.trim();
      const existingAllowedModels =
        formData.allowed_chat_models ?? settings?.allowed_chat_models ?? [];
      dataToSave.allowed_chat_models =
        enableSelectedCompatibleModel &&
        normalizedProvider === 'openai_compatible' &&
        selectedCompatibleModel &&
        existingAllowedModels.length
          ? Array.from(
              new Set([
                ...existingAllowedModels,
                toProviderScopedModelKey('openai_compatible', selectedCompatibleModel),
              ]),
            )
          : existingAllowedModels;
      dataToSave.chat_compaction_threshold_percent = formData.chat_compaction_threshold_percent;
      dataToSave.chat_auto_compaction_threshold_percent =
        formData.chat_auto_compaction_threshold_percent;
      if (isAdmin) {
        dataToSave.chat_enabled = formData.chat_enabled !== false;
      }
      if (formData.openrouter_management_api_key !== undefined) {
        dataToSave.openrouter_management_api_key = formData.openrouter_management_api_key;
      }

      if (normalizedProvider === 'github_copilot') {
        if (copilotAuthMode === 'pat') {
          dataToSave.github_copilot_access_token = '';
          dataToSave.github_copilot_refresh_token = '';
          dataToSave.github_copilot_token_expires_at = null;
        } else {
          dataToSave.github_models_api_token = '';
        }
      }
      // Include LLM Ollama connection fields when using Ollama provider
      if (normalizedProvider === 'ollama') {
        dataToSave.llm_ollama_protocol = formData.llm_ollama_protocol;
        dataToSave.llm_ollama_host = formData.llm_ollama_host;
        dataToSave.llm_ollama_port = formData.llm_ollama_port;
        dataToSave.llm_ollama_base_url = buildOllamaBaseUrl(
          formData.llm_ollama_protocol,
          formData.llm_ollama_host,
          formData.llm_ollama_port,
        );
      }
      if (normalizedProvider === 'llama_cpp') {
        dataToSave.llm_llama_cpp_protocol = formData.llm_llama_cpp_protocol;
        dataToSave.llm_llama_cpp_host = formData.llm_llama_cpp_host;
        dataToSave.llm_llama_cpp_port = formData.llm_llama_cpp_port;
        dataToSave.llm_llama_cpp_base_url = buildLocalBaseUrl(
          formData.llm_llama_cpp_protocol,
          formData.llm_llama_cpp_host,
          formData.llm_llama_cpp_port,
          PROVIDER_CONNECTIONS.llamaCppLlm,
        );
      }
      if (normalizedProvider === 'lmstudio') {
        dataToSave.llm_lmstudio_protocol = formData.llm_lmstudio_protocol;
        dataToSave.llm_lmstudio_host = formData.llm_lmstudio_host;
        dataToSave.llm_lmstudio_port = formData.llm_lmstudio_port;
        dataToSave.llm_lmstudio_base_url = buildLocalBaseUrl(
          formData.llm_lmstudio_protocol,
          formData.llm_lmstudio_host,
          formData.llm_lmstudio_port,
          PROVIDER_CONNECTIONS.lmstudioLlm,
        );
        dataToSave.lmstudio_api_key = formData.lmstudio_api_key;
      }
      if (normalizedProvider === 'omlx') {
        dataToSave.llm_omlx_protocol = formData.llm_omlx_protocol;
        dataToSave.llm_omlx_host = formData.llm_omlx_host;
        dataToSave.llm_omlx_port = formData.llm_omlx_port;
        dataToSave.llm_omlx_base_url = buildLocalBaseUrl(
          formData.llm_omlx_protocol,
          formData.llm_omlx_host,
          formData.llm_omlx_port,
          PROVIDER_CONNECTIONS.omlxLlm,
        );
        dataToSave.omlx_api_key = formData.omlx_api_key;
      }
      if (normalizedProvider === 'openai_compatible') {
        dataToSave.openai_compatible_base_url = formData.openai_compatible_base_url;
        dataToSave.openai_compatible_api_key = formData.openai_compatible_api_key;
        dataToSave.openai_compatible_provider_name =
          formData.openai_compatible_provider_name?.trim() || '';
        dataToSave.openai_compatible_catalog_provider =
          formData.openai_compatible_catalog_provider || '';
        dataToSave.openai_compatible_model_limits = formData.openai_compatible_model_limits || {};
      }
      const updated = await api.updateSettings(dataToSave);
      setSettings(updated);
      setFormData((previous) => ({
        ...previous,
        chat_enabled: updated.chat_enabled !== false,
        default_chat_model: updated.default_chat_model ?? null,
        allowed_chat_models: updated.allowed_chat_models,
        chat_compaction_threshold_percent: updated.chat_compaction_threshold_percent,
        chat_auto_compaction_threshold_percent: updated.chat_auto_compaction_threshold_percent,
        openapi_sync_chat_models: updated.openapi_sync_chat_models,
        available_models_cache_enabled: updated.available_models_cache_enabled,
        openrouter_credit_monitor_enabled: updated.openrouter_credit_monitor_enabled,
        openrouter_low_credit_threshold_usd: updated.openrouter_low_credit_threshold_usd,
        openai_compatible_base_url: updated.openai_compatible_base_url || '',
        openai_compatible_api_key: updated.openai_compatible_api_key || '',
        openai_compatible_provider_name: updated.openai_compatible_provider_name || '',
        openai_compatible_catalog_provider: updated.openai_compatible_catalog_provider || '',
        openai_compatible_model_limits: updated.openai_compatible_model_limits || {},
      }));
      setOpenAiCompatibleLoadedKey(updated.openai_compatible_api_key || '');
      onChatCompactionThresholdChange?.(updated.chat_compaction_threshold_percent ?? 80);
      onChatAutoCompactionThresholdChange?.(updated.chat_auto_compaction_threshold_percent ?? 99);
      await onSettingsSaved?.();
      toast.success('Chat settings saved');
      refreshModels();
      await refreshDefaultChatModelPreview();
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to save LLM settings');
    } finally {
      setLlmSaving(false);
    }
  };

  const handleSaveAgentBehavior = async () => {
    if (isAdmin && userspaceExecTimeoutError) {
      return;
    }
    setAgentBehaviorSaving(true);

    try {
      const dataToSave: UpdateSettingsRequest = {
        tool_skills_enabled: formData.tool_skills_enabled === true,
        max_iterations: formData.max_iterations,
        max_tool_output_chars: formData.max_tool_output_chars,
        scratchpad_window_size: formData.scratchpad_window_size,
      };
      if (isAdmin) {
        dataToSave.userspace_exec_timeout_default_seconds = parseUserspaceExecTimeoutDraft(
          userspaceExecTimeoutDefaultDraft,
        ) as number;
        dataToSave.userspace_exec_timeout_max_seconds = parseUserspaceExecTimeoutDraft(
          userspaceExecTimeoutMaxDraft,
        ) as number;
      }
      const updated = await api.updateSettings(dataToSave);
      const normalizedUpdated = {
        ...updated,
        tool_skills_enabled: updated.tool_skills_enabled === true,
      };
      setSettings(normalizedUpdated);
      setFormData((prev) => ({
        ...prev,
        tool_skills_enabled: normalizedUpdated.tool_skills_enabled,
        max_iterations: updated.max_iterations,
        max_tool_output_chars: updated.max_tool_output_chars,
        scratchpad_window_size: updated.scratchpad_window_size,
        userspace_exec_timeout_default_seconds: updated.userspace_exec_timeout_default_seconds,
        userspace_exec_timeout_max_seconds: updated.userspace_exec_timeout_max_seconds,
      }));
      setUserspaceExecTimeoutDefaultDraft(
        toUserspaceExecTimeoutDraft(
          updated.userspace_exec_timeout_default_seconds,
          USERSPACE_EXEC_TIMEOUT_DEFAULT_SECONDS,
        ),
      );
      setUserspaceExecTimeoutMaxDraft(
        toUserspaceExecTimeoutDraft(
          updated.userspace_exec_timeout_max_seconds,
          USERSPACE_EXEC_TIMEOUT_MAX_SECONDS,
        ),
      );
      await onSettingsSaved?.();
      toast.success('Agent behavior settings saved');
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to save agent behavior settings');
    } finally {
      setAgentBehaviorSaving(false);
    }
  };

  // Save Search Configuration
  const [searchSaving, setSearchSaving] = useState(false);
  const handleSaveSearch = async () => {
    setSearchSaving(true);

    try {
      const dataToSave = {
        search_results_k: formData.search_results_k,
        aggregate_search: formData.aggregate_search,
        faiss_search_concurrency_mode: formData.faiss_search_concurrency_mode,
        // Advanced settings
        search_use_mmr: formData.search_use_mmr,
        search_mmr_lambda: formData.search_mmr_lambda,
        chunking_use_tokens: formData.chunking_use_tokens,
        ivfflat_lists: formData.ivfflat_lists,
        // Archive extraction limits
        archive_max_total_size_bytes: formData.archive_max_total_size_bytes,
        archive_max_file_count: formData.archive_max_file_count,
      };
      const updated = await api.updateSettings(dataToSave);
      setSettings(updated);
      setFormData((prev) => ({
        ...prev,
        faiss_search_concurrency_mode: updated.faiss_search_concurrency_mode,
        archive_max_total_size_bytes: updated.archive_max_total_size_bytes,
        archive_max_file_count: updated.archive_max_file_count,
      }));
      await onSettingsSaved?.();
      toast.success(
        'Search configuration saved. New searches will use the updated settings.',
        5000,
      );
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to save search settings');
    } finally {
      setSearchSaving(false);
    }
  };

  // Save Security (tool config export password policy)
  const [securitySaving, setSecuritySaving] = useState(false);
  const [exportPolicyPreview, setExportPolicyPreview] = useState('');
  const handleSaveSecurity = async () => {
    setSecuritySaving(true);

    try {
      const dataToSave = {
        export_password_min_length: formData.export_password_min_length,
        export_password_require_uppercase: formData.export_password_require_uppercase,
        export_password_require_lowercase: formData.export_password_require_lowercase,
        export_password_require_number: formData.export_password_require_number,
        export_password_require_special: formData.export_password_require_special,
      };
      const updated = await api.updateSettings(dataToSave);
      setSettings(updated);
      setFormData((prev) => ({
        ...prev,
        export_password_min_length: updated.export_password_min_length,
        export_password_require_uppercase: updated.export_password_require_uppercase,
        export_password_require_lowercase: updated.export_password_require_lowercase,
        export_password_require_number: updated.export_password_require_number,
        export_password_require_special: updated.export_password_require_special,
      }));
      await onSettingsSaved?.();
      toast.success('Security settings saved');
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to save security settings');
    } finally {
      setSecuritySaving(false);
    }
  };

  // Save MCP Configuration
  const [mcpSaving, setMcpSaving] = useState(false);
  const [mcpError, setMcpError] = useState<string | null>(null);
  const [showMcpPassword, setShowMcpPassword] = useState(false);
  const handleSaveMcp = async () => {
    setMcpSaving(true);
    setMcpError(null);

    // Validate password if provided (not empty string which clears, and not undefined which skips)
    const pwd = formData.mcp_default_route_password;
    const authMethod =
      formData.mcp_default_route_auth_method ?? settings?.mcp_default_route_auth_method ?? 'oauth2';
    const authEnabled = formData.mcp_default_route_auth ?? settings?.mcp_default_route_auth;
    const clientId = (
      formData.mcp_default_route_client_id ??
      settings?.mcp_default_route_client_id ??
      ''
    ).trim();
    if (pwd !== undefined && pwd !== '' && pwd.length < 8) {
      setMcpError('MCP password must be at least 8 characters');
      setMcpSaving(false);
      return;
    }
    if (authEnabled && authMethod === 'client_credentials' && !clientId) {
      setMcpError('Client ID is required for client credentials authentication');
      setMcpSaving(false);
      return;
    }
    if (
      authEnabled &&
      authMethod === 'client_credentials' &&
      !settings?.has_mcp_default_password &&
      (!pwd || pwd === '')
    ) {
      setMcpError('Client secret is required for client credentials authentication');
      setMcpSaving(false);
      return;
    }

    try {
      const allowedGroup =
        authMethod === 'oauth2'
          ? (formData.mcp_default_route_allowed_group ??
            settings?.mcp_default_route_allowed_group ??
            null)
          : null;
      const dataToSave: UpdateSettingsRequest = {
        mcp_enabled: formData.mcp_enabled,
        mcp_default_route_auth: formData.mcp_default_route_auth,
        mcp_default_route_auth_method: formData.mcp_default_route_auth_method,
        mcp_default_route_allowed_group: allowedGroup,
      };
      if (authMethod === 'client_credentials') {
        dataToSave.mcp_default_route_client_id = clientId;
      } else if (settings?.mcp_default_route_client_id) {
        dataToSave.mcp_default_route_client_id = '';
      }
      // Include password if it was modified
      if (formData.mcp_default_route_password !== undefined) {
        dataToSave.mcp_default_route_password = formData.mcp_default_route_password;
      }
      const updated = await api.updateSettings(dataToSave);
      setSettings(updated);
      // Update formData with the returned values
      setFormData((prev) => ({
        ...prev,
        mcp_enabled: updated.mcp_enabled,
        mcp_default_route_auth: updated.mcp_default_route_auth,
        mcp_default_route_auth_method: updated.mcp_default_route_auth_method,
        mcp_default_route_allowed_group: updated.mcp_default_route_allowed_group,
        mcp_default_route_client_id: updated.mcp_default_route_client_id ?? '',
        mcp_default_route_password: undefined,
      }));
      await onSettingsSaved?.();
      toast.success('MCP configuration saved.', 5000);
    } catch (err) {
      setMcpError(err instanceof Error ? err.message : 'Failed to save MCP settings');
    } finally {
      setMcpSaving(false);
    }
  };

  // OCR Configuration
  const [userspaceSaving, setUserspaceSaving] = useState(false);
  const [showSandboxModal, setShowSandboxModal] = useState(false);
  const [showCodeIndexesModal, setShowCodeIndexesModal] = useState(false);
  const [showGlobalEnvVarsModal, setShowGlobalEnvVarsModal] = useState(false);
  const [globalEnvVars, setGlobalEnvVars] = useState<UserSpaceWorkspaceEnvVar[]>([]);
  const [globalEnvVarsLoading, setGlobalEnvVarsLoading] = useState(false);
  const [globalEnvVarsSaving, setGlobalEnvVarsSaving] = useState(false);

  const [visionModels, setVisionModels] = useState<VisionModel[]>([]);
  const [visionModelsLoading, setVisionModelsLoading] = useState(false);
  const [visionModelsError, setVisionModelsError] = useState<string | null>(null);
  const visionModelsRequestGenerationRef = useRef(0);
  const autoVisionModelsRequestKeyRef = useRef<string | null>(null);
  const [showOcrRecommendations, setShowOcrRecommendations] = useState(false);

  const selectedOcrProvider = formData.default_ocr_provider ?? null;
  const selectedOcrProviderLabel = selectedOcrProvider
    ? OCR_PROVIDER_LABELS[selectedOcrProvider] || selectedOcrProvider
    : 'No provider selected';
  useEffect(() => {
    if (selectedOcrProvider === 'claude_code') {
      void refreshClaudeCodeStatus({ quiet: true });
    } else if (selectedOcrProvider === 'openai_codex') {
      void refreshOpenAiCodexStatus({ quiet: true });
    }
  }, [selectedOcrProvider, refreshClaudeCodeStatus, refreshOpenAiCodexStatus]);
  const openLlmProviderSetup = useCallback(() => {
    updateAccordionView((current) => openSettingsAccordionNavigation(current, ['llm-providers']));
    window.requestAnimationFrame(() => {
      document
        .getElementById('setting-llm_provider')
        ?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    });
  }, [updateAccordionView]);

  const fetchVisionModels = useCallback(async () => {
    const provider = formData.default_ocr_provider;
    if (!provider) {
      setVisionModelsError('Choose a vision OCR provider before loading models.');
      setVisionModelsLoading(false);
      return;
    }
    // Model discovery always resolves the saved server-side connection. Draft credentials and
    // endpoints are not an authenticated OCR setup and must never be sent from the browser.
    const request: Parameters<typeof api.getVisionModels>[0] = { provider };
    const requestGeneration = visionModelsRequestGenerationRef.current + 1;
    visionModelsRequestGenerationRef.current = requestGeneration;

    setVisionModelsLoading(true);
    setVisionModelsError(null);

    try {
      const response = await api.getVisionModels(request);
      if (requestGeneration !== visionModelsRequestGenerationRef.current) return;

      if (response.success) {
        setVisionModels(response.models);
        if (response.models.length === 0) {
          setVisionModelsError(
            `No vision-capable models found for ${OCR_PROVIDER_LABELS[provider] || provider}.`,
          );
        }
      } else {
        setVisionModelsError(response.message);
      }
    } catch (err) {
      if (requestGeneration === visionModelsRequestGenerationRef.current) {
        setVisionModelsError(err instanceof Error ? err.message : 'Failed to fetch vision models');
      }
    } finally {
      if (requestGeneration === visionModelsRequestGenerationRef.current) {
        setVisionModelsLoading(false);
      }
    }
  }, [formData.default_ocr_provider]);

  useEffect(() => {
    visionModelsRequestGenerationRef.current += 1;
    setVisionModels([]);
    setVisionModelsLoading(false);
    setVisionModelsError(null);
  }, [formData.default_ocr_provider, settings]);

  // Auto-fetch vision models when OCR mode changes to semantic vision.
  useEffect(() => {
    if (
      formData.default_ocr_mode === 'vision' &&
      visionModels.length === 0 &&
      !visionModelsLoading
    ) {
      const requestKey = JSON.stringify({
        provider: formData.default_ocr_provider,
        savedConnection: settings?.updated_at,
      });
      if (autoVisionModelsRequestKeyRef.current === requestKey) return;
      autoVisionModelsRequestKeyRef.current = requestKey;
      fetchVisionModels();
    }
  }, [
    formData.default_ocr_mode,
    formData.default_ocr_provider,
    settings?.updated_at,
    fetchVisionModels,
    visionModels.length,
    visionModelsLoading,
  ]);

  const effectiveUserSpacePreviewSandboxFlags = useMemo(() => {
    const fallbackFlags = userspacePreviewSettings?.userspace_preview_sandbox_default_flags ?? [];
    const allowedFlags = getUserSpacePreviewSandboxFlagValues(
      userspacePreviewSettings?.userspace_preview_sandbox_flag_options ?? [],
    );
    return normalizeUserSpacePreviewSandboxFlags(
      formData.userspace_preview_sandbox_flags ?? settings?.userspace_preview_sandbox_flags,
      allowedFlags,
      fallbackFlags,
    );
  }, [
    formData.userspace_preview_sandbox_flags,
    settings?.userspace_preview_sandbox_flags,
    userspacePreviewSettings,
  ]);

  const setUserSpacePreviewSandboxFlags = useCallback(
    (flags: string[]) => {
      const fallbackFlags = userspacePreviewSettings?.userspace_preview_sandbox_default_flags ?? [];
      const allowedFlags = getUserSpacePreviewSandboxFlagValues(
        userspacePreviewSettings?.userspace_preview_sandbox_flag_options ?? [],
      );
      setFormData((prev) => ({
        ...prev,
        userspace_preview_sandbox_flags: normalizeUserSpacePreviewSandboxFlags(
          flags,
          allowedFlags,
          fallbackFlags,
        ),
      }));
    },
    [userspacePreviewSettings],
  );

  const handleToggleUserSpacePreviewSandboxFlag = useCallback(
    (flag: string) => {
      const selected = new Set(effectiveUserSpacePreviewSandboxFlags);
      if (selected.has(flag)) {
        selected.delete(flag);
      } else {
        selected.add(flag);
      }
      setUserSpacePreviewSandboxFlags(Array.from(selected));
    },
    [effectiveUserSpacePreviewSandboxFlags, setUserSpacePreviewSandboxFlags],
  );

  const handleSaveUserSpacePreviewSandbox = useCallback(async () => {
    setUserspaceSaving(true);

    try {
      const updated = await api.updateSettings({
        userspace_preview_sandbox_flags: effectiveUserSpacePreviewSandboxFlags,
      });
      setSettings(updated);
      setFormData((prev) => ({
        ...prev,
        userspace_preview_sandbox_flags: updated.userspace_preview_sandbox_flags,
      }));
      await onSettingsSaved?.();
      toast.success('User Space preview sandbox settings saved.', 5000);
    } catch (err) {
      toast.error(
        err instanceof Error ? err.message : 'Failed to save User Space preview sandbox settings',
      );
    } finally {
      setUserspaceSaving(false);
    }
  }, [effectiveUserSpacePreviewSandboxFlags, onSettingsSaved, toast]);

  const [staleBranchSaving, setStaleBranchSaving] = useState(false);
  const objectStorageSettingsRef = useRef<ObjectStorageSettingsHandle>(null);
  const handleSaveStaleBranchThreshold = useCallback(async () => {
    setStaleBranchSaving(true);

    try {
      await objectStorageSettingsRef.current?.save();
      const updated = await api.updateSettings({
        userspace_generation_enabled: formData.userspace_generation_enabled !== false,
        userspace_build_model: formData.userspace_build_model,
        snapshot_stale_branch_threshold: formData.snapshot_stale_branch_threshold,
        userspace_duplicate_copy_files_default: formData.userspace_duplicate_copy_files_default,
        userspace_duplicate_copy_metadata_default:
          formData.userspace_duplicate_copy_metadata_default,
        userspace_duplicate_copy_chats_default: formData.userspace_duplicate_copy_chats_default,
        userspace_duplicate_copy_mounts_default: formData.userspace_duplicate_copy_mounts_default,
        userspace_mount_sync_interval_seconds: formData.userspace_mount_sync_interval_seconds,
        userspace_mount_sync_start_minute:
          formData.userspace_mount_sync_start_minute ?? defaultScheduleStartMinute(),
        userspace_mount_sync_timezone:
          formData.userspace_mount_sync_timezone ?? defaultScheduleTimezone(),
        userspace_sqlite_import_max_bytes: formData.userspace_sqlite_import_max_bytes,
        userspace_primitive_upload_max_bytes: formData.userspace_primitive_upload_max_bytes,
        userspace_primitive_archive_max_entries: formData.userspace_primitive_archive_max_entries,
        userspace_code_index_debounce_seconds: formData.userspace_code_index_debounce_seconds,
        userspace_code_index_reconcile_interval_seconds:
          formData.userspace_code_index_reconcile_interval_seconds,
        userspace_code_index_max_attempts: formData.userspace_code_index_max_attempts,
        userspace_code_index_max_concurrency: formData.userspace_code_index_max_concurrency,
        http_proxy_safe_timeout_seconds: formData.http_proxy_safe_timeout_seconds,
      });
      setSettings(updated);
      setFormData((prev) => ({
        ...prev,
        userspace_generation_enabled: updated.userspace_generation_enabled !== false,
        userspace_build_model: updated.userspace_build_model ?? null,
        snapshot_stale_branch_threshold: updated.snapshot_stale_branch_threshold,
        userspace_duplicate_copy_files_default: updated.userspace_duplicate_copy_files_default,
        userspace_duplicate_copy_metadata_default:
          updated.userspace_duplicate_copy_metadata_default,
        userspace_duplicate_copy_chats_default: updated.userspace_duplicate_copy_chats_default,
        userspace_duplicate_copy_mounts_default: updated.userspace_duplicate_copy_mounts_default,
        userspace_mount_sync_interval_seconds: updated.userspace_mount_sync_interval_seconds,
        userspace_mount_sync_start_minute: updated.userspace_mount_sync_start_minute,
        userspace_mount_sync_timezone: updated.userspace_mount_sync_timezone,
        userspace_sqlite_import_max_bytes: updated.userspace_sqlite_import_max_bytes,
        userspace_primitive_upload_max_bytes: updated.userspace_primitive_upload_max_bytes,
        userspace_primitive_archive_max_entries: updated.userspace_primitive_archive_max_entries,
        userspace_code_index_debounce_seconds: updated.userspace_code_index_debounce_seconds,
        userspace_code_index_reconcile_interval_seconds:
          updated.userspace_code_index_reconcile_interval_seconds,
        userspace_code_index_max_attempts: updated.userspace_code_index_max_attempts,
        userspace_code_index_max_concurrency: updated.userspace_code_index_max_concurrency,
        http_proxy_safe_timeout_seconds: updated.http_proxy_safe_timeout_seconds,
      }));
      await onSettingsSaved?.();
      toast.success('User Space settings saved.', 5000);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Failed to save User Space settings');
    } finally {
      setStaleBranchSaving(false);
    }
  }, [
    toast,
    formData.snapshot_stale_branch_threshold,
    formData.userspace_generation_enabled,
    formData.userspace_build_model,
    formData.userspace_duplicate_copy_files_default,
    formData.userspace_duplicate_copy_metadata_default,
    formData.userspace_duplicate_copy_chats_default,
    formData.userspace_duplicate_copy_mounts_default,
    formData.userspace_mount_sync_interval_seconds,
    formData.userspace_mount_sync_start_minute,
    formData.userspace_mount_sync_timezone,
    formData.userspace_sqlite_import_max_bytes,
    formData.userspace_primitive_upload_max_bytes,
    formData.userspace_primitive_archive_max_entries,
    formData.userspace_code_index_debounce_seconds,
    formData.userspace_code_index_reconcile_interval_seconds,
    formData.userspace_code_index_max_attempts,
    formData.userspace_code_index_max_concurrency,
    formData.http_proxy_safe_timeout_seconds,
    onSettingsSaved,
  ]);

  const loadGlobalEnvVars = useCallback(async () => {
    setGlobalEnvVarsLoading(true);
    try {
      const vars = await api.listUserSpaceGlobalEnvVars();
      setGlobalEnvVars(vars);
      return vars;
    } catch (err) {
      toast.error(
        err instanceof Error ? err.message : 'Failed to load global environment variables',
      );
      throw err;
    } finally {
      setGlobalEnvVarsLoading(false);
    }
  }, [toast]);

  const mergeGlobalEnvVar = useCallback(
    (envVar: UserSpaceWorkspaceEnvVar, previousKey?: string) => {
      setGlobalEnvVars((current) => {
        const keysToReplace = new Set([previousKey, envVar.key].filter(Boolean));
        const next = current.filter((item) => !keysToReplace.has(item.key));
        return [...next, envVar].sort((a, b) => a.key.localeCompare(b.key));
      });
    },
    [],
  );

  const handleOpenGlobalEnvVarsModal = useCallback(async () => {
    setShowGlobalEnvVarsModal(true);
    await loadGlobalEnvVars();
  }, [loadGlobalEnvVars]);

  const handleCreateGlobalEnvVar = useCallback(
    async (request: UpsertUserSpaceWorkspaceEnvVarRequest) => {
      setGlobalEnvVarsSaving(true);
      try {
        const upserted = await api.upsertUserSpaceGlobalEnvVar(request);
        try {
          await loadGlobalEnvVars();
        } catch {
          mergeGlobalEnvVar(upserted, request.key);
        }
        toast.success(
          'Global environment variable saved. Restart active runtimes to apply changes.',
        );
      } catch (err) {
        toast.error(
          err instanceof Error ? err.message : 'Failed to save global environment variable',
        );
        throw err;
      } finally {
        setGlobalEnvVarsSaving(false);
      }
    },
    [loadGlobalEnvVars, mergeGlobalEnvVar, toast],
  );

  const handleUpdateGlobalEnvVar = useCallback(
    async (request: UpsertUserSpaceWorkspaceEnvVarRequest) => {
      setGlobalEnvVarsSaving(true);
      try {
        const upserted = await api.upsertUserSpaceGlobalEnvVar(request);
        try {
          await loadGlobalEnvVars();
        } catch {
          mergeGlobalEnvVar(upserted, request.key);
        }
        toast.success(
          'Global environment variable updated. Restart active runtimes to apply changes.',
        );
      } catch (err) {
        toast.error(
          err instanceof Error ? err.message : 'Failed to update global environment variable',
        );
        throw err;
      } finally {
        setGlobalEnvVarsSaving(false);
      }
    },
    [loadGlobalEnvVars, mergeGlobalEnvVar, toast],
  );

  const handleDeleteGlobalEnvVar = useCallback(
    async (key: string) => {
      setGlobalEnvVarsSaving(true);
      try {
        await api.deleteUserSpaceGlobalEnvVar(key);
        try {
          await loadGlobalEnvVars();
        } catch {
          setGlobalEnvVars((current) => current.filter((item) => item.key !== key));
        }
        toast.success(
          'Global environment variable deleted. Restart active runtimes to apply changes.',
        );
      } catch (err) {
        toast.error(
          err instanceof Error ? err.message : 'Failed to delete global environment variable',
        );
        throw err;
      } finally {
        setGlobalEnvVarsSaving(false);
      }
    },
    [loadGlobalEnvVars, toast],
  );

  const getDisplayUrl = (path: string) => {
    const protocol = window.location.protocol;
    const hostname = window.location.hostname;
    const port = window.location.port === '8001' ? '8000' : window.location.port;
    const host = port ? `${hostname}:${port}` : hostname;
    return `${protocol}//${host}${path}`;
  };

  useEffect(() => {
    const form = settingsFormRef.current;
    if (!form) {
      return;
    }

    const queries = settingsFilter.queries;
    const accordionWrappers = Array.from(
      form.querySelectorAll<HTMLElement>('[data-settings-accordion-section]'),
    );
    const infoCards =
      form.parentElement?.querySelectorAll<HTMLElement>('[data-settings-filter-card="true"]') || [];

    if (queries.length === 0) {
      infoCards.forEach((card) => {
        card.style.display = '';
      });

      accordionWrappers.forEach((wrapper) => {
        wrapper.style.display = '';
      });

      const fieldsets = form.querySelectorAll<HTMLElement>('fieldset');
      fieldsets.forEach((fieldset) => {
        fieldset.style.display = '';
        fieldset
          .querySelectorAll<HTMLElement>('.form-group, .form-actions, details, .fieldset-help')
          .forEach((element) => {
            element.style.display = '';
          });

        fieldset.querySelectorAll<HTMLDetailsElement>('details').forEach((details) => {
          if (details.hasAttribute('data-filter-opened')) {
            details.open = false;
          }
          details.removeAttribute('data-filter-opened');
          details.removeAttribute('data-filter-manually-toggled');
        });
      });

      updateAccordionView(clearSettingsAccordionSearch, false);

      setSettingsFilterHasMatches(true);
      setSettingsFilterMatchCount(0);
      return;
    }

    let hasAnyMatches = false;

    infoCards.forEach((card) => {
      const cardText = card.textContent || '';
      const isMatch = searchFilterTextMatchesQuery(cardText, queries);
      card.style.display = isMatch ? '' : 'none';
      if (isMatch) {
        hasAnyMatches = true;
      }
    });

    const matchingAccordionIds = new Set<SettingsAccordionSectionId>();

    const fieldsets = form.querySelectorAll<HTMLElement>('fieldset');
    fieldsets.forEach((fieldset) => {
      const legendText = fieldset.querySelector('legend')?.textContent || '';
      const helpText = fieldset.querySelector('.fieldset-help')?.textContent || '';
      const fieldsetTextMatch = searchFilterTextMatchesQuery(`${legendText} ${helpText}`, queries);
      const saveActionGroups = Array.from(
        fieldset.querySelectorAll<HTMLElement>('.form-group'),
      ).filter((group) =>
        Array.from(group.querySelectorAll<HTMLButtonElement>('button')).some(
          isSettingsSaveControlButton,
        ),
      );

      let visibleFormGroupCount = 0;
      const formGroups = Array.from(fieldset.querySelectorAll<HTMLElement>('.form-group'));
      formGroups.forEach((group) => {
        const labelText = group.querySelector('label')?.textContent || '';
        const groupText = group.textContent || '';
        const isMatch =
          fieldsetTextMatch || searchFilterTextMatchesQuery(`${labelText} ${groupText}`, queries);
        group.style.display = isMatch ? '' : 'none';
        if (isMatch) {
          visibleFormGroupCount += 1;
        }
      });

      let visibleDetailsCount = 0;
      const detailsElements = Array.from(fieldset.querySelectorAll<HTMLDetailsElement>('details'));
      detailsElements.forEach((details) => {
        const summaryText = details.querySelector('summary')?.textContent || '';
        const detailText = details.textContent || '';
        const summaryMatches = searchFilterTextMatchesQuery(summaryText, queries);
        const descendantLabelMatches = Array.from(details.querySelectorAll('label')).some((label) =>
          searchFilterTextMatchesQuery(label.textContent, queries),
        );
        const hasVisibleChild = Array.from(
          details.querySelectorAll<HTMLElement>('.form-group'),
        ).some((group) => group.style.display !== 'none');
        const detailsMatch =
          fieldsetTextMatch ||
          hasVisibleChild ||
          summaryMatches ||
          searchFilterTextMatchesQuery(detailText, queries);
        details.style.display = detailsMatch ? '' : 'none';
        if (detailsMatch) {
          visibleDetailsCount += 1;
        }
        const hasStrongMatch = summaryMatches || descendantLabelMatches;
        if (details.hasAttribute('data-filter-opened') && !hasStrongMatch) {
          details.open = false;
          details.removeAttribute('data-filter-opened');
        }
        if (
          detailsMatch &&
          hasStrongMatch &&
          !details.open &&
          !details.hasAttribute('data-filter-manually-toggled')
        ) {
          details.open = true;
          details.setAttribute('data-filter-opened', 'true');
        }
      });

      const fieldsetHelp = fieldset.querySelector<HTMLElement>('.fieldset-help');
      if (fieldsetHelp) {
        const helpMatch =
          fieldsetTextMatch || searchFilterTextMatchesQuery(fieldsetHelp.textContent, queries);
        fieldsetHelp.style.display = helpMatch ? '' : 'none';
      }

      const formActions = Array.from(fieldset.querySelectorAll<HTMLElement>('.form-actions'));
      const showFieldset =
        fieldsetTextMatch || visibleFormGroupCount > 0 || visibleDetailsCount > 0;
      formActions.forEach((actions) => {
        actions.style.display = showFieldset ? '' : 'none';
      });

      // Some sections place Save buttons in .form-group blocks instead of .form-actions.
      saveActionGroups.forEach((group) => {
        group.style.display = showFieldset ? '' : 'none';
      });

      fieldset.style.display = showFieldset ? '' : 'none';
      if (showFieldset) {
        hasAnyMatches = true;
        const sectionWrapper = fieldset.closest<HTMLElement>('[data-settings-accordion-section]');
        const sectionId = sectionWrapper?.dataset.settingsAccordionSection as
          | SettingsAccordionSectionId
          | undefined;
        if (sectionId) {
          matchingAccordionIds.add(sectionId);
        }
      }
    });

    accordionWrappers.forEach((wrapper) => {
      const wrapperId = wrapper.dataset.settingsAccordionSection as
        | SettingsAccordionSectionId
        | undefined;
      const titleMatches = searchFilterTextMatchesQuery(
        wrapper.querySelector('.settings-accordion-title')?.textContent,
        queries,
      );
      if (wrapperId && titleMatches) {
        matchingAccordionIds.add(wrapperId);
        hasAnyMatches = true;
      }
      wrapper.style.display = wrapperId && matchingAccordionIds.has(wrapperId) ? '' : 'none';
    });

    updateAccordionView(
      (current) => applySettingsAccordionSearch(current, matchingAccordionIds),
      false,
    );

    setSettingsFilterHasMatches(hasAnyMatches);
    setSettingsFilterMatchCount(matchingAccordionIds.size);
  }, [
    settingsFilter.queries,
    loading,
    formData.chat_enabled,
    formData.userspace_generation_enabled,
    updateAccordionView,
  ]);

  useEffect(() => {
    if (settingsFilter.queries.length === 0) {
      return;
    }

    const root = settingsFormRef.current;
    if (!root) {
      return;
    }

    const rememberManualDetailsToggle = (event: MouseEvent) => {
      const summary = (event.target as HTMLElement).closest('summary');
      summary?.closest('details')?.setAttribute('data-filter-manually-toggled', 'true');
      summary?.closest('details')?.removeAttribute('data-filter-opened');
    };

    root.addEventListener('click', rememberManualDetailsToggle);
    return () => root.removeEventListener('click', rememberManualDetailsToggle);
  }, [settingsFilter.queries]);

  const settingsHighlightTerms = useMemo(() => {
    if (loading) {
      return [];
    }

    const tags = settingsFilter.tags.map((term) => term.trim()).filter(Boolean);
    const rawInput = settingsFilter.input.trim();
    return rawInput.length >= 2 ? [...tags, rawInput] : tags;
  }, [loading, settingsFilter.input, settingsFilter.tags]);

  useSearchTextHighlights({
    rootRef: settingsPanelRef,
    terms: settingsHighlightTerms,
    highlightName: 'settings-search',
    includeSelector: SETTINGS_SEARCH_HIGHLIGHT_INCLUDE_SELECTOR,
    excludeSelector: SETTINGS_SEARCH_HIGHLIGHT_EXCLUDE_SELECTOR,
  });

  if (loading) {
    return (
      <div className="card">
        <p className="muted">Loading settings...</p>
      </div>
    );
  }

  const openAiConfigured = Boolean((formData.openai_api_key ?? settings?.openai_api_key)?.trim());
  const claudeConfigured = Boolean(
    (formData.anthropic_api_key ?? settings?.anthropic_api_key)?.trim(),
  );
  const openRouterConfigured = Boolean(
    (formData.openrouter_api_key ?? settings?.openrouter_api_key)?.trim(),
  );
  const copilotConfigured = Boolean(
    copilotAuthStatus?.connected ?? settings?.has_github_copilot_auth,
  );
  const copilotPatToken = (
    formData.github_models_api_token ??
    settings?.github_models_api_token ??
    ''
  ).trim();
  const hasCopilotPatToken = Boolean(copilotPatToken);
  const copilotPatConfigured = Boolean(copilotPatToken);
  const openAiCodexConfigured = Boolean(
    openAiCodexAuthStatus?.connected ?? settings?.has_openai_codex_auth,
  );
  const claudeCodeConfigured = Boolean(
    claudeCodeAuthStatus?.connected ?? settings?.has_claude_code_auth,
  );
  const ollamaConfigured = Boolean(
    formData.llm_ollama_protocol && formData.llm_ollama_host?.trim() && formData.llm_ollama_port,
  );
  const llamaCppConfigured = Boolean(
    formData.llm_llama_cpp_protocol &&
    formData.llm_llama_cpp_host?.trim() &&
    formData.llm_llama_cpp_port,
  );
  const lmstudioConfigured = Boolean(
    formData.llm_lmstudio_protocol &&
    formData.llm_lmstudio_host?.trim() &&
    formData.llm_lmstudio_port,
  );
  const omlxConfigured = Boolean(
    formData.llm_omlx_protocol && formData.llm_omlx_host?.trim() && formData.llm_omlx_port,
  );
  const openAiCompatibleConfigured = Boolean(formData.openai_compatible_base_url?.trim());
  const openAiCompatibleLabel =
    formData.openai_compatible_provider_name?.trim() || 'OpenAI-compatible';
  const compatibleSelectedModelExcluded = Boolean(
    normalizeLlmProvider(formData.llm_provider) === 'openai_compatible' &&
    formData.llm_model?.trim() &&
    (formData.allowed_chat_models ?? settings?.allowed_chat_models ?? []).length &&
    !(formData.allowed_chat_models ?? settings?.allowed_chat_models ?? []).includes(
      toProviderScopedModelKey('openai_compatible', formData.llm_model.trim()),
    ),
  );
  const embeddingOpenAiConfigured = Boolean(
    (formData.openai_api_key ?? settings?.openai_api_key)?.trim(),
  );
  const embeddingOpenRouterConfigured = Boolean(
    (formData.openrouter_api_key ?? settings?.openrouter_api_key)?.trim(),
  );
  const embeddingOllamaConfigured = Boolean(
    formData.ollama_protocol && formData.ollama_host?.trim() && formData.ollama_port,
  );
  const embeddingLlamaCppConfigured = Boolean(
    formData.llama_cpp_protocol && formData.llama_cpp_host?.trim() && formData.llama_cpp_port,
  );
  const embeddingLmstudioConfigured = Boolean(
    formData.lmstudio_protocol && formData.lmstudio_host?.trim() && formData.lmstudio_port,
  );
  const embeddingOmlxConfigured = Boolean(
    formData.omlx_protocol && formData.omlx_host?.trim() && formData.omlx_port,
  );
  const embeddingOpenAiCompatibleConfigured = openAiCompatibleConfigured;
  const llmProviderForEmbeddingCopy = (() => {
    const provider = normalizeLlmProvider(formData.llm_provider || 'openai');
    if (provider !== (formData.embedding_provider || 'ollama')) {
      return null;
    }
    switch (provider) {
      case 'openai':
        return openAiConfigured ? provider : null;
      case 'openrouter':
        return openRouterConfigured ? provider : null;
      case 'openai_codex':
        return openAiCodexConfigured ? provider : null;
      case 'ollama':
        return ollamaConfigured ? provider : null;
      case 'llama_cpp':
        return llamaCppConfigured ? provider : null;
      case 'lmstudio':
        return lmstudioConfigured ? provider : null;
      case 'omlx':
        return omlxConfigured ? provider : null;
      case 'openai_compatible':
        return openAiCompatibleConfigured ? provider : null;
      default:
        return null;
    }
  })();
  const embeddingProviderForLlmCopy = (() => {
    const provider = formData.embedding_provider || 'ollama';
    if (provider !== normalizeLlmProvider(formData.llm_provider || 'openai')) {
      return null;
    }
    switch (provider) {
      case 'openai':
        return embeddingOpenAiConfigured ? provider : null;
      case 'openrouter':
        return embeddingOpenRouterConfigured ? provider : null;
      case 'openai_codex':
        return openAiCodexConfigured ? provider : null;
      case 'ollama':
        return embeddingOllamaConfigured ? provider : null;
      case 'llama_cpp':
        return embeddingLlamaCppConfigured ? provider : null;
      case 'lmstudio':
        return embeddingLmstudioConfigured ? provider : null;
      case 'omlx':
        return embeddingOmlxConfigured ? provider : null;
      case 'openai_compatible':
        return embeddingOpenAiCompatibleConfigured ? provider : null;
      default:
        return null;
    }
  })();
  const copyLlmProviderToEmbeddings = (provider: SharedLlmEmbeddingProvider) => {
    const nextFormData: UpdateSettingsRequest = {
      ...formData,
      embedding_provider: provider,
      embedding_model:
        formData.embedding_provider === provider
          ? formData.embedding_model
          : getDefaultEmbeddingModelForProvider(provider),
    };

    if (provider === 'ollama') {
      nextFormData.ollama_protocol = formData.llm_ollama_protocol || DEFAULT_OLLAMA_PROTOCOL;
      nextFormData.ollama_host = formData.llm_ollama_host || '';
      nextFormData.ollama_port = formData.llm_ollama_port || DEFAULT_OLLAMA_PORT;
      resetEmbeddingOllamaState();
    } else if (provider === 'llama_cpp') {
      nextFormData.llama_cpp_protocol =
        formData.llm_llama_cpp_protocol || DEFAULT_LLAMA_CPP_PROTOCOL;
      nextFormData.llama_cpp_host = formData.llm_llama_cpp_host || '';
      nextFormData.llama_cpp_port = formData.llm_llama_cpp_port || DEFAULT_LLAMA_CPP_CHAT_PORT;
    } else if (provider === 'lmstudio') {
      nextFormData.lmstudio_protocol = formData.llm_lmstudio_protocol || DEFAULT_LMSTUDIO_PROTOCOL;
      nextFormData.lmstudio_host = formData.llm_lmstudio_host || '';
      nextFormData.lmstudio_port = formData.llm_lmstudio_port || DEFAULT_LMSTUDIO_PORT;
    } else if (provider === 'omlx') {
      nextFormData.omlx_protocol = formData.llm_omlx_protocol || DEFAULT_OMLX_PROTOCOL;
      nextFormData.omlx_host = formData.llm_omlx_host || '';
      nextFormData.omlx_port = formData.llm_omlx_port || DEFAULT_OMLX_PORT;
    }

    setFormData(nextFormData);
    resetEmbeddingModelsState();
  };
  const copyEmbeddingProviderToLlm = (provider: SharedLlmEmbeddingProvider) => {
    const nextFormData: UpdateSettingsRequest = {
      ...formData,
      llm_provider: provider,
      llm_model: formData.llm_provider === provider ? formData.llm_model : '',
    };

    if (provider === 'ollama') {
      nextFormData.llm_ollama_protocol = formData.ollama_protocol || DEFAULT_OLLAMA_PROTOCOL;
      nextFormData.llm_ollama_host = formData.ollama_host || '';
      nextFormData.llm_ollama_port = formData.ollama_port || DEFAULT_OLLAMA_PORT;
      resetLlmOllamaState();
    } else if (provider === 'llama_cpp') {
      nextFormData.llm_llama_cpp_protocol =
        formData.llama_cpp_protocol || DEFAULT_LLAMA_CPP_PROTOCOL;
      nextFormData.llm_llama_cpp_host = formData.llama_cpp_host || '';
      nextFormData.llm_llama_cpp_port = formData.llama_cpp_port || DEFAULT_LLAMA_CPP_EMBEDDING_PORT;
    } else if (provider === 'lmstudio') {
      nextFormData.llm_lmstudio_protocol = formData.lmstudio_protocol || DEFAULT_LMSTUDIO_PROTOCOL;
      nextFormData.llm_lmstudio_host = formData.lmstudio_host || '';
      nextFormData.llm_lmstudio_port = formData.lmstudio_port || DEFAULT_LMSTUDIO_PORT;
    } else if (provider === 'omlx') {
      nextFormData.llm_omlx_protocol = formData.omlx_protocol || DEFAULT_OMLX_PROTOCOL;
      nextFormData.llm_omlx_host = formData.omlx_host || '';
      nextFormData.llm_omlx_port = formData.omlx_port || DEFAULT_OMLX_PORT;
    }

    setFormData(nextFormData);
    resetLlmModelsState();
  };
  const activeAuthProvider =
    AUTH_PROVIDER_OPTIONS.find((provider) => provider.value === activeAuthProviderValue) ||
    AUTH_PROVIDER_OPTIONS[0];
  const ldapConfigured = Boolean(ldapFormData.ldap_host.trim() || ldapConfig?.server_url?.trim());
  const ldapCanReuseStoredCredentials = Boolean(
    ldapConfig?.server_url &&
    ldapConfig?.bind_dn &&
    ldapConfig.server_url === buildServerUrl() &&
    ldapConfig.bind_dn.trim().toLowerCase() === ldapFormData.bind_dn.trim().toLowerCase(),
  );
  const ldapTestDisabled =
    ldapTesting ||
    !ldapFormData.ldap_host.trim() ||
    !ldapFormData.bind_dn.trim() ||
    (!ldapFormData.bind_password && !ldapCanReuseStoredCredentials);
  const isAdmin = currentUser?.role === 'admin';
  const chatConfigurationVisible = isAdmin || currentUser?.chat_enabled_effective === true;
  const userspaceConfigurationVisible =
    isAdmin || currentUser?.userspace_generation_enabled_effective === true;
  const manualDefaultChatModel = (() => {
    if (formData.default_chat_model !== undefined) {
      return formData.default_chat_model ?? null;
    }
    return settings?.default_chat_model ?? null;
  })();
  const manualDefaultExistsInOptions =
    !!manualDefaultChatModel &&
    filteredChatModels.some((model) => toScopedModelIdentifier(model) === manualDefaultChatModel);
  const effectiveDefaultChatModelDisplay = formatModelIdentifierForDisplay(
    manualDefaultExistsInOptions ? manualDefaultChatModel : automaticDefaultChatModel,
    filteredChatModels,
  );
  const hostedEmbeddingProviderConfig = (() => {
    if (formData.embedding_provider === 'openai') {
      return {
        provider: 'openai' as const,
        label: 'OpenAI',
        apiKey: formData.openai_api_key || '',
        apiKeyField: null,
        modelPlaceholder: 'text-embedding-3-small',
        unloadedHelp:
          'Requires OpenAI API key (configured above). Click "Fetch Models" to see available embedding models.',
        loadedHelp: () => {
          const selectedModel = embeddingModels.find((m) => m.id === formData.embedding_model);
          const dimInfo = selectedModel?.dimensions
            ? ` Selected model outputs ${selectedModel.dimensions}-dimension vectors.`
            : '';
          return `Select an embedding model from OpenAI.${dimInfo}`;
        },
      };
    }
    if (formData.embedding_provider === 'openai_codex') {
      const connected = Boolean(
        openAiCodexAuthStatus?.connected || settings?.has_openai_codex_auth,
      );
      return {
        provider: 'openai_codex' as const,
        label: 'OpenAI Codex',
        apiKey: connected ? 'stored-openai-codex-auth' : '',
        apiKeyField: null,
        modelPlaceholder: 'text-embedding-3-small',
        unloadedHelp:
          'Existing configuration: verify embedding availability with the configured endpoint.',
        loadedHelp: () => 'Select an embedding model verified by the configured endpoint.',
      };
    }
    if (formData.embedding_provider === 'openrouter') {
      return {
        provider: 'openrouter' as const,
        label: 'OpenRouter',
        apiKey: formData.openrouter_api_key || '',
        apiKeyField: {
          value: formData.openrouter_api_key || '',
          placeholder: 'sk-or-...',
        },
        modelPlaceholder: 'openai/text-embedding-3-small',
        unloadedHelp:
          'Requires OpenRouter API key. Click "Fetch Models" to see embedding-capable models.',
        loadedHelp: () => 'Select an embedding-capable model from OpenRouter.',
      };
    }
    return null;
  })();

  const llmProviderStatus = (
    <span className="llm-provider-status-inline" aria-label="LLM provider configuration status">
      <span
        className="llm-provider-status-item"
        title={openAiConfigured ? 'OpenAI configured' : 'OpenAI not configured'}
      >
        <span
          className={`llm-provider-status-dot ${openAiConfigured ? 'configured' : ''}`}
          aria-label={openAiConfigured ? 'OpenAI configured' : 'OpenAI not configured'}
        />
        <span className="llm-provider-status-label">OpenAI</span>
      </span>
      <span
        className="llm-provider-status-item"
        title={claudeConfigured ? 'Anthropic configured' : 'Anthropic not configured'}
      >
        <span
          className={`llm-provider-status-dot ${claudeConfigured ? 'configured' : ''}`}
          aria-label={claudeConfigured ? 'Anthropic configured' : 'Anthropic not configured'}
        />
        <span className="llm-provider-status-label">Anthropic</span>
      </span>
      <span
        className="llm-provider-status-item"
        title={openRouterConfigured ? 'OpenRouter configured' : 'OpenRouter not configured'}
      >
        <span
          className={`llm-provider-status-dot ${openRouterConfigured ? 'configured' : ''}`}
          aria-label={openRouterConfigured ? 'OpenRouter configured' : 'OpenRouter not configured'}
        />
        <span className="llm-provider-status-label">OpenRouter</span>
      </span>
      <span
        className="llm-provider-status-item"
        title={ollamaConfigured ? 'Ollama configured' : 'Ollama not configured'}
      >
        <span
          className={`llm-provider-status-dot ${ollamaConfigured ? 'configured' : ''}`}
          aria-label={ollamaConfigured ? 'Ollama configured' : 'Ollama not configured'}
        />
        <span className="llm-provider-status-label">Ollama</span>
      </span>
      <span
        className="llm-provider-status-item"
        title={llamaCppConfigured ? 'llama.cpp configured' : 'llama.cpp not configured'}
      >
        <span
          className={`llm-provider-status-dot ${llamaCppConfigured ? 'configured' : ''}`}
          aria-label={llamaCppConfigured ? 'llama.cpp configured' : 'llama.cpp not configured'}
        />
        <span className="llm-provider-status-label">llama.cpp</span>
      </span>
      <span
        className="llm-provider-status-item"
        title={lmstudioConfigured ? 'LM Studio configured' : 'LM Studio not configured'}
      >
        <span
          className={`llm-provider-status-dot ${lmstudioConfigured ? 'configured' : ''}`}
          aria-label={lmstudioConfigured ? 'LM Studio configured' : 'LM Studio not configured'}
        />
        <span className="llm-provider-status-label">LM Studio</span>
      </span>
      <span
        className="llm-provider-status-item"
        title={omlxConfigured ? 'oMLX configured' : 'oMLX not configured'}
      >
        <span
          className={`llm-provider-status-dot ${omlxConfigured ? 'configured' : ''}`}
          aria-label={omlxConfigured ? 'oMLX configured' : 'oMLX not configured'}
        />
        <span className="llm-provider-status-label">oMLX</span>
      </span>
      <span
        className="llm-provider-status-item"
        title={`${openAiCompatibleLabel} ${openAiCompatibleConfigured ? 'configured' : 'not configured'}`}
      >
        <span
          className={`llm-provider-status-dot ${openAiCompatibleConfigured ? 'configured' : ''}`}
          aria-label={`${openAiCompatibleLabel} ${openAiCompatibleConfigured ? 'configured' : 'not configured'}`}
        />
        <span className="llm-provider-status-label">{openAiCompatibleLabel}</span>
      </span>
      <span
        className="llm-provider-status-item"
        title={
          copilotConfigured || copilotPatConfigured
            ? 'GitHub Copilot configured'
            : 'GitHub Copilot not configured'
        }
      >
        <span
          className={`llm-provider-status-dot ${copilotConfigured || copilotPatConfigured ? 'configured' : ''}`}
          aria-label={
            copilotConfigured || copilotPatConfigured
              ? 'GitHub Copilot configured'
              : 'GitHub Copilot not configured'
          }
        />
        <span className="llm-provider-status-label">Copilot</span>
      </span>
      <span
        className="llm-provider-status-item"
        title={openAiCodexConfigured ? 'OpenAI Codex configured' : 'OpenAI Codex not configured'}
      >
        <span
          className={`llm-provider-status-dot ${openAiCodexConfigured ? 'configured' : ''}`}
          aria-label={
            openAiCodexConfigured ? 'OpenAI Codex configured' : 'OpenAI Codex not configured'
          }
        />
        <span className="llm-provider-status-label">Codex</span>
      </span>
      <span
        className="llm-provider-status-item"
        title={claudeCodeConfigured ? 'Claude Code configured' : 'Claude Code not configured'}
      >
        <span
          className={`llm-provider-status-dot ${claudeCodeConfigured ? 'configured' : ''}`}
          aria-label={
            claudeCodeConfigured ? 'Claude Code configured' : 'Claude Code not configured'
          }
        />
        <span className="llm-provider-status-label">Claude Code</span>
      </span>
    </span>
  );

  const embeddingProviderStatus = (
    <span
      className="llm-provider-status-inline"
      aria-label="Embedding provider configuration status"
    >
      <span
        className="llm-provider-status-item"
        title={embeddingOpenAiConfigured ? 'OpenAI configured' : 'OpenAI not configured'}
      >
        <span
          className={`llm-provider-status-dot ${embeddingOpenAiConfigured ? 'configured' : ''}`}
          aria-label={embeddingOpenAiConfigured ? 'OpenAI configured' : 'OpenAI not configured'}
        />
        <span className="llm-provider-status-label">OpenAI</span>
      </span>
      <span
        className="llm-provider-status-item"
        title={
          embeddingOpenRouterConfigured ? 'OpenRouter configured' : 'OpenRouter not configured'
        }
      >
        <span
          className={`llm-provider-status-dot ${embeddingOpenRouterConfigured ? 'configured' : ''}`}
          aria-label={
            embeddingOpenRouterConfigured ? 'OpenRouter configured' : 'OpenRouter not configured'
          }
        />
        <span className="llm-provider-status-label">OpenRouter</span>
      </span>
      <span
        className="llm-provider-status-item"
        title={embeddingOllamaConfigured ? 'Ollama configured' : 'Ollama not configured'}
      >
        <span
          className={`llm-provider-status-dot ${embeddingOllamaConfigured ? 'configured' : ''}`}
          aria-label={embeddingOllamaConfigured ? 'Ollama configured' : 'Ollama not configured'}
        />
        <span className="llm-provider-status-label">Ollama</span>
      </span>
      <span
        className="llm-provider-status-item"
        title={embeddingLlamaCppConfigured ? 'llama.cpp configured' : 'llama.cpp not configured'}
      >
        <span
          className={`llm-provider-status-dot ${embeddingLlamaCppConfigured ? 'configured' : ''}`}
          aria-label={
            embeddingLlamaCppConfigured ? 'llama.cpp configured' : 'llama.cpp not configured'
          }
        />
        <span className="llm-provider-status-label">llama.cpp</span>
      </span>
      <span
        className="llm-provider-status-item"
        title={embeddingLmstudioConfigured ? 'LM Studio configured' : 'LM Studio not configured'}
      >
        <span
          className={`llm-provider-status-dot ${embeddingLmstudioConfigured ? 'configured' : ''}`}
          aria-label={
            embeddingLmstudioConfigured ? 'LM Studio configured' : 'LM Studio not configured'
          }
        />
        <span className="llm-provider-status-label">LM Studio</span>
      </span>
      <span
        className="llm-provider-status-item"
        title={embeddingOmlxConfigured ? 'oMLX configured' : 'oMLX not configured'}
      >
        <span
          className={`llm-provider-status-dot ${embeddingOmlxConfigured ? 'configured' : ''}`}
          aria-label={embeddingOmlxConfigured ? 'oMLX configured' : 'oMLX not configured'}
        />
        <span className="llm-provider-status-label">oMLX</span>
      </span>
      <span
        className="llm-provider-status-item"
        title={`${openAiCompatibleLabel} ${embeddingOpenAiCompatibleConfigured ? 'configured' : 'not configured'}`}
      >
        <span
          className={`llm-provider-status-dot ${embeddingOpenAiCompatibleConfigured ? 'configured' : ''}`}
          aria-label={`${openAiCompatibleLabel} ${embeddingOpenAiCompatibleConfigured ? 'configured' : 'not configured'}`}
        />
        <span className="llm-provider-status-label">{openAiCompatibleLabel}</span>
      </span>
    </span>
  );

  const authenticationProviderStatus = (
    <span
      className="llm-provider-status-inline"
      aria-label="Authentication provider configuration status"
    >
      <span
        className="llm-provider-status-item"
        title={
          (authProviderConfig?.local_users_enabled ?? true)
            ? 'Internal users enabled'
            : 'Internal users disabled'
        }
      >
        <span
          className={`llm-provider-status-dot ${(authProviderConfig?.local_users_enabled ?? true) ? 'configured' : ''}`}
          aria-hidden="true"
        />
        <span className="llm-provider-status-label">INTERNAL</span>
      </span>
      <span
        className="llm-provider-status-item"
        title={ldapConfigured ? 'LDAP configured' : 'LDAP not configured'}
      >
        <span
          className={`llm-provider-status-dot ${ldapConfigured ? 'configured' : ''}`}
          aria-hidden="true"
        />
        <span className="llm-provider-status-label">LDAP</span>
      </span>
    </span>
  );

  return (
    <div ref={settingsPanelRef} className="card settings-panel" id="settings-panel">
      <SearchFilterBar
        state={settingsFilter}
        inputRef={settingsFilterInputRef}
        placeholder="Filter settings by keyword..."
        ariaLabel="Filter settings by keyword"
        completionCandidates={settingsFilterCompletionCandidates}
      />

      {!settingsFilterHasMatches && settingsFilter.hasActiveFilters && (
        <p className="muted settings-filter-empty">No settings match the current filters.</p>
      )}
      {settingsFilter.hasActiveFilters && (
        <p id="settings-filter-status" className="muted" aria-live="polite">
          {settingsFilterMatchCount} matching settings section
          {settingsFilterMatchCount === 1 ? '' : 's'}
        </p>
      )}

      {/* API Endpoint Info */}
      <div
        className={`api-info-box ${highlightSetting === 'api_key_info' ? 'highlight-setting' : ''}`}
        id="setting-api_key_info"
        data-settings-filter-card="true"
      >
        <strong>OpenAI-Compatible API</strong>
        <p>
          Connect external clients (e.g., Open WebUI) using <code>{getDisplayUrl('/v1')}</code>.
        </p>
        <p className="field-help" style={{ marginTop: '0.5rem' }}>
          Default model: <code>{effectiveDefaultChatModelDisplay}</code>. <code>/v1/models</code>{' '}
          returns{' '}
          {formData.openapi_sync_chat_models !== false
            ? 'your Chat Models selection'
            : 'a separately configured OpenAPI models list'}
          .
        </p>
        {showApiKeyWarning || showHttpWarning ? (
          <div className="field-warning">
            <strong>Security:</strong>
            {showApiKeyWarning && <span> {renderApiKeySecurityWarning()}</span>}
            {showHttpWarning && <span> {renderHttpSecurityWarning(showApiKeyWarning)}</span>}
          </div>
        ) : null}
      </div>

      <div className="api-info-box" data-settings-filter-card="true" id="cloud-oauth-summary">
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            gap: '0.75rem',
          }}
        >
          <strong>Cloud Drive OAuth</strong>
          <Popover
            trigger="click"
            position="bottom"
            content={renderCloudDriveOAuthSetupPopover(getCloudOAuthCallbackUrl())}
          >
            <button
              type="button"
              className="cloud-oauth-info-trigger"
              aria-label="Cloud drive OAuth setup"
              title="Cloud drive OAuth setup"
            >
              <Info size={14} />
            </button>
          </Popover>
        </div>
        <p className="field-help" style={{ marginTop: '0.5rem' }}>
          OneDrive, SharePoint, and Google Drive userspace mounts require provider OAuth apps
          configured through environment variables.
        </p>
        {cloudOAuthProvidersLoaded && unconfiguredCloudOAuthProviders.length > 0 && (
          <div className="field-warning cloud-oauth-setup-warning">
            <strong>Setup required before users can connect cloud drives.</strong>
            <p>
              Create the missing provider OAuth app(s), add the redirect URI shown in the info
              popover, then set these environment variables and restart Ragtime:
            </p>
            <ul>
              {unconfiguredCloudOAuthProviders.map((providerHelp) => (
                <li key={providerHelp.provider}>
                  <strong>{providerHelp.label}:</strong>{' '}
                  {providerHelp.envVars.map((envVar, index) => (
                    <span key={envVar}>
                      {index > 0 ? ', ' : ''}
                      <code>{envVar}</code>
                    </span>
                  ))}
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>

      {/* MCP Routes Summary */}
      <div className="api-info-box" data-settings-filter-card="true" id="mcp-routes-summary">
        <div className="settings-summary-header">
          <strong>MCP (Model Context Protocol)</strong>
          <button type="button" className="btn btn-sm" onClick={() => setShowMcpRoutesPanel(true)}>
            Manage Routes
          </button>
        </div>
        <p style={{ marginTop: '0.5rem' }}>
          Connect AI assistants (Claude Desktop, VS Code, etc.) using:
        </p>
        <div className="settings-mcp-route-list" data-settings-boundary="mcp-route-list">
          <div className="settings-mcp-route-row">
            <code>{getDisplayUrl('/mcp')}</code>
            <span className="muted" style={{ fontSize: '0.85em' }}>
              (default - all tools)
            </span>
            {settings?.mcp_default_route_auth &&
            (settings?.has_mcp_default_password ||
              settings?.mcp_default_route_auth_method === 'oauth2') ? (
              <span
                title={
                  settings?.mcp_default_route_auth_method === 'oauth2'
                    ? settings?.has_mcp_default_password
                      ? 'OAuth2 + Password protected'
                      : 'OAuth2'
                    : settings?.mcp_default_route_auth_method === 'client_credentials'
                      ? 'Client credentials protected'
                      : 'Password protected'
                }
              >
                <Lock size={14} style={{ color: 'var(--color-success)' }} />
              </span>
            ) : (
              <span
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '0.25rem',
                  color: 'var(--color-error)',
                  fontSize: '0.8em',
                }}
              >
                <LockOpen size={14} /> unprotected
              </span>
            )}
          </div>
          {mcpRoutes
            .filter((r) => r.enabled)
            .map((route) => {
              const isProtected =
                route.require_auth && (route.has_password || route.auth_method === 'oauth2');
              const routeProtectionLabel =
                route.auth_method === 'oauth2'
                  ? route.has_password
                    ? 'OAuth2 + Password'
                    : 'OAuth2'
                  : route.auth_method === 'client_credentials'
                    ? 'Client credentials'
                    : 'Password protected';
              return (
                <div key={route.id} className="settings-mcp-route-row" data-mcp-route={route.id}>
                  <code>{getDisplayUrl(`/mcp/${route.route_path}`)}</code>
                  <span className="muted" style={{ fontSize: '0.85em' }}>
                    ({route.name})
                  </span>
                  {isProtected ? (
                    <span title={routeProtectionLabel}>
                      <Lock size={14} style={{ color: 'var(--color-success)' }} />
                    </span>
                  ) : (
                    <span
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '0.25rem',
                        color: 'var(--color-error)',
                        fontSize: '0.8em',
                      }}
                    >
                      <LockOpen size={14} /> unprotected
                    </span>
                  )}
                </div>
              );
            })}
        </div>
        {mcpRoutes.filter((r) => !r.enabled).length > 0 && (
          <p className="field-help" style={{ marginTop: '0.5rem' }}>
            {mcpRoutes.filter((r) => !r.enabled).length} disabled route(s) not shown.
          </p>
        )}
      </div>

      <ToastContainer toasts={toasts} onDismiss={toast.dismiss} />

      <form
        id="settings-form"
        ref={settingsFormRef}
        onSubmit={handleSubmit}
        autoComplete="off"
        data-form-type="other"
        data-bwignore="true"
        data-lpignore="true"
        data-1p-ignore="true"
      >
        <div className="settings-accordion">
          {chatConfigurationVisible && (
            <ChatSettingsSection
              open={openAccordionSections.chat}
              onToggle={handleToggleAccordionSection}
              formData={formData}
              setFormData={setFormData}
              filteredChatModels={filteredChatModels}
              manualDefaultChatModel={manualDefaultChatModel}
              automaticDefaultChatModel={automaticDefaultChatModel}
              chatModelsLoading={chatModelsLoading}
              toScopedModelIdentifier={toScopedModelIdentifier}
              openModelFilterModal={openModelFilterModal}
              openOpenapiModelModal={openOpenapiModelModal}
              handleSaveChat={() => handleSaveLlm()}
              chatSaving={llmSaving}
              isAdmin={isAdmin}
              configurationVisible={chatConfigurationVisible}
              hasManagementApiKey={settings?.has_openrouter_management_api_key === true}
            />
          )}

          <AgentBehaviorSettingsSection
            open={(openAccordionSections as Record<string, boolean>)['agent-behavior']}
            onToggle={handleToggleAccordionSection}
            formData={formData}
            setFormData={setFormData}
            handleSaveAgentBehavior={handleSaveAgentBehavior}
            agentBehaviorSaving={agentBehaviorSaving}
            isAdmin={isAdmin}
            userspaceExecTimeoutDefaultDraft={userspaceExecTimeoutDefaultDraft}
            userspaceExecTimeoutMaxDraft={userspaceExecTimeoutMaxDraft}
            onUserspaceExecTimeoutDefaultDraftChange={setUserspaceExecTimeoutDefaultDraft}
            onUserspaceExecTimeoutMaxDraftChange={setUserspaceExecTimeoutMaxDraft}
            userspaceExecTimeoutError={isAdmin ? userspaceExecTimeoutError : null}
          />

          {isAdmin && (
            <ContentProtectionSettingsSection
              open={openAccordionSections['content-protection']}
              onToggle={handleToggleAccordionSection}
              searchQuery={settingsFilter.queries[0] || ''}
              refreshKey={contentProtectionRefreshKey}
              savedTypesafeKey={settings?.typesafe_api_key ?? ''}
              savedOpenRouterKey={settings?.openrouter_api_key ?? ''}
              onTypesafeKeySaved={(apiKey) => {
                setSettings((current) =>
                  current ? { ...current, typesafe_api_key: apiKey } : current,
                );
              }}
              onOpenRouterKeySaved={(apiKey) => {
                setFormData((current) => ({ ...current, openrouter_api_key: apiKey }));
                setSettings((current) =>
                  current ? { ...current, openrouter_api_key: apiKey } : current,
                );
              }}
            />
          )}

          <McpSettingsSection
            open={openAccordionSections.mcp}
            onToggle={handleToggleAccordionSection}
            formData={formData}
            settings={settings}
            setFormData={setFormData}
            ldapConfigured={ldapConfigured}
            ldapDiscoveredGroups={ldapDiscoveredGroups}
            showMcpPassword={showMcpPassword}
            setShowMcpPassword={setShowMcpPassword}
            mcpError={mcpError}
            setMcpError={setMcpError}
            mcpSaving={mcpSaving}
            handleSaveMcp={handleSaveMcp}
            setShowMcpRoutesPanel={setShowMcpRoutesPanel}
            toast={toast}
            generateMcpClientId={generateMcpClientId}
            generateMcpSecret={generateMcpSecret}
          />

          {/* User Space */}
          <SettingsAccordionSection
            id="userspace"
            title="User Space"
            open={openAccordionSections.userspace}
            onToggle={handleToggleAccordionSection}
          >
            <fieldset id="setting-userspace">
              <legend>User Space</legend>
              <p className="fieldset-help">
                Configure shared User Space runtime behavior, workspace support settings, and code
                index maintenance.
              </p>
              {isAdmin && (
                <MasterToggle
                  settingId="setting-userspace_generation_enabled"
                  inputId="userspace-generation-enabled"
                  label="Enable User Space AI generation"
                  checked={formData.userspace_generation_enabled !== false}
                  onChange={(checked) =>
                    setFormData((current) => ({
                      ...current,
                      userspace_generation_enabled: checked,
                    }))
                  }
                  help={
                    formData.userspace_generation_enabled !== false
                      ? 'Enable workspace agents and build tasks by default. Configure exceptions in Users > User policies. External development harnesses, runtime, files, and previews remain available independently.'
                      : 'Disable workspace agents and build tasks by default. Configure enabled exceptions in Users > User policies. External development harnesses, runtime, files, and previews remain available.'
                  }
                />
              )}
              {userspaceConfigurationVisible && (
                <div className="form-group" id="setting-userspace-build-model">
                  <label>Builder Model</label>
                  <ModelSelector
                    models={filteredChatModels}
                    selectedModelId={formData.userspace_build_model ?? ''}
                    onModelChange={(selectedValue) =>
                      setFormData({ ...formData, userspace_build_model: selectedValue || null })
                    }
                    getModelSelectionKey={toScopedModelIdentifier}
                    disabled={chatModelsLoading || filteredChatModels.length === 0}
                    loading={chatModelsLoading}
                    placeholder="Use normal model defaults"
                    variant="full"
                    triggerClassName="settings-control-height"
                  />
                  <p className="field-help">
                    Optional model for new User Space build tasks. It uses the live allowed model
                    catalog.
                  </p>
                </div>
              )}
              {isAdmin && <ObjectStorageSettings ref={objectStorageSettingsRef} />}

              <div id="userspace-management-columns" className="settings-userspace-management-grid">
                <div id="userspace-global-env-settings">
                  <h4 style={{ margin: '0 0 8px' }}>Global Environment Variables</h4>
                  <div className="form-group" id="setting-global-environment-variables">
                    <button
                      type="button"
                      className="btn btn-secondary"
                      onClick={() => {
                        void handleOpenGlobalEnvVarsModal();
                      }}
                    >
                      Manage Global Env Vars
                    </button>
                  </div>
                  <p className="field-help">
                    Define admin-managed environment variables that are inherited by every
                    workspace.
                  </p>
                </div>

                <div id="userspace-preview-sandbox-settings">
                  <h4 style={{ margin: '0 0 8px' }}>Preview Sandbox</h4>
                  <div className="form-group">
                    <button
                      type="button"
                      className="btn btn-secondary"
                      onClick={() => setShowSandboxModal(true)}
                    >
                      Configure Sandbox Flags
                    </button>
                  </div>
                  <p className="field-help">
                    Control which HTML iframe sandbox flags are granted to User Space previews. Chat
                    HTML components built by the assistant use the same flags, except
                    allow-same-origin and top-navigation flags, which are always withheld for
                    in-chat components.
                  </p>
                </div>

                <div id="userspace-code-index-settings">
                  <h4 style={{ margin: '0 0 8px' }}>Workspace Code Indexes</h4>
                  <div className="form-group">
                    <button
                      type="button"
                      className="btn btn-secondary"
                      onClick={() => setShowCodeIndexesModal(true)}
                    >
                      Manage Code Indexes
                    </button>
                  </div>
                  <p className="field-help">
                    Inspect and manage per-workspace code indexes used by User Space agents.
                  </p>
                </div>
              </div>

              <details className="settings-advanced-block" id="setting-userspace_advanced">
                <summary className="settings-advanced-summary">Advanced Settings</summary>

                <div className="form-group">
                  <label>Workspace Duplication Defaults</label>
                  <p className="field-help" style={{ marginTop: 0 }}>
                    Control what the hover-duplicate action copies into the new workspace when no
                    per-duplicate override is provided.
                  </p>
                  <label
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: '0.5rem',
                      marginBottom: '0.5rem',
                    }}
                  >
                    <input
                      type="checkbox"
                      checked={
                        formData.userspace_duplicate_copy_files_default ??
                        settings?.userspace_duplicate_copy_files_default ??
                        true
                      }
                      onChange={(event) =>
                        setFormData({
                          ...formData,
                          userspace_duplicate_copy_files_default: event.target.checked,
                        })
                      }
                    />
                    Copy workspace files by default
                  </label>
                  <label style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                    <input
                      type="checkbox"
                      checked={
                        formData.userspace_duplicate_copy_metadata_default ??
                        settings?.userspace_duplicate_copy_metadata_default ??
                        true
                      }
                      onChange={(event) =>
                        setFormData({
                          ...formData,
                          userspace_duplicate_copy_metadata_default: event.target.checked,
                        })
                      }
                    />
                    Copy metadata by default (description, SQLite mode, tool selections, env vars
                    when accessible)
                  </label>
                  <label
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: '0.5rem',
                      marginTop: '0.5rem',
                    }}
                  >
                    <input
                      type="checkbox"
                      checked={
                        formData.userspace_duplicate_copy_chats_default ??
                        settings?.userspace_duplicate_copy_chats_default ??
                        false
                      }
                      onChange={(event) =>
                        setFormData({
                          ...formData,
                          userspace_duplicate_copy_chats_default: event.target.checked,
                        })
                      }
                    />
                    Copy chats by default
                  </label>
                  <label
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: '0.5rem',
                      marginTop: '0.5rem',
                    }}
                  >
                    <input
                      type="checkbox"
                      checked={
                        formData.userspace_duplicate_copy_mounts_default ??
                        settings?.userspace_duplicate_copy_mounts_default ??
                        false
                      }
                      onChange={(event) =>
                        setFormData({
                          ...formData,
                          userspace_duplicate_copy_mounts_default: event.target.checked,
                        })
                      }
                    />
                    Copy mounts by default
                  </label>
                  <p className="field-help">
                    Disable metadata copy to create a copy with the source files but fresh workspace
                    settings. Chat and mount defaults are off by default.
                  </p>
                </div>

                <div className="form-row">
                  <div className="form-group" style={{ flex: 1 }}>
                    <label>Mount Auto-Sync Interval</label>
                    <p className="field-help" style={{ marginTop: 0 }}>
                      Global default used by SSH, OneDrive, and Google Drive workspace mounts when
                      no mount source or workspace mount override is set.
                    </p>
                    {(() => {
                      const currentVal =
                        formData.userspace_mount_sync_interval_seconds ??
                        settings?.userspace_mount_sync_interval_seconds ??
                        MOUNT_SYNC_DEFAULT_SECONDS;

                      return (
                        <>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
                            <input
                              type="range"
                              min="0"
                              max="100"
                              step="1"
                              style={{ flex: 1 }}
                              value={mountSyncIntervalToSlider(currentVal)}
                              onChange={(e) => {
                                const slider = parseInt(e.target.value, 10);
                                setFormData({
                                  ...formData,
                                  userspace_mount_sync_interval_seconds:
                                    sliderToMountSyncInterval(slider),
                                });
                              }}
                            />
                            <span
                              style={{
                                minWidth: '64px',
                                textAlign: 'right',
                                fontFamily: 'var(--font-mono)',
                              }}
                            >
                              {formatMountSyncInterval(currentVal)}
                            </span>
                          </div>
                          <ScheduleStartTimeInput
                            enabled={currentVal > 0}
                            startMinute={
                              formData.userspace_mount_sync_start_minute ??
                              settings?.userspace_mount_sync_start_minute ??
                              null
                            }
                            timezone={
                              formData.userspace_mount_sync_timezone ??
                              settings?.userspace_mount_sync_timezone ??
                              null
                            }
                            onStartMinuteChange={(value) =>
                              setFormData({ ...formData, userspace_mount_sync_start_minute: value })
                            }
                            onTimezoneChange={(value) =>
                              setFormData({ ...formData, userspace_mount_sync_timezone: value })
                            }
                            label="Start Time"
                            style={{ marginTop: 10 }}
                          />
                          <p className="field-help">
                            Range: 1 second to 30 days. Local workspace file changes still wake
                            eligible mounts immediately.
                          </p>
                        </>
                      );
                    })()}
                  </div>

                  <div className="form-group" style={{ flex: 1 }}>
                    <label>Stale Branch Threshold</label>
                    <p className="field-help" style={{ marginTop: 0 }}>
                      Branches that fall behind the active head by this many snapshots are hidden
                      from the timeline.
                    </p>
                    {(() => {
                      const sliderMin = 10;
                      const sliderMax = 500;
                      const currentVal = formData.snapshot_stale_branch_threshold ?? 50;
                      const isAll = currentVal === 0;

                      return (
                        <>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
                            <input
                              type="range"
                              min="0"
                              max="100"
                              step="1"
                              style={{ flex: 1 }}
                              value={(() => {
                                if (isAll) return 100;
                                const scale = Math.log(sliderMax / sliderMin);
                                return Math.max(
                                  0,
                                  Math.min(
                                    99,
                                    Math.round((Math.log(currentVal / sliderMin) / scale) * 99),
                                  ),
                                );
                              })()}
                              onChange={(e) => {
                                const slider = parseInt(e.target.value, 10);
                                let val: number;
                                if (slider >= 100) {
                                  val = 0; // "All" sentinel
                                } else {
                                  const scale = Math.log(sliderMax / sliderMin);
                                  val = Math.max(
                                    sliderMin,
                                    Math.round(sliderMin * Math.exp((slider / 99) * scale)),
                                  );
                                }
                                setFormData({ ...formData, snapshot_stale_branch_threshold: val });
                              }}
                            />
                            <span
                              style={{
                                minWidth: '48px',
                                textAlign: 'right',
                                fontFamily: 'var(--font-mono)',
                              }}
                            >
                              {isAll ? 'All' : currentVal}
                            </span>
                          </div>
                          <p className="field-help">
                            Default: 50. Set to "All" to show every branch regardless of age.
                          </p>
                        </>
                      );
                    })()}
                  </div>

                  <div className="form-group" style={{ flex: 1 }}>
                    <label>SQLite Import Size Limit</label>
                    <p className="field-help" style={{ marginTop: 0 }}>
                      Maximum SQL dump upload accepted by the User Space SQLite import wizard.
                    </p>
                    {(() => {
                      const currentVal =
                        formData.userspace_sqlite_import_max_bytes ??
                        settings?.userspace_sqlite_import_max_bytes ??
                        SQLITE_IMPORT_DEFAULT_MAX_BYTES;

                      return (
                        <>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
                            <input
                              type="range"
                              min="0"
                              max="100"
                              step="1"
                              style={{ flex: 1 }}
                              value={sqliteImportBytesToSlider(currentVal)}
                              onChange={(e) => {
                                const slider = parseInt(e.target.value, 10);
                                setFormData({
                                  ...formData,
                                  userspace_sqlite_import_max_bytes:
                                    sliderToSqliteImportBytes(slider),
                                });
                              }}
                            />
                            <span
                              style={{
                                minWidth: '84px',
                                textAlign: 'right',
                                fontFamily: 'var(--font-mono)',
                              }}
                            >
                              {formatBytes(currentVal)}
                            </span>
                          </div>
                          <p className="field-help">
                            Range: 100 MB to 100 GB. Large imports are memory and disk intensive;
                            use higher caps only for trusted dumps on hosts with enough headroom.
                          </p>
                        </>
                      );
                    })()}
                  </div>

                  <div className="form-group" style={{ flex: 1 }}>
                    <label>HTTP Request Timeout</label>
                    <p className="field-help" style={{ marginTop: 0 }}>
                      Limits User Space live data, uploads and proxied HTTP requests. JSON-only MCP
                      calls reserve 10 seconds of this limit for cleanup. Streaming MCP calls and
                      terminal replays use the tool’s Max Timeout. WebSockets are excluded.
                    </p>
                    {(() => {
                      const currentVal =
                        formData.http_proxy_safe_timeout_seconds ??
                        settings?.http_proxy_safe_timeout_seconds ??
                        90;

                      return (
                        <>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
                            <input
                              type="range"
                              min="10"
                              max="300"
                              step="5"
                              style={{ flex: 1 }}
                              value={currentVal}
                              onChange={(e) =>
                                setFormData({
                                  ...formData,
                                  http_proxy_safe_timeout_seconds: parseInt(e.target.value, 10),
                                })
                              }
                            />
                            <span
                              style={{
                                minWidth: '52px',
                                textAlign: 'right',
                                fontFamily: 'var(--font-mono)',
                              }}
                            >
                              {currentVal}s
                            </span>
                          </div>
                          <p className="field-help">
                            Default: 90 seconds. Keep this below your load balancer, CDN, or
                            reverse-proxy upstream timeout so Ragtime can return structured timeout
                            guidance to the agent.
                          </p>
                        </>
                      );
                    })()}
                  </div>
                </div>

                <div className="form-row">
                  <div className="form-group" style={{ flex: 1 }}>
                    <label>Primitive Upload Size Limit</label>
                    <p className="field-help" style={{ marginTop: 0 }}>
                      Maximum upload accepted by same-origin User Space primitives for files,
                      objects, document previews, and archive extraction.
                    </p>
                    {(() => {
                      const currentVal =
                        formData.userspace_primitive_upload_max_bytes ??
                        settings?.userspace_primitive_upload_max_bytes ??
                        104857600;

                      return (
                        <>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
                            <input
                              type="range"
                              min="1048576"
                              max="1073741824"
                              step="1048576"
                              style={{ flex: 1 }}
                              value={currentVal}
                              onChange={(e) =>
                                setFormData({
                                  ...formData,
                                  userspace_primitive_upload_max_bytes: parseInt(
                                    e.target.value,
                                    10,
                                  ),
                                })
                              }
                            />
                            <span
                              style={{
                                minWidth: '84px',
                                textAlign: 'right',
                                fontFamily: 'var(--font-mono)',
                              }}
                            >
                              {formatBytes(currentVal)}
                            </span>
                          </div>
                          <p className="field-help">
                            Range: 1 MB to 1 GB. This is a platform resource cap; workspace editors
                            still choose their own app upload UI and storage pattern.
                          </p>
                        </>
                      );
                    })()}
                  </div>

                  <div className="form-group" style={{ flex: 1 }}>
                    <label>Primitive Archive File Limit</label>
                    <p className="field-help" style={{ marginTop: 0 }}>
                      Maximum number of files extracted from one User Space archive primitive
                      request.
                    </p>
                    {(() => {
                      const currentVal =
                        formData.userspace_primitive_archive_max_entries ??
                        settings?.userspace_primitive_archive_max_entries ??
                        500;

                      return (
                        <>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
                            <input
                              type="range"
                              min="1"
                              max="10000"
                              step="1"
                              style={{ flex: 1 }}
                              value={currentVal}
                              onChange={(e) =>
                                setFormData({
                                  ...formData,
                                  userspace_primitive_archive_max_entries: parseInt(
                                    e.target.value,
                                    10,
                                  ),
                                })
                              }
                            />
                            <span
                              style={{
                                minWidth: '72px',
                                textAlign: 'right',
                                fontFamily: 'var(--font-mono)',
                              }}
                            >
                              {currentVal.toLocaleString()}
                            </span>
                          </div>
                          <p className="field-help">
                            Default: 500. Higher values are useful for bulk support packages but can
                            create many workspace file-change events.
                          </p>
                        </>
                      );
                    })()}
                  </div>
                </div>

                <div className="form-row">
                  <div className="form-group" style={{ flex: 1 }}>
                    <label>User Space Code Index Debounce</label>
                    <p className="field-help" style={{ marginTop: 0 }}>
                      Delay after workspace file writes before scheduling a hidden code-index
                      update.
                    </p>
                    {(() => {
                      const currentVal =
                        formData.userspace_code_index_debounce_seconds ??
                        settings?.userspace_code_index_debounce_seconds ??
                        2;
                      return (
                        <>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
                            <input
                              type="range"
                              min="0"
                              max="100"
                              step="1"
                              style={{ flex: 1 }}
                              value={valueToZeroableLogSlider(currentVal, 1, 3600)}
                              onChange={(e) =>
                                setFormData({
                                  ...formData,
                                  userspace_code_index_debounce_seconds: zeroableLogSliderToValue(
                                    parseInt(e.target.value, 10),
                                    1,
                                    3600,
                                  ),
                                })
                              }
                            />
                            <input
                              type="number"
                              min="0"
                              max="3600"
                              step="1"
                              aria-label="User Space Code Index Debounce seconds"
                              value={currentVal}
                              onChange={(e) => {
                                const value = parseInt(e.target.value, 10);
                                if (Number.isFinite(value)) {
                                  setFormData({
                                    ...formData,
                                    userspace_code_index_debounce_seconds: value,
                                  });
                                }
                              }}
                              style={{
                                width: '96px',
                                textAlign: 'right',
                                fontFamily: 'var(--font-mono)',
                              }}
                            />
                          </div>
                          <p className="field-help">
                            Range: 0 to 3600 seconds. Default: 2 seconds.
                          </p>
                        </>
                      );
                    })()}
                  </div>

                  <div className="form-group" style={{ flex: 1 }}>
                    <label>User Space Code Index Reconcile Interval</label>
                    <p className="field-help" style={{ marginTop: 0 }}>
                      Background interval for recovering persisted dirty workspace code-index rows.
                    </p>
                    {(() => {
                      const currentVal =
                        formData.userspace_code_index_reconcile_interval_seconds ??
                        settings?.userspace_code_index_reconcile_interval_seconds ??
                        300;
                      return (
                        <>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
                            <input
                              type="range"
                              min="0"
                              max="100"
                              step="1"
                              style={{ flex: 1 }}
                              value={valueToLogSlider(currentVal, 10, 86400)}
                              onChange={(e) =>
                                setFormData({
                                  ...formData,
                                  userspace_code_index_reconcile_interval_seconds: logSliderToValue(
                                    parseInt(e.target.value, 10),
                                    10,
                                    86400,
                                  ),
                                })
                              }
                            />
                            <input
                              type="number"
                              min="10"
                              max="86400"
                              step="1"
                              aria-label="User Space Code Index Reconcile Interval seconds"
                              value={currentVal}
                              onChange={(e) => {
                                const value = parseInt(e.target.value, 10);
                                if (Number.isFinite(value)) {
                                  setFormData({
                                    ...formData,
                                    userspace_code_index_reconcile_interval_seconds: value,
                                  });
                                }
                              }}
                              style={{
                                width: '96px',
                                textAlign: 'right',
                                fontFamily: 'var(--font-mono)',
                              }}
                            />
                          </div>
                          <p className="field-help">
                            Range: 10 to 86400 seconds. Default: 300 seconds.
                          </p>
                        </>
                      );
                    })()}
                  </div>
                </div>

                <div className="form-row">
                  <div className="form-group" style={{ flex: 1 }}>
                    <label>User Space Code Index Max Attempts</label>
                    <p className="field-help" style={{ marginTop: 0 }}>
                      Retry cap for a dirty path before leaving its last error visible to admins.
                    </p>
                    {(() => {
                      const currentVal =
                        formData.userspace_code_index_max_attempts ??
                        settings?.userspace_code_index_max_attempts ??
                        3;
                      return (
                        <>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
                            <input
                              type="range"
                              min="1"
                              max="20"
                              step="1"
                              style={{ flex: 1 }}
                              value={currentVal}
                              onChange={(e) =>
                                setFormData({
                                  ...formData,
                                  userspace_code_index_max_attempts: parseInt(e.target.value, 10),
                                })
                              }
                            />
                            <input
                              type="number"
                              min="1"
                              max="20"
                              step="1"
                              aria-label="User Space Code Index Max Attempts"
                              value={currentVal}
                              onChange={(e) => {
                                const value = parseInt(e.target.value, 10);
                                if (Number.isFinite(value)) {
                                  setFormData({
                                    ...formData,
                                    userspace_code_index_max_attempts: value,
                                  });
                                }
                              }}
                              style={{
                                width: '72px',
                                textAlign: 'right',
                                fontFamily: 'var(--font-mono)',
                              }}
                            />
                          </div>
                          <p className="field-help">
                            Range: 1 to 20 attempts. Default: 3 attempts.
                          </p>
                        </>
                      );
                    })()}
                  </div>

                  <div className="form-group" style={{ flex: 1 }}>
                    <label>User Space Code Index Max Concurrency</label>
                    <p className="field-help" style={{ marginTop: 0 }}>
                      Maximum number of User Space code index jobs that may run at the same time.
                    </p>
                    {(() => {
                      const currentVal =
                        formData.userspace_code_index_max_concurrency ??
                        settings?.userspace_code_index_max_concurrency ??
                        1;
                      return (
                        <>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
                            <input
                              type="range"
                              min="1"
                              max="8"
                              step="1"
                              style={{ flex: 1 }}
                              value={currentVal}
                              onChange={(e) =>
                                setFormData({
                                  ...formData,
                                  userspace_code_index_max_concurrency: parseInt(
                                    e.target.value,
                                    10,
                                  ),
                                })
                              }
                            />
                            <input
                              type="number"
                              min="1"
                              max="8"
                              step="1"
                              aria-label="User Space Code Index Max Concurrency"
                              value={currentVal}
                              onChange={(e) => {
                                const value = parseInt(e.target.value, 10);
                                if (Number.isFinite(value)) {
                                  setFormData({
                                    ...formData,
                                    userspace_code_index_max_concurrency: value,
                                  });
                                }
                              }}
                              style={{
                                width: '72px',
                                textAlign: 'right',
                                fontFamily: 'var(--font-mono)',
                              }}
                            />
                          </div>
                          <p className="field-help">Range: 1 to 8. Default: 1.</p>
                        </>
                      );
                    })()}
                  </div>
                </div>
              </details>

              <div className="form-actions">
                <button
                  type="button"
                  className="btn"
                  onClick={handleSaveStaleBranchThreshold}
                  disabled={staleBranchSaving}
                >
                  {staleBranchSaving ? 'Saving...' : 'Save User Space Settings'}
                </button>
              </div>
            </fieldset>
          </SettingsAccordionSection>

          {/* LLM Providers */}
          <SettingsAccordionSection
            id="llm-providers"
            title="LLM Providers"
            open={openAccordionSections['llm-providers']}
            onToggle={handleToggleAccordionSection}
            status={llmProviderStatus}
          >
            <fieldset>
              <legend>LLM Providers</legend>
              <p className="fieldset-help">
                Configure the language model used for answering questions and tool calls.
              </p>

              <div className="form-group" id="setting-llm_provider">
                <label>Provider</label>
                <div className="input-with-button input-with-actions">
                  <select
                    value={formData.llm_provider || 'openai'}
                    onChange={(e) => {
                      const newProvider = e.target.value as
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
                      setFormData({
                        ...formData,
                        llm_provider: newProvider,
                        llm_model:
                          newProvider === 'anthropic' ? '' : newProvider === 'ollama' ? '' : '',
                      });
                      // Reset LLM models when switching providers
                      resetLlmModelsState();
                      if (newProvider !== 'ollama') {
                        resetLlmOllamaState();
                      }

                      if (
                        newProvider === 'github_copilot' &&
                        ((copilotAuthMode === 'oauth' &&
                          (copilotAuthStatus?.connected || settings?.has_github_copilot_auth)) ||
                          (copilotAuthMode === 'pat' && hasCopilotPatToken))
                      ) {
                        void fetchCopilotModels(true);
                      }
                      if (
                        newProvider === 'openai_codex' &&
                        (openAiCodexAuthStatus?.connected || settings?.has_openai_codex_auth)
                      ) {
                        void fetchOpenAiCodexModels(true);
                      }
                      if (newProvider === 'claude_code' && claudeCodeConfigured) {
                        void fetchClaudeCodeModels(true);
                      }
                    }}
                  >
                    <option value="openai">OpenAI</option>
                    <option value="anthropic">Anthropic</option>
                    <option value="openrouter">OpenRouter</option>
                    <option value="ollama">Ollama</option>
                    <option value="llama_cpp">llama.cpp</option>
                    <option value="lmstudio">LM Studio</option>
                    <option value="omlx">oMLX</option>
                    <option value="openai_compatible">OpenAI-compatible</option>
                    <option value="github_copilot">GitHub Copilot</option>
                    <option value="openai_codex">OpenAI Codex</option>
                    <option value="claude_code">Claude Code (Pro/Max)</option>
                  </select>
                  {embeddingProviderForLlmCopy && (
                    <button
                      type="button"
                      className="btn btn-test"
                      onClick={() => copyEmbeddingProviderToLlm(embeddingProviderForLlmCopy)}
                    >
                      Use Embedding Provider
                    </button>
                  )}
                </div>
              </div>

              {/* Ollama LLM Server Connection - only show when Ollama is selected */}
              {formData.llm_provider === 'ollama' && (
                <>
                  <OllamaConnectionForm
                    protocol={formData.llm_ollama_protocol || 'http'}
                    host={formData.llm_ollama_host || ''}
                    port={formData.llm_ollama_port || DEFAULT_OLLAMA_PORT}
                    model={formData.llm_model || ''}
                    connected={llmOllamaConnected}
                    connecting={llmOllamaConnecting}
                    error={llmOllamaError}
                    models={llmOllamaModels}
                    modelLabel="Model"
                    modelPlaceholder=""
                    connectedHelpText="Select an LLM from your Ollama server."
                    disconnectedHelpText='Click "Fetch Models" to see available models, or enter manually.'
                    onProtocolChange={(protocol) => {
                      setFormData({ ...formData, llm_ollama_protocol: protocol });
                      resetLlmOllamaState();
                    }}
                    onHostChange={(host) => {
                      setFormData({ ...formData, llm_ollama_host: host });
                      resetLlmOllamaState();
                    }}
                    onPortChange={(port) => {
                      setFormData({ ...formData, llm_ollama_port: port });
                      resetLlmOllamaState();
                    }}
                    onModelChange={(model) => setFormData({ ...formData, llm_model: model })}
                    onFetchModels={() =>
                      testLlmOllamaConnection(
                        formData.llm_ollama_protocol || 'http',
                        formData.llm_ollama_host || 'localhost',
                        formData.llm_ollama_port || DEFAULT_OLLAMA_PORT,
                      )
                    }
                  />
                </>
              )}

              {formData.llm_provider === 'llama_cpp' && (
                <>
                  <OllamaConnectionForm
                    protocol={formData.llm_llama_cpp_protocol || DEFAULT_LLAMA_CPP_PROTOCOL}
                    host={formData.llm_llama_cpp_host || ''}
                    port={formData.llm_llama_cpp_port ?? ''}
                    model={formData.llm_model || ''}
                    connected={llmModelsLoaded && formData.llm_provider === 'llama_cpp'}
                    connecting={llmModelsFetching}
                    error={formData.llm_provider === 'llama_cpp' ? llmModelsError : null}
                    models={llmModels.map((m) => ({
                      id: m.id,
                      name: m.name,
                      context_limit: m.context_limit ?? undefined,
                    }))}
                    providerLabel="llama.cpp"
                    defaultPort={DEFAULT_LLAMA_CPP_CHAT_PORT}
                    hostPlaceholder={DEFAULT_LLAMA_CPP_HOST}
                    modelLabel="Model"
                    modelPlaceholder="my-chat-model"
                    connectedHelpText="Select a model from your llama.cpp server."
                    disconnectedHelpText='Click "Fetch Models" to discover the active llama.cpp model, or enter its alias manually.'
                    onProtocolChange={(protocol) => {
                      setFormData({ ...formData, llm_llama_cpp_protocol: protocol });
                      resetLlmModelsState();
                    }}
                    onHostChange={(host) => {
                      setFormData({ ...formData, llm_llama_cpp_host: host });
                      resetLlmModelsState();
                    }}
                    onPortChange={(port) => {
                      setFormData({ ...formData, llm_llama_cpp_port: port });
                      resetLlmModelsState();
                    }}
                    onModelChange={(model) => setFormData({ ...formData, llm_model: model })}
                    onFetchModels={fetchLlamaCppLlmModels}
                  />
                  <p className="field-help">
                    llama.cpp does not support load/unload over its HTTP API. Start the llama.cpp
                    server with the desired model already loaded (for example,{' '}
                    <code>llama-server -m model.gguf</code>); Ragtime will use whichever model the
                    server is currently serving.
                  </p>
                </>
              )}

              {formData.llm_provider === 'lmstudio' && (
                <>
                  <div className="form-group">
                    <label>LM Studio API Key</label>
                    <input
                      type="password"
                      value={formData.lmstudio_api_key || ''}
                      onChange={(e) =>
                        setFormData({ ...formData, lmstudio_api_key: e.target.value })
                      }
                      placeholder="sk-lm-... (optional)"
                      autoComplete="off"
                    />
                    <p className="field-help">
                      Optional. Leave blank if LM Studio is running without authentication.
                    </p>
                  </div>
                  <OllamaConnectionForm
                    protocol={formData.llm_lmstudio_protocol || DEFAULT_LMSTUDIO_PROTOCOL}
                    host={formData.llm_lmstudio_host || ''}
                    port={formData.llm_lmstudio_port ?? ''}
                    model={formData.llm_model || ''}
                    connected={llmModelsLoaded && formData.llm_provider === 'lmstudio'}
                    connecting={llmModelsFetching}
                    error={formData.llm_provider === 'lmstudio' ? llmModelsError : null}
                    models={llmModels.map((m) => ({
                      id: m.id,
                      name: m.name,
                      context_limit: m.context_limit ?? undefined,
                      loaded: m.loaded,
                    }))}
                    providerLabel="LM Studio"
                    defaultPort={DEFAULT_LMSTUDIO_PORT}
                    hostPlaceholder={DEFAULT_LMSTUDIO_HOST}
                    modelLabel="Model"
                    modelPlaceholder="gemma-4-31b-it-mlx"
                    connectedHelpText="Select a chat-capable model from LM Studio."
                    disconnectedHelpText='Click "Fetch Models" to discover LM Studio models, or enter a model key manually.'
                    onProtocolChange={(protocol) => {
                      setFormData({ ...formData, llm_lmstudio_protocol: protocol });
                      resetLlmModelsState();
                    }}
                    onHostChange={(host) => {
                      setFormData({ ...formData, llm_lmstudio_host: host });
                      resetLlmModelsState();
                    }}
                    onPortChange={(port) => {
                      setFormData({ ...formData, llm_lmstudio_port: port });
                      resetLlmModelsState();
                    }}
                    onModelChange={(model) => setFormData({ ...formData, llm_model: model })}
                    onFetchModels={fetchLmstudioLlmModels}
                    modelAction={(() => {
                      const selected = llmModels.find((m) => m.id === formData.llm_model);
                      const isLoaded = !!(
                        selected?.loaded ||
                        (selected?.loaded_instances && selected.loaded_instances.length > 0)
                      );
                      if (!formData.llm_model) {
                        return (
                          <button type="button" className="btn btn-test" disabled>
                            Load Selected
                          </button>
                        );
                      }
                      return isLoaded ? (
                        <button
                          type="button"
                          className="btn btn-test"
                          onClick={() => unloadSelectedLmstudioModel('llm')}
                          disabled={lmstudioModelActionLoading}
                        >
                          Unload Selected
                        </button>
                      ) : (
                        <button
                          type="button"
                          className="btn btn-test"
                          onClick={() => loadSelectedLmstudioModel('llm')}
                          disabled={lmstudioModelActionLoading}
                        >
                          Load Selected
                        </button>
                      );
                    })()}
                  />
                </>
              )}

              {formData.llm_provider === 'omlx' && (
                <>
                  <div className="form-group">
                    <label>oMLX API Key</label>
                    <input
                      type="password"
                      value={formData.omlx_api_key || ''}
                      onChange={(e) => setFormData({ ...formData, omlx_api_key: e.target.value })}
                      placeholder="optional"
                      autoComplete="off"
                    />
                    <p className="field-help">
                      Optional. Leave blank if oMLX is running without authentication.
                    </p>
                  </div>
                  <OllamaConnectionForm
                    protocol={formData.llm_omlx_protocol || DEFAULT_OMLX_PROTOCOL}
                    host={formData.llm_omlx_host || ''}
                    port={formData.llm_omlx_port ?? ''}
                    model={formData.llm_model || ''}
                    connected={llmModelsLoaded && formData.llm_provider === 'omlx'}
                    connecting={llmModelsFetching}
                    error={formData.llm_provider === 'omlx' ? llmModelsError : null}
                    models={llmModels.map((m) => ({
                      id: m.id,
                      name: m.name,
                      context_limit: m.context_limit ?? undefined,
                    }))}
                    providerLabel="oMLX"
                    defaultPort={DEFAULT_OMLX_PORT}
                    hostPlaceholder={DEFAULT_OMLX_HOST}
                    modelLabel="Model"
                    modelPlaceholder="qwen3-coder-next-8bit"
                    connectedHelpText="Select a model from oMLX."
                    disconnectedHelpText='Click "Fetch Models" to discover oMLX models, or enter a model id manually.'
                    onProtocolChange={(protocol) => {
                      setFormData({ ...formData, llm_omlx_protocol: protocol });
                      resetLlmModelsState();
                    }}
                    onHostChange={(host) => {
                      setFormData({ ...formData, llm_omlx_host: host });
                      resetLlmModelsState();
                    }}
                    onPortChange={(port) => {
                      setFormData({ ...formData, llm_omlx_port: port });
                      resetLlmModelsState();
                    }}
                    onModelChange={(model) => setFormData({ ...formData, llm_model: model })}
                    onFetchModels={fetchOmlxLlmModels}
                  />
                  <p className="field-help">
                    oMLX manages model loading in its own admin UI and serves selected models
                    through its OpenAI-compatible API.
                  </p>
                </>
              )}

              {formData.llm_provider === 'openai_compatible' && (
                <div
                  id="llm-provider-config-openai-compatible"
                  data-settings-provider="openai-compatible"
                >
                  <div className="form-row openai-compatible-form-row">
                    <div className="form-group" id="setting-openai-compatible-provider-name">
                      <label htmlFor="openai-compatible-provider-name">Provider Name</label>
                      <input
                        id="openai-compatible-provider-name"
                        type="text"
                        value={formData.openai_compatible_provider_name || ''}
                        onChange={(event) =>
                          setFormData({
                            ...formData,
                            openai_compatible_provider_name: event.target.value,
                          })
                        }
                        placeholder="e.g. Azure OpenAI, My LLM Gateway"
                        autoComplete="off"
                        maxLength={80}
                        aria-describedby="openai-compatible-provider-name-help"
                      />
                      <p id="openai-compatible-provider-name-help" className="field-help">
                        Display name shown in the model picker. Does not change the provider
                        identifier.
                      </p>
                    </div>
                    <div className="form-group" id="setting-openai-compatible-base-url">
                      <label htmlFor="openai-compatible-base-url">Base URL</label>
                      <input
                        id="openai-compatible-base-url"
                        type="url"
                        value={formData.openai_compatible_base_url || ''}
                        onChange={(event) => {
                          const nextBaseUrl = event.target.value;
                          const rootChanged =
                            normalizeCompatibleBaseUrl(nextBaseUrl) !==
                            normalizeCompatibleBaseUrl(formData.openai_compatible_base_url);
                          setFormData({
                            ...formData,
                            openai_compatible_base_url: nextBaseUrl,
                            // Do not forward a credential loaded for a different endpoint.
                            openai_compatible_api_key:
                              rootChanged &&
                              formData.openai_compatible_api_key === openAiCompatibleLoadedKey
                                ? ''
                                : formData.openai_compatible_api_key,
                          });
                          if (rootChanged) {
                            resetLlmModelsState();
                            resetEmbeddingModelsState();
                          }
                        }}
                        placeholder="https://your-endpoint/v1"
                        autoComplete="off"
                        aria-describedby="openai-compatible-base-url-help"
                      />
                      <p id="openai-compatible-base-url-help" className="field-help">
                        Full API root URL including any path prefix, for example{' '}
                        <code>https://api.example.com/v1</code>. The trailing slash is optional.
                      </p>
                    </div>
                  </div>
                  <div className="form-row openai-compatible-form-row">
                    <div className="form-group" id="setting-openai-compatible-api-key">
                      <label htmlFor="openai-compatible-api-key">API Key</label>
                      <input
                        id="openai-compatible-api-key"
                        type="password"
                        value={formData.openai_compatible_api_key || ''}
                        onChange={(event) => {
                          setFormData({
                            ...formData,
                            openai_compatible_api_key: event.target.value,
                          });
                          setOpenAiCompatibleLoadedKey('');
                          resetLlmModelsState();
                          resetEmbeddingModelsState();
                        }}
                        placeholder="sk-... (optional)"
                        autoComplete="off"
                      />
                      <p className="field-help">
                        Leave blank if the endpoint does not require authentication.
                      </p>
                      {formData.openai_compatible_api_key &&
                        (window.location.protocol === 'http:' ||
                          formData.openai_compatible_base_url?.trim().startsWith('http://')) && (
                          <p className="field-help" style={{ color: 'var(--color-warning)' }}>
                            Warning: API keys are transmitted in plaintext over HTTP.
                          </p>
                        )}
                    </div>
                    <div className="form-group" id="setting-openai-compatible-catalog-provider">
                      <label htmlFor="openai-compatible-catalog-provider">Catalog reference</label>
                      <select
                        id="openai-compatible-catalog-provider"
                        value={formData.openai_compatible_catalog_provider || ''}
                        disabled={modelCatalogProvidersLoading}
                        aria-busy={modelCatalogProvidersLoading}
                        onChange={(event) => {
                          setFormData({
                            ...formData,
                            openai_compatible_catalog_provider: event.target.value,
                          });
                          resetLlmModelsState();
                        }}
                      >
                        <option value="">No catalog reference</option>
                        {modelCatalogProviders.map((provider) => (
                          <option key={provider.id} value={provider.id}>
                            {provider.name} ({provider.id})
                          </option>
                        ))}
                      </select>
                      {modelCatalogProvidersLoading && (
                        <p className="field-help" aria-live="polite">
                          Loading catalog references...
                        </p>
                      )}
                      <p className="field-help">
                        Optional models.dev metadata reference. This does not prove this endpoint
                        supports a catalog model.
                      </p>
                      {modelCatalogProvidersError && (
                        <>
                          <p className="field-error" role="alert">
                            {modelCatalogProvidersError}
                          </p>
                          <button
                            type="button"
                            className="btn btn-test"
                            onClick={() => void loadModelCatalogProviders()}
                            disabled={modelCatalogProvidersLoading}
                          >
                            Retry catalog
                          </button>
                        </>
                      )}
                    </div>
                  </div>
                  <div className="form-group" id="setting-openai-compatible-model">
                    <label htmlFor="openai-compatible-model">Model</label>
                    <div className="input-with-button">
                      <input
                        id="openai-compatible-model"
                        type="text"
                        value={formData.llm_model || ''}
                        onChange={(event) =>
                          setFormData({ ...formData, llm_model: event.target.value })
                        }
                        placeholder="model-id"
                        autoComplete="off"
                        aria-describedby="openai-compatible-model-help"
                      />
                      <button
                        type="button"
                        className={`btn btn-test${llmModelsLoaded && formData.llm_provider === 'openai_compatible' ? ' btn-connected' : ''}`}
                        onClick={() =>
                          fetchLlmModels(
                            'openai_compatible',
                            formData.openai_compatible_api_key || '',
                            {
                              baseUrl: formData.openai_compatible_base_url,
                              providerName:
                                formData.openai_compatible_provider_name?.trim() ||
                                'OpenAI-compatible',
                              catalogProvider: formData.openai_compatible_catalog_provider || '',
                              modelLimits: formData.openai_compatible_model_limits || {},
                              userTriggered: true,
                            },
                          )
                        }
                        disabled={llmModelsFetching || !formData.openai_compatible_base_url?.trim()}
                      >
                        {llmModelsFetching
                          ? 'Fetching...'
                          : llmModelsLoaded
                            ? 'Loaded'
                            : 'Fetch Models'}
                      </button>
                    </div>
                    {llmModelsError && (
                      <p className="field-error" role="alert">
                        {llmModelsError}
                      </p>
                    )}
                    <p id="openai-compatible-model-help" className="field-help">
                      Enter a model ID manually or fetch models. Saving this LLM configuration
                      enables the selected model when a chat allowlist is in use.{' '}
                      <button
                        type="button"
                        className="btn-link"
                        onClick={() => void openModelFilterModal()}
                      >
                        Manage allowed models
                      </button>
                    </p>
                    {compatibleSelectedModelExcluded && (
                      <button
                        type="button"
                        className="btn btn-secondary"
                        onClick={() => handleSaveLlm(true)}
                        disabled={llmSaving}
                      >
                        Enable selected model and save
                      </button>
                    )}
                    {llmModelsLoaded && llmModels.length === 0 && (
                      <p className="field-error" role="alert">
                        No models returned. Enter a model ID manually.
                      </p>
                    )}
                    {llmModels.length > 0 && (
                      <ModelSelector
                        models={llmModels.map((model) => {
                          const providerLabel =
                            formData.openai_compatible_provider_name?.trim() || 'OpenAI-compatible';
                          const modelLabel = model.display_name || model.name || model.id;
                          return {
                            ...model,
                            provider: 'openai_compatible' as const,
                            group: providerLabel,
                            host_provider_label: providerLabel,
                            selector_label: `${modelLabel} (${providerLabel})`,
                          };
                        })}
                        selectedModelId={formData.llm_model || ''}
                        onModelChange={(model) => setFormData({ ...formData, llm_model: model })}
                        variant="full"
                      />
                    )}
                  </div>
                  {(() => {
                    const selectedModel = llmModels.find(
                      (model) => model.id === formData.llm_model,
                    );
                    if (!formData.llm_model) return null;
                    const overrides = formData.openai_compatible_model_limits || {};
                    const override = overrides[formData.llm_model] || {};
                    const updateOverride = (
                      field: 'context_limit' | 'max_output_tokens',
                      value: string,
                    ) => {
                      const parsed = value === '' ? null : Number(value);
                      if (parsed !== null && (!Number.isInteger(parsed) || parsed <= 0)) return;
                      const next = {
                        ...overrides,
                        [formData.llm_model!]: { ...override, [field]: parsed },
                      };
                      if (
                        !next[formData.llm_model!].context_limit &&
                        !next[formData.llm_model!].max_output_tokens
                      ) {
                        delete next[formData.llm_model!];
                      }
                      setFormData({ ...formData, openai_compatible_model_limits: next });
                    };
                    // When no override exists, only use selectedModel value if source is not 'configured'
                    const hasConfiguredContextSource =
                      !override.context_limit &&
                      selectedModel?.context_limit_source === 'configured';
                    const contextLimit = hasConfiguredContextSource
                      ? null
                      : (override.context_limit ?? selectedModel?.context_limit);
                    const contextSource = override.context_limit
                      ? 'configured'
                      : hasConfiguredContextSource
                        ? null
                        : selectedModel?.context_limit_source;

                    const hasConfiguredOutputSource =
                      !override.max_output_tokens &&
                      selectedModel?.output_limit_source === 'configured';
                    const outputLimit = hasConfiguredOutputSource
                      ? null
                      : (override.max_output_tokens ?? selectedModel?.max_output_tokens);
                    const outputSource = override.max_output_tokens
                      ? 'configured'
                      : hasConfiguredOutputSource
                        ? null
                        : selectedModel?.output_limit_source;
                    const hasLoadedSelectedModel = llmModelsLoaded && Boolean(selectedModel);
                    return (
                      <details
                        className="settings-advanced-block"
                        id="openai-compatible-model-limits"
                      >
                        <summary className="settings-advanced-summary">
                          Advanced model limits
                        </summary>
                        <div className="form-group">
                          <p className="field-help">
                            Context:{' '}
                            {contextLimit
                              ? `${contextLimit} (${contextSource || 'unknown source'})`
                              : 'Unknown — configure before chat.'}{' '}
                            Output:{' '}
                            {outputLimit
                              ? `${outputLimit} (${outputSource || 'unknown source'})`
                              : 'Unknown — configured response budget applies.'}
                          </p>
                          {!contextLimit && (
                            <p className="field-help">
                              {hasLoadedSelectedModel
                                ? 'The endpoint did not report a context limit. Configure a documented limit or select a matching catalog reference.'
                                : 'Fetch models to discover limits, or enter a documented limit.'}
                            </p>
                          )}
                        </div>
                        <div className="form-row openai-compatible-form-row">
                          <div className="form-group">
                            <label htmlFor="openai-compatible-context-limit">Context limit</label>
                            <input
                              id="openai-compatible-context-limit"
                              type="number"
                              min="1"
                              step="1"
                              value={override.context_limit ?? ''}
                              onChange={(event) =>
                                updateOverride('context_limit', event.target.value)
                              }
                              placeholder="Required when unknown"
                            />
                          </div>
                          <div className="form-group">
                            <label htmlFor="openai-compatible-output-limit">
                              Maximum output tokens
                            </label>
                            <input
                              id="openai-compatible-output-limit"
                              type="number"
                              min="1"
                              step="1"
                              value={override.max_output_tokens ?? ''}
                              onChange={(event) =>
                                updateOverride('max_output_tokens', event.target.value)
                              }
                              placeholder="Optional"
                            />
                          </div>
                        </div>
                      </details>
                    );
                  })()}
                </div>
              )}

              {/* API Key - show appropriate one based on provider */}
              {formData.llm_provider === 'openai' || !formData.llm_provider ? (
                <div className="form-group">
                  <label>OpenAI API Key</label>
                  <div className="input-with-button">
                    <input
                      type="password"
                      value={formData.openai_api_key || ''}
                      onChange={(e) => {
                        setFormData({ ...formData, openai_api_key: e.target.value });
                        // Reset models when API key changes
                        resetLlmModelsState();
                        // Also reset embedding models since they use the same key
                        resetEmbeddingModelsState();
                      }}
                      placeholder="sk-..."
                    />
                    <button
                      type="button"
                      className={`btn btn-test ${llmModelsLoaded && formData.llm_provider === 'openai' ? 'btn-connected' : ''}`}
                      onClick={() => fetchLlmModels('openai', formData.openai_api_key || '')}
                      disabled={llmModelsFetching || !formData.openai_api_key}
                    >
                      {llmModelsFetching
                        ? 'Fetching...'
                        : llmModelsLoaded && formData.llm_provider === 'openai'
                          ? 'Loaded'
                          : 'Fetch Models'}
                    </button>
                  </div>
                  {llmModelsError && formData.llm_provider === 'openai' && (
                    <p className="field-error">{llmModelsError}</p>
                  )}
                  <p className="field-help">
                    Required for OpenAI LLM and optionally for OpenAI embeddings.
                    {window.location.protocol === 'http:' && (
                      <span style={{ color: 'var(--color-warning)' }}>
                        {' '}
                        Warning: API keys are transmitted in plaintext over HTTP.
                      </span>
                    )}
                  </p>
                </div>
              ) : formData.llm_provider === 'anthropic' ? (
                <div className="form-group">
                  <label>Anthropic API Key</label>
                  <div className="input-with-button">
                    <input
                      type="password"
                      value={formData.anthropic_api_key || ''}
                      onChange={(e) => {
                        setFormData({ ...formData, anthropic_api_key: e.target.value });
                        // Reset models when API key changes
                        resetLlmModelsState();
                      }}
                      placeholder="sk-ant-..."
                    />
                    <button
                      type="button"
                      className={`btn btn-test ${llmModelsLoaded && formData.llm_provider === 'anthropic' ? 'btn-connected' : ''}`}
                      onClick={() => fetchLlmModels('anthropic', formData.anthropic_api_key || '')}
                      disabled={llmModelsFetching || !formData.anthropic_api_key}
                    >
                      {llmModelsFetching
                        ? 'Fetching...'
                        : llmModelsLoaded && formData.llm_provider === 'anthropic'
                          ? 'Loaded'
                          : 'Fetch Models'}
                    </button>
                  </div>
                  {llmModelsError && formData.llm_provider === 'anthropic' && (
                    <p className="field-error">{llmModelsError}</p>
                  )}
                  {window.location.protocol === 'http:' && (
                    <p className="field-help" style={{ color: 'var(--color-warning)' }}>
                      Warning: API keys are transmitted in plaintext over HTTP.
                    </p>
                  )}
                </div>
              ) : formData.llm_provider === 'openrouter' ? (
                <div className="form-group" id="setting-openrouter-api-key">
                  <label>OpenRouter API Key</label>
                  <div className="input-with-button">
                    <input
                      type="password"
                      value={formData.openrouter_api_key || ''}
                      onChange={(e) => {
                        setFormData({ ...formData, openrouter_api_key: e.target.value });
                        resetLlmModelsState();
                      }}
                      placeholder="sk-or-..."
                    />
                    <button
                      type="button"
                      className={`btn btn-test ${llmModelsLoaded && formData.llm_provider === 'openrouter' ? 'btn-connected' : ''}`}
                      onClick={() =>
                        fetchLlmModels('openrouter', formData.openrouter_api_key || '')
                      }
                      disabled={llmModelsFetching || !formData.openrouter_api_key}
                    >
                      {llmModelsFetching
                        ? 'Fetching...'
                        : llmModelsLoaded && formData.llm_provider === 'openrouter'
                          ? 'Loaded'
                          : 'Fetch Models'}
                    </button>
                  </div>
                  {llmModelsError && formData.llm_provider === 'openrouter' && (
                    <p className="field-error">{llmModelsError}</p>
                  )}
                  {window.location.protocol === 'http:' && (
                    <p className="field-help" style={{ color: 'var(--color-warning)' }}>
                      Warning: API keys are transmitted in plaintext over HTTP.
                    </p>
                  )}
                </div>
              ) : formData.llm_provider === 'github_copilot' ? (
                <div className="form-group">
                  <label>GitHub Copilot Connection</label>
                  <div className="form-row" style={{ marginBottom: '0.75rem' }}>
                    <div
                      style={{
                        display: 'flex',
                        gap: '1rem',
                        alignItems: 'center',
                        flexWrap: 'wrap',
                      }}
                    >
                      <label
                        style={{
                          display: 'inline-flex',
                          gap: '0.35rem',
                          alignItems: 'center',
                          marginBottom: 0,
                        }}
                      >
                        <input
                          type="radio"
                          name="copilot-auth-mode"
                          checked={copilotAuthMode === 'oauth'}
                          onChange={() => {
                            setCopilotAuthMode('oauth');
                            setFormData((prev) => ({ ...prev, github_models_api_token: '' }));
                            resetLlmModelsState();
                          }}
                        />
                        OAuth (GitHub device login)
                      </label>
                      <label
                        style={{
                          display: 'inline-flex',
                          gap: '0.35rem',
                          alignItems: 'center',
                          marginBottom: 0,
                        }}
                      >
                        <input
                          type="radio"
                          name="copilot-auth-mode"
                          checked={copilotAuthMode === 'pat'}
                          onChange={() => {
                            setCopilotAuthMode('pat');
                            clearCopilotPollTimer();
                            setCopilotConnecting(false);
                            setCopilotRequestId(null);
                            setCopilotWizardVisible(false);
                            setCopilotWizardStep(1);
                            resetLlmModelsState();
                          }}
                        />
                        PAT (Copilot models)
                      </label>
                    </div>
                  </div>
                  {copilotAuthMode === 'pat' && (
                    <div style={{ marginBottom: '0.75rem' }}>
                      <input
                        type="password"
                        value={formData.github_models_api_token || ''}
                        onChange={(e) => {
                          setFormData({ ...formData, github_models_api_token: e.target.value });
                          resetLlmModelsState();
                        }}
                        placeholder="github_pat_..."
                      />
                      <p className="field-help">
                        Use a fine-grained GitHub token with the `Models:read` permission. Stored
                        encrypted in backend settings.
                      </p>
                    </div>
                  )}
                  <div
                    className="input-with-button input-with-actions"
                    style={{ gap: '0.5rem', flexWrap: 'wrap' }}
                  >
                    {copilotAuthMode === 'oauth' && (
                      <button
                        type="button"
                        className={`btn btn-test ${copilotConfigured ? 'btn-connected' : ''}`}
                        onClick={startCopilotDeviceFlow}
                        disabled={copilotConnecting}
                      >
                        {copilotConnecting
                          ? 'Preparing...'
                          : copilotConfigured
                            ? 'Reauthorize'
                            : 'Authorize'}
                      </button>
                    )}
                    <button
                      type="button"
                      className={`btn btn-test ${llmModelsLoaded && formData.llm_provider === 'github_copilot' ? 'btn-connected' : ''}`}
                      onClick={() => fetchCopilotModels(true)}
                      disabled={
                        llmModelsFetching ||
                        (copilotAuthMode === 'oauth' ? !copilotConfigured : !hasCopilotPatToken)
                      }
                    >
                      {llmModelsFetching
                        ? 'Fetching...'
                        : llmModelsLoaded && formData.llm_provider === 'github_copilot'
                          ? 'Loaded'
                          : 'Fetch Models'}
                    </button>
                    {copilotAuthMode === 'oauth' && (
                      <button
                        type="button"
                        className="btn btn-secondary"
                        onClick={clearCopilotAuth}
                        disabled={copilotConnecting || !copilotConfigured}
                      >
                        Disconnect
                      </button>
                    )}
                  </div>
                  {copilotAuthMode === 'oauth' &&
                    copilotWizardVisible &&
                    copilotRequestId &&
                    copilotDeviceCode &&
                    copilotVerificationUri && (
                      <div className="settings-auth-wizard" id="copilot-auth-wizard">
                        <div style={{ fontWeight: 700, marginBottom: '0.5rem' }}>
                          GitHub Authorization
                        </div>
                        {copilotWizardStep === 1 && (
                          <div>
                            <div>
                              <strong>Step 1: Copy your device code</strong>
                            </div>
                            <div
                              style={{
                                display: 'flex',
                                alignItems: 'center',
                                gap: '0.5rem',
                                marginTop: '0.45rem',
                                flexWrap: 'wrap',
                              }}
                            >
                              <code
                                style={{
                                  fontSize: '1.1rem',
                                  fontWeight: 700,
                                  letterSpacing: '0.08em',
                                  padding: '0.35rem 0.55rem',
                                }}
                              >
                                {copilotDeviceCode}
                              </code>
                              <InlineCopyButton
                                copyText={copilotDeviceCode}
                                className="copilot-device-copy-btn"
                                title="Copy device code"
                                ariaLabel="Copy device code"
                                copiedTitle="Device code copied"
                                copiedAriaLabel="Device code copied"
                                iconSize={16}
                                feedbackMs={2000}
                                onCopySuccess={handleCopilotDeviceCodeCopied}
                                onCopyError={handleCopilotDeviceCodeCopyError}
                              />
                              <button
                                type="button"
                                className="btn btn-sm"
                                onClick={() => setCopilotWizardStep(2)}
                                disabled={!copilotCodeCopied}
                                style={{ marginLeft: '0.25rem' }}
                              >
                                Continue
                              </button>
                            </div>
                          </div>
                        )}

                        {copilotWizardStep === 2 && (
                          <div>
                            <div>
                              <strong>Step 2: Open the authorization page</strong>
                            </div>
                            <button
                              type="button"
                              className="btn btn-sm btn-secondary"
                              onClick={openCopilotAuthorizationPage}
                              style={{
                                marginTop: '0.45rem',
                                display: 'inline-flex',
                                alignItems: 'center',
                                gap: '0.4rem',
                                fontSize: '1.05rem',
                                fontWeight: 700,
                              }}
                            >
                              Open GitHub Authorization
                              <ExternalLink size={16} />
                            </button>
                            <div className="muted" style={{ marginTop: '0.45rem' }}>
                              {copilotVerificationUri}
                            </div>
                            <div style={{ marginTop: '0.65rem' }}>
                              <button
                                type="button"
                                className="btn btn-sm btn-secondary"
                                onClick={() => setCopilotWizardStep(1)}
                              >
                                Back
                              </button>
                            </div>
                          </div>
                        )}

                        {copilotWizardStep === 3 && (
                          <div>
                            <div>
                              <strong>Step 3: Complete authorization in GitHub</strong>
                            </div>
                            <div className="muted" style={{ marginTop: '0.45rem' }}>
                              After you approve access in GitHub, Ragtime will connect
                              automatically.
                            </div>
                            <div style={{ marginTop: '0.65rem' }}>
                              <button
                                type="button"
                                className="btn btn-sm btn-secondary"
                                onClick={openCopilotAuthorizationPage}
                              >
                                Reopen Authorization Page
                              </button>
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  {llmModelsError && formData.llm_provider === 'github_copilot' && (
                    <p className="field-error" role="alert">
                      {llmModelsError}
                    </p>
                  )}
                  <p className="field-help">
                    {copilotAuthMode === 'oauth'
                      ? 'OAuth uses GitHub device authorization and is required to access models included with your GitHub Copilot subscription.'
                      : 'PAT mode uses your personal GitHub token (Models:read) with the GitHub Models API. PAT mode does not grant Copilot subscription model access.'}
                  </p>
                </div>
              ) : formData.llm_provider === 'openai_codex' ? (
                <div className="form-group">
                  <label>OpenAI Codex Connection</label>
                  <div
                    className="input-with-button input-with-actions"
                    style={{ gap: '0.5rem', flexWrap: 'wrap' }}
                  >
                    <button
                      type="button"
                      className={`btn btn-test ${openAiCodexConfigured ? 'btn-connected' : ''}`}
                      onClick={startOpenAiCodexDeviceFlow}
                      disabled={openAiCodexConnecting}
                    >
                      {openAiCodexConnecting
                        ? 'Preparing...'
                        : openAiCodexConfigured
                          ? 'Reauthorize'
                          : 'Authorize'}
                    </button>
                    <button
                      type="button"
                      className={`btn btn-test ${llmModelsLoaded && formData.llm_provider === 'openai_codex' ? 'btn-connected' : ''}`}
                      onClick={() => fetchOpenAiCodexModels(true)}
                      disabled={llmModelsFetching || !openAiCodexConfigured}
                    >
                      {llmModelsFetching
                        ? 'Fetching...'
                        : llmModelsLoaded && formData.llm_provider === 'openai_codex'
                          ? 'Loaded'
                          : 'Fetch Models'}
                    </button>
                    <button
                      type="button"
                      className="btn btn-secondary"
                      onClick={clearOpenAiCodexAuth}
                      disabled={openAiCodexConnecting || !openAiCodexConfigured}
                    >
                      Disconnect
                    </button>
                  </div>
                  {openAiCodexWizardVisible &&
                    openAiCodexRequestId &&
                    openAiCodexDeviceCode &&
                    openAiCodexVerificationUri && (
                      <div className="settings-auth-wizard" id="openai-codex-auth-wizard">
                        <div style={{ fontWeight: 700, marginBottom: '0.5rem' }}>
                          OpenAI Codex Authorization
                        </div>
                        {openAiCodexWizardStep === 1 && (
                          <div>
                            <div>
                              <strong>Step 1: Copy your device code</strong>
                            </div>
                            <div
                              style={{
                                display: 'flex',
                                alignItems: 'center',
                                gap: '0.5rem',
                                marginTop: '0.45rem',
                                flexWrap: 'wrap',
                              }}
                            >
                              <code
                                style={{
                                  fontSize: '1.1rem',
                                  fontWeight: 700,
                                  letterSpacing: '0.08em',
                                  padding: '0.35rem 0.55rem',
                                }}
                              >
                                {openAiCodexDeviceCode}
                              </code>
                              <InlineCopyButton
                                copyText={openAiCodexDeviceCode}
                                className="copilot-device-copy-btn"
                                title="Copy device code"
                                ariaLabel="Copy device code"
                                copiedTitle="Device code copied"
                                copiedAriaLabel="Device code copied"
                                iconSize={16}
                                feedbackMs={2000}
                                onCopySuccess={handleOpenAiCodexDeviceCodeCopied}
                                onCopyError={handleOpenAiCodexDeviceCodeCopyError}
                              />
                              <button
                                type="button"
                                className="btn btn-sm"
                                onClick={() => setOpenAiCodexWizardStep(2)}
                                disabled={!openAiCodexCodeCopied}
                                style={{ marginLeft: '0.25rem' }}
                              >
                                Continue
                              </button>
                            </div>
                          </div>
                        )}

                        {openAiCodexWizardStep === 2 && (
                          <div>
                            <div>
                              <strong>Step 2: Open the authorization page</strong>
                            </div>
                            <button
                              type="button"
                              className="btn btn-sm btn-secondary"
                              onClick={openOpenAiCodexAuthorizationPage}
                              style={{
                                marginTop: '0.45rem',
                                display: 'inline-flex',
                                alignItems: 'center',
                                gap: '0.4rem',
                                fontSize: '1.05rem',
                                fontWeight: 700,
                              }}
                            >
                              Open OpenAI Authorization
                              <ExternalLink size={16} />
                            </button>
                            <div className="muted" style={{ marginTop: '0.45rem' }}>
                              {openAiCodexVerificationUri}
                            </div>
                            <div style={{ marginTop: '0.65rem' }}>
                              <button
                                type="button"
                                className="btn btn-sm btn-secondary"
                                onClick={() => setOpenAiCodexWizardStep(1)}
                              >
                                Back
                              </button>
                            </div>
                          </div>
                        )}

                        {openAiCodexWizardStep === 3 && (
                          <div>
                            <div>
                              <strong>Step 3: Complete authorization in OpenAI</strong>
                            </div>
                            <div className="muted" style={{ marginTop: '0.45rem' }}>
                              After you approve access in OpenAI, Ragtime will connect
                              automatically.
                            </div>
                            <div style={{ marginTop: '0.65rem' }}>
                              <button
                                type="button"
                                className="btn btn-sm btn-secondary"
                                onClick={openOpenAiCodexAuthorizationPage}
                              >
                                Reopen Authorization Page
                              </button>
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  {llmModelsError && formData.llm_provider === 'openai_codex' && (
                    <p className="field-error" role="alert">
                      {llmModelsError}
                    </p>
                  )}
                  <p className="field-help">
                    OAuth uses OpenAI device authorization to access Codex models. Stored
                    credentials can be removed with Disconnect.
                  </p>
                </div>
              ) : formData.llm_provider === 'claude_code' ? (
                <div className="form-group">
                  <label>Claude Code Connection</label>
                  <div
                    className="input-with-button input-with-actions"
                    style={{ gap: '0.5rem', flexWrap: 'wrap' }}
                  >
                    <button
                      type="button"
                      className={`btn btn-test ${claudeCodeConfigured ? 'btn-connected' : ''}`}
                      onClick={startClaudeCodeAuth}
                      disabled={claudeCodeConnecting}
                    >
                      {claudeCodeConnecting
                        ? 'Authorizing...'
                        : claudeCodeConfigured
                          ? 'Reauthorize'
                          : 'Authorize'}
                    </button>
                    <button
                      type="button"
                      className="btn btn-test"
                      onClick={() => {
                        void refreshClaudeCodeStatus();
                      }}
                      disabled={claudeCodeConnecting}
                    >
                      Check Status
                    </button>
                    <button
                      type="button"
                      className={`btn btn-test ${llmModelsLoaded && formData.llm_provider === 'claude_code' ? 'btn-connected' : ''}`}
                      onClick={() => fetchClaudeCodeModels(true)}
                      disabled={llmModelsFetching || !claudeCodeConfigured}
                    >
                      {llmModelsFetching
                        ? 'Fetching...'
                        : llmModelsLoaded && formData.llm_provider === 'claude_code'
                          ? 'Loaded'
                          : 'Fetch Models'}
                    </button>
                  </div>
                  {claudeCodeWizardVisible && claudeCodeRequestId && claudeCodeAuthorizationUrl && (
                    <div className="settings-auth-wizard" id="claude-code-auth-wizard">
                      <div style={{ fontWeight: 700, marginBottom: '0.5rem' }}>
                        Claude Code Authorization
                      </div>
                      <div className="muted" style={{ marginBottom: '0.65rem' }}>
                        Complete sign-in in the Claude browser tab. After you authorize, Claude will
                        display an authorization code. Copy that code and paste it here.
                      </div>
                      <button
                        type="button"
                        className="btn btn-sm btn-secondary"
                        onClick={openClaudeCodeAuthorizationPage}
                      >
                        Reopen Claude Authorization
                        <ExternalLink size={14} />
                      </button>
                      <input
                        type="text"
                        value={claudeCodeCallbackCode}
                        onChange={(event) => {
                          const value = event.target.value;
                          setClaudeCodeCallbackCode(value);
                          // Auto-complete when a valid-looking code is pasted (format: base64#base64, ~88 chars with #)
                          const trimmed = value.trim();
                          if (
                            trimmed.length >= 80 &&
                            trimmed.includes('#') &&
                            !claudeCodeConnecting
                          ) {
                            completeClaudeCodeAuth(trimmed);
                          }
                        }}
                        placeholder="Paste authorization code (e.g. SBYLRk...#OlMEg...)"
                        style={{ marginTop: '0.65rem' }}
                        disabled={claudeCodeConnecting}
                      />
                      <div
                        style={{
                          marginTop: '0.65rem',
                          display: 'flex',
                          gap: '0.5rem',
                          flexWrap: 'wrap',
                        }}
                      >
                        <button
                          type="button"
                          className="btn btn-sm btn-secondary"
                          onClick={cancelClaudeCodeAuth}
                        >
                          Cancel
                        </button>
                      </div>
                    </div>
                  )}
                  {claudeCodeAuthStatus &&
                    (() => {
                      const cliLabel =
                        claudeCodeAuthStatus.version || claudeCodeAuthStatus.command || 'installed';
                      if (!claudeCodeAuthStatus.installed) {
                        return (
                          <p className="field-error">
                            Claude Code CLI is not installed in the container.
                            {claudeCodeAuthStatus.error ? ` ${claudeCodeAuthStatus.error}` : ''}
                          </p>
                        );
                      }
                      if (claudeCodeAuthStatus.connected) {
                        const planDetails = [
                          claudeCodeAuthStatus.auth_method
                            ? claudeCodeAuthStatus.auth_method
                            : null,
                          claudeCodeAuthStatus.subscription_type
                            ? `${claudeCodeAuthStatus.subscription_type} plan`
                            : null,
                        ]
                          .filter(Boolean)
                          .join(', ');
                        const authPath = claudeCodeAuthStatus.has_cli_auth
                          ? `CLI subscription${planDetails ? ` (${planDetails})` : ''}`
                          : 'CLAUDE_CODE_OAUTH_TOKEN';
                        return (
                          <p className="field-help" style={{ color: 'var(--color-success)' }}>
                            Connected via {authPath}. CLI {cliLabel}.
                          </p>
                        );
                      }
                      return (
                        <p className="field-error">
                          Not connected. CLI {cliLabel} is installed but not authenticated.{' '}
                          {claudeCodeAuthStatus.error ||
                            'Click Authorize to sign in, or set CLAUDE_CODE_OAUTH_TOKEN.'}
                        </p>
                      );
                    })()}
                  {llmModelsError && formData.llm_provider === 'claude_code' && (
                    <p className="field-error" role="alert">
                      {llmModelsError}
                    </p>
                  )}
                  <p className="field-help">
                    Claude Code uses Claude Code CLI subscription auth, not an Anthropic API key.
                    Click Authorize, sign in at Claude, then paste the authorization code shown
                    after approval.
                  </p>
                </div>
              ) : null}

              {/* Show OpenAI key field for embeddings when the LLM uses another provider */}
              {(formData.llm_provider === 'anthropic' ||
                formData.llm_provider === 'openrouter' ||
                formData.llm_provider === 'ollama' ||
                formData.llm_provider === 'llama_cpp' ||
                formData.llm_provider === 'lmstudio' ||
                formData.llm_provider === 'github_copilot' ||
                formData.llm_provider === 'openai_codex') &&
                formData.embedding_provider === 'openai' && (
                  <div className="form-group">
                    <label>OpenAI API Key (for embeddings)</label>
                    <input
                      type="password"
                      value={formData.openai_api_key || ''}
                      onChange={(e) => {
                        setFormData({ ...formData, openai_api_key: e.target.value });
                        // Reset embedding models when key changes
                        setEmbeddingModels([]);
                        setEmbeddingModelsError(null);
                        setEmbeddingModelsLoaded(false);
                      }}
                      placeholder="sk-..."
                    />
                    <p className="field-help">
                      Required for OpenAI embeddings when using a different LLM provider.
                    </p>
                  </div>
                )}

              {/* Advanced Context & Token Settings */}
              <details style={{ marginBottom: '16px' }} id="setting-llm_advanced">
                <summary className="settings-advanced-summary">Advanced Settings</summary>

                <div className="form-row">
                  <div className="form-group" style={{ flex: 1 }}>
                    <label>Max Output Tokens</label>
                    {(() => {
                      const selectedLlmModel = llmModels.find((m) => m.id === formData.llm_model);
                      const selectedAvailableModel = allAvailableModels.find(
                        (m) => m.id === formData.llm_model,
                      );
                      const modelMax =
                        selectedLlmModel?.max_output_tokens ||
                        selectedAvailableModel?.max_output_tokens ||
                        100000;
                      const sliderMax = modelMax;
                      const sliderMin = 500;
                      const hasModelInfo = !!(
                        selectedLlmModel?.max_output_tokens ||
                        selectedAvailableModel?.max_output_tokens
                      );

                      return (
                        <>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
                            <input
                              type="range"
                              min="0"
                              max="100"
                              step="1"
                              style={{ flex: 1 }}
                              value={(() => {
                                const val = formData.llm_max_tokens || 4096;
                                if (val >= sliderMax) return 100;
                                const scale = Math.log(sliderMax / sliderMin);
                                return Math.max(
                                  0,
                                  Math.min(100, (Math.log(val / sliderMin) / scale) * 100),
                                );
                              })()}
                              onChange={(e) => {
                                const slider = parseInt(e.target.value, 10);
                                let val;
                                if (slider === 100) {
                                  val = sliderMax;
                                } else {
                                  const scale = Math.log(sliderMax / sliderMin);
                                  val = Math.round(sliderMin * Math.exp((slider / 100) * scale));
                                }
                                setFormData({ ...formData, llm_max_tokens: val });
                              }}
                            />
                            <span
                              style={{
                                minWidth: '80px',
                                textAlign: 'right',
                                fontFamily: 'var(--font-mono)',
                              }}
                            >
                              {formData.llm_max_tokens && formData.llm_max_tokens >= sliderMax
                                ? 'LLM Max'
                                : (formData.llm_max_tokens || 4096).toLocaleString()}
                            </span>
                          </div>
                          <p className="field-help">
                            Limit the length of the model's response.
                            {hasModelInfo ? ` (Model max: ${modelMax.toLocaleString()})` : ''}
                          </p>
                        </>
                      );
                    })()}
                  </div>
                </div>

                <div className="form-row">
                  <div className="form-group" style={{ flex: 1 }}>
                    <div className="settings-compaction-grid">
                      <div>
                        <label
                          style={{ display: 'block', marginBottom: '0.35rem', fontSize: '0.9rem' }}
                        >
                          Compact Button Threshold
                        </label>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                          <input
                            type="range"
                            min="1"
                            max="100"
                            step="1"
                            style={{ flex: 1 }}
                            value={formData.chat_compaction_threshold_percent ?? 80}
                            onChange={(e) =>
                              setFormData({
                                ...formData,
                                chat_compaction_threshold_percent: parseInt(e.target.value, 10),
                              })
                            }
                          />
                          <span
                            style={{
                              minWidth: '44px',
                              textAlign: 'right',
                              fontFamily: 'var(--font-mono)',
                            }}
                          >
                            {formData.chat_compaction_threshold_percent ?? 80}%
                          </span>
                        </div>
                        <p className="field-help">
                          Show the compact button once effective conversation context reaches this
                          percentage.
                        </p>
                      </div>
                      <div>
                        <label
                          style={{ display: 'block', marginBottom: '0.35rem', fontSize: '0.9rem' }}
                        >
                          Auto-Compact Threshold
                        </label>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                          <input
                            type="range"
                            min="1"
                            max="100"
                            step="1"
                            style={{ flex: 1 }}
                            value={formData.chat_auto_compaction_threshold_percent ?? 99}
                            onChange={(e) =>
                              setFormData({
                                ...formData,
                                chat_auto_compaction_threshold_percent: parseInt(
                                  e.target.value,
                                  10,
                                ),
                              })
                            }
                          />
                          <span
                            style={{
                              minWidth: '44px',
                              textAlign: 'right',
                              fontFamily: 'var(--font-mono)',
                            }}
                          >
                            {(formData.chat_auto_compaction_threshold_percent ?? 99) >= 100
                              ? 'Never'
                              : `${formData.chat_auto_compaction_threshold_percent ?? 99}%`}
                          </span>
                        </div>
                        <p className="field-help">
                          Automatically compact once effective context reaches this percentage. Set
                          to Never to disable it.
                        </p>
                      </div>
                    </div>
                  </div>

                  <div className="form-group" style={{ flex: 1 }}>
                    <label>Image Max Width (px)</label>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                      <input
                        type="range"
                        min="320"
                        max="4096"
                        step="16"
                        style={{ flex: 1 }}
                        value={formData.image_payload_max_width ?? 1024}
                        onChange={(e) =>
                          setFormData({
                            ...formData,
                            image_payload_max_width: parseInt(e.target.value, 10),
                          })
                        }
                      />
                      <span
                        style={{
                          minWidth: '56px',
                          textAlign: 'right',
                          fontFamily: 'var(--font-mono)',
                        }}
                      >
                        {(formData.image_payload_max_width ?? 1024).toLocaleString()}
                      </span>
                    </div>
                    <p className="field-help">
                      Maximum width for inline image attachments before downsampling.
                    </p>
                  </div>
                </div>

                <div className="form-row">
                  <div className="form-group" style={{ flex: 1 }}>
                    <label>Image Max Height (px)</label>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                      <input
                        type="range"
                        min="240"
                        max="4096"
                        step="16"
                        style={{ flex: 1 }}
                        value={formData.image_payload_max_height ?? 1024}
                        onChange={(e) =>
                          setFormData({
                            ...formData,
                            image_payload_max_height: parseInt(e.target.value, 10),
                          })
                        }
                      />
                      <span
                        style={{
                          minWidth: '56px',
                          textAlign: 'right',
                          fontFamily: 'var(--font-mono)',
                        }}
                      >
                        {(formData.image_payload_max_height ?? 1024).toLocaleString()}
                      </span>
                    </div>
                    <p className="field-help">
                      Maximum height for inline image attachments before downsampling.
                    </p>
                  </div>

                  <div className="form-group" style={{ flex: 1 }}>
                    <label>Image Max Pixels</label>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                      <input
                        type="range"
                        min="76800"
                        max="8000000"
                        step="25600"
                        style={{ flex: 1 }}
                        value={formData.image_payload_max_pixels ?? 786432}
                        onChange={(e) =>
                          setFormData({
                            ...formData,
                            image_payload_max_pixels: parseInt(e.target.value, 10),
                          })
                        }
                      />
                      <span
                        style={{
                          minWidth: '72px',
                          textAlign: 'right',
                          fontFamily: 'var(--font-mono)',
                        }}
                      >
                        {(formData.image_payload_max_pixels ?? 786432).toLocaleString()}
                      </span>
                    </div>
                    <p className="field-help">
                      Total pixel budget (width x height). Images exceeding this are scaled down
                      proportionally.
                    </p>
                  </div>
                </div>

                <div className="form-row">
                  <div className="form-group" style={{ flex: 1 }}>
                    <label>Image Max Bytes</label>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                      <input
                        type="range"
                        min="50000"
                        max="5000000"
                        step="10000"
                        style={{ flex: 1 }}
                        value={formData.image_payload_max_bytes ?? 350000}
                        onChange={(e) =>
                          setFormData({
                            ...formData,
                            image_payload_max_bytes: parseInt(e.target.value, 10),
                          })
                        }
                      />
                      <span
                        style={{
                          minWidth: '72px',
                          textAlign: 'right',
                          fontFamily: 'var(--font-mono)',
                        }}
                      >
                        {(formData.image_payload_max_bytes ?? 350000).toLocaleString()}
                      </span>
                    </div>
                    <p className="field-help">
                      Max encoded size of each image. Larger images are re-compressed with lower
                      JPEG quality.
                    </p>
                  </div>
                </div>

                <div className="form-row">
                  <div className="form-group" style={{ flex: 1 }}>
                    <label htmlFor="chat-attachment-token-budget">
                      Chat Attachment Token Budget
                    </label>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                      <input
                        id="chat-attachment-token-budget"
                        type="range"
                        min="0"
                        max="32000"
                        step="500"
                        style={{ flex: 1 }}
                        value={
                          formData.chat_attachment_token_budget ??
                          settings?.chat_attachment_token_budget ??
                          0
                        }
                        onChange={(e) =>
                          setFormData({
                            ...formData,
                            chat_attachment_token_budget: parseInt(e.target.value, 10),
                          })
                        }
                      />
                      <span
                        style={{
                          minWidth: '60px',
                          textAlign: 'right',
                          fontFamily: 'var(--font-mono)',
                        }}
                      >
                        {(formData.chat_attachment_token_budget ??
                          settings?.chat_attachment_token_budget ??
                          0) === 0
                          ? 'Unlimited'
                          : `${((formData.chat_attachment_token_budget ?? settings?.chat_attachment_token_budget ?? 0) / 1000).toFixed(1)}K`}
                      </span>
                    </div>
                    <p className="field-help">
                      Cap combined extracted text from all file attachments in one message (0 =
                      unlimited). Model context limits still apply.
                    </p>
                  </div>
                </div>

                <div className="form-row">
                  <div className="form-group" style={{ flex: 1 }}>
                    <label>Context Token Budget</label>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                      <input
                        type="range"
                        min="0"
                        max="32000"
                        step="500"
                        style={{ flex: 1 }}
                        value={
                          formData.context_token_budget ?? settings?.context_token_budget ?? 4000
                        }
                        onChange={(e) =>
                          setFormData({
                            ...formData,
                            context_token_budget: parseInt(e.target.value, 10),
                          })
                        }
                      />
                      <span
                        style={{
                          minWidth: '60px',
                          textAlign: 'right',
                          fontFamily: 'var(--font-mono)',
                        }}
                      >
                        {(formData.context_token_budget ??
                          settings?.context_token_budget ??
                          4000) === 0
                          ? 'Off'
                          : `${((formData.context_token_budget ?? settings?.context_token_budget ?? 4000) / 1000).toFixed(1)}K`}
                      </span>
                    </div>
                    <p className="field-help">
                      Cap on retrieved context tokens fed to the LLM per request (0 = unlimited).
                      Lower values reduce input token usage; higher values give the model more
                      knowledge to draw from.
                    </p>
                  </div>
                </div>

                {/* API Output Configuration */}
                <div style={{ marginTop: '1rem' }}>
                  <h4 style={{ margin: '0 0 4px' }}>API Output</h4>
                  <p className="field-help" style={{ marginBottom: '12px' }}>
                    Configure how tool call output is handled in OpenAI-compatible API responses
                    (e.g., when using OpenWebUI or other clients). This does not affect MCP or the
                    built-in chat interface.
                  </p>

                  <div className="form-row">
                    <div className="form-group" style={{ flex: 1 }}>
                      <label>Tool Output Visibility</label>
                      <select
                        value={
                          (formData.tool_output_mode ?? settings?.tool_output_mode) === 'default'
                            ? 'show'
                            : (formData.tool_output_mode ?? settings?.tool_output_mode ?? 'show')
                        }
                        onChange={(e) =>
                          setFormData({
                            ...formData,
                            tool_output_mode: e.target.value as typeof formData.tool_output_mode,
                          })
                        }
                      >
                        <option value="show">Show (Always include output)</option>
                        <option value="hide">Hide (Suppress output)</option>
                        <option value="auto">Auto (AI decides)</option>
                      </select>
                      <p className="field-help">
                        Controls whether tool execution details (inputs/outputs) are included in the
                        streaming response.
                        <strong>Hide</strong> is useful for cleaner output in clients that don't
                        support tool visualization.
                      </p>
                    </div>
                  </div>
                </div>
              </details>

              <div className="form-actions">
                <button
                  type="button"
                  className="btn"
                  onClick={() => handleSaveLlm(true)}
                  disabled={llmSaving}
                >
                  {llmSaving ? 'Saving...' : 'Save LLM Configuration'}
                </button>
              </div>
            </fieldset>
          </SettingsAccordionSection>

          {/* Embedding Configuration */}
          <SettingsAccordionSection
            id="embedding"
            title="Embedding Configuration"
            open={openAccordionSections.embedding}
            onToggle={handleToggleAccordionSection}
            status={embeddingProviderStatus}
          >
            <fieldset id="setting-embedding_config">
              <legend>Embedding Configuration</legend>
              <p className="fieldset-help">
                Configure how document embeddings are generated for FAISS indexes.
              </p>

              <div className="form-row">
                <div className="form-group" id="setting-embedding_provider">
                  <label>Provider</label>
                  <div className="input-with-button input-with-actions">
                    <select
                      value={formData.embedding_provider}
                      onChange={(e) => {
                        const newProvider = e.target.value as
                          | 'ollama'
                          | 'openai'
                          | 'openrouter'
                          | 'llama_cpp'
                          | 'lmstudio'
                          | 'omlx'
                          | 'openai_compatible';
                        setFormData({
                          ...formData,
                          embedding_provider: newProvider,
                          // Set sensible default model when switching providers
                          embedding_model:
                            newProvider === 'ollama'
                              ? 'nomic-embed-text'
                              : newProvider === 'llama_cpp'
                                ? ''
                                : newProvider === 'lmstudio'
                                  ? ''
                                  : newProvider === 'omlx'
                                    ? ''
                                    : newProvider === 'openai_compatible'
                                      ? ''
                                      : newProvider === 'openrouter'
                                        ? ''
                                        : 'text-embedding-3-small',
                        });
                        // Reset Ollama connection state when switching providers
                        if (newProvider !== 'ollama') {
                          resetEmbeddingOllamaState();
                        }
                        resetEmbeddingModelsState();
                      }}
                    >
                      <option value="ollama">Ollama</option>
                      <option value="llama_cpp">llama.cpp</option>
                      <option value="lmstudio">LM Studio</option>
                      <option value="omlx">oMLX</option>
                      <option value="openai_compatible">OpenAI-compatible</option>
                      <option value="openai">OpenAI</option>
                      <option value="openrouter">OpenRouter</option>
                      {formData.embedding_provider === 'openai_codex' && (
                        <option value="openai_codex" disabled>
                          OpenAI Codex (existing configuration)
                        </option>
                      )}
                    </select>
                    {llmProviderForEmbeddingCopy && (
                      <button
                        type="button"
                        className="btn btn-test"
                        onClick={() => copyLlmProviderToEmbeddings(llmProviderForEmbeddingCopy)}
                      >
                        Use LLM Provider
                      </button>
                    )}
                  </div>
                  <p className="field-help">
                    Model capability filtering comes from the shared model metadata. Providers with
                    no embedding-capable models will return an empty model list.
                  </p>
                  {(formData.embedding_provider as string) === 'openai_codex' && (
                    <p className="field-help">
                      Existing OpenAI Codex embedding configuration is retained. Its configured
                      endpoint must verify embedding capability before indexing.
                    </p>
                  )}
                </div>
                {/* Show embedding dimension info */}
                {(() => {
                  // Get the dimension from the selected model if available
                  const selectedOllamaModel = ollamaModels.find(
                    (m) => m.name === formData.embedding_model,
                  );
                  const selectedOpenAIModel = embeddingModels.find(
                    (m) => m.id === formData.embedding_model,
                  );
                  const selectedLlamaCppModel = embeddingModels.find(
                    (m) => m.id === formData.embedding_model,
                  );
                  const selectedLmstudioModel = embeddingModels.find(
                    (m) => m.id === formData.embedding_model,
                  );
                  const selectedModelDimension =
                    selectedOllamaModel?.dimensions ||
                    selectedOpenAIModel?.dimensions ||
                    selectedLlamaCppModel?.dimensions ||
                    selectedLmstudioModel?.dimensions;
                  const storedDimension = settings?.embedding_dimension;

                  // Determine if there's a mismatch between stored and selected
                  const hasMismatch =
                    storedDimension &&
                    selectedModelDimension &&
                    storedDimension !== selectedModelDimension;
                  // Use selected model dimension if available, otherwise fall back to stored
                  const displayDimension = selectedModelDimension || storedDimension;

                  return (
                    <div className="form-group" style={{ flex: '0 0 auto', minWidth: '180px' }}>
                      <label>
                        {selectedModelDimension ? 'Model Dimensions' : 'Current Dimensions'}
                      </label>
                      <div
                        style={{
                          padding: '0.5rem 1rem',
                          backgroundColor: hasMismatch
                            ? 'var(--color-warning-light)'
                            : 'var(--color-bg-secondary)',
                          borderRadius: '4px',
                          border: `1px solid ${hasMismatch ? 'var(--color-warning)' : 'var(--color-border)'}`,
                          fontFamily: 'var(--font-mono)',
                          fontSize: '1.1rem',
                          textAlign: 'center',
                        }}
                      >
                        {displayDimension ? (
                          <>
                            {displayDimension.toLocaleString()}
                            {hasMismatch && (
                              <span
                                style={{
                                  color: 'var(--color-warning)',
                                  fontSize: '0.75rem',
                                  marginLeft: '0.25rem',
                                }}
                              >
                                (change)
                              </span>
                            )}
                          </>
                        ) : (
                          <span style={{ color: 'var(--color-text-muted)', fontSize: '0.9rem' }}>
                            —
                          </span>
                        )}
                      </div>
                      <p className="field-help">
                        {hasMismatch
                          ? `Indexes use ${storedDimension?.toLocaleString()} dims. Re-index required.`
                          : storedDimension
                            ? 'Matches existing indexes.'
                            : 'Will be set on first index.'}
                      </p>
                    </div>
                  );
                })()}
              </div>

              {formData.embedding_provider === 'ollama' && (
                <OllamaConnectionForm
                  protocol={formData.ollama_protocol || 'http'}
                  host={formData.ollama_host || ''}
                  port={formData.ollama_port || DEFAULT_OLLAMA_PORT}
                  model={formData.embedding_model || ''}
                  connected={ollamaConnected}
                  connecting={ollamaConnecting}
                  error={ollamaError}
                  models={ollamaModels}
                  modelLabel="Embedding Model"
                  modelPlaceholder="nomic-embed-text"
                  connectedHelpText="Select an embedding model from your Ollama server."
                  disconnectedHelpText='Click "Fetch Models" to see available models, or enter manually.'
                  onProtocolChange={(protocol) => {
                    setFormData({ ...formData, ollama_protocol: protocol });
                    resetEmbeddingOllamaState();
                  }}
                  onHostChange={(host) => {
                    setFormData({ ...formData, ollama_host: host });
                    resetEmbeddingOllamaState();
                  }}
                  onPortChange={(port) => {
                    setFormData({ ...formData, ollama_port: port });
                    resetEmbeddingOllamaState();
                  }}
                  onModelChange={(model) => setFormData({ ...formData, embedding_model: model })}
                  onFetchModels={handleTestOllamaConnection}
                />
              )}

              {formData.embedding_provider === 'llama_cpp' && (
                <>
                  <OllamaConnectionForm
                    protocol={formData.llama_cpp_protocol || DEFAULT_LLAMA_CPP_PROTOCOL}
                    host={formData.llama_cpp_host || ''}
                    port={formData.llama_cpp_port ?? ''}
                    model={formData.embedding_model || ''}
                    connected={embeddingModelsLoaded && formData.embedding_provider === 'llama_cpp'}
                    connecting={embeddingModelsFetching}
                    error={
                      formData.embedding_provider === 'llama_cpp' ? embeddingModelsError : null
                    }
                    models={embeddingModels.map((m) => ({
                      id: m.id,
                      name: m.name,
                      dimensions: m.dimensions,
                    }))}
                    providerLabel="llama.cpp"
                    defaultPort={DEFAULT_LLAMA_CPP_EMBEDDING_PORT}
                    hostPlaceholder={DEFAULT_LLAMA_CPP_HOST}
                    modelLabel="Embedding Model"
                    modelPlaceholder="my-embed-model"
                    connectedHelpText="Select an embedding model from your llama.cpp server."
                    disconnectedHelpText='Click "Fetch Models" to probe the llama.cpp embedding server, or enter the model alias manually.'
                    onProtocolChange={(protocol) => {
                      setFormData({ ...formData, llama_cpp_protocol: protocol });
                      resetEmbeddingModelsState();
                    }}
                    onHostChange={(host) => {
                      setFormData({ ...formData, llama_cpp_host: host });
                      resetEmbeddingModelsState();
                    }}
                    onPortChange={(port) => {
                      setFormData({ ...formData, llama_cpp_port: port });
                      resetEmbeddingModelsState();
                    }}
                    onModelChange={(model) => setFormData({ ...formData, embedding_model: model })}
                    onFetchModels={fetchLlamaCppEmbeddingModels}
                  />
                  <p className="field-help">
                    llama.cpp does not support load/unload over its HTTP API. Start the embedding
                    server with <code>--embedding</code> and the desired model already loaded (for
                    example, <code>llama-server --embedding -m embed-model.gguf</code>).
                  </p>
                </>
              )}

              {formData.embedding_provider === 'lmstudio' && (
                <>
                  <div className="form-group">
                    <label>LM Studio API Key</label>
                    <input
                      type="password"
                      value={formData.lmstudio_api_key || ''}
                      onChange={(e) =>
                        setFormData({ ...formData, lmstudio_api_key: e.target.value })
                      }
                      placeholder="sk-lm-... (optional)"
                      autoComplete="off"
                    />
                    <p className="field-help">
                      Optional. Leave blank if LM Studio is running without authentication.
                    </p>
                  </div>
                  <OllamaConnectionForm
                    protocol={formData.lmstudio_protocol || DEFAULT_LMSTUDIO_PROTOCOL}
                    host={formData.lmstudio_host || ''}
                    port={formData.lmstudio_port ?? ''}
                    model={formData.embedding_model || ''}
                    connected={embeddingModelsLoaded && formData.embedding_provider === 'lmstudio'}
                    connecting={embeddingModelsFetching}
                    error={formData.embedding_provider === 'lmstudio' ? embeddingModelsError : null}
                    models={embeddingModels.map((m) => ({
                      id: m.id,
                      name: m.name,
                      dimensions: m.dimensions,
                      context_limit: m.context_limit,
                      loaded: m.loaded,
                    }))}
                    providerLabel="LM Studio"
                    defaultPort={DEFAULT_LMSTUDIO_PORT}
                    hostPlaceholder={DEFAULT_LMSTUDIO_HOST}
                    modelLabel="Embedding Model"
                    modelPlaceholder="text-embedding-nomic-embed-text-v1.5"
                    connectedHelpText="Select an embedding model from LM Studio."
                    disconnectedHelpText='Click "Fetch Models" to discover LM Studio embedding models, or enter a model key manually.'
                    onProtocolChange={(protocol) => {
                      setFormData({ ...formData, lmstudio_protocol: protocol });
                      resetEmbeddingModelsState();
                    }}
                    onHostChange={(host) => {
                      setFormData({ ...formData, lmstudio_host: host });
                      resetEmbeddingModelsState();
                    }}
                    onPortChange={(port) => {
                      setFormData({ ...formData, lmstudio_port: port });
                      resetEmbeddingModelsState();
                    }}
                    onModelChange={(model) => setFormData({ ...formData, embedding_model: model })}
                    onFetchModels={fetchLmstudioEmbeddingModels}
                    modelAction={(() => {
                      const selected = embeddingModels.find(
                        (m) => m.id === formData.embedding_model,
                      );
                      const isLoaded = !!(
                        selected?.loaded ||
                        (selected?.loaded_instances && selected.loaded_instances.length > 0)
                      );
                      if (!formData.embedding_model) {
                        return (
                          <button type="button" className="btn btn-test" disabled>
                            Load Selected
                          </button>
                        );
                      }
                      return isLoaded ? (
                        <button
                          type="button"
                          className="btn btn-test"
                          onClick={() => unloadSelectedLmstudioModel('embedding')}
                          disabled={lmstudioModelActionLoading}
                        >
                          Unload Selected
                        </button>
                      ) : (
                        <button
                          type="button"
                          className="btn btn-test"
                          onClick={() => loadSelectedLmstudioModel('embedding')}
                          disabled={lmstudioModelActionLoading}
                        >
                          Load Selected
                        </button>
                      );
                    })()}
                  />
                </>
              )}

              {formData.embedding_provider === 'omlx' && (
                <>
                  <div className="form-group">
                    <label>oMLX API Key</label>
                    <input
                      type="password"
                      value={formData.omlx_api_key || ''}
                      onChange={(e) => setFormData({ ...formData, omlx_api_key: e.target.value })}
                      placeholder="optional"
                      autoComplete="off"
                    />
                    <p className="field-help">
                      Optional. Leave blank if oMLX is running without authentication.
                    </p>
                  </div>
                  <OllamaConnectionForm
                    protocol={formData.omlx_protocol || DEFAULT_OMLX_PROTOCOL}
                    host={formData.omlx_host || ''}
                    port={formData.omlx_port ?? ''}
                    model={formData.embedding_model || ''}
                    connected={embeddingModelsLoaded && formData.embedding_provider === 'omlx'}
                    connecting={embeddingModelsFetching}
                    error={formData.embedding_provider === 'omlx' ? embeddingModelsError : null}
                    models={embeddingModels.map((m) => ({
                      id: m.id,
                      name: m.name,
                      dimensions: m.dimensions,
                      context_limit: m.context_limit,
                    }))}
                    providerLabel="oMLX"
                    defaultPort={DEFAULT_OMLX_PORT}
                    hostPlaceholder={DEFAULT_OMLX_HOST}
                    modelLabel="Embedding Model"
                    modelPlaceholder="bge-m3"
                    connectedHelpText="Select an embedding model from oMLX."
                    disconnectedHelpText='Click "Fetch Models" to discover oMLX models, or enter a model id manually.'
                    onProtocolChange={(protocol) => {
                      setFormData({ ...formData, omlx_protocol: protocol });
                      resetEmbeddingModelsState();
                    }}
                    onHostChange={(host) => {
                      setFormData({ ...formData, omlx_host: host });
                      resetEmbeddingModelsState();
                    }}
                    onPortChange={(port) => {
                      setFormData({ ...formData, omlx_port: port });
                      resetEmbeddingModelsState();
                    }}
                    onModelChange={(model) => setFormData({ ...formData, embedding_model: model })}
                    onFetchModels={fetchOmlxEmbeddingModels}
                  />
                  <p className="field-help">
                    oMLX uses its OpenAI-compatible embeddings endpoint; non-embedding models may
                    appear but fail dimension probing.
                  </p>
                </>
              )}

              {formData.embedding_provider === 'openai_compatible' && (
                <div id="embedding-provider-config-openai-compatible">
                  <p id="openai-compatible-embedding-connection-help" className="field-help">
                    This shared connection is also used by the OpenAI-compatible LLM provider.
                  </p>
                  <div
                    className="form-group"
                    id="setting-openai-compatible-embedding-provider-name"
                  >
                    <label htmlFor="openai-compatible-embedding-provider-name">Provider Name</label>
                    <input
                      id="openai-compatible-embedding-provider-name"
                      type="text"
                      maxLength={80}
                      autoComplete="off"
                      aria-describedby="openai-compatible-embedding-connection-help"
                      value={formData.openai_compatible_provider_name || ''}
                      onChange={(event) =>
                        setFormData({
                          ...formData,
                          openai_compatible_provider_name: event.target.value,
                        })
                      }
                    />
                  </div>
                  <div className="form-group" id="setting-openai-compatible-embedding-base-url">
                    <label htmlFor="openai-compatible-embedding-base-url">Base URL</label>
                    <input
                      id="openai-compatible-embedding-base-url"
                      type="url"
                      autoComplete="off"
                      aria-describedby="openai-compatible-embedding-connection-help"
                      value={formData.openai_compatible_base_url || ''}
                      onChange={(event) => {
                        const nextBaseUrl = event.target.value;
                        const rootChanged =
                          normalizeCompatibleBaseUrl(nextBaseUrl) !==
                          normalizeCompatibleBaseUrl(formData.openai_compatible_base_url);
                        setFormData({
                          ...formData,
                          openai_compatible_base_url: nextBaseUrl,
                          openai_compatible_api_key:
                            rootChanged &&
                            formData.openai_compatible_api_key === openAiCompatibleLoadedKey
                              ? ''
                              : formData.openai_compatible_api_key,
                        });
                        if (rootChanged) {
                          resetLlmModelsState();
                          resetEmbeddingModelsState();
                        }
                      }}
                    />
                  </div>
                  <div className="form-group" id="setting-openai-compatible-embedding-api-key">
                    <label htmlFor="openai-compatible-embedding-api-key">API Key</label>
                    <input
                      id="openai-compatible-embedding-api-key"
                      type="password"
                      autoComplete="off"
                      value={formData.openai_compatible_api_key || ''}
                      onChange={(event) => {
                        setFormData({ ...formData, openai_compatible_api_key: event.target.value });
                        setOpenAiCompatibleLoadedKey('');
                        resetLlmModelsState();
                        resetEmbeddingModelsState();
                      }}
                      placeholder="optional"
                    />
                  </div>
                  <div className="form-group" id="setting-openai-compatible-embedding-model">
                    <label htmlFor="openai-compatible-embedding-model">Embedding Model</label>
                    <div className="input-with-button">
                      <input
                        id="openai-compatible-embedding-model"
                        type="text"
                        autoComplete="off"
                        aria-describedby="openai-compatible-embedding-model-help"
                        value={formData.embedding_model || ''}
                        onChange={(event) =>
                          setFormData({ ...formData, embedding_model: event.target.value })
                        }
                      />
                      <button
                        type="button"
                        className={`btn btn-test${embeddingModelsLoaded ? ' btn-connected' : ''}`}
                        onClick={() =>
                          fetchEmbeddingModels(
                            'openai_compatible',
                            formData.openai_compatible_api_key || '',
                            formData.openai_compatible_base_url,
                          )
                        }
                        disabled={
                          embeddingModelsFetching || !formData.openai_compatible_base_url?.trim()
                        }
                      >
                        {embeddingModelsFetching
                          ? 'Fetching...'
                          : embeddingModelsLoaded
                            ? 'Loaded'
                            : 'Fetch Models'}
                      </button>
                    </div>
                    {embeddingModelsError && (
                      <p className="field-error" role="alert">
                        {embeddingModelsError}
                      </p>
                    )}
                    <p id="openai-compatible-embedding-model-help" className="field-help">
                      Enter a model ID or fetch models from the shared connection. Fetching tests
                      the embedding endpoint and can make a billable provider call.
                    </p>
                    {embeddingModelsLoaded && embeddingModels.length === 0 && (
                      <p className="field-error" role="alert">
                        No embedding-capable models returned. Enter a model ID manually.
                      </p>
                    )}
                    {embeddingModelsLoaded && embeddingModels.length > 0 && (
                      <select
                        aria-label="Discovered embedding models"
                        value={formData.embedding_model || ''}
                        onChange={(event) =>
                          setFormData({ ...formData, embedding_model: event.target.value })
                        }
                      >
                        <option value="">Enter a model manually...</option>
                        {embeddingModels.map((model) => (
                          <option key={model.id} value={model.id}>
                            {model.name || model.id}
                          </option>
                        ))}
                      </select>
                    )}
                  </div>
                </div>
              )}

              {hostedEmbeddingProviderConfig && (
                <>
                  {hostedEmbeddingProviderConfig.apiKeyField && (
                    <div className="form-group">
                      <label>{hostedEmbeddingProviderConfig.label} API Key</label>
                      <input
                        type="password"
                        value={hostedEmbeddingProviderConfig.apiKeyField.value}
                        onChange={(e) => {
                          setFormData({ ...formData, openrouter_api_key: e.target.value });
                          resetEmbeddingModelsState();
                        }}
                        placeholder={hostedEmbeddingProviderConfig.apiKeyField.placeholder}
                        autoComplete="off"
                      />
                    </div>
                  )}
                  <FetchableModelField
                    idPrefix="hosted-embedding-model"
                    label="Embedding Model"
                    value={formData.embedding_model || ''}
                    onChange={(embedding_model) => setFormData({ ...formData, embedding_model })}
                    models={embeddingModels.map((model) => ({
                      id: model.id,
                      label: `${model.name}${model.dimensions ? ` (${model.dimensions} dims)` : ''}`,
                    }))}
                    loaded={embeddingModelsLoaded}
                    fetching={embeddingModelsFetching}
                    error={embeddingModelsError}
                    onFetch={() =>
                      fetchEmbeddingModels(
                        hostedEmbeddingProviderConfig.provider,
                        hostedEmbeddingProviderConfig.apiKey,
                      )
                    }
                    fetchDisabled={!hostedEmbeddingProviderConfig.apiKey}
                    placeholder={hostedEmbeddingProviderConfig.modelPlaceholder}
                    selectPlaceholder="Select a model..."
                    help={
                      embeddingModelsLoaded
                        ? hostedEmbeddingProviderConfig.loadedHelp()
                        : hostedEmbeddingProviderConfig.unloadedHelp
                    }
                  />

                  {/* Embedding Dimensions (only for text-embedding-3-* models) */}
                  {(hostedEmbeddingProviderConfig.provider === 'openai' ||
                    hostedEmbeddingProviderConfig.provider === 'openai_codex') &&
                    formData.embedding_model?.startsWith('text-embedding-3') && (
                      <div className="form-group">
                        <label>Embedding Dimensions</label>
                        <input
                          type="number"
                          min="256"
                          max="3072"
                          step="1"
                          value={formData.embedding_dimensions ?? ''}
                          onChange={(e) => {
                            const val = e.target.value ? parseInt(e.target.value, 10) : null;
                            setFormData({ ...formData, embedding_dimensions: val });
                          }}
                          placeholder="Default (model max)"
                        />
                        <p className="field-help">
                          Controls the output size of embeddings. Lower values = faster search and
                          less storage, but slightly reduced accuracy.{' '}
                          <strong>Recommended: 1536</strong> for best balance. Values over 2000
                          disable fast indexed search (pgvector limit). Changing this requires a
                          full re-index of all filesystem indexes.
                        </p>
                      </div>
                    )}
                </>
              )}

              {/* Advanced Embedding Settings */}
              <details style={{ marginBottom: '16px' }} id="setting-embedding_advanced">
                <summary className="settings-advanced-summary">Advanced Settings</summary>

                <div className="form-row">
                  <div className="form-group" style={{ flex: 1 }}>
                    <label>Embedding Timeout (seconds)</label>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                      <input
                        type="range"
                        min="30"
                        max="600"
                        step="10"
                        style={{ flex: 1 }}
                        value={
                          formData.ollama_embedding_timeout_seconds ??
                          settings?.ollama_embedding_timeout_seconds ??
                          180
                        }
                        onChange={(e) =>
                          setFormData({
                            ...formData,
                            ollama_embedding_timeout_seconds: parseInt(e.target.value, 10),
                          })
                        }
                      />
                      <span
                        style={{
                          minWidth: '48px',
                          textAlign: 'right',
                          fontFamily: 'var(--font-mono)',
                        }}
                      >
                        {formData.ollama_embedding_timeout_seconds ??
                          settings?.ollama_embedding_timeout_seconds ??
                          180}
                        s
                      </span>
                    </div>
                    <p className="field-help">
                      Maximum time allowed per embedding sub-batch for any embedding provider. If a
                      batch times out, it is automatically retried with a smaller batch size.
                      Increase for slow hardware or large embedding models.
                    </p>
                  </div>
                </div>

                <IndexingResourcesSettings
                  settings={settings}
                  formData={formData}
                  setFormData={setFormData}
                  status={indexingResources.data}
                  stale={indexingResources.stale}
                />

                {/* OCR Settings */}
                <div id="setting-ocr" style={{ marginTop: '1rem' }}>
                  <h4 style={{ margin: '0 0 4px' }}>OCR Settings</h4>
                  <p className="field-help" style={{ marginBottom: '12px' }}>
                    Configure default OCR (Optical Character Recognition) mode for extracting text
                    from images during indexing.
                  </p>

                  <div className="settings-ocr-grid" id="settings-ocr-controls">
                    <div className="form-group" style={{ flex: 1 }}>
                      <label htmlFor="settings-default-ocr-mode">Default OCR Mode</label>
                      <select
                        id="settings-default-ocr-mode"
                        value={formData.default_ocr_mode || 'disabled'}
                        onChange={(e) => {
                          const newMode = e.target.value as OcrMode;
                          setFormData({
                            ...formData,
                            default_ocr_mode: newMode,
                          });
                          if (newMode !== 'vision') {
                            setVisionModelsError(null);
                          }
                        }}
                      >
                        <option value="disabled">Disabled (skip images)</option>
                        <option value="tesseract">Tesseract (fast, traditional OCR)</option>
                        <option value="vision">Vision Model (semantic OCR with AI)</option>
                      </select>
                      <p className="field-help">
                        {formData.default_ocr_mode === 'disabled' && (
                          <>Image files will be skipped during indexing.</>
                        )}
                        {formData.default_ocr_mode === 'tesseract' && (
                          <>
                            Fast traditional OCR using Tesseract. Good for screenshots and scanned
                            documents with clear text.
                          </>
                        )}
                        {formData.default_ocr_mode === 'vision' && (
                          <>
                            Semantic OCR using a vision-capable model. Better at understanding
                            complex layouts, handwriting, and context.
                          </>
                        )}
                      </p>
                    </div>

                    {formData.default_ocr_mode === 'vision' && (
                      <div className="form-group" style={{ flex: 1 }}>
                        <label htmlFor="settings-vision-ocr-provider">Vision OCR Provider</label>
                        <select
                          id="settings-vision-ocr-provider"
                          value={selectedOcrProvider || ''}
                          onChange={(e) => {
                            const provider = e.target.value
                              ? (e.target.value as OcrProvider)
                              : null;
                            setFormData({
                              ...formData,
                              default_ocr_mode: 'vision',
                              default_ocr_provider: provider,
                              default_ocr_vision_model: null,
                            });
                            setVisionModels([]);
                            setVisionModelsError(null);
                          }}
                        >
                          <option value="">Select a provider</option>
                          {Object.entries(OCR_PROVIDER_LABELS).map(([provider, label]) => (
                            <option key={provider} value={provider}>
                              {label}
                            </option>
                          ))}
                        </select>
                        <p className="field-help">
                          {selectedOcrProvider === 'claude_code' ||
                          selectedOcrProvider === 'openai_codex'
                            ? 'Uses the connected subscription configured in LLM Configuration. Load checks metadata only and never sends a browser token.'
                            : 'Uses provider keys and server settings saved in LLM Configuration. Save changes there before loading; Load checks metadata only and does not run OCR.'}
                        </p>
                        {(selectedOcrProvider === 'claude_code' ||
                          selectedOcrProvider === 'openai_codex') && (
                          <p
                            className={
                              (
                                selectedOcrProvider === 'claude_code'
                                  ? claudeCodeStatusError
                                  : subscriptionStatusError
                              )
                                ? 'field-error'
                                : 'field-help'
                            }
                            role={
                              (
                                selectedOcrProvider === 'claude_code'
                                  ? claudeCodeStatusError
                                  : subscriptionStatusError
                              )
                                ? 'alert'
                                : undefined
                            }
                            aria-live="polite"
                          >
                            {selectedOcrProvider === 'claude_code'
                              ? claudeCodeStatusError
                                ? `Claude Code setup check failed: ${claudeCodeStatusError}`
                                : claudeCodeAuthStatus && !claudeCodeAuthStatus.installed
                                  ? `Claude Code CLI missing.${claudeCodeAuthStatus.error ? ` ${claudeCodeAuthStatus.error}` : ''}`
                                  : claudeCodeAuthStatus?.connected ||
                                      settings?.has_claude_code_auth
                                    ? 'Claude Code subscription connected.'
                                    : `Claude Code subscription not configured.${claudeCodeAuthStatus?.error ? ` ${claudeCodeAuthStatus.error}` : ''}`
                              : openAiCodexAuthStatus?.connected || settings?.has_openai_codex_auth
                                ? 'OpenAI Codex subscription connected.'
                                : subscriptionStatusError
                                  ? `OpenAI Codex setup check failed: ${subscriptionStatusError}`
                                  : 'OpenAI Codex subscription not configured.'}{' '}
                            <button
                              type="button"
                              className="btn-link"
                              onClick={openLlmProviderSetup}
                            >
                              Open LLM setup
                            </button>
                          </p>
                        )}
                      </div>
                    )}

                    {formData.default_ocr_mode === 'vision' && (
                      <div className="form-group" style={{ flex: 1 }}>
                        <label htmlFor="settings-vision-ocr-model">Vision Model</label>
                        <div className="input-with-button input-with-actions">
                          <select
                            id="settings-vision-ocr-model"
                            value={formData.default_ocr_vision_model || ''}
                            onChange={(e) =>
                              setFormData({
                                ...formData,
                                default_ocr_vision_model: e.target.value || null,
                              })
                            }
                            style={{ flex: 1 }}
                          >
                            <option value="">Select a model</option>
                            {formData.default_ocr_vision_model &&
                              !visionModels.some(
                                (model) => model.name === formData.default_ocr_vision_model,
                              ) && (
                                <option value={formData.default_ocr_vision_model}>
                                  {formData.default_ocr_vision_model}
                                </option>
                              )}
                            {visionModels.map((model) => (
                              <option
                                key={`${model.provider || selectedOcrProvider}:${model.name}`}
                                value={model.name}
                              >
                                {model.name}
                              </option>
                            ))}
                          </select>
                          <button
                            type="button"
                            className="btn btn-secondary btn-sm"
                            onClick={fetchVisionModels}
                            disabled={visionModelsLoading}
                          >
                            {visionModelsLoading ? 'Loading...' : 'Load'}
                          </button>
                        </div>
                        {visionModelsError && (
                          <p className="field-error" role="alert">
                            {visionModelsError}
                          </p>
                        )}
                        <p className="field-help">
                          Select a {selectedOcrProviderLabel} vision model for semantic OCR. Load
                          checks provider metadata without running a vision request.
                        </p>
                      </div>
                    )}

                    {formData.default_ocr_mode === 'vision' && (
                      <div className="form-group">
                        <label htmlFor="settings-ocr-concurrency">Concurrency</label>
                        <input
                          id="settings-ocr-concurrency"
                          type="number"
                          min={1}
                          max={10}
                          value={formData.ocr_concurrency_limit ?? 1}
                          onChange={(e) =>
                            setFormData({
                              ...formData,
                              ocr_concurrency_limit: Math.max(
                                1,
                                Math.min(10, parseInt(e.target.value) || 1),
                              ),
                            })
                          }
                          style={{ width: '80px' }}
                        />
                        <p className="field-help">
                          {selectedOcrProvider &&
                          ['ollama', 'omlx', 'lmstudio', 'llama_cpp'].includes(selectedOcrProvider)
                            ? 'Parallel OCR requests. Higher values use more local VRAM.'
                            : 'Parallel OCR requests. Hosted providers apply their own quota and rate limits.'}
                        </p>
                      </div>
                    )}
                  </div>

                  {formData.default_ocr_mode === 'vision' && (
                    <div
                      className="form-group"
                      style={{ marginTop: '-0.5rem', marginBottom: '1rem' }}
                    >
                      {selectedOcrProvider &&
                        ['openai', 'anthropic', 'openrouter'].includes(selectedOcrProvider) && (
                          <p className="field-help" style={{ marginBottom: '8px' }}>
                            <span style={{ color: 'var(--color-warning)' }}>
                              <strong>API cost note:</strong> {selectedOcrProviderLabel} vision OCR
                              sends image content to the selected model for each processed image.
                              Cost and latency vary by model, image size, and OCR concurrency.
                            </span>
                          </p>
                        )}
                      {(selectedOcrProvider === 'claude_code' ||
                        selectedOcrProvider === 'openai_codex') && (
                        <p className="field-help">
                          <span style={{ color: 'var(--color-warning)' }}>
                            <strong>Subscription note:</strong> OCR sends images through your
                            connected subscription and uses its quota and rate limits.
                          </span>
                        </p>
                      )}
                      <p className="field-help">
                        <span style={{ color: 'var(--color-warning)' }}>
                          <strong>Performance note:</strong> Vision models are usually slower than
                          Tesseract depending on provider and model size.
                          <button
                            type="button"
                            onClick={() => setShowOcrRecommendations(!showOcrRecommendations)}
                            title="View model recommendations"
                            style={{
                              background: 'none',
                              border: 'none',
                              cursor: 'pointer',
                              marginLeft: '4px',
                              padding: 0,
                              color: 'inherit',
                              verticalAlign: 'middle',
                              display: 'inline-flex',
                              alignItems: 'center',
                            }}
                          >
                            <Info size="1em" />
                          </button>
                        </span>
                        {showOcrRecommendations && (
                          <div
                            style={{
                              marginTop: '12px',
                              padding: '12px',
                              backgroundColor: 'var(--color-input-bg)',
                              border: '1px solid var(--color-border)',
                              borderRadius: '6px',
                              fontSize: '0.9em',
                              color: 'var(--text-color, inherit)',
                            }}
                          >
                            Use the smallest vision-capable model that reliably reads your document
                            style. Local models trade speed for privacy and cost control; hosted
                            models are often easier to operate but depend on API limits.
                          </div>
                        )}
                      </p>
                    </div>
                  )}
                </div>
              </details>

              <div className="form-actions">
                <button
                  type="button"
                  className="btn"
                  onClick={handleSaveEmbedding}
                  disabled={embeddingSaving}
                >
                  {embeddingSaving ? 'Saving...' : 'Save Embedding and OCR Configuration'}
                </button>
              </div>
            </fieldset>
          </SettingsAccordionSection>

          {/* Authentication Provider Configuration */}
          <SettingsAccordionSection
            id="authentication"
            title="Authentication Providers"
            open={openAccordionSections.authentication}
            onToggle={handleToggleAccordionSection}
            status={authenticationProviderStatus}
          >
            <fieldset>
              <legend>Authentication Providers</legend>
              <p className="fieldset-help">
                Both providers can be configured independently. Login attempts are tried in order:
                the env-based local admin, then internal users, then LDAP. OAuth and PKCE clients
                continue to use the existing login and token endpoints.
              </p>

              <div className="form-row">
                <div className="form-group">
                  <label>Configure</label>
                  <select
                    value={activeAuthProvider.value}
                    onChange={(e) =>
                      setActiveAuthProviderValue(
                        e.target.value as (typeof AUTH_PROVIDER_OPTIONS)[number]['value'],
                      )
                    }
                  >
                    {AUTH_PROVIDER_OPTIONS.map((provider) => (
                      <option key={provider.value} value={provider.value}>
                        {provider.label}
                      </option>
                    ))}
                  </select>
                  <p className="field-help">{activeAuthProvider.description}</p>
                </div>

                {authProviderConfig && (
                  <div className="form-group">
                    <label>Internal Users</label>
                    <div className="auth-provider-toggle-control">
                      <label
                        className="toggle-switch"
                        title={authProviderConfig.local_users_enabled ? 'Enabled' : 'Disabled'}
                      >
                        <input
                          type="checkbox"
                          checked={authProviderConfig.local_users_enabled}
                          onChange={(e) =>
                            setAuthProviderConfig({
                              ...authProviderConfig,
                              local_users_enabled: e.target.checked,
                            })
                          }
                        />
                        <span className="toggle-slider"></span>
                      </label>
                      <span className="auth-provider-toggle-state">
                        {authProviderConfig.local_users_enabled ? 'Enabled' : 'Disabled'}
                      </span>
                    </div>
                    <p className="field-help auth-provider-help-tight">
                      When disabled, only the env-based local admin and LDAP (if configured) can
                      sign in.
                    </p>
                  </div>
                )}
              </div>

              {authProviderConfig && (
                <div className="form-group" id="setting-authentication_totp_policy">
                  <h4>Two-Factor Authentication</h4>
                  <p className="fieldset-help auth-provider-help-tight">
                    TOTP uses authenticator apps and encrypted server-side secrets. Passkeys use
                    WebAuthn credentials stored on the user's device. Required users are forced to
                    enroll after password or LDAP verification before app access is granted.
                  </p>

                  <div className="form-group">
                    <label>Allowed methods</label>
                    <div className="form-row" style={{ alignItems: 'center' }}>
                      {(['totp', 'webauthn'] as MfaMethod[]).map((method) => {
                        const allowed = (
                          authProviderConfig.mfa_allowed_methods ?? ['totp']
                        ).includes(method);
                        const isLast =
                          allowed && (authProviderConfig.mfa_allowed_methods ?? []).length === 1;
                        return (
                          <label
                            key={method}
                            className="checkbox-label"
                            style={{ marginRight: '1rem' }}
                          >
                            <input
                              type="checkbox"
                              checked={allowed}
                              disabled={isLast}
                              onChange={() => {
                                const current = new Set(
                                  authProviderConfig.mfa_allowed_methods ?? [],
                                );
                                if (current.has(method)) {
                                  if (current.size > 1) {
                                    current.delete(method);
                                  }
                                } else {
                                  current.add(method);
                                }
                                const nextAllowedMethods = Array.from(current);
                                const currentDefault = authProviderConfig.mfa_default_method;
                                const nextDefault =
                                  currentDefault && nextAllowedMethods.includes(currentDefault)
                                    ? currentDefault
                                    : null;
                                setAuthProviderConfig({
                                  ...authProviderConfig,
                                  mfa_allowed_methods: nextAllowedMethods,
                                  mfa_default_method: nextDefault,
                                });
                              }}
                            />
                            <span>
                              {method === 'totp'
                                ? 'Authenticator app (TOTP)'
                                : 'Passkeys (WebAuthn)'}
                            </span>
                          </label>
                        );
                      })}
                    </div>
                    {(authProviderConfig.mfa_allowed_methods ?? []).length === 1 && (
                      <p className="field-help">At least one method must remain enabled.</p>
                    )}
                  </div>

                  <div className="form-group">
                    <label htmlFor="mfa-default-method">Default method</label>
                    <select
                      id="mfa-default-method"
                      value={authProviderConfig.mfa_default_method ?? ''}
                      onChange={(e) =>
                        setAuthProviderConfig({
                          ...authProviderConfig,
                          mfa_default_method: (e.target.value as MfaMethod) || null,
                        })
                      }
                    >
                      <option value="">No default (let users choose)</option>
                      {(authProviderConfig.mfa_allowed_methods ?? []).map((method) => (
                        <option key={method} value={method}>
                          {method === 'totp' ? 'Authenticator app (TOTP)' : 'Passkeys (WebAuthn)'}
                        </option>
                      ))}
                    </select>
                    <p className="field-help">
                      When set, users without their own preferred method see this option first at
                      sign in.
                    </p>
                  </div>

                  <div className="form-row">
                    <div className="form-group">
                      <label>TOTP Policy</label>
                      <select
                        value={authProviderConfig.totp_policy}
                        onChange={(e) =>
                          setAuthProviderConfig({
                            ...authProviderConfig,
                            totp_policy: e.target.value as AuthProviderConfig['totp_policy'],
                          })
                        }
                      >
                        <option value="optional">Optional self-service</option>
                        <option value="required_all">Required for all users</option>
                        <option value="required_admins_groups">
                          Required for admins and groups
                        </option>
                      </select>
                      <p className="field-help">
                        Optional mode still requires MFA for users who have enrolled voluntarily.
                      </p>
                    </div>
                    <div className="form-group">
                      <label>Remember Device Duration</label>
                      <input
                        type="number"
                        min={1}
                        max={365}
                        value={authProviderConfig.totp_remember_device_days}
                        onChange={(e) =>
                          setAuthProviderConfig({
                            ...authProviderConfig,
                            totp_remember_device_days: parseInt(e.target.value, 10) || 30,
                          })
                        }
                      />
                      <p className="field-help">
                        Trusted browser devices can skip MFA for this many days.
                      </p>
                    </div>
                  </div>
                  {authProviderConfig.totp_policy === 'required_admins_groups' && (
                    <div className="form-group">
                      <label>Required MFA Groups</label>
                      <CheckboxDropdown
                        options={authGroups.map((group) => ({
                          id: group.id,
                          label: group.display_name,
                          description:
                            group.provider === 'ldap' ? group.source_dn || group.key : group.key,
                        }))}
                        selectedIds={authProviderConfig.totp_required_group_ids}
                        onChange={(ids) =>
                          setAuthProviderConfig({
                            ...authProviderConfig,
                            totp_required_group_ids: ids,
                          })
                        }
                        placeholder="Admins only"
                        searchPlaceholder="Search auth groups..."
                      />
                      <p className="field-help">
                        Admin users always require MFA in this mode. Selected group members require
                        it too.
                      </p>
                    </div>
                  )}
                </div>
              )}

              {activeAuthProvider.value === 'local_managed' && (
                <>
                  <div className="form-group">
                    <h4>Internal Users &amp; Groups</h4>
                    <p className="fieldset-help auth-provider-help-tight">
                      Create local users and groups from focused dialogs to keep this page compact.
                    </p>
                    <div className="auth-provider-actions-row auth-provider-launchers">
                      <button
                        type="button"
                        className="btn btn-secondary"
                        onClick={() => {
                          setShowCreateLocalUserModal(true);
                        }}
                      >
                        Create Internal User
                      </button>
                      <button
                        type="button"
                        className="btn btn-secondary"
                        onClick={openManageAuthGroupsModal}
                      >
                        <Pencil size={16} />
                        Manage Group Memberships
                      </button>
                      <button
                        type="button"
                        className="btn btn-secondary"
                        id="settings-manage-access-btn"
                        onClick={() => setShowAccessLevelsModal(true)}
                      >
                        <KeyRound size={16} />
                        Manage Access Levels
                      </button>
                    </div>
                  </div>
                </>
              )}

              {activeAuthProvider.value === 'ldap' && (
                <>
                  <h4 style={{ margin: '0 0 4px' }}>Server Connection</h4>
                  <p className="fieldset-help">Connect to your LDAP or Active Directory server.</p>

                  <div className="form-row-4 settings-ldap-connection-grid">
                    <div className="form-group">
                      <label>Protocol</label>
                      <select
                        value={ldapFormData.ldap_protocol}
                        onChange={(e) => {
                          const protocol = e.target.value as 'ldap' | 'ldaps';
                          const defaultPort = protocol === 'ldaps' ? 636 : 389;
                          setLdapFormData({
                            ...ldapFormData,
                            ldap_protocol: protocol,
                            ldap_port: defaultPort,
                          });
                        }}
                      >
                        <option value="ldaps">ldaps://</option>
                        <option value="ldap">ldap://</option>
                      </select>
                    </div>
                    <div className="form-group">
                      <label>Host</label>
                      <input
                        type="text"
                        value={ldapFormData.ldap_host}
                        onChange={(e) =>
                          setLdapFormData({ ...ldapFormData, ldap_host: e.target.value })
                        }
                        placeholder="ldap.example.com"
                      />
                    </div>
                    <div className="form-group">
                      <label>Port</label>
                      <input
                        type="number"
                        value={ldapFormData.ldap_port}
                        onChange={(e) =>
                          setLdapFormData({
                            ...ldapFormData,
                            ldap_port: parseInt(e.target.value, 10) || 636,
                          })
                        }
                      />
                    </div>
                  </div>

                  {ldapFormData.ldap_protocol === 'ldaps' && (
                    <div className="form-group">
                      <label className="checkbox-label">
                        <input
                          type="checkbox"
                          checked={ldapFormData.allow_self_signed}
                          onChange={(e) =>
                            setLdapFormData({
                              ...ldapFormData,
                              allow_self_signed: e.target.checked,
                            })
                          }
                          style={{ marginRight: '0.5rem' }}
                        />
                        <span>Allow self-signed certificates</span>
                      </label>
                      <p className="field-help">
                        Skip SSL certificate validation. Use only for testing or with internal CAs.
                      </p>
                    </div>
                  )}

                  <div className="form-row-3 ldap-bind-row">
                    <div className="form-group">
                      <label>Bind DN / Username</label>
                      <input
                        type="text"
                        value={ldapFormData.bind_dn}
                        onChange={(e) =>
                          setLdapFormData({ ...ldapFormData, bind_dn: e.target.value })
                        }
                        placeholder="user@domain.com or CN=admin,DC=example,DC=com"
                      />
                      <p className="field-help">
                        AD: user@domain.com or DOMAIN\user. OpenLDAP: full DN like
                        cn=admin,dc=example,dc=com
                      </p>
                    </div>
                    <div className="form-group">
                      <label>Bind Password</label>
                      <input
                        type="password"
                        value={ldapFormData.bind_password}
                        onChange={(e) =>
                          setLdapFormData({ ...ldapFormData, bind_password: e.target.value })
                        }
                        placeholder={ldapConfig?.bind_dn ? '(password saved)' : 'Enter password'}
                      />
                    </div>
                    <div className="form-group ldap-bind-test-group">
                      <label>Connection Test</label>
                      <button
                        type="button"
                        className="btn btn-secondary"
                        onClick={handleTestLdapConnection}
                        disabled={ldapTestDisabled}
                      >
                        {ldapTesting ? 'Testing...' : 'Test Connection & Discover'}
                      </button>
                    </div>
                  </div>

                  {ldapTestResult && (
                    <p
                      className={`fieldset-help ${ldapTestResult.success ? 'connection-status success' : 'connection-status error'}`}
                    >
                      {ldapTestResult.message}
                    </p>
                  )}

                  {ldapDiscoveredOus.length > 0 && (
                    <>
                      <h4 style={{ margin: '1rem 0 4px' }}>Search Configuration</h4>
                      <p className="fieldset-help">
                        Discovered from your directory. Refine where users and groups are looked up.
                      </p>
                      <div className="form-row">
                        <div className="form-group">
                          <label>User Search Base</label>
                          <select
                            value={ldapFormData.user_search_base}
                            onChange={(e) =>
                              setLdapFormData({ ...ldapFormData, user_search_base: e.target.value })
                            }
                          >
                            <option value="">Select a search base...</option>
                            {ldapDiscoveredOus.map((ou) => (
                              <option key={ou} value={ou}>
                                {formatDnForDisplay(ou, ldapDiscoveredOus[0] || ou)}
                              </option>
                            ))}
                          </select>
                          <p className="field-help">
                            Where to search for users. Select the root domain to search all users,
                            or a specific OU to limit scope.
                          </p>
                          {ldapFormData.user_search_base && (
                            <p className="field-help" style={{ fontFamily: 'var(--font-mono)' }}>
                              DN: {ldapFormData.user_search_base}
                            </p>
                          )}
                        </div>
                        <div className="form-group">
                          <label>User Search Filter</label>
                          <input
                            type="text"
                            value={ldapFormData.user_search_filter}
                            onChange={(e) =>
                              setLdapFormData({
                                ...ldapFormData,
                                user_search_filter: e.target.value,
                              })
                            }
                            placeholder="(uid={username})"
                          />
                          <p className="field-help">
                            LDAP filter to find users. Use {'{username}'} as placeholder.
                          </p>
                        </div>
                      </div>

                      <div className="form-row">
                        <div className="form-group">
                          <label>Admin Group DNs</label>
                          <CheckboxDropdown
                            options={ldapDiscoveredGroups.map((group) => ({
                              id: group.dn,
                              label: getLdapGroupDisplayName(group, group.dn),
                              description: group.dn,
                            }))}
                            selectedIds={ldapFormData.admin_group_dns}
                            onChange={(ids) =>
                              setLdapFormData({ ...ldapFormData, admin_group_dns: ids })
                            }
                            placeholder="No admin groups selected"
                            searchPlaceholder="Search LDAP groups..."
                          />
                          <p className="field-help">
                            Members of any selected group get admin privileges.
                          </p>
                        </div>
                        <div className="form-group">
                          <label>User Group DNs (optional)</label>
                          <CheckboxDropdown
                            options={ldapDiscoveredGroups.map((group) => ({
                              id: group.dn,
                              label: getLdapGroupDisplayName(group, group.dn),
                              description: group.dn,
                            }))}
                            selectedIds={ldapFormData.user_group_dns}
                            onChange={(ids) =>
                              setLdapFormData({ ...ldapFormData, user_group_dns: ids })
                            }
                            placeholder="Any LDAP user can log in"
                            searchPlaceholder="Search LDAP groups..."
                          />
                          <p className="field-help">
                            If set, users must be members of at least one selected group to login.
                          </p>
                        </div>
                      </div>
                    </>
                  )}

                  {ldapConfig?.server_url && !ldapTestResult?.success && (
                    <div className="form-group">
                      <div className="meta-pills">
                        <span className="meta-pill">
                          <span className="meta-pill-label">Server</span>
                          <span className="meta-pill-value">{ldapConfig.server_url}</span>
                        </span>
                        {ldapConfig.user_search_base && (
                          <span className="meta-pill">
                            <span className="meta-pill-label">Base</span>
                            <span className="meta-pill-value">{ldapConfig.user_search_base}</span>
                          </span>
                        )}
                        {ldapConfig.admin_group_dns.length > 0 && (
                          <span className="meta-pill">
                            <span className="meta-pill-label">Admin Groups</span>
                            <span className="meta-pill-value">
                              {ldapConfig.admin_group_dns.length}
                            </span>
                          </span>
                        )}
                        {ldapConfig.user_group_dns.length > 0 && (
                          <span className="meta-pill">
                            <span className="meta-pill-label">Logon Gates</span>
                            <span className="meta-pill-value">
                              {ldapConfig.user_group_dns.length}
                            </span>
                          </span>
                        )}
                      </div>
                    </div>
                  )}

                  <details style={{ marginBottom: '16px' }} id="setting-authentication_advanced">
                    <summary className="settings-advanced-summary">Advanced Settings</summary>

                    <h4 style={{ margin: '1rem 0 4px' }}>Sync &amp; Cache</h4>
                    <p className="fieldset-help">
                      Controls how LDAP identities are projected into the local database. LDAP
                      passwords are never cached; only identity, groups, and role projection.
                    </p>
                    {authProviderConfig && (
                      <div className="form-row">
                        <div className="form-group">
                          <label className="checkbox-label">
                            <input
                              type="checkbox"
                              checked={authProviderConfig.ldap_lazy_sync_enabled}
                              onChange={(e) =>
                                setAuthProviderConfig({
                                  ...authProviderConfig,
                                  ldap_lazy_sync_enabled: e.target.checked,
                                })
                              }
                              style={{ marginRight: '0.5rem' }}
                            />
                            <span>Lazy sync LDAP identities on login</span>
                          </label>
                          <p className="field-help">
                            When a user authenticates via LDAP, cache their identity and groups
                            locally for the TTL below.
                          </p>
                        </div>
                        <div className="form-group">
                          <label>Cache TTL (minutes)</label>
                          <input
                            type="number"
                            min={1}
                            max={10080}
                            value={authProviderConfig.cache_ttl_minutes}
                            onChange={(e) =>
                              setAuthProviderConfig({
                                ...authProviderConfig,
                                cache_ttl_minutes: parseInt(e.target.value, 10) || 1,
                              })
                            }
                          />
                        </div>
                      </div>
                    )}

                    <h4 style={{ margin: '1rem 0 4px' }}>Pre-import LDAP User</h4>
                    <p className="fieldset-help">
                      Optionally cache an LDAP identity into the local database before they sign in
                      &mdash; useful for assigning role or group overrides ahead of time. The user
                      still authenticates with their LDAP password.
                    </p>
                    <div className="form-group">
                      <label>Search LDAP User</label>
                      <div className="ldap-user-search-row">
                        <div
                          className="ldap-user-search-typeahead"
                          ref={ldapUserSearchContainerRef}
                        >
                          <input
                            type="text"
                            value={ldapUserSearchName}
                            onChange={(e) => {
                              setLdapUserSearchName(e.target.value);
                              setLdapUserPreview(null);
                            }}
                            onKeyUp={() => {
                              if (suppressLdapUserSearchDropdown) {
                                setSuppressLdapUserSearchDropdown(false);
                              }
                            }}
                            onFocus={() => {
                              if (
                                !suppressLdapUserSearchDropdown &&
                                (ldapUserSearchResults.length > 0 ||
                                  ldapUserSearchName.trim().length >= 2)
                              ) {
                                setShowLdapUserSearchResults(true);
                              }
                            }}
                            placeholder={
                              ldapConfigured
                                ? 'Search by username or email'
                                : 'Configure LDAP first'
                            }
                            disabled={!ldapConfigured}
                          />
                          {ldapUserSearching && (
                            <div className="ldap-user-search-status">Searching...</div>
                          )}
                          {showLdapUserSearchResults && ldapUserSearchEnabled && (
                            <div
                              className="ldap-user-search-dropdown"
                              role="listbox"
                              aria-label="LDAP user search results"
                            >
                              {ldapUserSearchResults.length > 0 ? (
                                ldapUserSearchResults.map((profile) => (
                                  <button
                                    key={`${profile.source_dn || profile.username}-${profile.email || ''}`}
                                    type="button"
                                    className="ldap-user-search-option"
                                    onClick={() => handleSelectLdapUserSuggestion(profile)}
                                  >
                                    <span className="ldap-user-search-option-title">
                                      {profile.display_name || profile.username}
                                    </span>
                                    <span className="ldap-user-search-option-meta">
                                      <span className="ldap-user-search-option-username">
                                        {profile.username}
                                      </span>
                                      {profile.email && (
                                        <span className="ldap-user-search-option-email">
                                          {profile.email}
                                        </span>
                                      )}
                                    </span>
                                  </button>
                                ))
                              ) : (
                                <div className="ldap-user-search-empty">No matching LDAP users</div>
                              )}
                            </div>
                          )}
                        </div>
                        <button
                          type="button"
                          className="btn btn-secondary"
                          onClick={handleImportLdapUser}
                          disabled={
                            ldapUserImporting || !ldapConfigured || !ldapUserSearchName.trim()
                          }
                        >
                          {ldapUserImporting ? 'Syncing...' : 'Sync User'}
                        </button>
                      </div>
                    </div>
                    {ldapUserPreview && (
                      <div className="form-group">
                        <div className="meta-pills">
                          <span className="meta-pill">
                            <span className="meta-pill-label">User</span>
                            <span className="meta-pill-value">
                              {ldapUserPreview.display_name || ldapUserPreview.username}
                            </span>
                          </span>
                          <span className="meta-pill">
                            <span className="meta-pill-label">Role</span>
                            <span className="meta-pill-value">{ldapUserPreview.role}</span>
                          </span>
                          <span className="meta-pill">
                            <span className="meta-pill-label">Groups</span>
                            <span className="meta-pill-value">{ldapUserPreview.groups.length}</span>
                          </span>
                        </div>
                      </div>
                    )}
                  </details>
                </>
              )}

              <div className="form-group" style={{ marginTop: '1rem' }}>
                <h4 style={{ margin: '0 0 4px' }}>Current Group Memberships</h4>
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: '0.5rem',
                    marginBottom: 'var(--space-sm)',
                  }}
                >
                  <p className="fieldset-help auth-provider-help-tight" style={{ margin: 0 }}>
                    Internal groups are managed here. LDAP groups are projected from synced LDAP
                    user memberships.
                  </p>
                </div>
                {authGroups.length > 0 && (
                  <div className="meta-pills auth-provider-pills">
                    {authGroups.slice(0, 8).map((group) => {
                      const isLdap = group.provider === 'ldap';
                      const isAdmin = group.role === 'admin';
                      const isLogon = Boolean(group.is_logon_group);
                      const memberPreviews = group.member_previews ?? [];
                      return (
                        <Popover
                          key={group.id}
                          trigger="hover"
                          position="right"
                          content={
                            <div className="auth-group-members-popover">
                              <div className="auth-group-members-popover-header">
                                {group.display_name} members
                              </div>
                              {memberPreviews.length === 0 ? (
                                <div className="auth-group-members-popover-status">
                                  No members in this group.
                                </div>
                              ) : (
                                <ul className="auth-group-members-popover-list">
                                  {memberPreviews.map((member) => {
                                    const displayName = member.display_name || member.username;
                                    return (
                                      <li
                                        key={`${group.id}-${member.username}`}
                                        className="auth-group-members-popover-item"
                                      >
                                        <span className="auth-group-member-display-name">
                                          {displayName}
                                        </span>
                                        <span className="auth-group-member-handle">
                                          @{member.username}
                                        </span>
                                      </li>
                                    );
                                  })}
                                </ul>
                              )}
                            </div>
                          }
                        >
                          <span
                            className={`meta-pill auth-provider-pill auth-provider-pill-${group.provider}${isAdmin ? ' auth-provider-pill-admin' : ''}${isLogon ? ' auth-provider-pill-logon' : ''}`}
                          >
                            <span className="meta-pill-value">{group.display_name}</span>
                            <span className="auth-provider-pill-count">({group.member_count})</span>
                            {isLdap && (
                              <span className="auth-provider-pill-source-badge">LDAP</span>
                            )}
                            {isAdmin && (
                              <span className="auth-provider-pill-admin-badge">Admin</span>
                            )}
                            {isLogon && (
                              <span className="auth-provider-pill-logon-badge">Logon</span>
                            )}
                          </span>
                        </Popover>
                      );
                    })}
                  </div>
                )}
                {authGroups.length === 0 && (
                  <p className="muted" style={{ margin: 0 }}>
                    No groups created yet.
                  </p>
                )}
              </div>

              {authProviderConfig && (
                <AuthenticationTimeouts
                  config={authProviderConfig}
                  onChange={setAuthProviderConfig}
                  onValidityChange={setAuthTimeoutsValid}
                />
              )}

              {authProviderConfig && (
                <div className="form-group">
                  <button
                    type="button"
                    className="btn"
                    onClick={handleSaveAuthProviderConfig}
                    disabled={authProviderConfigSaving}
                  >
                    {authProviderConfigSaving ? 'Saving...' : 'Save Authentication Policy'}
                  </button>
                </div>
              )}
            </fieldset>
          </SettingsAccordionSection>

          <SearchSettingsSection
            open={openAccordionSections.search}
            onToggle={handleToggleAccordionSection}
            formData={formData}
            settings={settings}
            setFormData={setFormData}
            handleSaveSearch={handleSaveSearch}
            searchSaving={searchSaving}
          />

          <AppearanceSettingsSection
            open={openAccordionSections.appearance}
            onToggle={handleToggleAccordionSection}
            formData={formData}
            settings={settings}
            setFormData={setFormData}
            defaultThemePack={defaultThemePack}
            setDefaultThemePack={setDefaultThemePack}
            isAdmin={isAdmin}
            highlightSetting={highlightSetting}
            handleSaveBranding={handleSaveBranding}
            brandingSaving={brandingSaving}
          />

          <ServerBackupRestoreSettingsSection
            open={openAccordionSections['server-backup-restore']}
            onToggle={handleToggleAccordionSection}
            settings={settings}
            onEncryptedArtifactDelivered={onEncryptedArtifactDelivered}
            onServerBackupJobObserved={onServerBackupJobObserved}
            onServerRestoreJobObserved={onServerRestoreJobObserved}
            onServerOperationError={onServerOperationError}
          />

          {/* Security */}
          <SecuritySettingsSection
            open={openAccordionSections.security}
            onToggle={handleToggleAccordionSection}
            formData={formData}
            settings={settings}
            setFormData={setFormData}
            handleSaveSecurity={handleSaveSecurity}
            securitySaving={securitySaving}
            exportPolicyPreview={exportPolicyPreview}
            setExportPolicyPreview={setExportPolicyPreview}
          />
        </div>
      </form>

      <AuthAdminModalHost
        createUserOpen={showCreateLocalUserModal}
        manageGroupsOpen={showManageAuthGroupsModal}
        authGroups={authGroups}
        onAuthGroupsChange={setAuthGroups}
        onCloseCreateUser={() => setShowCreateLocalUserModal(false)}
        onCloseManageGroups={closeManageAuthGroupsModal}
        onNavigateToSetting={onNavigateToSetting}
        toast={toast}
      />
      <AccessLevelsModal
        open={showAccessLevelsModal}
        onClose={() => setShowAccessLevelsModal(false)}
        onChanged={() => setContentProtectionRefreshKey((key) => key + 1)}
        authGroups={authGroups}
        toast={toast}
        onNavigateToSetting={onNavigateToSetting}
      />

      {settings?.updated_at && (
        <p className="muted" style={{ marginTop: '1rem', fontSize: '0.85rem' }}>
          Last updated: {new Date(settings.updated_at).toLocaleString()}
        </p>
      )}

      {/* Chat Models Filter Modal */}
      <ModelFilterModal
        isOpen={showModelFilterModal}
        title="Allowed Chat Models"
        onClose={() => setShowModelFilterModal(false)}
        allModels={allAvailableModels}
        modelsLoading={modelsLoading}
        selectedModels={selectedModels}
        allowedHelpText="Select host-specific model rows to allow them in chat. Selecting every row stores the default all-models setting."
        toggleModel={toggleModel}
        selectAll={selectAllModels}
        deselectAll={deselectAllModels}
        onSaveAllowed={saveModelFilter}
      />

      {/* OpenAPI Models Filter Modal */}
      <ModelFilterModal
        isOpen={showOpenapiModelModal}
        title="Allowed OpenAPI Models"
        onClose={() => setShowOpenapiModelModal(false)}
        allModels={openapiAvailableModels}
        modelsLoading={openapiModelsLoading}
        selectedModels={selectedOpenapiModels}
        allowedHelpText="Select host-specific model rows to expose via the /v1/models endpoint for external clients."
        toggleModel={toggleOpenapiModel}
        selectAll={selectAllOpenapiModels}
        deselectAll={deselectAllOpenapiModels}
        onSaveAllowed={saveOpenapiModelFilter}
      />

      {/* User Space Preview Sandbox Modal */}
      {showSandboxModal && (
        <div className="modal-overlay" onClick={() => setShowSandboxModal(false)}>
          <div className="modal-content modal-medium" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h3>User Space Preview Sandbox</h3>
              <button className="modal-close" onClick={() => setShowSandboxModal(false)}>
                &times;
              </button>
            </div>
            <div className="modal-body">
              <p className="field-help" style={{ margin: '0 0 0.75rem 0' }}>
                Control which HTML iframe sandbox flags are granted to User Space previews. Broader
                navigation and origin-related flags reduce iframe isolation. Chat HTML components
                built by the assistant use the same flags, except allow-same-origin and
                top-navigation flags, which are always withheld for in-chat components.
              </p>
              <div className="model-filter-actions">
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() =>
                    setUserSpacePreviewSandboxFlags(
                      userspacePreviewSettings?.userspace_preview_sandbox_default_flags ?? [],
                    )
                  }
                >
                  Use Default
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() =>
                    setUserSpacePreviewSandboxFlags(
                      getUserSpacePreviewSandboxFlagValues(
                        userspacePreviewSettings?.userspace_preview_sandbox_flag_options ?? [],
                      ),
                    )
                  }
                >
                  Allow All
                </button>
                <button
                  type="button"
                  className="btn btn-sm btn-secondary"
                  onClick={() => setUserSpacePreviewSandboxFlags([])}
                >
                  Clear All
                </button>
                <span className="muted" style={{ marginLeft: 'auto' }}>
                  {effectiveUserSpacePreviewSandboxFlags.length} of{' '}
                  {(userspacePreviewSettings?.userspace_preview_sandbox_flag_options ?? []).length}{' '}
                  enabled
                </span>
              </div>
              <div className="model-filter-list">
                {(userspacePreviewSettings?.userspace_preview_sandbox_flag_options ?? []).map(
                  (option) => {
                    const checked = effectiveUserSpacePreviewSandboxFlags.includes(option.value);
                    return (
                      <label key={option.value} className="model-filter-item">
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => handleToggleUserSpacePreviewSandboxFlag(option.value)}
                        />
                        <span className="model-filter-name">
                          <strong>{option.value}</strong>
                          <span
                            style={{
                              display: 'block',
                              fontWeight: 400,
                              fontSize: '0.85em',
                              color: 'var(--color-text-muted)',
                            }}
                          >
                            {option.description}
                          </span>
                        </span>
                      </label>
                    );
                  },
                )}
              </div>
            </div>
            <div className="modal-footer">
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => setShowSandboxModal(false)}
              >
                Cancel
              </button>
              <button
                type="button"
                className="btn"
                onClick={async () => {
                  await handleSaveUserSpacePreviewSandbox();
                  setShowSandboxModal(false);
                }}
                disabled={userspaceSaving}
              >
                {userspaceSaving ? 'Saving...' : 'Save'}
              </button>
            </div>
          </div>
        </div>
      )}

      <UserSpaceEnvVarsModal
        isOpen={showGlobalEnvVarsModal}
        title="Global Environment Variables"
        onClose={() => setShowGlobalEnvVarsModal(false)}
        envVars={globalEnvVars}
        loading={globalEnvVarsLoading}
        saving={globalEnvVarsSaving}
        canManage
        addLabel="Add global variable"
        extraContent={
          isAdmin ? (
            <UserSpaceRuntimeRestartPanel
              enabled={isAdmin}
              isVisible={showGlobalEnvVarsModal}
              description="Global environment variable changes are only picked up by active runtime containers after they restart."
              notifySuccess={toast.success}
              notifyError={toast.error}
            />
          ) : undefined
        }
        onCreateEnvVar={handleCreateGlobalEnvVar}
        onUpdateEnvVar={handleUpdateGlobalEnvVar}
        onDeleteEnvVar={handleDeleteGlobalEnvVar}
      />

      <UserSpaceCodeIndexesModal
        isOpen={showCodeIndexesModal}
        onClose={() => setShowCodeIndexesModal(false)}
      />

      {/* MCP Routes Panel Modal */}
      {showMcpRoutesPanel && (
        <div className="modal-overlay" onClick={() => setShowMcpRoutesPanel(false)}>
          <div className="modal-content modal-large" onClick={(e) => e.stopPropagation()}>
            <MCPRoutesPanel
              ldapConfigured={ldapConfigured}
              ldapGroups={ldapDiscoveredGroups}
              onClose={async () => {
                setShowMcpRoutesPanel(false);
                // Refresh routes list
                try {
                  const routesRes = await api.listMcpRoutes();
                  setMcpRoutes(routesRes.routes);
                } catch {
                  // Silent fail
                }
              }}
            />
          </div>
        </div>
      )}
    </div>
  );
}
