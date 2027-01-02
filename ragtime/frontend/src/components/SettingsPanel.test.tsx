import { forwardRef, useEffect, useImperativeHandle } from 'react';
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { ChatSettingsSectionProps } from './settings/ChatSettingsSection';
import type { User } from '@/types';
import { SettingsPanel } from './SettingsPanel';

const modalRenderSpy = vi.hoisted(() => vi.fn());
const searchFilterBarSpy = vi.hoisted(() => vi.fn());
const searchFilterState = vi.hoisted(() => ({
  input: '',
  tags: [] as string[],
  queries: [] as string[],
  hasActiveFilters: false,
}));
const toastSuccessSpy = vi.hoisted(() => vi.fn());
const toastErrorSpy = vi.hoisted(() => vi.fn());
const toastInfoSpy = vi.hoisted(() => vi.fn());
const toastClearSpy = vi.hoisted(() => vi.fn());
const toastDismissSpy = vi.hoisted(() => vi.fn());
const objectStorageSaveSpy = vi.hoisted(() => vi.fn());
const toastActions = vi.hoisted(() => ({
  success: toastSuccessSpy,
  error: toastErrorSpy,
  info: toastInfoSpy,
  clear: toastClearSpy,
  dismiss: toastDismissSpy,
}));
const modalState = vi.hoisted(() => ({
  latestAllowedChatModelsProps: null as null | {
    title?: string;
    allModels?: Array<Record<string, unknown>>;
  },
}));
const chatModelsSectionState = vi.hoisted(() => ({
  latestProps: null as null | ChatSettingsSectionProps,
  openedModal: false,
  autoOpenModal: true,
}));
const serverBackupSectionSpy = vi.hoisted(() => vi.fn());
const mcpSectionState = vi.hoisted(() => ({
  latestProps: null as null | Record<string, unknown>,
  run: null as null | ((props: Record<string, unknown>) => void),
}));
const agentBehaviorSectionState = vi.hoisted(() => ({
  latestProps: null as null | Record<string, unknown>,
}));
const searchSectionState = vi.hoisted(() => ({
  latestProps: null as null | Record<string, unknown>,
  run: null as null | ((props: Record<string, unknown>) => void),
}));
const contentProtectionSectionState = vi.hoisted(() => ({
  refreshKey: null as number | null,
  onOpenRouterKeySaved: null as null | ((apiKey: string) => void),
}));
const sectionRenderOrder = vi.hoisted(() => [] as string[]);
const adminUser = { id: 'admin', username: 'admin', role: 'admin' } as User;

class TestHighlight {
  ranges = new Set<Range>();

  add(...ranges: Range[]) {
    ranges.forEach((range) => this.ranges.add(range));
  }
}

const settingsHighlightRegistry = new Map<string, TestHighlight>();
const originalHighlight = globalThis.Highlight;
const originalCss = globalThis.CSS;

function installSettingsHighlightApi() {
  Object.defineProperty(globalThis, 'Highlight', { configurable: true, value: TestHighlight });
  Object.defineProperty(globalThis, 'CSS', {
    configurable: true,
    value: { highlights: settingsHighlightRegistry },
  });
}

const apiMock = vi.hoisted(() => ({
  getSettings: vi.fn(),
  getUserSpacePreviewSettings: vi.fn(),
  getAuthProviderConfig: vi.fn(),
  listAuthGroups: vi.fn(),
  getCopilotAuthStatus: vi.fn(),
  getOpenAICodexAuthStatus: vi.fn(),
  getClaudeCodeAuthStatus: vi.fn(),
  getVisionModels: vi.fn().mockResolvedValue({ success: true, models: [], message: '' }),
  startCopilotDeviceFlow: vi.fn(),
  pollCopilotDeviceFlow: vi.fn(),
  clearCopilotAuth: vi.fn(),
  startOpenAICodexDeviceFlow: vi.fn(),
  pollOpenAICodexDeviceFlow: vi.fn(),
  clearOpenAICodexAuth: vi.fn(),
  startClaudeCodeAuth: vi.fn(),
  completeClaudeCodeAuth: vi.fn(),
  cancelClaudeCodeAuth: vi.fn(),
  getAvailableModels: vi.fn(),
  getAllModels: vi.fn(),
  fetchLLMModels: vi.fn(),
  fetchEmbeddingModels: vi.fn(),
  testOllamaConnection: vi.fn(),
  getEmbeddingStatus: vi.fn(),
  retryEmbeddingStatus: vi.fn(),
  listModelCatalogProviders: vi.fn(),
  listMcpRoutes: vi.fn(),
  listMcpDefaultFilters: vi.fn(),
  listToolConfigs: vi.fn(),
  listIndexes: vi.fn(),
  listCloudOAuthProviders: vi.fn(),
  getLdapConfig: vi.fn(),
  updateLdapConfig: vi.fn(),
  updateAuthProviderConfig: vi.fn(),
  updateSettings: vi.fn(),
}));

vi.mock('@/api', () => ({ api: apiMock }));

vi.mock('@/contexts/AvailableModelsContext', () => ({
  useAvailableModels: () => ({ refresh: vi.fn() }),
}));

vi.mock('./shared/ObjectStorageSettings', () => ({
  ObjectStorageSettings: forwardRef((_props, ref) => {
    useImperativeHandle(ref, () => ({ save: objectStorageSaveSpy }));
    return <div id="object-storage-settings" />;
  }),
}));

vi.mock('./settings/ChatSettingsSection', () => ({
  ChatSettingsSection: (props: ChatSettingsSectionProps) => {
    chatModelsSectionState.latestProps = props;
    sectionRenderOrder.push('chat');
    const { openModelFilterModal } = props;

    useEffect(() => {
      if (chatModelsSectionState.autoOpenModal && !chatModelsSectionState.openedModal) {
        chatModelsSectionState.openedModal = true;
        void openModelFilterModal();
      }
    }, [openModelFilterModal]);

    return (
      <section data-settings-accordion-section="chat">
        <span className="settings-accordion-title">Chat</span>
        <button type="button">Open chat models</button>
      </section>
    );
  },
}));

vi.mock('./settings/ServerBackupRestoreSettingsSection', () => ({
  ServerBackupRestoreSettingsSection: (props: unknown) => {
    serverBackupSectionSpy(props);
    return (
      <fieldset>
        <legend>Server Backup & Restore</legend>
        <div className="form-group">
          <label>Encrypt backup archive</label>
        </div>
      </fieldset>
    );
  },
}));

vi.mock('./ModelFilterModal', () => ({
  ModelFilterModal: (props: unknown) => {
    modalRenderSpy(props);
    if (
      props &&
      typeof props === 'object' &&
      'title' in props &&
      (props as { title?: string }).title === 'Allowed Chat Models'
    ) {
      modalState.latestAllowedChatModelsProps = props as {
        title?: string;
        allModels?: Array<Record<string, unknown>>;
      };
    }
    return null;
  },
}));

vi.mock('./shared/Toast', () => ({
  ToastContainer: () => null,
  useToast: () => [[], toastActions] as const,
}));

vi.mock('./settings/AgentBehaviorSettingsSection', () => ({
  AgentBehaviorSettingsSection: (props: Record<string, unknown>) => {
    agentBehaviorSectionState.latestProps = props;
    sectionRenderOrder.push('agent-behavior');
    const formData = (props.formData as Record<string, unknown>) || {};
    const setFormData = props.setFormData as (value: unknown) => void;

    return (
      <section data-settings-accordion-section="agent-behavior">
        <button type="button" aria-expanded={Boolean(props.open)}>
          Agent Behavior
        </button>
        <fieldset>
          <legend>Agent Behavior</legend>
          <div className="form-group" id="setting-tool_skills_enabled">
            <label htmlFor="agent-behavior-tool-skills-enabled">Load tools on demand</label>
            <input
              id="agent-behavior-tool-skills-enabled"
              type="checkbox"
              checked={formData.tool_skills_enabled !== false}
              onChange={(event) =>
                setFormData((prev: Record<string, unknown>) => ({
                  ...prev,
                  tool_skills_enabled: event.target.checked,
                }))
              }
            />
          </div>
          <div className="form-group">
            <label htmlFor="agent-behavior-max-iterations">Max Tool Iterations</label>
            <input
              id="agent-behavior-max-iterations"
              type="range"
              aria-label="Max Tool Iterations"
              min="1"
              max="100"
              value={Number(formData.max_iterations ?? 30)}
              onChange={(event) =>
                setFormData((prev: Record<string, unknown>) => ({
                  ...prev,
                  max_iterations: parseInt(event.target.value, 10),
                }))
              }
            />
          </div>
          <div className="form-group">
            <label htmlFor="agent-behavior-max-tool-output">Max Tool Output (chars)</label>
            <input
              id="agent-behavior-max-tool-output"
              type="range"
              aria-label="Max Tool Output (chars)"
              min="0"
              max="50000"
              value={Number(formData.max_tool_output_chars ?? 5000)}
              onChange={(event) =>
                setFormData((prev: Record<string, unknown>) => ({
                  ...prev,
                  max_tool_output_chars: parseInt(event.target.value, 10),
                }))
              }
            />
          </div>
          <div className="form-group">
            <label htmlFor="agent-behavior-context-window">Context Window (steps)</label>
            <input
              id="agent-behavior-context-window"
              type="range"
              aria-label="Context Window (steps)"
              min="0"
              max="30"
              value={Number(formData.scratchpad_window_size ?? 6)}
              onChange={(event) =>
                setFormData((prev: Record<string, unknown>) => ({
                  ...prev,
                  scratchpad_window_size: parseInt(event.target.value, 10),
                }))
              }
            />
          </div>
          {props.isAdmin === true && (
            <>
              <label htmlFor="agent-behavior-userspace-exec-timeout-default">
                Default command timeout (seconds)
              </label>
              <input
                id="agent-behavior-userspace-exec-timeout-default"
                type="number"
                value={String(props.userspaceExecTimeoutDefaultDraft ?? '')}
                onChange={(event) =>
                  (
                    props.onUserspaceExecTimeoutDefaultDraftChange as
                      | ((value: string) => void)
                      | undefined
                  )?.(event.target.value)
                }
              />
              <label htmlFor="agent-behavior-userspace-exec-timeout-max">
                Maximum command timeout (seconds)
              </label>
              <input
                id="agent-behavior-userspace-exec-timeout-max"
                type="number"
                value={String(props.userspaceExecTimeoutMaxDraft ?? '')}
                onChange={(event) =>
                  (
                    props.onUserspaceExecTimeoutMaxDraftChange as
                      | ((value: string) => void)
                      | undefined
                  )?.(event.target.value)
                }
              />
              {props.userspaceExecTimeoutError && (
                <span role="alert">{String(props.userspaceExecTimeoutError)}</span>
              )}
            </>
          )}
          <button
            type="button"
            disabled={Boolean(props.agentBehaviorSaving || props.userspaceExecTimeoutError)}
            onClick={() =>
              void (props.handleSaveAgentBehavior as (() => void | Promise<void>) | undefined)?.()
            }
          >
            Save Agent Behavior
          </button>
        </fieldset>
      </section>
    );
  },
}));

vi.mock('./settings/SearchSettingsSection', () => ({
  SearchSettingsSection: (props: Record<string, unknown>) => {
    searchSectionState.latestProps = props;
    sectionRenderOrder.push('search');
    useEffect(() => {
      searchSectionState.run?.(props);
    }, [props]);

    const formData = (props.formData as Record<string, unknown>) || {};
    const settings = (props.settings as Record<string, unknown> | null) || null;

    return (
      <fieldset>
        <legend>Search Configuration</legend>
        <div className="form-group" id="setting-faiss_search_concurrency_mode">
          <label htmlFor="search-faiss-concurrency-mode">Global FAISS search gate</label>
          <input
            id="search-faiss-concurrency-mode"
            type="checkbox"
            aria-label="Global FAISS search gate"
            checked={
              (formData.faiss_search_concurrency_mode ??
                settings?.faiss_search_concurrency_mode ??
                'per_index') === 'global'
            }
            onChange={(event) =>
              (props.setFormData as (value: unknown) => void)((prev: Record<string, unknown>) => ({
                ...prev,
                faiss_search_concurrency_mode: event.target.checked ? 'global' : 'per_index',
              }))
            }
          />
        </div>
        <button
          type="button"
          onClick={() =>
            void (props.handleSaveSearch as (() => void | Promise<void>) | undefined)?.()
          }
        >
          Save Search Configuration
        </button>
        <details>
          <summary>Advanced Settings</summary>
          <div className="form-group">
            <label>Results per Search (k)</label>
          </div>
          <div className="form-group">
            <label>Archive Max Size</label>
          </div>
        </details>
      </fieldset>
    );
  },
}));
vi.mock('./settings/AppearanceSettingsSection', () => ({
  AppearanceSettingsSection: () => (
    <fieldset>
      <legend>Appearance</legend>
      <div className="form-group">
        <label>Theme pack</label>
      </div>
    </fieldset>
  ),
}));
vi.mock('./settings/SecuritySettingsSection', () => ({
  SecuritySettingsSection: () => (
    <fieldset>
      <legend>Security</legend>
      <div className="form-group">
        <label>Minimum Password Length</label>
      </div>
    </fieldset>
  ),
}));
vi.mock('./settings/McpSettingsSection', () => ({
  McpSettingsSection: (props: Record<string, unknown>) => {
    mcpSectionState.latestProps = props;
    sectionRenderOrder.push('mcp');
    useEffect(() => {
      mcpSectionState.run?.(props);
    }, [props]);

    return (
      <section data-settings-accordion-section="mcp">
        <span className="settings-accordion-title">MCP Configuration</span>
      </section>
    );
  },
}));
vi.mock('./shared/SearchFilterBar', () => ({
  SearchFilterBar: (props: unknown) => {
    searchFilterBarSpy(props);
    return null;
  },
  normalizeSearchFilterText: (value: string) => value,
  searchFilterTextMatchesQuery: (value: string | null | undefined, queries: string[]) =>
    queries.every((query) => (value || '').toLowerCase().includes(query.toLowerCase())),
  useUrlSearchFilterState: () => searchFilterState,
}));
vi.mock('./shared/AuthAdminModals', () => ({ AuthAdminModalHost: () => null }));
vi.mock('./shared/AccessLevelsModal', () => ({
  AccessLevelsModal: ({ open, onChanged }: { open: boolean; onChanged?: () => void }) =>
    open ? (
      <button type="button" onClick={onChanged}>
        Mock access change
      </button>
    ) : null,
}));
vi.mock('./settings/ContentProtectionSettingsSection', () => ({
  ContentProtectionSettingsSection: ({
    refreshKey,
    onOpenRouterKeySaved,
  }: {
    refreshKey?: number;
    onOpenRouterKeySaved?: (apiKey: string) => void;
  }) => {
    contentProtectionSectionState.refreshKey = refreshKey ?? null;
    contentProtectionSectionState.onOpenRouterKeySaved = onOpenRouterKeySaved ?? null;
    return (
      <section data-content-protection-settings-section>
        <button type="button" onClick={() => onOpenRouterKeySaved?.('sk-or-shared-key')}>
          Save shared OpenRouter key
        </button>
      </section>
    );
  },
}));

function buildSettingsResponse(
  overrides: Record<string, unknown> = {},
  options: { omitToolSkillsEnabled?: boolean } = {},
): { settings: Record<string, unknown> } {
  const settings: Record<string, unknown> = {
    llm_provider: 'openai',
    search_mode: 'hybrid',
    embedding_provider: 'builtin',
    default_theme_pack: 'default',
    has_openai_codex_auth: true,
    has_claude_code_auth: true,
    authenticated_webgl_background_enabled: true,
    tool_skills_enabled: true,
    openapi_model_prefix_enabled: true,
    show_tool_card_footer_actions: false,
    mcp_enabled: true,
    mcp_default_route_auth_method: 'oauth2',
    mcp_default_route_allowed_group: null,
    mcp_default_route_client_id: '',
    has_mcp_default_password: true,
    mcp_default_route_password: '',
    faiss_search_concurrency_mode: 'per_index',
    updated_at: null,
    ...overrides,
  };

  if (options.omitToolSkillsEnabled) {
    delete settings.tool_skills_enabled;
  }

  return { settings };
}

beforeEach(() => {
  document.cookie
    .split(';')
    .map((cookie) => cookie.trim().split('=')[0])
    .filter((name) => name.startsWith('settings_accordion_open_'))
    .forEach((name) => {
      document.cookie = `${name}=; max-age=0; path=/`;
    });
  modalRenderSpy.mockClear();
  searchFilterBarSpy.mockClear();
  searchFilterState.queries = [];
  searchFilterState.input = '';
  searchFilterState.tags = [];
  searchFilterState.hasActiveFilters = false;
  serverBackupSectionSpy.mockClear();
  modalState.latestAllowedChatModelsProps = null;
  chatModelsSectionState.latestProps = null;
  chatModelsSectionState.openedModal = false;
  chatModelsSectionState.autoOpenModal = true;
  mcpSectionState.latestProps = null;
  mcpSectionState.run = null;
  agentBehaviorSectionState.latestProps = null;
  searchSectionState.latestProps = null;
  searchSectionState.run = null;
  contentProtectionSectionState.refreshKey = null;
  contentProtectionSectionState.onOpenRouterKeySaved = null;
  sectionRenderOrder.length = 0;
  toastSuccessSpy.mockClear();
  toastErrorSpy.mockClear();
  toastInfoSpy.mockClear();
  toastClearSpy.mockClear();
  toastDismissSpy.mockClear();
  objectStorageSaveSpy.mockReset();
  objectStorageSaveSpy.mockResolvedValue(undefined);

  apiMock.getSettings.mockResolvedValue(buildSettingsResponse());
  apiMock.getUserSpacePreviewSettings.mockResolvedValue({});
  apiMock.getAuthProviderConfig.mockResolvedValue({
    provider: 'local_managed',
    local_users_enabled: true,
    ldap_lazy_sync_enabled: false,
    manual_role_override_wins: false,
    cache_ttl_minutes: 60,
    totp_policy: 'optional',
    totp_required_group_ids: [],
    totp_remember_device_days: 30,
    mfa_allowed_methods: ['totp'],
    web_session_hours: null,
    effective_web_session_hours: 24,
    mcp_access_token_minutes: 60,
    mcp_authorization_days: 30,
  });
  apiMock.listAuthGroups.mockResolvedValue([]);
  apiMock.getCopilotAuthStatus.mockResolvedValue({
    connected: false,
    base_url: '',
    enterprise_url: null,
  });
  apiMock.getOpenAICodexAuthStatus.mockResolvedValue({
    connected: true,
    base_url: 'https://codex.example.com',
  });
  apiMock.getClaudeCodeAuthStatus.mockResolvedValue({
    connected: true,
    installed: true,
    version: '1.0.0',
    command: 'claude',
    error: null,
    has_cli_auth: true,
    auth_method: 'oauth',
    subscription_type: 'pro',
  });
  apiMock.startCopilotDeviceFlow.mockResolvedValue({
    request_id: 'copilot-request-1',
    user_code: 'COPILOT-CODE',
    verification_uri: 'https://github.com/login/device',
    interval: 5,
  });
  apiMock.pollCopilotDeviceFlow.mockResolvedValue({ status: 'pending', retry_after_seconds: 5 });
  apiMock.clearCopilotAuth.mockResolvedValue(undefined);
  apiMock.startOpenAICodexDeviceFlow.mockResolvedValue({
    request_id: 'codex-request-1',
    user_code: 'CODEX-CODE',
    verification_uri: 'https://openai.com/device',
    interval: 5,
  });
  apiMock.pollOpenAICodexDeviceFlow.mockResolvedValue({
    status: 'pending',
    retry_after_seconds: 5,
  });
  apiMock.clearOpenAICodexAuth.mockResolvedValue(undefined);
  apiMock.startClaudeCodeAuth.mockResolvedValue({
    request_id: 'claude-request-1',
    authorization_url: 'https://claude.ai/device',
  });
  apiMock.completeClaudeCodeAuth.mockResolvedValue({ success: true, status: 'connected' });
  apiMock.cancelClaudeCodeAuth.mockResolvedValue(undefined);
  apiMock.getAvailableModels.mockResolvedValue({ automatic_default_model: null });
  apiMock.getAllModels.mockResolvedValue({
    models: [
      {
        id: 'gpt-5.6-terra',
        name: 'gpt-5.6-terra',
        provider: 'openai_codex',
        context_limit: 400000,
        display_name: 'gpt-5.6-terra',
      },
      {
        id: 'claude-sonnet-4-6',
        name: 'claude-sonnet-4-6',
        provider: 'claude_code',
        context_limit: 200000,
        display_name: 'claude-sonnet-4-6',
      },
    ],
    default_model: null,
    current_model: null,
    allowed_models: [],
    allowed_openapi_models: [],
  });
  apiMock.fetchLLMModels.mockResolvedValue({ success: true, models: [] });
  apiMock.fetchEmbeddingModels.mockReset();
  apiMock.testOllamaConnection.mockReset();
  apiMock.getEmbeddingStatus.mockReset().mockResolvedValue({ state: 'idle' });
  apiMock.retryEmbeddingStatus.mockReset();
  apiMock.fetchEmbeddingModels.mockResolvedValue({ success: true, models: [] });
  apiMock.listModelCatalogProviders.mockResolvedValue([]);
  apiMock.listMcpRoutes.mockResolvedValue({ routes: [] });
  apiMock.listMcpDefaultFilters.mockResolvedValue({ filters: [] });
  apiMock.listToolConfigs.mockResolvedValue([]);
  apiMock.listIndexes.mockResolvedValue([]);
  apiMock.listCloudOAuthProviders.mockResolvedValue([]);
  apiMock.getLdapConfig.mockResolvedValue({ server_url: '', allow_self_signed: false });
  apiMock.updateLdapConfig.mockResolvedValue({ server_url: '', allow_self_signed: false });
  apiMock.updateAuthProviderConfig.mockImplementation(async (payload: Record<string, unknown>) => ({
    ...apiMock.getAuthProviderConfig.mock.results[0]?.value,
    ...payload,
    effective_web_session_hours: 24,
  }));
  apiMock.updateSettings.mockImplementation(async (payload: Record<string, unknown>) => {
    const current = buildSettingsResponse().settings;
    return {
      ...current,
      ...payload,
      tool_skills_enabled:
        typeof payload.tool_skills_enabled === 'boolean'
          ? payload.tool_skills_enabled
          : current.tool_skills_enabled,
      max_iterations:
        typeof payload.max_iterations === 'number'
          ? payload.max_iterations
          : current.max_iterations,
      max_tool_output_chars:
        typeof payload.max_tool_output_chars === 'number'
          ? payload.max_tool_output_chars
          : current.max_tool_output_chars,
      scratchpad_window_size:
        typeof payload.scratchpad_window_size === 'number'
          ? payload.scratchpad_window_size
          : current.scratchpad_window_size,
      userspace_exec_timeout_default_seconds:
        typeof payload.userspace_exec_timeout_default_seconds === 'number'
          ? payload.userspace_exec_timeout_default_seconds
          : current.userspace_exec_timeout_default_seconds,
      userspace_exec_timeout_max_seconds:
        typeof payload.userspace_exec_timeout_max_seconds === 'number'
          ? payload.userspace_exec_timeout_max_seconds
          : current.userspace_exec_timeout_max_seconds,
      mcp_default_route_password:
        typeof payload.mcp_default_route_password === 'string'
          ? payload.mcp_default_route_password
          : current.mcp_default_route_password,
      has_mcp_default_password:
        typeof payload.mcp_default_route_password === 'string'
          ? payload.mcp_default_route_password !== ''
          : current.has_mcp_default_password,
      faiss_search_concurrency_mode:
        payload.faiss_search_concurrency_mode === 'global'
          ? 'global'
          : current.faiss_search_concurrency_mode,
      updated_at: null,
    };
  });
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.clearAllMocks();
  settingsHighlightRegistry.clear();
  Object.defineProperty(globalThis, 'Highlight', { configurable: true, value: originalHighlight });
  Object.defineProperty(globalThis, 'CSS', { configurable: true, value: originalCss });
});

async function renderAuthProvider(provider: 'github_copilot' | 'openai_codex' | 'claude_code') {
  chatModelsSectionState.autoOpenModal = false;
  render(<SettingsPanel />);

  const accordionToggle = await screen.findByRole('button', { name: /LLM Providers/i });
  fireEvent.click(accordionToggle);

  const providerSection = accordionToggle.closest('section');
  const providerSelect = providerSection?.querySelector('select');
  if (!(providerSelect instanceof HTMLSelectElement)) {
    throw new Error('Expected LLM provider select to be rendered');
  }
  fireEvent.change(providerSelect, { target: { value: provider } });

  return { providerSelect };
}

describe('SettingsPanel', () => {
  it('saves text mode without probing or rewriting a stored embedding connection', async () => {
    apiMock.getSettings.mockResolvedValueOnce(
      buildSettingsResponse({
        search_mode: 'text',
        embedding_provider: 'ollama',
        ollama_host: 'embed.example',
        embedding_model: 'custom-model',
      }),
    );
    render(<SettingsPanel />);
    fireEvent.click(await screen.findByRole('button', { name: /Search & Embeddings/ }));
    const mode = screen.getByLabelText('Search mode');
    expect(screen.queryByLabelText('Embedding provider')).toBeNull();
    fireEvent.change(mode, { target: { value: 'hybrid' } });
    const provider = screen.getByLabelText('Embedding provider') as HTMLSelectElement;
    expect(provider.value).toBe('ollama');
    fireEvent.change(provider, { target: { value: 'builtin' } });
    fireEvent.change(provider, { target: { value: 'ollama' } });
    expect(screen.getByDisplayValue('custom-model')).toBeTruthy();
    fireEvent.change(mode, { target: { value: 'text' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save search and OCR settings' }));
    await waitFor(() =>
      expect(toastSuccessSpy).toHaveBeenCalledWith('Search and OCR settings saved'),
    );
    await waitFor(() => expect(apiMock.updateSettings).toHaveBeenCalledTimes(1));
    const payload = apiMock.updateSettings.mock.calls[0][0];
    expect(payload.search_mode).toBe('text');
    expect(payload).not.toHaveProperty('embedding_provider');
    expect(payload).not.toHaveProperty('embedding_model');
    expect(payload).not.toHaveProperty('embedding_dimensions');
    expect(payload).not.toHaveProperty('ollama_host');
    expect(apiMock.testOllamaConnection).not.toHaveBeenCalled();
    expect(apiMock.getEmbeddingStatus).not.toHaveBeenCalled();
    expect(apiMock.fetchEmbeddingModels).not.toHaveBeenCalled();
  });

  it('identifies a failed search and OCR save without losing the provider error', async () => {
    apiMock.updateSettings.mockRejectedValueOnce(new Error('Invalid model'));
    render(<SettingsPanel />);
    fireEvent.click(await screen.findByRole('button', { name: /Search & Embeddings/ }));
    fireEvent.click(screen.getByRole('button', { name: 'Save search and OCR settings' }));
    await waitFor(() =>
      expect(toastErrorSpy).toHaveBeenCalledWith(
        'Failed to save search and OCR settings: Invalid model',
      ),
    );
  });

  it('reads local status only when open and retries an unavailable runtime explicitly', async () => {
    apiMock.getEmbeddingStatus.mockResolvedValueOnce({
      state: 'unavailable',
      message: 'The local model pack is missing.',
    });
    apiMock.retryEmbeddingStatus.mockResolvedValueOnce({ state: 'ready', device: 'CUDA' });
    render(<SettingsPanel />);
    const toggle = await screen.findByRole('button', { name: /Search & Embeddings/ });
    expect(apiMock.getEmbeddingStatus).not.toHaveBeenCalled();
    fireEvent.click(toggle);
    const retry = await screen.findByRole('button', { name: 'Retry' });
    expect(screen.getByText(/model pack is missing/)).toBeTruthy();
    expect(apiMock.retryEmbeddingStatus).not.toHaveBeenCalled();
    retry.focus();
    fireEvent.click(retry);
    expect(await screen.findByText(/Ready.*CUDA/)).toBe(document.activeElement);
    expect(apiMock.retryEmbeddingStatus).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Save search and OCR settings' }));
    await waitFor(() => expect(apiMock.updateSettings).toHaveBeenCalledTimes(1));
    const payload = apiMock.updateSettings.mock.calls[0][0];
    expect(payload).toMatchObject({ search_mode: 'hybrid', embedding_provider: 'builtin' });
    expect(payload).not.toHaveProperty('embedding_dimensions');
    expect(payload).not.toHaveProperty('embedding_model');
  });

  it.each([
    {
      message:
        'Using CPU because CUDA is unavailable. Check the NVIDIA driver, CUDA 13 runtime and cuDNN 9.',
      fallback: true,
    },
    { message: null, fallback: false },
    { message: 'CUDAExecutionProvider failed at /private/model.onnx', fallback: false },
  ])(
    'shows CPU readiness with only safe fallback guidance ($message)',
    async ({ message, fallback }) => {
      apiMock.getEmbeddingStatus.mockResolvedValueOnce({ state: 'ready', device: 'cpu', message });
      render(<SettingsPanel />);
      fireEvent.click(await screen.findByRole('button', { name: /Search & Embeddings/ }));
      const ready = await screen.findByText(/Ready on CPU/);
      expect(ready.textContent?.match(/CPU/g)).toHaveLength(1);
      expect(ready.textContent?.includes('CUDA 13 runtime and cuDNN 9')).toBe(fallback);
      expect(ready.textContent).not.toMatch(/ExecutionProvider|private\/model/);
      expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull();
    },
  );

  it.each([true, false])(
    'restores retry focus only if the user stayed on status (moved: %s)',
    async (moved) => {
      apiMock.getEmbeddingStatus.mockResolvedValueOnce({ state: 'unavailable' });
      let finish!: (result: { state: string }) => void;
      apiMock.retryEmbeddingStatus.mockReturnValueOnce(
        new Promise((resolve) => {
          finish = resolve;
        }),
      );
      render(<SettingsPanel />);
      fireEvent.click(await screen.findByRole('button', { name: /Search & Embeddings/ }));
      const retry = await screen.findByRole('button', { name: 'Retry' });
      retry.focus();
      fireEvent.click(retry);
      expect(document.activeElement?.getAttribute('role')).toBe('status');
      const mode = screen.getByLabelText('Search mode');
      if (moved) mode.focus();
      await act(async () => finish({ state: 'unavailable' }));
      const nextRetry = screen.getByRole('button', { name: 'Retry' });
      expect(document.activeElement).toBe(moved ? mode : nextRetry);
    },
  );

  it('does not warm up the runtime when retrying a failed status read', async () => {
    apiMock.getEmbeddingStatus
      .mockRejectedValueOnce(new Error('private filesystem path'))
      .mockResolvedValueOnce({ state: 'ready', device: 'coreml' });
    render(<SettingsPanel />);
    fireEvent.click(await screen.findByRole('button', { name: /Search & Embeddings/ }));
    const retry = await screen.findByRole('button', { name: 'Retry' });
    expect(screen.queryByText(/private filesystem path/)).toBeNull();
    fireEvent.click(retry);
    expect(await screen.findByText(/Ready.*Core ML/)).toBeTruthy();
    expect(apiMock.retryEmbeddingStatus).not.toHaveBeenCalled();
  });

  it('offers provider copying only for matching active external providers', async () => {
    apiMock.getSettings.mockResolvedValueOnce(
      buildSettingsResponse({
        llm_provider: 'openai_compatible',
        embedding_provider: 'openai_compatible',
        openai_compatible_base_url: 'https://gateway.example/v1',
      }),
    );
    render(<SettingsPanel />);
    fireEvent.click(await screen.findByRole('button', { name: /LLM Providers/ }));
    fireEvent.click(screen.getByRole('button', { name: /Search & Embeddings/ }));
    const copy = () => screen.queryByRole('button', { name: 'Use Embedding Provider' });
    expect(copy()).toBeTruthy();
    fireEvent.change(screen.getByLabelText('Search mode'), { target: { value: 'text' } });
    expect(copy()).toBeNull();
    fireEvent.change(screen.getByLabelText('Search mode'), { target: { value: 'hybrid' } });
    expect(copy()).toBeTruthy();
    fireEvent.change(screen.getByLabelText('Embedding provider'), { target: { value: 'builtin' } });
    expect(copy()).toBeNull();
    expect(apiMock.getEmbeddingStatus).not.toHaveBeenCalled();
  });

  it('keeps a shared OpenRouter key for later LLM and embedding saves without discarding other drafts', async () => {
    apiMock.getSettings.mockResolvedValueOnce(
      buildSettingsResponse({ embedding_provider: 'openrouter' }),
    );
    render(<SettingsPanel currentUser={adminUser} />);

    await screen.findByRole('button', { name: 'Open chat models' });
    fireEvent.click(screen.getByRole('button', { name: 'Save shared OpenRouter key' }));
    fireEvent.click(screen.getByLabelText('Load tools on demand'));

    fireEvent.click(screen.getByRole('button', { name: /LLM Providers/i }));
    fireEvent.click(await screen.findByRole('button', { name: 'Save LLM Configuration' }));
    await waitFor(() => expect(apiMock.updateSettings).toHaveBeenCalledTimes(1));
    expect(apiMock.updateSettings.mock.calls[0]?.[0]).toMatchObject({
      openrouter_api_key: 'sk-or-shared-key',
    });

    fireEvent.click(screen.getByRole('button', { name: /Search & Embeddings/ }));
    fireEvent.click(await screen.findByRole('button', { name: 'Save search and OCR settings' }));
    await waitFor(() => expect(apiMock.updateSettings).toHaveBeenCalledTimes(2));
    expect(apiMock.updateSettings.mock.calls[1]?.[0]).toMatchObject({
      openrouter_api_key: 'sk-or-shared-key',
    });

    fireEvent.click(screen.getByRole('button', { name: 'Save Agent Behavior' }));
    await waitFor(() => expect(apiMock.updateSettings).toHaveBeenCalledTimes(3));
    expect(apiMock.updateSettings.mock.calls[2]?.[0]).toMatchObject({ tool_skills_enabled: false });
  }, 15000);

  it('refreshes content protection after an access level change', async () => {
    render(<SettingsPanel currentUser={adminUser} />);
    fireEvent.click(await screen.findByRole('button', { name: /Authentication Providers/i }));
    await screen.findByRole('button', { name: 'Manage Access Levels' });
    expect(contentProtectionSectionState.refreshKey).toBe(0);

    fireEvent.click(screen.getByRole('button', { name: 'Manage Access Levels' }));
    fireEvent.click(screen.getByRole('button', { name: 'Mock access change' }));

    await waitFor(() => expect(contentProtectionSectionState.refreshKey).toBe(1));
  });

  it('saves object storage before User Space settings for admins', async () => {
    render(
      <SettingsPanel currentUser={{ id: 'admin', username: 'admin', role: 'admin' } as User} />,
    );

    const userSpaceToggle = await screen.findByRole('button', { name: 'User Space' });
    if (userSpaceToggle.getAttribute('aria-expanded') !== 'true') {
      fireEvent.click(userSpaceToggle);
    }
    fireEvent.click(await screen.findByRole('button', { name: 'Save User Space Settings' }));

    await waitFor(() => expect(objectStorageSaveSpy).toHaveBeenCalledOnce());
    await waitFor(() => expect(apiMock.updateSettings).toHaveBeenCalledOnce());
    expect(objectStorageSaveSpy.mock.invocationCallOrder[0]).toBeLessThan(
      apiMock.updateSettings.mock.invocationCallOrder[0],
    );
  });

  it('does not save User Space settings when object storage save fails', async () => {
    objectStorageSaveSpy.mockRejectedValueOnce(new Error('Storage save failed'));
    render(
      <SettingsPanel currentUser={{ id: 'admin', username: 'admin', role: 'admin' } as User} />,
    );

    const userSpaceToggle = await screen.findByRole('button', { name: 'User Space' });
    if (userSpaceToggle.getAttribute('aria-expanded') !== 'true') {
      fireEvent.click(userSpaceToggle);
    }
    fireEvent.click(await screen.findByRole('button', { name: 'Save User Space Settings' }));

    await waitFor(() => expect(objectStorageSaveSpy).toHaveBeenCalledOnce());
    await waitFor(() => expect(toastErrorSpy).toHaveBeenCalledWith('Storage save failed'));
    expect(apiMock.updateSettings).not.toHaveBeenCalled();
  });

  it('orders the User Space management column content consistently', async () => {
    render(<SettingsPanel />);

    const userSpaceToggle = await screen.findByRole('button', { name: 'User Space' });
    if (userSpaceToggle.getAttribute('aria-expanded') !== 'true') {
      fireEvent.click(userSpaceToggle);
    }
    await screen.findByRole('button', { name: 'Manage Global Env Vars' });

    expect(document.getElementById('userspace-management-columns')).toBeTruthy();
    for (const id of [
      'userspace-global-env-settings',
      'userspace-preview-sandbox-settings',
      'userspace-code-index-settings',
    ]) {
      const column = document.getElementById(id);
      expect(column?.children[0]?.tagName).toBe('H4');
      expect(column?.children[1]?.classList.contains('form-group')).toBe(true);
      expect(column?.children[2]?.classList.contains('field-help')).toBe(true);
    }
  });

  it('opens the MCP routes manager from its direct link', async () => {
    const previousHash = window.location.hash;
    window.location.hash = '#manage-mcp-routes';
    try {
      render(<SettingsPanel />);
      expect(await screen.findByRole('heading', { name: 'MCP Routes' })).toBeTruthy();
      await waitFor(() => expect(apiMock.listMcpDefaultFilters).toHaveBeenCalled());
    } finally {
      window.location.hash = previousHash;
    }
  });

  it('edits authentication lifetimes, restores inherited web policy, and omits the effective value', async () => {
    render(
      <SettingsPanel currentUser={{ id: 'admin', username: 'admin', role: 'admin' } as User} />,
    );

    fireEvent.click(await screen.findByRole('button', { name: /Authentication Providers/ }));
    const webHours = (await screen.findByLabelText(
      'Web session override (hours)',
    )) as HTMLInputElement;
    expect(webHours.value).toBe('');
    expect(screen.getByText('Effective web session lifetime: 24 hours.')).toBeTruthy();

    fireEvent.change(webHours, { target: { value: '48' } });
    fireEvent.click(screen.getByRole('button', { name: 'Reset to inherited value' }));
    fireEvent.change(screen.getByLabelText('MCP access token lifetime (minutes)'), {
      target: { value: '90' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Save Authentication Policy' }));

    await waitFor(() => expect(apiMock.updateAuthProviderConfig).toHaveBeenCalledTimes(1));
    expect(apiMock.updateAuthProviderConfig.mock.calls[0]?.[0]).toEqual(
      expect.objectContaining({
        web_session_hours: null,
        mcp_access_token_minutes: 90,
        mcp_authorization_days: 30,
      }),
    );
    expect(apiMock.updateAuthProviderConfig.mock.calls[0]?.[0]).not.toHaveProperty(
      'effective_web_session_hours',
    );
  });

  it('rejects invalid authentication lifetime input before saving', async () => {
    render(
      <SettingsPanel currentUser={{ id: 'admin', username: 'admin', role: 'admin' } as User} />,
    );

    fireEvent.click(await screen.findByRole('button', { name: /Authentication Providers/ }));
    fireEvent.change(await screen.findByLabelText('MCP authorization lifetime (days)'), {
      target: { value: '0' },
    });
    expect((await screen.findByRole('alert')).textContent).toContain(
      'Enter a whole number from 1 to 90.',
    );

    fireEvent.click(screen.getByRole('button', { name: 'Save Authentication Policy' }));
    expect(apiMock.updateAuthProviderConfig).not.toHaveBeenCalled();
    expect(toastErrorSpy).toHaveBeenCalledWith(
      'Correct the authentication lifetime values before saving.',
    );
  });

  it('keeps an invalid web override and disabled save state through independent auth edits', async () => {
    render(
      <SettingsPanel currentUser={{ id: 'admin', username: 'admin', role: 'admin' } as User} />,
    );

    fireEvent.click(await screen.findByRole('button', { name: /Authentication Providers/ }));
    const webHours = (await screen.findByLabelText(
      'Web session override (hours)',
    )) as HTMLInputElement;
    fireEvent.change(webHours, { target: { value: '0' } });
    expect(webHours.value).toBe('0');
    expect(await screen.findByRole('alert')).toBeTruthy();

    fireEvent.change(screen.getByLabelText('MCP access token lifetime (minutes)'), {
      target: { value: '90' },
    });
    const totpPolicy = screen.getByText('TOTP Policy').parentElement?.querySelector('select');
    if (!(totpPolicy instanceof HTMLSelectElement)) {
      throw new Error('Expected TOTP policy select');
    }
    fireEvent.change(totpPolicy, { target: { value: 'required_all' } });

    expect(webHours.value).toBe('0');
    expect(screen.getByRole('alert').textContent).toContain('Enter a whole number from 1 to 720.');
    fireEvent.click(screen.getByRole('button', { name: 'Save Authentication Policy' }));
    expect(apiMock.updateAuthProviderConfig).not.toHaveBeenCalled();
    expect(toastErrorSpy).toHaveBeenCalledWith(
      'Correct the authentication lifetime values before saving.',
    );
  });

  it('renders and updates the chat attachment token budget slider', async () => {
    render(
      <SettingsPanel currentUser={{ id: 'admin', username: 'admin', role: 'admin' } as User} />,
    );

    const budget = (await screen.findByLabelText(
      'Chat Attachment Token Budget',
    )) as HTMLInputElement;

    expect(budget.type).toBe('range');
    expect(budget.min).toBe('0');
    expect(budget.max).toBe('32000');
    expect(budget.step).toBe('500');
    const formGroup = budget.closest('.form-group');
    expect(formGroup?.textContent).toContain('Unlimited');

    fireEvent.change(budget, { target: { value: '4000' } });

    expect(budget.value).toBe('4000');
    expect(formGroup?.textContent).toContain('4.0K');
  });

  it('renders the authentication provider selector as a form field, not an action row', async () => {
    render(<SettingsPanel />);

    const selector = await screen.findByDisplayValue('Internal Users');
    const wrapper = selector.closest('div');

    expect(wrapper?.classList.contains('form-group')).toBe(true);
    expect(wrapper?.classList.contains('form-actions')).toBe(false);
  });

  it('does not render an API-key warning from a stale unauthenticated status', async () => {
    render(
      <SettingsPanel
        currentUser={adminUser}
        authStatus={{
          authenticated: false,
          ldap_configured: false,
          local_admin_enabled: true,
          debug_mode: false,
          api_key_configured: false,
          session_cookie_secure: false,
          allowed_origins_open: false,
          chat_enabled: true,
          userspace_generation_enabled: true,
        }}
      />,
    );

    await screen.findByRole('button', { name: 'Open chat models' });

    await waitFor(() => {
      expect(document.querySelector('.field-warning')?.textContent).not.toContain(
        'The API endpoint accepts an API Key for authentication',
      );
    });
  });

  it('preserves enriched Codex and Claude Code labels when refreshing the allowed chat models modal', async () => {
    apiMock.fetchLLMModels.mockImplementation(({ provider }: { provider: string }) => {
      if (provider === 'openai_codex') {
        return Promise.resolve({
          success: true,
          models: [
            {
              id: 'gpt-5.6-terra',
              name: 'gpt-5.6-terra',
              provider: 'openai_codex',
              context_limit: 123456,
              display_name: '5.6 Terra',
              model_variant: '5.6 Terra',
              model_provider_label: 'OpenAI Codex',
              model_family: 'Codex',
              selector_label: 'OpenAI Codex / Codex / 5.6 Terra',
              host_provider_label: 'OpenAI Codex',
              group: 'Codex',
              is_latest: true,
            },
          ],
        });
      }

      if (provider === 'claude_code') {
        return Promise.resolve({
          success: true,
          models: [
            {
              id: 'claude-sonnet-4-6',
              name: 'claude-sonnet-4-6',
              provider: 'anthropic',
              context_limit: 654321,
              display_name: 'Sonnet 4.6',
              model_variant: 'Sonnet 4.6',
              model_provider_label: 'Anthropic',
              model_family: 'Claude',
              selector_label: 'Claude Code / Anthropic / Sonnet 4.6',
              host_provider_label: 'Claude Code',
              group: 'Claude',
            },
          ],
        });
      }

      return Promise.resolve({ success: true, models: [] });
    });

    render(<SettingsPanel currentUser={adminUser} />);
    await screen.findByRole('button', { name: 'Open chat models' });

    await waitFor(() => {
      expect(apiMock.fetchLLMModels).toHaveBeenCalledWith({ provider: 'openai_codex' });
      expect(apiMock.fetchLLMModels).toHaveBeenCalledWith({ provider: 'claude_code' });

      const allModels = modalState.latestAllowedChatModelsProps?.allModels ?? [];
      expect(allModels).toHaveLength(2);

      expect(allModels).toEqual(
        expect.arrayContaining([
          expect.objectContaining({
            id: 'gpt-5.6-terra',
            provider: 'openai_codex',
            context_limit: 400000,
            display_name: '5.6 Terra',
            model_variant: '5.6 Terra',
            model_provider_label: 'OpenAI Codex',
            model_family: 'Codex',
            selector_label: 'OpenAI Codex / Codex / 5.6 Terra',
            host_provider_label: 'OpenAI Codex',
          }),
          expect.objectContaining({
            id: 'claude-sonnet-4-6',
            provider: 'claude_code',
            context_limit: 200000,
            display_name: 'Sonnet 4.6',
            model_variant: 'Sonnet 4.6',
            model_provider_label: 'Anthropic',
            model_family: 'Claude',
            selector_label: 'Claude Code / Anthropic / Sonnet 4.6',
            host_provider_label: 'Claude Code',
          }),
        ]),
      );
    });
  });

  it('passes the server-backup accordion state and reminder callback through to the dedicated section', async () => {
    const onEncryptedArtifactDelivered = vi.fn();
    const onServerBackupJobObserved = vi.fn();
    const onServerRestoreJobObserved = vi.fn();
    const onServerOperationError = vi.fn();

    render(
      <SettingsPanel
        currentUser={{
          id: 'user-1',
          username: 'local:admin',
          display_name: 'Admin',
          email: null,
          auth_provider: 'local_managed',
          role: 'admin',
        }}
        onEncryptedArtifactDelivered={onEncryptedArtifactDelivered}
        onServerBackupJobObserved={onServerBackupJobObserved}
        onServerRestoreJobObserved={onServerRestoreJobObserved}
        onServerOperationError={onServerOperationError}
      />,
    );

    await waitFor(() => {
      expect(serverBackupSectionSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          open: false,
          onEncryptedArtifactDelivered,
          onServerBackupJobObserved,
          onServerRestoreJobObserved,
          onServerOperationError,
        }),
      );
    });
  });

  it('restores each user’s remembered accordion layout without carrying it to another user', async () => {
    const alice = { id: 'alice', username: 'alice', role: 'admin' } as User;
    const bob = { id: 'bob', username: 'bob', role: 'admin' } as User;
    const view = render(<SettingsPanel currentUser={alice} />);

    const llmProviders = await screen.findByRole('button', { name: /LLM Providers/i });
    expect(llmProviders.getAttribute('aria-expanded')).toBe('false');
    fireEvent.click(llmProviders);

    await waitFor(() => {
      expect(document.cookie).toContain('settings_accordion_open_alice=llm-providers');
    });

    view.rerender(<SettingsPanel currentUser={bob} />);
    expect(
      screen.getByRole('button', { name: /LLM Providers/i }).getAttribute('aria-expanded'),
    ).toBe('false');

    view.rerender(<SettingsPanel currentUser={alice} />);
    expect(
      screen.getByRole('button', { name: /LLM Providers/i }).getAttribute('aria-expanded'),
    ).toBe('true');
  });

  it('highlights initial URL tags after delayed settings loading', async () => {
    installSettingsHighlightApi();
    searchFilterState.tags = ['timeout'];
    searchFilterState.queries = ['timeout'];
    searchFilterState.hasActiveFilters = true;
    let resolveSettings: ((value: ReturnType<typeof buildSettingsResponse>) => void) | undefined;
    apiMock.getSettings.mockImplementationOnce(
      () =>
        new Promise<ReturnType<typeof buildSettingsResponse>>((resolve) => {
          resolveSettings = resolve;
        }),
    );

    render(<SettingsPanel currentUser={adminUser} />);
    resolveSettings?.(buildSettingsResponse());

    await screen.findByRole('button', { name: /User Space/i });
    await waitFor(() => {
      const ranges = [...(settingsHighlightRegistry.get('settings-search')?.ranges ?? [])];
      expect(ranges.some((range) => range.toString().toLowerCase().includes('timeout'))).toBe(true);
    });
  });

  it('clears a manually closed advanced-settings override when filters clear', async () => {
    searchFilterState.queries = ['Mount Auto-Sync Interval'];
    searchFilterState.hasActiveFilters = true;
    const view = render(<SettingsPanel currentUser={adminUser} />);

    await screen.findByRole('button', { name: /User Space/i });
    const details = document.getElementById('setting-userspace_advanced');
    if (!(details instanceof HTMLDetailsElement)) {
      throw new Error('Expected User Space advanced settings disclosure');
    }
    await waitFor(() => expect(details.open).toBe(true));
    fireEvent.click(within(details).getByText('Advanced Settings'));
    expect(details.open).toBe(false);

    searchFilterState.queries = [];
    searchFilterState.hasActiveFilters = false;
    view.rerender(<SettingsPanel currentUser={adminUser} />);
    searchFilterState.queries = ['Mount Auto-Sync Interval'];
    searchFilterState.hasActiveFilters = true;
    view.rerender(<SettingsPanel currentUser={adminUser} />);

    await waitFor(() => expect(details.open).toBe(true));
  });

  it('closes search-opened advanced settings when a strong match becomes help-only', async () => {
    searchFilterState.queries = ['Mount Auto-Sync Interval'];
    searchFilterState.hasActiveFilters = true;
    const view = render(<SettingsPanel currentUser={adminUser} />);

    await screen.findByRole('button', { name: /User Space/i });
    const details = document.getElementById('setting-userspace_advanced');
    if (!(details instanceof HTMLDetailsElement)) {
      throw new Error('Expected User Space advanced settings disclosure');
    }
    await waitFor(() => expect(details.open).toBe(true));

    searchFilterState.queries = ['Global default used'];
    view.rerender(<SettingsPanel currentUser={adminUser} />);

    await waitFor(() => expect(details.open).toBe(false));
  });

  it('passes deduplicated rendered settings search candidates into the shared search bar', async () => {
    render(<SettingsPanel currentUser={adminUser} />);
    await screen.findByRole('button', { name: 'Open chat models' });

    await waitFor(() => {
      const latestCall = searchFilterBarSpy.mock.calls[
        searchFilterBarSpy.mock.calls.length - 1
      ]?.[0] as {
        completionCandidates?: string[];
      };

      expect(latestCall?.completionCandidates).toEqual(
        expect.arrayContaining([
          'Search Configuration',
          'Results per Search (k)',
          'Advanced Settings',
          'Appearance',
          'Theme pack',
          'Security',
          'Minimum Password Length',
          'Server Backup & Restore',
          'Encrypt backup archive',
          'OpenAI-Compatible API',
          'Cloud Drive OAuth',
        ]),
      );
      expect(
        latestCall?.completionCandidates?.filter((value) => value === 'Search Configuration'),
      ).toHaveLength(1);
    });
  });

  it('keeps builder configuration visible to admins when the global default is disabled', async () => {
    searchFilterState.queries = ['Builder Model'];
    searchFilterState.hasActiveFilters = true;

    render(
      <SettingsPanel currentUser={{ id: 'admin', username: 'admin', role: 'admin' } as User} />,
    );

    await screen.findByText('Builder Model');
    const toggle = document.getElementById('userspace-generation-enabled') as HTMLInputElement;
    expect(toggle.getAttribute('aria-describedby')).toBe('userspace-generation-enabled-help');

    fireEvent.click(toggle);

    await waitFor(() => {
      expect(screen.getByText('Builder Model')).toBeTruthy();
      expect(screen.queryByText('No settings match the current filters.')).toBeNull();
    });
  });

  it('includes the OAuth2 fallback password in the MCP save payload when it is set', async () => {
    let stage: 'wait-settings' | 'set-password' | 'save' | 'done' = 'wait-settings';

    mcpSectionState.run = (props) => {
      if (!props.settings || stage === 'done') {
        return;
      }
      const formData = (props.formData as Record<string, unknown>) || {};
      if (stage === 'wait-settings') {
        stage = 'set-password';
        setTimeout(() => {
          (props.setFormData as (value: unknown) => void)((prev: Record<string, unknown>) => ({
            ...prev,
            mcp_enabled: true,
            mcp_default_route_auth_method: 'oauth2',
            mcp_default_route_password: 'fallback-pass1',
          }));
        }, 0);
        return;
      }
      if (stage === 'set-password' && formData.mcp_default_route_password === 'fallback-pass1') {
        stage = 'save';
        void (props.handleSaveMcp as () => Promise<void>)();
        return;
      }
      if (stage === 'save') {
        stage = 'done';
      }
    };

    render(<SettingsPanel />);

    await waitFor(
      () => {
        expect(apiMock.updateSettings).toHaveBeenCalledTimes(1);
      },
      { timeout: 3000 },
    );

    expect(apiMock.updateSettings.mock.calls[0]?.[0]).toEqual(
      expect.objectContaining({
        mcp_default_route_auth_method: 'oauth2',
        mcp_default_route_password: 'fallback-pass1',
      }),
    );
    expect(apiMock.updateSettings.mock.calls[0]?.[0]).not.toHaveProperty('mcp_default_route_auth');
  }, 10000);

  it.each([false, true])(
    'validates missing client secret only when MCP is enabled: %s',
    async (enabled) => {
      apiMock.getSettings.mockResolvedValue(
        buildSettingsResponse({
          mcp_enabled: enabled,
          mcp_default_route_auth_method: 'client_credentials',
          mcp_default_route_client_id: 'cid-test',
          has_mcp_default_password: false,
        }),
      );
      render(<SettingsPanel />);
      await waitFor(() => expect(mcpSectionState.latestProps?.settings).toBeTruthy());
      await act(async () => {
        await (mcpSectionState.latestProps?.handleSaveMcp as () => Promise<void>)();
      });
      if (enabled) {
        expect(apiMock.updateSettings).not.toHaveBeenCalled();
        expect(mcpSectionState.latestProps?.mcpError).toBe(
          'Client secret is required for client credentials authentication',
        );
      } else {
        expect(apiMock.updateSettings).toHaveBeenCalledOnce();
      }
    },
  );

  it.each([
    ['oauth2', false, 'OAuth2'],
    ['oauth2', true, 'OAuth2 + Password protected'],
    ['password', true, 'Password protected'],
    ['client_credentials', true, 'Client credentials protected'],
    ['password', false, 'no password set'],
    ['client_credentials', false, 'no client secret set'],
  ] as const)(
    'shows the default route status for %s and secret %s',
    async (method, hasSecret, label) => {
      apiMock.getSettings.mockResolvedValue(
        buildSettingsResponse({
          mcp_default_route_auth_method: method,
          has_mcp_default_password: hasSecret,
        }),
      );
      const { container } = render(<SettingsPanel currentUser={adminUser} />);
      await waitFor(() => expect(mcpSectionState.latestProps?.settings).toBeTruthy());
      const row = container.querySelector('[data-mcp-route="default"]') as HTMLElement;
      expect(row).toBeTruthy();
      expect(row.textContent).not.toContain('unprotected');
      if (hasSecret || method === 'oauth2') {
        expect(within(row).getByRole('img', { name: label })).toBeTruthy();
      } else {
        expect(within(row).getByText(label)).toBeTruthy();
      }
    },
  );

  it('retains an existing OAuth2 fallback password when the admin saves without changing it', async () => {
    mcpSectionState.run = (props) => {
      if (!props.settings || apiMock.updateSettings.mock.calls.length > 0) {
        return;
      }
      void (props.handleSaveMcp as () => Promise<void>)();
    };

    render(<SettingsPanel />);

    await waitFor(
      () => {
        expect(apiMock.updateSettings).toHaveBeenCalledTimes(1);
      },
      { timeout: 3000 },
    );

    expect(apiMock.updateSettings.mock.calls[0]?.[0]).not.toHaveProperty(
      'mcp_default_route_password',
    );
  }, 10000);

  it('clears an existing OAuth2 fallback password when the admin removes it and saves', async () => {
    let stage: 'wait-settings' | 'clear-password' | 'save' | 'done' = 'wait-settings';

    mcpSectionState.run = (props) => {
      if (!props.settings || stage === 'done') {
        return;
      }
      const formData = (props.formData as Record<string, unknown>) || {};
      if (stage === 'wait-settings') {
        stage = 'clear-password';
        setTimeout(() => {
          (props.setFormData as (value: unknown) => void)((prev: Record<string, unknown>) => ({
            ...prev,
            mcp_enabled: true,
            mcp_default_route_auth_method: 'oauth2',
            mcp_default_route_password: '',
          }));
        }, 0);
        return;
      }
      if (stage === 'clear-password' && formData.mcp_default_route_password === '') {
        stage = 'save';
        void (props.handleSaveMcp as () => Promise<void>)();
        return;
      }
      if (stage === 'save') {
        stage = 'done';
      }
    };

    render(<SettingsPanel />);

    await waitFor(
      () => {
        expect(apiMock.updateSettings).toHaveBeenCalledTimes(1);
      },
      { timeout: 3000 },
    );

    expect(apiMock.updateSettings.mock.calls[0]?.[0]).toEqual(
      expect.objectContaining({
        mcp_default_route_auth_method: 'oauth2',
        mcp_default_route_password: '',
      }),
    );
  }, 10000);

  it('hydrates and saves the FAISS concurrency mode through the search configuration flow', async () => {
    let stage: 'wait-settings' | 'toggle' | 'save' | 'done' = 'wait-settings';

    searchSectionState.run = (props) => {
      if (!props.settings || stage === 'done') {
        return;
      }
      const formData = (props.formData as Record<string, unknown>) || {};
      if (stage === 'wait-settings') {
        expect(props.settings).toEqual(
          expect.objectContaining({ faiss_search_concurrency_mode: 'per_index' }),
        );
        expect(formData.faiss_search_concurrency_mode).toBe('per_index');
        stage = 'toggle';
        setTimeout(() => {
          (props.setFormData as (value: unknown) => void)((prev: Record<string, unknown>) => ({
            ...prev,
            faiss_search_concurrency_mode: 'global',
          }));
        }, 0);
        return;
      }
      if (stage === 'toggle' && formData.faiss_search_concurrency_mode === 'global') {
        stage = 'save';
        void (props.handleSaveSearch as () => Promise<void>)();
        return;
      }
      if (stage === 'save') {
        stage = 'done';
      }
    };

    render(<SettingsPanel />);

    await waitFor(
      () => {
        expect(apiMock.updateSettings).toHaveBeenCalledTimes(1);
      },
      { timeout: 3000 },
    );

    expect(apiMock.updateSettings.mock.calls[0]?.[0]).toEqual(
      expect.objectContaining({ faiss_search_concurrency_mode: 'global' }),
    );
  }, 10000);

  it('shows the updated default MCP route tooltip for OAuth2 routes with a password fallback', async () => {
    apiMock.listMcpRoutes.mockResolvedValue({
      routes: [
        {
          id: 'route-oauth',
          name: 'OAuth only',
          route_path: 'oauth_only',
          description: '',
          enabled: true,
          require_auth: true,
          has_password: false,
          auth_password: undefined,
          auth_client_id: undefined,
          auth_method: 'oauth2',
          allowed_ldap_group: null,
          include_knowledge_search: false,
          include_git_history: false,
          selected_document_indexes: [],
          selected_filesystem_indexes: [],
          selected_schema_indexes: [],
          tool_config_ids: [],
          created_at: '2026-01-01T00:00:00Z',
          updated_at: '2026-01-01T00:00:00Z',
        },
        {
          id: 'route-hybrid',
          name: 'OAuth hybrid',
          route_path: 'oauth_hybrid',
          description: '',
          enabled: true,
          require_auth: true,
          has_password: true,
          auth_password: undefined,
          auth_client_id: undefined,
          auth_method: 'oauth2',
          allowed_ldap_group: null,
          include_knowledge_search: false,
          include_git_history: false,
          selected_document_indexes: [],
          selected_filesystem_indexes: [],
          selected_schema_indexes: [],
          tool_config_ids: [],
          created_at: '2026-01-01T00:00:00Z',
          updated_at: '2026-01-01T00:00:00Z',
        },
      ],
    });

    render(<SettingsPanel currentUser={adminUser} />);
    await screen.findByRole('button', { name: 'Open chat models' });

    await waitFor(() => {
      expect(screen.getByTitle('OAuth2 + Password protected')).toBeTruthy();
      expect(screen.queryByTitle('OAuth2 (LDAP)')).toBeNull();
    });
  });

  it('defaults the load-tools-on-demand toggle to unchecked when the API omits the value', async () => {
    apiMock.getSettings.mockResolvedValue(
      buildSettingsResponse({}, { omitToolSkillsEnabled: true }),
    );

    render(<SettingsPanel />);

    const checkbox = (await screen.findByLabelText('Load tools on demand')) as HTMLInputElement;
    expect(checkbox.checked).toBe(false);
  });

  it('renders the load-tools-on-demand toggle as unchecked when the API returns false', async () => {
    apiMock.getSettings.mockResolvedValue(buildSettingsResponse({ tool_skills_enabled: false }));

    render(<SettingsPanel currentUser={adminUser} />);

    await screen.findByRole('button', { name: 'Open chat models' });
    const checkbox = (await screen.findByLabelText('Load tools on demand')) as HTMLInputElement;
    expect(checkbox.checked).toBe(false);
  });

  it('updates the load-tools-on-demand toggle state when clicked', async () => {
    render(<SettingsPanel />);

    const checkbox = (await screen.findByLabelText('Load tools on demand')) as HTMLInputElement;
    expect(checkbox.checked).toBe(true);

    fireEvent.click(checkbox);
    expect(checkbox.checked).toBe(false);

    fireEvent.click(checkbox);
    expect(checkbox.checked).toBe(true);
  });

  it('renders the load-tools-on-demand toggle in its own row with one clear label association', async () => {
    render(<SettingsPanel />);

    const checkbox = (await screen.findByLabelText('Load tools on demand')) as HTMLInputElement;
    const section = checkbox.closest('#setting-tool_skills_enabled');
    const formGroup = checkbox.closest('.form-group');

    expect(section).toBeTruthy();
    expect(section?.textContent).not.toContain('Image Max Bytes');
    expect(section?.textContent).not.toContain('Max Tool Output (chars)');
    expect(checkbox.id).toBe('agent-behavior-tool-skills-enabled');
    expect(
      formGroup?.querySelector('label[for="agent-behavior-tool-skills-enabled"]'),
    ).toBeTruthy();
  });

  it('renders Agent Behavior after Chat and before MCP, closed by default, with the expected wiring', async () => {
    render(<SettingsPanel currentUser={adminUser} />);

    await waitFor(() => {
      expect(chatModelsSectionState.latestProps).toBeTruthy();
      expect(mcpSectionState.latestProps).toBeTruthy();
      expect(agentBehaviorSectionState.latestProps).toBeTruthy();
    });

    const agentBehaviorHeader = await screen.findByRole('button', { name: 'Agent Behavior' });

    expect(sectionRenderOrder.slice(0, 3)).toEqual(['chat', 'agent-behavior', 'mcp']);
    expect(agentBehaviorHeader.getAttribute('aria-expanded')).toBe('false');
    expect(agentBehaviorSectionState.latestProps).toEqual(
      expect.objectContaining({
        open: false,
        agentBehaviorSaving: false,
      }),
    );
  });

  it('saves Agent Behavior with exactly the isolated four-field payload and success feedback', async () => {
    apiMock.getSettings.mockResolvedValue(buildSettingsResponse({ tool_skills_enabled: false }));

    render(<SettingsPanel />);

    await waitFor(() => {
      expect(agentBehaviorSectionState.latestProps).toBeTruthy();
    });

    apiMock.updateSettings.mockClear();

    const setFormData = agentBehaviorSectionState.latestProps?.setFormData as
      | ((value: unknown) => void)
      | undefined;

    setFormData?.((prev: Record<string, unknown>) => ({
      ...prev,
      tool_skills_enabled: true,
      max_iterations: 44,
      max_tool_output_chars: 12000,
      scratchpad_window_size: 9,
    }));
    await waitFor(() => {
      expect(agentBehaviorSectionState.latestProps?.formData).toEqual(
        expect.objectContaining({
          tool_skills_enabled: true,
          max_iterations: 44,
          max_tool_output_chars: 12000,
          scratchpad_window_size: 9,
        }),
      );
    });
    await (
      agentBehaviorSectionState.latestProps?.handleSaveAgentBehavior as
        | (() => Promise<void>)
        | undefined
    )?.();

    await waitFor(() => {
      expect(apiMock.updateSettings).toHaveBeenCalledTimes(1);
    });

    expect(apiMock.updateSettings.mock.calls[0]?.[0]).toEqual({
      tool_skills_enabled: true,
      max_iterations: 44,
      max_tool_output_chars: 12000,
      scratchpad_window_size: 9,
    });
    expect(toastSuccessSpy).toHaveBeenCalledWith('Agent behavior settings saved');
  });

  it('hides globally disabled Chat from non-admins but retains it for admins', async () => {
    apiMock.getSettings.mockResolvedValue(buildSettingsResponse({ chat_enabled: false }));
    render(
      <SettingsPanel currentUser={{ id: 'admin', username: 'admin', role: 'admin' } as User} />,
    );

    await waitFor(() => expect(chatModelsSectionState.latestProps).toBeTruthy());
    expect(sectionRenderOrder.indexOf('chat')).toBeLessThan(
      sectionRenderOrder.indexOf('agent-behavior'),
    );

    cleanup();
    chatModelsSectionState.latestProps = null;
    render(<SettingsPanel currentUser={{ id: 'user', username: 'user', role: 'user' } as User} />);
    await screen.findByRole('button', { name: 'Agent Behavior' });
    expect(screen.queryByRole('button', { name: 'Open chat models' })).toBeNull();
    expect(chatModelsSectionState.latestProps).toBeNull();
  });

  it('saves and refreshes the independent Chat toggle', async () => {
    const onSettingsSaved = vi.fn();
    apiMock.getSettings.mockResolvedValue(buildSettingsResponse({ chat_enabled: false }));
    apiMock.updateSettings.mockResolvedValueOnce(
      buildSettingsResponse({ chat_enabled: false, default_chat_model: 'saved-model' }).settings,
    );
    render(
      <SettingsPanel
        currentUser={{ id: 'admin', username: 'admin', role: 'admin' } as User}
        onSettingsSaved={onSettingsSaved}
      />,
    );

    await waitFor(() => expect(chatModelsSectionState.latestProps).toBeTruthy());
    apiMock.updateSettings.mockClear();
    (chatModelsSectionState.latestProps?.setFormData as (value: unknown) => void)(
      (prev: Record<string, unknown>) => ({
        ...prev,
        chat_enabled: true,
        default_chat_model: 'draft-model',
      }),
    );
    await waitFor(() => {
      expect(chatModelsSectionState.latestProps?.formData).toEqual(
        expect.objectContaining({ chat_enabled: true, default_chat_model: 'draft-model' }),
      );
    });
    await (
      chatModelsSectionState.latestProps?.handleSaveChat as (() => Promise<void>) | undefined
    )?.();

    await waitFor(() => expect(apiMock.updateSettings).toHaveBeenCalledTimes(1));
    expect(apiMock.updateSettings.mock.calls[0]?.[0]).toMatchObject({
      chat_enabled: true,
      default_chat_model: 'draft-model',
    });
    expect(toastSuccessSpy).toHaveBeenCalledWith('Chat settings saved');
    expect(onSettingsSaved).toHaveBeenCalledTimes(1);
    await waitFor(() => {
      expect(chatModelsSectionState.latestProps?.formData).toEqual(
        expect.objectContaining({ chat_enabled: false, default_chat_model: 'saved-model' }),
      );
    });
  });

  it('saves Chat model configuration while the global default is disabled', async () => {
    apiMock.getSettings.mockResolvedValue(
      buildSettingsResponse({ chat_enabled: false, default_chat_model: 'retained-model' }),
    );
    apiMock.updateSettings.mockResolvedValueOnce(
      buildSettingsResponse({ chat_enabled: false, default_chat_model: 'saved-model' }).settings,
    );
    render(
      <SettingsPanel currentUser={{ id: 'admin', username: 'admin', role: 'admin' } as User} />,
    );

    await screen.findByRole('button', { name: 'Open chat models' });
    act(() => {
      (chatModelsSectionState.latestProps?.setFormData as (value: unknown) => void)(
        (prev: Record<string, unknown>) => ({ ...prev, default_chat_model: 'draft-model' }),
      );
    });
    await waitFor(() => {
      expect(chatModelsSectionState.latestProps?.formData.default_chat_model).toBe('draft-model');
    });
    await (
      chatModelsSectionState.latestProps?.handleSaveChat as (() => Promise<void>) | undefined
    )?.();

    await waitFor(() => expect(apiMock.updateSettings.mock.calls.length).toBeGreaterThan(0));
    const latestPayload =
      apiMock.updateSettings.mock.calls[apiMock.updateSettings.mock.calls.length - 1]?.[0];
    expect(latestPayload).toMatchObject({
      chat_enabled: false,
      default_chat_model: 'draft-model',
    });
    expect(latestPayload).toHaveProperty('allowed_chat_models');
    await waitFor(() => {
      expect(chatModelsSectionState.latestProps?.formData).toEqual(
        expect.objectContaining({ chat_enabled: false, default_chat_model: 'saved-model' }),
      );
    });
  });

  it('shows Chat save failure feedback', async () => {
    apiMock.updateSettings.mockRejectedValueOnce(new Error('Chat settings save failed'));
    render(
      <SettingsPanel currentUser={{ id: 'admin', username: 'admin', role: 'admin' } as User} />,
    );

    await waitFor(() => expect(chatModelsSectionState.latestProps).toBeTruthy());
    await (
      chatModelsSectionState.latestProps?.handleSaveChat as (() => Promise<void>) | undefined
    )?.();

    expect(toastErrorSpy).toHaveBeenCalledWith('Chat settings save failed');
  });

  it('loads workspace timeout defaults, saves an admin pair, and syncs normalized values', async () => {
    apiMock.getSettings.mockResolvedValue(buildSettingsResponse());
    apiMock.updateSettings.mockResolvedValueOnce(
      buildSettingsResponse({
        userspace_exec_timeout_default_seconds: 180,
        userspace_exec_timeout_max_seconds: 900,
      }).settings,
    );

    render(
      <SettingsPanel currentUser={{ id: 'admin', username: 'admin', role: 'admin' } as User} />,
    );

    const defaultInput = (await screen.findByLabelText(
      'Default command timeout (seconds)',
    )) as HTMLInputElement;
    const maxInput = screen.getByLabelText('Maximum command timeout (seconds)') as HTMLInputElement;
    expect(defaultInput.value).toBe('120');
    expect(maxInput.value).toBe('600');

    fireEvent.change(defaultInput, { target: { value: '150' } });
    fireEvent.change(maxInput, { target: { value: '1200' } });
    await (
      agentBehaviorSectionState.latestProps?.handleSaveAgentBehavior as
        | (() => Promise<void>)
        | undefined
    )?.();

    expect(apiMock.updateSettings).toHaveBeenLastCalledWith(
      expect.objectContaining({
        userspace_exec_timeout_default_seconds: 150,
        userspace_exec_timeout_max_seconds: 1200,
      }),
    );
    await waitFor(() => {
      expect(defaultInput.value).toBe('180');
      expect(maxInput.value).toBe('900');
    });
  });

  it('blocks blank and inverted admin timeout drafts without issuing a save', async () => {
    render(
      <SettingsPanel currentUser={{ id: 'admin', username: 'admin', role: 'admin' } as User} />,
    );

    const defaultInput = (await screen.findByLabelText(
      'Default command timeout (seconds)',
    )) as HTMLInputElement;
    const maxInput = screen.getByLabelText('Maximum command timeout (seconds)') as HTMLInputElement;
    apiMock.updateSettings.mockClear();

    fireEvent.change(defaultInput, { target: { value: '' } });
    expect(screen.getByRole('alert')).toBeTruthy();
    expect(
      (screen.getByRole('button', { name: 'Save Agent Behavior' }) as HTMLButtonElement).disabled,
    ).toBe(true);

    fireEvent.change(defaultInput, { target: { value: '120' } });
    fireEvent.change(maxInput, { target: { value: '100' } });
    expect(screen.getByRole('alert')).toBeTruthy();

    fireEvent.change(defaultInput, { target: { value: '601' } });
    fireEvent.change(maxInput, { target: { value: '600' } });
    expect(screen.getByRole('alert')).toBeTruthy();
    await (
      agentBehaviorSectionState.latestProps?.handleSaveAgentBehavior as
        | (() => Promise<void>)
        | undefined
    )?.();
    expect(apiMock.updateSettings).not.toHaveBeenCalled();
  });

  it('does not expose workspace timeout controls to non-admin users', async () => {
    render(<SettingsPanel currentUser={{ id: 'user', username: 'user', role: 'user' } as User} />);

    await screen.findByRole('button', { name: 'Agent Behavior' });
    expect(screen.queryByLabelText('Default command timeout (seconds)')).toBeNull();
  });

  it('does not include agent behavior fields in the LLM save payload', async () => {
    apiMock.getSettings.mockResolvedValue(
      buildSettingsResponse({
        tool_skills_enabled: false,
        max_iterations: 17,
        max_tool_output_chars: 7777,
        scratchpad_window_size: 4,
      }),
    );

    render(<SettingsPanel currentUser={adminUser} />);

    await screen.findByRole('button', { name: 'Open chat models' });
    await (
      chatModelsSectionState.latestProps?.handleSaveChat as (() => Promise<void>) | undefined
    )?.();

    await waitFor(() => {
      expect(apiMock.updateSettings.mock.calls.length).toBeGreaterThan(0);
    });

    const latestPayload =
      apiMock.updateSettings.mock.calls[apiMock.updateSettings.mock.calls.length - 1]?.[0];
    expect(latestPayload).not.toHaveProperty('tool_skills_enabled');
    expect(latestPayload).not.toHaveProperty('max_iterations');
    expect(latestPayload).not.toHaveProperty('max_tool_output_chars');
    expect(latestPayload).not.toHaveProperty('scratchpad_window_size');
  });

  it('preserves, replaces, and explicitly clears the OpenRouter management secret', async () => {
    render(
      <SettingsPanel currentUser={{ id: 'admin', username: 'admin', role: 'admin' } as User} />,
    );
    await screen.findByRole('button', { name: 'Open chat models' });

    const getSave = () =>
      chatModelsSectionState.latestProps?.handleSaveChat as (() => Promise<void>) | undefined;
    await getSave()?.();
    expect(
      apiMock.updateSettings.mock.calls[apiMock.updateSettings.mock.calls.length - 1]?.[0],
    ).not.toHaveProperty('openrouter_management_api_key');

    await act(async () => {
      chatModelsSectionState.latestProps?.setFormData((current) => ({
        ...current,
        openrouter_management_api_key: 'new-management-key',
      }));
    });
    await getSave()?.();
    expect(
      apiMock.updateSettings.mock.calls[apiMock.updateSettings.mock.calls.length - 1]?.[0],
    ).toMatchObject({
      openrouter_management_api_key: 'new-management-key',
    });

    await act(async () => {
      chatModelsSectionState.latestProps?.setFormData((current) => ({
        ...current,
        openrouter_management_api_key: '',
      }));
    });
    await getSave()?.();
    expect(
      apiMock.updateSettings.mock.calls[apiMock.updateSettings.mock.calls.length - 1]?.[0],
    ).toMatchObject({
      openrouter_management_api_key: '',
    });
  });

  it('shows an inline error and toast when GitHub Copilot authorization start rejects', async () => {
    apiMock.startCopilotDeviceFlow.mockRejectedValueOnce(new Error('Copilot start denied'));

    await renderAuthProvider('github_copilot');

    const authorizeButton = await screen.findByRole('button', { name: 'Authorize' });
    fireEvent.click(authorizeButton);

    expect((await screen.findByRole('alert')).textContent).toContain('Copilot start denied');
    expect(toastErrorSpy).toHaveBeenCalledWith('Copilot start denied');
    await waitFor(() => {
      expect((authorizeButton as HTMLButtonElement).disabled).toBe(false);
    });
  });

  it('shows an inline error and toast when Claude Code completion returns a terminal HTTP-200 failure payload', async () => {
    apiMock.completeClaudeCodeAuth.mockResolvedValueOnce({
      success: false,
      status: 'failed',
      message: 'Device approval denied',
    });
    const openSpy = vi
      .spyOn(window, 'open')
      .mockReturnValue({ opener: window, location: { href: '' } } as unknown as Window);

    await renderAuthProvider('claude_code');

    const authorizeButton = await screen.findByRole('button', { name: /Authorize|Reauthorize/ });
    fireEvent.click(authorizeButton);

    fireEvent.change(await screen.findByPlaceholderText(/Paste authorization code/i), {
      target: { value: `${'a'.repeat(40)}#${'b'.repeat(40)}` },
    });

    await waitFor(() => {
      expect(toastErrorSpy).toHaveBeenCalledWith('Device approval denied');
    });
    expect((await screen.findByRole('alert')).textContent).toContain('Device approval denied');
    await waitFor(() => {
      expect((authorizeButton as HTMLButtonElement).disabled).toBe(false);
    });

    openSpy.mockRestore();
  }, 10000);

  it('keeps the OpenAI Codex device code panel visible when the popup is blocked', async () => {
    apiMock.startOpenAICodexDeviceFlow.mockResolvedValueOnce({
      request_id: 'codex-request-3',
      user_code: 'CODEX-CODE',
      verification_uri: 'https://openai.com/device',
      interval: 30,
    });
    const openSpy = vi.spyOn(window, 'open').mockReturnValueOnce(null);
    const clipboard = { writeText: vi.fn().mockResolvedValue(undefined) };
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: clipboard,
    });

    await renderAuthProvider('openai_codex');

    fireEvent.click(await screen.findByRole('button', { name: /Authorize|Reauthorize/ }));
    fireEvent.click(await screen.findByRole('button', { name: 'Copy device code' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Open OpenAI Authorization' }));

    expect((await screen.findByRole('alert')).textContent || '').toMatch(/popup/i);
    expect(toastErrorSpy).toHaveBeenCalled();
    expect(screen.getByRole('button', { name: 'Open OpenAI Authorization' })).toBeTruthy();
    expect(screen.getByText('Waiting for authorization')).toBeTruthy();

    openSpy.mockRestore();
  });

  it('shows the OpenAI Codex waiting state when the authorization popup opens successfully', async () => {
    const popup = { opener: window, location: { href: '' } } as unknown as Window;
    const openSpy = vi.spyOn(window, 'open').mockImplementation((url) => {
      if (url === '') {
        return popup;
      }
      return null;
    });
    const clipboard = { writeText: vi.fn().mockResolvedValue(undefined) };
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: clipboard,
    });

    await renderAuthProvider('openai_codex');

    fireEvent.click(await screen.findByRole('button', { name: /Authorize|Reauthorize/ }));
    fireEvent.click(await screen.findByRole('button', { name: 'Copy device code' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Open OpenAI Authorization' }));

    await waitFor(() => {
      expect(screen.getByText('Waiting for authorization')).toBeTruthy();
    });
    expect(screen.queryByRole('alert')).toBeNull();
    expect(toastErrorSpy).not.toHaveBeenCalled();
    expect(popup.opener).toBeNull();
    expect(popup.location.href).toBe('https://openai.com/device');

    openSpy.mockRestore();
  });

  it('keeps passive Copilot status refresh failures quiet during settings load', async () => {
    chatModelsSectionState.autoOpenModal = false;
    apiMock.getCopilotAuthStatus.mockRejectedValueOnce(new Error('copilot status failed'));

    render(<SettingsPanel />);

    await screen.findByRole('button', { name: /LLM Providers/i });

    await waitFor(() => {
      expect(apiMock.getCopilotAuthStatus).toHaveBeenCalled();
    });
    expect(toastErrorSpy).not.toHaveBeenCalled();
  });

  it('clears the vision OCR provider on blank choice and blocks vision save without a provider', async () => {
    render(<SettingsPanel />);
    fireEvent.click(await screen.findByRole('button', { name: /Search & Embeddings/ }));
    fireEvent.change(await screen.findByLabelText('Default OCR Mode'), {
      target: { value: 'vision' },
    });
    fireEvent.change(screen.getByLabelText('Vision OCR Provider'), {
      target: { value: 'openai' },
    });
    fireEvent.change(screen.getByLabelText('Vision OCR Provider'), { target: { value: '' } });

    expect((screen.getByLabelText('Vision OCR Provider') as HTMLSelectElement).value).toBe('');
    fireEvent.click(screen.getByRole('button', { name: 'Save search and OCR settings' }));

    expect(toastErrorSpy).toHaveBeenCalledWith(
      'Choose a vision OCR provider and model before saving vision OCR.',
    );
    expect(apiMock.updateSettings).not.toHaveBeenCalled();
  });

  it('blocks vision OCR save when the provider has no vision model', async () => {
    render(<SettingsPanel />);
    fireEvent.click(await screen.findByRole('button', { name: /Search & Embeddings/ }));
    fireEvent.change(await screen.findByLabelText('Default OCR Mode'), {
      target: { value: 'vision' },
    });
    fireEvent.change(screen.getByLabelText('Vision OCR Provider'), {
      target: { value: 'openai' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Save search and OCR settings' }));

    expect(toastErrorSpy).toHaveBeenCalledWith(
      'Choose a vision OCR provider and model before saving vision OCR.',
    );
    expect(apiMock.updateSettings).not.toHaveBeenCalled();
  });

  it('renders a failed Claude Code check in the vision OCR provider help', async () => {
    render(<SettingsPanel />);
    fireEvent.click(await screen.findByRole('button', { name: /Search & Embeddings/ }));
    fireEvent.change(await screen.findByLabelText('Default OCR Mode'), {
      target: { value: 'vision' },
    });
    apiMock.getClaudeCodeAuthStatus.mockRejectedValueOnce(new Error('Claude probe unavailable'));
    fireEvent.change(screen.getByLabelText('Vision OCR Provider'), {
      target: { value: 'claude_code' },
    });

    await waitFor(() =>
      expect(
        screen
          .getAllByRole('alert')
          .some((alert) =>
            alert.textContent?.includes('Claude Code setup check failed: Claude probe unavailable'),
          ),
      ).toBe(true),
    );
  });

  it('shows an inline error and toast when explicit Claude Code status checking fails with a malformed payload', async () => {
    apiMock.getClaudeCodeAuthStatus.mockResolvedValueOnce({} as never);

    await renderAuthProvider('claude_code');

    fireEvent.click(await screen.findByRole('button', { name: 'Check Status' }));

    await waitFor(() => {
      expect(toastErrorSpy).toHaveBeenCalled();
    });
    expect((await screen.findByRole('alert')).textContent || '').toMatch(/Claude Code/i);
  });

  it('shows an inline error and toast when Claude Code model fetching fails from the auth controls', async () => {
    apiMock.fetchLLMModels
      .mockResolvedValueOnce({ success: true, models: [] })
      .mockRejectedValueOnce(new Error('Claude models unavailable'));

    await renderAuthProvider('claude_code');

    fireEvent.click(await screen.findByRole('button', { name: /Fetch Models|Loaded|Fetching/ }));

    await waitFor(() => {
      expect(toastErrorSpy).toHaveBeenCalledWith('Claude models unavailable');
    });
    expect((await screen.findByRole('alert')).textContent).toContain('Claude models unavailable');
  });

  it.each([
    ['github_copilot', 'GitHub Copilot models unavailable'],
    ['openai_codex', 'OpenAI Codex models unavailable'],
    ['claude_code', 'Claude Code models unavailable'],
  ] as const)(
    'shows an inline error and toast when selecting %s triggers a model fetch failure',
    async (provider, expectedMessage) => {
      if (provider === 'github_copilot') {
        apiMock.getCopilotAuthStatus.mockResolvedValueOnce({
          connected: true,
          base_url: 'https://api.githubcopilot.test',
          enterprise_url: null,
        });
      }

      apiMock.fetchLLMModels.mockRejectedValueOnce(new Error(expectedMessage));

      await renderAuthProvider(provider);

      await waitFor(() => {
        expect(toastErrorSpy).toHaveBeenCalledWith(expectedMessage);
      });
      expect((await screen.findByRole('alert')).textContent).toContain(expectedMessage);
    },
  );

  it('keeps the GitHub Copilot device code panel visible when the popup is blocked', async () => {
    const openSpy = vi.spyOn(window, 'open').mockReturnValueOnce(null);
    const clipboard = { writeText: vi.fn().mockResolvedValue(undefined) };
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: clipboard,
    });

    await renderAuthProvider('github_copilot');

    fireEvent.click(await screen.findByRole('button', { name: 'Authorize' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Copy device code' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Open GitHub Authorization' }));

    expect((await screen.findByRole('alert')).textContent || '').toMatch(/popup/i);
    expect(toastErrorSpy).toHaveBeenCalledWith(
      'GitHub Copilot authorization popup was blocked. Allow popups and try again.',
    );
    expect(screen.getByRole('button', { name: 'Open GitHub Authorization' })).toBeTruthy();
    expect(screen.getByText('Waiting for authorization')).toBeTruthy();

    openSpy.mockRestore();
  });

  it('shows the GitHub Copilot waiting state when the authorization popup opens successfully', async () => {
    const popup = { opener: window, location: { href: '' } } as unknown as Window;
    const openSpy = vi.spyOn(window, 'open').mockImplementation((url) => {
      if (url === '') {
        return popup;
      }
      return null;
    });
    const clipboard = { writeText: vi.fn().mockResolvedValue(undefined) };
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: clipboard,
    });

    await renderAuthProvider('github_copilot');

    fireEvent.click(await screen.findByRole('button', { name: 'Authorize' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Copy device code' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Open GitHub Authorization' }));

    await waitFor(() => {
      expect(screen.getByText('Waiting for authorization')).toBeTruthy();
    });
    expect(screen.queryByRole('alert')).toBeNull();
    expect(toastErrorSpy).not.toHaveBeenCalled();
    expect(popup.opener).toBeNull();
    expect(popup.location.href).toBe('https://github.com/login/device');

    openSpy.mockRestore();
  });

  it('shows an inline error and toast when OpenAI Codex disconnect fails', async () => {
    apiMock.clearOpenAICodexAuth.mockRejectedValueOnce(new Error('Codex disconnect denied'));

    await renderAuthProvider('openai_codex');

    const disconnectButton = await screen.findByRole('button', { name: 'Disconnect' });
    fireEvent.click(disconnectButton);

    expect((await screen.findByRole('alert')).textContent).toContain('Codex disconnect denied');
    expect(toastErrorSpy).toHaveBeenCalledWith('Codex disconnect denied');
    await waitFor(() => {
      expect((disconnectButton as HTMLButtonElement).disabled).toBe(false);
    });
  });

  it('previews compatible models without forwarding a loaded key after the API root changes', async () => {
    chatModelsSectionState.autoOpenModal = false;
    apiMock.getSettings.mockResolvedValueOnce(
      buildSettingsResponse({
        llm_provider: 'openai_compatible',
        openai_compatible_base_url: 'https://old.example/v1/',
        openai_compatible_api_key: 'saved-compatible-key',
      }),
    );
    apiMock.listModelCatalogProviders.mockResolvedValueOnce([
      { id: 'reference', name: 'Reference provider', api: 'https://reference.example' },
    ]);

    render(<SettingsPanel />);
    const accordionToggle = await screen.findByRole('button', { name: /LLM Providers/i });
    fireEvent.click(accordionToggle);

    fireEvent.change(await screen.findByLabelText('Base URL'), {
      target: { value: 'https://new.example/v1' },
    });
    await waitFor(() => {
      expect((screen.getByLabelText('API Key') as HTMLInputElement).value).toBe('');
    });
    fireEvent.change(await screen.findByLabelText('Catalog reference'), {
      target: { value: 'reference' },
    });
    fireEvent.click(await screen.findByRole('button', { name: 'Fetch Models' }));

    await waitFor(() => {
      expect(apiMock.fetchLLMModels).toHaveBeenCalledWith(
        expect.objectContaining({
          provider: 'openai_compatible',
          base_url: 'https://new.example/v1',
          api_key: '',
          catalog_provider: 'reference',
        }),
      );
    });
  });

  it('uses an unsaved compatible provider name for preview and persists the trimmed label', async () => {
    chatModelsSectionState.autoOpenModal = false;
    apiMock.getSettings.mockResolvedValueOnce(
      buildSettingsResponse({
        llm_provider: 'openai_compatible',
        openai_compatible_base_url: 'https://compatible.example/v1',
      }),
    );

    render(<SettingsPanel />);
    fireEvent.click(await screen.findByRole('button', { name: /LLM Providers/i }));
    fireEvent.change(screen.getByLabelText('Provider Name'), {
      target: { value: ' Internal Gateway ' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Fetch Models' }));

    await waitFor(() => {
      expect(apiMock.fetchLLMModels).toHaveBeenCalledWith(
        expect.objectContaining({ provider_name: 'Internal Gateway' }),
      );
    });
    fireEvent.click(screen.getByRole('button', { name: 'Save LLM Configuration' }));
    await waitFor(() => {
      expect(apiMock.updateSettings).toHaveBeenCalledWith(
        expect.objectContaining({ openai_compatible_provider_name: 'Internal Gateway' }),
      );
    });
  });

  it.each([
    {
      allowed: ['openai::existing'],
      expected: ['openai::existing', 'openai_compatible::Case/Model'],
    },
    { allowed: [], expected: [] },
  ])(
    'enables only the selected generic model while preserving allowlist $allowed',
    async ({ allowed, expected }) => {
      chatModelsSectionState.autoOpenModal = false;
      apiMock.getSettings.mockResolvedValueOnce(
        buildSettingsResponse({
          llm_provider: 'openai_compatible',
          llm_model: 'Case/Model',
          openai_compatible_base_url: 'https://gateway.example/v1',
          allowed_chat_models: allowed,
        }),
      );
      render(<SettingsPanel currentUser={adminUser} />);
      fireEvent.click(await screen.findByRole('button', { name: /LLM Providers/i }));
      fireEvent.click(screen.getByRole('button', { name: 'Save LLM Configuration' }));
      await waitFor(() =>
        expect(apiMock.updateSettings).toHaveBeenCalledWith(
          expect.objectContaining({ allowed_chat_models: expected }),
        ),
      );
    },
  );

  it('does not reenable an excluded generic model when saving ordinary chat settings', async () => {
    chatModelsSectionState.autoOpenModal = false;
    apiMock.getSettings.mockResolvedValueOnce(
      buildSettingsResponse({
        llm_provider: 'openai_compatible',
        llm_model: 'Case/Model',
        openai_compatible_base_url: 'https://gateway.example/v1',
        allowed_chat_models: ['openai::existing'],
      }),
    );
    render(<SettingsPanel currentUser={adminUser} />);
    await screen.findByRole('button', { name: /LLM Providers/i });
    await act(async () => {
      await chatModelsSectionState.latestProps!.handleSaveChat();
    });
    expect(apiMock.updateSettings).toHaveBeenCalledWith(
      expect.objectContaining({ allowed_chat_models: ['openai::existing'] }),
    );
  });

  it('binds the generic status name and configured dot to the shared keyless connection', async () => {
    chatModelsSectionState.autoOpenModal = false;
    apiMock.getSettings.mockResolvedValueOnce(
      buildSettingsResponse({
        llm_provider: 'openai_compatible',
        openai_compatible_provider_name: 'A2Agent',
        openai_compatible_base_url: 'https://gateway.example/v1',
        openai_compatible_api_key: '',
      }),
    );
    const { container } = render(<SettingsPanel />);
    fireEvent.click(await screen.findByRole('button', { name: /LLM Providers/i }));
    const status = container.querySelector('[aria-label="LLM provider configuration status"]')!;
    expect(
      within(status as HTMLElement)
        .getByLabelText('A2Agent configured')
        .classList.contains('configured'),
    ).toBe(true);
    fireEvent.change(screen.getByLabelText('Provider Name'), { target: { value: '' } });
    expect(
      within(status as HTMLElement).getByLabelText('OpenAI-compatible configured'),
    ).toBeTruthy();
    fireEvent.change(screen.getByLabelText('Base URL'), { target: { value: '' } });
    expect(
      within(status as HTMLElement)
        .getByLabelText('OpenAI-compatible not configured')
        .classList.contains('configured'),
    ).toBe(false);
  });

  it('discards old embedding discovery after a shared root change and saves the new keyless connection', async () => {
    chatModelsSectionState.autoOpenModal = false;
    apiMock.getSettings.mockResolvedValueOnce(
      buildSettingsResponse({
        embedding_provider: 'openai_compatible',
        embedding_model: 'manual-embed',
        openai_compatible_base_url: 'https://old.example/v1',
        openai_compatible_api_key: 'old-key',
        openai_compatible_provider_name: 'Gateway',
      }),
    );
    let resolveOld!: (value: unknown) => void;
    apiMock.fetchEmbeddingModels.mockReturnValueOnce(
      new Promise((resolve) => {
        resolveOld = resolve;
      }),
    );
    const { container } = render(<SettingsPanel />);
    fireEvent.click(await screen.findByRole('button', { name: /Search & Embeddings/i }));
    const section = within(
      container.querySelector('#embedding-provider-config-openai-compatible')! as HTMLElement,
    );
    fireEvent.click(section.getByRole('button', { name: 'Fetch Models' }));
    fireEvent.change(section.getByLabelText('Base URL'), {
      target: { value: 'https://new.example/api' },
    });
    expect((section.getByLabelText('API Key') as HTMLInputElement).value).toBe('');
    await act(async () =>
      resolveOld({
        success: true,
        models: [{ id: 'old-model', name: 'Old model', dimensions: 3 }],
        default_model: 'old-model',
      }),
    );
    expect(section.queryByRole('combobox')).toBeNull();
    expect((section.getByLabelText('Embedding Model') as HTMLInputElement).value).toBe(
      'manual-embed',
    );
    fireEvent.click(section.getByRole('button', { name: 'Fetch Models' }));
    await waitFor(() =>
      expect(apiMock.fetchEmbeddingModels).toHaveBeenLastCalledWith({
        provider: 'openai_compatible',
        api_key: '',
        base_url: 'https://new.example/api',
        model: 'manual-embed',
      }),
    );
    fireEvent.click(screen.getByRole('button', { name: 'Save search and OCR settings' }));
    await waitFor(() =>
      expect(apiMock.updateSettings).toHaveBeenCalledWith(
        expect.objectContaining({
          embedding_provider: 'openai_compatible',
          embedding_model: 'manual-embed',
          openai_compatible_base_url: 'https://new.example/api',
          openai_compatible_api_key: '',
          openai_compatible_provider_name: 'Gateway',
        }),
      ),
    );
  });

  it('updates generic picker labels after a provider-name edit without refetching', async () => {
    chatModelsSectionState.autoOpenModal = false;
    apiMock.getSettings.mockResolvedValueOnce(
      buildSettingsResponse({
        llm_provider: 'openai_compatible',
        openai_compatible_base_url: 'https://compatible.example/v1',
        openai_compatible_provider_name: 'Old Gateway',
      }),
    );
    apiMock.fetchLLMModels.mockResolvedValueOnce({
      success: true,
      default_model: 'CaseSensitive/Model',
      models: [
        {
          id: 'CaseSensitive/Model',
          name: 'CaseSensitive/Model',
          group: 'Old Gateway',
          host_provider_label: 'Old Gateway',
          context_limit: null,
        },
      ],
    });

    render(<SettingsPanel />);
    fireEvent.click(await screen.findByRole('button', { name: /LLM Providers/i }));
    fireEvent.click(screen.getByRole('button', { name: 'Fetch Models' }));
    await screen.findByRole('button', { name: /CaseSensitive\/Model \(Old Gateway\)/i });

    fireEvent.change(screen.getByLabelText('Provider Name'), { target: { value: 'New Gateway' } });
    expect(
      screen.getByRole('button', { name: /CaseSensitive\/Model \(New Gateway\)/i }),
    ).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: /CaseSensitive\/Model \(New Gateway\)/i }));
    const dropdownList = document.querySelector('.model-selector-dropdown-inner') as HTMLElement;
    expect(within(dropdownList).getByRole('button', { name: 'CaseSensitive/Model' })).toBeTruthy();
    expect(screen.queryByRole('button', { name: /^Old Gateway/ })).toBeNull();
    expect(screen.queryByRole('button', { name: /^Other/ })).toBeNull();
    fireEvent.change(screen.getByLabelText('Filter models'), { target: { value: 'New Gateway' } });
    expect(
      within(dropdownList).getByRole('button', { name: /CaseSensitive\/Model \(New Gateway\)/i }),
    ).toBeTruthy();
    fireEvent.change(screen.getByLabelText('Provider Name'), { target: { value: '' } });
    expect(
      screen.getByRole('button', { name: /CaseSensitive\/Model \(OpenAI-compatible\)/i }),
    ).toBeTruthy();
    expect(apiMock.fetchLLMModels).toHaveBeenCalledTimes(1);
  });

  it('persists compatible model overrides and presents unknown context as configuration work', async () => {
    chatModelsSectionState.autoOpenModal = false;
    apiMock.getSettings.mockResolvedValueOnce(
      buildSettingsResponse({
        llm_provider: 'openai_compatible',
        openai_compatible_base_url: 'https://compatible.example/v1',
      }),
    );
    apiMock.fetchLLMModels.mockResolvedValueOnce({
      success: true,
      models: [
        {
          id: 'CaseSensitive/Model',
          name: 'CaseSensitive/Model',
          context_limit: null,
          max_output_tokens: 4096,
          context_limit_source: null,
          output_limit_source: 'configured',
        },
      ],
    });

    render(<SettingsPanel />);
    const accordionToggle = await screen.findByRole('button', { name: /LLM Providers/i });
    fireEvent.click(accordionToggle);
    fireEvent.change(await screen.findByLabelText('Model'), {
      target: { value: 'CaseSensitive/Model' },
    });
    fireEvent.click(await screen.findByRole('button', { name: 'Fetch Models' }));
    await screen.findByText(/Unknown — configure before chat/i);
    // output_limit_source is 'configured' with no override, so it displays as Unknown
    expect(screen.getByText(/Output: Unknown/i)).toBeTruthy();

    fireEvent.click(screen.getByText('Advanced model limits'));
    fireEvent.change(screen.getByLabelText('Context limit'), { target: { value: '131072' } });
    fireEvent.change(screen.getByLabelText('Maximum output tokens'), { target: { value: '4096' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save LLM Configuration' }));

    await waitFor(() => {
      expect(apiMock.updateSettings).toHaveBeenCalledWith(
        expect.objectContaining({
          openai_compatible_model_limits: {
            'CaseSensitive/Model': { context_limit: 131072, max_output_tokens: 4096 },
          },
        }),
      );
    });
  });

  it('restores discovered compatible limits after clearing an override', async () => {
    chatModelsSectionState.autoOpenModal = false;
    apiMock.getSettings.mockResolvedValueOnce(
      buildSettingsResponse({
        llm_provider: 'openai_compatible',
        openai_compatible_base_url: 'https://compatible.example/v1',
      }),
    );
    apiMock.fetchLLMModels.mockResolvedValueOnce({
      success: true,
      models: [
        {
          id: 'model-a',
          name: 'model-a',
          context_limit: 4096,
          context_limit_source: 'provider',
          max_output_tokens: null,
          output_limit_source: null,
        },
      ],
    });

    render(<SettingsPanel />);
    fireEvent.click(await screen.findByRole('button', { name: /LLM Providers/i }));
    fireEvent.change(await screen.findByLabelText('Model'), { target: { value: 'model-a' } });
    fireEvent.click(await screen.findByRole('button', { name: 'Fetch Models' }));
    await screen.findByText(/Context: 4096 \(provider\)/i);
    fireEvent.click(screen.getByText('Advanced model limits'));
    fireEvent.change(screen.getByLabelText('Context limit'), { target: { value: '8192' } });
    await screen.findByText(/Context: 8192 \(configured\)/i);
    fireEvent.change(screen.getByLabelText('Context limit'), { target: { value: '' } });
    await screen.findByText(/Context: 4096 \(provider\)/i);
  });

  it('saved override with fetch configured source clears correctly', async () => {
    chatModelsSectionState.autoOpenModal = false;
    // Seed settings with saved override in formData
    const savedOverrides = {
      'test-model': {
        context_limit: 16384,
        max_output_tokens: 8192,
      },
    };
    apiMock.getSettings.mockResolvedValueOnce(
      buildSettingsResponse({
        llm_provider: 'openai_compatible',
        openai_compatible_base_url: 'https://compatible.example/v1',
        openai_compatible_model_limits: savedOverrides,
      }),
    );
    // Fetch returns model with 'configured' source (old saved provider metadata)
    apiMock.fetchLLMModels.mockResolvedValueOnce({
      success: true,
      models: [
        {
          id: 'test-model',
          name: 'test-model',
          context_limit: 5000,
          context_limit_source: 'configured',
          max_output_tokens: 2000,
          output_limit_source: 'configured',
        },
      ],
    });

    render(<SettingsPanel />);
    const accordionToggle = await screen.findByRole('button', { name: /LLM Providers/i });
    fireEvent.click(accordionToggle);
    fireEvent.change(await screen.findByLabelText('Model'), { target: { value: 'test-model' } });
    fireEvent.click(await screen.findByRole('button', { name: 'Fetch Models' }));

    // Saved override should display as current (16384 configured, not 5000 configured)
    await screen.findByText(/Context: 16384 \(configured\)/i);
    expect(screen.getByText(/Output: 8192 \(configured\)/i)).toBeTruthy();

    // Open advanced limits and clear the fields
    fireEvent.click(screen.getByText('Advanced model limits'));
    fireEvent.change(screen.getByLabelText('Context limit'), { target: { value: '' } });
    fireEvent.change(screen.getByLabelText('Maximum output tokens'), { target: { value: '' } });

    // After clearing: should show "Unknown" (not stale 5000 configured)
    // because fetch result context_limit_source was 'configured' and there's no current override
    await screen.findByText(/Unknown — configure before chat/i);
    expect(screen.getByText(/Output: Unknown/i)).toBeTruthy();

    // Verify override map is deleted when both fields are empty
    fireEvent.click(screen.getByRole('button', { name: 'Save LLM Configuration' }));
    await waitFor(() => {
      expect(apiMock.updateSettings).toHaveBeenCalledWith(
        expect.objectContaining({
          openai_compatible_model_limits: {}, // Map should be empty or removed
        }),
      );
    });
  });
});
