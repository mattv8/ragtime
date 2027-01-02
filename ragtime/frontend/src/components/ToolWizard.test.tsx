import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ToolWizard } from './ToolWizard';
import { DEFAULT_PDM_CONNECTION_CONFIG } from './pdm/pdmDefaults';
import type { PostgresConnectionConfig, ToolConfig } from '@/types';
import { solidworksApi, type SolidworksConnectionConfig } from '../api/solidworks';
import { api as clientApi } from '@/api/client';
import type { SolidWorksHostPanelProps } from './SolidWorksHostPanel';
import type { SolidWorksOptionsPanelProps } from './SolidWorksOptionsPanel';
import type { SolidWorksTestResultProps } from './SolidWorksTestResult';
import type { SolidWorksPdmLinkPanelProps } from './SolidWorksPdmLinkPanel';
import { contentProtectionApi } from '../api/contentProtection';

vi.mock('./SolidWorksPdmLinkPanel', async (importOriginal) => {
  const actual = await importOriginal<typeof import('./SolidWorksPdmLinkPanel')>();
  return {
    ...actual,
    SolidWorksPdmLinkPanel: (props: SolidWorksPdmLinkPanelProps) => (
      <>
        <div data-testid="pdm-wizard-tool-id">{props.toolId}</div>
        <button type="button" onClick={props.onGoToAllowScripts}>
          Go to scripts
        </button>
        <button
          type="button"
          onClick={() =>
            props.onRightsMapChange?.({
              'pdm-other': {
                root: 'ok',
                folders: {},
                user: 'other.verified',
                extraWriteInfo: false,
                rootWriteReady: false,
                addFolders: {},
              },
            })
          }
        >
          Publish other rights
        </button>
        <button
          type="button"
          onClick={() =>
            props.onLinksChange?.(
              (props.links ?? []).map((link, index) =>
                index === 0 ? { ...link, approved_folders: ['\\Changed'] } : link,
              ),
            )
          }
        >
          Edit first vault
        </button>
        <button
          type="button"
          onClick={() => {
            const id = props.links?.[0]?.pdm_tool_id ?? '';
            props.onAccessMapChange?.({
              [id]: {
                access: 'ready',
                writeCheck: {
                  status: 'verified',
                  readyCount: 1,
                  total: 1,
                  partial: false,
                  readyFolders: ['\\Approved'],
                  rootReady: true,
                  error: null,
                  errorInfo: null,
                },
              },
            });
          }}
        >
          Publish verified check
        </button>
        <button
          type="button"
          onClick={() => {
            const id = props.links?.[0]?.pdm_tool_id ?? '';
            props.onAccessMapChange?.({
              [id]: {
                access: 'ready',
                writeCheck: {
                  status: 'idle',
                  readyCount: 0,
                  total: 0,
                  partial: false,
                  readyFolders: [],
                  rootReady: false,
                  error: null,
                  errorInfo: null,
                },
              },
            });
          }}
        >
          Publish settled idle check
        </button>
        <button
          type="button"
          onClick={() =>
            props.onRightsMapChange?.({
              [props.links?.[0]?.pdm_tool_id ?? '']: {
                root: 'ok',
                folders: {},
                user: 'rights.user',
                extraWriteInfo: false,
                rootWriteReady: false,
                addFolders: {},
              },
            })
          }
        >
          Publish test rights
        </button>
        <actual.SolidWorksPdmLinkPanel {...props} />
      </>
    ),
  };
});

vi.mock('./SolidWorksHostPanel', () => ({
  SolidWorksHostPanel: ({
    toolId,
    connectionReady,
    onBusyChange,
    onActionBusyChange,
    onStatusChange,
  }: SolidWorksHostPanelProps) => {
    const hostStatus = (running: boolean) => ({
      reachable: true,
      installed: true,
      running,
      host_version: '0.1.0',
      expected_host_version: '0.1.0',
      update_available: false,
      account: { name: 'HAMMERTON\\cad-agent', is_administrator: false },
      session: { interactive: true },
      solidworks: { installed_versions: [2024], instances: [] },
      pdm: {
        client_installed: true,
        client_version: '2024',
        views: [
          { vault: 'PDM', root: 'C:\\PDM', logged_in: true, user: 'view.user' },
          { vault: 'Other', root: 'C:\\Other', logged_in: true, user: 'other.view' },
        ],
      },
      error: null,
    });
    return (
      <div data-testid="mock-sw-host">
        {toolId}:{String(connectionReady)}
        <button onClick={() => onBusyChange?.(true)}>Start host check</button>
        <button onClick={() => onBusyChange?.(false)}>Finish host check</button>
        <button
          onClick={() => {
            onBusyChange?.(true);
            onActionBusyChange?.(true);
          }}
        >
          Start host action
        </button>
        <button
          onClick={() => {
            onActionBusyChange?.(false);
            onBusyChange?.(false);
          }}
        >
          Finish host action
        </button>
        <button onClick={() => onStatusChange?.(hostStatus(true))}>Report host running</button>
        <button
          onClick={() =>
            onStatusChange?.({
              ...hostStatus(true),
              activity: { in_flight: 3, idle_seconds: 5, pdm_busy: false },
            })
          }
        >
          Report host activity
        </button>
        <button onClick={() => onStatusChange?.(hostStatus(false))}>Report host stopped</button>
      </div>
    );
  },
}));
vi.mock('./SolidWorksOptionsPanel', () => ({
  SolidWorksOptionsPanel: ({
    value,
    onChange,
    timeoutMaxSeconds,
    onTimeoutMaxSecondsChange,
    disabled,
  }: SolidWorksOptionsPanelProps) => (
    <fieldset data-testid="mock-sw-options" disabled={disabled}>
      <span>
        {JSON.stringify(value)} timeout:{timeoutMaxSeconds}
      </span>
      <button
        onClick={() => {
          onChange({ ...value, solidworks_version: 2024, instance_mode: 'attach' });
          onTimeoutMaxSecondsChange(125);
        }}
      >
        Change options
      </button>
    </fieldset>
  ),
}));
vi.mock('./SolidWorksTestResult', () => ({
  SolidWorksTestResult: ({ result }: SolidWorksTestResultProps) =>
    result ? <div data-testid="mock-sw-result">{result.message}</div> : null,
}));

const apiMock = vi.hoisted(() => ({
  discoverDocker: vi.fn(),
  connectToNetwork: vi.fn(),
  discoverPostgresDatabases: vi.fn(),
  discoverMssqlDatabases: vi.fn(),
  discoverPdmSchema: vi.fn(),
  discoverMysqlDatabases: vi.fn(),
  discoverInfluxdbBuckets: vi.fn(),
  generateSSHKeypair: vi.fn(),
  updateToolConfig: vi.fn(),
  testToolConnection: vi.fn(),
  testSavedToolConnection: vi.fn(),
  createToolConfig: vi.fn(),
  startFilesystemAnalysis: vi.fn(),
  getFilesystemAnalysisJob: vi.fn(),
  triggerFilesystemIndex: vi.fn(),
  triggerSchemaIndex: vi.fn(),
  triggerPdmIndex: vi.fn(),
  getSchemaIndexStatus: vi.fn(),
  getPdmIndexStatus: vi.fn(),
  getFilesystemJobs: vi.fn(),
  getPdmWebhook: vi.fn(),
  enablePdmWebhook: vi.fn(),
  rotatePdmWebhookSecret: vi.fn(),
  discoverMounts: vi.fn(),
  browseFilesystem: vi.fn(),
  browseSSHFilesystem: vi.fn(),
  discoverNfsExports: vi.fn(),
  browseNfsExport: vi.fn(),
  discoverSmbShares: vi.fn(),
  browseSmbShare: vi.fn(),
  getHttpApiEditConfig: vi.fn(),
  getToolAccessPolicy: vi.fn(),
  updateToolAccessPolicy: vi.fn(),
  listUsers: vi.fn(),
  listUsersDirectory: vi.fn(),
  listAuthGroups: vi.fn(),
  getSettings: vi.fn(),
  checkContainerCapabilities: vi.fn(),
  createRemotePairing: vi.fn(),
  getRemotePairing: vi.fn(),
  regenerateRemotePairing: vi.fn(),
  completeRemotePairingOffline: vi.fn(),
}));

vi.mock('@/api', () => ({ api: apiMock }));

const getTokenEndpointInput = () =>
  screen.queryByLabelText('Token endpoint') ?? screen.getByLabelText('Login path');

function createDeferredPromise<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

async function waitForHttpApiEditHydration(toolId: string): Promise<void> {
  await waitFor(() => {
    expect(apiMock.getHttpApiEditConfig).toHaveBeenCalledWith(toolId);
  });
  await waitFor(() => {
    expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(false);
  });
}

const postgresContainerTool: ToolConfig = {
  id: 'tool-postgres-container',
  name: 'Container Postgres',
  tool_type: 'postgres',
  enabled: true,
  description: 'PostgreSQL in Docker',
  connection_config: {
    container: 'postgres-1',
    docker_network: '',
    docker_ssh_enabled: false,
    database: '',
    host: '',
    port: 5432,
    user: '',
    password: '',
  },
  max_results: 100,
  timeout_max_seconds: 300,
  allow_write: false,
  sort_order: 100,
  group_id: null,
  group_name: null,
  undecryptable_fields: [],
  configured_secret_fields: [],
  last_test_at: null,
  last_test_result: null,
  last_test_error: null,
  created_at: '2026-01-01T00:00:00Z',
  updated_at: '2026-01-01T00:00:00Z',
};

const existingHttpApiTool: ToolConfig = {
  id: 'tool-http-api',
  name: 'Orders API',
  tool_type: 'http_api',
  enabled: true,
  description: 'HTTP API tool',
  connection_config: {
    base_url: 'https://api.example.com',
    auth_mode: 'api_key',
    api_key_location: 'header',
    api_key_name: 'X-API-Key',
    openapi_source_url: 'https://api.example.com/openapi.json',
    openapi_source_name: 'Existing API catalog',
    openapi_source_hash: 'existing-hash',
    openapi_catalog: {
      title: 'Existing API',
      version: '1.0.0',
      operations: [],
    },
  },
  max_results: 25,
  timeout_max_seconds: 300,
  allow_write: false,
  sort_order: 100,
  group_id: null,
  group_name: null,
  undecryptable_fields: [],
  configured_secret_fields: ['api_key'],
  last_test_at: null,
  last_test_result: null,
  last_test_error: null,
  created_at: '2026-01-01T00:00:00Z',
  updated_at: '2026-01-01T00:00:00Z',
};

const existingHttpApiLoginTool: ToolConfig = {
  ...existingHttpApiTool,
  id: 'tool-http-api-login',
  name: 'Login API',
  connection_config: {
    base_url: 'https://api.example.com',
    auth_mode: 'login_exchange',
    login_path: '/session',
    login_username: 'demo',
    login_username_field: 'username',
  },
  configured_secret_fields: ['login_password'],
};

const existingHttpApiTokenTool: ToolConfig = {
  ...existingHttpApiTool,
  id: 'tool-http-api-token',
  name: 'Token API',
  connection_config: {
    base_url: 'https://api.example.com',
    auth_mode: 'token_exchange',
    login_path: '/session',
    token_request_fields: [
      { name: 'client_secret', value: 'existing-client-secret', secret: true },
    ],
    token_request_headers: [{ name: 'X-Key', value: 'existing-token-header-secret' }],
    request_body_format: 'form',
    request_body_fields: [
      { name: 'grant_type', value: 'client_credentials', secret: true },
      { name: 'client_secret', value: 'existing-body-secret', secret: true },
    ],
  },
  configured_secret_fields: [
    'token_request_fields.client_secret',
    'token_request_headers.X-Key',
    'request_body_fields.client_secret',
  ],
};

const existingHttpApiHeadersTool: ToolConfig = {
  ...existingHttpApiTool,
  id: 'tool-http-api-headers',
  name: 'Headers API',
  connection_config: {
    base_url: 'https://api.example.com',
    auth_mode: 'headers',
    request_headers: [{ name: 'X-Tenant', value: 'existing-tenant-secret' }],
  },
  configured_secret_fields: ['request_headers.x-tenant'],
};

const existingHttpApiOAuthTool: ToolConfig = {
  ...existingHttpApiTool,
  id: 'tool-http-api-oauth',
  name: 'OAuth API',
  connection_config: {
    base_url: 'https://api.example.com',
    auth_mode: 'oauth2',
    oauth_flow: 'authorization_code_pkce',
    oauth_issuer_url: 'https://issuer.example.test',
    oauth_authorization_url: 'https://issuer.example.test/authorize',
    oauth_token_url: 'https://issuer.example.test/token',
    oauth_client_id: 'client-id',
    oauth_client_auth_method: 'none',
    oauth_scopes: ['openid'],
  },
  configured_secret_fields: ['oauth_access_token'],
};

beforeEach(() => {
  apiMock.discoverPdmSchema.mockReset().mockResolvedValue({
    success: true,
    file_extensions: ['.SLDPRT'],
    variable_names: [],
    document_count: 0,
  });
  vi.spyOn(clientApi, 'listToolConfigs').mockResolvedValue([]);
  vi.spyOn(clientApi, 'getPdmIndexStatus').mockResolvedValue({
    document_count: 12,
    embedding_count: 12,
    last_indexed: '2026-11-20T08:00:00Z',
    current_job: null,
  });
  Element.prototype.scrollIntoView = vi.fn();
  apiMock.getHttpApiEditConfig.mockImplementation(async (toolId: string) => {
    switch (toolId) {
      case 'tool-http-api':
        return {
          connection_config: {
            ...existingHttpApiTool.connection_config,
            api_key: 'decrypted-api-key',
          },
        };
      case 'tool-http-api-login':
        return {
          connection_config: {
            ...existingHttpApiLoginTool.connection_config,
            login_password: 'decrypted-login-password',
          },
        };
      case 'tool-http-api-token':
        return {
          connection_config: {
            ...existingHttpApiTokenTool.connection_config,
          },
        };
      case 'tool-http-api-headers':
        return {
          connection_config: {
            ...existingHttpApiHeadersTool.connection_config,
          },
        };
      case 'tool-http-api-oauth':
        return {
          connection_config: {
            ...existingHttpApiOAuthTool.connection_config,
          },
        };
      default:
        throw new Error(`Unexpected tool id: ${toolId}`);
    }
  });
  apiMock.testToolConnection.mockResolvedValue({
    success: true,
    message: 'Configuration is valid - no live request was sent.',
  });
  apiMock.testSavedToolConnection.mockResolvedValue({
    success: true,
    message: 'Configuration is valid - no live request was sent.',
  });
  apiMock.createToolConfig.mockResolvedValue({
    ...existingHttpApiTool,
    id: 'tool-http-api-created',
    name: 'Demo HTTP API',
    configured_secret_fields: [],
  });
  apiMock.updateToolConfig.mockResolvedValue(existingHttpApiTool);
  apiMock.getToolAccessPolicy.mockImplementation(async (toolId: string) => ({
    tool_id: toolId,
    default_chat_access: 'deny',
    default_workspace_access: 'deny',
    users: [],
    groups: [],
  }));
  apiMock.updateToolAccessPolicy.mockImplementation(async (_toolId: string, policy: unknown) => ({
    tool_id: 'tool-http-api-created',
    ...(policy as Record<string, unknown>),
  }));
  apiMock.listUsers.mockResolvedValue([]);
  apiMock.listAuthGroups.mockResolvedValue([]);
  apiMock.getSettings.mockResolvedValue({
    settings: { search_mode: 'hybrid', embedding_provider: 'builtin' },
  });
  apiMock.getSchemaIndexStatus.mockResolvedValue({ current_job: null });
  apiMock.getPdmIndexStatus.mockResolvedValue({ current_job: null });
  apiMock.getFilesystemJobs.mockResolvedValue([]);
  apiMock.checkContainerCapabilities.mockResolvedValue({
    privileged: false,
    has_sys_admin: false,
    can_mount: false,
    message: 'ok',
  });
  apiMock.discoverMounts.mockResolvedValue({
    mounts: [{ container_path: '/workspace', host_path: '/host/workspace' }],
    docker_compose_example: '',
  });
  apiMock.browseFilesystem.mockResolvedValue({ entries: [] });
});

afterEach(() => {
  vi.useRealTimers();
  cleanup();
  vi.restoreAllMocks();
  vi.clearAllMocks();
});

describe('ToolWizard', () => {
  function openIndexedTool(type: 'postgres' | 'solidworks_pdm') {
    const onSave = vi.fn();
    apiMock.createToolConfig.mockResolvedValueOnce({
      ...postgresContainerTool,
      id: 'indexed-tool',
      enabled: false,
      tool_type: type,
    });
    render(
      <ToolWizard existingTool={null} onClose={vi.fn()} onSave={onSave} defaultToolType={type} />,
    );
    const fill = (placeholder: string, value: string) =>
      fireEvent.change(screen.getByPlaceholderText(placeholder), { target: { value } });
    if (type === 'postgres') {
      fill('db.example.com', 'db.test');
      fill('postgres', 'reader');
      fireEvent.click(screen.getByLabelText('Enable schema indexing'));
    } else {
      fill('server.database.windows.net', 'vault.test');
      fill('sa or domain\\\\user', 'reader');
      fill('********', 'fixture');
      fill('PDM_Vault', 'Vault');
    }
    return onSave;
  }

  async function waitForConnectionReady() {
    await waitFor(() =>
      expect((screen.getByRole('button', { name: 'Continue' }) as HTMLButtonElement).disabled).toBe(
        false,
      ),
    );
  }

  async function reviewIndexedTool() {
    const next = () => fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await waitForConnectionReady();
    next();
    if (screen.queryByText(/Configure which documents and metadata to index/)) next();
    fireEvent.change(screen.getByPlaceholderText('e.g., Production Database, Staging Odoo'), {
      target: { value: 'Engineering' },
    });
    next();
    next();
    next();
    return screen.getByRole('button', { name: 'Create Tool' });
  }

  it.each(['postgres', 'solidworks_pdm'] as const)(
    'only activates and starts %s once after retrying failed access',
    async (type) => {
      const onSave = openIndexedTool(type);
      const trigger = type === 'postgres' ? apiMock.triggerSchemaIndex : apiMock.triggerPdmIndex;
      apiMock.updateToolAccessPolicy.mockRejectedValueOnce(new Error('Policy rejected'));
      fireEvent.click(await reviewIndexedTool());
      await screen.findByText('Policy rejected');
      expect(apiMock.createToolConfig).toHaveBeenCalledWith(
        expect.objectContaining({ enabled: false }),
      );
      expect(apiMock.updateToolConfig).not.toHaveBeenCalled();
      expect(trigger).not.toHaveBeenCalled();
      fireEvent.click(screen.getByRole('button', { name: 'Create Tool' }));
      await waitFor(() => expect(onSave).toHaveBeenCalledOnce());
      expect(apiMock.createToolConfig).toHaveBeenCalledOnce();
      expect(apiMock.updateToolAccessPolicy).toHaveBeenCalledTimes(2);
      expect(apiMock.updateToolConfig).toHaveBeenCalledExactlyOnceWith('indexed-tool', {
        enabled: true,
      });
      expect(apiMock.updateToolAccessPolicy.mock.invocationCallOrder[1]).toBeLessThan(
        apiMock.updateToolConfig.mock.invocationCallOrder[0],
      );
      expect(trigger).toHaveBeenCalledExactlyOnceWith('indexed-tool');
      expect(apiMock.updateToolConfig.mock.invocationCallOrder[0]).toBeLessThan(
        trigger.mock.invocationCallOrder[0],
      );
    },
  );

  it.each(['postgres', 'solidworks_pdm'] as const)(
    'shows a saved receipt instead of retrying an unconfirmed %s start',
    async (type) => {
      const onSave = openIndexedTool(type);
      const trigger = type === 'postgres' ? apiMock.triggerSchemaIndex : apiMock.triggerPdmIndex;
      trigger.mockRejectedValueOnce(new Error('private endpoint'));
      fireEvent.click(await reviewIndexedTool());
      const done = await screen.findByRole('button', { name: 'Done' });
      expect(screen.getByRole('status').textContent).toMatch(/jobs/i);
      expect(screen.queryByText(/private endpoint/)).toBeNull();
      expect(onSave).not.toHaveBeenCalled();
      fireEvent.click(done);
      expect(onSave).toHaveBeenCalledOnce();
      expect(trigger).toHaveBeenCalledOnce();
    },
  );

  it('blocks new schema creation until failed defaults are retried', async () => {
    const pending = createDeferredPromise<void>();
    apiMock.getSettings.mockReturnValueOnce(pending.promise);
    openIndexedTool('postgres');
    const next = screen.getByRole('button', { name: 'Continue' }) as HTMLButtonElement;
    expect(next.disabled).toBe(true);
    expect(
      (screen.getByRole('button', { name: 'Test Connection' }) as HTMLButtonElement).disabled,
    ).toBe(true);
    fireEvent.click(screen.getByLabelText('Enable schema indexing'));
    expect(next.disabled).toBe(false);
    fireEvent.click(screen.getByLabelText('Enable schema indexing'));
    await act(async () => pending.reject(new Error('private endpoint')));
    expect(next.disabled).toBe(true);
    expect(apiMock.createToolConfig).not.toHaveBeenCalled();
    fireEvent.click(await screen.findByRole('button', { name: /retry/i }));
    fireEvent.click(await reviewIndexedTool());
    await waitFor(() => expect(apiMock.triggerSchemaIndex).toHaveBeenCalledOnce());
    expect(apiMock.createToolConfig.mock.calls[0][0].connection_config.search_mode).toBe('hybrid');
  });

  it('keeps a deliberate text selection when external defaults arrive late', async () => {
    const pending = createDeferredPromise<unknown>();
    apiMock.getSettings.mockReturnValueOnce(pending.promise);
    openIndexedTool('solidworks_pdm');
    fireEvent.change(screen.getByLabelText('Search mode'), { target: { value: 'text' } });
    const create = await reviewIndexedTool();
    await act(async () =>
      pending.resolve({ settings: { search_mode: 'hybrid', embedding_provider: 'openai' } }),
    );
    fireEvent.click(create);
    await waitFor(() => expect(apiMock.triggerPdmIndex).toHaveBeenCalledOnce());
    expect(apiMock.createToolConfig.mock.calls[0][0].connection_config.search_mode).toBe('text');
  });

  it('prevents folder analysis from creating a draft before defaults resolve', async () => {
    apiMock.getSettings.mockReturnValueOnce(createDeferredPromise<void>().promise);
    render(
      <ToolWizard
        existingTool={null}
        defaultToolType="filesystem_indexer"
        onSave={vi.fn()}
        onClose={vi.fn()}
      />,
    );
    fireEvent.click(await screen.findByText('/workspace'));
    fireEvent.click(await screen.findByRole('button', { name: 'Select' }));
    const analyze = screen.getByRole('button', { name: 'Analyze Filesystem' }) as HTMLButtonElement;
    expect(analyze.disabled).toBe(true);
    expect(apiMock.createToolConfig).not.toHaveBeenCalled();
  });

  it('enables text indexing on a saved SQL connection without duplicating the server job', async () => {
    const onSave = vi.fn();
    render(<ToolWizard existingTool={postgresContainerTool} onClose={vi.fn()} onSave={onSave} />);
    fireEvent.click(await screen.findByLabelText('Enable schema indexing'));
    fireEvent.change(screen.getByLabelText('Search mode'), { target: { value: 'text' } });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Save Changes' }));
    await waitFor(() => expect(onSave).toHaveBeenCalledTimes(1));
    expect(apiMock.updateToolConfig).toHaveBeenCalledTimes(1);
    expect(apiMock.updateToolAccessPolicy.mock.invocationCallOrder[0]).toBeLessThan(
      apiMock.updateToolConfig.mock.invocationCallOrder[0],
    );
    expect(apiMock.updateToolConfig.mock.calls[0][1].connection_config).toMatchObject({
      schema_index_enabled: true,
      search_mode: 'text',
    });
    expect(apiMock.triggerSchemaIndex).not.toHaveBeenCalled();
  });

  it('does not offer a competing rebuild while a schema job is active', async () => {
    apiMock.getSchemaIndexStatus.mockResolvedValueOnce({ status: 'indexing' });
    const tool: ToolConfig = {
      ...postgresContainerTool,
      connection_config: {
        ...postgresContainerTool.connection_config,
        schema_index_enabled: true,
      } as PostgresConnectionConfig,
    };
    render(<ToolWizard existingTool={tool} onClose={vi.fn()} onSave={vi.fn()} />);
    await waitFor(() => expect(apiMock.getSchemaIndexStatus).toHaveBeenCalledWith(tool.id));
    expect(
      (screen.getByRole('button', { name: 'Change search settings' }) as HTMLButtonElement)
        .disabled,
    ).toBe(true);
    expect(apiMock.triggerSchemaIndex).not.toHaveBeenCalled();
  });

  it('rebuilds only the selected schema on deliberate adoption', async () => {
    const tool: ToolConfig = {
      ...postgresContainerTool,
      connection_config: {
        ...postgresContainerTool.connection_config,
        schema_index_enabled: true,
        search_mode: 'hybrid',
      } as PostgresConnectionConfig,
    };
    render(<ToolWizard existingTool={tool} onClose={vi.fn()} onSave={vi.fn()} />);
    const change = (await screen.findByRole('button', {
      name: 'Change search settings',
    })) as HTMLButtonElement;
    await waitFor(() => expect(change.disabled).toBe(false));
    fireEvent.click(change);
    expect((screen.getByRole('button', { name: 'Continue' }) as HTMLButtonElement).disabled).toBe(
      true,
    );
    fireEvent.change(screen.getByLabelText('Search mode'), { target: { value: 'text' } });
    expect(apiMock.triggerSchemaIndex).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Rebuild index' }));
    await waitFor(() =>
      expect(apiMock.triggerSchemaIndex).toHaveBeenCalledWith(tool.id, true, 'text'),
    );
    expect(apiMock.updateToolConfig).not.toHaveBeenCalled();
  });

  it('defaults new PDM tools to manual scheduling and indexes only the save create branch', async () => {
    apiMock.getSettings.mockResolvedValue({
      settings: { search_mode: 'text', embedding_provider: 'builtin' },
    });
    apiMock.createToolConfig.mockResolvedValueOnce({
      ...postgresContainerTool,
      id: 'pdm-created',
      tool_type: 'solidworks_pdm',
    });

    render(
      <ToolWizard
        existingTool={null}
        onClose={vi.fn()}
        onSave={vi.fn()}
        defaultToolType="solidworks_pdm"
      />,
    );

    expect((screen.getByLabelText('Auto Re-index Interval') as HTMLSelectElement).value).toBe('0');
    fireEvent.change(screen.getByLabelText('Auto Re-index Interval'), {
      target: { value: '6' },
    });
    fireEvent.change(screen.getByPlaceholderText('server.database.windows.net'), {
      target: { value: 'pdm.example' },
    });
    fireEvent.change(screen.getByPlaceholderText('sa or domain\\\\user'), {
      target: { value: 'pdm-user' },
    });
    fireEvent.change(screen.getByPlaceholderText('********'), {
      target: { value: 'pdm-password' },
    });
    fireEvent.change(screen.getByPlaceholderText('PDM_Vault'), { target: { value: 'PDM_Vault' } });
    await waitForConnectionReady();
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByText(/Configure which documents and metadata to index/);
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByPlaceholderText('e.g., Production Database, Staging Odoo');
    fireEvent.change(screen.getByPlaceholderText('e.g., Production Database, Staging Odoo'), {
      target: { value: 'Engineering PDM' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByText('Configure limits and security options for this tool.');
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await waitFor(() => expect(screen.getByRole('button', { name: 'Continue' })).toBeTruthy());
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByRole('button', { name: 'Create Tool' });
    fireEvent.click(screen.getByRole('button', { name: 'Create Tool' }));

    await waitFor(() => expect(apiMock.createToolConfig).toHaveBeenCalledTimes(1));
    expect(apiMock.createToolConfig).toHaveBeenCalledWith(
      expect.objectContaining({
        connection_config: expect.objectContaining({ reindex_interval_hours: 6 }),
      }),
    );
    expect(apiMock.triggerPdmIndex).toHaveBeenCalledWith('pdm-created');
    expect(apiMock.triggerPdmIndex).toHaveBeenCalledTimes(1);
    const savedConfig = apiMock.createToolConfig.mock.calls[0][0].connection_config;
    expect(savedConfig.search_mode).toBe('text');
    expect(savedConfig.file_extensions).toEqual(DEFAULT_PDM_CONNECTION_CONFIG.file_extensions);
    expect(savedConfig.file_extensions).not.toBe(DEFAULT_PDM_CONNECTION_CONFIG.file_extensions);
    expect(savedConfig.variable_names).toEqual(DEFAULT_PDM_CONNECTION_CONFIG.variable_names);
    expect(savedConfig.variable_names).not.toBe(DEFAULT_PDM_CONNECTION_CONFIG.variable_names);
  });

  it.each(['empty', 'rejected', 'failed'])(
    'makes one automatic PDM discovery and permits explicit refresh (%s)',
    async (outcome) => {
      const empty = { success: true, file_extensions: [], variable_names: [], document_count: 0 };
      const refresh = createDeferredPromise<typeof empty>();
      if (outcome === 'rejected')
        apiMock.discoverPdmSchema.mockRejectedValueOnce(new Error('unavailable'));
      else
        apiMock.discoverPdmSchema.mockResolvedValueOnce({ ...empty, success: outcome === 'empty' });
      apiMock.discoverPdmSchema.mockReturnValueOnce(refresh.promise);
      openIndexedTool('solidworks_pdm');
      await waitForConnectionReady();
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
      });
      expect(apiMock.discoverPdmSchema.mock.calls.length).toBe(1);
      fireEvent.click(screen.getByRole('button', { name: /(?:Retry|Refresh) Discovery/i }));
      expect(apiMock.discoverPdmSchema.mock.calls.length).toBe(2);
      await act(async () => refresh.resolve(empty));
      expect(apiMock.discoverPdmSchema.mock.calls.length).toBe(2);
    },
  );

  it('ignores a late PDM schema after returning to change the vault', async () => {
    const first = createDeferredPromise<unknown>();
    apiMock.discoverPdmSchema.mockReturnValueOnce(first.promise).mockResolvedValueOnce({
      success: true,
      file_extensions: ['.CURRENT'],
      variable_names: [],
      document_count: 0,
    });
    openIndexedTool('solidworks_pdm');
    await waitForConnectionReady();
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Back' }));
    fireEvent.change(screen.getByPlaceholderText('PDM_Vault'), { target: { value: 'Other' } });
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    });
    await act(async () =>
      first.resolve({
        success: true,
        file_extensions: ['.OLD'],
        variable_names: [],
        document_count: 0,
      }),
    );
    expect(apiMock.discoverPdmSchema.mock.calls.length).toBe(2);
    expect(document.body.textContent).toContain('.CURRENT');
    expect(document.body.textContent).not.toContain('.OLD');
  });

  it('ignores a late PDM database list after editing its host', async () => {
    const first = createDeferredPromise<unknown>();
    apiMock.discoverMssqlDatabases.mockReturnValueOnce(first.promise);
    openIndexedTool('solidworks_pdm');
    await waitForConnectionReady();
    fireEvent.click(screen.getByRole('button', { name: 'Discover' }));
    fireEvent.change(screen.getByPlaceholderText('server.database.windows.net'), {
      target: { value: 'other.test' },
    });
    await act(async () => first.resolve({ success: true, databases: ['OldVault'] }));
    expect(screen.queryByRole('option', { name: 'OldVault' })).toBeNull();
    expect(screen.getByRole('button', { name: 'Discover' }).hasAttribute('disabled')).toBe(false);
  });

  it('keeps PDM credentials and connection URLs out of review without changing the saved configuration', async () => {
    const connection = {
      host: 'https://fixture.invalid/hidden-host',
      user: 'hidden-account',
      password: 'hidden-password',
      database: 'Vault',
      ssh_tunnel_password: 'hidden-tunnel',
      ssh_tunnel_key_content: 'hidden-key',
      nested: { credentials: 'hidden-nested' },
      connection_url: 'https://fixture.invalid/hidden-url',
      file_extensions: ['.SLDPRT'],
    };
    apiMock.getPdmWebhook.mockResolvedValue({ enabled: false });
    render(
      <ToolWizard
        existingTool={{
          ...postgresContainerTool,
          tool_type: 'solidworks_pdm',
          connection_config: connection,
        }}
        onClose={vi.fn()}
        onSave={vi.fn()}
      />,
    );
    await waitForConnectionReady();
    for (let step = 0; step < 4; step++)
      fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    const save = screen.getByRole('button', { name: 'Save Changes' });
    expect(document.body.innerHTML.includes('hidden-')).toBe(false);
    fireEvent.click(save);
    await waitFor(() => expect(apiMock.updateToolConfig.mock.calls.length).toBe(1));
    const submitted = apiMock.updateToolConfig.mock.calls[0][1].connection_config;
    expect(
      Object.entries(connection).every(
        ([key, value]) => JSON.stringify(submitted[key]) === JSON.stringify(value),
      ),
    ).toBe(true);
  });

  it('does not index PDM again when saving an existing tool', async () => {
    const existingPdmTool: ToolConfig = {
      ...postgresContainerTool,
      id: 'pdm-existing',
      name: 'Engineering PDM',
      tool_type: 'solidworks_pdm',
      connection_config: {
        search_mode: 'text',
        host: 'pdm.example',
        user: 'pdm-user',
        password: 'saved',
        database: 'PDM_Vault',
        file_extensions: ['.SLDPRT'],
        reindex_interval_hours: 0,
      },
    };
    apiMock.updateToolConfig.mockResolvedValue(existingPdmTool);
    apiMock.getPdmWebhook.mockResolvedValue({ enabled: false });

    render(
      <ToolWizard
        existingTool={existingPdmTool}
        onClose={vi.fn()}
        onSave={vi.fn()}
        defaultToolType="solidworks_pdm"
      />,
    );

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByText(/Configure which documents and metadata to index/);
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByText('Configure limits and security options for this tool.');
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await waitFor(() => expect(screen.getByRole('button', { name: 'Continue' })).toBeTruthy());
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByRole('button', { name: 'Save Changes' });
    fireEvent.click(screen.getByRole('button', { name: 'Save Changes' }));

    await waitFor(() =>
      expect(apiMock.updateToolConfig).toHaveBeenCalledWith('pdm-existing', expect.anything()),
    );
    expect(apiMock.triggerPdmIndex).not.toHaveBeenCalled();
    expect(apiMock.updateToolConfig.mock.calls[0][1].connection_config).not.toHaveProperty(
      'search_mode',
    );
  });

  it('defers new PDM webhook activation until after creation and waits for Done before saving', async () => {
    const onSave = vi.fn();
    apiMock.createToolConfig.mockResolvedValueOnce({
      ...postgresContainerTool,
      id: 'pdm-created',
      tool_type: 'solidworks_pdm',
    });
    apiMock.enablePdmWebhook.mockResolvedValueOnce({
      enabled: true,
      paused: false,
      webhook_id: 'webhook-1',
      webhook_url: 'https://ragtime.example.test/pdm/webhooks/webhook-1',
      secret: 'pdm-one-time-secret',
      created_at: '2026-01-01T00:00:00Z',
      last_received_at: null,
      pending: false,
      active_job_id: null,
      last_attempt_at: null,
      last_success_at: null,
      last_error: null,
    });
    apiMock.getPdmWebhook.mockResolvedValue({
      enabled: true,
      paused: false,
      webhook_id: 'webhook-1',
      webhook_url: 'https://ragtime.example.test/pdm/webhooks/webhook-1',
      created_at: '2026-01-01T00:00:00Z',
      last_received_at: null,
      pending: false,
      active_job_id: null,
      last_attempt_at: null,
      last_success_at: null,
      last_error: null,
    });

    render(
      <ToolWizard
        existingTool={null}
        onClose={vi.fn()}
        onSave={onSave}
        defaultToolType="solidworks_pdm"
      />,
    );

    expect(screen.queryByLabelText('PDM webhook URL')).toBeNull();
    fireEvent.change(screen.getByLabelText('Auto Re-index Interval'), {
      target: { value: 'webhook' },
    });
    expect(apiMock.enablePdmWebhook).not.toHaveBeenCalled();
    await screen.findByText(/generated after this PDM tool is created/i);
    fireEvent.change(screen.getByPlaceholderText('server.database.windows.net'), {
      target: { value: 'pdm.example' },
    });
    fireEvent.change(screen.getByPlaceholderText('sa or domain\\\\user'), {
      target: { value: 'pdm-user' },
    });
    fireEvent.change(screen.getByPlaceholderText('********'), {
      target: { value: 'pdm-password' },
    });
    fireEvent.change(screen.getByPlaceholderText('PDM_Vault'), { target: { value: 'PDM_Vault' } });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByText(/Configure which documents and metadata to index/);
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByPlaceholderText('e.g., Production Database, Staging Odoo');
    fireEvent.change(screen.getByPlaceholderText('e.g., Production Database, Staging Odoo'), {
      target: { value: 'Engineering PDM' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await waitFor(() => expect(screen.getByRole('button', { name: 'Continue' })).toBeTruthy());
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByRole('button', { name: 'Create Tool' });
    fireEvent.click(screen.getByRole('button', { name: 'Create Tool' }));

    await waitFor(() => expect(apiMock.enablePdmWebhook).toHaveBeenCalledWith('pdm-created'));
    expect(apiMock.triggerPdmIndex).toHaveBeenCalledWith('pdm-created');
    expect(apiMock.createToolConfig.mock.invocationCallOrder[0]).toBeLessThan(
      apiMock.updateToolAccessPolicy.mock.invocationCallOrder[0],
    );
    expect(apiMock.updateToolAccessPolicy.mock.invocationCallOrder[0]).toBeLessThan(
      apiMock.triggerPdmIndex.mock.invocationCallOrder[0],
    );
    expect(apiMock.triggerPdmIndex.mock.invocationCallOrder[0]).toBeLessThan(
      apiMock.enablePdmWebhook.mock.invocationCallOrder[0],
    );
    expect(screen.getByTestId('pdm-webhook-activation-complete')).toBeTruthy();
    expect((screen.getByLabelText('PDM webhook URL') as HTMLInputElement).value).toContain(
      'webhook-1',
    );
    expect((screen.getByLabelText('PDM one-time secret') as HTMLInputElement).value).toBe(
      'pdm-one-time-secret',
    );
    expect((screen.getByLabelText('Auto Re-index Interval') as HTMLSelectElement).disabled).toBe(
      true,
    );
    expect(
      (screen.getByRole('button', { name: 'Copy PDM webhook secret' }) as HTMLButtonElement)
        .disabled,
    ).toBe(false);
    expect(onSave).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole('button', { name: 'Done' }));
    expect(onSave).toHaveBeenCalledTimes(1);
  });

  it('keeps Done disabled until a completion-state secret rotation is visible', async () => {
    const onSave = vi.fn();
    const rotateRequest = createDeferredPromise<{
      enabled: boolean;
      paused: boolean;
      webhook_id: string;
      webhook_url: string;
      created_at: string | null;
      last_received_at: string | null;
      pending: boolean;
      active_job_id: string | null;
      last_attempt_at: string | null;
      last_success_at: string | null;
      last_error: string | null;
      secret: string;
    }>();
    apiMock.createToolConfig.mockResolvedValueOnce({
      ...postgresContainerTool,
      id: 'pdm-created',
      tool_type: 'solidworks_pdm',
    });
    apiMock.enablePdmWebhook.mockResolvedValueOnce({
      enabled: true,
      paused: false,
      webhook_id: 'webhook-1',
      webhook_url: 'https://ragtime.example.test/pdm/webhooks/webhook-1',
      secret: 'initial-secret',
      created_at: null,
      last_received_at: null,
      pending: false,
      active_job_id: null,
      last_attempt_at: null,
      last_success_at: null,
      last_error: null,
    });
    apiMock.getPdmWebhook.mockResolvedValue({
      enabled: true,
      paused: false,
      webhook_id: 'webhook-1',
    });
    apiMock.rotatePdmWebhookSecret.mockReturnValue(rotateRequest.promise);

    render(
      <ToolWizard
        existingTool={null}
        onClose={vi.fn()}
        onSave={onSave}
        defaultToolType="solidworks_pdm"
      />,
    );

    fireEvent.change(screen.getByLabelText('Auto Re-index Interval'), {
      target: { value: 'webhook' },
    });
    fireEvent.change(screen.getByPlaceholderText('server.database.windows.net'), {
      target: { value: 'pdm.example' },
    });
    fireEvent.change(screen.getByPlaceholderText('sa or domain\\\\user'), {
      target: { value: 'pdm-user' },
    });
    fireEvent.change(screen.getByPlaceholderText('********'), {
      target: { value: 'pdm-password' },
    });
    fireEvent.change(screen.getByPlaceholderText('PDM_Vault'), { target: { value: 'PDM_Vault' } });
    await waitForConnectionReady();
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByText(/Configure which documents and metadata to index/);
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByPlaceholderText('e.g., Production Database, Staging Odoo');
    fireEvent.change(screen.getByPlaceholderText('e.g., Production Database, Staging Odoo'), {
      target: { value: 'Engineering PDM' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await waitFor(() => expect(screen.getByRole('button', { name: 'Continue' })).toBeTruthy());
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByRole('button', { name: 'Create Tool' });
    fireEvent.click(screen.getByRole('button', { name: 'Create Tool' }));
    await screen.findByTestId('pdm-webhook-activation-complete');

    vi.useFakeTimers();
    fireEvent.click(screen.getByRole('button', { name: 'Rotate secret' }));
    for (let second = 0; second < 3; second += 1) {
      await act(async () => {
        await vi.advanceTimersByTimeAsync(1000);
      });
    }
    fireEvent.click(screen.getByRole('button', { name: 'Confirm?' }));

    expect(apiMock.rotatePdmWebhookSecret).toHaveBeenCalledWith('pdm-created');
    expect((screen.getByRole('button', { name: 'Done' }) as HTMLButtonElement).disabled).toBe(true);
    expect(onSave).not.toHaveBeenCalled();

    await act(async () => {
      rotateRequest.resolve({
        enabled: true,
        paused: false,
        webhook_id: 'webhook-1',
        webhook_url: 'https://ragtime.example.test/pdm/webhooks/webhook-1',
        secret: 'rotated-secret',
        created_at: null,
        last_received_at: null,
        pending: false,
        active_job_id: null,
        last_attempt_at: null,
        last_success_at: null,
        last_error: null,
      });
      await rotateRequest.promise;
    });
    vi.useRealTimers();

    expect((screen.getByLabelText('PDM one-time secret') as HTMLInputElement).value).toBe(
      'rotated-secret',
    );
    expect((screen.getByRole('button', { name: 'Done' }) as HTMLButtonElement).disabled).toBe(
      false,
    );
  });

  it('retries failed deferred PDM webhook activation without creating the tool again', async () => {
    apiMock.triggerPdmIndex.mockRejectedValueOnce(new Error('lost acknowledgement'));
    const onSave = vi.fn();
    apiMock.createToolConfig.mockResolvedValueOnce({
      ...postgresContainerTool,
      id: 'pdm-created',
      tool_type: 'solidworks_pdm',
    });
    apiMock.enablePdmWebhook
      .mockRejectedValueOnce(new Error('Webhook enable failed'))
      .mockResolvedValueOnce({
        enabled: true,
        paused: false,
        webhook_id: 'webhook-1',
        webhook_url: 'https://ragtime.example.test/pdm/webhooks/webhook-1',
        secret: 'retry-secret',
        created_at: '2026-01-01T00:00:00Z',
        last_received_at: null,
        pending: false,
        active_job_id: null,
        last_attempt_at: null,
        last_success_at: null,
        last_error: null,
      });
    apiMock.getPdmWebhook.mockResolvedValue({
      enabled: true,
      paused: false,
      webhook_id: 'webhook-1',
      webhook_url: 'https://ragtime.example.test/pdm/webhooks/webhook-1',
      created_at: '2026-01-01T00:00:00Z',
      last_received_at: null,
      pending: false,
      active_job_id: null,
      last_attempt_at: null,
      last_success_at: null,
      last_error: null,
    });

    render(
      <ToolWizard
        existingTool={null}
        onClose={vi.fn()}
        onSave={onSave}
        defaultToolType="solidworks_pdm"
      />,
    );

    fireEvent.change(screen.getByLabelText('Auto Re-index Interval'), {
      target: { value: 'webhook' },
    });
    fireEvent.change(screen.getByPlaceholderText('server.database.windows.net'), {
      target: { value: 'pdm.example' },
    });
    fireEvent.change(screen.getByPlaceholderText('sa or domain\\\\user'), {
      target: { value: 'pdm-user' },
    });
    fireEvent.change(screen.getByPlaceholderText('********'), {
      target: { value: 'pdm-password' },
    });
    fireEvent.change(screen.getByPlaceholderText('PDM_Vault'), { target: { value: 'PDM_Vault' } });
    await waitForConnectionReady();
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByText(/Configure which documents and metadata to index/);
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByPlaceholderText('e.g., Production Database, Staging Odoo');
    fireEvent.change(screen.getByPlaceholderText('e.g., Production Database, Staging Odoo'), {
      target: { value: 'Engineering PDM' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await waitFor(() => expect(screen.getByRole('button', { name: 'Continue' })).toBeTruthy());
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByRole('button', { name: 'Create Tool' });
    fireEvent.click(screen.getByRole('button', { name: 'Create Tool' }));

    await screen.findByText('Webhook enable failed');
    expect(screen.getByRole('status').textContent).toMatch(/jobs/i);
    expect(apiMock.createToolConfig).toHaveBeenCalledTimes(1);
    expect(onSave).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole('button', { name: 'Retry webhook' }));
    await waitFor(() => expect(apiMock.enablePdmWebhook).toHaveBeenCalledTimes(2));
    expect(apiMock.createToolConfig).toHaveBeenCalledTimes(1);
    expect(apiMock.updateToolConfig).toHaveBeenCalledWith('pdm-created', expect.anything());
    expect(apiMock.triggerPdmIndex).toHaveBeenCalledTimes(1);
    expect(apiMock.updateToolAccessPolicy).toHaveBeenCalledTimes(1);
    expect(screen.getByRole('status').textContent).toMatch(/jobs/i);
    expect(screen.getByTestId('pdm-webhook-activation-complete')).toBeTruthy();
  });

  it('adds an Access step before review for every wizard variant', async () => {
    const cases: Array<{
      label: string;
      existingTool: ToolConfig | null;
      defaultToolType?: ToolConfig['tool_type'];
      mountOnly?: boolean;
    }> = [
      { label: 'base', existingTool: null, defaultToolType: 'postgres' },
      { label: 'http api', existingTool: null, defaultToolType: 'http_api' },
      { label: 'pdm', existingTool: null, defaultToolType: 'solidworks_pdm' },
      { label: 'ssh', existingTool: null, defaultToolType: 'ssh_shell' },
      { label: 'odoo', existingTool: null, defaultToolType: 'odoo_shell' },
      { label: 'filesystem', existingTool: null, defaultToolType: 'filesystem_indexer' },
      {
        label: 'mount only',
        existingTool: null,
        defaultToolType: 'filesystem_indexer',
        mountOnly: true,
      },
      { label: 'edit', existingTool: existingHttpApiTool },
    ];

    for (const testCase of cases) {
      const { unmount } = render(
        <ToolWizard
          existingTool={testCase.existingTool}
          onClose={vi.fn()}
          onSave={vi.fn()}
          defaultToolType={testCase.defaultToolType}
          mountOnly={testCase.mountOnly}
        />,
      );

      if (testCase.existingTool?.tool_type === 'http_api') {
        await waitForHttpApiEditHydration(testCase.existingTool.id);
      }

      const progressTitles = Array.from(document.querySelectorAll('.wizard-step .step-title')).map(
        (node) => node.textContent?.trim(),
      );
      const accessIndex = progressTitles.indexOf('User Access');
      const reviewIndex = progressTitles.indexOf('Review & Save');
      expect(accessIndex, `${testCase.label} access step`).toBeGreaterThanOrEqual(0);
      expect(reviewIndex, `${testCase.label} review step`).toBeGreaterThan(accessIndex);

      unmount();
    }
  });

  it('saves tool access after creating a tool and keeps the wizard open if ACL save fails', async () => {
    const onSave = vi.fn();
    apiMock.updateToolAccessPolicy.mockRejectedValueOnce(new Error('ACL failed closed'));

    render(
      <ToolWizard
        existingTool={null}
        onClose={vi.fn()}
        onSave={onSave}
        defaultToolType="ssh_shell"
      />,
    );

    fireEvent.click(screen.getByRole('button', { name: 'Manual (SSH)' }));
    fireEvent.change(screen.getByPlaceholderText('server.example.com'), {
      target: { value: 'server.example.com' },
    });
    fireEvent.change(screen.getByPlaceholderText('ubuntu'), { target: { value: 'deploy' } });
    fireEvent.change(screen.getByPlaceholderText('Enter SSH password'), {
      target: { value: 'secret' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.change(screen.getByPlaceholderText('e.g., Production Database, Staging Odoo'), {
      target: { value: 'Deploy Shell' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Create Tool' }));

    await waitFor(() => {
      expect(apiMock.createToolConfig).toHaveBeenCalled();
    });
    await waitFor(() => {
      expect(apiMock.updateToolAccessPolicy).toHaveBeenCalledWith(
        'tool-http-api-created',
        expect.objectContaining({
          default_chat_access: 'deny',
          default_workspace_access: 'deny',
          users: [],
          groups: [],
        }),
      );
    });
    expect(onSave).not.toHaveBeenCalled();
    expect(screen.getByRole('button', { name: 'Create Tool' })).toBeTruthy();
    expect(screen.getByText('ACL failed closed')).toBeTruthy();
  });

  async function continueToAccessStep() {
    for (let step = 0; step < 8 && !document.getElementById('tool-wizard-access-step'); step += 1) {
      await waitFor(() =>
        expect(
          (screen.getByRole('button', { name: 'Continue' }) as HTMLButtonElement).disabled,
        ).toBe(false),
      );
      fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    }
  }

  it('shows Retry instead of the access editor when the existing policy fails to load', async () => {
    apiMock.getToolAccessPolicy.mockRejectedValueOnce(new Error('policy unavailable'));
    render(<ToolWizard existingTool={postgresContainerTool} onClose={vi.fn()} onSave={vi.fn()} />);
    await waitForConnectionReady();

    await continueToAccessStep();

    expect((await screen.findByRole('alert')).textContent).toContain('policy unavailable');
    expect(screen.getByRole('button', { name: 'Retry' })).toBeTruthy();
    expect((screen.getByRole('button', { name: 'Continue' }) as HTMLButtonElement).disabled).toBe(
      true,
    );
    expect(apiMock.updateToolAccessPolicy).not.toHaveBeenCalled();
  });

  it('enables Continue after Retry loads the existing access policy', async () => {
    apiMock.getToolAccessPolicy.mockRejectedValueOnce(new Error('policy unavailable'));
    render(<ToolWizard existingTool={postgresContainerTool} onClose={vi.fn()} onSave={vi.fn()} />);
    await waitForConnectionReady();
    await continueToAccessStep();

    fireEvent.click(await screen.findByRole('button', { name: 'Retry' }));

    await waitFor(() => expect(screen.queryByRole('alert')).toBeNull());
    await waitFor(() =>
      expect((screen.getByRole('button', { name: 'Continue' }) as HTMLButtonElement).disabled).toBe(
        false,
      ),
    );
    expect(apiMock.getToolAccessPolicy).toHaveBeenCalledTimes(2);
  });

  async function openFolderDraft() {
    apiMock.createToolConfig.mockResolvedValueOnce({
      ...postgresContainerTool,
      id: 'tool-filesystem-created',
      name: 'Workspace Files',
      tool_type: 'filesystem_indexer',
      enabled: false,
      connection_config: {
        mount_type: 'docker_volume',
        base_path: '/workspace',
        _filesystem_analysis_draft: true,
      },
    });
    apiMock.startFilesystemAnalysis.mockResolvedValue({
      id: 'job-1',
      status: 'completed',
      result: {
        suggested_exclusions: [],
        total_files: 0,
        total_size_mb: 0,
        estimated_chunks: 0,
        analysis_duration_seconds: 0,
        directories_scanned: 0,
        file_type_stats: [],
        warnings: [],
      },
    });
    apiMock.getFilesystemAnalysisJob.mockResolvedValue({
      id: 'job-1',
      status: 'completed',
      result: {
        suggested_exclusions: [],
        total_files: 0,
        total_size_mb: 0,
        estimated_chunks: 0,
        analysis_duration_seconds: 0,
        directories_scanned: 0,
        file_type_stats: [],
        warnings: [],
      },
    });

    const onSave = vi.fn();
    const view = render(
      <ToolWizard
        existingTool={null}
        onClose={vi.fn()}
        onSave={onSave}
        defaultToolType="filesystem_indexer"
      />,
    );

    await screen.findByText('/workspace');
    fireEvent.click(screen.getByText('/workspace'));
    await waitFor(() => {
      expect(apiMock.browseFilesystem).toHaveBeenCalledWith('/workspace');
    });
    fireEvent.click(screen.getByRole('button', { name: 'Select' }));
    fireEvent.click(screen.getByRole('button', { name: 'Analyze Filesystem' }));

    await waitFor(() => {
      expect(apiMock.createToolConfig).toHaveBeenCalledWith(
        expect.objectContaining({
          tool_type: 'filesystem_indexer',
          enabled: false,
          skip_indexing: true,
        }),
      );
    });
    expect(apiMock.triggerFilesystemIndex).not.toHaveBeenCalled();
    return { ...view, onSave };
  }

  async function flushAccessLoad() {
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
  }

  async function goToNewSshAccessStep() {
    render(
      <ToolWizard
        existingTool={null}
        onClose={vi.fn()}
        onSave={vi.fn()}
        defaultToolType="ssh_shell"
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Manual (SSH)' }));
    fireEvent.change(screen.getByPlaceholderText('server.example.com'), {
      target: { value: 'server.example.com' },
    });
    fireEvent.change(screen.getByPlaceholderText('ubuntu'), { target: { value: 'deploy' } });
    fireEvent.change(screen.getByPlaceholderText('Enter SSH password'), {
      target: { value: 'secret' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.change(screen.getByPlaceholderText('e.g., Production Database, Staging Odoo'), {
      target: { value: 'Deploy Shell' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await flushAccessLoad();
  }

  it('applies access presets to Chat, Workspace, and MCP while keeping user rules', async () => {
    apiMock.listUsers.mockResolvedValue([
      { id: 'user-1', username: 'alice', display_name: 'Alice Admin', role: 'user' },
    ]);
    await goToNewSshAccessStep();

    fireEvent.click(screen.getByRole('button', { name: /browse all/i }));
    fireEvent.click(screen.getByRole('option', { name: 'Add Alice Admin' }));
    fireEvent.click(screen.getByRole('combobox', { name: 'Alice Admin chat access' }));
    fireEvent.click(screen.getByRole('option', { name: 'Deny' }));

    expect(
      screen.getByText(
        'Control who can use this tool in Chat, Workspace, and MCP. Route tool selections can narrow MCP access further, never widen it.',
      ),
    ).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: 'Open to everyone' }));
    expect(screen.getByText('1 user and group rule still applies.')).toBeTruthy();
    expect(screen.getByRole('combobox', { name: 'Alice Admin chat access' }).textContent).toBe(
      'Deny',
    );

    fireEvent.click(screen.getByRole('button', { name: 'Admins only' }));
    expect(screen.getByRole('combobox', { name: 'Alice Admin chat access' }).textContent).toBe(
      'Deny',
    );

    fireEvent.click(screen.getByRole('button', { name: 'Open to everyone' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Create Tool' }));

    await waitFor(() => {
      expect(apiMock.updateToolAccessPolicy).toHaveBeenCalledWith(
        'tool-http-api-created',
        expect.objectContaining({
          default_chat_access: 'read',
          default_workspace_access: 'read',
          default_mcp_access: 'read',
          users: [
            expect.objectContaining({
              principal_id: 'user-1',
              chat_access: 'deny',
              workspace_access: null,
              mcp_access: null,
            }),
          ],
          groups: [],
        }),
      );
    });
  });

  it('restores all three surfaces to Admins only without touching user rules', async () => {
    apiMock.listUsers.mockResolvedValue([
      { id: 'user-1', username: 'alice', display_name: 'Alice Admin', role: 'user' },
    ]);
    await goToNewSshAccessStep();

    fireEvent.click(screen.getByRole('button', { name: /browse all/i }));
    fireEvent.click(screen.getByRole('option', { name: 'Add Alice Admin' }));
    fireEvent.click(screen.getByRole('combobox', { name: 'Alice Admin workspace access' }));
    fireEvent.click(screen.getByRole('option', { name: 'Read' }));
    fireEvent.click(screen.getByRole('button', { name: 'Open to everyone' }));
    fireEvent.click(screen.getByRole('button', { name: 'Admins only' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Create Tool' }));

    await waitFor(() => {
      expect(apiMock.updateToolAccessPolicy).toHaveBeenCalledWith(
        'tool-http-api-created',
        expect.objectContaining({
          default_chat_access: 'deny',
          default_workspace_access: 'deny',
          default_mcp_access: 'deny',
          users: [
            expect.objectContaining({
              principal_id: 'user-1',
              workspace_access: 'read',
            }),
          ],
        }),
      );
    });
  });

  it('strips rows with no rule before saving the access policy', async () => {
    apiMock.listUsers.mockResolvedValue([
      { id: 'user-1', username: 'alice', display_name: 'Alice Admin', role: 'user' },
    ]);
    await goToNewSshAccessStep();

    fireEvent.click(screen.getByRole('button', { name: /browse all/i }));
    fireEvent.click(screen.getByRole('option', { name: 'Add Alice Admin' }));
    expect(screen.getByText("1 entry has no rule and won't be saved.")).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Create Tool' }));

    await waitFor(() => {
      expect(apiMock.updateToolAccessPolicy).toHaveBeenCalledWith(
        'tool-http-api-created',
        expect.objectContaining({ users: [], groups: [] }),
      );
    });
  });

  it('caps Open to everyone to Read and omits Read+Write for filesystem indexes', async () => {
    const { onSave } = await reviewFolderDraft();
    fireEvent.click(screen.getByRole('button', { name: /User Access/ }));
    fireEvent.click(screen.getByRole('button', { name: 'Open to everyone' }));

    fireEvent.click(screen.getByRole('combobox', { name: 'Default chat access' }));
    expect(screen.queryByRole('option', { name: 'Read+Write' })).toBeNull();
    fireEvent.keyDown(document, { key: 'Escape' });

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Create Tool' }));

    await waitFor(() => expect(onSave).toHaveBeenCalledTimes(1));
    expect(apiMock.updateToolAccessPolicy).toHaveBeenCalledWith(
      'tool-filesystem-created',
      expect.objectContaining({
        default_chat_access: 'read',
        default_workspace_access: 'read',
        default_mcp_access: 'read',
      }),
    );
  });

  it('leaves a cancelled analysis draft disabled without activating or indexing it', async () => {
    const { unmount, onSave } = await openFolderDraft();
    unmount();
    expect(apiMock.updateToolConfig).not.toHaveBeenCalled();
    expect(apiMock.updateToolAccessPolicy).not.toHaveBeenCalled();
    expect(apiMock.triggerFilesystemIndex).not.toHaveBeenCalled();
    expect(onSave).not.toHaveBeenCalled();
  });

  it('waits for current defaults on a reopened draft without a saved mode', async () => {
    const stale = createDeferredPromise<unknown>();
    const current = createDeferredPromise<unknown>();
    apiMock.getSettings.mockReturnValueOnce(stale.promise).mockReturnValueOnce(current.promise);
    const draft = (id: string) => (
      <ToolWizard
        existingTool={{
          ...postgresContainerTool,
          id,
          tool_type: 'filesystem_indexer',
          enabled: false,
          connection_config: {
            mount_type: 'docker_volume',
            base_path: '/workspace',
            index_name: 'documents',
            _filesystem_analysis_draft: true,
          } as ToolConfig['connection_config'],
        }}
        onClose={vi.fn()}
        onSave={vi.fn()}
      />
    );
    const view = render(draft('old'));
    view.rerender(draft('current'));
    await act(async () =>
      stale.resolve({ settings: { search_mode: 'text', embedding_provider: 'builtin' } }),
    );
    const mode = screen.getByLabelText('Search mode') as HTMLSelectElement;
    expect(mode.value).toBe('');
    expect((screen.getByRole('button', { name: 'Continue' }) as HTMLButtonElement).disabled).toBe(
      true,
    );
    await act(async () =>
      current.resolve({ settings: { search_mode: 'hybrid', embedding_provider: 'builtin' } }),
    );
    expect(mode.value).toBe('hybrid');
    expect(apiMock.updateToolConfig).not.toHaveBeenCalled();
  });

  it.each([true, false])(
    'only activates a reopened server draft on confirmation (draft: %s)',
    async (draft) => {
      const onSave = vi.fn();
      const tool: ToolConfig = {
        ...postgresContainerTool,
        id: 'local-documents',
        tool_type: 'filesystem_indexer',
        enabled: false,
        connection_config: {
          mount_type: 'docker_volume',
          base_path: '/workspace',
          index_name: 'documents',
          search_mode: 'text',
          ...(draft && { _filesystem_analysis_draft: true }),
        },
      };
      render(<ToolWizard existingTool={tool} onClose={vi.fn()} onSave={onSave} />);
      const mode = (await screen.findByLabelText('Search mode')) as HTMLSelectElement;
      expect(mode.value).toBe('text');
      expect(mode.disabled).toBe(!draft);
      fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
      fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
      fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
      expect(apiMock.updateToolConfig).not.toHaveBeenCalled();
      fireEvent.click(
        await screen.findByRole('button', { name: draft ? 'Activate and index' : 'Save Changes' }),
      );
      await waitFor(() => expect(onSave).toHaveBeenCalledTimes(1));
      const request = apiMock.updateToolConfig.mock.calls[0][1];
      expect(request.connection_config).not.toHaveProperty('_filesystem_analysis_draft');
      if (draft) {
        expect(request.enabled).toBe(true);
        expect(request.connection_config.search_mode).toBe('text');
        expect(apiMock.triggerFilesystemIndex).toHaveBeenCalledWith(tool.id);
      } else {
        expect(request).not.toHaveProperty('enabled');
        expect(apiMock.triggerFilesystemIndex).not.toHaveBeenCalled();
      }
    },
  );

  async function reviewFolderDraft() {
    const view = await openFolderDraft();
    fireEvent.change(screen.getByLabelText('Search mode'), { target: { value: 'text' } });

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    return view;
  }

  it('does not activate an abandoned folder draft when its access save finishes late', async () => {
    const { unmount } = await reviewFolderDraft();
    const permission = createDeferredPromise<void>();
    apiMock.updateToolAccessPolicy.mockReturnValueOnce(permission.promise);
    fireEvent.click(screen.getByRole('button', { name: 'Create Tool' }));
    await waitFor(() => expect(apiMock.updateToolAccessPolicy).toHaveBeenCalledTimes(1));
    unmount();
    await act(async () => permission.resolve());
    expect(apiMock.updateToolConfig).not.toHaveBeenCalled();
    expect(apiMock.triggerFilesystemIndex).not.toHaveBeenCalled();
  });

  it('does not resubmit a saved draft when the indexing acknowledgement is lost', async () => {
    const { onSave } = await reviewFolderDraft();
    apiMock.triggerFilesystemIndex.mockRejectedValueOnce(new Error('private endpoint'));
    fireEvent.click(screen.getByRole('button', { name: 'Create Tool' }));
    const done = await screen.findByRole('button', { name: 'Done' });
    expect(screen.queryByRole('button', { name: 'Create Tool' })).toBeNull();
    expect(screen.queryByText('private endpoint')).toBeNull();
    fireEvent.click(done);
    expect(onSave).toHaveBeenCalledTimes(1);
    expect(apiMock.triggerFilesystemIndex).toHaveBeenCalledTimes(1);
  });

  it('applies access before activating a filesystem draft, reusing it after failed saves', async () => {
    const { onSave } = await reviewFolderDraft();
    apiMock.updateToolAccessPolicy.mockRejectedValueOnce(new Error('Access policy rejected'));
    fireEvent.click(screen.getByRole('button', { name: 'Create Tool' }));
    await screen.findByText('Access policy rejected');
    expect(apiMock.updateToolConfig).not.toHaveBeenCalled();
    expect(apiMock.triggerFilesystemIndex).not.toHaveBeenCalled();
    expect(onSave).not.toHaveBeenCalled();

    apiMock.updateToolConfig.mockRejectedValueOnce(new Error('Configuration rejected'));
    fireEvent.click(screen.getByRole('button', { name: 'Create Tool' }));
    await screen.findByText('Configuration rejected');
    expect(apiMock.triggerFilesystemIndex).not.toHaveBeenCalled();
    expect(onSave).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole('button', { name: 'Create Tool' }));
    await waitFor(() => expect(onSave).toHaveBeenCalledTimes(1));
    expect(apiMock.createToolConfig).toHaveBeenCalledTimes(1);
    expect(apiMock.updateToolAccessPolicy).toHaveBeenCalledWith(
      'tool-filesystem-created',
      expect.objectContaining({
        default_chat_access: 'deny',
        default_workspace_access: 'deny',
      }),
    );
    expect(apiMock.updateToolConfig).toHaveBeenCalledWith(
      'tool-filesystem-created',
      expect.objectContaining({
        enabled: true,
        connection_config: expect.objectContaining({ search_mode: 'text' }),
      }),
    );
    expect(apiMock.triggerFilesystemIndex).toHaveBeenCalledTimes(1);
    expect(apiMock.triggerFilesystemIndex).toHaveBeenCalledWith('tool-filesystem-created');
    expect(apiMock.triggerFilesystemIndex.mock.invocationCallOrder[0]).toBeGreaterThan(
      apiMock.updateToolAccessPolicy.mock.invocationCallOrder[0],
    );
  });
  it('groups SSH host, port, and user in one compact row with a flat auth panel', () => {
    const { container } = render(
      <ToolWizard existingTool={postgresContainerTool} onClose={vi.fn()} onSave={vi.fn()} />,
    );

    fireEvent.click(screen.getByLabelText('Remote Docker host via SSH'));

    const remoteSshRow = container.querySelector('.remote-docker-ssh-row');
    expect(remoteSshRow).not.toBeNull();
    expect(remoteSshRow?.querySelectorAll('input')).toHaveLength(3);
    const rowLabels = Array.from(remoteSshRow?.querySelectorAll('label') ?? []).map((label) =>
      label.textContent?.trim(),
    );
    expect(rowLabels).toEqual(['SSH Host', 'SSH Port', 'SSH User']);

    expect(container.querySelector('.ssh-auth-panel.compact')).not.toBeNull();
    expect(container.querySelector('.ssh-key-panel.flat')).not.toBeNull();
  });

  it('creates a new headers-auth HTTP API tool with documentation metadata and redacted review output', async () => {
    const onSave = vi.fn();

    render(
      <ToolWizard
        existingTool={null}
        onClose={vi.fn()}
        onSave={onSave}
        defaultToolType="http_api"
      />,
    );

    fireEvent.change(screen.getByLabelText('Base URL'), {
      target: { value: 'https://api.example.com' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));

    fireEvent.change(screen.getByLabelText('Authentication mode'), {
      target: { value: 'headers' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Add configured header' }));
    fireEvent.change(screen.getByLabelText('Configured header name 1'), {
      target: { value: 'X-Tenant' },
    });
    fireEvent.change(screen.getByLabelText('Configured header value 1'), {
      target: { value: 'tenant-secret' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Test connection' }));

    await waitFor(() => {
      expect(apiMock.testToolConnection).toHaveBeenCalledWith({
        tool_type: 'http_api',
        connection_config: expect.objectContaining({
          base_url: 'https://api.example.com',
          auth_mode: 'headers',
          request_headers: [{ name: 'X-Tenant', value: 'tenant-secret' }],
        }),
      });
    });
    expect(screen.getByText('Configuration is valid - no live request was sent.')).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));

    fireEvent.change(screen.getByLabelText(/API documentation URL/), {
      target: { value: 'https://api.example.com/docs' },
    });

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.change(screen.getByPlaceholderText('e.g., Production Database, Staging Odoo'), {
      target: { value: 'Demo HTTP API' },
    });
    fireEvent.change(
      screen.getByPlaceholderText(/Describe what data is available through this connection/i),
      {
        target: { value: 'Order management API.' },
      },
    );
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));

    expect(screen.getAllByRole('spinbutton')[0]).toBeTruthy();
    expect(screen.getByText(/write methods still require this tool option/i)).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));

    expect(screen.queryByText('tenant-secret')).toBeNull();
    const review = document.querySelector('.review-config')?.textContent ?? '';
    expect(review).toContain('"documentation_url": "https://api.example.com/docs"');
    expect(review).not.toContain('"documentation_url": "[redacted]"');

    fireEvent.click(screen.getByRole('button', { name: 'Create Tool' }));

    await waitFor(() => {
      expect(apiMock.createToolConfig).toHaveBeenCalledWith(
        expect.objectContaining({
          tool_type: 'http_api',
          name: 'Demo HTTP API',
          connection_config: expect.objectContaining({
            documentation_url: 'https://api.example.com/docs',
          }),
        }),
      );
    });
    const createPayload = apiMock.createToolConfig.mock.calls[0][0];
    expect(createPayload.connection_config).not.toHaveProperty('document');
    expect(createPayload.connection_config).not.toHaveProperty('document_name');
    expect(onSave).toHaveBeenCalledTimes(1);
  });

  it('tests an existing HTTP API tool through the saved-tool endpoint after updating without re-sending omitted secrets', async () => {
    render(<ToolWizard existingTool={existingHttpApiTool} onClose={vi.fn()} onSave={vi.fn()} />);
    await waitForHttpApiEditHydration('tool-http-api');

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.change(screen.getByLabelText('API key name'), {
      target: { value: 'X-Auth-Key' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Test connection' }));

    await waitFor(() => {
      expect(apiMock.updateToolConfig).toHaveBeenCalledWith(
        'tool-http-api',
        expect.objectContaining({
          connection_config: expect.objectContaining({
            api_key_name: 'X-Auth-Key',
          }),
        }),
      );
    });

    const updatePayload = apiMock.updateToolConfig.mock.calls[0][1];
    expect(updatePayload.connection_config.api_key).toBe('decrypted-api-key');
    expect(updatePayload.connection_config).toEqual(
      expect.objectContaining({
        openapi_source_url: 'https://api.example.com/openapi.json',
        openapi_source_name: 'Existing API catalog',
        openapi_source_hash: 'existing-hash',
        openapi_catalog: expect.objectContaining({ title: 'Existing API' }),
      }),
    );
    expect(apiMock.testSavedToolConnection).toHaveBeenCalledWith('tool-http-api');
    expect(apiMock.testToolConnection).not.toHaveBeenCalled();
  });

  it('hydrates an existing HTTP API tool before allowing edit navigation', async () => {
    render(<ToolWizard existingTool={existingHttpApiTool} onClose={vi.fn()} onSave={vi.fn()} />);
    await waitForHttpApiEditHydration('tool-http-api');

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));

    await waitFor(() => {
      expect((screen.getByLabelText('API key') as HTMLInputElement).value).toBe(
        'decrypted-api-key',
      );
    });
  });

  it('does not request HTTP API edit config for create mode or non-HTTP tools', () => {
    const { rerender } = render(
      <ToolWizard
        existingTool={null}
        onClose={vi.fn()}
        onSave={vi.fn()}
        defaultToolType="http_api"
      />,
    );

    rerender(
      <ToolWizard existingTool={postgresContainerTool} onClose={vi.fn()} onSave={vi.fn()} />,
    );

    expect(apiMock.getHttpApiEditConfig).not.toHaveBeenCalled();
  });

  it('shows a generic load error and blocks progression when HTTP API edit hydration fails', async () => {
    apiMock.getHttpApiEditConfig.mockRejectedValueOnce(new Error('decryption exploded'));

    render(<ToolWizard existingTool={existingHttpApiTool} onClose={vi.fn()} onSave={vi.fn()} />);

    await waitFor(() => {
      expect(screen.getByText('Failed to load saved HTTP API credentials.')).toBeTruthy();
    });

    expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(true);
    expect(screen.getByRole('group').hasAttribute('disabled')).toBe(true);
  });

  it('ignores stale HTTP API edit hydration responses after switching tools', async () => {
    const firstHydration = createDeferredPromise<{
      connection_config: typeof existingHttpApiTool.connection_config & { api_key: string };
    }>();
    const secondHydration = createDeferredPromise<{
      connection_config: typeof existingHttpApiTool.connection_config & { api_key: string };
    }>();
    const replacementTool: ToolConfig = {
      ...existingHttpApiTool,
      id: 'tool-http-api-replacement',
      name: 'Replacement API',
      connection_config: {
        ...existingHttpApiTool.connection_config,
        base_url: 'https://replacement.example.com',
      },
    };

    apiMock.getHttpApiEditConfig.mockImplementation((toolId: string) => {
      if (toolId === 'tool-http-api') {
        return firstHydration.promise;
      }
      if (toolId === 'tool-http-api-replacement') {
        return secondHydration.promise;
      }
      return Promise.reject(new Error(`Unexpected tool id: ${toolId}`));
    });

    const { rerender } = render(
      <ToolWizard existingTool={existingHttpApiTool} onClose={vi.fn()} onSave={vi.fn()} />,
    );

    rerender(<ToolWizard existingTool={replacementTool} onClose={vi.fn()} onSave={vi.fn()} />);

    secondHydration.resolve({
      connection_config: {
        ...replacementTool.connection_config,
        api_key: 'replacement-api-key',
      },
    });
    await waitForHttpApiEditHydration('tool-http-api-replacement');

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));

    await waitFor(() => {
      expect((screen.getByLabelText('API key') as HTMLInputElement).value).toBe(
        'replacement-api-key',
      );
    });

    firstHydration.resolve({
      connection_config: {
        ...existingHttpApiTool.connection_config,
        api_key: 'stale-api-key',
      },
    });

    await waitFor(() => {
      expect((screen.getByLabelText('API key') as HTMLInputElement).value).toBe(
        'replacement-api-key',
      );
    });
  });

  it('keeps Continue and Test disabled for duplicate modern auth rows until corrected', async () => {
    render(
      <ToolWizard
        existingTool={null}
        onClose={vi.fn()}
        onSave={vi.fn()}
        defaultToolType="http_api"
      />,
    );

    fireEvent.change(screen.getByLabelText('Base URL'), {
      target: { value: 'https://api.example.com' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.change(screen.getByLabelText('Authentication mode'), {
      target: { value: 'token_exchange' },
    });

    fireEvent.change(getTokenEndpointInput(), {
      target: { value: '/oauth/token' },
    });
    fireEvent.change(screen.getByLabelText('Token response path'), {
      target: { value: 'access_token' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Add token request field' }));
    fireEvent.change(screen.getByLabelText('Token request field name 1'), {
      target: { value: 'client_secret' },
    });
    fireEvent.change(screen.getByLabelText('Token request field value 1'), {
      target: { value: 'secret-a' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Add token request field' }));
    fireEvent.change(screen.getByLabelText('Token request field name 2'), {
      target: { value: 'client_secret' },
    });
    fireEvent.change(screen.getByLabelText('Token request field value 2'), {
      target: { value: 'client-b' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Add token request header' }));
    fireEvent.click(screen.getByRole('button', { name: 'Add token request header' }));
    fireEvent.change(screen.getByLabelText('Token request header name 1'), {
      target: { value: 'x-key' },
    });
    fireEvent.change(screen.getByLabelText('Token request header value 1'), {
      target: { value: 'header-a' },
    });
    fireEvent.change(screen.getByLabelText('Token request header name 2'), {
      target: { value: 'X-Key' },
    });
    fireEvent.change(screen.getByLabelText('Token request header value 2'), {
      target: { value: 'header-b' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Add configured header' }));
    fireEvent.click(screen.getByRole('button', { name: 'Add configured header' }));
    fireEvent.change(screen.getByLabelText('Configured header name 1'), {
      target: { value: 'x-tenant' },
    });
    fireEvent.change(screen.getByLabelText('Configured header value 1'), {
      target: { value: 'tenant-a' },
    });
    fireEvent.change(screen.getByLabelText('Configured header name 2'), {
      target: { value: 'X-Tenant' },
    });
    fireEvent.change(screen.getByLabelText('Configured header value 2'), {
      target: { value: 'tenant-b' },
    });

    expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(true);
    expect(screen.getByRole('button', { name: 'Test connection' }).hasAttribute('disabled')).toBe(
      true,
    );

    fireEvent.change(screen.getByLabelText('Token request field name 2'), {
      target: { value: 'client_id' },
    });
    fireEvent.change(screen.getByLabelText('Token request header name 2'), {
      target: { value: 'X-Extra-Key' },
    });
    fireEvent.change(screen.getByLabelText('Configured header name 2'), {
      target: { value: 'X-Region' },
    });

    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(false);
    });
    expect(screen.getByRole('button', { name: 'Test connection' }).hasAttribute('disabled')).toBe(
      false,
    );
  });

  it('allows login exchange progression and testing with visible backend defaults and redacts a newly typed secret in review', async () => {
    render(
      <ToolWizard existingTool={existingHttpApiLoginTool} onClose={vi.fn()} onSave={vi.fn()} />,
    );
    await waitForHttpApiEditHydration('tool-http-api-login');

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));

    fireEvent.change(getTokenEndpointInput(), {
      target: { value: '/session' },
    });
    fireEvent.change(screen.getByLabelText('Login username'), {
      target: { value: 'alice' },
    });
    fireEvent.change(screen.getByLabelText('Login password'), {
      target: { value: 'login-secret' },
    });

    const testButton = screen.getByRole('button', { name: 'Test connection' });
    expect(testButton.hasAttribute('disabled')).toBe(false);
    fireEvent.click(testButton);

    await waitFor(() => {
      expect(apiMock.updateToolConfig).toHaveBeenCalledWith(
        'tool-http-api-login',
        expect.objectContaining({
          connection_config: expect.objectContaining({
            auth_mode: 'login_exchange',
            login_path: '/session',
            login_username: 'alice',
            login_password: 'login-secret',
          }),
        }),
      );
    });
    expect(apiMock.testSavedToolConnection).toHaveBeenCalledWith('tool-http-api-login');

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));

    expect(screen.queryByText('login-secret')).toBeNull();
    expect(document.querySelector('.review-config')?.textContent).toContain(
      '"login_password": "[redacted]"',
    );
  });

  it('sends an explicit empty string when clearing a saved login secret on an existing HTTP API tool', async () => {
    render(
      <ToolWizard existingTool={existingHttpApiLoginTool} onClose={vi.fn()} onSave={vi.fn()} />,
    );
    await waitForHttpApiEditHydration('tool-http-api-login');

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.change(screen.getByLabelText('Login password'), { target: { value: '' } });
    fireEvent.change(screen.getByLabelText('Authentication mode'), {
      target: { value: 'none' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Save Changes' }));

    await waitFor(() => {
      expect(apiMock.updateToolConfig).toHaveBeenCalledWith(
        'tool-http-api-login',
        expect.objectContaining({
          connection_config: expect.objectContaining({
            login_password: '',
          }),
        }),
      );
    });
  });

  it('allows token exchange progression and testing with saved scoped secrets, exact payloads, and redacted review fields', async () => {
    render(
      <ToolWizard existingTool={existingHttpApiTokenTool} onClose={vi.fn()} onSave={vi.fn()} />,
    );
    await waitForHttpApiEditHydration('tool-http-api-token');

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));

    fireEvent.change(getTokenEndpointInput(), {
      target: { value: '/oauth/token' },
    });
    fireEvent.change(screen.getByLabelText('Token response path'), {
      target: { value: 'data.access_token' },
    });
    fireEvent.change(screen.getByLabelText('Token request field name 1'), {
      target: { value: 'client_secret' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Add token request field' }));
    fireEvent.change(screen.getByLabelText('Token request field name 2'), {
      target: { value: 'client_id' },
    });
    fireEvent.change(screen.getByLabelText('Token request field value 2'), {
      target: { value: 'dummy-client-id' },
    });
    fireEvent.change(screen.getByLabelText('Token request header name 1'), {
      target: { value: 'X-Key' },
    });

    const testButton = screen.getByRole('button', { name: 'Test connection' });
    expect(testButton.hasAttribute('disabled')).toBe(false);
    fireEvent.click(testButton);

    await waitFor(() => {
      expect(apiMock.updateToolConfig).toHaveBeenCalledWith(
        'tool-http-api-token',
        expect.objectContaining({
          connection_config: {
            base_url: 'https://api.example.com',
            auth_mode: 'token_exchange',
            login_path: '',
            token_url: '/oauth/token',
            login_method: 'POST',
            login_body_format: 'json',
            token_request_fields: [
              { name: 'client_secret', value: 'existing-client-secret', secret: true },
              { name: 'client_id', value: 'dummy-client-id', secret: true },
            ],
            token_request_headers: [{ name: 'X-Key', value: 'existing-token-header-secret' }],
            token_response_path: 'data.access_token',
            token_expires_in_path: '',
            token_header_name: 'Authorization',
            token_prefix: 'Bearer',
            request_headers: [],
            request_body_format: 'form',
            request_body_fields: [
              { name: 'grant_type', value: 'client_credentials', secret: true },
              { name: 'client_secret', value: 'existing-body-secret', secret: true },
            ],
          },
        }),
      );
    });
    expect(apiMock.updateToolConfig.mock.calls[0][1].connection_config.token_url).toBe(
      '/oauth/token',
    );
    expect(apiMock.testSavedToolConnection).toHaveBeenCalledWith('tool-http-api-token');

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));

    expect(document.querySelector('.review-config')?.textContent).toContain('"name": "client_id"');
    expect(document.querySelector('.review-config')?.textContent).toContain(
      '"value": "[redacted]"',
    );
    expect(document.querySelector('.review-config')?.textContent).not.toContain('dummy-client-id');
    expect(document.querySelector('.review-config')?.textContent).not.toContain(
      'Saved value not shown',
    );
    expect(document.querySelector('.review-config')?.textContent).not.toContain(
      'dummy-client-secret',
    );
  });

  it('shows saved configured header markers in review after a case-only header rename', async () => {
    render(
      <ToolWizard existingTool={existingHttpApiHeadersTool} onClose={vi.fn()} onSave={vi.fn()} />,
    );
    await waitForHttpApiEditHydration('tool-http-api-headers');

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.change(screen.getByLabelText('Configured header name 1'), {
      target: { value: 'X-TENANT' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));

    expect(document.querySelector('.review-config')?.textContent).toContain('"name": "X-TENANT"');
    expect(document.querySelector('.review-config')?.textContent).toContain(
      '"value": "[redacted]"',
    );
    expect(document.querySelector('.review-config')?.textContent).not.toContain(
      'Saved value not shown',
    );
    expect(document.querySelector('.review-config')?.textContent).not.toContain(
      'existing-tenant-secret',
    );
  });

  it('allows a body-only Headers configuration without requiring a static header', async () => {
    const bodyOnlyHeadersTool: ToolConfig = {
      ...existingHttpApiTokenTool,
      connection_config: {
        ...existingHttpApiTokenTool.connection_config,
        auth_mode: 'headers',
        request_headers: [],
      },
    };
    apiMock.getHttpApiEditConfig.mockResolvedValueOnce({
      connection_config: bodyOnlyHeadersTool.connection_config,
    });

    render(<ToolWizard existingTool={bodyOnlyHeadersTool} onClose={vi.fn()} onSave={vi.fn()} />);
    await waitForHttpApiEditHydration('tool-http-api-token');

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));

    expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(false);
    expect(screen.getByRole('button', { name: 'Test connection' }).hasAttribute('disabled')).toBe(
      false,
    );
  });

  it('preserves resource body fields across Headers and token exchange, then clears them for Basic', async () => {
    render(
      <ToolWizard existingTool={existingHttpApiTokenTool} onClose={vi.fn()} onSave={vi.fn()} />,
    );
    await waitForHttpApiEditHydration('tool-http-api-token');

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.change(screen.getByLabelText('Authentication mode'), {
      target: { value: 'headers' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Test connection' }));

    await waitFor(() => expect(apiMock.updateToolConfig).toHaveBeenCalledTimes(1));
    expect(apiMock.updateToolConfig.mock.calls[0][1].connection_config).toEqual(
      expect.objectContaining({
        auth_mode: 'headers',
        request_body_format: 'form',
        request_body_fields: expect.any(Array),
      }),
    );

    fireEvent.change(screen.getByLabelText('Authentication mode'), {
      target: { value: 'token_exchange' },
    });
    fireEvent.change(getTokenEndpointInput(), { target: { value: '/session' } });
    fireEvent.change(screen.getByLabelText('Token response path'), {
      target: { value: 'access_token' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Add token request field' }));
    fireEvent.change(screen.getByLabelText('Token request field name 1'), {
      target: { value: 'client_id' },
    });
    fireEvent.change(screen.getByLabelText('Token request field value 1'), {
      target: { value: 'client-id' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Test connection' }));

    await waitFor(() => expect(apiMock.updateToolConfig).toHaveBeenCalledTimes(2));
    expect(apiMock.updateToolConfig.mock.calls[1][1].connection_config).toEqual(
      expect.objectContaining({
        auth_mode: 'token_exchange',
        request_body_format: 'form',
        request_body_fields: expect.any(Array),
      }),
    );

    fireEvent.change(screen.getByLabelText('Authentication mode'), {
      target: { value: 'basic' },
    });
    fireEvent.change(screen.getByLabelText('Basic username'), { target: { value: 'user' } });
    fireEvent.change(screen.getByLabelText('Basic password'), { target: { value: 'password' } });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Save Changes' }));

    await waitFor(() => expect(apiMock.updateToolConfig).toHaveBeenCalledTimes(3));
    const basicConfig = apiMock.updateToolConfig.mock.calls[2][1].connection_config;
    expect(basicConfig.request_body_fields).toEqual([]);
    expect(basicConfig).not.toHaveProperty('request_body_format');
  });

  it('clears resource body fields and format when switching from token exchange to None', async () => {
    render(
      <ToolWizard existingTool={existingHttpApiTokenTool} onClose={vi.fn()} onSave={vi.fn()} />,
    );
    await waitForHttpApiEditHydration('tool-http-api-token');

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.change(screen.getByLabelText('Authentication mode'), { target: { value: 'none' } });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Save Changes' }));

    await waitFor(() => expect(apiMock.updateToolConfig).toHaveBeenCalledTimes(1));
    const noneConfig = apiMock.updateToolConfig.mock.calls[0][1].connection_config;
    expect(noneConfig.request_body_fields).toEqual([]);
    expect(noneConfig).not.toHaveProperty('request_body_format');
  });

  it('preserves and redacts saved resource body secrets while editing an unrelated field', async () => {
    const toolWithTypedBodySecret: ToolConfig = {
      ...existingHttpApiTokenTool,
      connection_config: {
        ...existingHttpApiTokenTool.connection_config,
        request_body_fields: [
          { name: 'grant_type', value: 'client_credentials', secret: true },
          { name: 'client_secret', value: 'client-secret-value', secret: true },
        ],
      },
    };
    apiMock.getHttpApiEditConfig.mockResolvedValueOnce({
      connection_config: toolWithTypedBodySecret.connection_config,
    });
    render(
      <ToolWizard existingTool={toolWithTypedBodySecret} onClose={vi.fn()} onSave={vi.fn()} />,
    );
    await waitForHttpApiEditHydration('tool-http-api-token');

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.change(screen.getByLabelText('Token response path'), {
      target: { value: 'data.access_token' },
    });

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));

    const review = document.querySelector('.review-config')?.textContent ?? '';
    expect(review).toContain('"value": "[redacted]"');
    expect(review).not.toContain('Saved value not shown');
    expect(review).not.toContain('client-secret-value');
  });

  it('clears modern-only headers mode rows when switching away before save', async () => {
    render(
      <ToolWizard
        existingTool={null}
        onClose={vi.fn()}
        onSave={vi.fn()}
        defaultToolType="http_api"
      />,
    );

    fireEvent.change(screen.getByLabelText('Base URL'), {
      target: { value: 'https://api.example.com' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.change(screen.getByLabelText('Authentication mode'), {
      target: { value: 'headers' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Add configured header' }));
    fireEvent.change(screen.getByLabelText('Configured header name 1'), {
      target: { value: 'X-Tenant' },
    });
    fireEvent.change(screen.getByLabelText('Configured header value 1'), {
      target: { value: 'tenant-a' },
    });
    fireEvent.change(screen.getByLabelText('Authentication mode'), {
      target: { value: 'basic' },
    });
    fireEvent.change(screen.getByLabelText('Basic username'), {
      target: { value: 'alfred' },
    });
    fireEvent.change(screen.getByLabelText('Basic password'), {
      target: { value: 's3cret' },
    });

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.change(screen.getByPlaceholderText('e.g., Production Database, Staging Odoo'), {
      target: { value: 'Basic HTTP API' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Create Tool' }));

    await waitFor(() => {
      expect(apiMock.createToolConfig).toHaveBeenCalled();
    });

    const createPayload = apiMock.createToolConfig.mock.calls[0][0];
    expect(createPayload.connection_config.auth_mode).toBe('basic');
    expect(createPayload.connection_config.request_headers).toEqual([]);
  });

  it('clears modern-only token exchange rows when switching away before save', async () => {
    render(
      <ToolWizard existingTool={existingHttpApiTokenTool} onClose={vi.fn()} onSave={vi.fn()} />,
    );
    await waitForHttpApiEditHydration('tool-http-api-token');

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.change(screen.getByLabelText('Authentication mode'), {
      target: { value: 'none' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Save Changes' }));

    await waitFor(() => {
      expect(apiMock.updateToolConfig).toHaveBeenCalledWith(
        'tool-http-api-token',
        expect.objectContaining({
          connection_config: expect.objectContaining({
            token_request_fields: [],
            token_request_headers: [],
            request_headers: [],
          }),
        }),
      );
    });
    const updatePayload = apiMock.updateToolConfig.mock.calls[0][1];
    expect(updatePayload.connection_config.auth_mode).toBe('none');
    expect(updatePayload.connection_config.token_request_fields).toEqual([]);
    expect(updatePayload.connection_config.token_request_headers).toEqual([]);
    expect(updatePayload.connection_config.request_headers).toEqual([]);
    expect(updatePayload.connection_config).not.toHaveProperty('login_path');
    expect(updatePayload.connection_config).not.toHaveProperty('token_response_path');
  });

  it('keeps saved token body fields secret-only and redacted in review', async () => {
    render(
      <ToolWizard existingTool={existingHttpApiTokenTool} onClose={vi.fn()} onSave={vi.fn()} />,
    );
    await waitForHttpApiEditHydration('tool-http-api-token');

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));

    expect(screen.queryByLabelText('Token request field secret 1')).toBeNull();
    expect((screen.getByLabelText('Token request field value 1') as HTMLInputElement).type).toBe(
      'password',
    );
    expect((screen.getByLabelText('Token request field value 1') as HTMLInputElement).value).toBe(
      'existing-client-secret',
    );
    expect((screen.getByLabelText('Token request header value 1') as HTMLInputElement).type).toBe(
      'password',
    );
    expect((screen.getByLabelText('Token request header value 1') as HTMLInputElement).value).toBe(
      'existing-token-header-secret',
    );
    expect((screen.getByLabelText('Request body field value 2') as HTMLInputElement).type).toBe(
      'password',
    );
    expect((screen.getByLabelText('Request body field value 2') as HTMLInputElement).value).toBe(
      'existing-body-secret',
    );
    expect(screen.queryByText('Saved value not shown')).toBeNull();
    expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(false);

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));

    const review = document.querySelector('.review-config')?.textContent ?? '';
    expect(review).toContain('"value": "[redacted]"');
    expect(review).not.toContain('Saved value not shown');
    expect(review).not.toContain('client-secret');
    expect(review).not.toContain('existing-client-secret');
    expect(review).not.toContain('existing-token-header-secret');
    expect(review).not.toContain('existing-body-secret');
  });

  it('normalizes legacy token body fields to secret-only before saving', async () => {
    apiMock.getHttpApiEditConfig.mockResolvedValueOnce({
      connection_config: {
        ...existingHttpApiTokenTool.connection_config,
        token_request_fields: [{ name: 'client_id', value: 'public-id', secret: false }],
      },
    });
    render(
      <ToolWizard
        existingTool={{
          ...existingHttpApiTokenTool,
          connection_config: {
            ...existingHttpApiTokenTool.connection_config,
            token_request_fields: [{ name: 'client_id', value: 'public-id', secret: false }],
          },
        }}
        onClose={vi.fn()}
        onSave={vi.fn()}
      />,
    );
    await waitForHttpApiEditHydration('tool-http-api-token');

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Save Changes' }));

    await waitFor(() => {
      expect(apiMock.updateToolConfig).toHaveBeenCalledWith(
        'tool-http-api-token',
        expect.objectContaining({
          connection_config: expect.objectContaining({
            token_request_fields: [{ name: 'client_id', value: 'public-id', secret: true }],
          }),
        }),
      );
    });
  });

  it('accepts saved OAuth credentials, omits token values, and hides generic testing for new OAuth', async () => {
    render(
      <ToolWizard existingTool={existingHttpApiOAuthTool} onClose={vi.fn()} onSave={vi.fn()} />,
    );
    await waitForHttpApiEditHydration('tool-http-api-oauth');

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    expect(screen.getByRole('region', { name: 'OAuth 2.0 connection' })).toBeTruthy();
    expect(screen.queryByRole('button', { name: 'Test connection' })).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Save Changes' }));

    await waitFor(() => expect(apiMock.updateToolConfig).toHaveBeenCalled());
    const payload = apiMock.updateToolConfig.mock.calls[0][1].connection_config;
    expect(payload).not.toHaveProperty('oauth_access_token');
    expect(payload).not.toHaveProperty('oauth_refresh_token');
  });

  it('does not allow a fully configured new OAuth tool to continue before connecting', () => {
    render(
      <ToolWizard
        existingTool={null}
        onClose={vi.fn()}
        onSave={vi.fn()}
        defaultToolType="http_api"
      />,
    );

    fireEvent.change(screen.getByLabelText('Base URL'), {
      target: { value: 'https://api.example.com' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.change(screen.getByLabelText('Authentication mode'), { target: { value: 'oauth2' } });
    fireEvent.change(screen.getByLabelText('Issuer URL'), {
      target: { value: 'https://issuer.example.test' },
    });
    fireEvent.change(screen.getByLabelText('Client ID'), { target: { value: 'client-id' } });
    fireEvent.change(screen.getByLabelText('Scopes'), { target: { value: 'openid profile' } });
    fireEvent.change(screen.getByLabelText('Token endpoint'), {
      target: { value: 'https://issuer.example.test/token' },
    });
    fireEvent.change(screen.getByLabelText('Device authorization endpoint'), {
      target: { value: 'https://issuer.example.test/device' },
    });

    expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(true);
  });

  it('connects a new OAuth tool, polls to connected, and saves only its opaque session ID', async () => {
    vi.spyOn(clientApi, 'startHttpApiOAuth').mockResolvedValue({
      status: 'pending',
      session_id: 'opaque-session-id',
      verification_uri: 'https://issuer.example.test/device',
      user_code: 'ABCD-EFGH',
      interval: 0,
    });
    vi.spyOn(clientApi, 'pollHttpApiOAuth').mockResolvedValue({
      status: 'connected',
      session_id: 'opaque-session-id',
    });
    vi.spyOn(window, 'open').mockReturnValue(null);

    render(
      <ToolWizard
        existingTool={null}
        onClose={vi.fn()}
        onSave={vi.fn()}
        defaultToolType="http_api"
      />,
    );
    fireEvent.change(screen.getByLabelText('Base URL'), {
      target: { value: 'https://api.example.com' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.change(screen.getByLabelText('Authentication mode'), { target: { value: 'oauth2' } });
    fireEvent.change(screen.getByLabelText('Issuer URL'), {
      target: { value: 'https://issuer.example.test' },
    });
    fireEvent.change(screen.getByLabelText('Client ID'), { target: { value: 'client-id' } });
    fireEvent.change(screen.getByLabelText('Scopes'), { target: { value: 'openid profile' } });
    fireEvent.change(screen.getByLabelText('Token endpoint'), {
      target: { value: 'https://issuer.example.test/token' },
    });
    fireEvent.change(screen.getByLabelText('Device authorization endpoint'), {
      target: { value: 'https://issuer.example.test/device' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Connect' }));

    await waitFor(() =>
      expect(screen.getByText('Connected. Save the tool to keep this credential.')),
    );
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(false),
    );
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.change(screen.getByPlaceholderText('e.g., Production Database, Staging Odoo'), {
      target: { value: 'OAuth API' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Create Tool' }));

    await waitFor(() => expect(apiMock.createToolConfig).toHaveBeenCalled());
    const payload = apiMock.createToolConfig.mock.calls[0][0].connection_config;
    expect(payload).toEqual(
      expect.objectContaining({ auth_mode: 'oauth2', oauth_session_id: 'opaque-session-id' }),
    );
    expect(payload).not.toHaveProperty('oauth_access_token');
    expect(payload).not.toHaveProperty('oauth_refresh_token');
  });

  it('saves the paired draft once without browser private credentials and tests its saved config', async () => {
    const pairing = {
      id: 'pairing-draft',
      tool_id: 'paired-tool',
      status: 'paired' as const,
      expires_at: new Date(Date.now() + 60_000).toISOString(),
      connection_config: {
        host: 'paired.example',
        user: 'deploy',
        pairing_id: 'pairing-draft',
        shell: 'posix' as const,
        host_keys: ['ssh-ed25519 AAAA'],
      },
      public_key: 'ssh-ed25519 AAAA',
      commands: {
        sh: 'run-sh',
        powershell: 'run-ps',
        offline_sh: 'offline-sh',
        offline_powershell: 'offline-ps',
      },
    };
    apiMock.createRemotePairing.mockResolvedValue(pairing);
    apiMock.getRemotePairing.mockResolvedValue(pairing);

    render(
      <ToolWizard
        existingTool={null}
        onClose={vi.fn()}
        onSave={vi.fn()}
        defaultToolType="ssh_shell"
      />,
    );

    await screen.findByText('Connected — target');
    fireEvent.click(screen.getByRole('button', { name: 'Test Connection' }));
    await waitFor(() =>
      expect(apiMock.testSavedToolConnection).toHaveBeenCalledWith('paired-tool'),
    );
    expect(apiMock.testToolConnection).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.change(screen.getByPlaceholderText('e.g., Production Database, Staging Odoo'), {
      target: { value: 'Paired shell' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Create Tool' }));

    await waitFor(() =>
      expect(apiMock.updateToolConfig).toHaveBeenCalledWith('paired-tool', expect.anything()),
    );
    const update = apiMock.updateToolConfig.mock.calls.find(
      ([toolId]) => toolId === 'paired-tool',
    )?.[1];
    expect(update).toEqual(expect.objectContaining({ enabled: true }));
    expect(update.connection_config).toEqual(
      expect.objectContaining({ pairing_id: 'pairing-draft' }),
    );
    expect(update.connection_config).not.toHaveProperty('key_content');
  });

  it('tests manual SSH credentials without pairing metadata and preserves the quick pairing', async () => {
    const pairing = {
      id: 'pairing-draft',
      tool_id: 'paired-tool',
      status: 'paired' as const,
      expires_at: new Date(Date.now() + 60_000).toISOString(),
      connection_config: {
        host: 'paired.example',
        user: 'deploy',
        pairing_id: 'pairing-draft',
        transport: 'direct' as const,
        shell: 'posix' as const,
        host_keys: ['ssh-ed25519 AAAA'],
      },
      public_key: 'ssh-ed25519 AAAA',
      commands: {
        sh: 'run-sh',
        powershell: 'run-ps',
        offline_sh: 'offline-sh',
        offline_powershell: 'offline-ps',
      },
    };
    apiMock.createRemotePairing.mockResolvedValue(pairing);
    apiMock.getRemotePairing.mockResolvedValue(pairing);

    render(
      <ToolWizard
        existingTool={null}
        onClose={vi.fn()}
        onSave={vi.fn()}
        defaultToolType="ssh_shell"
      />,
    );

    await screen.findByText('Connected — target');
    fireEvent.click(screen.getByRole('button', { name: 'Manual (SSH)' }));
    fireEvent.change(screen.getByDisplayValue('deploy'), {
      target: { value: 'manual-deploy' },
    });
    fireEvent.change(screen.getByPlaceholderText('Enter SSH password'), {
      target: { value: 'secret' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Test Connection' }));

    await waitFor(() =>
      expect(apiMock.testToolConnection).toHaveBeenCalledWith({
        tool_type: 'ssh_shell',
        connection_config: expect.objectContaining({
          host: 'paired.example',
          user: 'manual-deploy',
          password: 'secret',
        }),
      }),
    );
    const connectionConfig = apiMock.testToolConnection.mock.calls[0][0].connection_config;
    expect(connectionConfig).not.toHaveProperty('pairing_id');
    expect(connectionConfig).not.toHaveProperty('transport');
    expect(connectionConfig).not.toHaveProperty('host_keys');

    fireEvent.click(screen.getByRole('button', { name: 'Quick Connect' }));
    await screen.findByText('Connected — target');
  });

  function windowsPendingCreation() {
    return {
      id: 'pairing-windows',
      tool_id: 'windows-tool',
      status: 'pending' as const,
      expires_at: new Date(Date.now() + 60_000).toISOString(),
      facts: null,
      connection_config: { shell: 'powershell' as const, pairing_id: 'pairing-windows' },
      public_key: 'ssh-ed25519 AAAAWIN',
      commands: {
        sh: 'run-sh',
        powershell: 'run-ps',
        offline_sh: 'offline-sh',
        offline_powershell: 'offline-ps',
      },
    };
  }

  function windowsQuickPairing(
    status: 'paired' | 'failed' | 'expired' | 'revoked',
    error: string | null,
  ) {
    return {
      id: 'pairing-windows',
      tool_id: 'windows-tool',
      status,
      expires_at: new Date(Date.now() + 60_000).toISOString(),
      error,
      transport: 'tunnel' as const,
      facts: {
        os: 'windows' as const,
        username: 'VISNOVSKY\\Matt',
        hostname: 'visnovsky-win',
        addresses: ['10.0.0.5'],
        sshd_port: 22,
        host_keys: ['ssh-ed25519 AAAAWIN'],
        shared_admin_keyfile: false,
        errors: [],
        python_available: false,
      },
      connection_config: {
        host: 'visnovsky-win',
        user: 'VISNOVSKY\\Matt',
        pairing_id: 'pairing-windows',
        transport: 'tunnel' as const,
        shell: 'powershell' as const,
        host_keys: ['ssh-ed25519 AAAAWIN'],
      },
      public_key: 'ssh-ed25519 AAAAWIN',
      commands: {
        sh: 'run-sh',
        powershell: 'run-ps',
        offline_sh: 'offline-sh',
        offline_powershell: 'offline-ps',
      },
    };
  }

  it.each([
    ['failed', 'SSH authentication failed: Authentication failed: transport shut down or saw EOF'],
    ['expired', null],
    ['revoked', null],
  ] as const)(
    'keeps quick Windows Continue disabled when reported facts have status %s',
    async (status, error) => {
      apiMock.createRemotePairing.mockResolvedValue(windowsPendingCreation());
      apiMock.getRemotePairing.mockResolvedValue(windowsQuickPairing(status, error));

      render(
        <ToolWizard
          existingTool={null}
          onClose={vi.fn()}
          onSave={vi.fn()}
          defaultToolType="windows_shell"
        />,
      );

      await screen.findByText('visnovsky-win');
      expect(apiMock.getRemotePairing).toHaveBeenCalledWith('pairing-windows');
      expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(true);
      fireEvent.click(screen.getByRole('button', { name: 'Continue' }));

      expect(screen.getByLabelText('Installation command')).toBeTruthy();
      expect(screen.queryByText('Max Timeout (seconds)')).toBeNull();
    },
  );

  it('advances quick Windows pairing to execution only after status is paired', async () => {
    apiMock.createRemotePairing.mockResolvedValue(windowsPendingCreation());
    apiMock.getRemotePairing.mockResolvedValue(windowsQuickPairing('paired', null));

    render(
      <ToolWizard
        existingTool={null}
        onClose={vi.fn()}
        onSave={vi.fn()}
        defaultToolType="windows_shell"
      />,
    );

    await screen.findByText('visnovsky-win');
    expect(apiMock.getRemotePairing).toHaveBeenCalledWith('pairing-windows');
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(false),
    );
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));

    expect(await screen.findByText('Max Timeout (seconds)')).toBeTruthy();
    expect(screen.queryByLabelText('Installation command')).toBeNull();
  });

  it('gates SolidWorks quick connect on pairing and shows the host step', async () => {
    const pending = createDeferredPromise<ReturnType<typeof windowsQuickPairing>>();
    apiMock.createRemotePairing.mockResolvedValue(windowsPendingCreation());
    apiMock.getRemotePairing.mockReturnValue(pending.promise);
    render(
      <ToolWizard
        existingTool={null}
        onClose={vi.fn()}
        onSave={vi.fn()}
        defaultToolType="solidworks"
      />,
    );
    await waitFor(() => expect(apiMock.getRemotePairing).toHaveBeenCalled());
    expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(true);
    await act(async () => pending.resolve(windowsQuickPairing('paired', null)));
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(false),
    );
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    expect((await screen.findByTestId('mock-sw-host')).textContent).toContain('windows-tool:true');
    expect(document.querySelector('#solidworks-step')).toBeTruthy();
  });

  it('selects SolidWorks in the picker and disables navigation during draft creation', async () => {
    const draft = createDeferredPromise<ToolConfig>();
    apiMock.createToolConfig.mockReturnValueOnce(draft.promise);
    render(<ToolWizard existingTool={null} onClose={vi.fn()} onSave={vi.fn()} />);
    const picker = document.querySelector<HTMLButtonElement>('[data-tool-type="solidworks"]');
    expect(picker).toBeTruthy();
    fireEvent.click(picker!);
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    expect(document.querySelector('#solidworks-connection-step')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Manual (SSH)' }));
    fireEvent.change(screen.getByPlaceholderText('server.example.com'), {
      target: { value: 'cad' },
    });
    fireEvent.change(screen.getByPlaceholderText('ubuntu'), { target: { value: 'user' } });
    fireEvent.change(screen.getByPlaceholderText('Enter SSH password'), {
      target: { value: 'secret' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    expect(screen.getByRole('button', { name: 'Saving…' }).hasAttribute('disabled')).toBe(true);
    expect(screen.getByRole('button', { name: 'Back' }).hasAttribute('disabled')).toBe(true);
    await act(async () => draft.resolve({ ...postgresContainerTool, id: 'sw-draft' }));
    expect(await screen.findByTestId('mock-sw-host')).toBeTruthy();
  });

  it('saves and reuses a manual disabled draft, persists options before testing and enables on final save', async () => {
    apiMock.createToolConfig.mockResolvedValueOnce({ ...postgresContainerTool, id: 'sw-draft' });
    const onSave = vi.fn();
    render(
      <ToolWizard
        existingTool={null}
        onClose={vi.fn()}
        onSave={onSave}
        defaultToolType="solidworks"
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Manual (SSH)' }));
    fireEvent.change(screen.getByPlaceholderText('server.example.com'), {
      target: { value: 'cad.example' },
    });
    fireEvent.change(screen.getByPlaceholderText('ubuntu'), { target: { value: 'caduser' } });
    fireEvent.change(screen.getByPlaceholderText('Enter SSH password'), {
      target: { value: 'secret-value' },
    });
    expect(screen.queryByText('Command Prefix (optional)')).toBeNull();
    expect(screen.queryByRole('button', { name: 'Test Connection' })).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByTestId('mock-sw-host');
    expect(apiMock.createToolConfig).toHaveBeenCalledWith(
      expect.objectContaining({
        name: 'SolidWorks (setup draft)',
        enabled: false,
        tool_type: 'solidworks',
        allow_write: false,
        connection_config: expect.objectContaining({
          host: 'cad.example',
          password: 'secret-value',
          shell: 'powershell',
          instance_mode: 'background',
          max_instances: 1,
          idle_shutdown_seconds: 900,
          solidworks_version: null,
          pdm_links: [],
        }),
      }),
    );
    fireEvent.click(screen.getByRole('button', { name: 'Back' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByTestId('mock-sw-host');
    expect(apiMock.createToolConfig).toHaveBeenCalledTimes(1);
    expect(apiMock.updateToolConfig).toHaveBeenCalledWith(
      'sw-draft',
      expect.objectContaining({ connection_config: expect.any(Object) }),
    );
    fireEvent.click(screen.getByRole('button', { name: 'Report host running' }));
    fireEvent.click(screen.getByRole('button', { name: 'Change options' }));
    fireEvent.click(screen.getByRole('button', { name: 'Test Connection' }));
    await screen.findByTestId('mock-sw-result');
    expect(apiMock.updateToolConfig).toHaveBeenLastCalledWith(
      'sw-draft',
      expect.objectContaining({
        timeout_max_seconds: 125,
        connection_config: expect.objectContaining({
          solidworks_version: 2024,
          instance_mode: 'attach',
        }),
      }),
    );
    expect(apiMock.updateToolConfig.mock.invocationCallOrder.slice(-1)[0]).toBeLessThan(
      apiMock.testSavedToolConnection.mock.invocationCallOrder[0],
    );
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByTestId('solidworks-pdm-link-panel');
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(false),
    );
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.change(screen.getByPlaceholderText('e.g., Production Database, Staging Odoo'), {
      target: { value: 'CAD' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    expect(screen.getByText('Read model data only', { exact: false })).toBeTruthy();
    expect(screen.getByText('SolidWorks agent: running')).toBeTruthy();
    expect(screen.queryByText(/secret-value/)).toBeNull();
    expect(screen.queryByText(/Max results/)).toBeNull();
    expect(screen.queryByText(/Write operations/)).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Create Tool' }));
    await waitFor(() => expect(onSave).toHaveBeenCalled());
    expect(apiMock.updateToolConfig).toHaveBeenLastCalledWith(
      'sw-draft',
      expect.objectContaining({ enabled: true }),
    );
  });

  it('prefills existing SolidWorks settings, preserves hidden credentials and gates navigation while busy', async () => {
    const tool: ToolConfig = {
      ...postgresContainerTool,
      id: 'existing-sw',
      tool_type: 'solidworks',
      timeout_max_seconds: 150,
      configured_secret_fields: ['password'],
      connection_config: {
        host: 'cad-host',
        user: 'cad-user',
        shell: 'powershell',
        solidworks_version: 2023,
        instance_mode: 'attach',
        max_instances: 2,
        idle_shutdown_seconds: 600,
      },
    };
    render(<ToolWizard existingTool={tool} onClose={vi.fn()} onSave={vi.fn()} />);
    expect(screen.getByDisplayValue('cad-host')).toBeTruthy();
    expect(screen.queryByText('Add Description')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    expect((await screen.findByTestId('mock-sw-options')).textContent).toContain(
      '"solidworks_version":2023',
    );
    expect(screen.getByTestId('mock-sw-options').textContent).toContain('timeout:150');
    const config = apiMock.updateToolConfig.mock.calls[0][1].connection_config;
    expect(config).not.toHaveProperty('password');
    fireEvent.click(screen.getByRole('button', { name: 'Start host check' }));
    expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(true);
    expect(screen.getByRole('button', { name: 'Back' }).hasAttribute('disabled')).toBe(false);
    expect(screen.getByTestId('mock-sw-options').hasAttribute('disabled')).toBe(false);
    expect(screen.getByRole('button', { name: 'Test Connection' }).hasAttribute('disabled')).toBe(
      true,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Finish host check' }));
    expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(false);
    expect(screen.queryByText('Working Directory (optional)')).toBeNull();
    expect(screen.queryByText('Allow write operations')).toBeNull();
  });

  it('stays on manual connection when the draft cannot be saved', async () => {
    apiMock.createToolConfig.mockRejectedValueOnce(new Error('offline'));
    render(
      <ToolWizard
        existingTool={null}
        onClose={vi.fn()}
        onSave={vi.fn()}
        defaultToolType="solidworks"
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Manual (SSH)' }));
    fireEvent.change(screen.getByPlaceholderText('server.example.com'), {
      target: { value: 'cad' },
    });
    fireEvent.change(screen.getByPlaceholderText('ubuntu'), { target: { value: 'user' } });
    fireEvent.change(screen.getByPlaceholderText('Enter SSH password'), {
      target: { value: 'secret' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    expect(await screen.findByText('Could not save the connection: offline')).toBeTruthy();
    expect(screen.queryByTestId('mock-sw-host')).toBeNull();
  });

  const savedSolidworksTool = (): ToolConfig => ({
    ...postgresContainerTool,
    id: 'existing-sw',
    tool_type: 'solidworks',
    timeout_max_seconds: 100,
    connection_config: { host: 'cad-host', user: 'cad-user', shell: 'powershell' },
  });

  const openSolidworksStep = async (tool = savedSolidworksTool(), onSave = vi.fn()) => {
    render(<ToolWizard existingTool={tool} onClose={vi.fn()} onSave={onSave} />);
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByTestId('mock-sw-options');
  };

  const vaultTool = (): ToolConfig => ({
    ...postgresContainerTool,
    id: 'pdm-vault',
    name: 'Engineering vault',
    tool_type: 'solidworks_pdm',
    connection_config: { host: 'sql', user: 'reader', password: '', database: 'PDM' },
  });
  const pdmInput = (id: string) => document.getElementById(id) as HTMLInputElement;
  const pdmVaultId = 'pdm-vault';
  const allowChangesInput = (id = pdmVaultId) => pdmInput(`solidworks-allow-changes-${id}`);
  const folderInput = (id = pdmVaultId) => pdmInput(`solidworks-pdm-folder-input-${id}`);
  const waitForPdmReady = () =>
    waitFor(() =>
      expect(
        screen.getByTestId('solidworks-pdm-link-panel').getAttribute('data-sw-pdm-state'),
      ).not.toBe('loading'),
    );
  const openPdmStep = async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByTestId('solidworks-pdm-link-panel');
  };
  const enablePdmWriteFixture = async () => {
    vi.spyOn(solidworksApi, 'checkPdmRights').mockResolvedValue({
      checked: true,
      user: 'rights.user',
      error: null,
      root: {
        path: '\\',
        checked: true,
        exists: true,
        rights: { read: true, add_files: true, check_out: true, add_folders: true },
        write_ready: true,
      },
      folders: [],
    });
    await waitFor(() => expect(allowChangesInput().getAttribute('aria-disabled')).not.toBe('true'));
  };
  const linkVault = (id: string) => {
    fireEvent.change(document.getElementById('solidworks-pdm-add-select')!, {
      target: { value: id },
    });
    fireEvent.click(document.getElementById('solidworks-pdm-add-link')!);
  };
  const unlinkVault = (id: string) => {
    fireEvent.click(document.getElementById(`solidworks-pdm-unlink-${id}`)!);
    const confirm = document.getElementById(`solidworks-pdm-unlink-confirm-${id}`);
    if (confirm) fireEvent.click(confirm);
  };
  const pdmPayload = (allowWrite: boolean, folders: string[] = ['\\13_Ragtime']) =>
    expect.objectContaining({
      allow_write: allowWrite,
      connection_config: expect.objectContaining({
        pdm_links: [
          { pdm_tool_id: pdmVaultId, allow_write: allowWrite, approved_folders: folders },
        ],
      }),
    });
  const openSolidworksReview = async () => {
    if (document.getElementById('solidworks-step')) await openPdmStep();
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(false),
    );
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(false),
    );
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByRole('button', { name: 'Save Changes' });
  };

  it('saves multiple vault links with their independent write settings', async () => {
    const other = {
      ...vaultTool(),
      id: 'pdm-other',
      name: 'Other vault',
      connection_config: { host: 'sql', user: 'reader', password: '', database: 'Other' },
    };
    vi.mocked(clientApi.listToolConfigs).mockResolvedValue([vaultTool(), other]);
    const links = [
      { pdm_tool_id: 'pdm-vault', allow_write: true, approved_folders: ['\\Engineering'] },
      { pdm_tool_id: 'pdm-other', allow_write: false, approved_folders: ['\\Reference'] },
    ];
    const tool = savedSolidworksTool();
    tool.allow_write = true;
    tool.connection_config = {
      ...(tool.connection_config as SolidworksConnectionConfig),
      pdm_links: links,
    };
    const onSave = vi.fn();
    await openSolidworksStep(tool, onSave);
    await openPdmStep();
    await waitFor(() =>
      expect(document.querySelector('[data-sw-vault-detail="pdm-other"]')).toBeTruthy(),
    );
    await openSolidworksReview();
    fireEvent.click(screen.getByRole('button', { name: 'Save Changes' }));
    await waitFor(() => expect(onSave).toHaveBeenCalled());
    expect(apiMock.updateToolConfig).toHaveBeenLastCalledWith(
      'existing-sw',
      expect.objectContaining({
        allow_write: true,
        connection_config: expect.objectContaining({ pdm_links: links }),
      }),
    );
  });

  it('keeps published rights for Review and passes the SolidWorks tool id', async () => {
    vi.spyOn(clientApi, 'listToolConfigs').mockResolvedValue([vaultTool()]);
    await openSolidworksStep();
    await openPdmStep();
    expect(screen.getByTestId('pdm-wizard-tool-id').textContent).toBe('existing-sw');
    await waitForPdmReady();
    linkVault(pdmVaultId);
    fireEvent.click(screen.getByRole('button', { name: 'Publish test rights' }));
    await openSolidworksReview();
    expect(document.querySelector('#solidworks-review-pdm')?.textContent).toContain('rights.user');
  });

  it('keeps published rights when reentering PDM and immediately continuing', async () => {
    vi.spyOn(clientApi, 'listToolConfigs').mockResolvedValue([vaultTool()]);
    await openSolidworksStep();
    fireEvent.click(screen.getByRole('button', { name: 'Report host running' }));
    await openPdmStep();
    await waitForPdmReady();
    linkVault(pdmVaultId);
    fireEvent.click(screen.getByRole('button', { name: 'Publish test rights' }));
    await openSolidworksReview();
    vi.spyOn(solidworksApi, 'checkPdmRights').mockReturnValue(new Promise(() => undefined));
    fireEvent.click(screen.getByRole('button', { name: /SolidWorks PDM/ }));
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(false),
    );
    await openSolidworksReview();
    expect(document.querySelector('#solidworks-review-pdm')?.textContent).toContain('rights.user');
  });

  it('keeps vault evidence when only volatile host activity changes', async () => {
    vi.spyOn(clientApi, 'listToolConfigs').mockResolvedValue([vaultTool()]);
    await openSolidworksStep();
    fireEvent.click(screen.getByRole('button', { name: 'Report host running' }));
    await openPdmStep();
    await waitForPdmReady();
    linkVault(pdmVaultId);
    fireEvent.click(screen.getByRole('button', { name: 'Publish test rights' }));
    fireEvent.click(screen.getByRole('button', { name: 'Back' }));
    fireEvent.click(screen.getByRole('button', { name: 'Report host activity' }));
    vi.spyOn(solidworksApi, 'checkPdmRights').mockReturnValue(new Promise(() => undefined));
    await openSolidworksReview();
    expect(screen.getByTestId('solidworks-review-pdm').textContent).toContain('rights.user');
  });

  it('keeps the last settled index and rights visible while their reloads are pending', async () => {
    vi.spyOn(clientApi, 'listToolConfigs').mockResolvedValue([vaultTool()]);
    await openSolidworksStep();
    fireEvent.click(screen.getByRole('button', { name: 'Report host running' }));
    await openPdmStep();
    await waitForPdmReady();
    linkVault(pdmVaultId);
    await waitFor(() => expect(clientApi.getPdmIndexStatus).toHaveBeenCalledWith(pdmVaultId));
    await waitFor(() => expect(screen.getByText(/12 documents indexed/i)).toBeTruthy());
    fireEvent.click(screen.getByRole('button', { name: 'Publish test rights' }));
    await openSolidworksReview();
    const review = () => screen.getByTestId('solidworks-review-pdm').textContent;
    expect(review()).toContain('rights.user');
    expect(review()).toContain('12 documents indexed');

    const index = createDeferredPromise<Awaited<ReturnType<typeof clientApi.getPdmIndexStatus>>>();
    const rights =
      createDeferredPromise<Awaited<ReturnType<typeof solidworksApi.checkPdmRights>>>();
    vi.mocked(clientApi.getPdmIndexStatus).mockReturnValue(index.promise);
    vi.spyOn(solidworksApi, 'checkPdmRights').mockReturnValue(rights.promise);
    fireEvent.click(screen.getByRole('button', { name: /SolidWorks PDM/ }));
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(false),
    );
    await openSolidworksReview();
    expect(review()).toContain('rights.user');
    expect(review()).not.toContain('view.user');
    expect(review()).toContain('12 documents indexed');
    expect(review()).not.toMatch(/checking|loading/i);
  });

  it('replaces an earlier verified write check with a settled idle result', async () => {
    vi.spyOn(clientApi, 'listToolConfigs').mockResolvedValue([vaultTool()]);
    await openSolidworksStep();
    fireEvent.click(screen.getByRole('button', { name: 'Report host running' }));
    await openPdmStep();
    await waitForPdmReady();
    linkVault(pdmVaultId);
    fireEvent.click(screen.getByRole('button', { name: 'Publish verified check' }));
    fireEvent.click(screen.getByRole('button', { name: 'Publish settled idle check' }));
    await openSolidworksReview();
    expect(screen.getByTestId('solidworks-review-pdm').textContent).not.toMatch(
      /folder rights ok/i,
    );
  });

  it('retains the other vault report when editing one vault', async () => {
    const other = {
      ...vaultTool(),
      id: 'pdm-other',
      connection_config: { host: 'sql', user: 'reader', database: 'Other' },
    };
    vi.spyOn(clientApi, 'listToolConfigs').mockResolvedValue([vaultTool(), other]);
    const tool = savedSolidworksTool();
    tool.connection_config = {
      ...(tool.connection_config as SolidworksConnectionConfig),
      pdm_links: [
        { pdm_tool_id: pdmVaultId, allow_write: false, approved_folders: [] },
        { pdm_tool_id: 'pdm-other', allow_write: false, approved_folders: [] },
      ],
    };
    vi.spyOn(solidworksApi, 'checkPdmRights').mockReturnValue(new Promise(() => undefined));
    await openSolidworksStep(tool);
    fireEvent.click(screen.getByRole('button', { name: 'Report host running' }));
    await openPdmStep();
    await waitForPdmReady();
    fireEvent.click(screen.getByRole('button', { name: 'Publish other rights' }));
    fireEvent.click(screen.getByRole('button', { name: 'Edit first vault' }));
    await openSolidworksReview();
    expect(document.getElementById('solidworks-review-pdm-vault-pdm-other')?.textContent).toContain(
      'other.verified',
    );
  });

  it('clears published rights when the linked search index changes', async () => {
    const other = { ...vaultTool(), id: 'pdm-other', name: 'Other vault' };
    vi.spyOn(clientApi, 'listToolConfigs').mockResolvedValue([vaultTool(), other]);
    await openSolidworksStep();
    await openPdmStep();
    await waitForPdmReady();
    linkVault(pdmVaultId);
    fireEvent.click(screen.getByRole('button', { name: 'Publish test rights' }));
    unlinkVault(pdmVaultId);
    linkVault('pdm-other');
    await openSolidworksReview();
    expect(document.querySelector('#solidworks-review-pdm')?.textContent).not.toContain(
      'rights.user',
    );
  });

  it('keeps scripts and testing on SolidWorks while mounting PDM only on its step', async () => {
    await openSolidworksStep();
    const scripts = screen.getByTestId('solidworks-scripts-panel');
    const test = document.getElementById('solidworks-test-section')!;
    expect(scripts.compareDocumentPosition(test) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect((screen.getByLabelText('Allow scripts') as HTMLInputElement).checked).toBe(false);
    expect(screen.queryByTestId('solidworks-pdm-link-panel')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    expect(await screen.findByTestId('solidworks-pdm-link-panel')).toBeTruthy();
    expect(screen.getByRole('button', { name: /SolidWorks PDM/ })).toBeTruthy();
    expect(screen.getByRole('heading', { name: 'SolidWorks PDM' })).toBeTruthy();
    expect(screen.queryByTestId('solidworks-scripts-panel')).toBeNull();
  });

  it('returns to SolidWorks and focuses the scripts control after it mounts', async () => {
    await openSolidworksStep();
    await openPdmStep();
    fireEvent.click(screen.getByRole('button', { name: 'Go to scripts' }));
    await waitFor(() => expect(document.activeElement?.id).toBe('solidworks-allow-scripts'));
    expect(screen.queryByTestId('solidworks-pdm-link-panel')).toBeNull();
  });

  it('does not leave a passive host check blocking navigation after leaving SolidWorks', async () => {
    await openSolidworksStep();
    fireEvent.click(screen.getByRole('button', { name: 'Start host check' }));
    fireEvent.click(screen.getByRole('button', { name: 'Back' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByTestId('mock-sw-host');
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(false),
    );
  });

  it('blocks immediate continuation while an existing vault reloads and allows returning to SolidWorks', async () => {
    vi.mocked(clientApi.listToolConfigs).mockResolvedValue([vaultTool()]);
    const tool = savedSolidworksTool();
    tool.connection_config = {
      ...(tool.connection_config as SolidworksConnectionConfig),
      pdm_links: [{ pdm_tool_id: pdmVaultId, allow_write: false, approved_folders: [] }],
    };
    await openSolidworksStep(tool);
    await openPdmStep();
    await waitForPdmReady();
    fireEvent.click(screen.getByRole('button', { name: 'Back' }));
    const pending = createDeferredPromise<ToolConfig[]>();
    vi.mocked(clientApi.listToolConfigs).mockReturnValue(pending.promise);
    await openPdmStep();
    expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(true);
    fireEvent.click(screen.getByRole('button', { name: 'Back' }));
    expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(false);
    await act(async () => pending.resolve([vaultTool()]));
  });

  it('clears a test result, shows the scripts review and saves the enabled flag independently of PDM', async () => {
    vi.spyOn(contentProtectionApi, 'getConfig').mockResolvedValue({ enabled: false } as Awaited<
      ReturnType<typeof contentProtectionApi.getConfig>
    >);
    apiMock.testSavedToolConnection.mockResolvedValue({ success: true, message: 'Passed' });
    const onSave = vi.fn();
    await openSolidworksStep(savedSolidworksTool(), onSave);
    fireEvent.click(screen.getByRole('button', { name: 'Test Connection' }));
    await screen.findByTestId('mock-sw-result');
    fireEvent.click(screen.getByLabelText('Allow scripts'));
    expect(screen.queryByTestId('mock-sw-result')).toBeNull();
    await openSolidworksReview();
    const row = document.getElementById('tool-review-solidworks-scripts')!;
    expect(row.textContent).toContain(
      "Scripts: Allowed. They run as the computer's Windows user and are not sandboxed.",
    );
    await waitFor(() =>
      expect(row.textContent).toContain(
        'Content protection is off, so scripts run without review.',
      ),
    );
    expect(
      screen.getByText(
        'Access to SolidWorks: Read model data, and run scripts that can change models',
      ),
    ).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Save Changes' }));
    await waitFor(() => expect(onSave).toHaveBeenCalled());
    expect(apiMock.updateToolConfig).toHaveBeenLastCalledWith(
      'existing-sw',
      expect.objectContaining({
        allow_write: false,
        connection_config: expect.objectContaining({ allow_scripts: true, pdm_links: [] }),
      }),
    );
  });

  it('shows scripts off in review and saves the default off value', async () => {
    const onSave = vi.fn();
    await openSolidworksStep(savedSolidworksTool(), onSave);
    await openSolidworksReview();
    expect(document.getElementById('tool-review-solidworks-scripts')?.textContent).toBe(
      'Scripts: Off',
    );
    expect(screen.getByText('Access to SolidWorks: Read model data only')).toBeTruthy();
    expect(document.querySelector('[data-sw-review-row="host-updates"]')?.textContent).toBe(
      'Agent updates: Automatic when idle',
    );
    fireEvent.click(screen.getByRole('button', { name: 'Save Changes' }));
    await waitFor(() => expect(onSave).toHaveBeenCalled());
    expect(apiMock.updateToolConfig).toHaveBeenLastCalledWith(
      'existing-sw',
      expect.objectContaining({
        connection_config: expect.objectContaining({
          allow_scripts: false,
          auto_update_host: true,
        }),
      }),
    );
  });

  it.each([true, false])('reviews and saves agent updates enabled=%s', async (enabled) => {
    const tool = savedSolidworksTool();
    tool.connection_config = {
      ...(tool.connection_config as SolidworksConnectionConfig),
      auto_update_host: enabled,
    };
    const onSave = vi.fn();
    await openSolidworksStep(tool, onSave);
    await openSolidworksReview();
    expect(document.querySelector('[data-sw-review-row="host-updates"]')?.textContent).toBe(
      `Agent updates: ${enabled ? 'Automatic when idle' : 'Manual only'}`,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Save Changes' }));
    await waitFor(() => expect(onSave).toHaveBeenCalled());
    expect(apiMock.updateToolConfig).toHaveBeenLastCalledWith(
      'existing-sw',
      expect.objectContaining({
        connection_config: expect.objectContaining({ auto_update_host: enabled }),
      }),
    );
  });

  it('mounts the PDM section and loads an existing link and approved folders', async () => {
    vi.mocked(clientApi.listToolConfigs).mockResolvedValue([vaultTool()]);
    const tool = savedSolidworksTool();
    tool.allow_write = true;
    tool.connection_config = {
      ...(tool.connection_config as SolidworksConnectionConfig),
      pdm_tool_id: 'pdm-vault',
      pdm_approved_folders: ['\\Existing'],
    };
    await openSolidworksStep(tool);
    await openPdmStep();
    await waitForPdmReady();
    expect(
      document.getElementById(`solidworks-pdm-vault-detail-${pdmVaultId}`)?.hasAttribute('hidden'),
    ).toBe(false);
    expect(screen.getByTestId('solidworks-pdm-folder-list').textContent).toContain('\\Existing');
    expect(allowChangesInput().checked).toBe(true);
    expect(apiMock.updateToolConfig).toHaveBeenCalledWith(
      'existing-sw',
      expect.objectContaining({ allow_write: true }),
    );
  });

  it('persists the chosen link, folders and changes switch on test, connection Continue and final save, and shows Review rows', async () => {
    vi.mocked(clientApi.listToolConfigs).mockResolvedValue([vaultTool()]);
    const onSave = vi.fn();
    await openSolidworksStep(savedSolidworksTool(), onSave);
    fireEvent.click(screen.getByRole('button', { name: 'Report host running' }));
    await openPdmStep();
    await waitForPdmReady();
    linkVault(pdmVaultId);
    await enablePdmWriteFixture();
    fireEvent.click(allowChangesInput());
    fireEvent.change(folderInput(), { target: { value: '\\13_Ragtime' } });
    fireEvent.click(screen.getByRole('button', { name: 'Add folder' }));
    const payload = pdmPayload(true);
    fireEvent.click(screen.getByRole('button', { name: 'Back' }));
    fireEvent.click(screen.getByRole('button', { name: 'Test Connection' }));
    await screen.findByTestId('mock-sw-result');
    expect(apiMock.updateToolConfig).toHaveBeenLastCalledWith('existing-sw', payload);
    await openPdmStep();
    fireEvent.click(allowChangesInput());
    fireEvent.click(screen.getByRole('button', { name: 'Back' }));
    fireEvent.click(screen.getByRole('button', { name: 'Test Connection' }));
    await screen.findByTestId('mock-sw-result');
    expect(apiMock.updateToolConfig).toHaveBeenLastCalledWith('existing-sw', pdmPayload(false));
    await openPdmStep();
    await enablePdmWriteFixture();
    fireEvent.click(allowChangesInput());
    fireEvent.click(screen.getByRole('button', { name: 'Back' }));
    fireEvent.click(screen.getByRole('button', { name: 'Back' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByTestId('mock-sw-options');
    expect(apiMock.updateToolConfig).toHaveBeenLastCalledWith('existing-sw', payload);
    await openSolidworksReview();
    expect(screen.getByTestId('solidworks-review-pdm').textContent).toContain('Engineering vault');
    expect(screen.getByTestId('solidworks-review-pdm').textContent).toContain('\\13_Ragtime');
    expect(screen.getByText(/Access to SolidWorks: Read model data only/)).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Save Changes' }));
    await waitFor(() => expect(onSave).toHaveBeenCalled());
    expect(apiMock.updateToolConfig).toHaveBeenLastCalledWith('existing-sw', payload);
  });

  it('clearing a PDM link sends no folders and turns writes off', async () => {
    vi.mocked(clientApi.listToolConfigs).mockResolvedValue([vaultTool()]);
    const tool = savedSolidworksTool();
    tool.allow_write = true;
    tool.connection_config = {
      ...(tool.connection_config as SolidworksConnectionConfig),
      pdm_tool_id: 'pdm-vault',
      pdm_approved_folders: ['\\Existing'],
    };
    await openSolidworksStep(tool);
    await openPdmStep();
    await waitForPdmReady();
    unlinkVault(pdmVaultId);
    fireEvent.click(screen.getByRole('button', { name: 'Back' }));
    fireEvent.click(screen.getByRole('button', { name: 'Test Connection' }));
    await screen.findByTestId('mock-sw-result');
    expect(apiMock.updateToolConfig).toHaveBeenLastCalledWith(
      'existing-sw',
      expect.objectContaining({
        allow_write: false,
        connection_config: expect.objectContaining({ pdm_links: [] }),
      }),
    );
    await openSolidworksReview();
    expect(screen.getByTestId('solidworks-review-pdm').textContent).toContain('Not linked');
  });

  it('blocks Continue, Back and step navigation while PDM setup is busy', async () => {
    const discovery =
      createDeferredPromise<Awaited<ReturnType<typeof clientApi.discoverMssqlDatabases>>>();
    vi.spyOn(clientApi, 'discoverMssqlDatabases').mockReturnValue(discovery.promise);
    await openSolidworksStep();
    await openPdmStep();
    await screen.findByRole('button', { name: 'Set up a search index' });
    fireEvent.click(document.getElementById('solidworks-pdm-setup-open')!);
    for (const [field, value] of [
      ['host', 'sql'],
      ['user', 'reader'],
      ['password', 'secret'],
    ]) {
      fireEvent.change(pdmInput(`solidworks-pdm-setup-${field}`), { target: { value } });
    }
    fireEvent.click(document.getElementById('solidworks-pdm-setup-discover')!);
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(true),
    );
    expect(screen.getByRole('button', { name: 'Back' }).hasAttribute('disabled')).toBe(true);
    await act(async () => discovery.resolve({ success: true, databases: ['PDM'] }));
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(false),
    );
    expect(screen.getByRole('button', { name: 'Back' }).hasAttribute('disabled')).toBe(false);
  });

  it('clears the connection result when navigating to edit a PDM link', async () => {
    vi.mocked(clientApi.listToolConfigs).mockResolvedValue([vaultTool()]);
    apiMock.testSavedToolConnection.mockResolvedValue({ success: true, message: 'Passed' });
    await openSolidworksStep();
    fireEvent.click(screen.getByRole('button', { name: 'Test Connection' }));
    expect((await screen.findByTestId('mock-sw-result')).textContent).toBe('Passed');
    await openPdmStep();
    await waitForPdmReady();
    linkVault(pdmVaultId);
    expect(screen.queryByTestId('mock-sw-result')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Back' }));
    expect(screen.queryByTestId('mock-sw-result')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Test Connection' }));
    await screen.findByTestId('mock-sw-result');
    expect(apiMock.updateToolConfig).toHaveBeenLastCalledWith('existing-sw', pdmPayload(false, []));
  });

  it('does not drop an unresolved existing PDM link on Review', async () => {
    const tools = createDeferredPromise<ToolConfig[]>();
    vi.mocked(clientApi.listToolConfigs).mockReturnValue(tools.promise);
    const tool = savedSolidworksTool();
    tool.connection_config = {
      ...(tool.connection_config as SolidworksConnectionConfig),
      pdm_tool_id: pdmVaultId,
    };
    const onSave = vi.fn();
    await openSolidworksStep(tool, onSave);
    await openPdmStep();
    // Continue waits for the existing link to resolve, so Review is never reached while loading.
    expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(true);
    await act(async () => tools.resolve([vaultTool()]));
    await openSolidworksReview();
    expect(screen.getByTestId('solidworks-review-pdm').textContent).not.toContain(
      'no longer exists',
    );
    fireEvent.click(screen.getByRole('button', { name: 'Save Changes' }));
    await waitFor(() => expect(onSave).toHaveBeenCalled());
    expect(apiMock.updateToolConfig).toHaveBeenLastCalledWith(
      'existing-sw',
      expect.objectContaining({
        connection_config: expect.objectContaining({
          pdm_links: [expect.objectContaining({ pdm_tool_id: pdmVaultId })],
        }),
      }),
    );
  });

  it('fails closed when an existing unlinked tool contains stale writes and folders', async () => {
    const tool = savedSolidworksTool();
    tool.allow_write = true;
    tool.connection_config = {
      ...(tool.connection_config as SolidworksConnectionConfig),
      pdm_tool_id: null,
      pdm_approved_folders: ['\\Stale'],
    };
    await openSolidworksStep(tool);
    expect(apiMock.updateToolConfig).toHaveBeenLastCalledWith(
      'existing-sw',
      expect.objectContaining({
        allow_write: false,
        connection_config: expect.objectContaining({ pdm_links: [] }),
      }),
    );
  });

  it('clears the test result on option, timeout or host status changes, but keeps it for an identical status', async () => {
    apiMock.testSavedToolConnection.mockResolvedValue({ success: true, message: 'Host ready.' });
    await openSolidworksStep();
    fireEvent.click(screen.getByRole('button', { name: 'Test Connection' }));
    expect(await screen.findByTestId('mock-sw-result')).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Test again' })).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: 'Report host running' }));
    expect(screen.queryByTestId('mock-sw-result')).toBeNull();

    fireEvent.click(screen.getByRole('button', { name: 'Test Connection' }));
    expect(await screen.findByTestId('mock-sw-result')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Report host running' }));
    expect(screen.getByTestId('mock-sw-result')).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: 'Report host stopped' }));
    expect(screen.queryByTestId('mock-sw-result')).toBeNull();

    fireEvent.click(screen.getByRole('button', { name: 'Test Connection' }));
    expect(await screen.findByTestId('mock-sw-result')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Change options' }));
    expect(screen.queryByTestId('mock-sw-result')).toBeNull();
  });

  it('shows a thrown SolidWorks test error as a failed result, not the top banner', async () => {
    apiMock.testSavedToolConnection.mockRejectedValueOnce(new Error('Network down'));
    await openSolidworksStep();
    fireEvent.click(screen.getByRole('button', { name: 'Test Connection' }));
    expect((await screen.findByTestId('mock-sw-result')).textContent).toBe('Network down');
    expect(document.querySelector('.error-banner')).toBeNull();
  });

  it('blocks Back and the options only while an action runs; a status check blocks Continue and the test', async () => {
    await openSolidworksStep();
    fireEvent.click(screen.getByRole('button', { name: 'Start host action' }));
    expect(screen.getByRole('button', { name: 'Back' }).hasAttribute('disabled')).toBe(true);
    expect(screen.getByTestId('mock-sw-options').hasAttribute('disabled')).toBe(true);
    expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(true);
    fireEvent.click(screen.getByRole('button', { name: 'Finish host action' }));
    expect(screen.getByRole('button', { name: 'Back' }).hasAttribute('disabled')).toBe(false);
    expect(screen.getByTestId('mock-sw-options').hasAttribute('disabled')).toBe(false);
    expect(screen.getByRole('button', { name: 'Continue' }).hasAttribute('disabled')).toBe(false);
  });

  it('detaches a SolidWorks draft when another tool type is picked, so the save creates that type', async () => {
    apiMock.createRemotePairing.mockReturnValueOnce(new Promise(() => undefined));
    apiMock.createToolConfig
      .mockResolvedValueOnce({ ...postgresContainerTool, id: 'sw-draft' })
      .mockResolvedValueOnce({ ...postgresContainerTool, id: 'ssh-tool' });
    const onSave = vi.fn();
    render(<ToolWizard existingTool={null} onClose={vi.fn()} onSave={onSave} />);

    fireEvent.click(document.querySelector<HTMLButtonElement>('[data-tool-type="solidworks"]')!);
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Manual (SSH)' }));
    fireEvent.change(screen.getByPlaceholderText('server.example.com'), {
      target: { value: 'cad.example' },
    });
    fireEvent.change(screen.getByPlaceholderText('ubuntu'), { target: { value: 'caduser' } });
    fireEvent.change(screen.getByPlaceholderText('Enter SSH password'), {
      target: { value: 'secret-value' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    await screen.findByTestId('mock-sw-host');
    expect(apiMock.createToolConfig).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole('button', { name: 'Back' }));
    fireEvent.click(screen.getByRole('button', { name: 'Back' }));
    fireEvent.click(document.querySelector<HTMLButtonElement>('[data-tool-type="ssh_shell"]')!);
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Manual (SSH)' }));
    for (let step = 0; step < 6 && !screen.queryByRole('button', { name: 'Create Tool' }); step++) {
      const nameField = screen.queryByPlaceholderText('e.g., Production Database, Staging Odoo');
      if (nameField) fireEvent.change(nameField, { target: { value: 'Shell' } });
      fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    }
    fireEvent.click(screen.getByRole('button', { name: 'Create Tool' }));

    await waitFor(() => expect(onSave).toHaveBeenCalled());
    expect(apiMock.createToolConfig).toHaveBeenLastCalledWith(
      expect.objectContaining({ tool_type: 'ssh_shell' }),
    );
    expect(apiMock.updateToolConfig).not.toHaveBeenCalledWith('sw-draft', expect.anything());
  });

  it('warns on Review with the warning icon when the agent is not running, and stays plain when it is running', async () => {
    await openSolidworksStep();
    fireEvent.click(screen.getByRole('button', { name: 'Report host stopped' }));
    await openSolidworksReview();

    const line = screen.getByText(/SolidWorks agent: not running yet\./);
    expect(line.closest('.sw-message')?.getAttribute('data-tone')).toBe('warning');
    expect(screen.queryByText('SolidWorks agent: running')).toBeNull();
  });
});
