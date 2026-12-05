import type { SolidworksHostAutoUpdate, SSHShellConnectionConfig } from '../types/api';
import { describeAccessError } from '../utils/solidworksPdmAccess';

export type PdmFileAccessFolderStatus = 'readable' | 'denied' | 'unknown';
export interface PdmFileAccessFolder {
  folder: string;
  status: PdmFileAccessFolderStatus;
  samples: number;
  denied: number;
}
export interface PdmAccessError {
  code: string;
  message: string;
  stage?: string;
  member_added?: boolean | null;
  reason?: string | null;
}
export interface PdmFileAccessResponse {
  checked: boolean;
  host_key_pinned?: boolean;
  user: string | null;
  folders: PdmFileAccessFolder[];
  summary: { total: number; readable: number; denied: number; unknown: number };
  error: PdmAccessError | null;
}
export type PdmAccessRight =
  | 'read_file_contents'
  | 'check_out_file'
  | 'add_or_rename_file'
  | 'show_working_versions'
  | 'add_or_rename_folder';
export interface PdmAccessChange {
  kind: 'create_group' | 'folder' | 'state' | 'add_member';
  target: string;
  add: PdmAccessRight[];
  remove: PdmAccessRight[];
}
export interface PdmAccessPlan {
  vault: string;
  connected_user: string;
  admin_user: string;
  group: { name: string; exists: boolean };
  write: boolean;
  write_activation: boolean;
  changes: PdmAccessChange[];
  unchanged: number;
  notes: string[];
  plan_hash: string;
  applied: boolean;
  verified: boolean | null;
}
export interface PdmAccessWriteScope {
  root: boolean;
  folders: string[];
  complete: boolean;
  hash: string;
}
export interface PdmAccessGrantResponse {
  plan: PdmAccessPlan | null;
  write_scope: PdmAccessWriteScope | null;
  host_key_pinned?: boolean;
  error: PdmAccessError | null;
}

export type SolidworksInstanceMode = 'background' | 'attach';
export interface SolidworksOptions {
  solidworks_version?: number | null;
  instance_mode?: SolidworksInstanceMode;
  max_instances?: number;
  idle_shutdown_seconds?: number;
  allow_scripts?: boolean;
  auto_update_host?: boolean;
}
export interface SolidworksPdmLinkConfig {
  pdm_tool_id: string;
  allow_write: boolean;
  approved_folders: string[];
}

export type PdmVaultProblem =
  | 'login_failed'
  | 'view_missing'
  | 'client_missing'
  | 'busy'
  | 'timeout'
  | 'not_checked'
  | 'error';

export interface PdmApiError {
  code: string;
  message: string;
  reason?: string | null;
}

export interface SolidworksPdmLinkedVaultStatus {
  pdm_tool_id?: string | null;
  tool_name?: string | null;
  vault: string;
  root: string | null;
  logged_in: boolean;
  user: string | null;
  writes_enabled: boolean;
  approved_folders: string[];
  problem: PdmVaultProblem | null;
  /** True when Ragtime skipped this vault because its login failed recently. */
  backoff?: boolean;
}

export type SolidworksConnectionConfig = SSHShellConnectionConfig &
  SolidworksOptions & {
    pdm_links?: SolidworksPdmLinkConfig[];
    pdm_tool_id?: string | null;
    pdm_approved_folders?: string[];
  };
export interface SolidworksHostArtifact {
  available: boolean;
  host_version: string | null;
  protocol: number | null;
  sha256: string | null;
  size_bytes: number | null;
}
export interface SolidworksHostActivity {
  in_flight: number;
  idle_seconds: number;
  pdm_busy: boolean;
}
export interface SolidworksHostStatus {
  reachable: boolean;
  installed: boolean;
  running: boolean;
  host_version: string | null;
  expected_host_version: string | null;
  update_available: boolean;
  account: { name: string; is_administrator: boolean } | null;
  session: { interactive: boolean | null } | null;
  solidworks: { installed_versions: number[]; instances: object[] } | null;
  pdm?: {
    client_installed: boolean;
    client_version: string | null;
    views: { vault: string; root: string; logged_in: boolean; user: string | null }[];
    linked?: SolidworksPdmLinkedVaultStatus | null;
    linked_vaults?: SolidworksPdmLinkedVaultStatus[];
  } | null;
  error: { code: string; message: string } | null;
  /** Non-blocking note, e.g. an uninstall that could not delete locked files. */
  warning?: string | null;
  host_features?: string[];
  activity?: SolidworksHostActivity | null;
  /** Computed by Ragtime from the host update state; never stored. */
  auto_update?: SolidworksHostAutoUpdate | null;
}
export const SOLIDWORKS_DEFAULT_OPTIONS: Required<SolidworksOptions> = {
  solidworks_version: null,
  instance_mode: 'background',
  max_instances: 1,
  idle_shutdown_seconds: 900,
  allow_scripts: false,
  auto_update_host: true,
};
export const SOLIDWORKS_DEFAULT_TIMEOUT_SECONDS = 100;

export interface PdmRights {
  read: boolean;
  add_files: boolean;
  check_out: boolean;
  add_folders: boolean;
}

export interface PdmRightsItem {
  path: string;
  checked: boolean;
  exists: boolean | null;
  rights: PdmRights | null;
  write_ready: boolean;
}

export interface PdmRightsResponse {
  checked: boolean;
  user: string | null;
  root: PdmRightsItem | null;
  folders: PdmRightsItem[];
  error: PdmApiError | null;
}

export interface PdmFolderChild {
  name: string;
  vault_path: string;
  rights: PdmRights | null;
  write_ready: boolean;
}

export interface PdmFoldersResponse {
  items: PdmFolderChild[];
  offset: number;
  next_offset: number | null;
  total: number;
  snapshot: string | null;
  error: PdmApiError | null;
}

export interface PdmSandboxRequest {
  pdm_tool_id: string;
  parent: string;
  name: string;
}

export interface PdmSandboxResponse {
  pdm_tool_id?: string;
  folder: string;
  /** Always a new folder: true, or absent. An existing name is a `sandbox_exists` error. */
  created?: true;
  /** True when the folder already sits inside an approved folder, so the list did not change. */
  covered: boolean;
  approved_folders: string[];
  allow_write: true;
  scripts_enabled: boolean;
}

/** Error codes the sandbox route can return; `pdm_rights_missing` also carries `missing`. */
export const PDM_SANDBOX_ERROR_CODES = [
  'pdm_link_not_saved',
  'sandbox_overlap',
  'sandbox_exists',
  'tool_disabled',
  'pdm_rights_missing',
  'sandbox_conflict',
  'host_not_running',
  'host_updating',
  'operation_timeout',
  'pdm_error',
] as const;
export type PdmSandboxErrorCode = (typeof PDM_SANDBOX_ERROR_CODES)[number];

/** An HTTP error from the SolidWorks API. `status` lets callers tell e.g. the artifact 503 apart. */
export class SolidworksApiError extends Error {
  readonly status: number;
  readonly code: string | undefined;
  /** Rights the PDM user lacks, for `pdm_rights_missing`; empty otherwise. */
  readonly missing: readonly string[];

  constructor(message: string, status: number, code?: string, missing: readonly string[] = []) {
    super(message);
    this.name = 'SolidworksApiError';
    this.status = status;
    this.code = code;
    this.missing = missing;
  }
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers);
  if (options.body) headers.set('Content-Type', 'application/json');
  if (typeof window !== 'undefined')
    headers.set('X-Ragtime-Browser-Origin', window.location.origin);
  const response = await fetch(`/indexes/solidworks${path}`, {
    ...options,
    headers,
    credentials: 'include',
  });
  if (!response.ok) {
    const body: { detail?: unknown } = await response.json().catch(() => ({}));
    const detail = body.detail;
    // FastAPI reports a 422 as a list of problems; the first one carries the readable message.
    if (Array.isArray(detail)) {
      const first = detail[0] as { msg?: unknown } | undefined;
      throw new SolidworksApiError(
        typeof first?.msg === 'string'
          ? first.msg
          : `Request failed with status ${response.status}`,
        response.status,
      );
    }
    if (detail && typeof detail === 'object') {
      const { message, code, missing } = detail as {
        message?: unknown;
        code?: unknown;
        missing?: unknown;
      };
      throw new SolidworksApiError(
        typeof message === 'string' ? message : `Request failed with status ${response.status}`,
        response.status,
        typeof code === 'string' ? code : undefined,
        Array.isArray(missing) ? missing.filter((item) => typeof item === 'string') : [],
      );
    }
    throw new SolidworksApiError(
      typeof detail === 'string' ? detail : `Request failed with status ${response.status}`,
      response.status,
    );
  }
  return response.json() as Promise<T>;
}

const hostPath = (toolId: string) => `/tools/${encodeURIComponent(toolId)}/host`;
async function accessRequest<T>(
  toolId: string,
  action: string,
  body: object,
  signal?: AbortSignal,
): Promise<T | PdmAccessError> {
  try {
    return await request<T>(`/tools/${encodeURIComponent(toolId)}/pdm/access/${action}`, {
      method: 'POST',
      body: JSON.stringify(body),
      signal,
    });
  } catch (error) {
    if (error instanceof SolidworksApiError && error.status === 409 && error.code) {
      const info = { code: error.code, message: error.message };
      return { ...info, message: describeAccessError(info, null) };
    }
    throw error;
  }
}

export const solidworksApi = {
  checkPdmFileAccess: async (
    toolId: string,
    body: { pdm_tool_id: string },
    signal?: AbortSignal,
  ): Promise<PdmFileAccessResponse> => {
    const result = await accessRequest<PdmFileAccessResponse>(toolId, 'check', body, signal);
    if ('code' in result)
      return {
        checked: false,
        user: null,
        folders: [],
        summary: { total: 0, readable: 0, denied: 0, unknown: 0 },
        error: result,
      };
    return result;
  },
  previewPdmAccess: async (
    toolId: string,
    body: { pdm_tool_id: string; admin_user: string; admin_password: string },
    signal?: AbortSignal,
  ): Promise<PdmAccessGrantResponse> => {
    const result = await accessRequest<PdmAccessGrantResponse>(toolId, 'preview', body, signal);
    return 'code' in result ? { plan: null, write_scope: null, error: result } : result;
  },
  applyPdmAccess: async (
    toolId: string,
    body: {
      pdm_tool_id: string;
      admin_user: string;
      admin_password: string;
      plan_hash: string;
      write_scope_hash?: string | null;
    },
    signal?: AbortSignal,
  ): Promise<PdmAccessGrantResponse> => {
    const result = await accessRequest<PdmAccessGrantResponse>(toolId, 'apply', body, signal);
    return 'code' in result ? { plan: null, write_scope: null, error: result } : result;
  },
  checkPdmRights: (
    toolId: string,
    body: { pdm_tool_id: string; folders: string[] },
    signal?: AbortSignal,
  ) =>
    request<PdmRightsResponse>(`/tools/${encodeURIComponent(toolId)}/pdm/rights`, {
      method: 'POST',
      body: JSON.stringify(body),
      signal,
    }),
  listPdmFolders: (
    toolId: string,
    body: { pdm_tool_id: string; path: string; offset: number; snapshot?: string | null },
    signal?: AbortSignal,
  ) =>
    request<PdmFoldersResponse>(`/tools/${encodeURIComponent(toolId)}/pdm/folders`, {
      method: 'POST',
      body: JSON.stringify(body),
      signal,
    }),
  createPdmSandbox: (toolId: string, body: PdmSandboxRequest, signal?: AbortSignal) =>
    request<PdmSandboxResponse>(`/tools/${encodeURIComponent(toolId)}/pdm/sandbox`, {
      method: 'POST',
      body: JSON.stringify(body),
      signal,
    }),
  getHostArtifact: (signal?: AbortSignal) =>
    request<SolidworksHostArtifact>('/host/artifact', { signal }),
  getHostStatus: (toolId: string, signal?: AbortSignal) =>
    request<SolidworksHostStatus>(hostPath(toolId), { signal }),
  installHost: (toolId: string) =>
    request<SolidworksHostStatus>(`${hostPath(toolId)}/install`, { method: 'POST' }),
  uninstallHost: (toolId: string) =>
    request<SolidworksHostStatus>(`${hostPath(toolId)}/uninstall`, { method: 'POST' }),
  hostDownloadUrl: () => '/indexes/solidworks/host/download',
};

const guidance: Record<string, { title: string; hint: string }> = {
  ssh_unreachable: {
    title: 'Ragtime could not sign in over SSH.',
    hint: 'Check that the machine is on, OpenSSH Server is running, and the credentials from the connection step are still valid.',
  },
  host_not_running: {
    title: 'The agent did not answer.',
    hint: 'Install the agent in the panel above and make sure this account is logged in to the machine.',
  },
  protocol_mismatch: {
    title: 'The agent and Ragtime do not match.',
    hint: 'Update the agent in the panel above.',
  },
  no_interactive_session: {
    title: 'No desktop session.',
    hint: 'Log in to the machine as this account; a disconnected remote desktop session is enough.',
  },
  version_not_installed: {
    title: 'That SolidWorks version is not installed.',
    hint: 'Choose another version above or install the pinned one.',
  },
  version_mismatch: {
    title: 'The open SolidWorks is a different version.',
    hint: 'Open the pinned version, or change the version above.',
  },
  solidworks_not_running: {
    title: 'SolidWorks is not open.',
    hint: "Attach mode needs SolidWorks already open in this account's session. Open it, or switch to Background instance.",
  },
  solidworks_start_failed: {
    title: 'SolidWorks did not start.',
    hint: 'Check that SolidWorks and its licence server work for this account. The agent log is %LOCALAPPDATA%\\RagtimeSolidWorks\\logs\\host.log.',
  },
  instance_timeout: {
    title: 'The call timed out.',
    hint: 'Starting SolidWorks takes about 10 seconds and can take longer. Raise Max Timeout or try again.',
  },
  instance_limit: {
    title: 'All instances are busy.',
    hint: 'Raise Max background instances or try again in a moment.',
  },
};
const guidanceAliases: Record<string, string> = {
  ssh_auth_failed: 'ssh_unreachable',
  operation_timeout: 'instance_timeout',
};
export function getSolidworksErrorGuidance(code: string | undefined): {
  title: string;
  hint: string;
} | null {
  if (!code) return null;
  return guidance[guidanceAliases[code] ?? code] ?? null;
}
