import { useState, useEffect, useRef, useCallback } from 'react';
import { AlertTriangle } from 'lucide-react';
import { api } from '@/api';
import { SearchModeField, SearchRebuild, useNewIndexSearch } from './SearchModeField';
import type { DockerContainer, DockerNetwork, DockerSSHConfig } from '@/api';
import type {
  ToolConfig,
  ToolType,
  CreateToolConfigRequest,
  DatabaseDiscoverOption,
  PostgresConnectionConfig,
  MysqlConnectionConfig,
  MssqlConnectionConfig,
  InfluxdbConnectionConfig,
  OdooShellConnectionConfig,
  SSHShellConnectionConfig,
  FilesystemConnectionConfig,
  FilesystemMountType,
  ConnectionConfig,
  MountInfo,
  DirectoryEntry,
  OcrProvider,
  SolidworksPdmConnectionConfig,
  HttpApiConnectionConfig,
  HttpApiFixedSecretField,
  HttpApiSecretField,
  PdmWebhookEnableResponse,
  RemotePairingCreatedResponse,
  RemotePairingResponse,
  SearchMode,
} from '@/types';
import { TOOL_TYPE_INFO, MOUNT_TYPE_INFO, HTTP_API_SECRET_FIELDS } from '@/types';
import { DisabledPopover } from './Popover';
import { Icon, getToolIconType } from './Icon';
import { FileTypeIcon } from '@/components/shared/FileTypeIcon';
import {
  isOcrTargetComplete,
  OcrVectorStoreFields,
  OCR_PROVIDER_LABELS,
} from './OcrVectorStoreFields';
import { FileTypeStatsTable } from './FileTypeStatsTable';
import { SuggestedExclusionsBanner } from './SuggestedExclusionsBanner';
import { WarningsBanner } from './WarningsBanner';
import { ReindexIntervalSelect } from './ReindexIntervalSelect';
import { defaultScheduleStartMinute, defaultScheduleTimezone } from './ScheduleStartTimeInput';
import { PdmWebhookSettings } from './PdmWebhookSettings';
import { DirectoryBrowser } from './DirectoryBrowser';
import { HttpApiConnectionPanel } from './HttpApiConnectionPanel';
import { SERVER_TOOLS_CAPABILITIES, type ToolsPanelCapabilities } from '@/types/toolCapabilities';
import { RemoteClientPairingPanel } from './RemoteClientPairingPanel';
import { SolidWorksHostPanel } from './SolidWorksHostPanel';
import { SolidWorksOptionsPanel } from './SolidWorksOptionsPanel';
import {
  SolidWorksPdmLinkPanel,
  type PdmResolution,
  type PdmTarget,
} from './SolidWorksPdmLinkPanel';
import { SolidWorksPdmReview } from './SolidWorksPdmReview';
import type { RightsState } from '../utils/solidworksPdmRights';
import type { VaultAccessState, WriteCheckState } from '../utils/solidworksPdmAccess';
import {
  findLinkedVaultStatus,
  findMatchingView,
  normalizePdmLinks,
  resolveMachineState,
} from '../utils/solidworksPdmLink';
import { SolidWorksScriptsPanel, SolidWorksScriptsReview } from './SolidWorksScriptsPanel';
import { DEFAULT_PDM_CONNECTION_CONFIG } from './pdm/pdmDefaults';
import { SolidWorksTestResult } from './SolidWorksTestResult';
import {
  SOLIDWORKS_DEFAULT_OPTIONS,
  SOLIDWORKS_DEFAULT_TIMEOUT_SECONDS,
  type SolidworksOptions,
  type SolidworksConnectionConfig,
  type SolidworksHostStatus,
  type SolidworksPdmLinkConfig,
} from '@/api/solidworks';
import type { ToolTestResponse } from '@/types';
import {
  ToolAccessEditor,
  type ToolAccessGroupOption,
  type ToolAccessLevel,
  type ToolAccessPolicy,
  type ToolAccessUserOption,
} from './ToolAccessEditor';
import {
  countEmptyAccessEntries,
  normalizePolicyForCapability,
  stripEmptyAccessEntries,
  toToolAccessGroupOptions,
  toToolAccessUserOptions,
} from '@/utils/toolAccessOptions';

// System mounts to filter out from the "Available Mounts" display
// These are internal container mounts not useful for user filesystem indexing
const SYSTEM_MOUNT_PATTERNS = [
  '/root/.ssh',
  '/docker-scripts',
  '/docker-entrypoint',
  '/ragtime/ragtime',
  '/ragtime/pyproject.toml',
  '/ragtime/prisma',
  '/ragtime/data',
  '/ragtime/scripts',
  '/data',
  '/var/run/docker.sock',
  '/etc/localtime',
  '/etc/timezone',
  '/app/node_modules',
];

function isSystemMount(containerPath: string): boolean {
  return SYSTEM_MOUNT_PATTERNS.some(
    (pattern) => containerPath === pattern || containerPath.startsWith(pattern + '/'),
  );
}

const SQL_TOOLS_HOVER_EXPAND_DELAY_MS = 500;
const HTTP_API_EDIT_LOAD_ERROR = 'Failed to load saved HTTP API credentials.';

function ReadOnlySecurityNotice() {
  return (
    <p className="field-help warning" style={{ color: 'var(--color-warning)' }}>
      Read-only mode is a guardrail, not complete protection. Use least-privileged credentials,
      read-only database roles and transactions, OS/container sandboxing, restricted SSH users,
      timeouts, audit logs, and network boundaries for tools used by agents.
    </p>
  );
}

function getInitialHttpApiConfig(existingTool: ToolConfig | null): HttpApiConnectionConfig {
  if (existingTool?.tool_type !== 'http_api') {
    return { auth_mode: 'none' };
  }

  const existing = existingTool.connection_config as HttpApiConnectionConfig;
  return {
    ...existing,
    auth_mode: existing.auth_mode ?? 'none',
  };
}

function getHttpApiSecretPathSet(
  configuredSecretFields: HttpApiSecretField[],
): Set<HttpApiSecretField> {
  return new Set(configuredSecretFields);
}

function normalizeHttpApiConnectionConfig(
  config: HttpApiConnectionConfig,
  configuredSecretFields: HttpApiSecretField[],
): HttpApiConnectionConfig {
  const secrets = getHttpApiSecretPathSet(configuredSecretFields);
  const hasSavedHeaderSecret = (
    prefix: 'request_headers' | 'token_request_headers',
    name: string,
  ): boolean => {
    const trimmedName = name.trim().toLowerCase();
    if (!trimmedName) {
      return false;
    }
    return configuredSecretFields.some((field) => {
      if (!field.startsWith(`${prefix}.`)) {
        return false;
      }
      return field.slice(prefix.length + 1).toLowerCase() === trimmedName;
    });
  };
  const normalizeHeaderRows = (
    rows: typeof config.request_headers,
    prefix: 'request_headers' | 'token_request_headers',
  ) =>
    (rows ?? [])
      .map((row) => ({
        name: row.name.trim(),
        value: row.value,
      }))
      .filter((row) => row.name || row.value || hasSavedHeaderSecret(prefix, row.name));
  const normalizeBodyFieldRows = (
    rows: typeof config.token_request_fields,
    prefix: 'token_request_fields' | 'request_body_fields',
  ) =>
    (rows ?? [])
      .map((row) => ({
        name: row.name.trim(),
        value: row.value,
        secret: true,
      }))
      .filter(
        (row) =>
          row.name ||
          row.value ||
          (row.secret && secrets.has(`${prefix}.${row.name}` as HttpApiSecretField)),
      );

  if (config.auth_mode === 'headers') {
    return {
      ...config,
      request_headers: normalizeHeaderRows(config.request_headers, 'request_headers'),
      request_body_fields: normalizeBodyFieldRows(
        config.request_body_fields,
        'request_body_fields',
      ),
    };
  }

  if (config.auth_mode === 'token_exchange') {
    return {
      ...config,
      login_method: config.login_method ?? 'POST',
      login_body_format: config.login_body_format ?? 'json',
      token_request_fields: normalizeBodyFieldRows(
        config.token_request_fields,
        'token_request_fields',
      ),
      token_request_headers: normalizeHeaderRows(
        config.token_request_headers,
        'token_request_headers',
      ),
      request_headers: normalizeHeaderRows(config.request_headers, 'request_headers'),
      request_body_fields: normalizeBodyFieldRows(
        config.request_body_fields,
        'request_body_fields',
      ),
      token_response_path: config.token_response_path ?? 'access_token',
      token_expires_in_path: config.token_expires_in_path ?? '',
      token_header_name: config.token_header_name ?? 'Authorization',
      token_prefix: config.token_prefix ?? 'Bearer',
    };
  }

  if (config.auth_mode === 'oauth2') {
    return {
      ...config,
      oauth_flow: config.oauth_flow ?? 'device_code',
      oauth_client_auth_method: config.oauth_client_auth_method ?? 'none',
      oauth_scopes: config.oauth_scopes ?? [],
    };
  }

  return config;
}

// =============================================================================
// Filesystem Browser Component
// =============================================================================

interface FilesystemBrowserProps {
  currentPath: string;
  onSelectPath: (path: string) => void;
  /**
   * When true, guidance/discovery targets the runtime container (User Space
   * live bind mounts). When false (default), it targets the ragtime
   * container (filesystem indexer source paths).
   */
  forUserspaceMount?: boolean;
}

function FilesystemBrowser({
  currentPath,
  onSelectPath,
  forUserspaceMount = false,
}: FilesystemBrowserProps) {
  const [mounts, setMounts] = useState<MountInfo[]>([]);
  const [entries, setEntries] = useState<DirectoryEntry[]>([]);
  const [browsePath, setBrowsePath] = useState<string>('');
  const [pathInput, setPathInput] = useState<string>(''); // User-typed path for filtering
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dockerExample, setDockerExample] = useState<string>('');
  const [showMountGuide, setShowMountGuide] = useState(false);
  const [expandedMount, setExpandedMount] = useState<string | null>(null); // Which mount is being browsed
  const initializedRef = useRef(false);
  const pathInputRef = useRef<HTMLInputElement>(null);

  // Load mounts on first render
  useEffect(() => {
    if (initializedRef.current) return;
    initializedRef.current = true;

    const loadMounts = async () => {
      try {
        const result = await api.discoverMounts(forUserspaceMount ? 'userspace_mount' : 'indexing');
        const userMounts = result.mounts.filter((m) => !isSystemMount(m.container_path));
        setMounts(userMounts);
        setDockerExample(result.docker_compose_example);
        // If editing with existing path, expand that mount
        if (currentPath) {
          const matchingMount = userMounts.find((m) => currentPath.startsWith(m.container_path));
          if (matchingMount) {
            setExpandedMount(matchingMount.container_path);
            setBrowsePath(currentPath);
            setPathInput(''); // Filter starts empty
          }
        }
      } catch (err) {
        console.error('Failed to discover mounts:', err);
      }
    };
    loadMounts();
  }, [currentPath, forUserspaceMount]);

  // Browse current path when expanded
  const browseCurrent = useCallback(async () => {
    if (!browsePath || !expandedMount) return;
    setLoading(true);
    setError(null);
    try {
      const result = await api.browseFilesystem(browsePath);
      if (result.error) {
        setError(result.error);
        setEntries([]);
      } else {
        const filteredEntries = result.entries.filter((e) => !isSystemMount(e.path));
        setEntries(filteredEntries);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Browse failed');
    } finally {
      setLoading(false);
    }
  }, [browsePath, expandedMount]);

  useEffect(() => {
    browseCurrent();
  }, [browseCurrent]);

  // Helper to get relative path from mount
  const getRelativePath = (fullPath: string, mountPath: string): string => {
    if (fullPath === mountPath) return '';
    return fullPath.slice(mountPath.length).replace(/^\//, '');
  };

  const handleExpandMount = (mountPath: string) => {
    if (expandedMount === mountPath) {
      setExpandedMount(null); // Collapse if clicking same mount
    } else {
      setExpandedMount(mountPath);
      setBrowsePath(mountPath);
      setPathInput(''); // Start with empty relative path
    }
  };

  const handleNavigate = (path: string) => {
    setBrowsePath(path);
    setPathInput(''); // Clear filter when navigating
  };

  // Handle filter input changes - navigate when "/" is typed after a matching dir
  const handleFilterChange = async (value: string) => {
    // Check if user typed a "/" which means they want to navigate into a dir
    if (value.endsWith('/')) {
      const dirName = value.slice(0, -1); // Remove trailing slash
      const matchingDir = entries.find(
        (e) => e.is_dir && e.name.toLowerCase() === dirName.toLowerCase(),
      );
      if (matchingDir) {
        // Navigate into the directory
        setBrowsePath(matchingDir.path);
        setPathInput(''); // Clear filter for new directory
        return;
      }
    }

    // Check for path segments - if there's a "/" in the middle, navigate through
    if (value.includes('/')) {
      const segments = value.split('/');
      const firstSegment = segments[0];
      const restOfPath = segments.slice(1).join('/');

      const matchingDir = entries.find(
        (e) => e.is_dir && e.name.toLowerCase() === firstSegment.toLowerCase(),
      );
      if (matchingDir) {
        // Navigate into first segment and set remaining as filter
        setBrowsePath(matchingDir.path);
        setPathInput(restOfPath);
        return;
      }
    }

    setPathInput(value);
  };

  // Filter entries based on current input (only the part before any "/")
  const filterText = pathInput.split('/')[0];
  const filteredEntries = entries.filter((e) => {
    if (!filterText) return true;
    return e.name.toLowerCase().startsWith(filterText.toLowerCase());
  });

  // Handle Enter key to navigate to first matching directory
  const handlePathInputKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      const firstDir = filteredEntries.find((e) => e.is_dir);
      if (firstDir) {
        handleNavigate(firstDir.path);
      }
    }
  };

  const handleGoUp = () => {
    const parts = browsePath.split('/').filter(Boolean);
    if (parts.length > 1) {
      parts.pop();
      const newPath = '/' + parts.join('/');
      // Don't go above the mount point
      if (
        expandedMount &&
        newPath.startsWith(
          expandedMount.replace(/\/$/, '').split('/').slice(0, -1).join('/') || '/',
        )
      ) {
        setBrowsePath(newPath);
        setPathInput(''); // Clear filter when navigating
      }
    }
  };

  const handleSelect = (path: string) => {
    onSelectPath(path);
    setExpandedMount(null); // Collapse after selection
  };

  // If we have a selection, show compact view
  if (currentPath && !expandedMount && !showMountGuide) {
    return (
      <div className="filesystem-browser">
        <div className="selected-path-display">
          <span className="selected-label">Path:</span>
          <span className="selected-value">{currentPath}</span>
          <button
            type="button"
            className="btn btn-sm btn-secondary"
            onClick={() => {
              const matchingMount = mounts.find((m) => currentPath.startsWith(m.container_path));
              if (matchingMount) {
                setExpandedMount(matchingMount.container_path);
                setBrowsePath(currentPath);
              } else if (mounts.length > 0) {
                setExpandedMount(mounts[0].container_path);
                setBrowsePath(mounts[0].container_path);
              }
            }}
          >
            Change
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="filesystem-browser">
      {/* Header with guide link */}
      <div className="mounts-header">
        <span className="mounts-title">
          {forUserspaceMount
            ? 'Select a mount on the runtime container:'
            : 'Select a mount on the ragtime container:'}
        </span>
        <button
          type="button"
          className="btn-link"
          onClick={() => setShowMountGuide(!showMountGuide)}
        >
          {showMountGuide ? 'Back to Mounts' : 'How to Add a Mount'}
        </button>
      </div>

      {/* Mount Guide */}
      {showMountGuide && (
        <div className="mount-guide">
          <h4>
            {forUserspaceMount ? 'How to Add a User Space Mount' : 'How to Add a Volume Mount'}
          </h4>
          {forUserspaceMount ? (
            <p className="field-help">
              User Space live mounts are bind-mounted inside the <code>runtime</code> container. You
              only need to expose the volume on the <code>runtime</code> service—the ragtime
              container does not need to see this path for User Space workspaces.
            </p>
          ) : (
            <p className="field-help">
              Filesystem indexer source paths must be visible to the <code>ragtime</code> container.
              If this mount source will also be attached to a User Space workspace, add the same
              volume to the <code>runtime</code> service as well.
            </p>
          )}
          <pre className="code-block">{dockerExample}</pre>
          <p className="field-help">
            After modifying docker-compose.yml, restart the container with:
            <code>
              {forUserspaceMount
                ? 'docker compose -f docker/docker-compose.dev.yml restart runtime'
                : 'docker compose -f docker/docker-compose.dev.yml restart ragtime'}
            </code>
          </p>
        </div>
      )}

      {/* Mount list with expandable browser */}
      {!showMountGuide && mounts.length > 0 && (
        <div className="mounts-accordion">
          {mounts.map((mount, i) => (
            <div
              key={i}
              className={`mount-item ${expandedMount === mount.container_path ? 'expanded' : ''}`}
            >
              <button
                type="button"
                className="mount-header"
                onClick={() => handleExpandMount(mount.container_path)}
              >
                <span className="mount-icon">
                  {expandedMount === mount.container_path ? '▼' : '▶'}
                </span>
                <span className="mount-path">{mount.container_path}</span>
                {mount.read_only && <span className="ro-badge">Read Only</span>}
                {currentPath?.startsWith(mount.container_path) && (
                  <span className="current-badge">Current</span>
                )}
              </button>

              {/* Expanded browser for this mount */}
              {expandedMount === mount.container_path && (
                <div className="mount-browser">
                  <div className="browser-header">
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={handleGoUp}
                      disabled={browsePath === mount.container_path || loading}
                    >
                      ..
                    </button>
                    <div className="browser-path-wrapper">
                      {browsePath !== mount.container_path &&
                        (() => {
                          const relativePath = getRelativePath(browsePath, mount.container_path);
                          const segments = relativePath.split('/').filter(Boolean);
                          return (
                            <span className="browser-path-breadcrumbs">
                              {segments.map((segment, idx) => {
                                // Build the path up to this segment
                                const pathToSegment =
                                  mount.container_path + '/' + segments.slice(0, idx + 1).join('/');
                                return (
                                  <span key={idx} className="breadcrumb-segment">
                                    <button
                                      type="button"
                                      className="breadcrumb-btn"
                                      onClick={() => handleNavigate(pathToSegment)}
                                    >
                                      {segment}
                                    </button>
                                    <span className="breadcrumb-sep">/</span>
                                  </span>
                                );
                              })}
                            </span>
                          );
                        })()}
                      <input
                        ref={pathInputRef}
                        type="text"
                        className="browser-path-input"
                        value={pathInput}
                        onChange={(e) => handleFilterChange(e.target.value)}
                        onKeyDown={handlePathInputKeyDown}
                        placeholder="Filter..."
                      />
                    </div>
                    <button
                      type="button"
                      className="btn btn-sm btn-primary"
                      onClick={() => handleSelect(browsePath)}
                    >
                      Select
                    </button>
                  </div>

                  {error && <div className="browser-error">{error}</div>}

                  {loading ? (
                    <div className="browser-loading">Loading...</div>
                  ) : (
                    <div className="browser-entries">
                      {filteredEntries
                        .filter((e) => e.is_dir)
                        .map((entry) => (
                          <button
                            key={entry.path}
                            type="button"
                            className="browser-entry"
                            onClick={() => handleNavigate(entry.path)}
                          >
                            <span className="entry-icon">
                              <Icon name="folder" size={16} />
                            </span>
                            <span className="entry-name">{entry.name}</span>
                          </button>
                        ))}
                      {filteredEntries
                        .filter((e) => !e.is_dir)
                        .slice(0, 3)
                        .map((entry) => (
                          <div key={entry.path} className="browser-entry file">
                            <span className="entry-icon">
                              <FileTypeIcon path={entry.name} size={16} />
                            </span>
                            <span className="entry-name">{entry.name}</span>
                          </div>
                        ))}
                      {filteredEntries.filter((e) => !e.is_dir).length > 3 && (
                        <div className="browser-more">
                          +{filteredEntries.filter((e) => !e.is_dir).length - 3} more files
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>
          ))}
        </div>
      )}

      {/* No mounts warning */}
      {!showMountGuide && mounts.length === 0 && (
        <div className="no-mounts-warning">
          <p>
            No Docker volumes found. Add a volume mount to your docker-compose.yml to index files.
          </p>
          <button
            type="button"
            className="btn btn-sm btn-secondary"
            onClick={() => setShowMountGuide(true)}
          >
            Show Mount Guide
          </button>
        </div>
      )}
    </div>
  );
}

// =============================================================================
// SSH Filesystem Browser Component
// =============================================================================

interface SSHFilesystemBrowserProps {
  currentPath: string;
  onSelectPath: (path: string) => void;
  sshConfig: SSHShellConnectionConfig;
  rootPath?: string;
}

function SSHFilesystemBrowser({
  currentPath,
  onSelectPath,
  sshConfig,
  rootPath,
}: SSHFilesystemBrowserProps) {
  const normalizePath = (value: string): string => {
    const normalizedParts: string[] = [];
    for (const part of (value || '/').replace(/\\/g, '/').split('/')) {
      if (!part || part === '.') continue;
      if (part === '..') {
        normalizedParts.pop();
        continue;
      }
      normalizedParts.push(part);
    }
    return '/' + normalizedParts.join('/');
  };

  const normalizedRootPath = rootPath ? normalizePath(rootPath) : null;
  const isRestrictedToRoot = Boolean(normalizedRootPath && normalizedRootPath !== '/');
  const clampToRootPath = (value: string): string => {
    const normalized = normalizePath(value || normalizedRootPath || '/');
    if (!normalizedRootPath || normalizedRootPath === '/') {
      return normalized;
    }
    if (normalized === normalizedRootPath || normalized.startsWith(`${normalizedRootPath}/`)) {
      return normalized;
    }
    return normalizedRootPath;
  };

  const [entries, setEntries] = useState<DirectoryEntry[]>([]);
  const [browsePath, setBrowsePath] = useState<string>(
    clampToRootPath(currentPath || normalizedRootPath || '/'),
  );
  const [pathInput, setPathInput] = useState<string>('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [isExpanded, setIsExpanded] = useState(
    !currentPath || currentPath === '/' || currentPath === normalizedRootPath,
  ); // Start expanded if no selection

  useEffect(() => {
    setBrowsePath(clampToRootPath(currentPath || normalizedRootPath || '/'));
    // eslint-disable-next-line react-hooks/exhaustive-deps -- effect intentionally reacts only to path changes, not clampToRootPath identity
  }, [currentPath, normalizedRootPath]);

  const browseCurrent = useCallback(async () => {
    if (!browsePath) return;
    setLoading(true);
    setError(null);
    try {
      const result = await api.browseSSHFilesystem(sshConfig, browsePath);
      if (result.error) {
        setError(result.error);
        setEntries([]);
      } else {
        setEntries(result.entries || []);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Browse failed');
    } finally {
      setLoading(false);
    }
  }, [browsePath, sshConfig]);

  useEffect(() => {
    browseCurrent();
  }, [browseCurrent]);

  const handleNavigate = (path: string) => {
    setBrowsePath(clampToRootPath(path || normalizedRootPath || '/'));
    setPathInput(''); // Clear filter when navigating
  };

  const handleGoUp = () => {
    if (!browsePath || browsePath === '/' || browsePath === normalizedRootPath) return;
    const parts = browsePath.split('/').filter(Boolean);
    parts.pop();
    const newPath = '/' + parts.join('/') || '/';
    setBrowsePath(clampToRootPath(newPath));
    setPathInput('');
  };

  const handleSelect = (path: string) => {
    onSelectPath(path);
    setIsExpanded(false); // Collapse after selection
  };

  // Filter entries based on input
  const filterText = pathInput.split('/')[0];
  const filteredEntries = entries.filter((e) => {
    if (!filterText) return true;
    return e.name.toLowerCase().startsWith(filterText.toLowerCase());
  });

  // Handle filter changes and implicit navigation when typing "dir/"
  const handleFilterChange = (value: string) => {
    if (value.endsWith('/')) {
      const dirName = value.slice(0, -1);
      const matchingDir = entries.find(
        (e) => e.is_dir && e.name.toLowerCase() === dirName.toLowerCase(),
      );
      if (matchingDir) {
        handleNavigate(matchingDir.path);
        return;
      }
    }
    if (value.includes('/')) {
      const segments = value.split('/');
      const first = segments[0];
      const matchingDir = entries.find(
        (e) => e.is_dir && e.name.toLowerCase() === first.toLowerCase(),
      );
      if (matchingDir) {
        handleNavigate(matchingDir.path);
        return;
      }
    }
    setPathInput(value);
  };

  const handlePathInputKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      const firstDir = filteredEntries.find((e) => e.is_dir);
      if (firstDir) {
        handleNavigate(firstDir.path);
      }
    }
  };

  // Get path segments for breadcrumbs
  const relativeBrowsePath = isRestrictedToRoot
    ? browsePath.slice((normalizedRootPath || '').length)
    : browsePath;
  const segments = relativeBrowsePath.split('/').filter(Boolean);
  const breadcrumbRootLabel = normalizedRootPath || '/';

  // Display path for the accordion header
  const displayPath = currentPath && currentPath !== '/' ? currentPath : browsePath;

  return (
    <div className="filesystem-browser">
      <div className="mounts-accordion">
        <div className={`mount-item ${isExpanded ? 'expanded' : ''}`}>
          <button
            type="button"
            className="mount-header"
            onClick={() => {
              if (!isExpanded) {
                setBrowsePath(currentPath || '/');
              }
              setIsExpanded(!isExpanded);
            }}
          >
            <span className="mount-icon">{isExpanded ? '▼' : '▶'}</span>
            <span className="mount-path">{displayPath}</span>
            {currentPath && <span className="current-badge">Selected</span>}
          </button>

          {/* Expanded browser */}
          {isExpanded && (
            <div className="mount-browser">
              <div className="browser-header">
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={handleGoUp}
                  disabled={browsePath === '/' || browsePath === normalizedRootPath || loading}
                >
                  ..
                </button>
                <div className="browser-path-wrapper">
                  <span className="browser-path-breadcrumbs">
                    <span className="breadcrumb-segment">
                      <button
                        type="button"
                        className="breadcrumb-btn"
                        onClick={() => handleNavigate(normalizedRootPath || '/')}
                      >
                        {breadcrumbRootLabel}
                      </button>
                    </span>
                    {segments.map((segment, idx) => {
                      const pathToSegment = isRestrictedToRoot
                        ? `${normalizedRootPath}/${segments.slice(0, idx + 1).join('/')}`
                        : '/' + segments.slice(0, idx + 1).join('/');
                      const isLast = idx === segments.length - 1;
                      return (
                        <span key={idx} className="breadcrumb-segment">
                          <button
                            type="button"
                            className="breadcrumb-btn"
                            onClick={() => handleNavigate(pathToSegment)}
                          >
                            {segment}
                          </button>
                          {!isLast && <span className="breadcrumb-sep">/</span>}
                        </span>
                      );
                    })}
                  </span>
                  <input
                    type="text"
                    className="browser-path-input"
                    value={pathInput}
                    onChange={(e) => handleFilterChange(e.target.value)}
                    onKeyDown={handlePathInputKeyDown}
                    placeholder="Filter..."
                  />
                </div>
                <button
                  type="button"
                  className="btn btn-sm btn-primary"
                  onClick={() => handleSelect(browsePath)}
                  disabled={loading}
                >
                  Select
                </button>
              </div>

              {error && <div className="browser-error">{error}</div>}

              {loading ? (
                <div className="browser-loading">Loading...</div>
              ) : (
                <div className="browser-entries">
                  {filteredEntries
                    .filter((e) => e.is_dir)
                    .map((entry) => (
                      <button
                        key={entry.path}
                        type="button"
                        className="browser-entry"
                        onClick={() => handleNavigate(entry.path)}
                      >
                        <span className="entry-icon">
                          <Icon name="folder" size={16} />
                        </span>
                        <span className="entry-name">{entry.name}</span>
                      </button>
                    ))}
                  {filteredEntries.length === 0 && !loading && (
                    <div className="browser-empty">Empty directory</div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

// =============================================================================
// NFS Browser Component
// =============================================================================

interface NFSBrowserProps {
  host: string;
  selectedExport: string;
  selectedPath: string;
  onHostChange: (host: string) => void;
  onSelectPath: (exportPath: string, relativePath: string) => void;
}

function NFSBrowser({
  host,
  selectedExport,
  selectedPath,
  onHostChange,
  onSelectPath,
}: NFSBrowserProps) {
  const [exports, setExports] = useState<import('@/types').NFSExport[]>([]);
  const [entries, setEntries] = useState<DirectoryEntry[]>([]);
  const [discovering, setDiscovering] = useState(false);
  const [browsing, setBrowsing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [browseError, setBrowseError] = useState<string | null>(null);
  const [expandedExport, setExpandedExport] = useState<string | null>(null);
  const [browsePath, setBrowsePath] = useState<string>('');
  const [manualPath, setManualPath] = useState<string>('');
  const [hostInput, setHostInput] = useState(host || '');

  // Discover exports when host changes
  const handleDiscover = async () => {
    if (!hostInput.trim()) return;
    setDiscovering(true);
    setError(null);
    setExports([]);

    try {
      const result = await api.discoverNfsExports(hostInput.trim());
      if (result.success) {
        setExports(result.exports);
        onHostChange(hostInput.trim());
        if (result.exports.length === 0) {
          setError('No exports found on this server');
        }
      } else {
        setError(result.error || 'Discovery failed');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Discovery failed');
    } finally {
      setDiscovering(false);
    }
  };

  // Browse export contents
  const browseExport = useCallback(
    async (exportPath: string, path: string = '') => {
      if (!host) return;
      setBrowsing(true);
      setBrowseError(null);

      try {
        const result = await api.browseNfsExport(host, exportPath, path);
        if (result.error) {
          // Allow manual path entry on any browse error
          setBrowseError(result.error);
          setEntries([]);
        } else {
          setEntries(result.entries);
          setBrowseError(null);
        }
      } catch (err) {
        setBrowseError(err instanceof Error ? err.message : 'Browse failed');
      } finally {
        setBrowsing(false);
      }
    },
    [host],
  );

  const handleExpandExport = (exportPath: string) => {
    if (expandedExport === exportPath) {
      setExpandedExport(null);
    } else {
      setExpandedExport(exportPath);
      setBrowsePath('');
      browseExport(exportPath, '');
    }
  };

  const handleNavigate = (path: string) => {
    setBrowsePath(path);
    if (expandedExport) {
      browseExport(expandedExport, path);
    }
  };

  const handleGoUp = () => {
    const parts = browsePath.split('/').filter(Boolean);
    if (parts.length > 0) {
      parts.pop();
      const newPath = parts.join('/');
      handleNavigate(newPath);
    }
  };

  const handleSelect = () => {
    if (expandedExport) {
      onSelectPath(expandedExport, browsePath);
    }
  };

  // Show compact view if already selected
  if (selectedExport && !expandedExport) {
    return (
      <div className="filesystem-browser">
        <div className="selected-path-display">
          <span className="selected-label">NFS:</span>
          <span className="selected-value">
            {host}:{selectedExport}
            {selectedPath ? `/${selectedPath}` : ''}
          </span>
          <button
            type="button"
            className="btn btn-sm btn-secondary"
            onClick={() => {
              setExpandedExport(selectedExport);
              setBrowsePath(selectedPath);
              browseExport(selectedExport, selectedPath);
            }}
          >
            Change
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="filesystem-browser">
      {/* Host input */}
      <div className="connection-test-row" style={{ marginBottom: '1rem' }}>
        <input
          type="text"
          value={hostInput}
          onChange={(e) => setHostInput(e.target.value)}
          placeholder="nfs-server.local"
          onKeyDown={(e) => e.key === 'Enter' && handleDiscover()}
        />
        <button
          type="button"
          className="btn btn-secondary"
          onClick={handleDiscover}
          disabled={discovering || !hostInput.trim()}
        >
          {discovering ? 'Discovering...' : 'Discover Exports'}
        </button>
      </div>

      {error && <div className="browser-error">{error}</div>}

      {/* Export list */}
      {exports.length > 0 && (
        <div className="mounts-accordion">
          {exports.map((exp, i) => (
            <div
              key={i}
              className={`mount-item ${expandedExport === exp.export_path ? 'expanded' : ''}`}
            >
              <button
                type="button"
                className="mount-header"
                onClick={() => handleExpandExport(exp.export_path)}
              >
                <span className="mount-icon">{expandedExport === exp.export_path ? '▼' : '▶'}</span>
                <span className="mount-path">{exp.export_path}</span>
                <span className="export-hosts">{exp.allowed_hosts}</span>
              </button>

              {expandedExport === exp.export_path && (
                <div className="mount-browser">
                  {browseError ? (
                    <div className="manual-path-entry">
                      <div className="browser-warning" style={{ marginBottom: '0.75rem' }}>
                        {browseError}
                      </div>
                      <div className="connection-test-row">
                        <input
                          type="text"
                          value={manualPath}
                          onChange={(e) => setManualPath(e.target.value)}
                          placeholder="/ or /subdir/path"
                          style={{ flex: 1 }}
                        />
                        <button
                          type="button"
                          className="btn btn-sm btn-primary"
                          onClick={() =>
                            onSelectPath(exp.export_path, manualPath.replace(/^\/+/, ''))
                          }
                        >
                          Select Path
                        </button>
                      </div>
                    </div>
                  ) : (
                    <DirectoryBrowser
                      currentPath={browsePath}
                      entries={entries}
                      loading={browsing}
                      error={browseError}
                      onNavigate={handleNavigate}
                      onGoUp={handleGoUp}
                      onSelect={handleSelect}
                    />
                  )}
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

// =============================================================================
// SMB Browser Component
// =============================================================================

interface SMBBrowserProps {
  host: string;
  user: string;
  password: string;
  domain: string;
  selectedShare: string;
  selectedPath: string;
  onHostChange: (host: string) => void;
  onCredentialsChange: (user: string, password: string, domain: string) => void;
  onSelectPath: (share: string, relativePath: string) => void;
}

function SMBBrowser({
  host,
  user,
  password,
  domain,
  selectedShare,
  selectedPath,
  onHostChange,
  onCredentialsChange,
  onSelectPath,
}: SMBBrowserProps) {
  const [shares, setShares] = useState<import('@/types').SMBShare[]>([]);
  const [entries, setEntries] = useState<DirectoryEntry[]>([]);
  const [discovering, setDiscovering] = useState(false);
  const [browsing, setBrowsing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [expandedShare, setExpandedShare] = useState<string | null>(null);
  const [browsePath, setBrowsePath] = useState<string>('');

  const [hostInput, setHostInput] = useState(host || '');
  const [userInput, setUserInput] = useState(user || '');
  const [passwordInput, setPasswordInput] = useState(password || '');
  const [domainInput, setDomainInput] = useState(domain || '');

  // Discover shares
  const handleDiscover = async () => {
    if (!hostInput.trim()) return;
    setDiscovering(true);
    setError(null);
    setShares([]);

    try {
      const result = await api.discoverSmbShares(
        hostInput.trim(),
        userInput,
        passwordInput,
        domainInput,
      );
      if (result.success) {
        setShares(result.shares);
        onHostChange(hostInput.trim());
        onCredentialsChange(userInput, passwordInput, domainInput);
        if (result.shares.length === 0) {
          setError('No shares found (or no access with provided credentials)');
        }
      } else {
        setError(result.error || 'Discovery failed');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Discovery failed');
    } finally {
      setDiscovering(false);
    }
  };

  // Browse share contents - use local state for fresh values after discovery
  const browseShare = useCallback(
    async (shareName: string, path: string = '') => {
      const currentHost = hostInput.trim() || host;
      if (!currentHost) return;
      setBrowsing(true);
      setError(null);

      try {
        const result = await api.browseSmbShare(
          currentHost,
          shareName,
          path,
          userInput || user,
          passwordInput || password,
          domainInput || domain,
        );
        if (result.error) {
          setError(result.error);
          setEntries([]);
        } else {
          setEntries(result.entries);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Browse failed');
      } finally {
        setBrowsing(false);
      }
    },
    [host, user, password, domain, hostInput, userInput, passwordInput, domainInput],
  );

  const handleExpandShare = (shareName: string) => {
    if (expandedShare === shareName) {
      setExpandedShare(null);
    } else {
      setExpandedShare(shareName);
      setBrowsePath('');
      browseShare(shareName, '');
    }
  };

  const handleNavigate = (path: string) => {
    setBrowsePath(path);
    if (expandedShare) {
      browseShare(expandedShare, path);
    }
  };

  const handleGoUp = () => {
    const parts = browsePath.split('/').filter(Boolean);
    if (parts.length > 0) {
      parts.pop();
      const newPath = parts.join('/');
      handleNavigate(newPath);
    }
  };

  const handleSelect = (path: string) => {
    if (expandedShare) {
      onSelectPath(expandedShare, path);
      // Collapse the browser to show compact view
      setExpandedShare(null);
    }
  };

  // Compact view if already selected
  if (selectedShare && !expandedShare) {
    return (
      <div className="filesystem-browser">
        <div className="selected-path-display">
          <span className="selected-label">SMB:</span>
          <span className="selected-value">
            //{host}/{selectedShare}
            {selectedPath ? `/${selectedPath}` : ''}
          </span>
          <button
            type="button"
            className="btn btn-sm btn-secondary"
            onClick={() => {
              setExpandedShare(selectedShare);
              setBrowsePath(selectedPath);
              browseShare(selectedShare, selectedPath);
            }}
          >
            Change
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="filesystem-browser">
      {/* Connection inputs - Row 1: Host, Username */}
      <div className="form-row" style={{ marginBottom: '0.5rem' }}>
        <div className="form-group" style={{ flex: 2, marginBottom: 0 }}>
          <input
            type="text"
            value={hostInput}
            onChange={(e) => setHostInput(e.target.value)}
            placeholder="fileserver.local"
          />
        </div>
        <div className="form-group" style={{ flex: 1, marginBottom: 0 }}>
          <input
            type="text"
            value={userInput}
            onChange={(e) => setUserInput(e.target.value)}
            placeholder="Username"
          />
        </div>
      </div>
      {/* Row 2: Password, Domain */}
      <div className="form-row" style={{ marginBottom: '0.5rem' }}>
        <div className="form-group" style={{ flex: 1, marginBottom: 0 }}>
          <input
            type="password"
            value={passwordInput}
            onChange={(e) => setPasswordInput(e.target.value)}
            placeholder="Password"
          />
        </div>
        <div className="form-group" style={{ flex: 1, marginBottom: 0 }}>
          <input
            type="text"
            value={domainInput}
            onChange={(e) => setDomainInput(e.target.value)}
            placeholder="Domain (optional)"
          />
        </div>
      </div>
      {/* Row 3: Discover button */}
      <div style={{ marginBottom: '1rem' }}>
        <button
          type="button"
          className="btn btn-secondary"
          onClick={handleDiscover}
          disabled={discovering || !hostInput.trim()}
        >
          {discovering ? 'Discovering...' : 'Discover Shares'}
        </button>
      </div>

      {error && <div className="browser-error">{error}</div>}

      {/* Share list */}
      {shares.length > 0 && (
        <div className="mounts-accordion">
          {shares.map((share, i) => (
            <div key={i} className={`mount-item ${expandedShare === share.name ? 'expanded' : ''}`}>
              <button
                type="button"
                className="mount-header"
                onClick={() => handleExpandShare(share.name)}
              >
                <span className="mount-icon">{expandedShare === share.name ? '▼' : '▶'}</span>
                <span className="mount-path">{share.name}</span>
                {share.comment && <span className="share-comment">{share.comment}</span>}
              </button>

              {expandedShare === share.name && (
                <DirectoryBrowser
                  currentPath={browsePath}
                  entries={entries}
                  loading={browsing}
                  error={error}
                  onNavigate={handleNavigate}
                  onGoUp={handleGoUp}
                  onSelect={handleSelect}
                />
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

// =============================================================================
// Shared Docker connection panel props
// =============================================================================

interface DockerConnectionPanelProps {
  // State
  dockerContainers: DockerContainer[];
  dockerNetworks: DockerNetwork[];
  currentNetwork: string | null;
  currentContainer: string | null;
  loadingDocker: boolean;
  connectingNetwork: boolean;
  // Current values
  selectedNetwork: string;
  selectedContainer: string;
  // Handlers
  onDiscoverDocker: () => void;
  onConnectNetwork: (e: React.MouseEvent, networkName: string) => void;
  onNetworkChange: (network: string) => void;
  onContainerChange: (container: string) => void;
  // Configuration
  containerFilter?: (container: DockerContainer) => boolean;
  containerLabel?: (container: DockerContainer) => string;
  containerCountLabel: string;
  containerHelpText: string;
  fallbackPlaceholder: string;
  remoteDocker?: boolean;
}

function isInfrastructureDockerContainer(container: DockerContainer): boolean {
  const text = `${container.name} ${container.image}`.toLowerCase();
  return ['postgres', 'mysql', 'mariadb', 'redis', 'traefik', 'nginx', 'caddy'].some((marker) =>
    text.includes(marker),
  );
}

// Reusable Docker connection panel component
function DockerConnectionPanel({
  dockerContainers,
  dockerNetworks,
  currentNetwork,
  currentContainer,
  loadingDocker,
  connectingNetwork,
  selectedNetwork,
  selectedContainer,
  onDiscoverDocker,
  onConnectNetwork,
  onNetworkChange,
  onContainerChange,
  containerFilter = () => true,
  containerLabel = (c) => c.name,
  containerCountLabel,
  containerHelpText,
  fallbackPlaceholder,
  remoteDocker = false,
}: DockerConnectionPanelProps) {
  const filteredContainers = dockerContainers.filter(containerFilter);
  const networkContainers = dockerContainers.filter(
    (c) => currentNetwork && c.networks.includes(currentNetwork) && c.name !== currentContainer,
  );
  const selectableContainers = remoteDocker
    ? filteredContainers.filter((c) => !selectedNetwork || c.networks.includes(selectedNetwork))
    : networkContainers;

  return (
    <>
      <div
        className="form-row-3"
        style={{
          display: 'grid',
          gridTemplateColumns: 'auto 1fr 1fr',
          gap: '1rem',
          alignItems: 'flex-start',
        }}
      >
        {/* Discover Docker button */}
        <div className="form-group" style={{ marginBottom: 0 }}>
          <label>Docker Environment</label>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={onDiscoverDocker}
            disabled={loadingDocker}
            style={{ width: '100%' }}
          >
            {loadingDocker ? 'Scanning...' : dockerContainers.length > 0 ? 'Refresh' : 'Discover'}
          </button>
        </div>

        {/* Network selection (after discovery) */}
        {dockerNetworks.length > 0 && (
          <div className="form-group" style={{ marginBottom: 0 }}>
            <label>Docker Network</label>
            <div style={{ display: 'flex', gap: '0.5rem' }}>
              <select
                value={selectedNetwork}
                onChange={(e) => onNetworkChange(e.target.value)}
                style={{ flex: 1 }}
              >
                <option value="">Select network...</option>
                {dockerNetworks.map((n) => (
                  <option key={n.name} value={n.name}>
                    {n.name} ({n.containers.length})
                    {n.name === currentNetwork ? ' - connected' : ''}
                  </option>
                ))}
              </select>
              {!remoteDocker && selectedNetwork && selectedNetwork !== currentNetwork && (
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={(e) => onConnectNetwork(e, selectedNetwork)}
                  disabled={connectingNetwork}
                >
                  {connectingNetwork ? '...' : 'Connect'}
                </button>
              )}
            </div>
          </div>
        )}

        {/* Container selection (after connected) */}
        {(currentNetwork || remoteDocker) && (
          <div className="form-group" style={{ marginBottom: 0 }}>
            <label>Container Name</label>
            {selectableContainers.length > 0 ? (
              <select value={selectedContainer} onChange={(e) => onContainerChange(e.target.value)}>
                <option value="">Select container...</option>
                {selectableContainers.map((c) => (
                  <option key={c.name} value={c.name}>
                    {containerLabel(c)}
                  </option>
                ))}
              </select>
            ) : (
              <input
                type="text"
                value={selectedContainer}
                onChange={(e) => onContainerChange(e.target.value)}
                placeholder="No containers found on this network"
              />
            )}
          </div>
        )}

        {/* Fallback: Manual container name if no networks discovered */}
        {dockerNetworks.length === 0 && !remoteDocker && (
          <div className="form-group" style={{ marginBottom: 0 }}>
            <label>Container Name</label>
            <input
              type="text"
              value={selectedContainer}
              onChange={(e) => onContainerChange(e.target.value)}
              placeholder={fallbackPlaceholder}
            />
          </div>
        )}
      </div>

      {/* Help text below the row */}
      <div className="field-help" style={{ marginTop: '0.5rem', marginBottom: '1rem' }}>
        {dockerNetworks.length === 0 && !remoteDocker ? (
          <>Enter the Docker container name manually, or click Discover to find containers.</>
        ) : (
          <>
            {dockerContainers.length > 0
              ? `Found ${filteredContainers.length} ${containerCountLabel} across ${dockerNetworks.length} network(s). `
              : `Scan for Docker containers running ${containerCountLabel.replace(/\(s\)$/, '')}. `}
            {currentNetwork
              ? `Connected to ${currentNetwork}. `
              : remoteDocker
                ? 'Remote Docker networks are shown for context only. '
                : 'Select a network and click Connect to access containers. '}
            {containerHelpText}
          </>
        )}
      </div>
    </>
  );
}

// =============================================================================
// Reusable SSH Authentication Panel
// =============================================================================

interface SSHAuthConfig {
  host: string;
  port: number;
  user: string;
  key_path?: string;
  key_content?: string;
  public_key?: string;
  key_passphrase?: string;
  password?: string;
}

type SSHAuthMode = 'generate' | 'upload' | 'path' | 'password';

// -----------------------------------------------------------------------------
// Helper components to reduce duplication within SSHAuthPanel
// -----------------------------------------------------------------------------

/** SSH Password field for key-based auth modes (servers requiring both key + password) */
function SSHKeyPasswordField({
  password,
  onChange,
}: {
  password: string;
  onChange: (password: string) => void;
}) {
  return (
    <div className="form-group" style={{ marginTop: '1rem' }}>
      <label>SSH Password (optional)</label>
      <input
        type="password"
        value={password}
        onChange={(e) => onChange(e.target.value)}
        placeholder="Leave blank if not required"
      />
      <p className="field-help">
        Some servers require both SSH key and password. Fill in both if needed.
      </p>
    </div>
  );
}

/** Key passphrase field with configurable help text */
function KeyPassphraseField({
  passphrase,
  onChange,
  helpText,
  placeholder = 'Leave blank if key is not encrypted',
  style,
}: {
  passphrase: string;
  onChange: (passphrase: string) => void;
  helpText: React.ReactNode;
  placeholder?: string;
  style?: React.CSSProperties;
}) {
  return (
    <div className="form-group" style={style}>
      <label>Key Passphrase (optional)</label>
      <input
        type="password"
        value={passphrase}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
      />
      <p className="field-help">{helpText}</p>
    </div>
  );
}

/** Public key display with copy button */
function PublicKeyDisplay({
  publicKey,
  keyCopied,
  onCopyPublicKey,
  rows = 3,
  label = 'Public Key (add to remote server):',
}: {
  publicKey: string;
  keyCopied: boolean;
  onCopyPublicKey: () => void;
  rows?: number;
  label?: string;
}) {
  return (
    <div className="public-key-display" style={{ marginTop: '1rem' }}>
      <label>{label}</label>
      <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'flex-start' }}>
        <textarea
          readOnly
          value={publicKey}
          rows={rows}
          style={{ flex: 1, fontFamily: 'var(--font-mono)', fontSize: '0.8rem' }}
        />
        <button
          type="button"
          className={`btn ${keyCopied ? 'btn-success' : 'btn-secondary'}`}
          onClick={onCopyPublicKey}
          title="Copy to clipboard"
          style={
            keyCopied
              ? {
                  backgroundColor: 'var(--color-success)',
                  borderColor: 'var(--color-success)',
                  color: '#fff',
                }
              : undefined
          }
        >
          {keyCopied ? (
            <>
              <Icon name="check" size={14} /> Copied!
            </>
          ) : (
            'Copy'
          )}
        </button>
      </div>
    </div>
  );
}

// -----------------------------------------------------------------------------

interface SSHAuthPanelProps {
  config: SSHAuthConfig;
  onConfigChange: (config: SSHAuthConfig) => void;
  authMode: SSHAuthMode;
  onAuthModeChange: (mode: SSHAuthMode) => void;
  generatingKey: boolean;
  onGenerateKey: () => void;
  keyCopied: boolean;
  onCopyPublicKey: () => void;
  toolName?: string;
  showHostPort?: boolean; // Whether to show host/port fields (true for generic SSH, false for Odoo which shows them separately)
  compact?: boolean;
}

function SSHAuthPanel({
  config,
  onConfigChange,
  authMode,
  onAuthModeChange,
  generatingKey,
  onGenerateKey,
  keyCopied,
  onCopyPublicKey,
  toolName: _toolName = 'ragtime',
  showHostPort = false,
  compact = false,
}: SSHAuthPanelProps) {
  const authPanelClassName = compact ? 'ssh-auth-panel compact' : 'ssh-auth-panel';
  const keyPanelClassName = compact ? 'ssh-key-panel flat' : 'ssh-key-panel';

  return (
    <div className={authPanelClassName}>
      {showHostPort && (
        <>
          <div
            className="form-row"
            style={{ display: 'flex', flexDirection: 'row', flexWrap: 'wrap' }}
          >
            <div className="form-group" style={{ flex: '3 1 200px', minWidth: '150px' }}>
              <label>SSH Host *</label>
              <input
                type="text"
                value={config.host || ''}
                onChange={(e) => onConfigChange({ ...config, host: e.target.value })}
                placeholder="server.example.com"
              />
            </div>
            <div
              className="form-group"
              style={{ flex: '1 1 80px', minWidth: '80px', maxWidth: '120px' }}
            >
              <label>SSH Port</label>
              <input
                type="number"
                value={config.port || 22}
                onChange={(e) =>
                  onConfigChange({ ...config, port: parseInt(e.target.value) || 22 })
                }
                min={1}
                max={65535}
              />
            </div>
            <div className="form-group" style={{ flex: '2 1 120px', minWidth: '100px' }}>
              <label>SSH User *</label>
              <input
                type="text"
                value={config.user || ''}
                onChange={(e) => onConfigChange({ ...config, user: e.target.value })}
                placeholder="ubuntu"
              />
            </div>
          </div>
        </>
      )}

      {/* SSH Authentication Method */}
      <div className="ssh-key-section">
        <label>SSH Authentication</label>
        <div className="ssh-key-tabs">
          <button
            type="button"
            className={`ssh-key-tab ${authMode === 'password' ? 'active' : ''}`}
            onClick={() => onAuthModeChange('password')}
          >
            Password
          </button>
          <button
            type="button"
            className={`ssh-key-tab ${authMode === 'generate' ? 'active' : ''}`}
            onClick={() => onAuthModeChange('generate')}
          >
            Generate Key
          </button>
          <button
            type="button"
            className={`ssh-key-tab ${authMode === 'upload' ? 'active' : ''}`}
            onClick={() => onAuthModeChange('upload')}
          >
            Paste Key
          </button>
          <button
            type="button"
            className={`ssh-key-tab ${authMode === 'path' ? 'active' : ''}`}
            onClick={() => onAuthModeChange('path')}
          >
            File Path
          </button>
        </div>

        {authMode === 'generate' && (
          <div className={keyPanelClassName}>
            <p className="field-help">
              Generate a new SSH keypair. The private key will be stored securely with this tool
              configuration. Copy the public key to the remote server's{' '}
              <code>~/.ssh/authorized_keys</code>.
            </p>
            <KeyPassphraseField
              passphrase={config.key_passphrase || ''}
              onChange={(passphrase) => onConfigChange({ ...config, key_passphrase: passphrase })}
              placeholder="Leave blank for no passphrase"
              helpText={
                config.key_content
                  ? 'Enter a new passphrase to regenerate the key, or leave blank for no passphrase.'
                  : 'Optionally encrypt the private key with a passphrase.'
              }
              style={{ marginTop: '0.5rem' }}
            />
            <button
              type="button"
              className="btn btn-primary"
              onClick={onGenerateKey}
              disabled={generatingKey}
              style={{ marginTop: '0.5rem' }}
            >
              {generatingKey
                ? 'Generating...'
                : config.key_content
                  ? 'Regenerate SSH Keypair'
                  : 'Generate SSH Keypair'}
            </button>
            {config.public_key && (
              <PublicKeyDisplay
                publicKey={config.public_key}
                keyCopied={keyCopied}
                onCopyPublicKey={onCopyPublicKey}
                rows={3}
              />
            )}
            <SSHKeyPasswordField
              password={config.password || ''}
              onChange={(password) => onConfigChange({ ...config, password })}
            />
          </div>
        )}

        {authMode === 'upload' && (
          <div className={keyPanelClassName}>
            <div className="form-group">
              <label>Private Key Content</label>
              <textarea
                value={config.key_content || ''}
                onChange={(e) =>
                  onConfigChange({ ...config, key_content: e.target.value, key_path: '' })
                }
                placeholder="-----BEGIN RSA PRIVATE KEY-----&#10;...&#10;-----END RSA PRIVATE KEY-----"
                rows={6}
                style={{ fontFamily: 'var(--font-mono)', fontSize: '0.8rem' }}
              />
              <p className="field-help">Paste your SSH private key content here.</p>
            </div>
            <KeyPassphraseField
              passphrase={config.key_passphrase || ''}
              onChange={(passphrase) => onConfigChange({ ...config, key_passphrase: passphrase })}
              helpText="If your private key is encrypted with a passphrase, enter it here."
            />
            {config.public_key && (
              <PublicKeyDisplay
                publicKey={config.public_key}
                keyCopied={keyCopied}
                onCopyPublicKey={onCopyPublicKey}
                rows={2}
                label="Public Key (for reference):"
              />
            )}
            <SSHKeyPasswordField
              password={config.password || ''}
              onChange={(password) => onConfigChange({ ...config, password })}
            />
          </div>
        )}

        {authMode === 'path' && (
          <div className={keyPanelClassName}>
            <div className="form-group">
              <label>SSH Key File Path</label>
              <input
                type="text"
                value={config.key_path || ''}
                onChange={(e) =>
                  onConfigChange({ ...config, key_path: e.target.value, key_content: '' })
                }
                placeholder="/root/.ssh/id_rsa"
              />
              <p className="field-help">
                Path to SSH private key file inside the ragtime container. Host keys from ~/.ssh are
                mounted at /root/.ssh/
              </p>
            </div>
            <KeyPassphraseField
              passphrase={config.key_passphrase || ''}
              onChange={(passphrase) => onConfigChange({ ...config, key_passphrase: passphrase })}
              helpText="If your private key is encrypted with a passphrase, enter it here."
            />
            <SSHKeyPasswordField
              password={config.password || ''}
              onChange={(password) => onConfigChange({ ...config, password })}
            />
          </div>
        )}

        {authMode === 'password' && (
          <div className={keyPanelClassName}>
            <div className="form-group">
              <label>SSH Password</label>
              <input
                type="password"
                value={config.password || ''}
                onChange={(e) =>
                  onConfigChange({
                    ...config,
                    password: e.target.value,
                    key_path: '',
                    key_content: '',
                  })
                }
                placeholder="Enter SSH password"
              />
              <p className="field-help">Use password-only authentication (no SSH key).</p>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

interface RemoteDockerSSHPanelProps {
  enabled: boolean;
  config: DockerSSHConfig;
  onEnabledChange: (enabled: boolean) => void;
  onConfigChange: (config: DockerSSHConfig) => void;
  authMode: SSHAuthMode;
  onAuthModeChange: (mode: SSHAuthMode) => void;
  generatingKey: boolean;
  onGenerateKey: () => void;
  keyCopied: boolean;
  onCopyPublicKey: () => void;
  toolName?: string;
}

function RemoteDockerSSHPanel({
  enabled,
  config,
  onEnabledChange,
  onConfigChange,
  authMode,
  onAuthModeChange,
  generatingKey,
  onGenerateKey,
  keyCopied,
  onCopyPublicKey,
  toolName = 'docker',
}: RemoteDockerSSHPanelProps) {
  return (
    <div className="ssh-tunnel-section" style={{ marginBottom: '1rem' }}>
      <label
        className="toggle-container"
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: '0.75rem',
          cursor: 'pointer',
          marginBottom: '0.5rem',
        }}
      >
        <input
          type="checkbox"
          checked={enabled}
          onChange={(e) => onEnabledChange(e.target.checked)}
          style={{ width: 'auto', margin: 0 }}
        />
        <span>Remote Docker host via SSH</span>
      </label>
      <p className="field-help" style={{ marginTop: 0, marginBottom: enabled ? '1rem' : 0 }}>
        Run Docker discovery and container commands on a remote server over SSH.
      </p>

      {enabled && (
        <>
          <div className="form-row remote-docker-ssh-row">
            <div className="form-group">
              <label>SSH Host</label>
              <input
                type="text"
                value={config.docker_ssh_host || ''}
                onChange={(e) => onConfigChange({ ...config, docker_ssh_host: e.target.value })}
                placeholder="docker.example.com"
              />
            </div>
            <div className="form-group">
              <label>SSH Port</label>
              <input
                type="number"
                value={config.docker_ssh_port || 22}
                onChange={(e) => {
                  const parsedPort = Number.parseInt(e.target.value, 10);
                  onConfigChange({
                    ...config,
                    docker_ssh_port: Number.isNaN(parsedPort) ? 22 : parsedPort,
                  });
                }}
                min={1}
                max={65535}
              />
            </div>
            <div className="form-group">
              <label>SSH User</label>
              <input
                type="text"
                value={config.docker_ssh_user || ''}
                onChange={(e) => onConfigChange({ ...config, docker_ssh_user: e.target.value })}
                placeholder="ubuntu"
              />
            </div>
          </div>

          <SSHAuthPanel
            config={{
              host: config.docker_ssh_host || '',
              port: config.docker_ssh_port || 22,
              user: config.docker_ssh_user || '',
              key_path: config.docker_ssh_key_path || '',
              key_content: config.docker_ssh_key_content || '',
              public_key: config.docker_ssh_public_key || '',
              key_passphrase: config.docker_ssh_key_passphrase || '',
              password: config.docker_ssh_password || '',
            }}
            onConfigChange={(sshAuthConfig) =>
              onConfigChange({
                ...config,
                docker_ssh_key_path: sshAuthConfig.key_path || '',
                docker_ssh_key_content: sshAuthConfig.key_content || '',
                docker_ssh_public_key: sshAuthConfig.public_key || '',
                docker_ssh_key_passphrase: sshAuthConfig.key_passphrase || '',
                docker_ssh_password: sshAuthConfig.password || '',
              })
            }
            authMode={authMode}
            onAuthModeChange={onAuthModeChange}
            generatingKey={generatingKey}
            onGenerateKey={onGenerateKey}
            keyCopied={keyCopied}
            onCopyPublicKey={onCopyPublicKey}
            toolName={toolName}
            showHostPort={false}
            compact
          />
        </>
      )}
    </div>
  );
}

// =============================================================================
// SSH Tunnel Panel - Reusable component for database SSH tunnel configuration
// =============================================================================

interface SSHTunnelPanelProps {
  enabled: boolean;
  onEnabledChange: (enabled: boolean) => void;
  config: {
    ssh_tunnel_host?: string;
    ssh_tunnel_port?: number;
    ssh_tunnel_user?: string;
    ssh_tunnel_password?: string;
    ssh_tunnel_key_path?: string;
    ssh_tunnel_key_content?: string;
    ssh_tunnel_key_passphrase?: string;
    ssh_tunnel_public_key?: string;
  };
  onConfigChange: (config: SSHTunnelPanelProps['config']) => void;
  databaseLabel?: string; // e.g., "MySQL", "PostgreSQL"
  authMode: SSHAuthMode;
  onAuthModeChange: (mode: SSHAuthMode) => void;
  generatingKey: boolean;
  onGenerateKey: () => void;
  keyCopied: boolean;
  onCopyPublicKey: () => void;
  toolName?: string;
}

function SSHTunnelPanel({
  enabled,
  onEnabledChange,
  config,
  onConfigChange,
  databaseLabel = 'database',
  authMode,
  onAuthModeChange,
  generatingKey,
  onGenerateKey,
  keyCopied,
  onCopyPublicKey,
  toolName = 'tunnel',
}: SSHTunnelPanelProps) {
  return (
    <div className="ssh-tunnel-section" style={{ marginBottom: '1rem' }}>
      <label
        className="toggle-container"
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: '0.75rem',
          cursor: 'pointer',
          marginBottom: '0.5rem',
        }}
      >
        <input
          type="checkbox"
          checked={enabled}
          onChange={(e) => onEnabledChange(e.target.checked)}
          style={{ width: 'auto', margin: 0 }}
        />
        <span style={{ fontWeight: 500 }}>Connect via SSH Tunnel</span>
      </label>
      <p className="field-help" style={{ marginTop: 0, marginBottom: enabled ? '1rem' : 0 }}>
        Use an SSH tunnel to connect to {databaseLabel} servers that are not directly accessible
        (e.g., behind a firewall or bound to localhost).
      </p>

      {enabled && (
        <>
          {/* SSH Server Connection - Host, Port, User in one row */}
          <div
            className="form-row"
            style={{ display: 'flex', flexDirection: 'row', flexWrap: 'wrap' }}
          >
            <div className="form-group" style={{ flex: '3 1 200px', minWidth: '150px' }}>
              <label>SSH Host *</label>
              <input
                type="text"
                value={config.ssh_tunnel_host || ''}
                onChange={(e) => onConfigChange({ ...config, ssh_tunnel_host: e.target.value })}
                placeholder="ssh.example.com"
              />
            </div>
            <div
              className="form-group"
              style={{ flex: '1 1 80px', minWidth: '80px', maxWidth: '120px' }}
            >
              <label>SSH Port</label>
              <input
                type="number"
                value={config.ssh_tunnel_port || 22}
                onChange={(e) =>
                  onConfigChange({ ...config, ssh_tunnel_port: parseInt(e.target.value) || 22 })
                }
                min={1}
                max={65535}
              />
            </div>
            <div className="form-group" style={{ flex: '2 1 120px', minWidth: '100px' }}>
              <label>SSH User *</label>
              <input
                type="text"
                value={config.ssh_tunnel_user || ''}
                onChange={(e) => onConfigChange({ ...config, ssh_tunnel_user: e.target.value })}
                placeholder="root"
              />
            </div>
          </div>

          {/* SSH Authentication - reuse SSHAuthPanel */}
          <SSHAuthPanel
            config={{
              host: config.ssh_tunnel_host || '',
              port: config.ssh_tunnel_port || 22,
              user: config.ssh_tunnel_user || '',
              key_path: config.ssh_tunnel_key_path || '',
              key_content: config.ssh_tunnel_key_content || '',
              public_key: config.ssh_tunnel_public_key || '',
              key_passphrase: config.ssh_tunnel_key_passphrase || '',
              password: config.ssh_tunnel_password || '',
            }}
            onConfigChange={(sshAuthConfig) =>
              onConfigChange({
                ...config,
                ssh_tunnel_key_path: sshAuthConfig.key_path || '',
                ssh_tunnel_key_content: sshAuthConfig.key_content || '',
                ssh_tunnel_public_key: sshAuthConfig.public_key || '',
                ssh_tunnel_key_passphrase: sshAuthConfig.key_passphrase || '',
                ssh_tunnel_password: sshAuthConfig.password || '',
              })
            }
            authMode={authMode}
            onAuthModeChange={onAuthModeChange}
            generatingKey={generatingKey}
            onGenerateKey={onGenerateKey}
            keyCopied={keyCopied}
            onCopyPublicKey={onCopyPublicKey}
            toolName={toolName}
            showHostPort={false}
            compact
          />
        </>
      )}
    </div>
  );
}

async function hasActiveToolIndex(toolId: string, type: ToolType) {
  const active = (status: unknown) => status === 'pending' || status === 'indexing';
  if (type === 'filesystem_indexer') {
    return (await api.getFilesystemJobs(toolId)).some((job) => active(job.status));
  }
  if (type === 'solidworks_pdm') {
    return active((await api.getPdmIndexStatus(toolId)).current_job?.status);
  }
  // The schema route returns the latest job directly (or null before the first run).
  const latest = await api.getSchemaIndexStatus(toolId);
  return active(latest && 'status' in latest ? latest.status : latest?.current_job?.status);
}

interface ToolWizardProps {
  existingTool: ToolConfig | null;
  onClose: () => void;
  onSave: () => void;
  defaultToolType?: ToolType;
  capabilities?: ToolsPanelCapabilities;
  onOpenIndexer?: () => void;
  /** When true, renders without card wrapper and header (for embedding in other panels) */
  embedded?: boolean;
  /** When true, creates a filesystem tool without indexing (mount-source-only). Hides analysis, OCR, and advanced indexing UI. */
  mountOnly?: boolean;
}

type WizardStep =
  | 'type'
  | 'connection'
  | 'solidworks'
  | 'solidworks_pdm_links'
  | 'authentication'
  | 'api_details'
  | 'pdm_filtering'
  | 'execution_constraints'
  | 'description'
  | 'options'
  | 'access'
  | 'review';
type ToolTypeInfoEntry = [ToolType, (typeof TOOL_TYPE_INFO)[ToolType]];

// Base steps - pdm_filtering is dynamically inserted for solidworks_pdm tools
const BASE_WIZARD_STEPS: WizardStep[] = [
  'type',
  'connection',
  'description',
  'options',
  'access',
  'review',
];
const HTTP_API_WIZARD_STEPS: WizardStep[] = [
  'type',
  'connection',
  'authentication',
  'api_details',
  'description',
  'options',
  'access',
  'review',
];
const PDM_WIZARD_STEPS: WizardStep[] = [
  'type',
  'connection',
  'pdm_filtering',
  'description',
  'options',
  'access',
  'review',
];
// SSH tools surface userspace mount controls in the execution_constraints step
const SSH_WIZARD_STEPS: WizardStep[] = [
  'type',
  'connection',
  'execution_constraints',
  'description',
  'access',
  'review',
];
const SOLIDWORKS_WIZARD_STEPS: WizardStep[] = [
  'type',
  'connection',
  'solidworks',
  'solidworks_pdm_links',
  'description',
  'access',
  'review',
];
// Odoo tools show options before description for logical flow
const ODOO_WIZARD_STEPS: WizardStep[] = [
  'type',
  'connection',
  'options',
  'description',
  'access',
  'review',
];
// Filesystem indexers use options for userspace mount controls.
const FILESYSTEM_WIZARD_STEPS: WizardStep[] = [
  'type',
  'connection',
  'description',
  'options',
  'access',
  'review',
];
// Filesystem mount-only: skip options (no indexing config needed).
const FILESYSTEM_MOUNT_ONLY_WIZARD_STEPS: WizardStep[] = [
  'type',
  'connection',
  'description',
  'access',
  'review',
];

function omitPdmEntries<T>(entries: Record<string, T>, ids: string[]): Record<string, T> {
  const next = { ...entries };
  for (const id of ids) delete next[id];
  return next;
}

function isFolderDraft(tool: ToolConfig | null): boolean {
  return (
    tool?.tool_type === 'filesystem_indexer' &&
    tool.enabled === false &&
    '_filesystem_analysis_draft' in tool.connection_config &&
    tool.connection_config._filesystem_analysis_draft === true
  );
}

function createDefaultToolAccessPolicy(toolId: string = ''): ToolAccessPolicy {
  return {
    tool_id: toolId,
    default_chat_access: 'deny',
    default_workspace_access: 'deny',
    default_mcp_access: 'deny',
    users: [],
    groups: [],
  };
}

function getStepTitle(step: WizardStep): string {
  switch (step) {
    case 'type':
      return 'Select Tool Type';
    case 'connection':
      return 'Configure Connection';
    case 'solidworks':
      return 'SolidWorks';
    case 'solidworks_pdm_links':
      return 'SolidWorks PDM';
    case 'authentication':
      return 'Configure Authentication';
    case 'api_details':
      return 'API Details';
    case 'pdm_filtering':
      return 'Document Filtering';
    case 'execution_constraints':
      return 'Execution Options';
    case 'description':
      return 'Add Description';
    case 'options':
      return 'Execution Options';
    case 'access':
      return 'User Access';
    case 'review':
      return 'Review & Save';
  }
}

export function ToolWizard({
  existingTool,
  onClose,
  onSave,
  defaultToolType,
  embedded = false,
  mountOnly = false,
  capabilities = SERVER_TOOLS_CAPABILITIES,
  onOpenIndexer,
}: ToolWizardProps) {
  const isEditing = existingTool !== null;
  const progressRef = useRef<HTMLDivElement>(null);
  const httpApiHydrationRequestRef = useRef(0);

  // Form state - use defaultToolType if provided
  const [toolType, setToolType] = useState<ToolType>(
    existingTool?.tool_type ||
      defaultToolType ||
      (capabilities.allowedToolTypes.includes('ssh_shell')
        ? 'ssh_shell'
        : (capabilities.allowedToolTypes[0] ?? 'postgres')),
  );

  // Get the appropriate wizard steps based on tool type
  const getWizardSteps = useCallback((): WizardStep[] => {
    let steps = BASE_WIZARD_STEPS;
    if (toolType === 'http_api') steps = HTTP_API_WIZARD_STEPS;
    else if (toolType === 'solidworks_pdm') steps = PDM_WIZARD_STEPS;
    else if (toolType === 'solidworks') steps = SOLIDWORKS_WIZARD_STEPS;
    else if (toolType === 'ssh_shell' || toolType === 'windows_shell') steps = SSH_WIZARD_STEPS;
    else if (toolType === 'odoo_shell') steps = ODOO_WIZARD_STEPS;
    else if (toolType === 'filesystem_indexer')
      steps = mountOnly ? FILESYSTEM_MOUNT_ONLY_WIZARD_STEPS : FILESYSTEM_WIZARD_STEPS;

    // Skip description step in edit mode (handled inline)
    return steps.filter(
      (step) =>
        !(isEditing && step === 'description') &&
        !(!capabilities.allowUserAccessControl && step === 'access'),
    );
  }, [toolType, isEditing, mountOnly, capabilities.allowUserAccessControl]);

  // Wizard state - skip type selection if defaultToolType is provided
  const skipTypeStep = !isEditing && defaultToolType !== undefined;
  const [currentStep, setCurrentStep] = useState<WizardStep>(
    isEditing ? 'connection' : skipTypeStep ? 'connection' : 'type',
  );
  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<ToolTestResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  // SQL tools dropdown state
  const [sqlToolsExpanded, setSqlToolsExpanded] = useState(false);
  // A click pins the group open so the pointer leaving it does not collapse it.
  const [sqlToolsPinned, setSqlToolsPinned] = useState(false);
  const sqlToolsExpandTimeoutRef = useRef<number | null>(null);

  const clearSqlToolsExpandTimeout = useCallback(() => {
    if (sqlToolsExpandTimeoutRef.current !== null) {
      window.clearTimeout(sqlToolsExpandTimeoutRef.current);
      sqlToolsExpandTimeoutRef.current = null;
    }
  }, []);

  useEffect(() => {
    return () => {
      clearSqlToolsExpandTimeout();
    };
  }, [clearSqlToolsExpandTimeout]);

  // Auto-scroll active step into view
  useEffect(() => {
    const activeStep = progressRef.current?.querySelector('.wizard-step.active');
    if (activeStep) {
      activeStep.scrollIntoView({ behavior: 'smooth', inline: 'center', block: 'nearest' });
    }
  }, [currentStep]);
  const [name, setName] = useState(existingTool?.name || '');
  const [description, setDescription] = useState(existingTool?.description || '');
  const [maxResults, setMaxResults] = useState(existingTool?.max_results || 100);
  const [timeoutMaxSeconds, setTimeoutMaxSeconds] = useState(
    existingTool?.timeout_max_seconds ??
      (toolType === 'solidworks' ? SOLIDWORKS_DEFAULT_TIMEOUT_SECONDS : 300),
  );
  const [allowWrite, setAllowWrite] = useState(existingTool?.allow_write || false);
  const [pdmLinks, setPdmLinks] = useState<SolidworksPdmLinkConfig[]>(() => {
    const config =
      existingTool?.tool_type === 'solidworks'
        ? (existingTool.connection_config as SolidworksConnectionConfig)
        : null;
    const links = normalizePdmLinks(config, existingTool?.allow_write ?? false);
    return existingTool && !existingTool.allow_write
      ? links.map((link) => ({ ...link, allow_write: false }))
      : links;
  });
  const [pdmTargets, setPdmTargets] = useState<Record<string, PdmTarget>>({});
  const [pdmRightsMap, setPdmRightsMap] = useState<Record<string, RightsState | null>>({});
  const [pdmAccessMap, setPdmAccessMap] = useState<
    Record<string, { access: VaultAccessState; writeCheck: WriteCheckState }>
  >({});
  const [pdmResolutions, setPdmResolutions] = useState<Record<string, PdmResolution>>({});
  const [pdmBusy, setPdmBusy] = useState(false);
  const [pdmPanelReady, setPdmPanelReady] = useState(false);
  const focusScripts = useRef(false);
  const effectiveAllowWrite =
    toolType === 'solidworks' ? pdmLinks.some((link) => link.allow_write) : allowWrite;
  const toolSupportsWrite = toolType !== 'filesystem_indexer';
  const [solidworksOptions, setSolidworksOptions] = useState<SolidworksOptions>(() => {
    const config =
      existingTool?.tool_type === 'solidworks'
        ? (existingTool.connection_config as SolidworksOptions)
        : {};
    return {
      solidworks_version:
        config.solidworks_version ?? SOLIDWORKS_DEFAULT_OPTIONS.solidworks_version,
      instance_mode: config.instance_mode ?? SOLIDWORKS_DEFAULT_OPTIONS.instance_mode,
      max_instances: config.max_instances ?? SOLIDWORKS_DEFAULT_OPTIONS.max_instances,
      idle_shutdown_seconds:
        config.idle_shutdown_seconds ?? SOLIDWORKS_DEFAULT_OPTIONS.idle_shutdown_seconds,
      allow_scripts: config.allow_scripts ?? false,
      auto_update_host: config.auto_update_host !== false,
    };
  });
  const [solidworksHostStatus, setSolidworksHostStatus] = useState<SolidworksHostStatus | null>(
    null,
  );
  const [solidworksHostBusy, setSolidworksHostBusy] = useState(false);
  const [solidworksActionBusy, setSolidworksActionBusy] = useState(false);
  const [accessPolicy, setAccessPolicy] = useState<ToolAccessPolicy>(() =>
    createDefaultToolAccessPolicy(existingTool?.id ?? ''),
  );
  const [accessUserOptions, setAccessUserOptions] = useState<ToolAccessUserOption[]>([]);
  const [accessGroupOptions, setAccessGroupOptions] = useState<ToolAccessGroupOption[]>([]);
  const [accessLoading, setAccessLoading] = useState(false);
  const [accessLoadError, setAccessLoadError] = useState<string | null>(null);
  const [accessPolicyLoaded, setAccessPolicyLoaded] = useState(!existingTool);
  const accessRequestIdRef = useRef(0);

  const parseNumberOrDefault = (value: string, defaultValue: number): number => {
    const parsed = Number.parseInt(value, 10);
    return Number.isNaN(parsed) ? defaultValue : parsed;
  };

  // Connection config state
  const [pgConnectionMode, setPgConnectionMode] = useState<'direct' | 'container'>(
    capabilities.allowDockerContainerMode &&
      existingTool?.tool_type === 'postgres' &&
      (existingTool.connection_config as PostgresConnectionConfig).container
      ? 'container'
      : 'direct',
  );
  const [postgresConfig, setPostgresConfig] = useState<PostgresConnectionConfig>(
    existingTool?.tool_type === 'postgres'
      ? (existingTool.connection_config as PostgresConnectionConfig)
      : {
          host: '',
          port: 5432,
          user: '',
          password: '',
          database: '',
          container: '',
          docker_network: '',
        },
  );

  // MSSQL config state
  const [mssqlConfig, setMssqlConfig] = useState<MssqlConnectionConfig>(
    existingTool?.tool_type === 'mssql'
      ? (existingTool.connection_config as MssqlConnectionConfig)
      : { host: '', port: 1433, user: '', password: '', database: '' },
  );

  // MySQL/MariaDB config state
  const [mysqlConnectionMode, setMysqlConnectionMode] = useState<'direct' | 'container'>(
    capabilities.allowDockerContainerMode &&
      existingTool?.tool_type === 'mysql' &&
      (existingTool.connection_config as MysqlConnectionConfig).container
      ? 'container'
      : 'direct',
  );
  const [mysqlConfig, setMysqlConfig] = useState<MysqlConnectionConfig>(
    existingTool?.tool_type === 'mysql'
      ? (existingTool.connection_config as MysqlConnectionConfig)
      : {
          host: '',
          port: 3306,
          user: '',
          password: '',
          database: '',
          container: '',
          docker_network: '',
        },
  );

  // InfluxDB config state
  const [influxdbConfig, setInfluxdbConfig] = useState<InfluxdbConnectionConfig>(
    existingTool?.tool_type === 'influxdb'
      ? (existingTool.connection_config as InfluxdbConnectionConfig)
      : { host: '', port: 8086, use_https: false, token: '', org: '', bucket: '' },
  );
  const [httpApiConfig, setHttpApiConfig] = useState<HttpApiConnectionConfig>(() =>
    getInitialHttpApiConfig(existingTool),
  );
  const httpApiEditToolId = existingTool?.tool_type === 'http_api' ? existingTool.id : undefined;
  const requiresHttpApiEditHydration = Boolean(httpApiEditToolId);
  const [httpApiHydrationStatus, setHttpApiHydrationStatus] = useState<
    'idle' | 'loading' | 'loaded' | 'error'
  >(requiresHttpApiEditHydration ? 'loading' : 'idle');
  const [httpApiHydrationError, setHttpApiHydrationError] = useState<string | null>(null);

  const [odooConnectionMode, setOdooConnectionMode] = useState<'docker' | 'ssh'>(
    !capabilities.allowDockerContainerMode ||
      (existingTool?.tool_type === 'odoo_shell' &&
        (existingTool.connection_config as OdooShellConnectionConfig).mode === 'ssh')
      ? 'ssh'
      : 'docker',
  );
  const [odooConfig, setOdooConfig] = useState<OdooShellConnectionConfig>(
    existingTool?.tool_type === 'odoo_shell'
      ? (existingTool.connection_config as OdooShellConnectionConfig)
      : {
          mode: 'docker',
          container: '',
          database: 'odoo',
          docker_network: '',
          config_path: '',
          ssh_host: '',
          ssh_port: 22,
          ssh_user: '',
          ssh_key_path: '',
          ssh_key_content: '',
          ssh_public_key: '',
          ssh_key_passphrase: '',
          ssh_password: '',
          odoo_bin_path: '',
          working_directory: '',
          run_as_user: '',
        },
  );

  // Docker discovery state
  const [dockerContainers, setDockerContainers] = useState<DockerContainer[]>([]);
  const [dockerNetworks, setDockerNetworks] = useState<DockerNetwork[]>([]);
  const [currentNetwork, setCurrentNetwork] = useState<string | null>(null);
  const [currentContainer, setCurrentContainer] = useState<string | null>(null);
  const [loadingDocker, setLoadingDocker] = useState(false);
  const [connectingNetwork, setConnectingNetwork] = useState(false);

  // PostgreSQL database discovery state
  const [discoveredDatabases, setDiscoveredDatabases] = useState<DatabaseDiscoverOption[]>([]);
  const [discoveringDatabases, setDiscoveringDatabases] = useState(false);
  const [databaseDiscoveryError, setDatabaseDiscoveryError] = useState<string | null>(null);

  // MSSQL database discovery state
  const [mssqlDiscoveredDatabases, setMssqlDiscoveredDatabases] = useState<
    DatabaseDiscoverOption[]
  >([]);
  const [mssqlDiscoveringDatabases, setMssqlDiscoveringDatabases] = useState(false);
  const [mssqlDatabaseDiscoveryError, setMssqlDatabaseDiscoveryError] = useState<string | null>(
    null,
  );

  // MySQL/MariaDB database discovery state
  const [mysqlDiscoveredDatabases, setMysqlDiscoveredDatabases] = useState<
    DatabaseDiscoverOption[]
  >([]);
  const [mysqlDiscoveringDatabases, setMysqlDiscoveringDatabases] = useState(false);
  const [mysqlDatabaseDiscoveryError, setMysqlDatabaseDiscoveryError] = useState<string | null>(
    null,
  );

  // InfluxDB bucket discovery state
  const [influxdbDiscoveredBuckets, setInfluxdbDiscoveredBuckets] = useState<
    DatabaseDiscoverOption[]
  >([]);
  const [influxdbDiscoveringBuckets, setInfluxdbDiscoveringBuckets] = useState(false);
  const [influxdbBucketDiscoveryError, setInfluxdbBucketDiscoveryError] = useState<string | null>(
    null,
  );

  const [sshConfig, setSshConfig] = useState<SSHShellConnectionConfig>(
    existingTool?.tool_type === 'ssh_shell' ||
      existingTool?.tool_type === 'windows_shell' ||
      existingTool?.tool_type === 'solidworks'
      ? (existingTool.connection_config as SSHShellConnectionConfig)
      : {
          host: '',
          port: 22,
          user: '',
          key_path: '',
          key_content: '',
          public_key: '',
          key_passphrase: '',
          password: '',
          command_prefix: '',
          shell: toolType === 'windows_shell' || toolType === 'solidworks' ? 'powershell' : 'posix',
        },
  );
  const [connectionMode, setConnectionMode] = useState<'quick' | 'manual'>(
    !capabilities.allowQuickPairing
      ? 'manual'
      : existingTool?.tool_type === 'ssh_shell' ||
          existingTool?.tool_type === 'windows_shell' ||
          existingTool?.tool_type === 'solidworks'
        ? sshConfig.pairing_id
          ? 'quick'
          : 'manual'
        : 'quick',
  );
  const connectionEvidence = JSON.stringify({ sshConfig, connectionMode });
  const previousConnectionEvidence = useRef(connectionEvidence);
  useEffect(() => {
    if (previousConnectionEvidence.current !== connectionEvidence) {
      previousConnectionEvidence.current = connectionEvidence;
      setSolidworksHostStatus(null);
      setPdmRightsMap({});
      setPdmAccessMap({});
    }
  }, [connectionEvidence]);
  const [remotePairingId, setRemotePairingId] = useState<string | null>(
    sshConfig.pairing_id ?? null,
  );
  const [remotePairingStatus, setRemotePairingStatus] = useState<
    RemotePairingResponse['status'] | null
  >(null);
  // Track the created tool ID for new tools that get auto-saved during analysis or pairing.
  const [createdToolId, setCreatedToolId] = useState<string | null>(null);
  const [solidworksManualSaved, setSolidworksManualSaved] = useState(
    existingTool?.tool_type === 'solidworks' && !sshConfig.pairing_id,
  );

  // Filesystem Indexer config state
  const [filesystemConfig, setFilesystemConfig] = useState<FilesystemConnectionConfig>(() => {
    if (existingTool?.tool_type === 'filesystem_indexer') {
      const existing = existingTool.connection_config as Partial<FilesystemConnectionConfig>;
      return {
        mount_type: existing.mount_type ?? 'docker_volume',
        base_path: existing.base_path ?? '',
        volume_name: existing.volume_name ?? '',
        smb_host: existing.smb_host ?? '',
        smb_share: existing.smb_share ?? '',
        smb_user: existing.smb_user ?? '',
        smb_password: existing.smb_password ?? '',
        smb_domain: existing.smb_domain ?? '',
        nfs_host: existing.nfs_host ?? '',
        nfs_export: existing.nfs_export ?? '',
        nfs_options: existing.nfs_options ?? 'ro,noatime',
        index_name: existing.index_name ?? '',
        file_patterns: existing.file_patterns ?? [
          '**/*.txt',
          '**/*.md',
          '**/*.pdf',
          '**/*.doc',
          '**/*.docx',
          '**/*.docm',
          '**/*.xls',
          '**/*.xlsx',
          '**/*.xlsm',
          '**/*.xlsb',
          '**/*.ppt',
          '**/*.pptx',
          '**/*.pptm',
          '**/*.pps',
          '**/*.ppsx',
          '**/*.ppsm',
          '**/*.pot',
          '**/*.odt',
          '**/*.ods',
          '**/*.odp',
          '**/*.rtf',
          '**/*.epub',
          '**/*.csv',
          '**/*.py',
          '**/*.json',
          '**/*.png',
          '**/*.jpg',
          '**/*.jpeg',
          '**/*.gif',
          '**/*.bmp',
          '**/*.tiff',
          '**/*.webp',
        ],
        exclude_patterns: existing.exclude_patterns ?? [
          '**/node_modules/**',
          '**/__pycache__/**',
          '**/venv/**',
          '**/.git/**',
          '**/.*',
          '**/*.cloud',
          '**/*.icloud',
        ],
        recursive: existing.recursive ?? true,
        chunk_size: existing.chunk_size ?? 1000,
        chunk_overlap: existing.chunk_overlap ?? 200,
        max_file_size_mb: existing.max_file_size_mb ?? 10,
        max_total_files: existing.max_total_files ?? 10000,
        ocr_mode: existing.ocr_mode ?? 'disabled',
        ocr_provider: existing.ocr_provider ?? null,
        ocr_vision_model: existing.ocr_vision_model,
        vector_store_type: existing.vector_store_type ?? 'pgvector',
        reindex_interval_hours: existing.reindex_interval_hours ?? 24,
        last_indexed_at: existing.last_indexed_at ?? null,
      };
    }
    return {
      mount_type: 'docker_volume',
      base_path: '',
      volume_name: '',
      smb_host: '',
      smb_share: '',
      smb_user: '',
      smb_password: '',
      smb_domain: '',
      nfs_host: '',
      nfs_export: '',
      nfs_options: 'ro,noatime',
      index_name: '',
      file_patterns: [
        '**/*.txt',
        '**/*.md',
        '**/*.pdf',
        '**/*.doc',
        '**/*.docx',
        '**/*.docm',
        '**/*.xls',
        '**/*.xlsx',
        '**/*.xlsm',
        '**/*.xlsb',
        '**/*.ppt',
        '**/*.pptx',
        '**/*.pptm',
        '**/*.pps',
        '**/*.ppsx',
        '**/*.ppsm',
        '**/*.pot',
        '**/*.odt',
        '**/*.ods',
        '**/*.odp',
        '**/*.rtf',
        '**/*.epub',
        '**/*.csv',
        '**/*.py',
        '**/*.json',
        '**/*.png',
        '**/*.jpg',
        '**/*.jpeg',
        '**/*.gif',
        '**/*.bmp',
        '**/*.tiff',
        '**/*.webp',
      ],
      exclude_patterns: [
        '**/node_modules/**',
        '**/__pycache__/**',
        '**/venv/**',
        '**/.git/**',
        '**/.*',
        '**/*.cloud',
        '**/*.icloud',
      ],
      recursive: true,
      chunk_size: 1000,
      chunk_overlap: 200,
      max_file_size_mb: 10,
      max_total_files: 10000,
      ocr_mode: 'disabled',
      ocr_provider: null,
      ocr_vision_model: undefined,
      vector_store_type: 'pgvector',
      reindex_interval_hours: 24,
      last_indexed_at: null,
    };
  });

  // SolidWorks PDM config state
  const [pdmConfig, setPdmConfig] = useState<SolidworksPdmConnectionConfig>(
    existingTool?.tool_type === 'solidworks_pdm'
      ? (existingTool.connection_config as SolidworksPdmConnectionConfig)
      : {
          ...DEFAULT_PDM_CONNECTION_CONFIG,
          file_extensions: [...(DEFAULT_PDM_CONNECTION_CONFIG.file_extensions ?? [])],
          variable_names: [...(DEFAULT_PDM_CONNECTION_CONFIG.variable_names ?? [])],
        },
  );
  const [configurePdmWebhookAfterCreate, setConfigurePdmWebhookAfterCreate] = useState(false);
  const [pdmWebhookActivationResult, setPdmWebhookActivationResult] =
    useState<PdmWebhookEnableResponse | null>(null);
  const [pdmWebhookBusy, setPdmWebhookBusy] = useState(false);

  // PDM discovery state
  const [pdmDiscoveringDatabases, setPdmDiscoveringDatabases] = useState(false);
  const [pdmDiscoveredDatabases, setPdmDiscoveredDatabases] = useState<string[]>([]);
  const [pdmDatabaseDiscoveryError, setPdmDatabaseDiscoveryError] = useState<string | null>(null);
  const [pdmDiscoveringSchema, setPdmDiscoveringSchema] = useState(false);
  const [pdmDiscoveredExtensions, setPdmDiscoveredExtensions] = useState<string[]>([]);
  const [pdmDiscoveredVariables, setPdmDiscoveredVariables] = useState<string[]>([]);
  const [pdmDocumentCount, setPdmDocumentCount] = useState<number>(0);
  const [pdmSchemaDiscoveryError, setPdmSchemaDiscoveryError] = useState<string | null>(null);
  const [pdmExtensionFilter, setPdmExtensionFilter] = useState('');
  const [pdmVariableFilter, setPdmVariableFilter] = useState('');

  const [visionOcrAvailable, setVisionOcrAvailable] = useState(true);
  const [defaultOcrProviderLabel, setDefaultOcrProviderLabel] = useState<string | undefined>(
    undefined,
  );
  const [defaultOcrProvider, setDefaultOcrProvider] = useState<OcrProvider | null>(null);
  const [defaultOcrVisionModelLabel, setDefaultOcrVisionModelLabel] = useState<string | undefined>(
    undefined,
  );

  const indexesSchema = ['postgres', 'mysql', 'mssql'].includes(toolType);
  const indexesContent =
    !mountOnly && (toolType === 'filesystem_indexer' || toolType === 'solidworks_pdm');
  const savedConfig = existingTool?.connection_config;
  const savedMode =
    savedConfig && 'search_mode' in savedConfig ? savedConfig.search_mode : undefined;
  const resumeFolder = !mountOnly && isFolderDraft(existingTool);
  const { mode, provider, setChoice, setDefaults, failDefaults, defaults, ready } =
    useNewIndexSearch(resumeFolder ? (savedMode ?? undefined) : undefined);
  const savedSchemaEnabled =
    savedConfig && 'schema_index_enabled' in savedConfig && savedConfig.schema_index_enabled;
  const hasSchemaIndex =
    savedConfig &&
    (savedSchemaEnabled ||
      ('last_schema_indexed_at' in savedConfig && savedConfig.last_schema_indexed_at));
  const keepIndex =
    isEditing && !resumeFolder && (!indexesSchema || Boolean(savedMode || hasSchemaIndex));
  const searchMode = keepIndex ? savedMode : mode;
  const schemaEnabled =
    (toolType === 'postgres' && postgresConfig.schema_index_enabled) ||
    (toolType === 'mysql' && mysqlConfig.schema_index_enabled) ||
    (toolType === 'mssql' && mssqlConfig.schema_index_enabled);
  const needsSearchMode = !keepIndex && (indexesContent || schemaEnabled) && !ready;
  const [editingSearch, setEditingSearch] = useState(false);
  const [indexStatus, setIndexStatus] = useState<'checking' | 'active' | 'idle' | 'unknown'>(
    'checking',
  );
  const savedIndexId =
    keepIndex && (indexesContent || indexesSchema) ? existingTool?.id : undefined;
  useEffect(() => {
    if (!savedIndexId || currentStep !== 'connection') return;
    let cancelled = false;
    setIndexStatus('checking');
    hasActiveToolIndex(savedIndexId, toolType)
      .then((active) => {
        if (!cancelled) setIndexStatus(active ? 'active' : 'idle');
      })
      .catch(() => {
        if (!cancelled) setIndexStatus('unknown');
      });
    return () => {
      cancelled = true;
    };
  }, [savedIndexId, toolType, currentStep]);
  const searchField =
    keepIndex && existingTool ? (
      <>
        <SearchRebuild
          key={existingTool.id}
          id={`${toolType}-search-mode`}
          mode={savedMode}
          provider={provider}
          defaults={defaults}
          disabled={saving || indexStatus !== 'idle'}
          onEditingChange={setEditingSearch}
          onRebuild={(selected) => {
            if (toolType === 'filesystem_indexer')
              return api.triggerFilesystemIndex(existingTool.id, true, selected);
            if (toolType === 'solidworks_pdm')
              return api.triggerPdmIndex(existingTool.id, true, selected);
            return api.triggerSchemaIndex(existingTool.id, true, selected);
          }}
        />
        {indexStatus === 'active' && (
          <p role="status">Indexing is in progress. Wait for it to finish before rebuilding.</p>
        )}
        {indexStatus === 'unknown' && (
          <p role="status">Could not check indexing jobs. Reopen the tool before rebuilding.</p>
        )}
      </>
    ) : (
      <SearchModeField
        id={`${toolType}-search-mode`}
        mode={searchMode}
        defaults={defaults}
        provider={provider}
        onChange={setChoice}
        disabled={saving}
      />
    );

  useEffect(() => {
    let cancelled = false;
    if ((indexesContent || indexesSchema) && defaults.status === 'loading') {
      api
        .getSettings()
        .then((response) => {
          if (cancelled) return;
          const settings = response.settings;
          setDefaults(settings);
          setVisionOcrAvailable(true);
          if (settings.default_ocr_provider) {
            setDefaultOcrProvider(settings.default_ocr_provider);
            setDefaultOcrProviderLabel(
              OCR_PROVIDER_LABELS[settings.default_ocr_provider] || settings.default_ocr_provider,
            );
          }
          if (settings.default_ocr_vision_model) {
            setDefaultOcrVisionModelLabel(settings.default_ocr_vision_model);
          }
        })
        .catch(() => {
          if (cancelled) return;
          failDefaults();
          setVisionOcrAvailable(true);
        });
    }
    return () => {
      cancelled = true;
    };
  }, [
    indexesContent,
    indexesSchema,
    toolType,
    existingTool?.id,
    defaults.requestKey,
    defaults.status,
    failDefaults,
    setDefaults,
  ]);

  // Auto-generate name from filesystem path basename if not already set
  useEffect(() => {
    if (!isEditing && toolType === 'filesystem_indexer' && filesystemConfig.base_path && !name) {
      const pathParts = filesystemConfig.base_path.split('/').filter(Boolean);
      const basename = pathParts[pathParts.length - 1] || 'filesystem';
      const generatedName = basename.charAt(0).toUpperCase() + basename.slice(1);
      setName(generatedName);
    }
  }, [filesystemConfig.base_path, toolType, isEditing, name]);

  useEffect(() => {
    const initialConfig = getInitialHttpApiConfig(existingTool);
    setHttpApiConfig(initialConfig);

    if (!httpApiEditToolId) {
      setHttpApiHydrationStatus('idle');
      setHttpApiHydrationError(null);
      return;
    }

    const requestId = ++httpApiHydrationRequestRef.current;
    let cancelled = false;
    setHttpApiHydrationStatus('loading');
    setHttpApiHydrationError(null);

    api
      .getHttpApiEditConfig(httpApiEditToolId)
      .then(({ connection_config }) => {
        if (cancelled || httpApiHydrationRequestRef.current !== requestId) {
          return;
        }

        setHttpApiConfig({
          ...initialConfig,
          ...connection_config,
          auth_mode: connection_config.auth_mode ?? initialConfig.auth_mode ?? 'none',
        });
        setHttpApiHydrationStatus('loaded');
      })
      .catch(() => {
        if (cancelled || httpApiHydrationRequestRef.current !== requestId) {
          return;
        }

        setHttpApiHydrationStatus('error');
        setHttpApiHydrationError(HTTP_API_EDIT_LOAD_ERROR);
      });

    return () => {
      cancelled = true;
    };
  }, [existingTool, httpApiEditToolId]);

  const pdmDiscoverySession = useRef(0);
  useEffect(() => {
    if (currentStep === 'connection' && toolType === 'solidworks_pdm') {
      setPdmDiscoveringDatabases(false);
      setPdmDatabaseDiscoveryError(null);
    }
    return () => {
      pdmDiscoverySession.current += 1;
    };
  }, [currentStep, toolType, pdmConfig, existingTool?.id]);

  // Empty and failed responses are terminal until the next entry or an explicit refresh.
  const handleDiscoverPdmSchemaRef = useRef<(() => Promise<void>) | null>(null);
  useEffect(() => {
    if (currentStep === 'pdm_filtering') void handleDiscoverPdmSchemaRef.current?.();
  }, [currentStep, existingTool?.id]);

  // Filesystem analysis state
  const [_fsAnalysisJobId, setFsAnalysisJobId] = useState<string | null>(null);
  const [fsAnalysisJob, setFsAnalysisJob] = useState<
    import('@/types').FilesystemAnalysisJob | null
  >(null);
  const [fsAnalyzing, setFsAnalyzing] = useState(false);
  const [fsAnalysisExpanded, setFsAnalysisExpanded] = useState(false);
  const [fsExclusionsApplied, setFsExclusionsApplied] = useState(false);
  const [fsAdvancedOpen, setFsAdvancedOpen] = useState(false);
  const [startUnconfirmed, setStartUnconfirmed] = useState(false);
  const [pendingIndexActivation, setPendingIndexActivation] = useState(false);
  const [webhookOnly, setWebhookOnly] = useState(false);
  const [folderDraftId, setFolderDraftId] = useState<string>();
  const newFilesystem =
    toolType === 'filesystem_indexer' && (!existingTool || resumeFolder) && !mountOnly;
  const activatingFolder = newFilesystem && (resumeFolder || Boolean(folderDraftId));
  const savingIndex = saving && (indexesSchema || indexesContent);
  const folderSession = useRef(0);
  useEffect(() => {
    const session = folderSession.current;
    return () => {
      folderSession.current = session + 1;
    };
  }, [existingTool?.id, toolType]);

  // Container capabilities state (for showing/hiding SMB/NFS options)
  const [containerCapabilities, setContainerCapabilities] = useState<
    import('@/types').ContainerCapabilitiesResponse | null
  >(null);
  const [loadingCapabilities, setLoadingCapabilities] = useState(false);

  // Fetch container capabilities on mount (only for filesystem indexer)
  useEffect(() => {
    if (toolType === 'filesystem_indexer' || defaultToolType === 'filesystem_indexer') {
      setLoadingCapabilities(true);
      api
        .checkContainerCapabilities()
        .then(setContainerCapabilities)
        .catch((err) => {
          console.warn('Failed to check container capabilities:', err);
          // Default to no mount capability if check fails
          setContainerCapabilities({
            privileged: false,
            has_sys_admin: false,
            can_mount: false,
            message: 'Failed to check container capabilities',
          });
        })
        .finally(() => setLoadingCapabilities(false));
    }
  }, [toolType, defaultToolType]);

  // SSH Key management state
  const [sshKeyMode, setSshKeyMode] = useState<'generate' | 'upload' | 'path' | 'password'>(
    (() => {
      // Determine initial mode based on existing config
      const config = existingTool?.connection_config as
        | (OdooShellConnectionConfig | SSHShellConnectionConfig)
        | undefined;
      if (config) {
        if ('ssh_key_content' in config && config.ssh_key_content) return 'upload';
        if ('key_content' in config && config.key_content) return 'upload';
        if ('ssh_key_path' in config && config.ssh_key_path) return 'path';
        if ('key_path' in config && config.key_path) return 'path';
        if ('ssh_password' in config && config.ssh_password) return 'password';
        if ('password' in config && config.password) return 'password';
      }
      return 'password';
    })(),
  );
  const [generatingKey, setGeneratingKey] = useState(false);
  const [_generatedPublicKey, setGeneratedPublicKey] = useState<string | null>(null);
  const [keyCopied, setKeyCopied] = useState(false);

  // SSH Tunnel auth mode state (shared across database tools)
  const [sshTunnelAuthMode, setSshTunnelAuthMode] = useState<SSHAuthMode>(
    (() => {
      // Determine initial mode based on existing config
      const config = existingTool?.connection_config as
        | {
            ssh_tunnel_key_content?: string;
            ssh_tunnel_key_path?: string;
            ssh_tunnel_password?: string;
          }
        | undefined;
      if (config) {
        if (config.ssh_tunnel_key_content) return 'upload';
        if (config.ssh_tunnel_key_path) return 'path';
        if (config.ssh_tunnel_password) return 'password';
      }
      return 'password';
    })(),
  );
  const [sshTunnelGeneratingKey, setSshTunnelGeneratingKey] = useState(false);
  const [sshTunnelKeyCopied, setSshTunnelKeyCopied] = useState(false);

  const [dockerSSHAuthMode, setDockerSSHAuthMode] = useState<SSHAuthMode>(
    (() => {
      const config = existingTool?.connection_config as DockerSSHConfig | undefined;
      if (config) {
        if (config.docker_ssh_key_content) return 'upload';
        if (config.docker_ssh_key_path) return 'path';
        if (config.docker_ssh_password) return 'password';
      }
      return 'password';
    })(),
  );
  const [dockerSSHGeneratingKey, setDockerSSHGeneratingKey] = useState(false);
  const [dockerSSHKeyCopied, setDockerSSHKeyCopied] = useState(false);

  const toDatabaseOptions = (result: {
    databases: string[];
    database_options?: DatabaseDiscoverOption[];
  }): DatabaseDiscoverOption[] => {
    if (result.database_options && result.database_options.length > 0) {
      return result.database_options;
    }
    return result.databases.map((name) => ({ name, accessible: true }));
  };

  const getCurrentDockerSSHConfig = (): DockerSSHConfig => {
    if (toolType === 'postgres') return postgresConfig;
    if (toolType === 'mysql') return mysqlConfig;
    if (toolType === 'odoo_shell') return odooConfig;
    return {};
  };

  const getDockerDiscoverySSHConfig = (): DockerSSHConfig | undefined => {
    const config = getCurrentDockerSSHConfig();
    return config.docker_ssh_enabled && config.docker_ssh_host ? config : undefined;
  };

  const updateCurrentDockerSSHConfig = (updates: DockerSSHConfig) => {
    if (toolType === 'postgres') {
      setPostgresConfig({ ...postgresConfig, ...updates });
    } else if (toolType === 'mysql') {
      setMysqlConfig({ ...mysqlConfig, ...updates });
    } else if (toolType === 'odoo_shell') {
      setOdooConfig({ ...odooConfig, ...updates });
    }
  };

  const getConnectionConfig = (): ConnectionConfig => {
    const withoutSavedMode = <T extends { search_mode?: SearchMode | null }>(config: T): T => {
      const copy = { ...config };
      delete copy.search_mode;
      return copy;
    };
    const withSchemaSchedule = <
      T extends PostgresConnectionConfig | MysqlConnectionConfig | MssqlConnectionConfig,
    >(
      config: T,
    ): T => ({
      ...withoutSavedMode(config),
      ...(config.schema_index_enabled && !keepIndex && { search_mode: mode }),
      schema_index_start_minute:
        config.schema_index_enabled && (config.schema_index_interval_hours ?? 24) > 0
          ? (config.schema_index_start_minute ?? defaultScheduleStartMinute())
          : null,
      schema_index_timezone:
        config.schema_index_enabled && (config.schema_index_interval_hours ?? 24) > 0
          ? (config.schema_index_timezone ?? defaultScheduleTimezone())
          : null,
    });
    const withFilesystemSchedule = (
      config: FilesystemConnectionConfig,
    ): FilesystemConnectionConfig => ({
      ...withoutSavedMode(config),
      ...(!mountOnly && !keepIndex && { search_mode: mode }),
      reindex_start_minute:
        (config.reindex_interval_hours ?? 24) > 0
          ? (config.reindex_start_minute ?? defaultScheduleStartMinute())
          : null,
      reindex_timezone:
        (config.reindex_interval_hours ?? 24) > 0
          ? (config.reindex_timezone ?? defaultScheduleTimezone())
          : null,
    });
    const withPdmSchedule = (
      config: SolidworksPdmConnectionConfig,
    ): SolidworksPdmConnectionConfig => ({
      ...withoutSavedMode(config),
      ...(!keepIndex && { search_mode: mode }),
      reindex_interval_hours: config.reindex_interval_hours ?? 0,
      reindex_start_minute:
        (config.reindex_interval_hours ?? 0) > 0
          ? (config.reindex_start_minute ?? defaultScheduleStartMinute())
          : null,
      reindex_timezone:
        (config.reindex_interval_hours ?? 0) > 0
          ? (config.reindex_timezone ?? defaultScheduleTimezone())
          : null,
    });

    switch (toolType) {
      case 'postgres':
        return withSchemaSchedule(postgresConfig);
      case 'mysql':
        return withSchemaSchedule(mysqlConfig);
      case 'mssql':
        return withSchemaSchedule(mssqlConfig);
      case 'influxdb':
        return influxdbConfig;
      case 'http_api': {
        const normalized = normalizeHttpApiConnectionConfig(
          httpApiConfig,
          getHttpApiConfiguredSecretFields(),
        );
        if (normalized.auth_mode === 'oauth2') {
          const payload = { ...normalized };
          delete payload.oauth_access_token;
          delete payload.oauth_refresh_token;
          if (!payload.oauth_client_secret) {
            delete payload.oauth_client_secret;
          }
          return payload;
        }
        return normalized;
      }
      case 'odoo_shell':
        return { ...odooConfig, mode: odooConnectionMode };
      case 'ssh_shell':
      case 'solidworks':
      case 'windows_shell': {
        const cleanSshConfig = { ...sshConfig } as SSHShellConnectionConfig &
          Partial<SolidworksConnectionConfig>;
        if (toolType === 'solidworks') {
          delete cleanSshConfig.pdm_tool_id;
          delete cleanSshConfig.pdm_approved_folders;
        }
        const solidworksConfig = {
          ...solidworksOptions,
          pdm_links: pdmLinks,
          shell: 'powershell',
        };
        if (connectionMode === 'quick') {
          const pairedConfig = { ...cleanSshConfig };
          delete pairedConfig.key_path;
          delete pairedConfig.key_content;
          delete pairedConfig.public_key;
          delete pairedConfig.key_passphrase;
          delete pairedConfig.password;
          return toolType === 'solidworks'
            ? { ...pairedConfig, ...solidworksConfig }
            : pairedConfig;
        }
        const manualConfig = { ...cleanSshConfig };
        delete manualConfig.pairing_id;
        delete manualConfig.transport;
        delete manualConfig.host_keys;
        if (toolType === 'solidworks' && (existingTool || createdToolId)) {
          manualConfig.pairing_id = null;
          manualConfig.transport = null;
          manualConfig.host_keys = null;
          for (const field of ['password', 'key_content', 'key_passphrase'] as const) {
            if (!manualConfig[field]) delete manualConfig[field];
          }
        }
        return toolType === 'solidworks' ? { ...manualConfig, ...solidworksConfig } : manualConfig;
      }
      case 'filesystem_indexer':
        // Use the tool name as the index_name (Step 3 Name field)
        return withFilesystemSchedule({
          ...filesystemConfig,
          index_name: name || filesystemConfig.index_name,
        });
      case 'solidworks_pdm':
        return withPdmSchedule(pdmConfig);
    }
  };

  // Shared Docker discovery handlers for container-backed tools
  const handleDiscoverDocker = async () => {
    setLoadingDocker(true);
    try {
      const dockerSSHConfig = getDockerDiscoverySSHConfig();
      const result = await api.discoverDocker(dockerSSHConfig);
      if (result.success) {
        setDockerContainers(result.containers);
        setDockerNetworks(result.networks);
        setCurrentNetwork(result.current_network);
        setCurrentContainer(result.current_container);

        // Auto-select first relevant container if none selected
        if (toolType === 'postgres' && !postgresConfig.container) {
          const firstPg = result.containers.find(
            (c) =>
              c.image.toLowerCase().includes('postgres') && c.name !== result.current_container,
          );
          if (firstPg) {
            setPostgresConfig({
              ...postgresConfig,
              container: firstPg.name,
              docker_network: firstPg.networks[0] || '',
            });
          }
        } else if (toolType === 'mysql' && !mysqlConfig.container) {
          const firstMysql = result.containers.find((c) => {
            const image = c.image.toLowerCase();
            return (
              (image.includes('mysql') || image.includes('mariadb')) &&
              c.name !== result.current_container
            );
          });
          if (firstMysql) {
            setMysqlConfig({
              ...mysqlConfig,
              container: firstMysql.name,
              docker_network: firstMysql.networks[0] || '',
            });
          }
        } else if (toolType === 'odoo_shell' && !odooConfig.container) {
          const odooCandidates = result.containers.filter(
            (c) => c.name !== result.current_container,
          );
          const firstOdoo =
            odooCandidates.find((c) => c.has_odoo) ||
            odooCandidates.find((c) => !isInfrastructureDockerContainer(c)) ||
            odooCandidates[0];
          if (firstOdoo) {
            setOdooConfig({
              ...odooConfig,
              container: firstOdoo.name,
              docker_network: firstOdoo.networks[0] || '',
            });
          }
        }
      }
    } catch (err) {
      console.error('Docker discovery failed:', err);
    } finally {
      setLoadingDocker(false);
    }
  };

  const getFirstDockerContainerForTool = (networkName: string): DockerContainer | undefined => {
    const matchingNetworkContainers = dockerContainers.filter((container) => {
      if (networkName && !container.networks.includes(networkName)) {
        return false;
      }
      if (toolType === 'postgres') {
        return container.image.toLowerCase().includes('postgres');
      }
      if (toolType === 'mysql') {
        const image = container.image.toLowerCase();
        return image.includes('mysql') || image.includes('mariadb');
      }
      if (toolType === 'odoo_shell') {
        return true;
      }
      return false;
    });

    if (toolType === 'odoo_shell') {
      return (
        matchingNetworkContainers.find((c) => c.has_odoo) ||
        matchingNetworkContainers.find((c) => !isInfrastructureDockerContainer(c)) ||
        matchingNetworkContainers[0]
      );
    }

    return matchingNetworkContainers[0];
  };

  const handleDockerNetworkChange = (networkName: string) => {
    const nextContainer = getFirstDockerContainerForTool(networkName)?.name || '';

    if (toolType === 'postgres') {
      const currentContainerStillMatches = Boolean(
        postgresConfig.container &&
        dockerContainers.some(
          (c) =>
            c.name === postgresConfig.container &&
            (!networkName || c.networks.includes(networkName)),
        ),
      );
      setPostgresConfig({
        ...postgresConfig,
        docker_network: networkName,
        container: currentContainerStillMatches ? postgresConfig.container : nextContainer,
      });
    } else if (toolType === 'mysql') {
      const currentContainerStillMatches = Boolean(
        mysqlConfig.container &&
        dockerContainers.some(
          (c) =>
            c.name === mysqlConfig.container && (!networkName || c.networks.includes(networkName)),
        ),
      );
      setMysqlConfig({
        ...mysqlConfig,
        docker_network: networkName,
        container: currentContainerStillMatches ? mysqlConfig.container : nextContainer,
      });
      setMysqlDiscoveredDatabases([]);
    } else if (toolType === 'odoo_shell') {
      const currentContainerStillMatches = Boolean(
        odooConfig.container &&
        dockerContainers.some(
          (c) =>
            c.name === odooConfig.container && (!networkName || c.networks.includes(networkName)),
        ),
      );
      setOdooConfig({
        ...odooConfig,
        docker_network: networkName,
        container: currentContainerStillMatches ? odooConfig.container : nextContainer,
      });
    }
  };

  const handleConnectNetwork = async (e: React.MouseEvent, networkName: string) => {
    e.preventDefault();
    e.stopPropagation();
    setConnectingNetwork(true);
    try {
      const result = await api.connectToNetwork(networkName);
      if (result.success) {
        setCurrentNetwork(networkName);
        handleDockerNetworkChange(networkName);
      }
    } catch (err) {
      console.error('Network connection failed:', err);
    } finally {
      setConnectingNetwork(false);
    }
  };

  // PostgreSQL database discovery handler
  const handleDiscoverDatabases = async () => {
    if (!postgresConfig.host || !postgresConfig.user || !postgresConfig.password) {
      setDatabaseDiscoveryError('Host, user, and password are required to discover databases');
      return;
    }

    setDiscoveringDatabases(true);
    setDatabaseDiscoveryError(null);
    setDiscoveredDatabases([]);

    try {
      const result = await api.discoverPostgresDatabases({
        host: postgresConfig.host,
        port: postgresConfig.port || 5432,
        user: postgresConfig.user,
        password: postgresConfig.password,
        // SSH tunnel fields
        ssh_tunnel_enabled: postgresConfig.ssh_tunnel_enabled,
        ssh_tunnel_host: postgresConfig.ssh_tunnel_host,
        ssh_tunnel_port: postgresConfig.ssh_tunnel_port,
        ssh_tunnel_user: postgresConfig.ssh_tunnel_user,
        ssh_tunnel_password: postgresConfig.ssh_tunnel_password,
        ssh_tunnel_key_path: postgresConfig.ssh_tunnel_key_path,
        ssh_tunnel_key_content: postgresConfig.ssh_tunnel_key_content,
        ssh_tunnel_key_passphrase: postgresConfig.ssh_tunnel_key_passphrase,
      });

      if (result.success) {
        const options = toDatabaseOptions(result);
        setDiscoveredDatabases(options);
        // Auto-select first database if none selected
        const firstAccessible = options.find((db) => db.accessible)?.name;
        if (firstAccessible && !postgresConfig.database) {
          setPostgresConfig({ ...postgresConfig, database: firstAccessible });
        }
      } else {
        setDatabaseDiscoveryError(result.error || 'Discovery failed');
      }
    } catch (err) {
      setDatabaseDiscoveryError(err instanceof Error ? err.message : 'Discovery failed');
    } finally {
      setDiscoveringDatabases(false);
    }
  };

  // MSSQL database discovery handler
  const handleDiscoverMssqlDatabases = async () => {
    if (!mssqlConfig.host || !mssqlConfig.user || !mssqlConfig.password) {
      setMssqlDatabaseDiscoveryError('Host, user, and password are required to discover databases');
      return;
    }

    setMssqlDiscoveringDatabases(true);
    setMssqlDatabaseDiscoveryError(null);
    setMssqlDiscoveredDatabases([]);

    try {
      const result = await api.discoverMssqlDatabases({
        host: mssqlConfig.host,
        port: mssqlConfig.port || 1433,
        user: mssqlConfig.user,
        password: mssqlConfig.password,
        // SSH tunnel fields
        ssh_tunnel_enabled: mssqlConfig.ssh_tunnel_enabled,
        ssh_tunnel_host: mssqlConfig.ssh_tunnel_host,
        ssh_tunnel_port: mssqlConfig.ssh_tunnel_port,
        ssh_tunnel_user: mssqlConfig.ssh_tunnel_user,
        ssh_tunnel_password: mssqlConfig.ssh_tunnel_password,
        ssh_tunnel_key_path: mssqlConfig.ssh_tunnel_key_path,
        ssh_tunnel_key_content: mssqlConfig.ssh_tunnel_key_content,
        ssh_tunnel_key_passphrase: mssqlConfig.ssh_tunnel_key_passphrase,
      });

      if (result.success) {
        const options = toDatabaseOptions(result);
        setMssqlDiscoveredDatabases(options);
        // Auto-select first database if none selected
        const firstAccessible = options.find((db) => db.accessible)?.name;
        if (firstAccessible && !mssqlConfig.database) {
          setMssqlConfig({ ...mssqlConfig, database: firstAccessible });
        }
      } else {
        setMssqlDatabaseDiscoveryError(result.error || 'Discovery failed');
      }
    } catch (err) {
      setMssqlDatabaseDiscoveryError(err instanceof Error ? err.message : 'Discovery failed');
    } finally {
      setMssqlDiscoveringDatabases(false);
    }
  };

  // MySQL/MariaDB database discovery handler
  const handleDiscoverMysqlDatabases = async () => {
    // For container mode, we just need the container name
    if (mysqlConnectionMode === 'container') {
      if (!mysqlConfig.container) {
        setMysqlDatabaseDiscoveryError('Container name is required to discover databases');
        return;
      }
    } else {
      // For direct mode, need host, user, password
      if (!mysqlConfig.host || !mysqlConfig.user || !mysqlConfig.password) {
        setMysqlDatabaseDiscoveryError(
          'Host, user, and password are required to discover databases',
        );
        return;
      }
    }

    setMysqlDiscoveringDatabases(true);
    setMysqlDatabaseDiscoveryError(null);
    setMysqlDiscoveredDatabases([]);

    try {
      const result = await api.discoverMysqlDatabases(
        mysqlConnectionMode === 'container'
          ? {
              container: mysqlConfig.container,
              docker_network: mysqlConfig.docker_network,
            }
          : {
              host: mysqlConfig.host,
              port: mysqlConfig.port || 3306,
              user: mysqlConfig.user,
              password: mysqlConfig.password,
              // SSH tunnel fields
              ssh_tunnel_enabled: mysqlConfig.ssh_tunnel_enabled,
              ssh_tunnel_host: mysqlConfig.ssh_tunnel_host,
              ssh_tunnel_port: mysqlConfig.ssh_tunnel_port,
              ssh_tunnel_user: mysqlConfig.ssh_tunnel_user,
              ssh_tunnel_password: mysqlConfig.ssh_tunnel_password,
              ssh_tunnel_key_path: mysqlConfig.ssh_tunnel_key_path,
              ssh_tunnel_key_content: mysqlConfig.ssh_tunnel_key_content,
              ssh_tunnel_key_passphrase: mysqlConfig.ssh_tunnel_key_passphrase,
            },
      );

      if (result.success) {
        const options = toDatabaseOptions(result);
        setMysqlDiscoveredDatabases(options);
        // Auto-select first database if none selected
        const firstAccessible = options.find((db) => db.accessible)?.name;
        if (firstAccessible && !mysqlConfig.database) {
          setMysqlConfig({ ...mysqlConfig, database: firstAccessible });
        }
      } else {
        setMysqlDatabaseDiscoveryError(result.error || 'Discovery failed');
      }
    } catch (err) {
      setMysqlDatabaseDiscoveryError(err instanceof Error ? err.message : 'Discovery failed');
    } finally {
      setMysqlDiscoveringDatabases(false);
    }
  };

  // InfluxDB bucket discovery handler
  const handleDiscoverInfluxdbBuckets = async () => {
    if (!influxdbConfig.host || !influxdbConfig.token || !influxdbConfig.org) {
      setInfluxdbBucketDiscoveryError(
        'Host, token, and organization are required to discover buckets',
      );
      return;
    }

    setInfluxdbDiscoveringBuckets(true);
    setInfluxdbBucketDiscoveryError(null);
    setInfluxdbDiscoveredBuckets([]);

    try {
      const result = await api.discoverInfluxdbBuckets({
        host: influxdbConfig.host,
        port: influxdbConfig.port || 8086,
        use_https: influxdbConfig.use_https ?? false,
        token: influxdbConfig.token,
        org: influxdbConfig.org,
        // SSH tunnel fields
        ssh_tunnel_enabled: influxdbConfig.ssh_tunnel_enabled,
        ssh_tunnel_host: influxdbConfig.ssh_tunnel_host,
        ssh_tunnel_port: influxdbConfig.ssh_tunnel_port,
        ssh_tunnel_user: influxdbConfig.ssh_tunnel_user,
        ssh_tunnel_password: influxdbConfig.ssh_tunnel_password,
        ssh_tunnel_key_path: influxdbConfig.ssh_tunnel_key_path,
        ssh_tunnel_key_content: influxdbConfig.ssh_tunnel_key_content,
        ssh_tunnel_key_passphrase: influxdbConfig.ssh_tunnel_key_passphrase,
      });

      if (result.success) {
        const options =
          result.database_options && result.database_options.length > 0
            ? result.database_options
            : result.buckets.map((name) => ({ name, accessible: true }));
        setInfluxdbDiscoveredBuckets(options);
        const firstAccessible = options.find((bucket) => bucket.accessible)?.name;
        if (firstAccessible && !influxdbConfig.bucket) {
          setInfluxdbConfig({ ...influxdbConfig, bucket: firstAccessible });
        }
      } else {
        setInfluxdbBucketDiscoveryError(result.error || 'Discovery failed');
      }
    } catch (err) {
      setInfluxdbBucketDiscoveryError(err instanceof Error ? err.message : 'Discovery failed');
    } finally {
      setInfluxdbDiscoveringBuckets(false);
    }
  };

  // SSH Key generation handler
  const handleGenerateSSHKey = async () => {
    setGeneratingKey(true);
    setError(null);
    try {
      // Get passphrase from the appropriate config
      const passphrase =
        toolType === 'odoo_shell' ? odooConfig.ssh_key_passphrase : sshConfig.key_passphrase;
      const result = await api.generateSSHKeypair(name || 'ragtime', passphrase || undefined);
      // Store the keys in the appropriate config
      if (toolType === 'odoo_shell') {
        setOdooConfig({
          ...odooConfig,
          ssh_key_content: result.private_key,
          ssh_public_key: result.public_key,
          ssh_key_path: '', // Clear path when using content
          // Keep the passphrase that was set before generation
        });
      } else if (
        toolType === 'ssh_shell' ||
        toolType === 'windows_shell' ||
        toolType === 'solidworks'
      ) {
        setSshConfig({
          ...sshConfig,
          key_content: result.private_key,
          public_key: result.public_key,
          key_path: '', // Clear path when using content
          // Keep the passphrase that was set before generation
        });
      }
      setGeneratedPublicKey(result.public_key);
      // Stay on generate tab to show the public key for copying
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to generate SSH keypair');
    } finally {
      setGeneratingKey(false);
    }
  };

  // Copy public key to clipboard
  const handleCopyPublicKey = async () => {
    const pubKey = toolType === 'odoo_shell' ? odooConfig.ssh_public_key : sshConfig.public_key;
    if (pubKey) {
      await navigator.clipboard.writeText(pubKey);
      setKeyCopied(true);
      setTimeout(() => setKeyCopied(false), 2000);
    }
  };

  // SSH Tunnel key generation handler (for database tools)
  const handleGenerateTunnelSSHKey = async () => {
    setSshTunnelGeneratingKey(true);
    setError(null);
    try {
      // Get passphrase and config based on current tool type
      let passphrase: string | undefined;
      if (toolType === 'postgres') {
        passphrase = postgresConfig.ssh_tunnel_key_passphrase;
      } else if (toolType === 'mysql') {
        passphrase = mysqlConfig.ssh_tunnel_key_passphrase;
      } else if (toolType === 'mssql') {
        passphrase = mssqlConfig.ssh_tunnel_key_passphrase;
      } else if (toolType === 'influxdb') {
        passphrase = influxdbConfig.ssh_tunnel_key_passphrase;
      } else if (toolType === 'solidworks_pdm') {
        passphrase = pdmConfig.ssh_tunnel_key_passphrase;
      }

      const result = await api.generateSSHKeypair(name || 'tunnel', passphrase || undefined);

      // Store the keys in the appropriate config
      if (toolType === 'postgres') {
        setPostgresConfig({
          ...postgresConfig,
          ssh_tunnel_key_content: result.private_key,
          ssh_tunnel_public_key: result.public_key,
          ssh_tunnel_key_path: '',
        });
      } else if (toolType === 'mysql') {
        setMysqlConfig({
          ...mysqlConfig,
          ssh_tunnel_key_content: result.private_key,
          ssh_tunnel_public_key: result.public_key,
          ssh_tunnel_key_path: '',
        });
      } else if (toolType === 'mssql') {
        setMssqlConfig({
          ...mssqlConfig,
          ssh_tunnel_key_content: result.private_key,
          ssh_tunnel_public_key: result.public_key,
          ssh_tunnel_key_path: '',
        });
      } else if (toolType === 'influxdb') {
        setInfluxdbConfig({
          ...influxdbConfig,
          ssh_tunnel_key_content: result.private_key,
          ssh_tunnel_public_key: result.public_key,
          ssh_tunnel_key_path: '',
        });
      } else if (toolType === 'solidworks_pdm') {
        setPdmConfig({
          ...pdmConfig,
          ssh_tunnel_key_content: result.private_key,
          ssh_tunnel_public_key: result.public_key,
          ssh_tunnel_key_path: '',
        });
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to generate SSH keypair');
    } finally {
      setSshTunnelGeneratingKey(false);
    }
  };

  // Copy SSH tunnel public key to clipboard
  const handleCopyTunnelPublicKey = async () => {
    let pubKey: string | undefined;
    if (toolType === 'postgres') {
      pubKey = postgresConfig.ssh_tunnel_public_key;
    } else if (toolType === 'mysql') {
      pubKey = mysqlConfig.ssh_tunnel_public_key;
    } else if (toolType === 'mssql') {
      pubKey = mssqlConfig.ssh_tunnel_public_key;
    } else if (toolType === 'influxdb') {
      pubKey = influxdbConfig.ssh_tunnel_public_key;
    } else if (toolType === 'solidworks_pdm') {
      pubKey = pdmConfig.ssh_tunnel_public_key;
    }
    if (pubKey) {
      await navigator.clipboard.writeText(pubKey);
      setSshTunnelKeyCopied(true);
      setTimeout(() => setSshTunnelKeyCopied(false), 2000);
    }
  };

  const handleGenerateDockerSSHKey = async () => {
    setDockerSSHGeneratingKey(true);
    setError(null);
    try {
      const dockerConfig = getCurrentDockerSSHConfig();
      const result = await api.generateSSHKeypair(
        name || 'docker',
        dockerConfig.docker_ssh_key_passphrase || undefined,
      );
      updateCurrentDockerSSHConfig({
        docker_ssh_key_content: result.private_key,
        docker_ssh_public_key: result.public_key,
        docker_ssh_key_path: '',
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to generate SSH keypair');
    } finally {
      setDockerSSHGeneratingKey(false);
    }
  };

  const handleCopyDockerSSHPublicKey = async () => {
    const pubKey = getCurrentDockerSSHConfig().docker_ssh_public_key;
    if (pubKey) {
      await navigator.clipboard.writeText(pubKey);
      setDockerSSHKeyCopied(true);
      setTimeout(() => setDockerSSHKeyCopied(false), 2000);
    }
  };

  const wizardSteps = getWizardSteps();
  const getCurrentStepIndex = () => wizardSteps.indexOf(currentStep);

  useEffect(() => {
    if (currentStep !== 'solidworks') {
      setSolidworksHostBusy(false);
    } else if (focusScripts.current) {
      focusScripts.current = false;
      document.getElementById('solidworks-allow-scripts')?.focus();
    }
    if (currentStep !== 'solidworks_pdm_links') setPdmPanelReady(false);
  }, [currentStep]);

  const canNavigateToStep = (stepIndex: number): boolean => {
    if (savingIndex || editingSearch || webhookOnly) return false;
    if (pendingIndexActivation && stepIndex < wizardSteps.indexOf('access')) return false;
    if (toolType === 'solidworks' && (saving || testing || solidworksActionBusy || pdmBusy))
      return false;
    // Can always go back to previous steps
    if (stepIndex <= getCurrentStepIndex()) return true;
    if (requiresHttpApiEditHydration && httpApiHydrationStatus !== 'loaded') return false;
    // Can only go forward one step at a time, and current step must be valid
    if (stepIndex === getCurrentStepIndex() + 1 && canProceed()) return true;
    return false;
  };

  const goToStep = (step: WizardStep) => {
    const stepIndex = wizardSteps.indexOf(step);
    if (canNavigateToStep(stepIndex)) {
      if (
        toolType === 'solidworks' &&
        currentStep === 'connection' &&
        stepIndex > getCurrentStepIndex()
      ) {
        void goToNextStep();
        return;
      }
      setCurrentStep(step);
      setTestResult(null);
      setError(null);
    }
  };

  const goToNextStep = async () => {
    if (toolType === 'solidworks' && currentStep === 'connection' && connectionMode === 'manual') {
      setSaving(true);
      try {
        const toolId = existingTool?.id ?? createdToolId;
        if (toolId) {
          await api.updateToolConfig(toolId, {
            connection_config: getConnectionConfig(),
            allow_write: effectiveAllowWrite,
          });
        } else {
          const draft = await api.createToolConfig({
            name: 'SolidWorks (setup draft)',
            description: 'SolidWorks setup draft',
            tool_type: 'solidworks',
            connection_config: getConnectionConfig(),
            allow_write: effectiveAllowWrite,
            enabled: false,
          });
          setCreatedToolId(draft.id);
        }
        setSolidworksManualSaved(true);
      } catch (err) {
        setError(
          `Could not save the connection: ${err instanceof Error ? err.message : 'Unknown error'}`,
        );
        return;
      } finally {
        setSaving(false);
      }
    }
    const currentIndex = getCurrentStepIndex();
    if (currentIndex < wizardSteps.length - 1) {
      setCurrentStep(wizardSteps[currentIndex + 1]);
      setTestResult(null);
      setError(null);
    }
  };

  const goToPreviousStep = () => {
    const currentIndex = getCurrentStepIndex();
    if (currentIndex > 0) {
      // Skip type step if editing
      const prevIndex = currentIndex - 1;
      if (isEditing && wizardSteps[prevIndex] === 'type') {
        return;
      }
      setCurrentStep(wizardSteps[prevIndex]);
      setTestResult(null);
      setError(null);
    }
  };

  /** A failed SolidWorks test is shown as a result next to the button, not as the top-of-card banner. */
  const testSolidworksConnection = async (): Promise<ToolTestResponse> => {
    try {
      const toolId = existingTool?.id ?? createdToolId;
      if (!toolId) throw new Error('Save the connection first');
      await api.updateToolConfig(toolId, {
        connection_config: getConnectionConfig(),
        timeout_max_seconds: timeoutMaxSeconds,
        allow_write: effectiveAllowWrite,
      });
      return await api.testSavedToolConnection(toolId);
    } catch (err) {
      return {
        success: false,
        message: err instanceof Error ? err.message : 'Test failed',
        details: {},
      };
    }
  };

  // A result describes the current setup: any change to it, or to the host status, clears it.
  const handleSolidworksHostStatus = (next: SolidworksHostStatus | null) => {
    if (JSON.stringify(next) !== JSON.stringify(solidworksHostStatus)) {
      setTestResult(null);
      const changedIds = pdmLinks
        .filter(({ pdm_tool_id: id }) => {
          const database = (
            pdmTargets[id]?.tool.connection_config as SolidworksPdmConnectionConfig | undefined
          )?.database;
          const evidence = (status: SolidworksHostStatus | null) => {
            const view = findMatchingView(status?.pdm?.views ?? [], database);
            const linked = findLinkedVaultStatus(status, id);
            return JSON.stringify({
              running: status?.running,
              account: status?.account?.name,
              interactive: status?.session?.interactive,
              state: resolveMachineState(status, database, id),
              view,
              linked: linked && { user: linked.user, root: linked.root, problem: linked.problem },
            });
          };
          return evidence(solidworksHostStatus) !== evidence(next);
        })
        .map((link) => link.pdm_tool_id);
      setPdmRightsMap((previous) => omitPdmEntries(previous, changedIds));
      setPdmAccessMap((previous) => omitPdmEntries(previous, changedIds));
    }
    setSolidworksHostStatus(next);
  };
  const handleSolidworksOptionsChange = (next: SolidworksOptions) => {
    setSolidworksOptions(next);
    setTestResult(null);
  };
  const handleSolidworksScriptsChange = (allow_scripts: boolean) => {
    handleSolidworksOptionsChange({ ...solidworksOptions, allow_scripts });
  };
  const handlePdmLinksChange = (next: SolidworksPdmLinkConfig[]) => {
    const changedIds = pdmLinks
      .filter(
        (link) =>
          JSON.stringify(link) !==
          JSON.stringify(next.find((item) => item.pdm_tool_id === link.pdm_tool_id)),
      )
      .map((link) => link.pdm_tool_id);
    const removedIds = changedIds.filter((id) => !next.some((link) => link.pdm_tool_id === id));
    setPdmRightsMap((previous) => omitPdmEntries(previous, changedIds));
    setPdmAccessMap((previous) => omitPdmEntries(previous, changedIds));
    setPdmTargets((previous) => omitPdmEntries(previous, removedIds));
    setPdmResolutions((previous) => {
      const resolutions = omitPdmEntries(previous, removedIds);
      for (const link of next) {
        if (!pdmLinks.some((item) => item.pdm_tool_id === link.pdm_tool_id))
          resolutions[link.pdm_tool_id] = 'loading';
      }
      return resolutions;
    });
    setPdmLinks(next);
    setTestResult(null);
  };
  const handleSolidworksTimeoutChange = (seconds: number) => {
    setTimeoutMaxSeconds(seconds);
    setTestResult(null);
  };
  /**
   * Changing the tool type to or from SolidWorks detaches the draft (left disabled in the list),
   * so the final save creates the newly selected type instead of updating the SolidWorks record.
   */
  const detachSolidworksDraft = () => {
    setCreatedToolId(null);
    setRemotePairingId(null);
    setRemotePairingStatus(null);
    setSshConfig((current) => ({ ...current, pairing_id: null }));
    setSolidworksManualSaved(false);
    setSolidworksHostStatus(null);
    setPdmLinks([]);
    setPdmTargets({});
    setPdmRightsMap({});
    setPdmResolutions({});
    setPdmBusy(false);
    setAllowWrite(false);
    setTestResult(null);
  };

  const handleTestConnection = async () => {
    if (needsSearchMode) return;
    setTesting(true);
    setTestResult(null);
    setError(null);

    try {
      if (toolType === 'solidworks') {
        setTestResult(await testSolidworksConnection());
        return;
      }
      const savedRemoteToolId =
        (toolType === 'ssh_shell' || toolType === 'windows_shell') &&
        connectionMode === 'quick' &&
        remotePairingStatus === 'paired'
          ? (existingTool?.id ?? createdToolId)
          : null;
      if (savedRemoteToolId) {
        const result = await api.testSavedToolConnection(savedRemoteToolId);
        setTestResult(result);
      } else if (toolType === 'http_api' && isEditing && existingTool) {
        await api.updateToolConfig(existingTool.id, {
          name,
          description,
          connection_config: getConnectionConfig(),
          max_results: maxResults,
          timeout_max_seconds: timeoutMaxSeconds,
          allow_write: allowWrite,
        });
        const result = await api.testSavedToolConnection(existingTool.id);
        setTestResult(result);
      } else {
        // Auto-save when editing an existing tool before testing
        if (isEditing && existingTool) {
          await api.updateToolConfig(existingTool.id, {
            name,
            description,
            connection_config: getConnectionConfig(),
            max_results: maxResults,
            timeout_max_seconds: timeoutMaxSeconds,
            allow_write: allowWrite,
          });
        }

        const result = await api.testToolConnection({
          tool_type: toolType,
          connection_config: getConnectionConfig(),
        });
        setTestResult(result);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Test failed');
    } finally {
      setTesting(false);
    }
  };

  useEffect(() => {
    setAccessPolicy((current) => ({
      ...current,
      tool_id: existingTool?.id ?? createdToolId ?? current.tool_id,
    }));
  }, [createdToolId, existingTool?.id]);

  const loadAccess = useCallback(async () => {
    if (!capabilities.allowUserAccessControl) return;
    accessRequestIdRef.current += 1;
    const requestId = accessRequestIdRef.current;
    const isCurrentRequest = () => accessRequestIdRef.current === requestId;
    setAccessLoading(Boolean(existingTool));
    setAccessLoadError(null);
    setAccessPolicyLoaded(!existingTool);

    try {
      const [users, groups, policy] = await Promise.all([
        api.listUsers(),
        api.listAuthGroups(),
        existingTool
          ? api.getToolAccessPolicy(existingTool.id)
          : Promise.resolve(createDefaultToolAccessPolicy()),
      ]);
      if (!isCurrentRequest()) return;
      setAccessUserOptions(toToolAccessUserOptions(users));
      setAccessGroupOptions(toToolAccessGroupOptions(groups));
      setAccessPolicy(policy);
      setAccessPolicyLoaded(true);
    } catch (err) {
      if (isCurrentRequest()) {
        setAccessLoadError(err instanceof Error ? err.message : 'Failed to load access policy');
      }
    } finally {
      if (isCurrentRequest()) {
        setAccessLoading(false);
      }
    }
  }, [existingTool, capabilities.allowUserAccessControl]);

  useEffect(() => {
    void loadAccess();
    return () => {
      // Invalidate any in-flight load for the previous tool or capability state.
      accessRequestIdRef.current += 1;
    };
  }, [loadAccess]);

  // Filesystem analysis handlers
  const handleStartFilesystemAnalysis = async () => {
    if (needsSearchMode || editingSearch || saving) return;
    const session = folderSession.current;
    // Auto-generate name from path basename if not provided
    let toolName = name.trim();
    if (!toolName && filesystemConfig.base_path) {
      const pathParts = filesystemConfig.base_path.split('/').filter(Boolean);
      const basename = pathParts[pathParts.length - 1] || 'filesystem';
      toolName = basename.charAt(0).toUpperCase() + basename.slice(1);
      setName(toolName);
    }

    setFsAnalyzing(true);
    setFsAnalysisJob(null);
    setFsExclusionsApplied(false);
    setError(null);

    try {
      let toolId = existingTool?.id || folderDraftId || createdToolId;

      if (toolId) {
        // Update existing tool config
        await api.updateToolConfig(toolId, {
          name: toolName,
          description,
          connection_config: getConnectionConfig(),
          max_results: maxResults,
          timeout_max_seconds: timeoutMaxSeconds,
          allow_write: allowWrite,
        });
      } else {
        // Analysis needs an ID, but must not start indexing the draft.
        const request: CreateToolConfigRequest = {
          name: toolName,
          tool_type: toolType,
          enabled: false,
          skip_indexing: true,
          description,
          connection_config: getConnectionConfig(),
          max_results: maxResults,
          timeout_max_seconds: timeoutMaxSeconds,
          allow_write: allowWrite,
        };
        const created = await api.createToolConfig(request);
        if (session !== folderSession.current) return;
        if (!created.id || !isFolderDraft(created)) {
          throw new Error(
            'Could not confirm a disabled folder draft. Check Tools before retrying.',
          );
        }
        toolId = created.id;
        setFolderDraftId(toolId);
      }

      // Start analysis
      if (session !== folderSession.current) return;
      const job = await api.startFilesystemAnalysis(toolId);
      if (session !== folderSession.current) return;
      setFsAnalysisJobId(job.id);
      setFsAnalysisJob(job);

      // Poll for completion
      pollFilesystemAnalysis(toolId, job.id, session);
    } catch (err) {
      if (session !== folderSession.current) return;
      setError(err instanceof Error ? err.message : 'Failed to start analysis');
      setFsAnalyzing(false);
    }
  };

  const pollFilesystemAnalysis = async (toolId: string, jobId: string, session: number) => {
    if (session !== folderSession.current) return;
    try {
      const job = await api.getFilesystemAnalysisJob(toolId, jobId);
      if (session !== folderSession.current) return;
      setFsAnalysisJob(job);

      if (job.status === 'completed' || job.status === 'failed') {
        setFsAnalyzing(false);
        if (job.status === 'completed' && job.result) {
          setFsAnalysisExpanded(true);
        }
      } else {
        // Continue polling
        setTimeout(() => pollFilesystemAnalysis(toolId, jobId, session), 500);
      }
    } catch (err) {
      if (session !== folderSession.current) return;
      setError(err instanceof Error ? err.message : 'Failed to get analysis status');
      setFsAnalyzing(false);
    }
  };

  const handleApplyFsExclusions = () => {
    if (!fsAnalysisJob?.result?.suggested_exclusions) return;

    const currentExclusions = filesystemConfig.exclude_patterns || [];
    const newExclusions = fsAnalysisJob.result.suggested_exclusions.filter(
      (pattern: string) => !currentExclusions.includes(pattern),
    );

    if (newExclusions.length > 0) {
      setFilesystemConfig({
        ...filesystemConfig,
        exclude_patterns: [...currentExclusions, ...newExclusions],
      });
    }
    setFsExclusionsApplied(true);
    setFsAdvancedOpen(true); // Expand advanced section to show applied exclusions
  };

  const activateWebhook = async (toolId: string) => {
    setWebhookOnly(true);
    const activationResult = await api.enablePdmWebhook(toolId);
    setPdmWebhookActivationResult(activationResult);
    setConfigurePdmWebhookAfterCreate(false);
    setSaving(false);
  };

  const handleSave = async () => {
    if (saving || needsSearchMode || editingSearch) return;
    const session = folderSession.current;
    setSaving(true);
    setError(null);

    try {
      let savedToolId = existingTool?.id || folderDraftId || createdToolId;
      if (webhookOnly && savedToolId) {
        await activateWebhook(savedToolId);
        return;
      }
      const activateIndex =
        pendingIndexActivation ||
        (!savedToolId && (schemaEnabled || toolType === 'solidworks_pdm'));
      const enablingSchema = schemaEnabled && !savedSchemaEnabled;
      const connectionConfig = getConnectionConfig();
      const toolFields = {
        name,
        description,
        connection_config: connectionConfig,
        max_results: maxResults,
        timeout_max_seconds: timeoutMaxSeconds,
        allow_write: effectiveAllowWrite,
      };

      if (savedToolId && !activatingFolder && !activateIndex && !enablingSchema) {
        await api.updateToolConfig(savedToolId, {
          ...toolFields,
          ...((remotePairingId || createdToolId) && {
            enabled: true,
          }),
        });
      } else if (!savedToolId) {
        const request: CreateToolConfigRequest = {
          ...toolFields,
          tool_type: toolType,
          ...(activateIndex && { enabled: false }),
          ...(mountOnly && { skip_indexing: true }),
        };
        const created = await api.createToolConfig(request);
        if ((newFilesystem || activateIndex) && session !== folderSession.current) return;
        savedToolId = created.id;
        setCreatedToolId(created.id);
        if (activateIndex) setPendingIndexActivation(true);
      }

      if (!savedToolId) {
        throw new Error('Tool save did not return an id');
      }

      // An existing tool's policy is written only after it loaded, so a failed load never blanks it.
      if (capabilities.allowUserAccessControl && (!existingTool || accessPolicyLoaded)) {
        await api.updateToolAccessPolicy(
          savedToolId,
          normalizePolicyForCapability(
            {
              ...accessPolicy,
              tool_id: savedToolId,
              users: stripEmptyAccessEntries(accessPolicy.users),
              groups: stripEmptyAccessEntries(accessPolicy.groups),
            },
            { supportsWrite: toolSupportsWrite },
          ),
        );
      }

      if (activatingFolder || activateIndex) {
        if (session !== folderSession.current) return;
        // SQL and PDM were created with their final settings. Only folder drafts need edits.
        await api.updateToolConfig(savedToolId, {
          ...(activatingFolder && toolFields),
          enabled: true,
        });
        setPendingIndexActivation(false);
        try {
          if (activatingFolder) await api.triggerFilesystemIndex(savedToolId);
          else if (indexesSchema) await api.triggerSchemaIndex(savedToolId);
          else await api.triggerPdmIndex(savedToolId);
        } catch {
          setStartUnconfirmed(true);
          if (toolType !== 'solidworks_pdm' || !configurePdmWebhookAfterCreate) return;
        }
      } else if (enablingSchema) {
        if (session !== folderSession.current) return;
        // Updating a saved SQL tool from schema off to on starts the job on the server.
        await api.updateToolConfig(savedToolId, toolFields);
      }

      if (!existingTool && toolType === 'solidworks_pdm' && configurePdmWebhookAfterCreate) {
        await activateWebhook(savedToolId);
        return;
      }

      onSave();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save');
      setSaving(false);
    }
  };

  const canProceed = (): boolean => {
    if (currentStep === 'connection' && (needsSearchMode || editingSearch)) return false;
    if (newFilesystem && fsAnalyzing && !folderDraftId) return false;
    // A status check blocks Continue too; Back and the options only wait for actions.
    if (
      toolType === 'solidworks' &&
      (saving ||
        testing ||
        (currentStep === 'solidworks' && solidworksHostBusy) ||
        pdmBusy ||
        (currentStep === 'solidworks_pdm_links' && !pdmPanelReady) ||
        (currentStep === 'solidworks_pdm_links' &&
          Object.values(pdmResolutions).includes('loading')))
    )
      return false;
    if (requiresHttpApiEditHydration && httpApiHydrationStatus !== 'loaded') {
      return false;
    }

    switch (currentStep) {
      case 'type':
        return true;
      case 'connection':
        return validateConnection();
      case 'solidworks':
      case 'solidworks_pdm_links':
        return true;
      case 'authentication':
        return validateHttpApiAuthentication();
      case 'api_details':
        return true;
      case 'execution_constraints':
        // Optional, but if entering manually must be valid?
        // For now just allow proceeding (empty = no constraints or root)
        return true;
      case 'pdm_filtering':
        // Must have at least one file extension selected
        return (pdmConfig.file_extensions?.length ?? 0) > 0;
      case 'description':
        return name.trim().length > 0;
      case 'options':
        return true;
      case 'access':
        return !accessLoading && !accessLoadError;
      case 'review':
        return true;
    }
  };

  const getHttpApiConfiguredSecretFields = (): HttpApiSecretField[] => {
    if (existingTool?.tool_type !== 'http_api') {
      return [];
    }

    return existingTool.configured_secret_fields as HttpApiSecretField[];
  };

  const validateHttpApiAuthentication = (): boolean => {
    if (toolType !== 'http_api') {
      return true;
    }

    const normalizedConfig = normalizeHttpApiConnectionConfig(
      httpApiConfig,
      getHttpApiConfiguredSecretFields(),
    );
    const configuredSecrets = new Set(getHttpApiConfiguredSecretFields());
    const hasSavedHeaderSecret = (
      prefix: 'request_headers' | 'token_request_headers',
      name: string,
    ): boolean => {
      const trimmedName = name.trim().toLowerCase();
      if (!trimmedName) {
        return false;
      }
      return getHttpApiConfiguredSecretFields().some((field) => {
        if (!field.startsWith(`${prefix}.`)) {
          return false;
        }
        return field.slice(prefix.length + 1).toLowerCase() === trimmedName;
      });
    };
    const hasSecret = (field: HttpApiFixedSecretField): boolean =>
      typeof httpApiConfig[field] === 'string'
        ? httpApiConfig[field] !== ''
        : configuredSecrets.has(field);
    const hasSavedScopedSecret = (path: HttpApiSecretField): boolean => configuredSecrets.has(path);
    const hasDuplicateHeaderNames = (rows: typeof normalizedConfig.request_headers): boolean => {
      const seen = new Set<string>();
      for (const row of rows ?? []) {
        const trimmedName = row.name.trim().toLowerCase();
        if (!trimmedName) {
          continue;
        }
        if (seen.has(trimmedName)) {
          return true;
        }
        seen.add(trimmedName);
      }
      return false;
    };
    const hasDuplicateBodyFieldNames = (
      rows: typeof normalizedConfig.token_request_fields,
    ): boolean => {
      const seen = new Set<string>();
      for (const row of rows ?? []) {
        const trimmedName = row.name.trim();
        if (!trimmedName) {
          continue;
        }
        if (seen.has(trimmedName)) {
          return true;
        }
        seen.add(trimmedName);
      }
      return false;
    };
    const bodyFieldRowsAreValid = (
      rows: typeof normalizedConfig.token_request_fields,
      prefix: 'token_request_fields' | 'request_body_fields',
    ): boolean =>
      (rows ?? []).every((row) => {
        if (!row.name.trim()) {
          return false;
        }
        if (row.secret) {
          return (
            Boolean(row.value) ||
            hasSavedScopedSecret(`${prefix}.${row.name}` as HttpApiSecretField)
          );
        }
        return Boolean(row.value);
      });
    const headerRowsAreValid = (
      rows: typeof normalizedConfig.request_headers,
      prefix: 'request_headers' | 'token_request_headers',
    ): boolean =>
      (rows ?? []).every(
        (row) =>
          Boolean(row.name.trim()) &&
          (Boolean(row.value) || hasSavedHeaderSecret(prefix, row.name)),
      );
    const tokenFieldRows = normalizedConfig.token_request_fields ?? [];
    const requestBodyFieldRows = normalizedConfig.request_body_fields ?? [];
    const tokenFieldRowsAreValid = bodyFieldRowsAreValid(tokenFieldRows, 'token_request_fields');
    const requestBodyFieldRowsAreValid = bodyFieldRowsAreValid(
      requestBodyFieldRows,
      'request_body_fields',
    );
    const requestBodyIsValid =
      !hasDuplicateBodyFieldNames(requestBodyFieldRows) && requestBodyFieldRowsAreValid;

    switch (httpApiConfig.auth_mode ?? 'none') {
      case 'none':
        return true;
      case 'headers':
        return (
          ((normalizedConfig.request_headers?.length ?? 0) > 0 ||
            requestBodyFieldRows.length > 0) &&
          !hasDuplicateHeaderNames(normalizedConfig.request_headers) &&
          headerRowsAreValid(normalizedConfig.request_headers, 'request_headers') &&
          requestBodyIsValid
        );
      case 'api_key':
        return Boolean(httpApiConfig.api_key_name && hasSecret('api_key'));
      case 'basic':
        return Boolean(httpApiConfig.basic_username && hasSecret('basic_password'));
      case 'bearer':
        return hasSecret('bearer_token');
      case 'login_exchange':
        return Boolean(
          httpApiConfig.login_path && httpApiConfig.login_username && hasSecret('login_password'),
        );
      case 'token_exchange':
        return Boolean(
          (normalizedConfig.token_url?.trim() || normalizedConfig.login_path?.trim()) &&
          normalizedConfig.token_response_path?.trim() &&
          tokenFieldRows.length > 0 &&
          !hasDuplicateBodyFieldNames(tokenFieldRows) &&
          tokenFieldRowsAreValid &&
          !hasDuplicateHeaderNames(normalizedConfig.token_request_headers) &&
          headerRowsAreValid(normalizedConfig.token_request_headers, 'token_request_headers') &&
          !hasDuplicateHeaderNames(normalizedConfig.request_headers) &&
          headerRowsAreValid(normalizedConfig.request_headers, 'request_headers') &&
          requestBodyIsValid,
        );
      case 'oauth2': {
        const flow = httpApiConfig.oauth_flow ?? 'device_code';
        const hasSavedCredential =
          configuredSecrets.has('oauth_access_token') ||
          configuredSecrets.has('oauth_refresh_token');
        const hasSession = Boolean(httpApiConfig.oauth_session_id);
        const hasClientSecret =
          (httpApiConfig.oauth_client_auth_method ?? 'none') === 'none' ||
          hasSecret('oauth_client_secret');
        return Boolean(
          httpApiConfig.oauth_issuer_url?.trim() &&
          httpApiConfig.oauth_client_id?.trim() &&
          httpApiConfig.oauth_token_url?.trim() &&
          httpApiConfig.oauth_scopes?.length &&
          (flow === 'device_code'
            ? httpApiConfig.oauth_device_authorization_url?.trim()
            : httpApiConfig.oauth_authorization_url?.trim()) &&
          hasClientSecret &&
          (hasSession || hasSavedCredential),
        );
      }
    }
  };

  const validateConnection = (): boolean => {
    const hasRemoteDockerAuth = (config: DockerSSHConfig): boolean =>
      Boolean(
        config.docker_ssh_host &&
        config.docker_ssh_user &&
        (config.docker_ssh_key_content || config.docker_ssh_key_path || config.docker_ssh_password),
      );

    switch (toolType) {
      case 'http_api':
        return Boolean(httpApiConfig.base_url);
      case 'postgres':
        // Either host or container must be specified
        if (
          postgresConfig.container &&
          postgresConfig.docker_ssh_enabled &&
          !hasRemoteDockerAuth(postgresConfig)
        )
          return false;
        return Boolean((postgresConfig.host && postgresConfig.user) || postgresConfig.container);
      case 'mysql':
        // Either host or container must be specified
        if (
          mysqlConfig.container &&
          mysqlConfig.docker_ssh_enabled &&
          !hasRemoteDockerAuth(mysqlConfig)
        )
          return false;
        return Boolean((mysqlConfig.host && mysqlConfig.user) || mysqlConfig.container);
      case 'mssql':
        // Host, user, password, and database are required
        return Boolean(
          mssqlConfig.host && mssqlConfig.user && mssqlConfig.password && mssqlConfig.database,
        );
      case 'influxdb':
        return Boolean(influxdbConfig.host && influxdbConfig.token && influxdbConfig.org);
      case 'odoo_shell':
        // For Docker mode, need container. For SSH mode, need host and user.
        if (odooConnectionMode === 'ssh') {
          const hasAuth = Boolean(
            odooConfig.ssh_key_content || odooConfig.ssh_key_path || odooConfig.ssh_password,
          );
          return Boolean(odooConfig.ssh_host && odooConfig.ssh_user && hasAuth);
        }
        if (
          odooConfig.container &&
          odooConfig.docker_ssh_enabled &&
          !hasRemoteDockerAuth(odooConfig)
        )
          return false;
        return Boolean(odooConfig.container);
      case 'ssh_shell':
      case 'solidworks':
      case 'windows_shell': {
        if (connectionMode === 'quick') return remotePairingStatus === 'paired';
        const hasSshAuth = Boolean(
          sshConfig.key_content ||
          sshConfig.key_path ||
          sshConfig.password ||
          (toolType === 'solidworks' && solidworksManualSaved),
        );
        return Boolean(sshConfig.host && sshConfig.user && hasSshAuth);
      }
      case 'filesystem_indexer':
        if (
          !isOcrTargetComplete(
            filesystemConfig.ocr_mode || 'disabled',
            filesystemConfig.ocr_provider ?? null,
            filesystemConfig.ocr_vision_model || '',
            defaultOcrProvider,
          )
        ) {
          return false;
        }
        // Validate based on mount type
        if (filesystemConfig.mount_type === 'docker_volume') {
          return Boolean(filesystemConfig.base_path);
        } else if (filesystemConfig.mount_type === 'smb') {
          return Boolean(filesystemConfig.smb_host && filesystemConfig.smb_share);
        } else if (filesystemConfig.mount_type === 'nfs') {
          return Boolean(filesystemConfig.nfs_host && filesystemConfig.nfs_export);
        }
        return Boolean(filesystemConfig.base_path);
      case 'solidworks_pdm':
        // Host, user, password, and database are required
        return Boolean(
          pdmConfig.host && pdmConfig.user && pdmConfig.password && pdmConfig.database,
        );
    }
  };

  const renderTypeSelection = () => {
    const isSqlTool = (type: ToolType) => ['postgres', 'mysql', 'mssql', 'influxdb'].includes(type);
    const toolEntries = (Object.entries(TOOL_TYPE_INFO) as ToolTypeInfoEntry[]).filter(([type]) =>
      capabilities.allowedToolTypes.includes(type),
    );
    const primaryTools = toolEntries.filter(
      ([type]) => type === 'ssh_shell' || type === 'windows_shell',
    );
    const sqlTools = toolEntries.filter(([type]) => isSqlTool(type));
    const remainingTools = toolEntries.filter(
      ([type]) => type !== 'ssh_shell' && type !== 'windows_shell' && !isSqlTool(type),
    );

    // Check if any SQL tool is currently selected
    const sqlToolSelected = isSqlTool(toolType);
    const handleSqlToolsMouseEnter = () => {
      clearSqlToolsExpandTimeout();
      if (sqlToolSelected || sqlToolsExpanded) {
        return;
      }
      sqlToolsExpandTimeoutRef.current = window.setTimeout(() => {
        setSqlToolsExpanded(true);
        sqlToolsExpandTimeoutRef.current = null;
      }, SQL_TOOLS_HOVER_EXPAND_DELAY_MS);
    };
    const handleSqlToolsMouseLeave = () => {
      clearSqlToolsExpandTimeout();
      if (!sqlToolsPinned) {
        setSqlToolsExpanded(false);
      }
    };
    const handleSqlToolsToggle = () => {
      clearSqlToolsExpandTimeout();
      const nextPinned = !sqlToolsPinned;
      setSqlToolsPinned(nextPinned);
      setSqlToolsExpanded(nextPinned);
    };
    const handleToolTypeSelect = (type: ToolType) => {
      clearSqlToolsExpandTimeout();
      if (type !== toolType && (toolType === 'solidworks' || type === 'solidworks')) {
        detachSolidworksDraft();
      }
      if (
        type !== toolType &&
        (toolType === 'filesystem_indexer' || type === 'filesystem_indexer')
      ) {
        setCreatedToolId(null);
        setFolderDraftId(undefined);
        setFsAnalyzing(false);
        setFsAnalysisJob(null);
      }
      setToolType(type);
      if (type === 'ssh_shell' || type === 'windows_shell' || type === 'solidworks') {
        setConnectionMode(capabilities.allowQuickPairing ? 'quick' : 'manual');
        setRemotePairingId(null);
        setRemotePairingStatus(null);
        setSshConfig((current) => ({
          ...current,
          shell: type === 'windows_shell' || type === 'solidworks' ? 'powershell' : 'posix',
        }));
        if (type === 'solidworks') {
          setSolidworksOptions(SOLIDWORKS_DEFAULT_OPTIONS);
          setTimeoutMaxSeconds(SOLIDWORKS_DEFAULT_TIMEOUT_SECONDS);
          setAllowWrite(false);
        }
      }
    };
    const renderToolTypeOption = ([type, info]: ToolTypeInfoEntry, nested = false) => (
      <button
        key={type}
        type="button"
        data-tool-type={type}
        className={`tool-type-option${nested ? ' tool-type-option-nested' : ''} ${toolType === type ? 'selected' : ''}`}
        onClick={() => handleToolTypeSelect(type)}
      >
        <span className="tool-type-option-icon">
          <Icon name={getToolIconType(info.icon)} size={nested ? 20 : 24} />
        </span>
        <span className="tool-type-option-name">{info.name}</span>
        <span className="tool-type-option-desc">{info.description}</span>
      </button>
    );

    return (
      <div className="wizard-content">
        <p className="wizard-help">Select the type of tool connection you want to add:</p>
        <div className="tool-type-selection">
          {primaryTools.map((entry) => renderToolTypeOption(entry))}

          {/* SQL Tools Dropdown Group */}
          <div
            className={`tool-type-group ${sqlToolsExpanded || sqlToolSelected ? 'expanded' : ''}`}
            onMouseEnter={handleSqlToolsMouseEnter}
            onMouseLeave={handleSqlToolsMouseLeave}
          >
            <button
              type="button"
              id="tool-wizard-sql-group-toggle"
              className={`tool-type-group-header ${sqlToolSelected ? 'selected' : ''}`}
              aria-expanded={sqlToolsExpanded || sqlToolSelected}
              onClick={handleSqlToolsToggle}
            >
              <span className="tool-type-option-icon">
                <Icon name="database" size={24} />
              </span>
              <span className="tool-type-option-name">SQL Databases</span>
              <span className="tool-type-option-desc">
                PostgreSQL, MySQL/MariaDB, MSSQL/SQL Server
                {capabilities.allowedToolTypes.includes('influxdb') && ', InfluxDB'}
              </span>
              <span className="tool-type-group-chevron">
                <Icon
                  name={sqlToolsExpanded || sqlToolSelected ? 'chevron-up' : 'chevron-down'}
                  size={16}
                />
              </span>
            </button>
            {(sqlToolsExpanded || sqlToolSelected) && (
              <div className="tool-type-group-items">
                {sqlTools.map((entry) => renderToolTypeOption(entry, true))}
              </div>
            )}
          </div>

          {/* Non-SQL Tools */}
          {remainingTools.map((entry) => renderToolTypeOption(entry))}
        </div>
        {!capabilities.allowedToolTypes.includes('filesystem_indexer') && onOpenIndexer && (
          <div
            id="tool-wizard-indexer-callout"
            className="review-section tool-wizard-indexer-callout"
          >
            <span>Want to search local files or folders on this computer?</span>
            <button type="button" className="btn btn-secondary btn-sm" onClick={onOpenIndexer}>
              Open Indexer
            </button>
          </div>
        )}
      </div>
    );
  };

  const renderPostgresConnection = () => {
    return (
      <div className="wizard-content">
        <p className="wizard-help">Choose your connection method:</p>

        {capabilities.allowDockerContainerMode && (
          <div className="connection-tabs">
            <button
              type="button"
              className={`connection-tab ${pgConnectionMode === 'direct' ? 'active' : ''}`}
              onClick={() => {
                setPgConnectionMode('direct');
                setPostgresConfig({ ...postgresConfig, container: '' });
              }}
            >
              Direct Connection
            </button>
            <button
              type="button"
              className={`connection-tab ${pgConnectionMode === 'container' ? 'active' : ''}`}
              onClick={() => {
                setPgConnectionMode('container');
                setPostgresConfig({ ...postgresConfig, host: '', user: '', password: '' });
              }}
            >
              Docker Container
            </button>
          </div>
        )}
        {pgConnectionMode === 'direct' ? (
          <div className="connection-panel">
            {/* SSH Tunnel Option - shown first for clear context */}
            <SSHTunnelPanel
              enabled={postgresConfig.ssh_tunnel_enabled ?? false}
              onEnabledChange={(enabled) => {
                // When enabling tunnel, default host to localhost if empty
                const updates: Partial<typeof postgresConfig> = { ssh_tunnel_enabled: enabled };
                if (enabled && !postgresConfig.host) {
                  updates.host = 'localhost';
                }
                setPostgresConfig({ ...postgresConfig, ...updates });
              }}
              config={{
                ssh_tunnel_host: postgresConfig.ssh_tunnel_host,
                ssh_tunnel_port: postgresConfig.ssh_tunnel_port,
                ssh_tunnel_user: postgresConfig.ssh_tunnel_user,
                ssh_tunnel_password: postgresConfig.ssh_tunnel_password,
                ssh_tunnel_key_path: postgresConfig.ssh_tunnel_key_path,
                ssh_tunnel_key_content: postgresConfig.ssh_tunnel_key_content,
                ssh_tunnel_key_passphrase: postgresConfig.ssh_tunnel_key_passphrase,
                ssh_tunnel_public_key: postgresConfig.ssh_tunnel_public_key,
              }}
              onConfigChange={(tunnelConfig) =>
                setPostgresConfig({ ...postgresConfig, ...tunnelConfig })
              }
              databaseLabel="PostgreSQL"
              authMode={sshTunnelAuthMode}
              onAuthModeChange={setSshTunnelAuthMode}
              generatingKey={sshTunnelGeneratingKey}
              onGenerateKey={handleGenerateTunnelSSHKey}
              keyCopied={sshTunnelKeyCopied}
              onCopyPublicKey={handleCopyTunnelPublicKey}
              toolName={name || 'postgres'}
            />

            {/* Database Host/Port - context changes based on tunnel mode */}
            <div className="form-row">
              <div className="form-group">
                <label>
                  {postgresConfig.ssh_tunnel_enabled ? 'Database Host (on SSH server)' : 'Host'} *
                </label>
                <input
                  type="text"
                  value={postgresConfig.host || ''}
                  onChange={(e) => setPostgresConfig({ ...postgresConfig, host: e.target.value })}
                  placeholder={postgresConfig.ssh_tunnel_enabled ? 'localhost' : 'db.example.com'}
                />
                {postgresConfig.ssh_tunnel_enabled && (
                  <p className="field-help">
                    Usually "localhost" - the database host as seen from the SSH server
                  </p>
                )}
              </div>
              <div className="form-group form-group-small">
                <label>Port</label>
                <input
                  type="number"
                  value={postgresConfig.port || 5432}
                  onChange={(e) =>
                    setPostgresConfig({ ...postgresConfig, port: parseInt(e.target.value) || 5432 })
                  }
                  min={1}
                  max={65535}
                />
              </div>
            </div>
            <div className="form-row">
              <div className="form-group">
                <label>User *</label>
                <input
                  type="text"
                  value={postgresConfig.user || ''}
                  onChange={(e) => setPostgresConfig({ ...postgresConfig, user: e.target.value })}
                  placeholder="postgres"
                />
              </div>
              <div className="form-group">
                <label>Password *</label>
                <input
                  type="password"
                  value={postgresConfig.password || ''}
                  onChange={(e) =>
                    setPostgresConfig({ ...postgresConfig, password: e.target.value })
                  }
                  placeholder="********"
                />
              </div>
            </div>
            <div className="form-group">
              <label>Database</label>
              <div style={{ display: 'flex', gap: '0.5rem' }}>
                {discoveredDatabases.length > 0 ? (
                  <select
                    value={postgresConfig.database || ''}
                    onChange={(e) =>
                      setPostgresConfig({ ...postgresConfig, database: e.target.value })
                    }
                    style={{ flex: 1 }}
                  >
                    <option value="">Select database...</option>
                    {discoveredDatabases.map((db) => (
                      <option key={db.name} value={db.name} disabled={!db.accessible}>
                        {db.accessible ? db.name : `${db.name} (no access)`}
                      </option>
                    ))}
                  </select>
                ) : (
                  <input
                    type="text"
                    value={postgresConfig.database || ''}
                    onChange={(e) =>
                      setPostgresConfig({ ...postgresConfig, database: e.target.value })
                    }
                    placeholder="mydb"
                    style={{ flex: 1 }}
                  />
                )}
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={handleDiscoverDatabases}
                  disabled={
                    discoveringDatabases ||
                    (!postgresConfig.ssh_tunnel_enabled && !postgresConfig.host) ||
                    !postgresConfig.user ||
                    !postgresConfig.password
                  }
                  title="Discover available databases"
                >
                  {discoveringDatabases ? 'Discovering...' : 'Discover'}
                </button>
              </div>
              <p className="field-help">
                {databaseDiscoveryError ? (
                  <span style={{ color: 'var(--color-error)' }}>{databaseDiscoveryError}</span>
                ) : discoveredDatabases.length > 0 ? (
                  `Found ${discoveredDatabases.length} database(s), ${discoveredDatabases.filter((db) => db.accessible).length} accessible.`
                ) : (
                  'Enter credentials, then click Discover to find available databases.'
                )}
              </p>
            </div>
          </div>
        ) : pgConnectionMode === 'container' ? (
          <div className="connection-panel">
            <RemoteDockerSSHPanel
              enabled={postgresConfig.docker_ssh_enabled ?? false}
              onEnabledChange={(enabled) => {
                setPostgresConfig({ ...postgresConfig, docker_ssh_enabled: enabled });
                setDockerContainers([]);
                setDockerNetworks([]);
                setCurrentNetwork(null);
                setCurrentContainer(null);
              }}
              config={postgresConfig}
              onConfigChange={(dockerConfig) =>
                setPostgresConfig({ ...postgresConfig, ...dockerConfig })
              }
              authMode={dockerSSHAuthMode}
              onAuthModeChange={setDockerSSHAuthMode}
              generatingKey={dockerSSHGeneratingKey}
              onGenerateKey={handleGenerateDockerSSHKey}
              keyCopied={dockerSSHKeyCopied}
              onCopyPublicKey={handleCopyDockerSSHPublicKey}
              toolName={name || 'postgres-docker'}
            />
            <DockerConnectionPanel
              dockerContainers={dockerContainers}
              dockerNetworks={dockerNetworks}
              currentNetwork={currentNetwork}
              currentContainer={currentContainer}
              loadingDocker={loadingDocker}
              connectingNetwork={connectingNetwork}
              selectedNetwork={postgresConfig.docker_network || ''}
              selectedContainer={postgresConfig.container || ''}
              onDiscoverDocker={handleDiscoverDocker}
              onConnectNetwork={handleConnectNetwork}
              onNetworkChange={handleDockerNetworkChange}
              onContainerChange={(container) => setPostgresConfig({ ...postgresConfig, container })}
              containerFilter={(c) => c.image.toLowerCase().includes('postgres')}
              containerLabel={(c) =>
                `${c.name}${c.image.toLowerCase().includes('postgres') ? ' (PostgreSQL)' : ''}`
              }
              containerCountLabel="PostgreSQL container(s)"
              containerHelpText="Uses container's POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_DB environment variables."
              fallbackPlaceholder="my-postgres-container"
              remoteDocker={postgresConfig.docker_ssh_enabled ?? false}
            />

            <div className="form-group">
              <label>Database (optional override)</label>
              <input
                type="text"
                value={postgresConfig.database || ''}
                onChange={(e) => setPostgresConfig({ ...postgresConfig, database: e.target.value })}
                placeholder="Leave empty to use POSTGRES_DB"
              />
            </div>
          </div>
        ) : null}

        {/* Schema Indexing Section */}
        {capabilities.allowSchemaIndexing && (
          <div
            className="schema-indexing-section"
            style={{
              marginTop: '1.5rem',
              borderTop: '1px solid var(--color-border)',
              paddingTop: '1rem',
            }}
          >
            <h4 style={{ marginTop: 0, marginBottom: '0.75rem' }}>Schema Indexing</h4>
            <p className="field-help" style={{ marginBottom: '1rem' }}>
              Index schema metadata for search. Live SQL access does not grant access to cached
              results.
            </p>

            <label
              className="toggle-container"
              style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', cursor: 'pointer' }}
            >
              <input
                type="checkbox"
                checked={postgresConfig.schema_index_enabled ?? false}
                disabled={editingSearch}
                onChange={(e) =>
                  setPostgresConfig({
                    ...postgresConfig,
                    schema_index_enabled: e.target.checked,
                  })
                }
                style={{ width: 'auto', margin: 0 }}
              />
              <span>Enable schema indexing</span>
            </label>

            {postgresConfig.schema_index_enabled && searchField}
            {postgresConfig.schema_index_enabled && (
              <ReindexIntervalSelect
                value={postgresConfig.schema_index_interval_hours ?? 24}
                onChange={(val) =>
                  setPostgresConfig((prev) => ({
                    ...prev,
                    schema_index_interval_hours: val,
                    schema_index_start_minute:
                      val > 0
                        ? (prev.schema_index_start_minute ?? defaultScheduleStartMinute())
                        : null,
                    schema_index_timezone:
                      val > 0 ? (prev.schema_index_timezone ?? defaultScheduleTimezone()) : null,
                  }))
                }
                startMinute={postgresConfig.schema_index_start_minute ?? null}
                timezone={postgresConfig.schema_index_timezone ?? null}
                onStartMinuteChange={(val) =>
                  setPostgresConfig((prev) => ({ ...prev, schema_index_start_minute: val }))
                }
                onTimezoneChange={(val) =>
                  setPostgresConfig((prev) => ({ ...prev, schema_index_timezone: val }))
                }
                label="Schema Index Interval"
                style={{ marginTop: '1rem', marginBottom: '1rem' }}
              />
            )}
          </div>
        )}
      </div>
    );
  };

  const renderMssqlConnection = () => {
    return (
      <div className="wizard-content">
        <p className="wizard-help">Connect to a Microsoft SQL Server or Azure SQL database.</p>

        <div className="connection-panel">
          {/* SSH Tunnel Option - shown first for clear context */}
          <SSHTunnelPanel
            enabled={mssqlConfig.ssh_tunnel_enabled ?? false}
            onEnabledChange={(enabled) => {
              // When enabling tunnel, default host to localhost if empty
              const updates: Partial<typeof mssqlConfig> = { ssh_tunnel_enabled: enabled };
              if (enabled && !mssqlConfig.host) {
                updates.host = 'localhost';
              }
              setMssqlConfig({ ...mssqlConfig, ...updates });
              setMssqlDiscoveredDatabases([]);
            }}
            config={{
              ssh_tunnel_host: mssqlConfig.ssh_tunnel_host,
              ssh_tunnel_port: mssqlConfig.ssh_tunnel_port,
              ssh_tunnel_user: mssqlConfig.ssh_tunnel_user,
              ssh_tunnel_password: mssqlConfig.ssh_tunnel_password,
              ssh_tunnel_key_path: mssqlConfig.ssh_tunnel_key_path,
              ssh_tunnel_key_content: mssqlConfig.ssh_tunnel_key_content,
              ssh_tunnel_key_passphrase: mssqlConfig.ssh_tunnel_key_passphrase,
              ssh_tunnel_public_key: mssqlConfig.ssh_tunnel_public_key,
            }}
            onConfigChange={(tunnelConfig) => setMssqlConfig({ ...mssqlConfig, ...tunnelConfig })}
            databaseLabel="SQL Server"
            authMode={sshTunnelAuthMode}
            onAuthModeChange={setSshTunnelAuthMode}
            generatingKey={sshTunnelGeneratingKey}
            onGenerateKey={handleGenerateTunnelSSHKey}
            keyCopied={sshTunnelKeyCopied}
            onCopyPublicKey={handleCopyTunnelPublicKey}
            toolName={name || 'mssql'}
          />

          {/* Database Host/Port - context changes based on tunnel mode */}
          <div className="form-row">
            <div className="form-group">
              <label>
                {mssqlConfig.ssh_tunnel_enabled ? 'Database Host (on SSH server)' : 'Host'} *
              </label>
              <input
                type="text"
                value={mssqlConfig.host || ''}
                onChange={(e) => {
                  setMssqlConfig({ ...mssqlConfig, host: e.target.value });
                  setMssqlDiscoveredDatabases([]);
                }}
                placeholder={
                  mssqlConfig.ssh_tunnel_enabled ? 'localhost' : 'server.database.windows.net'
                }
              />
              {mssqlConfig.ssh_tunnel_enabled && (
                <p className="field-help">
                  Usually "localhost" - the SQL Server host as seen from the SSH server
                </p>
              )}
            </div>
            <div className="form-group form-group-small">
              <label>Port</label>
              <input
                type="number"
                value={mssqlConfig.port || 1433}
                onChange={(e) =>
                  setMssqlConfig({ ...mssqlConfig, port: parseInt(e.target.value) || 1433 })
                }
                min={1}
                max={65535}
              />
            </div>
          </div>
          <div className="form-row">
            <div className="form-group">
              <label>User *</label>
              <input
                type="text"
                value={mssqlConfig.user || ''}
                onChange={(e) => {
                  setMssqlConfig({ ...mssqlConfig, user: e.target.value });
                  setMssqlDiscoveredDatabases([]);
                }}
                placeholder="sa or domain\\user"
              />
            </div>
            <div className="form-group">
              <label>Password *</label>
              <input
                type="password"
                value={mssqlConfig.password || ''}
                onChange={(e) => {
                  setMssqlConfig({ ...mssqlConfig, password: e.target.value });
                  setMssqlDiscoveredDatabases([]);
                }}
                placeholder="********"
              />
            </div>
          </div>
          <div className="form-group">
            <label>Database</label>
            <div style={{ display: 'flex', gap: '0.5rem' }}>
              {mssqlDiscoveredDatabases.length > 0 ? (
                <select
                  value={mssqlConfig.database || ''}
                  onChange={(e) => setMssqlConfig({ ...mssqlConfig, database: e.target.value })}
                  style={{ flex: 1 }}
                >
                  <option value="">Select database...</option>
                  {mssqlDiscoveredDatabases.map((db) => (
                    <option key={db.name} value={db.name} disabled={!db.accessible}>
                      {db.accessible ? db.name : `${db.name} (no access)`}
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  type="text"
                  value={mssqlConfig.database || ''}
                  onChange={(e) => setMssqlConfig({ ...mssqlConfig, database: e.target.value })}
                  placeholder="master"
                  style={{ flex: 1 }}
                />
              )}
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={handleDiscoverMssqlDatabases}
                disabled={
                  mssqlDiscoveringDatabases ||
                  (!mssqlConfig.ssh_tunnel_enabled && !mssqlConfig.host) ||
                  !mssqlConfig.user ||
                  !mssqlConfig.password
                }
                title="Discover available databases"
              >
                {mssqlDiscoveringDatabases ? 'Discovering...' : 'Discover'}
              </button>
            </div>
            <p className="field-help">
              {mssqlDatabaseDiscoveryError ? (
                <span style={{ color: 'var(--color-error)' }}>{mssqlDatabaseDiscoveryError}</span>
              ) : mssqlDiscoveredDatabases.length > 0 ? (
                `Found ${mssqlDiscoveredDatabases.length} database(s), ${mssqlDiscoveredDatabases.filter((db) => db.accessible).length} accessible. Inaccessible entries are disabled.`
              ) : (
                'Enter credentials, then click Discover to find available databases.'
              )}
            </p>
          </div>
        </div>

        {/* Schema Indexing Section */}
        {capabilities.allowSchemaIndexing && (
          <div
            className="schema-indexing-section"
            style={{
              marginTop: '1.5rem',
              borderTop: '1px solid var(--color-border)',
              paddingTop: '1rem',
            }}
          >
            <h4 style={{ marginTop: 0, marginBottom: '0.75rem' }}>Schema Indexing</h4>
            <p className="field-help" style={{ marginBottom: '1rem' }}>
              Index schema metadata for search. Live SQL access does not grant access to cached
              results.
            </p>

            <label
              className="toggle-container"
              style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', cursor: 'pointer' }}
            >
              <input
                type="checkbox"
                checked={mssqlConfig.schema_index_enabled ?? false}
                disabled={editingSearch}
                onChange={(e) =>
                  setMssqlConfig({
                    ...mssqlConfig,
                    schema_index_enabled: e.target.checked,
                  })
                }
                style={{ width: 'auto', margin: 0 }}
              />
              <span>Enable schema indexing</span>
            </label>

            {mssqlConfig.schema_index_enabled && searchField}
            {mssqlConfig.schema_index_enabled && (
              <ReindexIntervalSelect
                value={mssqlConfig.schema_index_interval_hours ?? 24}
                onChange={(val) =>
                  setMssqlConfig((prev) => ({
                    ...prev,
                    schema_index_interval_hours: val,
                    schema_index_start_minute:
                      val > 0
                        ? (prev.schema_index_start_minute ?? defaultScheduleStartMinute())
                        : null,
                    schema_index_timezone:
                      val > 0 ? (prev.schema_index_timezone ?? defaultScheduleTimezone()) : null,
                  }))
                }
                startMinute={mssqlConfig.schema_index_start_minute ?? null}
                timezone={mssqlConfig.schema_index_timezone ?? null}
                onStartMinuteChange={(val) =>
                  setMssqlConfig((prev) => ({ ...prev, schema_index_start_minute: val }))
                }
                onTimezoneChange={(val) =>
                  setMssqlConfig((prev) => ({ ...prev, schema_index_timezone: val }))
                }
                label="Schema Index Interval"
                style={{ marginTop: '1rem', marginBottom: '1rem' }}
              />
            )}
          </div>
        )}
      </div>
    );
  };

  const renderMysqlConnection = () => {
    return (
      <div className="wizard-content">
        <p className="wizard-help">Choose your connection method:</p>

        {capabilities.allowDockerContainerMode && (
          <div className="connection-tabs">
            <button
              type="button"
              className={`connection-tab ${mysqlConnectionMode === 'direct' ? 'active' : ''}`}
              onClick={() => {
                setMysqlConnectionMode('direct');
                setMysqlConfig({ ...mysqlConfig, container: '' });
                setMysqlDiscoveredDatabases([]);
              }}
            >
              Direct Connection
            </button>
            <button
              type="button"
              className={`connection-tab ${mysqlConnectionMode === 'container' ? 'active' : ''}`}
              onClick={() => {
                setMysqlConnectionMode('container');
                setMysqlConfig({ ...mysqlConfig, host: '', user: '', password: '' });
                setMysqlDiscoveredDatabases([]);
              }}
            >
              Docker Container
            </button>
          </div>
        )}
        {mysqlConnectionMode === 'direct' ? (
          <div className="connection-panel">
            {/* SSH Tunnel Option - shown first for clear context */}
            <SSHTunnelPanel
              enabled={mysqlConfig.ssh_tunnel_enabled ?? false}
              onEnabledChange={(enabled) => {
                // When enabling tunnel, default host to localhost if empty
                const updates: Partial<typeof mysqlConfig> = { ssh_tunnel_enabled: enabled };
                if (enabled && !mysqlConfig.host) {
                  updates.host = 'localhost';
                }
                setMysqlConfig({ ...mysqlConfig, ...updates });
                setMysqlDiscoveredDatabases([]);
              }}
              config={{
                ssh_tunnel_host: mysqlConfig.ssh_tunnel_host,
                ssh_tunnel_port: mysqlConfig.ssh_tunnel_port,
                ssh_tunnel_user: mysqlConfig.ssh_tunnel_user,
                ssh_tunnel_password: mysqlConfig.ssh_tunnel_password,
                ssh_tunnel_key_path: mysqlConfig.ssh_tunnel_key_path,
                ssh_tunnel_key_content: mysqlConfig.ssh_tunnel_key_content,
                ssh_tunnel_key_passphrase: mysqlConfig.ssh_tunnel_key_passphrase,
                ssh_tunnel_public_key: mysqlConfig.ssh_tunnel_public_key,
              }}
              onConfigChange={(tunnelConfig) => setMysqlConfig({ ...mysqlConfig, ...tunnelConfig })}
              databaseLabel="MySQL/MariaDB"
              authMode={sshTunnelAuthMode}
              onAuthModeChange={setSshTunnelAuthMode}
              generatingKey={sshTunnelGeneratingKey}
              onGenerateKey={handleGenerateTunnelSSHKey}
              keyCopied={sshTunnelKeyCopied}
              onCopyPublicKey={handleCopyTunnelPublicKey}
              toolName={name || 'mysql'}
            />

            {/* Database Host/Port - context changes based on tunnel mode */}
            <div className="form-row">
              <div className="form-group">
                <label>
                  {mysqlConfig.ssh_tunnel_enabled ? 'Database Host (on SSH server)' : 'Host'} *
                </label>
                <input
                  type="text"
                  value={mysqlConfig.host || ''}
                  onChange={(e) => {
                    setMysqlConfig({ ...mysqlConfig, host: e.target.value });
                    setMysqlDiscoveredDatabases([]);
                  }}
                  placeholder={mysqlConfig.ssh_tunnel_enabled ? 'localhost' : 'db.example.com'}
                />
                {mysqlConfig.ssh_tunnel_enabled && (
                  <p className="field-help">
                    Usually "localhost" - the MySQL host as seen from the SSH server
                  </p>
                )}
              </div>
              <div className="form-group form-group-small">
                <label>Port</label>
                <input
                  type="number"
                  value={mysqlConfig.port || 3306}
                  onChange={(e) =>
                    setMysqlConfig({ ...mysqlConfig, port: parseInt(e.target.value) || 3306 })
                  }
                  min={1}
                  max={65535}
                />
              </div>
            </div>
            <div className="form-row">
              <div className="form-group">
                <label>User *</label>
                <input
                  type="text"
                  value={mysqlConfig.user || ''}
                  onChange={(e) => {
                    setMysqlConfig({ ...mysqlConfig, user: e.target.value });
                    setMysqlDiscoveredDatabases([]);
                  }}
                  placeholder="root"
                />
              </div>
              <div className="form-group">
                <label>Password *</label>
                <input
                  type="password"
                  value={mysqlConfig.password || ''}
                  onChange={(e) => {
                    setMysqlConfig({ ...mysqlConfig, password: e.target.value });
                    setMysqlDiscoveredDatabases([]);
                  }}
                  placeholder="********"
                />
              </div>
            </div>
            <div className="form-group">
              <label>Database</label>
              <div style={{ display: 'flex', gap: '0.5rem' }}>
                {mysqlDiscoveredDatabases.length > 0 ? (
                  <select
                    value={mysqlConfig.database || ''}
                    onChange={(e) => setMysqlConfig({ ...mysqlConfig, database: e.target.value })}
                    style={{ flex: 1 }}
                  >
                    <option value="">Select database...</option>
                    {mysqlDiscoveredDatabases.map((db) => (
                      <option key={db.name} value={db.name} disabled={!db.accessible}>
                        {db.accessible ? db.name : `${db.name} (no access)`}
                      </option>
                    ))}
                  </select>
                ) : (
                  <input
                    type="text"
                    value={mysqlConfig.database || ''}
                    onChange={(e) => setMysqlConfig({ ...mysqlConfig, database: e.target.value })}
                    placeholder="mydb"
                    style={{ flex: 1 }}
                  />
                )}
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={handleDiscoverMysqlDatabases}
                  disabled={
                    mysqlDiscoveringDatabases ||
                    (!mysqlConfig.ssh_tunnel_enabled && !mysqlConfig.host) ||
                    !mysqlConfig.user ||
                    !mysqlConfig.password
                  }
                  title="Discover available databases"
                >
                  {mysqlDiscoveringDatabases ? 'Discovering...' : 'Discover'}
                </button>
              </div>
              <p className="field-help">
                {mysqlDatabaseDiscoveryError ? (
                  <span style={{ color: 'var(--color-error)' }}>{mysqlDatabaseDiscoveryError}</span>
                ) : mysqlDiscoveredDatabases.length > 0 ? (
                  `Found ${mysqlDiscoveredDatabases.length} database(s), ${mysqlDiscoveredDatabases.filter((db) => db.accessible).length} accessible.`
                ) : (
                  'Enter credentials, then click Discover to find available databases.'
                )}
              </p>
            </div>
          </div>
        ) : mysqlConnectionMode === 'container' ? (
          <div className="connection-panel">
            <RemoteDockerSSHPanel
              enabled={mysqlConfig.docker_ssh_enabled ?? false}
              onEnabledChange={(enabled) => {
                setMysqlConfig({ ...mysqlConfig, docker_ssh_enabled: enabled });
                setDockerContainers([]);
                setDockerNetworks([]);
                setCurrentNetwork(null);
                setCurrentContainer(null);
              }}
              config={mysqlConfig}
              onConfigChange={(dockerConfig) => setMysqlConfig({ ...mysqlConfig, ...dockerConfig })}
              authMode={dockerSSHAuthMode}
              onAuthModeChange={setDockerSSHAuthMode}
              generatingKey={dockerSSHGeneratingKey}
              onGenerateKey={handleGenerateDockerSSHKey}
              keyCopied={dockerSSHKeyCopied}
              onCopyPublicKey={handleCopyDockerSSHPublicKey}
              toolName={name || 'mysql-docker'}
            />
            <DockerConnectionPanel
              dockerContainers={dockerContainers}
              dockerNetworks={dockerNetworks}
              currentNetwork={currentNetwork}
              currentContainer={currentContainer}
              loadingDocker={loadingDocker}
              connectingNetwork={connectingNetwork}
              selectedNetwork={mysqlConfig.docker_network || ''}
              selectedContainer={mysqlConfig.container || ''}
              onDiscoverDocker={handleDiscoverDocker}
              onConnectNetwork={handleConnectNetwork}
              onNetworkChange={handleDockerNetworkChange}
              onContainerChange={(container) => {
                setMysqlConfig({ ...mysqlConfig, container });
                setMysqlDiscoveredDatabases([]);
              }}
              containerFilter={(c) =>
                c.image.toLowerCase().includes('mysql') || c.image.toLowerCase().includes('mariadb')
              }
              containerLabel={(c) => {
                const isMysql = c.image.toLowerCase().includes('mysql');
                const isMariadb = c.image.toLowerCase().includes('mariadb');
                return `${c.name}${isMysql ? ' (MySQL)' : isMariadb ? ' (MariaDB)' : ''}`;
              }}
              containerCountLabel="MySQL/MariaDB container(s)"
              containerHelpText="Uses container's MYSQL_USER, MYSQL_PASSWORD, MYSQL_DATABASE (or MYSQL_ROOT_PASSWORD for root) environment variables."
              fallbackPlaceholder="my-mysql-container"
              remoteDocker={mysqlConfig.docker_ssh_enabled ?? false}
            />

            <div className="form-group">
              <label>Database</label>
              <div style={{ display: 'flex', gap: '0.5rem' }}>
                {mysqlDiscoveredDatabases.length > 0 ? (
                  <select
                    value={mysqlConfig.database || ''}
                    onChange={(e) => setMysqlConfig({ ...mysqlConfig, database: e.target.value })}
                    style={{ flex: 1 }}
                  >
                    <option value="">Select database...</option>
                    {mysqlDiscoveredDatabases.map((db) => (
                      <option key={db.name} value={db.name} disabled={!db.accessible}>
                        {db.accessible ? db.name : `${db.name} (no access)`}
                      </option>
                    ))}
                  </select>
                ) : (
                  <input
                    type="text"
                    value={mysqlConfig.database || ''}
                    onChange={(e) => setMysqlConfig({ ...mysqlConfig, database: e.target.value })}
                    placeholder="Leave empty to use MYSQL_DATABASE"
                    style={{ flex: 1 }}
                  />
                )}
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={handleDiscoverMysqlDatabases}
                  disabled={mysqlDiscoveringDatabases || !mysqlConfig.container}
                  title="Discover available databases"
                >
                  {mysqlDiscoveringDatabases ? 'Discovering...' : 'Discover'}
                </button>
              </div>
              <p className="field-help">
                {mysqlDatabaseDiscoveryError ? (
                  <span style={{ color: 'var(--color-error)' }}>{mysqlDatabaseDiscoveryError}</span>
                ) : mysqlDiscoveredDatabases.length > 0 ? (
                  `Found ${mysqlDiscoveredDatabases.length} database(s), ${mysqlDiscoveredDatabases.filter((db) => db.accessible).length} accessible.`
                ) : (
                  'Select a container, then click Discover to find available databases.'
                )}
              </p>
            </div>
          </div>
        ) : null}

        {/* Schema Indexing Section */}
        {capabilities.allowSchemaIndexing && (
          <div
            className="schema-indexing-section"
            style={{
              marginTop: '1.5rem',
              borderTop: '1px solid var(--color-border)',
              paddingTop: '1rem',
            }}
          >
            <h4 style={{ marginTop: 0, marginBottom: '0.75rem' }}>Schema Indexing</h4>
            <p className="field-help" style={{ marginBottom: '1rem' }}>
              Index schema metadata for search. Live SQL access does not grant access to cached
              results.
            </p>

            <label
              className="toggle-container"
              style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', cursor: 'pointer' }}
            >
              <input
                type="checkbox"
                checked={mysqlConfig.schema_index_enabled ?? false}
                disabled={editingSearch}
                onChange={(e) =>
                  setMysqlConfig({
                    ...mysqlConfig,
                    schema_index_enabled: e.target.checked,
                  })
                }
                style={{ width: 'auto', margin: 0 }}
              />
              <span>Enable schema indexing</span>
            </label>

            {mysqlConfig.schema_index_enabled && searchField}
            {mysqlConfig.schema_index_enabled && (
              <ReindexIntervalSelect
                value={mysqlConfig.schema_index_interval_hours ?? 24}
                onChange={(val) =>
                  setMysqlConfig((prev) => ({
                    ...prev,
                    schema_index_interval_hours: val,
                    schema_index_start_minute:
                      val > 0
                        ? (prev.schema_index_start_minute ?? defaultScheduleStartMinute())
                        : null,
                    schema_index_timezone:
                      val > 0 ? (prev.schema_index_timezone ?? defaultScheduleTimezone()) : null,
                  }))
                }
                startMinute={mysqlConfig.schema_index_start_minute ?? null}
                timezone={mysqlConfig.schema_index_timezone ?? null}
                onStartMinuteChange={(val) =>
                  setMysqlConfig((prev) => ({ ...prev, schema_index_start_minute: val }))
                }
                onTimezoneChange={(val) =>
                  setMysqlConfig((prev) => ({ ...prev, schema_index_timezone: val }))
                }
                label="Schema Index Interval"
                style={{ marginTop: '1rem', marginBottom: '1rem' }}
              />
            )}
          </div>
        )}
      </div>
    );
  };

  const renderInfluxdbConnection = () => {
    return (
      <div className="wizard-content">
        <p className="wizard-help">Connect to an InfluxDB 2.x instance and run Flux queries.</p>

        <div className="connection-panel">
          <SSHTunnelPanel
            enabled={influxdbConfig.ssh_tunnel_enabled ?? false}
            onEnabledChange={(enabled) => {
              const updates: Partial<typeof influxdbConfig> = { ssh_tunnel_enabled: enabled };
              if (enabled && !influxdbConfig.host) {
                updates.host = 'localhost';
              }
              setInfluxdbConfig({ ...influxdbConfig, ...updates });
              setInfluxdbDiscoveredBuckets([]);
            }}
            config={{
              ssh_tunnel_host: influxdbConfig.ssh_tunnel_host,
              ssh_tunnel_port: influxdbConfig.ssh_tunnel_port,
              ssh_tunnel_user: influxdbConfig.ssh_tunnel_user,
              ssh_tunnel_password: influxdbConfig.ssh_tunnel_password,
              ssh_tunnel_key_path: influxdbConfig.ssh_tunnel_key_path,
              ssh_tunnel_key_content: influxdbConfig.ssh_tunnel_key_content,
              ssh_tunnel_key_passphrase: influxdbConfig.ssh_tunnel_key_passphrase,
              ssh_tunnel_public_key: influxdbConfig.ssh_tunnel_public_key,
            }}
            onConfigChange={(tunnelConfig) =>
              setInfluxdbConfig({ ...influxdbConfig, ...tunnelConfig })
            }
            databaseLabel="InfluxDB"
            authMode={sshTunnelAuthMode}
            onAuthModeChange={setSshTunnelAuthMode}
            generatingKey={sshTunnelGeneratingKey}
            onGenerateKey={handleGenerateTunnelSSHKey}
            keyCopied={sshTunnelKeyCopied}
            onCopyPublicKey={handleCopyTunnelPublicKey}
            toolName={name || 'influxdb'}
          />

          <div className="form-row">
            <div className="form-group" style={{ flex: 2 }}>
              <label>
                {influxdbConfig.ssh_tunnel_enabled ? 'Database Host (on SSH server) *' : 'Host *'}
              </label>
              <input
                type="text"
                value={influxdbConfig.host || ''}
                onChange={(e) => setInfluxdbConfig({ ...influxdbConfig, host: e.target.value })}
                placeholder="localhost"
              />
              {influxdbConfig.ssh_tunnel_enabled && (
                <p className="field-help">
                  Usually "localhost" - the InfluxDB host as seen from the SSH server
                </p>
              )}
            </div>
            <div className="form-group form-group-small" style={{ flex: 1 }}>
              <label>Port</label>
              <input
                type="number"
                value={influxdbConfig.port || 8086}
                onChange={(e) =>
                  setInfluxdbConfig({ ...influxdbConfig, port: parseInt(e.target.value) || 8086 })
                }
                min={1}
                max={65535}
              />
            </div>
          </div>

          <div className="form-group" style={{ marginTop: '0.25rem' }}>
            <label
              className="toggle-container"
              style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', cursor: 'pointer' }}
            >
              <input
                type="checkbox"
                checked={influxdbConfig.use_https ?? false}
                onChange={(e) =>
                  setInfluxdbConfig({ ...influxdbConfig, use_https: e.target.checked })
                }
                style={{ width: 'auto', margin: 0 }}
              />
              <span>Use HTTPS</span>
            </label>
            <p className="field-help">Enable this if your InfluxDB API is served over TLS</p>
          </div>

          <div className="form-row">
            <div className="form-group">
              <label>Token *</label>
              <input
                type="password"
                value={influxdbConfig.token || ''}
                onChange={(e) => {
                  setInfluxdbConfig({ ...influxdbConfig, token: e.target.value });
                  setInfluxdbDiscoveredBuckets([]);
                }}
                placeholder="API token"
              />
            </div>
            <div className="form-group">
              <label>Organization *</label>
              <input
                type="text"
                value={influxdbConfig.org || ''}
                onChange={(e) => {
                  setInfluxdbConfig({ ...influxdbConfig, org: e.target.value });
                  setInfluxdbDiscoveredBuckets([]);
                }}
                placeholder="my-org"
              />
              <p className="field-help">Required for queries and bucket discovery</p>
            </div>
          </div>

          <div className="form-group">
            <label>Default Bucket</label>
            <div style={{ display: 'flex', gap: '0.5rem' }}>
              {influxdbDiscoveredBuckets.length > 0 ? (
                <select
                  value={influxdbConfig.bucket || ''}
                  onChange={(e) => setInfluxdbConfig({ ...influxdbConfig, bucket: e.target.value })}
                  style={{ flex: 1 }}
                >
                  <option value="">Select bucket...</option>
                  {influxdbDiscoveredBuckets.map((bucket) => (
                    <option key={bucket.name} value={bucket.name} disabled={!bucket.accessible}>
                      {bucket.accessible ? bucket.name : `${bucket.name} (no access)`}
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  type="text"
                  value={influxdbConfig.bucket || ''}
                  onChange={(e) => setInfluxdbConfig({ ...influxdbConfig, bucket: e.target.value })}
                  placeholder="my-bucket"
                  style={{ flex: 1 }}
                />
              )}
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={handleDiscoverInfluxdbBuckets}
                disabled={
                  influxdbDiscoveringBuckets ||
                  !influxdbConfig.host ||
                  !influxdbConfig.token ||
                  !influxdbConfig.org
                }
                title="Discover available buckets"
              >
                {influxdbDiscoveringBuckets ? 'Discovering...' : 'Discover'}
              </button>
            </div>
            <p className="field-help">
              {influxdbBucketDiscoveryError ? (
                <span style={{ color: 'var(--color-error)' }}>{influxdbBucketDiscoveryError}</span>
              ) : influxdbDiscoveredBuckets.length > 0 ? (
                `Found ${influxdbDiscoveredBuckets.length} bucket(s), ${influxdbDiscoveredBuckets.filter((bucket) => bucket.accessible).length} accessible.`
              ) : (
                'Enter host, token, and organization, then click Discover to find available buckets.'
              )}
            </p>
          </div>
        </div>
      </div>
    );
  };

  // Handler for PDM database discovery
  const handleDiscoverPdmDatabases = async () => {
    const session = pdmDiscoverySession.current;
    if (!pdmConfig.host || !pdmConfig.user || !pdmConfig.password) {
      setPdmDatabaseDiscoveryError('Host, user, and password are required to discover databases');
      return;
    }

    setPdmDiscoveringDatabases(true);
    setPdmDatabaseDiscoveryError(null);
    setPdmDiscoveredDatabases([]);

    try {
      const result = await api.discoverMssqlDatabases({
        host: pdmConfig.host,
        port: pdmConfig.port || 1433,
        user: pdmConfig.user,
        password: pdmConfig.password,
        // SSH tunnel fields
        ssh_tunnel_enabled: pdmConfig.ssh_tunnel_enabled,
        ssh_tunnel_host: pdmConfig.ssh_tunnel_host,
        ssh_tunnel_port: pdmConfig.ssh_tunnel_port,
        ssh_tunnel_user: pdmConfig.ssh_tunnel_user,
        ssh_tunnel_password: pdmConfig.ssh_tunnel_password,
        ssh_tunnel_key_path: pdmConfig.ssh_tunnel_key_path,
        ssh_tunnel_key_content: pdmConfig.ssh_tunnel_key_content,
        ssh_tunnel_key_passphrase: pdmConfig.ssh_tunnel_key_passphrase,
      });

      if (session !== pdmDiscoverySession.current) return;
      if (result.success) {
        const options = toDatabaseOptions(result);
        setPdmDiscoveredDatabases(options.filter((db) => db.accessible).map((db) => db.name));
      } else {
        setPdmDatabaseDiscoveryError(result.error || 'Failed to discover databases');
      }
    } catch (err) {
      if (session !== pdmDiscoverySession.current) return;
      setPdmDatabaseDiscoveryError(err instanceof Error ? err.message : 'Discovery failed');
    } finally {
      if (session === pdmDiscoverySession.current) setPdmDiscoveringDatabases(false);
    }
  };

  // Handler for PDM schema discovery (extensions and variables)
  const handleDiscoverPdmSchema = async () => {
    const session = pdmDiscoverySession.current;
    setPdmDiscoveredExtensions([]);
    setPdmDiscoveredVariables([]);
    setPdmDocumentCount(0);
    if (!pdmConfig.host || !pdmConfig.user || !pdmConfig.password || !pdmConfig.database) {
      setPdmDiscoveringSchema(false);
      setPdmSchemaDiscoveryError('Database connection must be configured first');
      return;
    }

    setPdmDiscoveringSchema(true);
    setPdmSchemaDiscoveryError(null);

    try {
      const result = await api.discoverPdmSchema({
        host: pdmConfig.host,
        port: pdmConfig.port || 1433,
        user: pdmConfig.user,
        password: pdmConfig.password,
        database: pdmConfig.database,
        // SSH tunnel fields
        ssh_tunnel_enabled: pdmConfig.ssh_tunnel_enabled,
        ssh_tunnel_host: pdmConfig.ssh_tunnel_host,
        ssh_tunnel_port: pdmConfig.ssh_tunnel_port,
        ssh_tunnel_user: pdmConfig.ssh_tunnel_user,
        ssh_tunnel_password: pdmConfig.ssh_tunnel_password,
        ssh_tunnel_key_path: pdmConfig.ssh_tunnel_key_path,
        ssh_tunnel_key_content: pdmConfig.ssh_tunnel_key_content,
        ssh_tunnel_key_passphrase: pdmConfig.ssh_tunnel_key_passphrase,
      });

      if (session !== pdmDiscoverySession.current) return;
      if (result.success) {
        setPdmDiscoveredExtensions(result.file_extensions);
        setPdmDiscoveredVariables(result.variable_names);
        setPdmDocumentCount(result.document_count);

        // Auto-select common SolidWorks extensions if not already configured
        if (!pdmConfig.file_extensions || pdmConfig.file_extensions.length === 0) {
          const defaultExts = ['.SLDPRT', '.SLDASM', '.SLDDRW'];
          const availableDefaults = defaultExts.filter((ext) =>
            result.file_extensions.some((e) => e.toUpperCase() === ext.toUpperCase()),
          );
          if (availableDefaults.length > 0) {
            setPdmConfig((prev) => ({ ...prev, file_extensions: availableDefaults }));
          }
        }
      } else {
        setPdmSchemaDiscoveryError(result.error || 'Failed to discover schema');
      }
    } catch (err) {
      if (session !== pdmDiscoverySession.current) return;
      setPdmSchemaDiscoveryError(err instanceof Error ? err.message : 'Discovery failed');
    } finally {
      if (session === pdmDiscoverySession.current) setPdmDiscoveringSchema(false);
    }
  };

  // Set the ref so useEffect can call this function
  handleDiscoverPdmSchemaRef.current = handleDiscoverPdmSchema;

  const renderPdmConnection = () => {
    return (
      <div className="wizard-content">
        <p className="wizard-help">
          Connect to a SolidWorks PDM database to index engineering documents.
        </p>
        <p className="wizard-help">
          Read-only SQL login for metadata indexing. Vault file changes use the Windows PDM login.
          Live vault access does not grant access to cached results.
        </p>

        {searchField}
        <PdmWebhookSettings
          toolId={existingTool?.id ?? createdToolId}
          disabled={saving}
          intervalHours={pdmConfig.reindex_interval_hours ?? 0}
          startMinute={pdmConfig.reindex_start_minute ?? null}
          timezone={pdmConfig.reindex_timezone ?? null}
          onIntervalChange={(value) =>
            setPdmConfig((current) => ({ ...current, reindex_interval_hours: value }))
          }
          onStartMinuteChange={(value) =>
            setPdmConfig((current) => ({ ...current, reindex_start_minute: value }))
          }
          onTimezoneChange={(value) =>
            setPdmConfig((current) => ({ ...current, reindex_timezone: value }))
          }
          webhookDeliveryRequested={configurePdmWebhookAfterCreate}
          onWebhookDeliveryRequestedChange={setConfigurePdmWebhookAfterCreate}
          activationResult={pdmWebhookActivationResult}
          onBusyChange={setPdmWebhookBusy}
        />

        <div className="connection-panel">
          <h4 style={{ marginTop: '0', marginBottom: '0.75rem' }}>Database Connection</h4>

          {/* SSH Tunnel Option - shown first for clear context */}
          <SSHTunnelPanel
            enabled={pdmConfig.ssh_tunnel_enabled ?? false}
            onEnabledChange={(enabled) => {
              // When enabling tunnel, default host to localhost if empty
              const updates: Partial<typeof pdmConfig> = { ssh_tunnel_enabled: enabled };
              if (enabled && !pdmConfig.host) {
                updates.host = 'localhost';
              }
              setPdmConfig({ ...pdmConfig, ...updates });
              setPdmDiscoveredDatabases([]);
            }}
            config={{
              ssh_tunnel_host: pdmConfig.ssh_tunnel_host,
              ssh_tunnel_port: pdmConfig.ssh_tunnel_port,
              ssh_tunnel_user: pdmConfig.ssh_tunnel_user,
              ssh_tunnel_password: pdmConfig.ssh_tunnel_password,
              ssh_tunnel_key_path: pdmConfig.ssh_tunnel_key_path,
              ssh_tunnel_key_content: pdmConfig.ssh_tunnel_key_content,
              ssh_tunnel_key_passphrase: pdmConfig.ssh_tunnel_key_passphrase,
              ssh_tunnel_public_key: pdmConfig.ssh_tunnel_public_key,
            }}
            onConfigChange={(tunnelConfig) => setPdmConfig({ ...pdmConfig, ...tunnelConfig })}
            databaseLabel="SQL Server"
            authMode={sshTunnelAuthMode}
            onAuthModeChange={setSshTunnelAuthMode}
            generatingKey={sshTunnelGeneratingKey}
            onGenerateKey={handleGenerateTunnelSSHKey}
            keyCopied={sshTunnelKeyCopied}
            onCopyPublicKey={handleCopyTunnelPublicKey}
            toolName={name || 'pdm'}
          />

          {/* Database Host/Port - context changes based on tunnel mode */}
          <div className="form-row">
            <div className="form-group">
              <label>
                {pdmConfig.ssh_tunnel_enabled ? 'Database Host (on SSH server)' : 'Host'} *
              </label>
              <input
                type="text"
                value={pdmConfig.host || ''}
                onChange={(e) => {
                  setPdmConfig({ ...pdmConfig, host: e.target.value });
                  setPdmDiscoveredDatabases([]);
                }}
                placeholder={
                  pdmConfig.ssh_tunnel_enabled ? 'localhost' : 'server.database.windows.net'
                }
              />
              {pdmConfig.ssh_tunnel_enabled && (
                <p className="field-help">
                  Usually "localhost" - the SQL Server host as seen from the SSH server
                </p>
              )}
            </div>
            <div className="form-group form-group-small">
              <label>Port</label>
              <input
                type="number"
                value={pdmConfig.port || 1433}
                onChange={(e) =>
                  setPdmConfig({ ...pdmConfig, port: parseInt(e.target.value) || 1433 })
                }
                min={1}
                max={65535}
              />
            </div>
          </div>
          <div className="form-row">
            <div className="form-group">
              <label>User *</label>
              <input
                type="text"
                value={pdmConfig.user || ''}
                onChange={(e) => {
                  setPdmConfig({ ...pdmConfig, user: e.target.value });
                  setPdmDiscoveredDatabases([]);
                }}
                placeholder="sa or domain\\user"
              />
            </div>
            <div className="form-group">
              <label>Password *</label>
              <input
                type="password"
                value={pdmConfig.password || ''}
                onChange={(e) => {
                  setPdmConfig({ ...pdmConfig, password: e.target.value });
                  setPdmDiscoveredDatabases([]);
                }}
                placeholder="********"
              />
            </div>
          </div>

          {/* Database discovery and selection */}
          <div className="form-group">
            <label>Database</label>
            <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'flex-start' }}>
              {pdmDiscoveredDatabases.length > 0 ? (
                <select
                  value={pdmConfig.database || ''}
                  onChange={(e) => setPdmConfig({ ...pdmConfig, database: e.target.value })}
                  style={{ flex: 1 }}
                >
                  <option value="">-- Select Database --</option>
                  {pdmDiscoveredDatabases.map((db) => (
                    <option key={db} value={db}>
                      {db}
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  type="text"
                  value={pdmConfig.database || ''}
                  onChange={(e) => setPdmConfig({ ...pdmConfig, database: e.target.value })}
                  placeholder="PDM_Vault"
                  style={{ flex: 1 }}
                />
              )}
              <button
                type="button"
                className="btn btn-sm"
                onClick={handleDiscoverPdmDatabases}
                disabled={
                  pdmDiscoveringDatabases ||
                  (!pdmConfig.ssh_tunnel_enabled && !pdmConfig.host) ||
                  !pdmConfig.user ||
                  !pdmConfig.password
                }
                style={{ whiteSpace: 'nowrap', padding: '12px 16px' }}
              >
                {pdmDiscoveringDatabases ? 'Discovering...' : 'Discover'}
              </button>
            </div>
            {pdmDatabaseDiscoveryError && (
              <p className="field-help" style={{ color: 'var(--color-error)' }}>
                {pdmDatabaseDiscoveryError}
              </p>
            )}
            {pdmDiscoveredDatabases.length > 0 && (
              <p className="field-help">Found {pdmDiscoveredDatabases.length} database(s).</p>
            )}
          </div>
        </div>
      </div>
    );
  };

  const renderPdmFiltering = () => {
    return (
      <div className="wizard-content">
        <p className="wizard-help">
          Configure which documents and metadata to index from the PDM vault.
          {pdmDocumentCount > 0 && (
            <span style={{ marginLeft: '0.5rem', fontWeight: 500 }}>
              (Found {pdmDocumentCount.toLocaleString()} total documents)
            </span>
          )}
        </p>

        {pdmDiscoveringSchema ? (
          <div className="discovering-panel" style={{ padding: '2rem', textAlign: 'center' }}>
            <p>Discovering PDM schema...</p>
          </div>
        ) : pdmSchemaDiscoveryError ? (
          <div
            className="error-panel"
            style={{
              padding: '1rem',
              backgroundColor: 'var(--color-error-light)',
              borderRadius: '4px',
              marginBottom: '1rem',
            }}
          >
            <p style={{ color: 'var(--color-error)', margin: 0 }}>{pdmSchemaDiscoveryError}</p>
            <button
              type="button"
              className="btn btn-sm"
              onClick={handleDiscoverPdmSchema}
              style={{ marginTop: '0.5rem' }}
            >
              Retry Discovery
            </button>
          </div>
        ) : (
          <>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={handleDiscoverPdmSchema}
            >
              Refresh Discovery
            </button>
            {/* File Extensions Section */}
            <div className="pdm-section" style={{ marginBottom: '1.5rem' }}>
              <h4 style={{ marginTop: 0, marginBottom: '0.75rem' }}>File Extensions</h4>
              <p className="field-help" style={{ marginBottom: '0.75rem' }}>
                PDM indexing captures metadata (filenames, variables, BOM) - not file contents. PDM
                vaults typically store many file types beyond SolidWorks files.
              </p>

              <div style={{ marginBottom: '0.75rem' }}>
                <label
                  className="toggle-container"
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: '0.75rem',
                    cursor: 'pointer',
                  }}
                >
                  <input
                    type="checkbox"
                    checked={(pdmConfig.file_extensions || []).length > 0}
                    onChange={(e) => {
                      if (e.target.checked) {
                        // Enable filtering - default to SolidWorks CAD files only
                        setPdmConfig({
                          ...pdmConfig,
                          file_extensions: ['.SLDPRT', '.SLDASM', '.SLDDRW'],
                        });
                      } else {
                        // Disable filtering - index all file types
                        setPdmConfig({ ...pdmConfig, file_extensions: [] });
                      }
                    }}
                    style={{ width: 'auto', margin: 0 }}
                  />
                  <span>Limit to specific extensions</span>
                  <span
                    className="field-help"
                    style={{ marginLeft: '0.5rem', fontStyle: 'italic' }}
                  >
                    {(pdmConfig.file_extensions || []).length > 0
                      ? `(${pdmConfig.file_extensions?.length} selected)`
                      : '(indexing all file types)'}
                  </span>
                </label>
              </div>

              {(pdmConfig.file_extensions || []).length > 0 &&
                pdmDiscoveredExtensions.length > 0 && (
                  <>
                    <div
                      style={{
                        display: 'flex',
                        gap: '0.5rem',
                        alignItems: 'center',
                        marginBottom: '0.5rem',
                        flexWrap: 'wrap',
                      }}
                    >
                      <input
                        type="text"
                        value={pdmExtensionFilter}
                        onChange={(e) => setPdmExtensionFilter(e.target.value)}
                        placeholder="Filter extensions..."
                        style={{ maxWidth: '200px', margin: 0, padding: '8px 12px' }}
                      />
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() =>
                          setPdmConfig({
                            ...pdmConfig,
                            file_extensions: [...pdmDiscoveredExtensions],
                          })
                        }
                        style={{ padding: '8px 16px' }}
                      >
                        Select All
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => setPdmConfig({ ...pdmConfig, file_extensions: [] })}
                        style={{ padding: '8px 16px' }}
                      >
                        Select None
                      </button>
                    </div>
                    <div
                      className="extension-grid"
                      style={{
                        display: 'flex',
                        flexWrap: 'wrap',
                        gap: '0.5rem',
                        maxHeight: '200px',
                        overflow: 'auto',
                        padding: '0.5rem',
                        border: '1px solid var(--color-border)',
                        borderRadius: '4px',
                        backgroundColor: 'var(--color-bg-secondary)',
                      }}
                    >
                      {pdmDiscoveredExtensions
                        .filter((ext) =>
                          ext.toLowerCase().includes(pdmExtensionFilter.toLowerCase()),
                        )
                        .map((ext) => {
                          const isSelected = (pdmConfig.file_extensions || []).some(
                            (e) => e.toUpperCase() === ext.toUpperCase(),
                          );
                          return (
                            <label
                              key={ext}
                              style={{
                                display: 'flex',
                                alignItems: 'center',
                                gap: '0.5rem',
                                cursor: 'pointer',
                                padding: '0.25rem 0.5rem',
                                borderRadius: '4px',
                                backgroundColor: isSelected
                                  ? 'var(--color-primary-light)'
                                  : 'var(--color-bg-primary)',
                                border: '1px solid var(--color-border)',
                                whiteSpace: 'nowrap',
                              }}
                            >
                              <input
                                type="checkbox"
                                checked={isSelected}
                                onChange={(e) => {
                                  const current = pdmConfig.file_extensions || [];
                                  if (e.target.checked) {
                                    setPdmConfig({
                                      ...pdmConfig,
                                      file_extensions: [...current, ext],
                                    });
                                  } else {
                                    setPdmConfig({
                                      ...pdmConfig,
                                      file_extensions: current.filter(
                                        (x) => x.toUpperCase() !== ext.toUpperCase(),
                                      ),
                                    });
                                  }
                                }}
                                style={{ width: 'auto', margin: 0 }}
                              />
                              <FileTypeIcon extension={ext} size={14} />
                              <span style={{ fontSize: '0.9rem' }}>{ext}</span>
                            </label>
                          );
                        })}
                    </div>
                  </>
                )}

              <div style={{ marginTop: '0.75rem' }}>
                <label
                  className="toggle-container"
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: '0.75rem',
                    cursor: 'pointer',
                  }}
                >
                  <input
                    type="checkbox"
                    checked={pdmConfig.exclude_deleted ?? true}
                    onChange={(e) =>
                      setPdmConfig({ ...pdmConfig, exclude_deleted: e.target.checked })
                    }
                    style={{ width: 'auto', margin: 0 }}
                  />
                  <span>Exclude deleted documents</span>
                </label>
              </div>
            </div>

            {/* Variable Names Section */}
            <div
              className="pdm-section"
              style={{
                marginBottom: '1.5rem',
                borderTop: '1px solid var(--color-border)',
                paddingTop: '1rem',
              }}
            >
              <h4 style={{ marginTop: 0, marginBottom: '0.75rem' }}>PDM Variables</h4>
              <p className="field-help" style={{ marginBottom: '0.75rem' }}>
                Variables are custom properties stored in PDM for each document.
              </p>

              <div style={{ marginBottom: '0.75rem' }}>
                <label
                  className="toggle-container"
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: '0.75rem',
                    cursor: 'pointer',
                  }}
                >
                  <input
                    type="checkbox"
                    checked={(pdmConfig.variable_names || []).length > 0}
                    onChange={(e) => {
                      if (e.target.checked) {
                        // Enable filtering with common PDM variables as default
                        setPdmConfig({
                          ...pdmConfig,
                          variable_names: ['Description', 'Revision', 'Material', 'Status'],
                        });
                      } else {
                        // Disable filtering - extract all variables
                        setPdmConfig({ ...pdmConfig, variable_names: [] });
                      }
                    }}
                    style={{ width: 'auto', margin: 0 }}
                  />
                  <span>Limit to specific variables</span>
                  <span
                    className="field-help"
                    style={{ marginLeft: '0.5rem', fontStyle: 'italic' }}
                  >
                    {(pdmConfig.variable_names || []).length > 0
                      ? `(${pdmConfig.variable_names?.length} selected)`
                      : '(extracting all variables)'}
                  </span>
                </label>
              </div>

              {(pdmConfig.variable_names || []).length > 0 && pdmDiscoveredVariables.length > 0 && (
                <>
                  <div
                    style={{
                      display: 'flex',
                      gap: '0.5rem',
                      alignItems: 'center',
                      marginBottom: '0.5rem',
                      flexWrap: 'wrap',
                    }}
                  >
                    <input
                      type="text"
                      value={pdmVariableFilter}
                      onChange={(e) => setPdmVariableFilter(e.target.value)}
                      placeholder="Filter variables..."
                      style={{ maxWidth: '200px', margin: 0, padding: '8px 12px' }}
                    />
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() =>
                        setPdmConfig({ ...pdmConfig, variable_names: [...pdmDiscoveredVariables] })
                      }
                      style={{ padding: '8px 16px' }}
                    >
                      Select All
                    </button>
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => setPdmConfig({ ...pdmConfig, variable_names: [] })}
                      style={{ padding: '8px 16px' }}
                    >
                      Select None
                    </button>
                  </div>
                  <div
                    className="variable-grid"
                    style={{
                      display: 'flex',
                      flexWrap: 'wrap',
                      gap: '0.5rem',
                      maxHeight: '250px',
                      overflow: 'auto',
                      padding: '0.5rem',
                      border: '1px solid var(--color-border)',
                      borderRadius: '4px',
                      backgroundColor: 'var(--color-bg-secondary)',
                    }}
                  >
                    {pdmDiscoveredVariables
                      .filter((varName) =>
                        varName.toLowerCase().includes(pdmVariableFilter.toLowerCase()),
                      )
                      .map((varName) => {
                        const isSelected = (pdmConfig.variable_names || []).includes(varName);
                        return (
                          <label
                            key={varName}
                            style={{
                              display: 'flex',
                              alignItems: 'center',
                              gap: '0.5rem',
                              cursor: 'pointer',
                              padding: '0.25rem 0.5rem',
                              borderRadius: '4px',
                              backgroundColor: isSelected
                                ? 'var(--color-primary-light)'
                                : 'var(--color-bg-primary)',
                              border: '1px solid var(--color-border)',
                              whiteSpace: 'nowrap',
                            }}
                          >
                            <input
                              type="checkbox"
                              checked={isSelected}
                              onChange={(e) => {
                                const current = pdmConfig.variable_names || [];
                                if (e.target.checked) {
                                  setPdmConfig({
                                    ...pdmConfig,
                                    variable_names: [...current, varName],
                                  });
                                } else {
                                  setPdmConfig({
                                    ...pdmConfig,
                                    variable_names: current.filter((x) => x !== varName),
                                  });
                                }
                              }}
                              style={{ width: 'auto', margin: 0 }}
                            />
                            <span style={{ fontSize: '0.9rem' }}>{varName}</span>
                          </label>
                        );
                      })}
                  </div>
                </>
              )}
            </div>

            {/* Metadata Options Section */}
            <div
              className="pdm-section"
              style={{ borderTop: '1px solid var(--color-border)', paddingTop: '1rem' }}
            >
              <h4 style={{ marginTop: 0, marginBottom: '0.75rem' }}>Indexing Options</h4>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
                <label
                  className="toggle-container"
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: '0.75rem',
                    cursor: 'pointer',
                  }}
                >
                  <input
                    type="checkbox"
                    checked={pdmConfig.include_bom ?? true}
                    onChange={(e) => setPdmConfig({ ...pdmConfig, include_bom: e.target.checked })}
                    style={{ width: 'auto', margin: 0 }}
                  />
                  <span>Include BOM (Bill of Materials)</span>
                </label>

                <label
                  className="toggle-container"
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: '0.75rem',
                    cursor: 'pointer',
                  }}
                >
                  <input
                    type="checkbox"
                    checked={pdmConfig.include_folder_path ?? true}
                    onChange={(e) =>
                      setPdmConfig({ ...pdmConfig, include_folder_path: e.target.checked })
                    }
                    style={{ width: 'auto', margin: 0 }}
                  />
                  <span>Include folder path</span>
                </label>

                <label
                  className="toggle-container"
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: '0.75rem',
                    cursor: 'pointer',
                  }}
                >
                  <input
                    type="checkbox"
                    checked={pdmConfig.include_configurations ?? true}
                    onChange={(e) =>
                      setPdmConfig({ ...pdmConfig, include_configurations: e.target.checked })
                    }
                    style={{ width: 'auto', margin: 0 }}
                  />
                  <span>Include configurations</span>
                </label>
              </div>

              <div className="form-group" style={{ marginTop: '1rem' }}>
                <label>Max Documents (optional)</label>
                <input
                  type="number"
                  value={pdmConfig.max_documents ?? ''}
                  onChange={(e) =>
                    setPdmConfig({
                      ...pdmConfig,
                      max_documents: e.target.value ? parseInt(e.target.value) : null,
                    })
                  }
                  placeholder="No limit"
                  min={1}
                  style={{ maxWidth: '150px' }}
                />
                <p className="field-help">
                  Limit the number of documents to index. Useful for testing. Leave empty to index
                  all matching documents.
                </p>
              </div>
            </div>
          </>
        )}
      </div>
    );
  };

  const renderOdooConnection = () => {
    return (
      <div className="wizard-content">
        <p className="wizard-help">
          {capabilities.allowDockerContainerMode
            ? 'Connect to an Odoo instance via Docker container or SSH.'
            : 'Connect to an Odoo instance via SSH.'}
        </p>

        {/* Connection mode tabs */}
        {capabilities.allowDockerContainerMode && (
          <div className="connection-tabs">
            <button
              type="button"
              className={`connection-tab ${odooConnectionMode === 'docker' ? 'active' : ''}`}
              onClick={() => setOdooConnectionMode('docker')}
            >
              Docker Container
            </button>
            <button
              type="button"
              className={`connection-tab ${odooConnectionMode === 'ssh' ? 'active' : ''}`}
              onClick={() => setOdooConnectionMode('ssh')}
            >
              SSH Shell
            </button>
          </div>
        )}
        {odooConnectionMode === 'docker' ? (
          <div className="connection-panel">
            <RemoteDockerSSHPanel
              enabled={odooConfig.docker_ssh_enabled ?? false}
              onEnabledChange={(enabled) => {
                setOdooConfig({ ...odooConfig, docker_ssh_enabled: enabled });
                setDockerContainers([]);
                setDockerNetworks([]);
                setCurrentNetwork(null);
                setCurrentContainer(null);
              }}
              config={odooConfig}
              onConfigChange={(dockerConfig) => setOdooConfig({ ...odooConfig, ...dockerConfig })}
              authMode={dockerSSHAuthMode}
              onAuthModeChange={setDockerSSHAuthMode}
              generatingKey={dockerSSHGeneratingKey}
              onGenerateKey={handleGenerateDockerSSHKey}
              keyCopied={dockerSSHKeyCopied}
              onCopyPublicKey={handleCopyDockerSSHPublicKey}
              toolName={name || 'odoo-docker'}
            />
            <DockerConnectionPanel
              dockerContainers={dockerContainers}
              dockerNetworks={dockerNetworks}
              currentNetwork={currentNetwork}
              currentContainer={currentContainer}
              loadingDocker={loadingDocker}
              connectingNetwork={connectingNetwork}
              selectedNetwork={odooConfig.docker_network || ''}
              selectedContainer={odooConfig.container || ''}
              onDiscoverDocker={handleDiscoverDocker}
              onConnectNetwork={handleConnectNetwork}
              onNetworkChange={handleDockerNetworkChange}
              onContainerChange={(container) => setOdooConfig({ ...odooConfig, container })}
              containerFilter={() => true}
              containerLabel={(c) => `${c.name}${c.has_odoo ? ' (Odoo)' : ''}`}
              containerCountLabel="container(s)"
              containerHelpText="The Docker container running the Odoo server."
              fallbackPlaceholder="odoo-server"
              remoteDocker={odooConfig.docker_ssh_enabled ?? false}
            />

            {/* Database and config path (always show for Docker mode) */}
            <div className="form-row">
              <div className="form-group">
                <label>Database Name</label>
                <input
                  type="text"
                  value={odooConfig.database || 'odoo'}
                  onChange={(e) => setOdooConfig({ ...odooConfig, database: e.target.value })}
                  placeholder="odoo"
                />
                <p className="field-help">The Odoo database to connect to.</p>
              </div>
              <div className="form-group">
                <label>Config Path (optional)</label>
                <input
                  type="text"
                  value={odooConfig.config_path || ''}
                  onChange={(e) => setOdooConfig({ ...odooConfig, config_path: e.target.value })}
                  placeholder="Leave empty to use container defaults"
                />
                <p className="field-help">Path to odoo.conf inside the container.</p>
              </div>
            </div>
          </div>
        ) : odooConnectionMode === 'ssh' ? (
          <div className="connection-panel">
            {/* SSH Connection Settings using reusable component */}
            <div className="form-row">
              <div className="form-group" style={{ flex: 2 }}>
                <label>SSH Host</label>
                <input
                  type="text"
                  value={odooConfig.ssh_host || ''}
                  onChange={(e) => setOdooConfig({ ...odooConfig, ssh_host: e.target.value })}
                  placeholder="odoo.example.com"
                />
                <p className="field-help">Hostname or IP address of the Odoo server.</p>
              </div>
              <div className="form-group" style={{ flex: 1 }}>
                <label>SSH Port</label>
                <input
                  type="number"
                  value={odooConfig.ssh_port || 22}
                  onChange={(e) =>
                    setOdooConfig({ ...odooConfig, ssh_port: parseInt(e.target.value) || 22 })
                  }
                  placeholder="22"
                />
              </div>
            </div>

            <div className="form-group">
              <label>SSH User</label>
              <input
                type="text"
                value={odooConfig.ssh_user || ''}
                onChange={(e) => setOdooConfig({ ...odooConfig, ssh_user: e.target.value })}
                placeholder="root"
              />
              <p className="field-help">User to connect as via SSH.</p>
            </div>

            {/* SSH Authentication - using reusable component */}
            <SSHAuthPanel
              config={{
                host: odooConfig.ssh_host || '',
                port: odooConfig.ssh_port || 22,
                user: odooConfig.ssh_user || '',
                key_path: odooConfig.ssh_key_path,
                key_content: odooConfig.ssh_key_content,
                public_key: odooConfig.ssh_public_key,
                key_passphrase: odooConfig.ssh_key_passphrase,
                password: odooConfig.ssh_password,
              }}
              onConfigChange={(sshAuthConfig) =>
                setOdooConfig({
                  ...odooConfig,
                  ssh_key_path: sshAuthConfig.key_path || '',
                  ssh_key_content: sshAuthConfig.key_content || '',
                  ssh_public_key: sshAuthConfig.public_key || '',
                  ssh_key_passphrase: sshAuthConfig.key_passphrase || '',
                  ssh_password: sshAuthConfig.password || '',
                })
              }
              authMode={sshKeyMode}
              onAuthModeChange={setSshKeyMode}
              generatingKey={generatingKey}
              onGenerateKey={handleGenerateSSHKey}
              keyCopied={keyCopied}
              onCopyPublicKey={handleCopyPublicKey}
              toolName={name || 'odoo'}
              showHostPort={false}
            />

            {/* Odoo-specific settings for SSH mode */}
            <div className="form-row" style={{ marginTop: '1rem' }}>
              <div className="form-group">
                <label>Run As User (optional)</label>
                <input
                  type="text"
                  value={odooConfig.run_as_user || ''}
                  onChange={(e) => setOdooConfig({ ...odooConfig, run_as_user: e.target.value })}
                  placeholder="odoo"
                />
                <p className="field-help">User to run odoo-bin as (sudo -u).</p>
              </div>
              <div className="form-group">
                <label>Database Name</label>
                <input
                  type="text"
                  value={odooConfig.database || 'odoo'}
                  onChange={(e) => setOdooConfig({ ...odooConfig, database: e.target.value })}
                  placeholder="odoo"
                />
                <p className="field-help">The Odoo database to connect to.</p>
              </div>
            </div>

            <div className="form-row">
              <div className="form-group">
                <label>Config Path (optional)</label>
                <input
                  type="text"
                  value={odooConfig.config_path || ''}
                  onChange={(e) => setOdooConfig({ ...odooConfig, config_path: e.target.value })}
                  placeholder="/etc/odoo/odoo.conf"
                />
                <p className="field-help">Path to odoo.conf on the remote server.</p>
              </div>
              <div className="form-group">
                <label>Odoo Binary Path</label>
                <input
                  type="text"
                  value={odooConfig.odoo_bin_path || ''}
                  onChange={(e) => setOdooConfig({ ...odooConfig, odoo_bin_path: e.target.value })}
                  placeholder="venv/bin/python3 src/odoo-bin"
                />
                <p className="field-help">Path to odoo-bin executable (relative to working dir).</p>
              </div>
            </div>

            <div className="form-group">
              <label>Working Directory (optional)</label>
              <input
                type="text"
                value={odooConfig.working_directory || ''}
                onChange={(e) =>
                  setOdooConfig({ ...odooConfig, working_directory: e.target.value })
                }
                placeholder="/var/odoo/staging-odoo.example.com"
              />
              <p className="field-help">Directory to cd into before running Odoo shell.</p>
            </div>
          </div>
        ) : null}
      </div>
    );
  };

  const applyRemotePairing = useCallback((pairing: RemotePairingResponse) => {
    setRemotePairingId(pairing.id);
    setRemotePairingStatus(pairing.status);
    setSshConfig((current) => ({
      ...current,
      ...pairing.connection_config,
      pairing_id: pairing.id,
      transport: pairing.transport ?? current.transport,
    }));
  }, []);

  const handleRemotePairingCreated = useCallback(
    (pairing: RemotePairingCreatedResponse) => {
      setCreatedToolId(pairing.tool_id);
      applyRemotePairing(pairing);
    },
    [applyRemotePairing],
  );

  const renderSSHConnection = () => (
    <div
      className="wizard-content"
      id={toolType === 'solidworks' ? 'solidworks-connection-step' : undefined}
      data-tool-type={toolType === 'solidworks' ? 'solidworks' : undefined}
    >
      <p className="wizard-help">
        {toolType === 'solidworks'
          ? connectionMode === 'quick'
            ? 'Connect to the Windows machine that has SolidWorks installed. Run the command as the Windows account that works in SolidWorks. The next step installs the SolidWorks agent, a small Ragtime program, for that account. To pair a different account, use the (i) button.'
            : 'Connect to the Windows machine that has SolidWorks installed with your own SSH details. The next step installs the SolidWorks agent, a small Ragtime program, for that account.'
          : 'Connect to a remote server via SSH to run shell commands.'}
      </p>
      {capabilities.allowQuickPairing && (
        <div className="connection-tabs" role="group" aria-label="Connection method">
          <button
            type="button"
            className={`connection-tab ${connectionMode === 'quick' ? 'active' : ''}`}
            aria-pressed={connectionMode === 'quick'}
            onClick={() => setConnectionMode('quick')}
          >
            Quick Connect
          </button>
          <button
            type="button"
            className={`connection-tab ${connectionMode === 'manual' ? 'active' : ''}`}
            aria-pressed={connectionMode === 'manual'}
            onClick={() => setConnectionMode('manual')}
          >
            Manual (SSH)
          </button>
        </div>
      )}
      {capabilities.allowQuickPairing && connectionMode === 'quick' ? (
        <RemoteClientPairingPanel
          toolType={toolType as 'ssh_shell' | 'windows_shell' | 'solidworks'}
          pairingId={remotePairingId}
          toolId={
            existingTool?.id ?? (toolType === 'solidworks' ? createdToolId : null) ?? undefined
          }
          onPairingCreated={handleRemotePairingCreated}
          onPairingUpdated={applyRemotePairing}
        />
      ) : (
        <>
          {/* SSH Connection using reusable component with host/port */}
          <div className="form-row">
            <div className="form-group" style={{ flex: 2 }}>
              <label>SSH Host</label>
              <input
                type="text"
                value={sshConfig.host}
                onChange={(e) => setSshConfig({ ...sshConfig, host: e.target.value })}
                placeholder="server.example.com"
              />
            </div>
            <div className="form-group" style={{ flex: 1 }}>
              <label>Port</label>
              <input
                type="number"
                value={sshConfig.port || 22}
                onChange={(e) =>
                  setSshConfig({ ...sshConfig, port: parseInt(e.target.value) || 22 })
                }
                min={1}
                max={65535}
              />
            </div>
          </div>

          <div className="form-group">
            <label>SSH User</label>
            <input
              type="text"
              value={sshConfig.user}
              onChange={(e) => setSshConfig({ ...sshConfig, user: e.target.value })}
              placeholder="ubuntu"
            />
          </div>

          {/* SSH Authentication - using reusable component */}
          <SSHAuthPanel
            config={{
              host: sshConfig.host,
              port: sshConfig.port || 22,
              user: sshConfig.user,
              key_path: sshConfig.key_path,
              key_content: sshConfig.key_content,
              public_key: sshConfig.public_key,
              key_passphrase: sshConfig.key_passphrase,
              password: sshConfig.password,
            }}
            onConfigChange={(sshAuthConfig) =>
              setSshConfig({
                ...sshConfig,
                key_path: sshAuthConfig.key_path || '',
                key_content: sshAuthConfig.key_content || '',
                public_key: sshAuthConfig.public_key || '',
                key_passphrase: sshAuthConfig.key_passphrase || '',
                password: sshAuthConfig.password || '',
              })
            }
            authMode={sshKeyMode}
            onAuthModeChange={setSshKeyMode}
            generatingKey={generatingKey}
            onGenerateKey={handleGenerateSSHKey}
            keyCopied={keyCopied}
            onCopyPublicKey={handleCopyPublicKey}
            toolName={name || 'ssh'}
            showHostPort={false}
          />

          {toolType !== 'solidworks' && (
            <div className="form-group" style={{ marginTop: '1rem' }}>
              <label>Command Prefix (optional)</label>
              <input
                type="text"
                value={sshConfig.command_prefix || ''}
                onChange={(e) => setSshConfig({ ...sshConfig, command_prefix: e.target.value })}
                placeholder="cd /app && source venv/bin/activate && "
              />
              <p className="field-help">
                Commands to run before each tool command (e.g., activate virtualenv).
              </p>
            </div>
          )}
        </>
      )}
    </div>
  );

  const renderFilesystemConnection = () => {
    // Filter mount types based on container capabilities
    // SMB and NFS require privileged mode or CAP_SYS_ADMIN
    const availableMountTypes = (Object.keys(MOUNT_TYPE_INFO) as FilesystemMountType[]).filter(
      (type) => {
        if (type === 'smb' || type === 'nfs') {
          // Show SMB/NFS only if container has mount capabilities
          return containerCapabilities?.can_mount ?? false;
        }
        return true; // Always show docker_volume
      },
    );

    return (
      <div className="connection-panel">
        {/* Mount Type Selection */}
        <div className="form-group">
          <label>Mount Type</label>
          {loadingCapabilities ? (
            <div className="mount-type-tabs">
              <span className="loading-text">Checking container capabilities...</span>
            </div>
          ) : (
            <div className="mount-type-tabs">
              {availableMountTypes.map((type) => (
                <button
                  key={type}
                  type="button"
                  className={`mount-type-tab ${filesystemConfig.mount_type === type ? 'active' : ''}`}
                  onClick={() => {
                    // Clear path and mount-type-specific fields when switching
                    if (filesystemConfig.mount_type !== type) {
                      setFilesystemConfig({
                        ...filesystemConfig,
                        mount_type: type,
                        base_path: '',
                        // Clear other mount type fields to avoid mixing
                        smb_host: type === 'smb' ? filesystemConfig.smb_host : '',
                        smb_share: type === 'smb' ? filesystemConfig.smb_share : '',
                        smb_user: type === 'smb' ? filesystemConfig.smb_user : '',
                        smb_password: type === 'smb' ? filesystemConfig.smb_password : '',
                        smb_domain: type === 'smb' ? filesystemConfig.smb_domain : '',
                        nfs_host: type === 'nfs' ? filesystemConfig.nfs_host : '',
                        nfs_export: type === 'nfs' ? filesystemConfig.nfs_export : '',
                      });
                    }
                  }}
                >
                  {MOUNT_TYPE_INFO[type].name}
                  {MOUNT_TYPE_INFO[type].recommended && (
                    <span className="recommended-badge">Recommended</span>
                  )}
                </button>
              ))}
            </div>
          )}
          <p className="field-help">
            {MOUNT_TYPE_INFO[filesystemConfig.mount_type]?.description ?? 'Select a mount type'}
          </p>
          {/* Show message when SMB/NFS are not available */}
          {!loadingCapabilities && containerCapabilities && !containerCapabilities.can_mount && (
            <p
              className="field-help info-message"
              style={{ marginTop: '0.5rem', color: 'var(--color-text-muted)' }}
            >
              SMB/NFS options are hidden because the container lacks mount privileges. To enable,
              uncomment <code>privileged: true</code> and <code>cap_add: SYS_ADMIN</code> in
              docker-compose.yml and restart.
            </p>
          )}
        </div>

        {/* Docker Volume Settings */}
        {filesystemConfig.mount_type === 'docker_volume' && (
          <FilesystemBrowser
            currentPath={filesystemConfig.base_path}
            onSelectPath={(path) => setFilesystemConfig({ ...filesystemConfig, base_path: path })}
            forUserspaceMount={mountOnly}
          />
        )}

        {/* SMB Settings */}
        {filesystemConfig.mount_type === 'smb' && (
          <>
            <div className="form-group">
              <label>SMB Share</label>
              <p className="field-help" style={{ marginBottom: '0.5rem' }}>
                Enter server hostname and credentials, then click Discover to browse available
                shares.
              </p>
              <SMBBrowser
                host={filesystemConfig.smb_host || ''}
                user={filesystemConfig.smb_user || ''}
                password={filesystemConfig.smb_password || ''}
                domain={filesystemConfig.smb_domain || ''}
                selectedShare={filesystemConfig.smb_share || ''}
                selectedPath={filesystemConfig.base_path?.replace(/^\/mnt\/smb\/?/, '') || ''}
                onHostChange={(host) =>
                  setFilesystemConfig((prev) => ({ ...prev, smb_host: host }))
                }
                onCredentialsChange={(user, password, domain) =>
                  setFilesystemConfig((prev) => ({
                    ...prev,
                    smb_user: user,
                    smb_password: password,
                    smb_domain: domain,
                  }))
                }
                onSelectPath={(share, path) =>
                  setFilesystemConfig((prev) => ({
                    ...prev,
                    smb_share: share,
                    base_path: path ? `/${path}` : '/',
                  }))
                }
              />
            </div>
          </>
        )}

        {/* NFS Settings */}
        {filesystemConfig.mount_type === 'nfs' && (
          <>
            <div className="form-group">
              <label>NFS Export</label>
              <p className="field-help" style={{ marginBottom: '0.5rem' }}>
                Enter NFS server hostname, then click Discover to browse available exports.
              </p>
              <NFSBrowser
                host={filesystemConfig.nfs_host || ''}
                selectedExport={filesystemConfig.nfs_export || ''}
                selectedPath={filesystemConfig.base_path?.replace(/^\/mnt\/nfs\/?/, '') || ''}
                onHostChange={(host) =>
                  setFilesystemConfig({ ...filesystemConfig, nfs_host: host })
                }
                onSelectPath={(exportPath, path) =>
                  setFilesystemConfig({
                    ...filesystemConfig,
                    nfs_export: exportPath,
                    base_path: path ? `/${path}` : '/',
                  })
                }
              />
            </div>
            <div className="form-group">
              <label>Mount Options</label>
              <input
                type="text"
                value={filesystemConfig.nfs_options || 'ro,noatime'}
                onChange={(e) =>
                  setFilesystemConfig({ ...filesystemConfig, nfs_options: e.target.value })
                }
                placeholder="ro,noatime"
              />
              <p className="field-help">NFS mount options (ro = read-only recommended).</p>
            </div>
          </>
        )}

        {!mountOnly && (
          <div className="analysis-section" style={{ marginTop: '1.5rem' }}>
            <h4 style={{ marginBottom: '1rem' }}>Pre-Index Analysis</h4>
            {newFilesystem && (
              <p className="wizard-help">
                {resumeFolder
                  ? 'This draft is disabled. Activate it on the review step to start indexing.'
                  : 'Analysis saves a disabled draft. Indexing starts only after you create the tool.'}
              </p>
            )}

            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '1rem',
                marginBottom: '0.75rem',
              }}
            >
              <DisabledPopover
                disabled={!fsAnalyzing && !filesystemConfig.base_path}
                message="Select a path above first"
                position="top"
              >
                <button
                  type="button"
                  className="btn"
                  onClick={handleStartFilesystemAnalysis}
                  disabled={
                    fsAnalyzing ||
                    !filesystemConfig.base_path ||
                    needsSearchMode ||
                    editingSearch ||
                    saving
                  }
                >
                  {fsAnalyzing ? 'Analyzing...' : 'Analyze Filesystem'}
                </button>
              </DisabledPopover>

              {fsAnalysisJob && fsAnalyzing && (
                <span className="analysis-progress">
                  {fsAnalysisJob.status === 'scanning' && (
                    <>
                      Scanning: {fsAnalysisJob.files_scanned} files found (
                      {fsAnalysisJob.dirs_scanned}/{fsAnalysisJob.total_dirs_to_scan} dirs)
                    </>
                  )}
                  {fsAnalysisJob.status === 'analyzing' && 'Generating suggestions...'}
                  {fsAnalysisJob.current_directory && (
                    <span style={{ opacity: 0.7, marginLeft: '0.5rem' }}>
                      {fsAnalysisJob.current_directory}
                    </span>
                  )}
                </span>
              )}
            </div>

            {fsAnalysisJob?.status === 'failed' && (
              <div
                className="analysis-error"
                style={{ color: 'var(--color-error)', marginBottom: '1rem' }}
              >
                Analysis failed: {fsAnalysisJob.error_message}
              </div>
            )}

            {fsAnalysisJob?.status === 'completed' && fsAnalysisJob.result && (
              <details
                open={fsAnalysisExpanded}
                onToggle={(e) => setFsAnalysisExpanded((e.target as HTMLDetailsElement).open)}
              >
                <summary style={{ cursor: 'pointer', fontWeight: 500, marginBottom: '0.5rem' }}>
                  Analysis Results ({fsAnalysisJob.result.total_files} files,{' '}
                  {fsAnalysisJob.result.total_size_mb} MB, ~{fsAnalysisJob.result.estimated_chunks}{' '}
                  chunks)
                </summary>

                <div
                  className="analysis-results"
                  style={{
                    padding: '1rem',
                    backgroundColor: 'var(--color-surface)',
                    borderRadius: '4px',
                    marginTop: '0.5rem',
                  }}
                >
                  {/* Warnings */}
                  <WarningsBanner warnings={fsAnalysisJob.result.warnings} />

                  {/* File Type Stats Table */}
                  <div style={{ marginBottom: '1rem' }}>
                    <strong>File Types:</strong>
                    <FileTypeStatsTable stats={fsAnalysisJob.result.file_type_stats} maxRows={10} />
                  </div>

                  {/* Suggested Exclusions */}
                  <SuggestedExclusionsBanner
                    exclusions={fsAnalysisJob.result.suggested_exclusions}
                    applied={fsExclusionsApplied}
                    onApply={handleApplyFsExclusions}
                  />

                  <div style={{ marginTop: '1rem', fontSize: '0.85rem', opacity: 0.7 }}>
                    Analysis completed in {fsAnalysisJob.result.analysis_duration_seconds}s (
                    {fsAnalysisJob.result.directories_scanned} directories scanned)
                  </div>
                </div>
              </details>
            )}

            {searchField}
            <OcrVectorStoreFields
              showVectorStore={searchMode !== 'text'}
              isLoading={false}
              ocrMode={filesystemConfig.ocr_mode || 'disabled'}
              setOcrMode={(mode) => setFilesystemConfig((prev) => ({ ...prev, ocr_mode: mode }))}
              ocrProvider={filesystemConfig.ocr_provider ?? null}
              setOcrProvider={(provider: OcrProvider | null) =>
                setFilesystemConfig((prev) => ({ ...prev, ocr_provider: provider }))
              }
              ocrVisionModel={filesystemConfig.ocr_vision_model || ''}
              setOcrVisionModel={(model) =>
                setFilesystemConfig((prev) => ({ ...prev, ocr_vision_model: model || null }))
              }
              visionOcrAvailable={visionOcrAvailable}
              defaultOcrProviderLabel={defaultOcrProviderLabel}
              defaultOcrProvider={defaultOcrProvider}
              defaultOcrVisionModelLabel={defaultOcrVisionModelLabel}
              vectorStoreType={filesystemConfig.vector_store_type || 'pgvector'}
              setVectorStoreType={(type) =>
                setFilesystemConfig((prev) => ({ ...prev, vector_store_type: type }))
              }
              vectorStoreDisabled={isEditing}
            />

            {/* Auto Re-index Interval - visible outside Advanced section */}
            <ReindexIntervalSelect
              value={filesystemConfig.reindex_interval_hours ?? 24}
              onChange={(val) =>
                setFilesystemConfig((prev) => ({
                  ...prev,
                  reindex_interval_hours: val,
                  reindex_start_minute:
                    val > 0 ? (prev.reindex_start_minute ?? defaultScheduleStartMinute()) : null,
                  reindex_timezone:
                    val > 0 ? (prev.reindex_timezone ?? defaultScheduleTimezone()) : null,
                }))
              }
              startMinute={filesystemConfig.reindex_start_minute ?? null}
              timezone={filesystemConfig.reindex_timezone ?? null}
              onStartMinuteChange={(val) =>
                setFilesystemConfig((prev) => ({ ...prev, reindex_start_minute: val }))
              }
              onTimezoneChange={(val) =>
                setFilesystemConfig((prev) => ({ ...prev, reindex_timezone: val }))
              }
              style={{ marginTop: '1rem', marginBottom: '1rem', maxWidth: '300px' }}
            />

            {/* Advanced Indexing & Safety - appears after analysis results so "Apply All" can reveal updated exclusions */}
            <details
              open={fsAdvancedOpen}
              onToggle={(e) => setFsAdvancedOpen((e.target as HTMLDetailsElement).open)}
              style={{ marginTop: '1rem' }}
            >
              <summary
                style={{ cursor: 'pointer', color: 'var(--color-accent)', marginBottom: '0.5rem' }}
              >
                Advanced Indexing & Safety
              </summary>
              <div className="form-row" style={{ marginTop: '0.5rem' }}>
                <div className="form-group" style={{ flex: 1 }}>
                  <label>File Patterns</label>
                  <input
                    type="text"
                    value={(filesystemConfig.file_patterns || []).join(', ')}
                    onChange={(e) =>
                      setFilesystemConfig({
                        ...filesystemConfig,
                        file_patterns: e.target.value
                          .split(',')
                          .map((p) => p.trim())
                          .filter(Boolean),
                      })
                    }
                    placeholder="**/*.txt, **/*.md, **/*.pdf"
                  />
                  <p className="field-help">Glob patterns for files to include.</p>
                </div>
                <div className="form-group" style={{ flex: 1 }}>
                  <label>Exclude Patterns</label>
                  <input
                    type="text"
                    value={(filesystemConfig.exclude_patterns || []).join(', ')}
                    onChange={(e) =>
                      setFilesystemConfig({
                        ...filesystemConfig,
                        exclude_patterns: e.target.value
                          .split(',')
                          .map((p) => p.trim())
                          .filter(Boolean),
                      })
                    }
                    placeholder="**/node_modules/**, **/.git/**"
                  />
                  <p className="field-help">Glob patterns to exclude.</p>
                </div>
              </div>

              <div className="form-row" style={{ marginTop: '0.75rem' }}>
                <div className="form-group" style={{ flex: 1 }}>
                  <label>Chunk Size</label>
                  <input
                    type="number"
                    value={filesystemConfig.chunk_size || 1000}
                    onChange={(e) =>
                      setFilesystemConfig({
                        ...filesystemConfig,
                        chunk_size: parseInt(e.target.value) || 1000,
                      })
                    }
                    min={100}
                    max={4000}
                  />
                </div>
                <div className="form-group" style={{ flex: 1 }}>
                  <label>Chunk Overlap</label>
                  <input
                    type="number"
                    value={filesystemConfig.chunk_overlap || 200}
                    onChange={(e) =>
                      setFilesystemConfig({
                        ...filesystemConfig,
                        chunk_overlap: parseInt(e.target.value) || 200,
                      })
                    }
                    min={0}
                    max={1000}
                  />
                </div>
                <div className="form-group" style={{ flex: 1 }}>
                  <label>
                    <input
                      type="checkbox"
                      checked={filesystemConfig.recursive !== false}
                      onChange={(e) =>
                        setFilesystemConfig({ ...filesystemConfig, recursive: e.target.checked })
                      }
                      style={{ marginRight: '0.5rem' }}
                    />
                    Recursive
                  </label>
                </div>
              </div>

              <div className="cloud-sync-warning" style={{ marginTop: '0.75rem' }}>
                <strong>Note:</strong> Indexing cloud-synced folders (OneDrive, Dropbox, Google
                Drive) may trigger downloads of "online-only" files. Consider indexing local copies
                or specific subfolders to avoid unwanted downloads.
              </div>

              <div className="form-row" style={{ marginTop: '0.75rem' }}>
                <div className="form-group" style={{ flex: 1 }}>
                  <label>Max File Size (MB)</label>
                  <input
                    type="number"
                    value={filesystemConfig.max_file_size_mb || 10}
                    onChange={(e) =>
                      setFilesystemConfig({
                        ...filesystemConfig,
                        max_file_size_mb: parseInt(e.target.value) || 10,
                      })
                    }
                    min={1}
                    max={100}
                  />
                </div>
                <div className="form-group" style={{ flex: 1 }}>
                  <label>Max Total Files</label>
                  <input
                    type="number"
                    value={filesystemConfig.max_total_files || 10000}
                    onChange={(e) =>
                      setFilesystemConfig({
                        ...filesystemConfig,
                        max_total_files: parseInt(e.target.value) || 10000,
                      })
                    }
                    min={1}
                    max={100000}
                  />
                </div>
              </div>
            </details>
          </div>
        )}
      </div>
    );
  };

  const renderConnectionConfig = () => {
    const httpApiPanelDisabled =
      toolType === 'http_api' &&
      requiresHttpApiEditHydration &&
      httpApiHydrationStatus !== 'loaded';
    const content = (() => {
      switch (toolType) {
        case 'http_api':
          return (
            <fieldset disabled={httpApiPanelDisabled} style={{ border: 0, margin: 0, padding: 0 }}>
              <HttpApiConnectionPanel
                section="connection"
                value={httpApiConfig}
                onChange={setHttpApiConfig}
              />
            </fieldset>
          );
        case 'postgres':
          return renderPostgresConnection();
        case 'mysql':
          return renderMysqlConnection();
        case 'mssql':
          return renderMssqlConnection();
        case 'influxdb':
          return renderInfluxdbConnection();
        case 'odoo_shell':
          return renderOdooConnection();
        case 'ssh_shell':
        case 'solidworks':
        case 'windows_shell':
          return renderSSHConnection();
        case 'filesystem_indexer':
          return renderFilesystemConnection();
        case 'solidworks_pdm':
          return renderPdmConnection();
      }
    })();

    return (
      <>
        {content}
        {/* Only show test button for tools that need connection testing (not filesystem) */}
        {toolType !== 'filesystem_indexer' &&
          toolType !== 'solidworks' &&
          toolType !== 'http_api' &&
          ((toolType !== 'ssh_shell' && toolType !== 'windows_shell') ||
            connectionMode !== 'quick' ||
            remotePairingStatus === 'paired') && (
            <div className="wizard-test-section">
              <button
                type="button"
                className={`btn ${testResult?.success ? 'btn-connected' : ''}`}
                onClick={handleTestConnection}
                disabled={testing || needsSearchMode || !validateConnection()}
              >
                {testing ? 'Testing...' : testResult?.success ? 'Connected' : 'Test Connection'}
              </button>
              {testResult && (
                <div
                  className={`test-result-container ${testResult.success ? 'success' : 'error'}`}
                >
                  <span className={`test-result ${testResult.success ? 'success' : 'error'}`}>
                    {testResult.message}
                  </span>
                  {!testResult.success &&
                    testResult.details !== undefined &&
                    testResult.details !== null && (
                      <details className="test-error-details" style={{ marginTop: '0.5rem' }}>
                        <summary
                          style={{
                            cursor: 'pointer',
                            fontSize: '0.85rem',
                            color: 'var(--color-text-muted)',
                          }}
                        >
                          Show error details
                        </summary>
                        <pre
                          style={{
                            marginTop: '0.5rem',
                            padding: '0.75rem',
                            backgroundColor: '#1e1e1e',
                            color: '#f8f8f2',
                            borderRadius: '4px',
                            fontSize: '0.75rem',
                            overflow: 'auto',
                            maxHeight: '200px',
                            whiteSpace: 'pre-wrap',
                            wordBreak: 'break-word',
                          }}
                        >
                          {typeof testResult.details === 'string'
                            ? testResult.details
                            : String(JSON.stringify(testResult.details, null, 2))}
                        </pre>
                      </details>
                    )}
                </div>
              )}
            </div>
          )}
      </>
    );
  };

  const renderHttpApiAuthentication = () => (
    <fieldset
      disabled={requiresHttpApiEditHydration && httpApiHydrationStatus !== 'loaded'}
      style={{ border: 0, margin: 0, padding: 0 }}
    >
      <HttpApiConnectionPanel
        section="authentication"
        value={httpApiConfig}
        onChange={setHttpApiConfig}
        toolId={existingTool?.tool_type === 'http_api' ? existingTool.id : undefined}
        configuredSecretFields={getHttpApiConfiguredSecretFields()}
        allowOAuthRedirect={capabilities.allowHttpOAuthRedirect}
        onTestConnection={handleTestConnection}
        testDisabled={!validateHttpApiAuthentication()}
        testStatus={
          testing
            ? { state: 'pending' }
            : testResult
              ? {
                  state: testResult.success ? 'success' : 'error',
                  message: testResult.message,
                }
              : { state: 'idle' }
        }
        onOAuthConnected={(sessionId) =>
          setHttpApiConfig((current) => ({ ...current, oauth_session_id: sessionId }))
        }
      />
    </fieldset>
  );

  const renderHttpApiApiDetails = () => (
    <fieldset
      disabled={requiresHttpApiEditHydration && httpApiHydrationStatus !== 'loaded'}
      style={{ border: 0, margin: 0, padding: 0 }}
    >
      <HttpApiConnectionPanel
        section="api_details"
        value={httpApiConfig}
        onChange={setHttpApiConfig}
        configuredSecretFields={getHttpApiConfiguredSecretFields()}
      />
    </fieldset>
  );

  const renderExecutionConstraints = () => {
    if (toolType !== 'ssh_shell' && toolType !== 'windows_shell') return null;

    // Check if we have enough config to connect
    const canConnect =
      connectionMode === 'manual' &&
      sshConfig.host &&
      sshConfig.user &&
      (sshConfig.password || sshConfig.key_content || sshConfig.key_path);

    return (
      <div className="wizard-content">
        <p className="wizard-help">
          Configure execution limits, security options, and optionally constrain the AI agent to a
          specific directory.
        </p>

        <div className="timeout-row">
          <div className="form-group">
            <label>Max Timeout (seconds)</label>
            <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
              <input
                type="range"
                min={0}
                max={3600}
                value={timeoutMaxSeconds > 3600 ? 3600 : timeoutMaxSeconds}
                onChange={(e) => setTimeoutMaxSeconds(parseNumberOrDefault(e.target.value, 300))}
                style={{ flex: 1 }}
              />
              <input
                type="number"
                value={timeoutMaxSeconds}
                onChange={(e) => setTimeoutMaxSeconds(parseNumberOrDefault(e.target.value, 300))}
                min={0}
                max={86400}
                style={{ width: '100px' }}
              />
            </div>
            <p className="field-help">
              Maximum time a command can run. Use 0 for no tool limit. Streaming MCP calls stop on
              disconnect. JSON-only MCP calls also use the HTTP Request Timeout minus 10 seconds.
            </p>
          </div>
        </div>

        <fieldset>
          <legend>Security</legend>
          <label className="checkbox-label">
            <input
              type="checkbox"
              checked={allowWrite}
              onChange={(e) => setAllowWrite(e.target.checked)}
            />
            Allow write operations
          </label>
          {allowWrite && (
            <p className="warning-text">
              Warning: Write operations are enabled. The AI will be able to modify files and run
              destructive commands.
            </p>
          )}
          <ReadOnlySecurityNotice />
        </fieldset>

        <div className="form-group" style={{ marginTop: '1rem' }}>
          <label>Working Directory (optional)</label>
          {!canConnect ? (
            <>
              <input
                type="text"
                value={sshConfig.working_directory || ''}
                onChange={(e) => setSshConfig({ ...sshConfig, working_directory: e.target.value })}
                placeholder={toolType === 'windows_shell' ? 'C:\\work' : '/var/www/html'}
              />
              <p className="field-help warning" style={{ color: 'var(--color-warning)' }}>
                {connectionMode === 'quick' && remotePairingStatus === 'paired'
                  ? 'Enter a directory manually. Paired credentials remain on the server and are not sent to this browser.'
                  : connectionMode === 'quick'
                    ? 'Enter a directory manually after pairing completes. Credentials are not exposed to this browser.'
                    : 'Enter directory manually. Configure authentication in the previous step to enable file browsing.'}
              </p>
            </>
          ) : (
            <>
              <SSHFilesystemBrowser
                currentPath={sshConfig.working_directory || '/'}
                onSelectPath={(path) => setSshConfig({ ...sshConfig, working_directory: path })}
                sshConfig={sshConfig}
              />
              <p className="field-help">
                Use this as the starting directory for tool commands. It is not a security boundary;
                use least-privileged accounts and filesystem permissions for containment.
              </p>
            </>
          )}
        </div>
      </div>
    );
  };

  const renderDescription = () => (
    <div className="wizard-content">
      <p className="wizard-help">
        Give this tool a name and description. The description is provided to the AI model to help
        it understand when and how to use this tool.
      </p>

      <div className="form-group">
        <label>Name *</label>
        <input
          type="text"
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder="e.g., Production Database, Staging Odoo"
        />
        <p className="field-help">
          A short, descriptive name for this tool instance. A tool-safe name will be derived from
          this name.
        </p>
      </div>

      <div className="form-group">
        <label>Description for AI</label>
        <textarea
          value={description}
          onChange={(e) => setDescription(e.target.value)}
          placeholder="Describe what data is available through this connection and when the AI should use it. For example: 'Production PostgreSQL database containing sales orders, customer data, and inventory. Use for real-time business queries.'"
          rows={4}
        />
        <p className="field-help">
          This description is included in the system prompt to help the AI understand what this tool
          is for and when to use it. Be specific about the data available.
        </p>
      </div>
    </div>
  );

  const renderOptions = () => {
    // SQL-based tools need Max Results for query limiting
    const showMaxResults = [
      'postgres',
      'mysql',
      'mssql',
      'influxdb',
      'solidworks_pdm',
      'http_api',
    ].includes(toolType);

    return (
      <div className="wizard-content">
        <p className="wizard-help">Configure limits and security options for this tool.</p>

        <div className="form-row">
          {showMaxResults && (
            <div className="form-group">
              <label>Max Results</label>
              <input
                type="number"
                value={maxResults}
                onChange={(e) => setMaxResults(parseNumberOrDefault(e.target.value, 100))}
                min={1}
                max={1000}
              />
              <p className="field-help">
                {toolType === 'http_api'
                  ? 'Maximum rows/results returned when a response selector normalizes API output.'
                  : 'Maximum number of rows/results returned per query.'}
              </p>
            </div>
          )}
        </div>

        <div className="timeout-row">
          <div className="form-group">
            <label>Max Timeout (seconds)</label>
            <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
              <input
                type="range"
                min={0}
                max={3600}
                value={timeoutMaxSeconds > 3600 ? 3600 : timeoutMaxSeconds}
                onChange={(e) => setTimeoutMaxSeconds(parseNumberOrDefault(e.target.value, 300))}
                style={{ flex: 1 }}
              />
              <input
                type="number"
                value={timeoutMaxSeconds}
                onChange={(e) => setTimeoutMaxSeconds(parseNumberOrDefault(e.target.value, 300))}
                min={0}
                max={86400}
                style={{ width: '100px' }}
              />
            </div>
            <p className="field-help">
              Maximum time a tool call can run. Use 0 for no tool limit. Streaming MCP calls stop on
              disconnect. JSON-only MCP calls also use the HTTP Request Timeout minus 10 seconds.
            </p>
          </div>
        </div>

        <fieldset>
          <legend>Security</legend>
          <label className="checkbox-label">
            <input
              type="checkbox"
              checked={allowWrite}
              onChange={(e) => setAllowWrite(e.target.checked)}
            />
            Allow write operations (INSERT/UPDATE/DELETE)
          </label>
          {allowWrite && (
            <p className="warning-text">
              Warning: Write operations are enabled. The AI will be able to modify
              {toolType === 'http_api'
                ? ' data when method policies also allow write methods.'
                : ' data.'}
            </p>
          )}
          {toolType === 'http_api' && (
            <p className="field-help">
              HTTP API write methods still require this tool option and the per-method policy to be
              set to write.
            </p>
          )}
          <ReadOnlySecurityNotice />
        </fieldset>
      </div>
    );
  };

  const renderAccess = () => {
    const applyPreset = (mode: 'admins_only' | 'open_to_everyone') => {
      const openLevel: ToolAccessLevel =
        toolSupportsWrite && effectiveAllowWrite ? 'read_write' : 'read';
      const level: ToolAccessLevel = mode === 'open_to_everyone' ? openLevel : 'deny';
      setAccessPolicy((current) => ({
        ...current,
        default_chat_access: level,
        default_workspace_access: level,
        default_mcp_access: level,
      }));
    };
    const activeRuleCount =
      stripEmptyAccessEntries(accessPolicy.users).length +
      stripEmptyAccessEntries(accessPolicy.groups).length;
    const emptyRuleCount = countEmptyAccessEntries([...accessPolicy.users, ...accessPolicy.groups]);

    return (
      <div className="wizard-content" id="tool-wizard-access-step">
        <p className="wizard-help">
          Control who can use this tool in Chat, Workspace, and MCP. Route tool selections can
          narrow MCP access further, never widen it.
        </p>
        <div className="form-row" style={{ marginBottom: '1rem' }}>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => applyPreset('admins_only')}
          >
            Admins only
          </button>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => applyPreset('open_to_everyone')}
          >
            Open to everyone
          </button>
        </div>
        {activeRuleCount > 0 && (
          <p className="field-help" style={{ marginTop: 0 }}>
            {`${activeRuleCount} user and group ${activeRuleCount === 1 ? 'rule still applies' : 'rules still apply'}.`}
          </p>
        )}
        {accessLoading ? (
          <p className="field-help" role="status" style={{ margin: 0 }}>
            Loading access policy...
          </p>
        ) : accessLoadError ? (
          <div className="tool-access-load-error tool-access-modal-alert" role="alert">
            <p>{accessLoadError}</p>
            <button type="button" className="btn btn-secondary" onClick={() => void loadAccess()}>
              Retry
            </button>
          </div>
        ) : (
          <ToolAccessEditor
            policy={accessPolicy}
            userOptions={accessUserOptions}
            groupOptions={accessGroupOptions}
            globalWriteEnabled={effectiveAllowWrite}
            supportsWrite={toolSupportsWrite}
            onChange={setAccessPolicy}
          />
        )}
        {emptyRuleCount > 0 && (
          <p className="field-help">
            {`${emptyRuleCount} ${emptyRuleCount === 1 ? 'entry has' : 'entries have'} no rule and won't be saved.`}
          </p>
        )}
      </div>
    );
  };

  const formatAccessSummary = (
    surface: 'chat' | 'workspace' | 'mcp',
    defaultAccess: ToolAccessLevel,
  ): string => {
    const surfaceField = {
      chat: 'chat_access',
      workspace: 'workspace_access',
      mcp: 'mcp_access',
    } as const;
    const entries = [...accessPolicy.users, ...accessPolicy.groups];
    const explicitCount = entries.filter((entry) => entry[surfaceField[surface]] != null).length;
    const defaultLabel =
      defaultAccess === 'read_write'
        ? 'Open to everyone'
        : defaultAccess === 'read'
          ? 'Readable by default'
          : 'Admins only';
    return explicitCount > 0
      ? `${defaultLabel} with ${explicitCount} explicit override${explicitCount === 1 ? '' : 's'}.`
      : `${defaultLabel}.`;
  };

  const renderReview = () => {
    const typeInfo = TOOL_TYPE_INFO[toolType];
    const connectionConfig = getConnectionConfig();
    const reviewConnectionConfig = (() => {
      if (toolType !== 'http_api') {
        return connectionConfig;
      }

      const config = { ...(connectionConfig as HttpApiConnectionConfig) } as Record<
        string,
        unknown
      >;
      const configuredSecrets = new Set(getHttpApiConfiguredSecretFields());
      HTTP_API_SECRET_FIELDS.forEach((field) => {
        if (typeof config[field] === 'string' && config[field]) {
          config[field] = '[redacted]';
        } else if (configuredSecrets.has(field)) {
          config[field] = 'Saved value not shown';
        }
      });
      const redactHeaderRows = (field: 'request_headers' | 'token_request_headers') => {
        const rows = Array.isArray(config[field])
          ? (config[field] as Array<Record<string, unknown>>)
          : [];
        config[field] = rows.map((row) => {
          const name = String(row.name ?? '');
          const lowerName = name.trim().toLowerCase();
          const hasSavedValue = getHttpApiConfiguredSecretFields().some((configuredField) => {
            if (!configuredField.startsWith(`${field}.`)) {
              return false;
            }
            return configuredField.slice(field.length + 1).toLowerCase() === lowerName;
          });
          return {
            name,
            value:
              typeof row.value === 'string' && row.value
                ? '[redacted]'
                : hasSavedValue
                  ? 'Saved value not shown'
                  : '',
          };
        });
      };
      redactHeaderRows('request_headers');
      redactHeaderRows('token_request_headers');
      const redactBodyRows = (field: 'token_request_fields' | 'request_body_fields') => {
        const rows = Array.isArray(config[field])
          ? (config[field] as Array<Record<string, unknown>>)
          : [];
        config[field] = rows.map((row) => {
          const name = String(row.name ?? '');
          const savedPath = `${field}.${name}` as HttpApiSecretField;
          return {
            name,
            value:
              typeof row.value === 'string' && row.value
                ? '[redacted]'
                : configuredSecrets.has(savedPath)
                  ? 'Saved value not shown'
                  : '',
            secret: true,
          };
        });
      };
      redactBodyRows('token_request_fields');
      redactBodyRows('request_body_fields');
      return config;
    })();
    return (
      <div className="wizard-content">
        <p className="wizard-help">Review your tool configuration before saving.</p>

        <div className="review-section">
          <h4>Tool Type</h4>
          <p>
            <span className="review-icon">
              <Icon name={getToolIconType(typeInfo?.icon)} size={20} />
            </span>
            {typeInfo?.name}
          </p>
        </div>

        <div className="review-section">
          <h4>Name</h4>
          <p>{name}</p>
        </div>

        {description && (
          <div className="review-section">
            <h4>Description</h4>
            <p className="review-description">{description}</p>
          </div>
        )}

        <div className="review-section">
          <h4>Connection</h4>
          {toolType === 'solidworks' ? (
            <>
              <p>
                {connectionMode === 'quick'
                  ? `Paired machine ${sshConfig.host}`
                  : `${sshConfig.user}@${sshConfig.host}:${sshConfig.port || 22}`}
              </p>
              {solidworksHostStatus?.running === true && <p>SolidWorks agent: running</p>}
              {solidworksHostStatus?.running === false && (
                <p className="sw-message" data-tone="warning">
                  <AlertTriangle className="sw-message-icon" size={14} aria-hidden="true" />
                  <span>
                    SolidWorks agent: not running yet. Calls fail until the agent is installed and
                    the account is logged in.
                  </span>
                </p>
              )}
              <p>
                SolidWorks version:{' '}
                {solidworksOptions.solidworks_version
                  ? `SolidWorks ${solidworksOptions.solidworks_version}`
                  : 'Any installed version'}
              </p>
              <p>
                Instance:{' '}
                {solidworksOptions.instance_mode === 'attach'
                  ? 'Attach to open SolidWorks'
                  : `Background instance, up to ${solidworksOptions.max_instances} at a time, closed after ${(solidworksOptions.idle_shutdown_seconds ?? 900) / 60} minutes idle`}
              </p>
              <p data-sw-review-row="host-updates">
                Agent updates:{' '}
                {solidworksOptions.auto_update_host !== false
                  ? 'Automatic when idle'
                  : 'Manual only'}
              </p>
            </>
          ) : toolType === 'solidworks_pdm' ? (
            <ul id="pdm-review-connection">
              <li>
                {pdmConfig.ssh_tunnel_enabled
                  ? 'SQL Server via SSH tunnel'
                  : 'Direct SQL Server connection'}
              </li>
              <li>Selected file extensions: {pdmConfig.file_extensions?.length ?? 0}</li>
              <li>Selected variables: {pdmConfig.variable_names?.length ?? 0}</li>
            </ul>
          ) : (
            <pre className="review-config">{JSON.stringify(reviewConnectionConfig, null, 2)}</pre>
          )}
        </div>

        {toolType === 'solidworks' && (
          <SolidWorksPdmReview
            links={pdmLinks}
            targets={pdmTargets}
            hostStatus={solidworksHostStatus}
            resolutions={pdmResolutions}
            rightsMap={pdmRightsMap}
            accessMap={pdmAccessMap}
          />
        )}
        <div className="review-section">
          <h4>Options</h4>
          <ul>
            {toolType !== 'solidworks' && <li>Max results: {maxResults}</li>}
            <li>Max timeout: {timeoutMaxSeconds === 0 ? 'No timeout' : `${timeoutMaxSeconds}s`}</li>
            {toolType === 'solidworks' ? (
              <>
                <li>
                  Access to SolidWorks:{' '}
                  {solidworksOptions.allow_scripts
                    ? 'Read model data, and run scripts that can change models'
                    : 'Read model data only'}
                </li>
                <SolidWorksScriptsReview allowed={solidworksOptions.allow_scripts === true} />
              </>
            ) : (
              <li>Write operations: {allowWrite ? 'Enabled' : 'Disabled'}</li>
            )}
          </ul>
        </div>

        {capabilities.allowUserAccessControl ? (
          <div className="review-section">
            <h4>Access</h4>
            <ul>
              <li>Chat: {formatAccessSummary('chat', accessPolicy.default_chat_access)}</li>
              <li>
                Workspace: {formatAccessSummary('workspace', accessPolicy.default_workspace_access)}
              </li>
              <li>MCP: {formatAccessSummary('mcp', accessPolicy.default_mcp_access ?? 'deny')}</li>
            </ul>
          </div>
        ) : (
          <div id="tool-wizard-desktop-privacy" className="review-section">
            <h4>Local Privacy</h4>
            <p>
              Credentials are encrypted on this computer. Tool inputs and results are sent to{' '}
              <strong>{capabilities.privacyRecipientLabel || 'your selected AI model'}</strong> only
              in chats where you enable this tool.
            </p>
          </div>
        )}
      </div>
    );
  };

  const renderStepContent = () => {
    switch (currentStep) {
      case 'type':
        return renderTypeSelection();
      case 'connection':
        return renderConnectionConfig();
      case 'solidworks':
        return (
          <div
            id="solidworks-step"
            data-wizard-step="solidworks"
            className="wizard-content sw-step"
          >
            <p className="wizard-help">
              Install the agent, choose how SolidWorks starts, then test.
            </p>
            <SolidWorksHostPanel
              toolId={existingTool?.id ?? createdToolId}
              connectionReady={validateConnection()}
              onStatusChange={handleSolidworksHostStatus}
              onBusyChange={setSolidworksHostBusy}
              onActionBusyChange={setSolidworksActionBusy}
            />
            <SolidWorksOptionsPanel
              value={solidworksOptions}
              onChange={handleSolidworksOptionsChange}
              hostStatus={solidworksHostStatus}
              timeoutMaxSeconds={timeoutMaxSeconds}
              onTimeoutMaxSecondsChange={handleSolidworksTimeoutChange}
              disabled={saving || testing || solidworksActionBusy}
            />
            <SolidWorksScriptsPanel
              value={solidworksOptions.allow_scripts === true}
              onChange={handleSolidworksScriptsChange}
              instanceMode={solidworksOptions.instance_mode ?? 'background'}
              disabled={saving || testing || solidworksActionBusy}
            />
            <div id="solidworks-test-section" className="wizard-test-section">
              <button
                id="solidworks-test-button"
                type="button"
                className="btn"
                onClick={handleTestConnection}
                disabled={
                  testing ||
                  saving ||
                  solidworksHostBusy ||
                  pdmBusy ||
                  !(existingTool?.id ?? createdToolId)
                }
              >
                {testing ? 'Testing...' : testResult ? 'Test again' : 'Test Connection'}
              </button>
              <SolidWorksTestResult result={testResult} />
            </div>
          </div>
        );
      case 'solidworks_pdm_links':
        return (
          <div
            id="solidworks-pdm-links-step"
            data-wizard-step="solidworks_pdm_links"
            className="wizard-content sw-step"
          >
            <p className="wizard-help">
              Link PDM vaults for this SolidWorks tool. Continue without linking a vault if you
              don’t use PDM.
            </p>
            <SolidWorksPdmLinkPanel
              toolId={createdToolId ?? existingTool?.id ?? null}
              links={pdmLinks}
              onLinksChange={handlePdmLinksChange}
              allowScripts={solidworksOptions.allow_scripts === true}
              hostStatus={solidworksHostStatus}
              disabled={saving || testing}
              onBusyChange={setPdmBusy}
              onTargetsChange={(targets) => {
                const database = (target: PdmTarget | undefined) =>
                  (
                    target?.tool.connection_config as SolidworksPdmConnectionConfig | undefined
                  )?.database?.toLowerCase();
                const changedIds = Object.entries(targets)
                  .filter(
                    ([id, target]) =>
                      pdmTargets[id] && database(pdmTargets[id]) !== database(target),
                  )
                  .map(([id]) => id);
                setPdmRightsMap((previous) => omitPdmEntries(previous, changedIds));
                setPdmAccessMap((previous) => omitPdmEntries(previous, changedIds));
                setPdmTargets((previous) => {
                  const next = { ...previous };
                  for (const [id, target] of Object.entries(targets)) {
                    const pending = target.indexStatusPending;
                    next[id] =
                      pending && previous[id] && database(previous[id]) === database(target)
                        ? { ...target, status: previous[id].status }
                        : target;
                  }
                  return next;
                });
              }}
              onResolutionsChange={(resolutions) => {
                const failedIds = Object.entries(resolutions)
                  .filter(([, resolution]) => resolution === 'missing' || resolution === 'failed')
                  .map(([id]) => id);
                setPdmTargets((previous) => omitPdmEntries(previous, failedIds));
                setPdmRightsMap((previous) => omitPdmEntries(previous, failedIds));
                setPdmAccessMap((previous) => omitPdmEntries(previous, failedIds));
                setPdmResolutions(resolutions);
                setPdmPanelReady(true);
              }}
              onRightsMapChange={(rights) =>
                setPdmRightsMap((previous) => ({ ...previous, ...rights }))
              }
              onAccessMapChange={(access) =>
                setPdmAccessMap((previous) => ({ ...previous, ...access }))
              }
              isNewSolidWorksTool={!isEditing}
              onGoToAllowScripts={() => {
                if (!canNavigateToStep(wizardSteps.indexOf('solidworks'))) return;
                focusScripts.current = true;
                goToStep('solidworks');
              }}
            />
          </div>
        );
      case 'authentication':
        return renderHttpApiAuthentication();
      case 'api_details':
        return renderHttpApiApiDetails();
      case 'pdm_filtering':
        return renderPdmFiltering();
      case 'execution_constraints':
        return renderExecutionConstraints();
      case 'description':
        return renderDescription();
      case 'options':
        return renderOptions();
      case 'access':
        return renderAccess();
      case 'review':
        return renderReview();
    }
  };

  const startNotice = startUnconfirmed && (
    <p role="status">
      Tool saved. Could not confirm whether indexing started. Check indexing jobs before starting
      another scan.
    </p>
  );
  if (startUnconfirmed && !webhookOnly) {
    return (
      <section
        id={newFilesystem ? 'filesystem-index-start-unconfirmed' : 'tool-index-start-unconfirmed'}
        className="card wizard-card"
      >
        <h2>{newFilesystem ? 'Folder tool saved' : 'Tool saved'}</h2>
        {startNotice}
        <div className="wizard-footer">
          <button type="button" className="btn" onClick={onSave}>
            Done
          </button>
        </div>
      </section>
    );
  }

  if (pdmWebhookActivationResult) {
    return (
      <section
        id="pdm-webhook-activation-complete"
        className="card wizard-card"
        data-testid="pdm-webhook-activation-complete"
      >
        <div className="wizard-content">
          <h2>Webhook delivery is ready</h2>
          {startNotice}
          <p className="wizard-help">Copy the webhook URL and one-time secret before finishing.</p>
          <PdmWebhookSettings
            toolId={createdToolId}
            cadenceDisabled
            intervalHours={pdmConfig.reindex_interval_hours ?? 0}
            startMinute={pdmConfig.reindex_start_minute ?? null}
            timezone={pdmConfig.reindex_timezone ?? null}
            onIntervalChange={(value) =>
              setPdmConfig((current) => ({ ...current, reindex_interval_hours: value }))
            }
            onStartMinuteChange={(value) =>
              setPdmConfig((current) => ({ ...current, reindex_start_minute: value }))
            }
            onTimezoneChange={(value) =>
              setPdmConfig((current) => ({ ...current, reindex_timezone: value }))
            }
            webhookDeliveryRequested={false}
            onWebhookDeliveryRequestedChange={setConfigurePdmWebhookAfterCreate}
            activationResult={pdmWebhookActivationResult}
            onBusyChange={setPdmWebhookBusy}
          />
        </div>
        <div className="wizard-footer">
          <button type="button" className="btn" onClick={onSave} disabled={pdmWebhookBusy}>
            Done
          </button>
        </div>
      </section>
    );
  }

  return (
    <div className={`card wizard-card ${embedded ? 'embedded' : ''}`}>
      {!embedded && (
        <div className="wizard-header">
          <h2>{isEditing ? 'Edit Tool' : 'Add Tool'}</h2>
          <button type="button" className="close-btn" onClick={onClose} disabled={savingIndex}>
            <Icon name="close" size={18} />
          </button>
        </div>
      )}

      {/* Progress indicator */}
      <div className="wizard-progress" ref={progressRef}>
        {wizardSteps.map((step, index) => {
          if (isEditing && step === 'type') return null;
          const stepIndex = wizardSteps.indexOf(step);
          const isNavigable = canNavigateToStep(stepIndex);
          return (
            <button
              key={step}
              type="button"
              className={`wizard-step ${currentStep === step ? 'active' : ''} ${
                getCurrentStepIndex() > index ? 'completed' : ''
              } ${isNavigable ? 'navigable' : ''}`}
              onClick={() => goToStep(step)}
              disabled={!isNavigable}
            >
              <span className="step-number">{isEditing ? index : index + 1}</span>
              <span className="step-title">{getStepTitle(step)}</span>
            </button>
          );
        })}
      </div>

      {startNotice}
      {(httpApiHydrationError ?? error) && (
        <div className="error-banner">{httpApiHydrationError ?? error}</div>
      )}

      <div className="wizard-body">{renderStepContent()}</div>

      <div className="wizard-footer">
        <button
          type="button"
          className="btn btn-secondary"
          onClick={
            getCurrentStepIndex() === 0 || (isEditing && currentStep === 'connection')
              ? onClose
              : goToPreviousStep
          }
          disabled={
            savingIndex ||
            webhookOnly ||
            (pendingIndexActivation && currentStep === 'access') ||
            (toolType === 'solidworks' && (saving || testing || solidworksActionBusy || pdmBusy))
          }
        >
          {getCurrentStepIndex() === 0 || (isEditing && currentStep === 'connection')
            ? 'Cancel'
            : 'Back'}
        </button>

        {currentStep === 'review' ? (
          <button
            type="button"
            className="btn"
            onClick={handleSave}
            disabled={
              saving ||
              needsSearchMode ||
              editingSearch ||
              (toolType === 'solidworks' &&
                (pdmBusy || Object.values(pdmResolutions).includes('loading')))
            }
          >
            {saving
              ? 'Saving...'
              : webhookOnly
                ? 'Retry webhook'
                : resumeFolder
                  ? 'Activate and index'
                  : isEditing
                    ? 'Save Changes'
                    : 'Create Tool'}
          </button>
        ) : (
          <button type="button" className="btn" onClick={goToNextStep} disabled={!canProceed()}>
            {saving && toolType === 'solidworks' && currentStep === 'connection'
              ? 'Saving…'
              : 'Continue'}
          </button>
        )}
      </div>
    </div>
  );
}
