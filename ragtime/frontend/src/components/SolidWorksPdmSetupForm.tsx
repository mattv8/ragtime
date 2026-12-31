import { useEffect, useRef, useState } from 'react';
import { api } from '../api/client';
import type { SolidworksPdmConnectionConfig, ToolConfig } from '../types/api';
import { quickSetupPdmConfig } from './pdm/pdmDefaults';
import { InfoPopover } from './shared/InfoPopover';
import { PdmMessage } from './shared/PdmMessage';

export interface SolidWorksPdmSetupFormProps {
  onCreated: (tool: ToolConfig) => void;
  onCancel: () => void;
  disabled?: boolean;
  onBusyChange?: (busy: boolean) => void;
  onIndexError?: (message: string) => void;
  linkedDatabases?: string[];
  existingTools?: ToolConfig[];
  onLinkExisting?: (tool: ToolConfig) => void;
}

const errorMessage = (error: unknown) => (error instanceof Error ? error.message : String(error));

export function SolidWorksPdmSetupForm({
  onCreated,
  onCancel,
  disabled,
  onBusyChange,
  onIndexError,
  linkedDatabases = [],
  existingTools = [],
  onLinkExisting,
}: SolidWorksPdmSetupFormProps) {
  const [host, setHost] = useState('');
  const [port, setPort] = useState(1433);
  const [user, setUser] = useState('');
  const [password, setPassword] = useState('');
  const [database, setDatabase] = useState('');
  const [databases, setDatabases] = useState<string[] | null>(null);
  const [noDatabases, setNoDatabases] = useState(false);
  const [touched, setTouched] = useState<Record<string, boolean>>({});
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [createdWithoutPolicy, setCreatedWithoutPolicy] = useState(false);
  const hostInput = useRef<HTMLInputElement>(null);
  const formRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    hostInput.current?.focus();
  }, []);
  useEffect(() => {
    onBusyChange?.(busy);
    return () => {
      if (busy) onBusyChange?.(false);
    };
  }, [busy, onBusyChange]);

  const portValid = Number.isInteger(port) && port >= 1 && port <= 65535;
  const validConnection = Boolean(host.trim() && user.trim() && password && portValid);
  const trimmedDatabase = database.trim();
  const normalizedDatabase = trimmedDatabase.toLowerCase();
  const alreadyLinked =
    !!normalizedDatabase &&
    linkedDatabases.some((name) => name.trim().toLowerCase() === normalizedDatabase);
  const existingTool =
    normalizedDatabase && !alreadyLinked
      ? existingTools.find(
          (tool) =>
            (tool.connection_config as SolidworksPdmConnectionConfig).database
              ?.trim()
              .toLowerCase() === normalizedDatabase,
        )
      : undefined;
  const duplicateError = alreadyLinked
    ? `“${trimmedDatabase}” is already linked.`
    : existingTool
      ? `A PDM tool for “${trimmedDatabase}” already exists.`
      : '';
  const errors: Record<string, string> = {
    host: host.trim() ? '' : 'Enter a SQL Server host.',
    port: portValid ? '' : 'Enter a whole number from 1 to 65535.',
    user: user.trim() ? '' : 'Enter a user.',
    password: password ? '' : 'Enter a password.',
    database: database.trim() ? '' : 'Enter a database.',
  };
  const fieldError = (field: string) =>
    field === 'database' && duplicateError ? duplicateError : touched[field] && errors[field];
  const markTouched = (field: string) => setTouched((previous) => ({ ...previous, [field]: true }));
  const clearDiscovery = () => {
    setDatabases(null);
    setNoDatabases(false);
  };
  const discover = async () => {
    setBusy(true);
    setError(null);
    setStatus('Discovering…');
    try {
      const result = await api.discoverMssqlDatabases({ host, port, user, password });
      if (!result.success) throw new Error(result.error || 'Discovery failed');
      const names = result.database_options?.length
        ? result.database_options.filter((item) => item.accessible).map((item) => item.name)
        : result.databases;
      setDatabases(names.length ? names : null);
      setNoDatabases(names.length === 0);
      if (names.length && !names.includes(database)) setDatabase('');
    } catch (err) {
      setError(`Could not discover databases: ${errorMessage(err)}.`);
    } finally {
      setBusy(false);
      setStatus('');
    }
  };

  const submit = async () => {
    if (alreadyLinked || (existingTool && onLinkExisting)) return;
    setBusy(true);
    setError(null);
    setStatus('Testing the connection…');
    const fields = {
      host: host.trim(),
      port,
      user: user.trim(),
      password,
      database: database.trim(),
    };
    try {
      const result = await api.discoverPdmSchema(fields);
      if (!result.success) throw new Error(result.error || 'Connection failed');
    } catch (err) {
      setError(`Could not connect: ${errorMessage(err)}. Nothing was created.`);
      setBusy(false);
      setStatus('');
      return;
    }
    setStatus('Creating the PDM tool…');
    let tool: ToolConfig;
    try {
      tool = await api.createToolConfig({
        name: `PDM ${fields.database}`,
        tool_type: 'solidworks_pdm',
        connection_config: quickSetupPdmConfig(fields),
        skip_indexing: true,
      });
    } catch (err) {
      setError(`Could not create the PDM tool: ${errorMessage(err)}.`);
      setBusy(false);
      setStatus('');
      return;
    }
    try {
      await api.updateToolAccessPolicy(tool.id, {
        tool_id: tool.id,
        default_chat_access: 'deny',
        default_workspace_access: 'deny',
        default_mcp_access: 'deny',
        users: [],
        groups: [],
      });
    } catch (err) {
      setCreatedWithoutPolicy(true);
      setError(
        `The PDM tool was created, but its access policy could not be saved: ${errorMessage(err)}. Find it in Tools.`,
      );
      setBusy(false);
      setStatus('');
      return;
    }
    setStatus('Starting the first index…');
    try {
      await api.triggerPdmIndex(tool.id);
    } catch (err) {
      const indexError = `Could not start indexing: ${errorMessage(err)}`;
      setError(indexError);
      onIndexError?.(indexError);
    }
    setBusy(false);
    setStatus('');
    onCreated(tool);
  };

  return (
    <div
      ref={formRef}
      id="solidworks-pdm-setup"
      role="group"
      aria-label="New search index connection"
      aria-busy={busy}
      onKeyDown={(event) => {
        if (
          event.key === 'Escape' &&
          !busy &&
          !event.defaultPrevented &&
          !formRef.current?.querySelector('.info-popover-trigger[aria-expanded="true"]')
        ) {
          event.preventDefault();
          onCancel();
        }
      }}
    >
      <div id="solidworks-pdm-setup-intro-row" className="sw-setup-intro-row">
        <p id="solidworks-pdm-setup-intro" className="sw-muted">
          Read-only SQL login for the search index.
        </p>
        <InfoPopover id="solidworks-pdm-setup-readonly-help" label="About the SQL login">
          Ragtime reads vault metadata with this login to build the search index. A read-only login
          is enough. It is never used to open or change vault files. The SolidWorks agent uses the
          Windows PDM login for that.
        </InfoPopover>
      </div>
      <fieldset className="sw-pdm-controls" disabled={disabled || busy}>
        <div id="solidworks-pdm-setup-server-row" className="sw-setup-grid">
          <div className="form-group">
            <label htmlFor="solidworks-pdm-setup-host">SQL Server host</label>
            <input
              ref={hostInput}
              id="solidworks-pdm-setup-host"
              type="text"
              required
              value={host}
              placeholder="pdm-sql.example.local"
              onChange={(event) => {
                setHost(event.target.value);
                clearDiscovery();
              }}
              onBlur={() => markTouched('host')}
              aria-invalid={!!fieldError('host')}
              aria-describedby={fieldError('host') ? 'solidworks-pdm-setup-host-error' : undefined}
            />
            {fieldError('host') && (
              <PdmMessage id="solidworks-pdm-setup-host-error" tone="error">
                {errors.host}
              </PdmMessage>
            )}
          </div>
          <div className="form-group">
            <label htmlFor="solidworks-pdm-setup-port">Port</label>
            <input
              id="solidworks-pdm-setup-port"
              type="number"
              required
              min={1}
              max={65535}
              step={1}
              value={port}
              onChange={(event) => {
                setPort(Number(event.target.value));
                clearDiscovery();
              }}
              onBlur={() => markTouched('port')}
              aria-invalid={!!fieldError('port')}
              aria-describedby={fieldError('port') ? 'solidworks-pdm-setup-port-error' : undefined}
            />
            {fieldError('port') && (
              <PdmMessage id="solidworks-pdm-setup-port-error" tone="error">
                {errors.port}
              </PdmMessage>
            )}
          </div>
        </div>
        <div id="solidworks-pdm-setup-login-row" className="sw-setup-grid">
          <div className="form-group">
            <label htmlFor="solidworks-pdm-setup-user">SQL user (read-only)</label>
            <input
              id="solidworks-pdm-setup-user"
              type="text"
              required
              value={user}
              placeholder={'sa or domain\\user'}
              onChange={(event) => {
                setUser(event.target.value);
                clearDiscovery();
              }}
              onBlur={() => markTouched('user')}
              aria-invalid={!!fieldError('user')}
              aria-describedby={fieldError('user') ? 'solidworks-pdm-setup-user-error' : undefined}
            />
            {fieldError('user') && (
              <PdmMessage id="solidworks-pdm-setup-user-error" tone="error">
                {errors.user}
              </PdmMessage>
            )}
          </div>
          <div className="form-group">
            <label htmlFor="solidworks-pdm-setup-password">SQL password</label>
            <input
              id="solidworks-pdm-setup-password"
              type="password"
              required
              autoComplete="off"
              value={password}
              onChange={(event) => {
                setPassword(event.target.value);
                clearDiscovery();
              }}
              onBlur={() => markTouched('password')}
              aria-invalid={!!fieldError('password')}
              aria-describedby={
                fieldError('password') ? 'solidworks-pdm-setup-password-error' : undefined
              }
            />
            {fieldError('password') && (
              <PdmMessage id="solidworks-pdm-setup-password-error" tone="error">
                {errors.password}
              </PdmMessage>
            )}
          </div>
        </div>
        <div className="form-group">
          <label htmlFor="solidworks-pdm-setup-database">Vault database</label>
          <div className="sw-input-with-action">
            {databases === null ? (
              <input
                id="solidworks-pdm-setup-database"
                type="text"
                required
                value={database}
                onChange={(event) => setDatabase(event.target.value)}
                onBlur={() => markTouched('database')}
                aria-invalid={!!fieldError('database')}
                aria-describedby={
                  fieldError('database') ? 'solidworks-pdm-setup-database-error' : undefined
                }
              />
            ) : (
              <select
                id="solidworks-pdm-setup-database"
                required
                value={database}
                onChange={(event) => setDatabase(event.target.value)}
                onBlur={() => markTouched('database')}
                aria-invalid={!!fieldError('database')}
                aria-describedby={
                  fieldError('database') ? 'solidworks-pdm-setup-database-error' : undefined
                }
              >
                <option value="">Choose a database</option>
                {databases.map((name) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
              </select>
            )}
            <button
              id="solidworks-pdm-setup-discover"
              type="button"
              className="btn btn-secondary"
              disabled={!validConnection}
              onClick={() => void discover()}
            >
              {status === 'Discovering…' ? 'Discovering…' : 'Discover'}
            </button>
          </div>
          {fieldError('database') && (
            <PdmMessage id="solidworks-pdm-setup-database-error" tone="error">
              {fieldError('database')}
            </PdmMessage>
          )}
          {existingTool && (
            <button
              id="solidworks-pdm-setup-link-existing"
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => onLinkExisting?.(existingTool)}
            >
              Link {existingTool.name}
            </button>
          )}
          {noDatabases && (
            <p className="field-help">
              No databases found. Enter the vault database name manually.
            </p>
          )}
        </div>
        <div className="sw-actions">
          <button
            id="solidworks-pdm-setup-submit"
            type="button"
            className="btn"
            disabled={
              createdWithoutPolicy ||
              !validConnection ||
              !trimmedDatabase ||
              alreadyLinked ||
              !!(existingTool && onLinkExisting)
            }
            onClick={() => void submit()}
          >
            Connect and start indexing
          </button>
          <button
            id="solidworks-pdm-setup-cancel"
            type="button"
            className="btn btn-secondary"
            onClick={onCancel}
          >
            Cancel
          </button>
        </div>
      </fieldset>
      <p id="solidworks-pdm-setup-status" role="status" aria-live="polite">
        {status}
      </p>
      {error && (
        <p id="solidworks-pdm-setup-error" role="alert">
          {error}
        </p>
      )}
      <p id="solidworks-pdm-setup-fallback" className="field-help">
        Need an SSH tunnel or filters?{' '}
        <a
          className="sw-inline-link"
          href="?view=tools#tools-connections"
          target="_blank"
          rel="noopener noreferrer"
        >
          Add it in Tools
        </a>{' '}
        (opens in a new tab), then choose Refresh.
      </p>
    </div>
  );
}
