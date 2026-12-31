import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { isAbortError, parsePairingError } from '@/api/desktopPairing';
import type {
  LocalPairedServerView,
  PairedServerState,
  PairingErrorDetail,
  UnpairResponse,
} from '@/types/desktopPairing';

/** Asks the list to focus a server's control. A new `request` number means a new ask. */
export interface PairedServerFocusRequest {
  serverId?: string;
  action?: 'reauth' | 'manage';
  request: number;
}

export interface DesktopPairedServersProps {
  servers: LocalPairedServerView[];
  loading?: boolean;
  loadError?: string | null;
  onReload?: () => void;
  focusServerRequest?: PairedServerFocusRequest;
  onConnect: (
    resource: string,
    operationId: string,
    serverId?: string,
  ) => Promise<LocalPairedServerView>;
  onCancelConnect: (operationId: string) => Promise<void>;
  onRefresh: (serverId: string) => Promise<LocalPairedServerView | null> | void;
  onUnpair: (serverId: string) => Promise<UnpairResponse>;
  /** Servers with a refresh in flight, shared with the Tools tab. */
  refreshingIds?: ReadonlySet<string>;
  /** Last refresh failure per server, shared with the Tools tab. */
  refreshErrors?: Readonly<Record<string, string>>;
}

type PairPhase = 'idle' | 'waiting';

const STATE_LABELS: Record<PairedServerState, string> = {
  online: 'Online',
  offline: 'Offline',
  auth_expired: 'Sign-in expired',
  checking: 'Checking…',
};

const ADD_BUTTON_ID = 'desktop-paired-server-add';
const ADDRESS_ID = 'desktop-paired-server-address';
const CANCEL_SIGN_IN_ID = 'desktop-paired-server-cancel';
const ERROR_ID = 'desktop-paired-server-error';
const ACTION_ERROR_ID = 'desktop-paired-server-action-error';
const NOTICE_ID = 'desktop-paired-server-notice';
const CLOSE_FORM_ID = 'desktop-paired-server-form-close';
const CANONICAL_ID = 'desktop-paired-server-use-canonical';
const REAUTH_BASE_ID = 'desktop-paired-server-reauth';
const REFRESH_BASE_ID = 'desktop-paired-server-refresh';
const PARTIAL_UNPAIR_NOTICE =
  "Unpaired on this computer. The server couldn't be reached to end the sign-in. Revoke it from your account there.";
const CANCELLED_NOTICE = 'Sign-in cancelled.';
/** Failures that mean the typed address itself is wrong; a cancel or re-auth error does not. */
const ADDRESS_ERROR_CODES: ReadonlySet<string> = new Set([
  'invalid_url',
  'unreachable',
  'not_ragtime_server',
  'origin_mismatch',
  'already_paired',
]);

/** Single-server pages keep the plain ids that tests and anchors expect; multi-server pages suffix the server ID. */
function scopedId(base: string, serverId: string, single: boolean): string {
  return single ? base : `${base}-${serverId}`;
}

function availabilityText(server: LocalPairedServerView): string {
  if (server.state === 'online' && server.total_count === 0) {
    return 'No tools are shared with your account. Ask a server admin for access.';
  }
  return `${server.available_count} of ${server.total_count} tools available`;
}

export function DesktopPairedServers({
  servers,
  loading = false,
  loadError = null,
  onReload,
  focusServerRequest,
  onConnect,
  onCancelConnect,
  onRefresh,
  onUnpair,
  refreshingIds,
  refreshErrors,
}: DesktopPairedServersProps) {
  const [phase, setPhase] = useState<PairPhase>('idle');
  const [address, setAddress] = useState('');
  const [formOpen, setFormOpen] = useState(false);
  const [error, setError] = useState<PairingErrorDetail | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [pendingUnpairId, setPendingUnpairId] = useState<string | null>(null);
  const [unpairingId, setUnpairingId] = useState<string | null>(null);
  const operationRef = useRef<string | null>(null);
  const restoreFocus = useRef<string | null>(null);

  const single = servers.length === 1;
  // A loading or failed list never asks an already-paired user to pair again.
  const formVisible = formOpen || (servers.length === 0 && !loading && !loadError);
  const canonicalOrigin = error?.code === 'origin_mismatch' ? error.canonical_origin : null;
  const addressInvalid = error !== null && ADDRESS_ERROR_CODES.has(error.code);
  const pairingState = phase === 'waiting' ? 'waiting' : error ? 'failed' : 'idle';

  // Cancel takes focus when an unpair confirmation opens, so Enter never unpairs by accident.
  useEffect(() => {
    if (!pendingUnpairId) return;
    document
      .getElementById(scopedId('desktop-paired-server-unpair-cancel', pendingUnpairId, single))
      ?.focus();
  }, [pendingUnpairId, single]);

  // Sign-in waits in the browser, so focus moves to the one control that ends it.
  useEffect(() => {
    if (phase === 'waiting') document.getElementById(CANCEL_SIGN_IN_ID)?.focus();
  }, [phase]);

  // Restores focus to the control that opened or failed. Keeps the target until it renders.
  useEffect(() => {
    const target = restoreFocus.current;
    if (!target) return;
    const element = document.getElementById(target) as HTMLButtonElement | HTMLInputElement | null;
    if (!element || element.disabled) return;
    restoreFocus.current = null;
    element.focus();
  });

  // Focuses the Sign in again or Manage control of the server the parent asked about.
  // Two frames let a Settings section opened in the same action commit and become visible first.
  useEffect(() => {
    if (!focusServerRequest?.action) return;
    const { serverId, action } = focusServerRequest;
    const base = action === 'reauth' ? REAUTH_BASE_ID : REFRESH_BASE_ID;
    let outer = 0;
    let inner = 0;
    outer = requestAnimationFrame(() => {
      inner = requestAnimationFrame(() => {
        const scoped = serverId ? document.getElementById(`${base}-${serverId}`) : null;
        const element =
          scoped ??
          document.getElementById(base) ??
          document.querySelector<HTMLElement>(
            '#desktop-settings-item-ragtime-server .settings-accordion-header, #desktop-settings-item-ragtime-server button',
          );
        element?.focus();
      });
    });
    return () => {
      cancelAnimationFrame(outer);
      cancelAnimationFrame(inner);
    };
  }, [focusServerRequest]);

  async function connect(resource: string, failureFocus: string, serverId?: string) {
    const operationId = crypto.randomUUID();
    operationRef.current = operationId;
    setError(null);
    setActionError(null);
    setNotice(null);
    setPhase('waiting');
    try {
      await onConnect(resource, operationId, serverId);
      // Success unmounts the cancel control; keep focus on Pair another instead of <body>.
      if (document.activeElement?.id === CANCEL_SIGN_IN_ID) restoreFocus.current = ADD_BUTTON_ID;
      setAddress('');
      setFormOpen(false);
    } catch (caught) {
      if (!isAbortError(caught)) {
        const detail = parsePairingError(caught);
        if (detail.code === 'cancelled') setNotice(CANCELLED_NOTICE);
        else setError(detail);
        restoreFocus.current = failureFocus;
      }
    } finally {
      operationRef.current = null;
      setPhase('idle');
    }
  }

  function cancelSignIn() {
    const operationId = operationRef.current;
    if (!operationId) return;
    onCancelConnect(operationId).catch((caught: unknown) => {
      if (isAbortError(caught)) return;
      setActionError('Could not cancel sign-in. It expires after 3 minutes.');
    });
  }

  function submitAddress(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const resource = address.trim();
    if (!resource) {
      setError({
        code: 'invalid_url',
        message: 'Enter the server address, such as https://ragtime.example.com.',
      });
      restoreFocus.current = ADDRESS_ID;
      return;
    }
    void connect(resource, ADDRESS_ID);
  }

  function closeUnpair(server: LocalPairedServerView) {
    setPendingUnpairId(null);
    restoreFocus.current = scopedId('desktop-paired-server-unpair', server.id, single);
  }

  /** The confirmation stays open, busy, until the unpair settles. */
  async function confirmUnpair(server: LocalPairedServerView) {
    const remaining = servers.length - 1;
    setActionError(null);
    setUnpairingId(server.id);
    try {
      const result = await onUnpair(server.id);
      restoreFocus.current = remaining > 0 && !formOpen ? ADD_BUTTON_ID : ADDRESS_ID;
      setNotice(result.partial_unpair ? PARTIAL_UNPAIR_NOTICE : null);
    } catch (caught) {
      if (!isAbortError(caught)) {
        restoreFocus.current = scopedId('desktop-paired-server-unpair', server.id, single);
        setActionError(`Could not unpair ${server.host}. Try again.`);
      }
    } finally {
      setUnpairingId(null);
      setPendingUnpairId(null);
    }
  }

  return (
    <section
      id="desktop-paired-server"
      data-pairing-state={pairingState}
      className="paired-servers"
    >
      <p>
        Pair a Ragtime server to use its tools in chats on this computer. Each server&apos;s tools
        are listed separately.
      </p>
      {loading && servers.length === 0 && <p role="status">Loading paired servers…</p>}
      {loadError && servers.length === 0 && (
        <div className="paired-server-load-error" role="alert">
          <span>{loadError}</span>
          {onReload && (
            <button type="button" className="btn btn-sm btn-secondary" onClick={onReload}>
              Retry
            </button>
          )}
        </div>
      )}

      {servers.length > 0 && (
        <ul id="desktop-paired-server-list" className="paired-server-list">
          {servers.map((server) => {
            const reauthId = scopedId(REAUTH_BASE_ID, server.id, single);
            const refreshId = scopedId(REFRESH_BASE_ID, server.id, single);
            const unpairId = scopedId('desktop-paired-server-unpair', server.id, single);
            const promptId = scopedId('desktop-paired-server-unpair-prompt', server.id, single);
            const confirmId = scopedId('desktop-paired-server-unpair-confirm', server.id, single);
            const cancelId = scopedId('desktop-paired-server-unpair-cancel', server.id, single);
            const isUnpairing = unpairingId === server.id;
            return (
              <li
                key={server.id}
                className="paired-server-row"
                data-paired-server-id={server.id}
                data-server-state={server.state}
              >
                <div className="paired-server-summary">
                  <h3>
                    <code>{server.host}</code>
                  </h3>
                  <p className="paired-server-origin">
                    <code>{server.origin}</code>
                  </p>
                  <span className="tool-badge" data-server-status={server.state}>
                    {STATE_LABELS[server.state]}
                  </span>
                  <p className="paired-server-account">Signed in as {server.account_label}</p>
                  <p className="paired-server-availability">{availabilityText(server)}</p>
                </div>

                {pendingUnpairId === server.id ? (
                  <div
                    className="paired-server-confirm"
                    role="group"
                    aria-label={`Unpair ${server.host}`}
                    onKeyDown={(event) => {
                      if (event.key !== 'Escape') return;
                      event.stopPropagation();
                      if (!isUnpairing) closeUnpair(server);
                    }}
                  >
                    <p id={promptId}>
                      {`Unpair ${server.host}? Its tools are removed from all chats on this computer. Chats and local tools stay.`}
                    </p>
                    <button
                      id={cancelId}
                      type="button"
                      className="btn btn-sm btn-secondary"
                      disabled={isUnpairing}
                      onClick={() => closeUnpair(server)}
                    >
                      Cancel
                    </button>
                    <button
                      id={confirmId}
                      type="button"
                      className="btn btn-sm btn-danger"
                      aria-describedby={promptId}
                      disabled={isUnpairing}
                      onClick={() => void confirmUnpair(server)}
                    >
                      {isUnpairing ? 'Unpairing…' : 'Confirm unpair'}
                    </button>
                  </div>
                ) : (
                  <div className="paired-server-actions">
                    {server.state === 'auth_expired' && (
                      <button
                        id={reauthId}
                        type="button"
                        className="btn btn-sm btn-primary"
                        data-paired-server-action="reauth"
                        disabled={phase === 'waiting'}
                        onClick={() => void connect(server.origin, reauthId, server.id)}
                      >
                        Sign in again
                      </button>
                    )}
                    <button
                      id={refreshId}
                      type="button"
                      className="btn btn-sm btn-secondary"
                      data-paired-server-action="refresh"
                      disabled={refreshingIds?.has(server.id) || phase === 'waiting'}
                      onClick={() => void onRefresh(server.id)}
                    >
                      {refreshingIds?.has(server.id)
                        ? 'Checking…'
                        : server.state === 'offline'
                          ? 'Retry'
                          : 'Refresh'}
                    </button>
                    <button
                      id={unpairId}
                      type="button"
                      className="btn btn-sm btn-secondary"
                      data-paired-server-action="unpair"
                      disabled={phase === 'waiting'}
                      onClick={() => setPendingUnpairId(server.id)}
                    >
                      Unpair
                    </button>
                  </div>
                )}
                {refreshErrors?.[server.id] && (
                  <p className="paired-server-refresh-error" role="alert">
                    {`Could not refresh ${server.host}. Try again.`}
                  </p>
                )}
              </li>
            );
          })}
        </ul>
      )}

      {phase === 'waiting' && (
        <div className="paired-server-waiting" role="status">
          <p>Finish signing in in your browser. This request expires after 3 minutes.</p>
          <button
            id={CANCEL_SIGN_IN_ID}
            type="button"
            className="btn btn-sm btn-secondary"
            onClick={cancelSignIn}
          >
            Cancel sign-in
          </button>
        </div>
      )}

      {error && (
        <div className="paired-server-error">
          <p id={ERROR_ID} role="alert">
            {error.message}
          </p>
          {canonicalOrigin && (
            <button
              id={CANONICAL_ID}
              type="button"
              className="btn btn-sm btn-primary"
              disabled={phase === 'waiting'}
              onClick={() => {
                setAddress(canonicalOrigin);
                void connect(canonicalOrigin, ADDRESS_ID);
              }}
            >
              {`Use ${canonicalOrigin}`}
            </button>
          )}
        </div>
      )}
      {actionError && (
        <p id={ACTION_ERROR_ID} role="alert">
          {actionError}
        </p>
      )}
      {notice && (
        <p id={NOTICE_ID} role="status">
          {notice}
        </p>
      )}

      {servers.length > 0 && !formOpen && (
        <button
          id={ADD_BUTTON_ID}
          type="button"
          className="btn btn-sm btn-secondary"
          disabled={phase === 'waiting'}
          onClick={() => {
            setFormOpen(true);
            restoreFocus.current = ADDRESS_ID;
          }}
        >
          Pair another server
        </button>
      )}

      {formVisible && (
        <form
          id="desktop-paired-server-form"
          className="paired-server-form"
          noValidate
          onSubmit={submitAddress}
        >
          <label htmlFor={ADDRESS_ID}>Server address</label>
          <input
            id={ADDRESS_ID}
            type="url"
            className="input"
            placeholder="https://ragtime.example.com"
            autoComplete="url"
            spellCheck={false}
            value={address}
            readOnly={phase === 'waiting'}
            aria-invalid={addressInvalid}
            aria-describedby={addressInvalid ? ERROR_ID : undefined}
            onChange={(event) => setAddress(event.target.value)}
          />
          <div className="paired-server-form-actions">
            <button type="submit" className="btn btn-sm btn-primary" disabled={phase === 'waiting'}>
              Sign in and pair
            </button>
            {servers.length > 0 && (
              <button
                id={CLOSE_FORM_ID}
                type="button"
                className="btn btn-sm btn-secondary"
                disabled={phase === 'waiting'}
                onClick={() => {
                  setFormOpen(false);
                  setError(null);
                  restoreFocus.current = ADD_BUTTON_ID;
                }}
              >
                Close
              </button>
            )}
          </div>
        </form>
      )}
    </section>
  );
}
