import { useCallback, useEffect, useRef, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { apiFetch } from '@/api/client';
import { AuthorizationCodePanel, DeviceCodeAuthPanel } from './ProviderSignInPanels';
import './DesktopProviderSignIn.css';

export type DesktopSignInProvider = 'github_copilot' | 'openai_codex' | 'claude_code';
type DeviceProvider = Exclude<DesktopSignInProvider, 'claude_code'>;

/** Whether the provider can discover models now: connected, and for Claude Code also installed. */
export interface DesktopSignInReadiness {
  provider: DesktopSignInProvider;
  ready: boolean;
}

export interface DesktopProviderSignInProps {
  hideDisconnect?: boolean;
  provider: DesktopSignInProvider;
  /** Called once when a sign-in completes. */
  onConnected?: () => void;
  /**
   * Single source of readiness for the parent. Reported on the initial status
   * (true and false), on sign-in completion, and on Claude executable changes.
   */
  onReadinessChange?: (readiness: DesktopSignInReadiness) => void;
  /** Called after Disconnect removes the saved sign-in. */
  onDisconnected?: () => void;
  /** Reports whether an authorization prompt (device code or pasted code) is open. */
  onAuthPromptChange?: (open: boolean) => void;
}

const PROVIDER_LABELS: Record<DesktopSignInProvider, string> = {
  github_copilot: 'GitHub Copilot',
  openai_codex: 'OpenAI Codex',
  claude_code: 'Claude Code',
};
const CLAUDE_BASE = '/desktop/provider-auth/claude_code';

interface DeviceStart {
  request_id: string;
  verification_uri: string;
  verification_uri_complete?: string | null;
  user_code: string;
  interval: number;
  expires_in: number;
}

interface DevicePoll {
  status: 'pending' | 'connected' | 'failed' | 'expired';
  message: string;
  retry_after_seconds?: number | null;
}

interface ClaudeStatus {
  connected: boolean;
  installed: boolean;
  command?: string | null;
  error?: string | null;
}

interface ClaudeStart {
  request_id: string;
  authorization_url: string;
  expires_in: number;
  message: string;
}

interface ClaudeResult {
  status: 'pending' | 'connected' | 'failed' | 'expired';
  message: string;
}

/** Per-attempt bookkeeping. Each new attempt bumps `generation`, so late responses and timers are ignored. */
interface AttemptState {
  generation: number;
  requestId: string | null;
  intervalSeconds: number;
  pollTimer: number | null;
  expiryTimer: number | null;
}

class SignInRequestError extends Error {}

const PARTIAL_DISCONNECT_FALLBACK =
  'Disconnected from Ragtime, but the saved credential file could not be removed. Check the profile directory.';

/** The saved sign-in is removed on the server, but its credential file remains. */
class PartialDisconnectError extends Error {}

/** Deletes the saved sign-in. Throws PartialDisconnectError when the server committed the removal only partly. */
async function deleteSavedSignIn(path: string): Promise<void> {
  const response = await apiFetch(path, { method: 'DELETE' });
  if (response.ok) return;
  const body: unknown = await response.json().catch(() => null);
  const detail =
    body && typeof body === 'object' && 'detail' in body
      ? (body as { detail: unknown }).detail
      : null;
  if (
    detail &&
    typeof detail === 'object' &&
    (detail as { code?: unknown }).code === 'disconnect_partial'
  ) {
    const message = (detail as { message?: unknown }).message;
    throw new PartialDisconnectError(
      typeof message === 'string' && message ? message : PARTIAL_DISCONNECT_FALLBACK,
    );
  }
  throw new SignInRequestError('Request failed. Try again.');
}

export function isHttpsUrl(value: string): boolean {
  try {
    return new URL(value).protocol === 'https:';
  } catch {
    return false;
  }
}

/** Opens an HTTPS link in the system browser; resolves false when it cannot be opened. */
export async function openSystemBrowser(url: string): Promise<boolean> {
  if (!isHttpsUrl(url)) {
    return false;
  }
  try {
    await invoke('desktop_open_link', { url });
    return true;
  } catch {
    return false;
  }
}

async function requestJson<T>(path: string, options: RequestInit = {}): Promise<T> {
  const response = await apiFetch(path, options);
  const body: unknown = await response.json().catch(() => null);
  if (!response.ok) {
    const detail =
      body && typeof body === 'object' && 'detail' in body
        ? (body as { detail: unknown }).detail
        : null;
    throw new SignInRequestError(
      typeof detail === 'string' && detail ? detail : 'Request failed. Try again.',
    );
  }
  return body as T;
}

function jsonRequest(method: 'POST' | 'PUT', body?: unknown): RequestInit {
  return body === undefined
    ? { method }
    : { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
}

/** E1 cancel reply: `won` (cancelled before commit), `too_late` (sign-in completed first), `already_ended`. */
interface CancelReply {
  status: string;
  outcome?: string;
  /** Claude Code cancel replies carry a user-facing message. */
  message?: string;
}

/** Asks the server to cancel and reports what it decided. `null` means the outcome is unknown. */
async function confirmCancel(base: string, requestId: string): Promise<CancelReply | null> {
  try {
    return await requestJson<CancelReply>(
      `${base}/cancel`,
      jsonRequest('POST', { request_id: requestId }),
    );
  } catch {
    return null;
  }
}

/** Fire-and-forget cancel for unmount and provider switch, where no state may change. */
async function sendCancel(base: string, requestId: string): Promise<void> {
  await confirmCancel(base, requestId);
}

function messageFrom(error: unknown, fallback: string): string {
  return error instanceof SignInRequestError ? error.message : fallback;
}

/** Ends ownership of the open request: stops timers, returns its ID, does not cancel it. */
function detachAttempt(state: AttemptState): string | null {
  state.generation += 1;
  clearAttemptTimers(state);
  const requestId = state.requestId;
  state.requestId = null;
  return requestId;
}

function newAttemptState(): AttemptState {
  return { generation: 0, requestId: null, intervalSeconds: 5, pollTimer: null, expiryTimer: null };
}

function clearAttemptTimers(state: AttemptState): void {
  if (state.pollTimer !== null) window.clearTimeout(state.pollTimer);
  if (state.expiryTimer !== null) window.clearTimeout(state.expiryTimer);
  state.pollTimer = null;
  state.expiryTimer = null;
}

/**
 * Settings sign-in for the three subscription providers. The provider is a
 * key on the inner view, so switching providers unmounts the previous view and
 * cancels its pending request.
 */
export function DesktopProviderSignIn({
  provider,
  hideDisconnect = false,
  onConnected,
  onReadinessChange,
  onDisconnected,
  onAuthPromptChange,
}: DesktopProviderSignInProps) {
  if (provider === 'claude_code') {
    return (
      <ClaudeCodeSignIn
        key={provider}
        hideDisconnect={hideDisconnect}
        onConnected={onConnected}
        onReadinessChange={onReadinessChange}
        onDisconnected={onDisconnected}
        onAuthPromptChange={onAuthPromptChange}
      />
    );
  }
  return (
    <DeviceSignIn
      key={provider}
      hideDisconnect={hideDisconnect}
      provider={provider}
      onConnected={onConnected}
      onReadinessChange={onReadinessChange}
      onDisconnected={onDisconnected}
      onAuthPromptChange={onAuthPromptChange}
    />
  );
}

/**
 * Reports whether an authorization prompt is open. Reports false on unmount, so the parent
 * never keeps a prompt state for a sign-in that no longer exists. The callback is read through a
 * ref, so a new callback identity does not re-report.
 */
function useAuthPromptReporter(
  open: boolean,
  onAuthPromptChange: ((open: boolean) => void) | undefined,
) {
  const callbackRef = useRef(onAuthPromptChange);
  useEffect(() => {
    callbackRef.current = onAuthPromptChange;
  });
  useEffect(() => {
    callbackRef.current?.(open);
  }, [open]);
  useEffect(() => () => callbackRef.current?.(false), []);
}

/** Hook: a stable readiness reporter, and a check that the component is still mounted. */
function useReadinessReporter(
  provider: DesktopSignInProvider,
  onReadinessChange: ((readiness: DesktopSignInReadiness) => void) | undefined,
) {
  const alive = useRef(false);
  const callbackRef = useRef(onReadinessChange);
  useEffect(() => {
    callbackRef.current = onReadinessChange;
  });
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);
  const report = useCallback(
    (ready: boolean) => {
      if (alive.current) callbackRef.current?.({ provider, ready });
    },
    [provider],
  );
  const isAlive = useCallback(() => alive.current, []);
  return { report, isAlive };
}

/**
 * Holds the id of the control that should take focus, applied once it is rendered and enabled.
 * Used to return focus after an inline confirmation closes.
 */
function useRestoreFocus() {
  const target = useRef<string | null>(null);
  useEffect(() => {
    const id = target.current;
    if (!id) return;
    const element = document.getElementById(id) as HTMLButtonElement | null;
    if (!element || element.disabled) return;
    target.current = null;
    element.focus();
  });
  return target;
}

type DeviceView =
  | { kind: 'idle' }
  | { kind: 'starting' }
  | { kind: 'waiting'; start: DeviceStart }
  | { kind: 'settling'; message: string }
  | { kind: 'failed'; message: string };

/** What the server confirmed about a cancel: won, already ended, or unknown when the reply failed. */
type EndedOutcome = 'won' | 'already_ended' | 'unknown';

function cancelNotice(outcome: EndedOutcome): string {
  if (outcome === 'won') return 'Sign-in cancelled.';
  if (outcome === 'already_ended') {
    return 'That sign-in had already ended. Start again if you still need to connect.';
  }
  return 'Could not confirm cancellation. Checking sign-in status.';
}

function DeviceSignIn({
  provider,
  hideDisconnect,
  onConnected,
  onReadinessChange,
  onDisconnected,
  onAuthPromptChange,
}: {
  provider: DeviceProvider;
  hideDisconnect: boolean;
  onConnected?: () => void;
  onReadinessChange?: (readiness: DesktopSignInReadiness) => void;
  onDisconnected?: () => void;
  onAuthPromptChange?: (open: boolean) => void;
}) {
  const label = PROVIDER_LABELS[provider];
  const base = `/desktop/provider-auth/${provider}`;
  const [connected, setConnected] = useState<boolean | null>(null);
  const [view, setView] = useState<DeviceView>({ kind: 'idle' });
  const [notice, setNotice] = useState<string | null>(null);
  const [disconnecting, setDisconnecting] = useState(false);
  const [confirmingDisconnect, setConfirmingDisconnect] = useState(false);
  const attemptRef = useRef<AttemptState>(newAttemptState());
  const onConnectedRef = useRef(onConnected);
  const onDisconnectedRef = useRef(onDisconnected);
  const { report, isAlive } = useReadinessReporter(provider, onReadinessChange);
  const restoreFocus = useRestoreFocus();
  const disconnectId = `desktop-${provider}-disconnect`;
  const disconnectCancelId = `${disconnectId}-cancel`;
  const authorizeId = `desktop-${provider}-authorize`;
  const disconnectPromptId = `${disconnectId}-prompt`;

  useEffect(() => {
    if (confirmingDisconnect) document.getElementById(disconnectCancelId)?.focus();
  }, [confirmingDisconnect, disconnectCancelId]);

  useEffect(() => {
    onConnectedRef.current = onConnected;
    onDisconnectedRef.current = onDisconnected;
  });

  useAuthPromptReporter(view.kind === 'waiting', onAuthPromptChange);

  useEffect(() => {
    let current = true;
    requestJson<{ connected: boolean }>(`${base}/status`)
      .then((status) => {
        if (!current) return;
        const ready = Boolean(status.connected);
        setConnected(ready);
        report(ready);
      })
      .catch(() => {
        if (!current) return;
        setConnected(false);
        setNotice('Sign-in status could not be checked.');
        report(false);
      });
    return () => {
      current = false;
    };
  }, [base, report]);

  // Unmount or provider switch: stop timers and cancel best-effort. No state is touched.
  const endAttempt = useCallback(() => {
    const requestId = detachAttempt(attemptRef.current);
    if (requestId !== null) void sendCancel(base, requestId);
  }, [base]);

  useEffect(() => endAttempt, [endAttempt]);

  const isCurrent = (generation: number) => attemptRef.current.generation === generation;

  const readStatus = async (): Promise<boolean | null> => {
    try {
      const status = await requestJson<{ connected: boolean }>(`${base}/status`);
      return Boolean(status.connected);
    } catch {
      return null;
    }
  };

  // Resolves a request the UI is ending. A completed sign-in always wins over a cancel:
  // `too_late` means the server saved it, so it is reported as connected, not cancelled.
  const settle = async (requestId: string, ended: (outcome: EndedOutcome) => void) => {
    const settledGeneration = attemptRef.current.generation;
    const reply = await confirmCancel(base, requestId);
    if (!isAlive() || !isCurrent(settledGeneration)) return;
    if (reply?.outcome === 'too_late' || reply?.status === 'connected') {
      setConnected(true);
      report(true);
      setNotice(null);
      setView({ kind: 'idle' });
      onConnectedRef.current?.();
      return;
    }
    ended(
      reply?.outcome === 'won' || reply?.outcome === 'already_ended' ? reply.outcome : 'unknown',
    );
    // Resync the stored state now that the server has confirmed the end.
    const stored = await readStatus();
    if (!isAlive() || !isCurrent(settledGeneration) || stored === null) return;
    setConnected(stored);
    report(stored);
  };

  // Ends an attempt the UI did not complete: waits for the server before showing a result.
  const fail = (requestId: string | null, message: string) => {
    if (requestId === null) {
      setView({ kind: 'failed', message });
      return;
    }
    setView({ kind: 'settling', message: `Checking ${label} sign-in…` });
    void settle(requestId, () => setView({ kind: 'failed', message }));
  };

  const expire = (generation: number) => {
    if (!isCurrent(generation)) return;
    fail(detachAttempt(attemptRef.current), `${label} authorization code expired. Start again.`);
  };

  const schedulePoll = (generation: number, requestId: string, delaySeconds: number) => {
    attemptRef.current.pollTimer = window.setTimeout(() => {
      void pollOnce(generation, requestId);
    }, delaySeconds * 1000);
  };

  const pollOnce = async (generation: number, requestId: string) => {
    try {
      const result = await requestJson<DevicePoll>(
        `${base}/poll`,
        jsonRequest('POST', { request_id: requestId }),
      );
      if (!isCurrent(generation)) return;
      if (result.status === 'pending') {
        schedulePoll(
          generation,
          requestId,
          result.retry_after_seconds ?? attemptRef.current.intervalSeconds,
        );
        return;
      }
      // The server has already closed this request; nothing to cancel.
      detachAttempt(attemptRef.current);
      if (result.status === 'connected') {
        setConnected(true);
        setView({ kind: 'idle' });
        report(true);
        onConnectedRef.current?.();
        return;
      }
      setView({
        kind: 'failed',
        message: result.message || `${label} sign-in failed. Start again.`,
      });
    } catch (error) {
      if (!isCurrent(generation)) return;
      fail(
        detachAttempt(attemptRef.current),
        messageFrom(error, `${label} sign-in could not be checked. Try again.`),
      );
    }
  };

  const start = async () => {
    endAttempt();
    const generation = attemptRef.current.generation;
    setNotice(null);
    setConfirmingDisconnect(false);
    setView({ kind: 'starting' });
    try {
      const started = await requestJson<DeviceStart>(`${base}/start`, { method: 'POST' });
      if (!isCurrent(generation)) {
        void sendCancel(base, started.request_id);
        return;
      }
      if (!isHttpsUrl(started.verification_uri)) {
        void sendCancel(base, started.request_id);
        throw new SignInRequestError(`${label} returned an unexpected authorization address.`);
      }
      const state = attemptRef.current;
      state.requestId = started.request_id;
      state.intervalSeconds = started.interval;
      setView({ kind: 'waiting', start: started });
      state.expiryTimer = window.setTimeout(() => expire(generation), started.expires_in * 1000);
      schedulePoll(generation, started.request_id, started.interval);
    } catch (error) {
      if (!isCurrent(generation)) return;
      setView({
        kind: 'failed',
        message: messageFrom(error, `${label} sign-in could not start. Try again.`),
      });
    }
  };

  // Manual cancel: the outcome comes from the server. Nothing is shown as cancelled until it confirms.
  const cancel = () => {
    const requestId = detachAttempt(attemptRef.current);
    setNotice(null);
    if (requestId === null) {
      setView({ kind: 'idle' });
      return;
    }
    setView({ kind: 'settling', message: `Cancelling ${label} sign-in…` });
    void settle(requestId, (outcome) => {
      setView({ kind: 'idle' });
      setNotice(cancelNotice(outcome));
    });
  };

  // Only offered with no open attempt. The server copy is removed before the UI reports it;
  // on failure the previous state stays.
  const disconnect = async () => {
    if (disconnecting) return;
    endAttempt();
    setDisconnecting(true);
    setNotice(null);
    try {
      await deleteSavedSignIn(`/desktop/provider/${provider}`);
      if (!isAlive()) return;
      setConnected(false);
      setView({ kind: 'idle' });
      setConfirmingDisconnect(false);
      restoreFocus.current = authorizeId;
      report(false);
      onDisconnectedRef.current?.();
    } catch (error) {
      if (error instanceof PartialDisconnectError) {
        // The removal is committed, so the parent reconciles even after unmount.
        onDisconnectedRef.current?.();
        if (!isAlive()) return;
        setConnected(false);
        setView({ kind: 'idle' });
        setConfirmingDisconnect(false);
        restoreFocus.current = authorizeId;
        report(false);
        setNotice(error.message);
        return;
      }
      if (!isAlive()) return;
      setConfirmingDisconnect(false);
      restoreFocus.current = disconnectId;
      setNotice(`${label} could not be disconnected. Try again.`);
    } finally {
      if (isAlive()) setDisconnecting(false);
    }
  };

  const cancelDisconnect = () => {
    restoreFocus.current = disconnectId;
    setConfirmingDisconnect(false);
  };

  const openAuthorization = (start: DeviceStart) => {
    const url = start.verification_uri_complete ?? start.verification_uri;
    void openSystemBrowser(url).then((opened) => {
      if (!opened) setNotice('This link cannot be opened in the system browser.');
    });
  };

  if (connected === null) {
    return (
      <p className="muted" role="status">
        Checking {label} sign-in…
      </p>
    );
  }

  const busy = view.kind === 'settling' || view.kind === 'starting';

  return (
    <div className="desktop-provider-sign-in" id={`desktop-provider-sign-in-${provider}`}>
      {notice && (
        <p className="field-error" role="alert">
          {notice}
        </p>
      )}
      {view.kind === 'waiting' && (
        <DeviceCodeAuthPanel
          id={`desktop-${provider}-device-panel`}
          title={`${label} authorization`}
          providerName={label}
          deviceCode={view.start.user_code}
          verificationUri={view.start.verification_uri}
          openLabel={`Open ${label} authorization`}
          onCopySuccess={() => setNotice(null)}
          onCopyError={() => setNotice('Copy failed. Copy the code manually.')}
          onOpenAuthorization={() => openAuthorization(view.start)}
          onCancel={cancel}
        />
      )}
      {(view.kind === 'starting' || view.kind === 'settling') && (
        <p className="muted" role="status">
          {view.kind === 'starting' ? `Preparing ${label} sign-in…` : view.message}
        </p>
      )}
      {view.kind === 'failed' && (
        <p className="field-error" role="alert">
          {view.message}
        </p>
      )}
      {(view.kind === 'idle' || view.kind === 'failed') && (
        <div>
          <p className="muted">
            {connected ? `${label} is connected.` : `${label} is not connected.`}
          </p>
          <div className="desktop-provider-sign-in-actions">
            <button
              id={authorizeId}
              type="button"
              className={connected ? 'btn btn-sm btn-secondary' : 'btn btn-sm'}
              disabled={busy}
              onClick={() => void start()}
            >
              {view.kind === 'failed' ? 'Try again' : connected ? 'Reauthorize' : 'Authorize'}
            </button>
            {connected && !hideDisconnect && !confirmingDisconnect && (
              <button
                id={disconnectId}
                type="button"
                className="btn btn-sm btn-secondary"
                disabled={busy || disconnecting}
                onClick={() => setConfirmingDisconnect(true)}
              >
                Disconnect
              </button>
            )}
            {connected && !hideDisconnect && confirmingDisconnect && (
              <>
                <span id={disconnectPromptId}>Disconnect {label}?</span>
                <button
                  type="button"
                  className="btn btn-sm btn-danger"
                  aria-describedby={disconnectPromptId}
                  onClick={() => void disconnect()}
                >
                  Confirm disconnect
                </button>
                <button
                  id={disconnectCancelId}
                  type="button"
                  className="btn btn-sm btn-secondary"
                  onClick={cancelDisconnect}
                >
                  Cancel
                </button>
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

type ClaudeView =
  | { kind: 'loading' }
  | { kind: 'ready' }
  | { kind: 'starting' }
  | { kind: 'paste'; requestId: string; url: string }
  | { kind: 'settling'; message: string }
  | { kind: 'failed'; message: string };

function isAbsoluteExecutablePath(value: string): boolean {
  const trimmed = value.trim();
  return trimmed.length > 0 && trimmed.length <= 4096 && /^(\/|[A-Za-z]:[\\/])/.test(trimmed);
}

function ClaudeCodeSignIn({
  hideDisconnect,
  onConnected,
  onReadinessChange,
  onDisconnected,
  onAuthPromptChange,
}: {
  hideDisconnect: boolean;
  onConnected?: () => void;
  onReadinessChange?: (readiness: DesktopSignInReadiness) => void;
  onDisconnected?: () => void;
  onAuthPromptChange?: (open: boolean) => void;
}) {
  const label = PROVIDER_LABELS.claude_code;
  const { report, isAlive } = useReadinessReporter('claude_code', onReadinessChange);
  const reportStatus = useCallback(
    (next: ClaudeStatus) => report(next.connected && next.installed),
    [report],
  );
  const [status, setStatus] = useState<ClaudeStatus | null>(null);
  const [view, setView] = useState<ClaudeView>({ kind: 'loading' });
  const [notice, setNotice] = useState<string | null>(null);
  const [editingExecutable, setEditingExecutable] = useState(false);
  const [confirmingDisconnect, setConfirmingDisconnect] = useState(false);
  const restoreFocus = useRestoreFocus();
  const disconnectId = 'desktop-claude_code-disconnect';
  const disconnectCancelId = `${disconnectId}-cancel`;
  const authorizeId = 'desktop-claude_code-authorize';
  const disconnectPromptId = `${disconnectId}-prompt`;

  useEffect(() => {
    if (confirmingDisconnect) document.getElementById(disconnectCancelId)?.focus();
  }, [confirmingDisconnect, disconnectCancelId]);
  const [executablePath, setExecutablePath] = useState('');
  const [executableConfirmed, setExecutableConfirmed] = useState(false);
  const [savingExecutable, setSavingExecutable] = useState(false);
  const [code, setCode] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [disconnecting, setDisconnecting] = useState(false);
  const attemptRef = useRef<AttemptState>(newAttemptState());
  const onConnectedRef = useRef(onConnected);
  const onDisconnectedRef = useRef(onDisconnected);

  useEffect(() => {
    onConnectedRef.current = onConnected;
    onDisconnectedRef.current = onDisconnected;
  });

  useAuthPromptReporter(view.kind === 'paste', onAuthPromptChange);

  useEffect(() => {
    let current = true;
    requestJson<ClaudeStatus>(`${CLAUDE_BASE}/status`)
      .then((next) => {
        if (!current) return;
        setStatus(next);
        setView({ kind: 'ready' });
        reportStatus(next);
      })
      .catch(() => {
        if (!current) return;
        const unknown: ClaudeStatus = { connected: false, installed: false, error: null };
        setStatus(unknown);
        setView({ kind: 'failed', message: 'Claude Code status could not be checked.' });
        reportStatus(unknown);
      });
    return () => {
      current = false;
    };
  }, [reportStatus]);

  const endAttempt = useCallback(() => {
    const state = attemptRef.current;
    state.generation += 1;
    clearAttemptTimers(state);
    const requestId = state.requestId;
    state.requestId = null;
    setSubmitting(false);
    setCode('');
    if (requestId !== null) void sendCancel(CLAUDE_BASE, requestId);
  }, []);

  // Unmount ends any open browser sign-in.
  useEffect(() => endAttempt, [endAttempt]);

  const isCurrent = (generation: number) => attemptRef.current.generation === generation;

  const expire = (generation: number) => {
    if (!isCurrent(generation)) return;
    endAttempt();
    setView({
      kind: 'failed',
      message: 'Claude Code authorization session expired. Start authorization again.',
    });
  };

  const saveExecutable = async () => {
    const path = executablePath.trim();
    if (!isAbsoluteExecutablePath(path) || !executableConfirmed) return;
    endAttempt();
    setSavingExecutable(true);
    setNotice(null);
    try {
      const next = await requestJson<ClaudeStatus>(
        `${CLAUDE_BASE}/executable`,
        jsonRequest('PUT', { path }),
      );
      setStatus(next);
      setEditingExecutable(false);
      setExecutablePath('');
      setExecutableConfirmed(false);
      setView({ kind: 'ready' });
      reportStatus(next);
    } catch (error) {
      setNotice(messageFrom(error, 'Claude Code executable could not be saved.'));
    } finally {
      setSavingExecutable(false);
    }
  };

  const readStatus = async (): Promise<ClaudeStatus | null> => {
    try {
      return await requestJson<ClaudeStatus>(`${CLAUDE_BASE}/status`);
    } catch {
      return null;
    }
  };

  // Manual cancel: the attempt is detached at once, and the server decides the outcome.
  // A sign-in that completed first (`connected`) wins over the cancel.
  const cancelSignIn = async () => {
    const state = attemptRef.current;
    const requestId = state.requestId;
    state.generation += 1;
    const settledGeneration = state.generation;
    clearAttemptTimers(state);
    state.requestId = null;
    setSubmitting(false);
    setCode('');
    setNotice(null);
    if (requestId === null) {
      setView({ kind: 'ready' });
      return;
    }
    setView({ kind: 'settling', message: `Cancelling ${label} sign-in…` });
    const reply = await confirmCancel(CLAUDE_BASE, requestId);
    if (!isAlive() || !isCurrent(settledGeneration)) return;
    if (reply?.status === 'connected') {
      const next = await readStatus();
      if (!isAlive() || !isCurrent(settledGeneration)) return;
      if (next === null) {
        setView({ kind: 'ready' });
        setNotice(`${label} is connected, but its status could not be refreshed. Reload Settings.`);
        return;
      }
      setStatus(next);
      setView({ kind: 'ready' });
      reportStatus(next);
      onConnectedRef.current?.();
      return;
    }
    setView({ kind: 'ready' });
    setNotice(
      reply
        ? reply.message || 'Claude Code authorization cancelled.'
        : 'Could not confirm cancellation. Checking sign-in status.',
    );
    const next = await readStatus();
    if (!isAlive() || !isCurrent(settledGeneration) || next === null) return;
    setStatus(next);
    reportStatus(next);
  };

  // Only offered with no open attempt. The server copy is removed before the UI reports it;
  // on failure the previous state stays.
  const disconnect = async () => {
    if (disconnecting) return;
    endAttempt();
    setDisconnecting(true);
    setNotice(null);
    try {
      await deleteSavedSignIn(`/desktop/provider/claude_code`);
      if (!isAlive()) return;
      setStatus((current) => (current ? { ...current, connected: false } : current));
      setView({ kind: 'ready' });
      setConfirmingDisconnect(false);
      restoreFocus.current = authorizeId;
      report(false);
      onDisconnectedRef.current?.();
    } catch (error) {
      if (error instanceof PartialDisconnectError) {
        // The removal is committed, so the parent reconciles even after unmount.
        onDisconnectedRef.current?.();
        if (!isAlive()) return;
        setStatus((current) => (current ? { ...current, connected: false } : current));
        setView({ kind: 'ready' });
        setConfirmingDisconnect(false);
        restoreFocus.current = authorizeId;
        report(false);
        setNotice(error.message);
        return;
      }
      if (!isAlive()) return;
      setConfirmingDisconnect(false);
      restoreFocus.current = disconnectId;
      setNotice(`${label} could not be disconnected. Try again.`);
    } finally {
      if (isAlive()) setDisconnecting(false);
    }
  };

  const cancelDisconnect = () => {
    restoreFocus.current = disconnectId;
    setConfirmingDisconnect(false);
  };

  const start = async () => {
    endAttempt();
    const generation = attemptRef.current.generation;
    setNotice(null);
    setConfirmingDisconnect(false);
    setView({ kind: 'starting' });
    try {
      const started = await requestJson<ClaudeStart>(`${CLAUDE_BASE}/start`, { method: 'POST' });
      if (!isCurrent(generation)) {
        void sendCancel(CLAUDE_BASE, started.request_id);
        return;
      }
      if (!isHttpsUrl(started.authorization_url)) {
        void sendCancel(CLAUDE_BASE, started.request_id);
        throw new SignInRequestError(`${label} returned an unexpected authorization address.`);
      }
      const state = attemptRef.current;
      state.requestId = started.request_id;
      state.expiryTimer = window.setTimeout(() => expire(generation), started.expires_in * 1000);
      setView({ kind: 'paste', requestId: started.request_id, url: started.authorization_url });
      const opened = await openSystemBrowser(started.authorization_url);
      if (!opened && isCurrent(generation)) {
        setNotice('The authorization page did not open. Use Reopen to try again.');
      }
    } catch (error) {
      if (!isCurrent(generation)) return;
      setView({
        kind: 'failed',
        message: messageFrom(error, `${label} sign-in could not start. Try again.`),
      });
    }
  };

  const submitCode = async (value: string) => {
    const attempt = attemptRef.current;
    const requestId = attempt.requestId;
    const trimmed = value.trim();
    if (requestId === null || trimmed === '') return;
    const generation = attempt.generation;
    let activeGeneration = generation;
    setSubmitting(true);
    setNotice(null);
    try {
      const result = await requestJson<ClaudeResult>(
        `${CLAUDE_BASE}/complete`,
        jsonRequest('POST', { request_id: requestId, code: trimmed }),
      );
      if (!isCurrent(generation)) return;
      if (result.status === 'pending') {
        setSubmitting(false);
        setNotice(result.message || 'Claude Code did not accept this code. Try again.');
        return;
      }
      attempt.requestId = null;
      endAttempt();
      activeGeneration = attemptRef.current.generation;
      if (result.status !== 'connected') {
        setView({
          kind: 'failed',
          message: result.message || `${label} sign-in failed. Start again.`,
        });
        return;
      }
      setView({ kind: 'settling', message: `Checking ${label} sign-in…` });
      const next = await requestJson<ClaudeStatus>(`${CLAUDE_BASE}/status`);
      if (!isAlive() || !isCurrent(activeGeneration)) return;
      setStatus(next);
      setView({ kind: 'ready' });
      reportStatus(next);
      onConnectedRef.current?.();
    } catch (error) {
      if (!isAlive() || !isCurrent(activeGeneration)) return;
      endAttempt();
      setView({
        kind: 'failed',
        message: messageFrom(error, `${label} sign-in failed. Start again.`),
      });
    } finally {
      if (isAlive() && isCurrent(activeGeneration)) setSubmitting(false);
    }
  };

  if (status === null || view.kind === 'loading') {
    return (
      <p className="muted" role="status">
        Checking {label} sign-in…
      </p>
    );
  }

  const showExecutableForm = !status.installed || editingExecutable;
  const executableReady = isAbsoluteExecutablePath(executablePath) && executableConfirmed;

  return (
    <div className="desktop-provider-sign-in" id="desktop-provider-sign-in-claude_code">
      {notice && (
        <p className="field-error" role="alert">
          {notice}
        </p>
      )}
      {showExecutableForm && (
        <section
          id="desktop-claude-executable-panel"
          className="settings-auth-wizard"
          aria-labelledby="claude-executable-title"
        >
          <h4 id="claude-executable-title" className="desktop-claude-executable-title">
            Claude Code executable
          </h4>
          {status.error && <p className="field-error">{status.error}</p>}
          <p className="muted">
            Enter the full path to the Claude Code executable. Ragtime checks the file and never
            runs an executable you have not confirmed.
          </p>
          <label className="desktop-claude-executable-path">
            Executable path
            <input
              className="desktop-claude-executable-input"
              type="text"
              value={executablePath}
              onChange={(event) => setExecutablePath(event.target.value)}
              placeholder="/usr/local/bin/claude"
              disabled={savingExecutable}
            />
          </label>
          <label className="desktop-claude-executable-confirm">
            <input
              type="checkbox"
              checked={executableConfirmed}
              onChange={(event) => setExecutableConfirmed(event.target.checked)}
              disabled={savingExecutable}
            />
            I confirm this is the Claude Code executable Ragtime may run on this computer.
          </label>
          <div className="desktop-claude-executable-actions">
            <button
              type="button"
              className={
                status.connected && status.installed ? 'btn btn-sm btn-secondary' : 'btn btn-sm'
              }
              onClick={() => void saveExecutable()}
              disabled={!executableReady || savingExecutable}
            >
              {savingExecutable ? 'Saving…' : 'Save executable'}
            </button>
            {status.installed && (
              <button
                type="button"
                className="btn btn-sm btn-secondary"
                onClick={() => {
                  setEditingExecutable(false);
                  setExecutablePath('');
                  setExecutableConfirmed(false);
                }}
              >
                Keep current executable
              </button>
            )}
          </div>
        </section>
      )}
      {!showExecutableForm && (
        <div>
          <p className="muted">
            {status.connected ? `${label} is connected.` : `${label} is not connected.`}
            {status.command ? ` Using ${status.command}.` : ''}
          </p>
          {view.kind === 'failed' && (
            <p className="field-error" role="alert">
              {view.message}
            </p>
          )}
          {view.kind === 'starting' && (
            <p className="muted" role="status">
              Preparing {label} sign-in…
            </p>
          )}
          {view.kind === 'settling' && (
            <p className="muted" role="status">
              {view.message}
            </p>
          )}
          {view.kind === 'paste' && (
            <AuthorizationCodePanel
              id="desktop-claude-code-auth-panel"
              title={`${label} authorization`}
              description="Complete sign-in in the browser tab. Claude then shows an authorization code; paste it here."
              reopenLabel="Reopen Claude authorization"
              code={code}
              placeholder="Paste authorization code"
              busy={submitting}
              onReopen={() => {
                void openSystemBrowser(view.url).then((opened) => {
                  if (!opened) setNotice('This link cannot be opened in the system browser.');
                });
              }}
              onCodeChange={setCode}
              onSubmit={(value) => void submitCode(value)}
              onCancel={() => void cancelSignIn()}
            />
          )}
          {(view.kind === 'ready' || view.kind === 'failed') && (
            <div className="desktop-provider-sign-in-actions">
              <button
                id={authorizeId}
                type="button"
                className={status.connected ? 'btn btn-sm btn-secondary' : 'btn btn-sm'}
                onClick={() => void start()}
              >
                {view.kind === 'failed'
                  ? 'Try again'
                  : status.connected
                    ? 'Reauthorize'
                    : 'Authorize'}
              </button>
              <button
                type="button"
                className="btn btn-sm btn-secondary"
                onClick={() => setEditingExecutable(true)}
              >
                Change executable
              </button>
              {status.connected && !hideDisconnect && !confirmingDisconnect && (
                <button
                  id={disconnectId}
                  type="button"
                  className="btn btn-sm btn-secondary"
                  disabled={disconnecting}
                  onClick={() => setConfirmingDisconnect(true)}
                >
                  Disconnect
                </button>
              )}
              {status.connected && !hideDisconnect && confirmingDisconnect && (
                <>
                  <span id={disconnectPromptId}>Disconnect {label}?</span>
                  <button
                    type="button"
                    className="btn btn-sm btn-danger"
                    aria-describedby={disconnectPromptId}
                    onClick={() => void disconnect()}
                  >
                    Confirm disconnect
                  </button>
                  <button
                    id={disconnectCancelId}
                    type="button"
                    className="btn btn-sm btn-secondary"
                    onClick={cancelDisconnect}
                  >
                    Cancel
                  </button>
                </>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
