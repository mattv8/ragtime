import { invoke } from '@tauri-apps/api/core';
import { useCallback, useEffect, useRef, useState } from 'react';
import './DesktopStartup.css';

/** Mirrors the native `{ at_login, hidden }` wire from desktop/src-tauri/src/startup.rs. */
export type DesktopStartupPreferences = { at_login: boolean; hidden: boolean };

/** Same key DesktopApp uses for the tray preference. */
const TRAY_KEY = 'desktop-tray';
const READ_FAILED = 'Startup settings are unavailable.';
const WRITE_FAILED = 'Startup setting could not be changed.';
const TRAY_FAILED = 'The system tray is unavailable.';
const HIDDEN_HELP_ID = 'desktop-startup-hidden-help';

export interface DesktopStartupState {
  /** Last native-confirmed preference; null until the first read succeeds. */
  preferences: DesktopStartupPreferences | null;
  available: { tray: boolean; hidden: boolean };
  /** Confirmed tray state. */
  tray: boolean;
  loading: boolean;
  busy: boolean;
  error: string;
  setLogin: (enabled: boolean) => Promise<void>;
  setHidden: (enabled: boolean) => Promise<void>;
  setTray: (enabled: boolean) => Promise<void>;
}

function messageOf(error: unknown, fallback: string): string {
  if (typeof error === 'string' && error) return error;
  if (error instanceof Error && error.message) return error.message;
  return fallback;
}

function storedTray(): boolean {
  return localStorage.getItem(TRAY_KEY) === 'true';
}

function storeTray(enabled: boolean) {
  localStorage.setItem(TRAY_KEY, String(enabled));
}

function readPreferences() {
  return invoke<DesktopStartupPreferences>('desktop_startup_status');
}

/**
 * Native startup and tray state. Tray and hidden startup exist on macOS and
 * Windows only; Linux keeps login registration and never touches the tray.
 */
export function useDesktopStartup(
  platform: string | undefined,
  launchId?: string,
): DesktopStartupState {
  const trayOffered = platform === 'macos' || platform === 'windows';
  const [preferences, setPreferences] = useState<DesktopStartupPreferences | null>(null);
  const [tray, setTrayState] = useState(false);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const pending = useRef(false);

  useEffect(() => {
    if (!platform) return;
    let active = true;
    setLoading(true);
    async function initialize() {
      try {
        const status = await readPreferences();
        if (!active) return;
        let confirmedTray = false;
        if (trayOffered && status.hidden) {
          storeTray(true);
          confirmedTray = true;
        } else if (trayOffered && storedTray()) {
          try {
            await invoke('desktop_tray', { enabled: true });
            if (!active) return;
            confirmedTray = true;
          } catch {
            if (!active) return;
            localStorage.removeItem(TRAY_KEY);
            setError(TRAY_FAILED);
            setPreferences(status);
            setTrayState(false);
            return;
          }
        }
        if (!active) return;
        setPreferences(status);
        setTrayState(confirmedTray);
        setError('');
      } catch {
        if (!active) return;
        setPreferences(null);
        setError(READ_FAILED);
      } finally {
        if (active) setLoading(false);
      }
    }
    void initialize();
    return () => {
      active = false;
    };
  }, [platform, trayOffered, launchId]);

  const run = useCallback(async (action: () => Promise<void>) => {
    if (pending.current) return;
    pending.current = true;
    setBusy(true);
    setError('');
    try {
      await action();
    } finally {
      pending.current = false;
      setBusy(false);
    }
  }, []);

  /** Keeps the confirmed value when the native write is rejected. */
  const save = useCallback(async (next: DesktopStartupPreferences) => {
    try {
      const confirmed = await invoke<DesktopStartupPreferences>('desktop_set_startup', {
        preferences: next,
      });
      setPreferences(confirmed);
      return true;
    } catch (cause) {
      setError(messageOf(cause, WRITE_FAILED));
      return false;
    }
  }, []);

  /** After a partial failure, adopt what the native side actually holds. */
  const reread = useCallback(async () => {
    try {
      setPreferences(await readPreferences());
    } catch {
      // Keep the last confirmed value when the status cannot be read.
    }
  }, []);

  const setLogin = useCallback(
    (enabled: boolean) =>
      run(async () => {
        if (!preferences) return;
        // Hidden startup requires login registration, so disabling login clears it.
        await save({ at_login: enabled, hidden: enabled ? preferences.hidden : false });
      }),
    [preferences, run, save],
  );

  const setHidden = useCallback(
    (enabled: boolean) =>
      run(async () => {
        if (!trayOffered || !preferences) return;
        if (enabled && !preferences.at_login) return;
        if (!(await save({ at_login: preferences.at_login, hidden: enabled }))) return;
        // Native hidden startup creates the tray before it reports success.
        if (enabled) {
          storeTray(true);
          setTrayState(true);
        }
      }),
    [preferences, run, save, trayOffered],
  );

  const setTray = useCallback(
    (enabled: boolean) =>
      run(async () => {
        if (!trayOffered || !preferences) return;
        const clearHidden = !enabled && preferences.hidden;
        if (clearHidden && !(await save({ at_login: preferences.at_login, hidden: false }))) {
          return;
        }
        try {
          await invoke('desktop_tray', { enabled });
        } catch (cause) {
          setError(messageOf(cause, TRAY_FAILED));
          if (clearHidden) await reread();
          return;
        }
        storeTray(enabled);
        setTrayState(enabled);
      }),
    [preferences, reread, run, save, trayOffered],
  );

  return {
    preferences,
    available: { tray: trayOffered, hidden: trayOffered },
    tray,
    loading,
    busy,
    error,
    setLogin,
    setHidden,
    setTray,
  };
}

export interface DesktopStartupProps {
  startup: DesktopStartupState;
}

export function DesktopStartup({ startup }: DesktopStartupProps) {
  const { preferences, available, tray, loading, busy, error, setLogin, setHidden, setTray } =
    startup;
  const locked = loading || busy || !preferences;
  const hiddenNeedsLogin = available.hidden && !locked && !preferences?.at_login;

  return (
    <fieldset id="desktop-startup" className="desktop-startup">
      <legend>Startup</legend>
      <label>
        <input
          type="checkbox"
          checked={preferences?.at_login ?? false}
          disabled={locked}
          onChange={(event) => void setLogin(event.target.checked)}
        />
        Start Ragtime at sign-in
      </label>
      {available.tray && (
        <label>
          <input
            type="checkbox"
            checked={tray}
            disabled={locked}
            onChange={(event) => void setTray(event.target.checked)}
          />
          Show tray icon
        </label>
      )}
      {available.hidden && (
        <label>
          <input
            type="checkbox"
            checked={preferences?.hidden ?? false}
            disabled={locked || !preferences?.at_login}
            aria-describedby={hiddenNeedsLogin ? HIDDEN_HELP_ID : undefined}
            onChange={(event) => void setHidden(event.target.checked)}
          />
          Start hidden in the tray
        </label>
      )}
      {hiddenNeedsLogin && (
        <p id={HIDDEN_HELP_ID} className="muted">
          Turn on Start Ragtime at sign-in to start hidden.
        </p>
      )}
      {!loading && !available.tray && (
        <p className="muted">
          Hidden startup needs a tray icon, which this platform does not offer.
        </p>
      )}
      {error && <p role="alert">{error}</p>}
    </fieldset>
  );
}
