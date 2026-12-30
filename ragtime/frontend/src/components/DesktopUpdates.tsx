import { invokeDesktop as invoke } from '@/api/desktopTransport';
import { formatBytes } from '@/utils';
import { useEffect, useState } from 'react';
import '@/styles/desktop-updates.css';

// Matches UNAVAILABLE in desktop/src-tauri/src/updates.rs.
const NO_UPDATE_PUBLISHER = 'This build has no trusted update publisher';
const BUSY_MESSAGE = 'Updates can be checked when the current task finishes. Check again then.';

type Update = { version: string; size: number };
type Notice = { message: string; error?: boolean };

export interface DesktopUpdatesProps {
  /** 0 until a native request arrives; each increment asks for one check. */
  checkRequest: number;
  /** Receives the available version, or null when no update is offered. */
  onAvailable: (version: string | null) => void;
  /** Locks checks and installs while another task, such as a backup or restore, holds the app. */
  disabled?: boolean;
  /** Reports true from the start of a check or install until it completes. A successful install stays true until restart. */
  onBusyChange?: (busy: boolean) => void;
}

function Feedback({ notice }: { notice?: Notice }) {
  return (
    <>
      <div role="status">{!notice?.error && notice?.message}</div>
      {notice?.error && <p role="alert">{notice.message}</p>}
    </>
  );
}

/**
 * Keeps its own check and install state. Mount it where it stays alive so a
 * status survives closing the popover that shows it.
 */
export function DesktopUpdates({
  checkRequest,
  onAvailable,
  disabled = false,
  onBusyChange,
}: DesktopUpdatesProps) {
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<Notice>();
  const [update, setUpdate] = useState<Update | null>(null);
  const locked = busy || disabled;

  function offer(next: Update | null) {
    setUpdate(next);
    onAvailable(next?.version ?? null);
  }

  function setWorking(next: boolean) {
    setBusy(next);
    onBusyChange?.(next);
  }

  async function checkUpdate() {
    if (locked) return;
    setWorking(true);
    offer(null);
    setNotice({ message: 'Checking for updates…' });
    try {
      const available = await invoke<Update | null>('desktop_check_update');
      offer(available);
      setNotice({
        message: available
          ? `Ragtime ${available.version} is available (${formatBytes(available.size)}).`
          : 'No update available.',
      });
    } catch (error) {
      setNotice(
        error === NO_UPDATE_PUBLISHER
          ? {
              message:
                'Updates are unavailable in this build. To get a new version, download Ragtime again from where you got it.',
            }
          : { error: true, message: 'Could not check for updates. Try again later.' },
      );
    } finally {
      setWorking(false);
    }
  }

  useEffect(() => {
    if (checkRequest === 0) return;
    // A native request while locked is not queued; the notice asks for another check.
    if (locked) {
      setNotice({ message: BUSY_MESSAGE });
      return;
    }
    void checkUpdate();
    // Only a new native request starts a check; locking is read at that moment.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [checkRequest]);

  async function installUpdate() {
    if (locked || !update) return;
    setWorking(true);
    setNotice({ message: 'Backing up your data before restarting…' });
    try {
      await invoke('desktop_install_update');
      // Stays busy: the app restarts and must not accept other work meanwhile.
      setNotice({ message: 'Restarting Ragtime…' });
    } catch {
      offer(null);
      setNotice({
        error: true,
        message: 'Could not install the update. Check for updates again.',
      });
      setWorking(false);
    }
  }

  return (
    <section id="desktop-updates" aria-labelledby="desktop-updates-title">
      <h2 id="desktop-updates-title">App updates</h2>
      <button
        type="button"
        id="desktop-check-updates"
        className="btn btn-sm btn-secondary"
        style={{ justifySelf: 'start' }}
        disabled={locked}
        onClick={() => void checkUpdate()}
      >
        Check for updates
      </button>
      <Feedback notice={notice} />
      {update && (
        <div id="desktop-update-choice">
          <p>
            Finish any work first. Ragtime will back up your data before restarting to install the
            update.
          </p>
          <button
            type="button"
            className="btn btn-sm"
            disabled={locked}
            onClick={() => void installUpdate()}
          >
            Restart now
          </button>
        </div>
      )}
    </section>
  );
}
