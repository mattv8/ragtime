import {
  invokeDesktop as invoke,
  isPickerUnavailable,
  PICKER_UNAVAILABLE_MESSAGE,
} from '@/api/desktopTransport';
import { useState } from 'react';
import '@/styles/desktop-data.css';

// Matches UNAVAILABLE in desktop/src-tauri/src/updates.rs.
const NO_UPDATE_PUBLISHER = 'This build has no trusted update publisher';

type Operation = 'backup' | 'restore' | 'export' | 'import';
type Update = { version: string; size: number };
type Notice = { message: string; error?: boolean };
const minimumLength = 12;

function Feedback({ notice }: { notice?: Notice }) {
  return (
    <>
      <div role="status">{!notice?.error && notice?.message}</div>
      {notice?.error && <p role="alert">{notice.message}</p>}
    </>
  );
}

export function DesktopData() {
  const [password, setPassword] = useState('');
  const [busy, setBusy] = useState(false);
  const [restored, setRestored] = useState(false);
  const [transferNotice, setTransferNotice] = useState<Notice>();
  const [updateNotice, setUpdateNotice] = useState<Notice>();
  const [update, setUpdate] = useState<Update | null>(null);
  const locked = busy || restored;
  const passwordReady = Array.from(password).length >= minimumLength;

  async function transfer(operation: Operation) {
    const encrypted = operation === 'backup' || operation === 'restore';
    if (locked || (encrypted && !passwordReady)) return;
    setBusy(true);
    setPassword('');
    setTransferNotice({ message: 'Choose a file in the system dialog to continue…' });
    try {
      const result = await invoke<{ ok: boolean; imported: number | null } | null>(
        'desktop_data_transfer',
        { operation, password: encrypted ? password : '' },
      );
      if (result === null) {
        setTransferNotice({ message: 'Transfer cancelled.' });
        return;
      }
      if (!result.ok) throw new Error('Transfer failed');
      const messages = {
        backup: 'Encrypted backup saved.',
        restore: `Backup restored (${result.imported ?? 0} chats). Restart Ragtime before doing anything else.`,
        export: 'Chats exported.',
        import:
          result.imported === null
            ? 'Chats imported.'
            : `Imported ${result.imported} ${result.imported === 1 ? 'chat' : 'chats'}.`,
      };
      setTransferNotice({ message: messages[operation] });
      if (operation === 'restore') {
        setRestored(true);
        window.dispatchEvent(new Event('ragtime-desktop-restored'));
      }
    } catch (error) {
      setTransferNotice({
        error: true,
        message: isPickerUnavailable(error)
          ? PICKER_UNAVAILABLE_MESSAGE
          : operation === 'restore'
            ? 'Restore failed. Check the backup password and make sure this local profile is empty.'
            : `The ${operation} failed. Check the file and try again.`,
      });
    } finally {
      setBusy(false);
    }
  }

  async function checkUpdate() {
    if (locked) return;
    setBusy(true);
    setUpdate(null);
    setUpdateNotice({ message: 'Checking for updates…' });
    try {
      const available = await invoke<Update | null>('desktop_check_update');
      setUpdate(available);
      setUpdateNotice({
        message: available
          ? `Version ${available.version} · ${available.size.toLocaleString('en-US')} bytes`
          : 'No update available.',
      });
    } catch (error) {
      setUpdateNotice(
        error === NO_UPDATE_PUBLISHER
          ? {
              message:
                'Updates are unavailable in this build. To get a new version, download Ragtime again from where you got it.',
            }
          : { error: true, message: 'Could not check for updates. Try again later.' },
      );
    } finally {
      setBusy(false);
    }
  }

  async function installUpdate() {
    if (locked || !update) return;
    setBusy(true);
    setPassword('');
    setUpdateNotice({ message: 'Backing up your data before restarting…' });
    try {
      await invoke('desktop_install_update');
      setUpdateNotice({ message: 'Restarting Ragtime…' });
    } catch {
      setUpdate(null);
      setUpdateNotice({
        error: true,
        message: 'Could not install the update. Check for updates again.',
      });
      setBusy(false);
    }
  }

  return (
    <div id="desktop-data">
      <section id="desktop-backups" aria-labelledby="desktop-backups-title">
        <h2 id="desktop-backups-title">Encrypted backup</h2>
        <p>
          Restore your provider settings, encrypted keys, saved connections, local chats, branches
          and available attachments. Keep the password safe. You’ll need it to restore the backup.
        </p>
        <p>
          Backups and chat exports skip company and vault chats, pending tasks, access grants and
          folder indexes. Reconnect tools and add folders again after restoring.
        </p>
        <p>
          The encrypted archive also holds a database dump of the local owner and settings for
          manual recovery. Restore reads the portable records only.
        </p>
        <p>Restore only into a new, empty local profile. Restart Ragtime before using it again.</p>
        <label htmlFor="desktop-backup-password">Backup password</label>
        <div id="desktop-backup-actions">
          <input
            id="desktop-backup-password"
            type="password"
            autoComplete="off"
            minLength={minimumLength}
            aria-describedby="desktop-password-hint"
            value={password}
            disabled={locked}
            onChange={(event) => setPassword(event.target.value)}
          />
          <button
            type="button"
            className="btn btn-sm"
            disabled={locked || !passwordReady}
            onClick={() => void transfer('backup')}
          >
            Export backup
          </button>
          <button
            type="button"
            className="btn btn-sm"
            disabled={locked || !passwordReady}
            onClick={() => void transfer('restore')}
          >
            Restore backup
          </button>
        </div>
        <p id="desktop-password-hint">Use at least {minimumLength} characters.</p>
      </section>
      <section id="desktop-chat-transfer" aria-labelledby="desktop-chat-transfer-title">
        <h2 id="desktop-chat-transfer-title">Chat files</h2>
        <p>
          Import or export chats as readable, versioned JSON. These data-only files include branches
          and attachments, but exclude company and vault chats, saved secrets, tasks and live access
          grants. Anyone with the file can read the conversations.
        </p>
        <div id="desktop-chat-actions">
          <button
            type="button"
            className="btn btn-sm"
            disabled={locked}
            onClick={() => void transfer('export')}
          >
            Export chats
          </button>
          <button
            type="button"
            className="btn btn-sm"
            disabled={locked}
            onClick={() => void transfer('import')}
          >
            Import chats
          </button>
        </div>
      </section>
      <Feedback notice={transferNotice} />
      <section id="desktop-updates" aria-labelledby="desktop-updates-title">
        <h2 id="desktop-updates-title">App updates</h2>
        <button
          type="button"
          className="btn btn-sm"
          disabled={locked}
          onClick={() => void checkUpdate()}
        >
          Check for updates
        </button>
        <Feedback notice={updateNotice} />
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
    </div>
  );
}
