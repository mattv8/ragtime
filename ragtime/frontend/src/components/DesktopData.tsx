import {
  invokeDesktop as invoke,
  isPickerUnavailable,
  PICKER_UNAVAILABLE_MESSAGE,
} from '@/api/desktopTransport';
import { useState } from 'react';
import '@/styles/desktop-data.css';

type Operation = 'backup' | 'restore' | 'export' | 'import';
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

interface DesktopDataProps {
  /** Locks transfers while another desktop task, such as an update, holds the app. */
  disabled?: boolean;
  /** Reports true from the start of a transfer until it completes, and stays true after restore. */
  onBusyChange?: (busy: boolean) => void;
}

export function DesktopData({ disabled = false, onBusyChange }: DesktopDataProps = {}) {
  const [password, setPassword] = useState('');
  const [busy, setBusy] = useState(false);
  const [restored, setRestored] = useState(false);
  const [transferNotice, setTransferNotice] = useState<Notice>();
  const locked = busy || restored || disabled;
  const passwordReady = Array.from(password).length >= minimumLength;

  async function transfer(operation: Operation) {
    const encrypted = operation === 'backup' || operation === 'restore';
    if (locked || (encrypted && !passwordReady)) return;
    setBusy(true);
    onBusyChange?.(true);
    // A restore keeps the lock until the app restarts, so the finally block must not release it.
    let stayBusy = false;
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
        stayBusy = true;
        setRestored(true);
        window.dispatchEvent(new Event('ragtime-desktop-restored'));
      } else if (operation === 'import') {
        window.dispatchEvent(new Event('ragtime-desktop-chats-imported'));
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
      if (!stayBusy) onBusyChange?.(false);
    }
  }

  return (
    <div id="desktop-data">
      <section id="desktop-backups" aria-labelledby="desktop-backups-title">
        <h2 id="desktop-backups-title">Encrypted backup</h2>
        <p>
          A backup holds your provider settings, encrypted keys, saved connections, local chats,
          branches and available attachments. Keep the password safe. You’ll need it to restore the
          backup.
        </p>
        <p>
          Backups and chat exports skip PDM vault chats, pending tasks, paired server sign-ins,
          access grants and folder indexes. Pair servers, reconnect tools and add folders again
          after restoring.
        </p>
        <p>
          The encrypted archive also holds a database dump of the local owner and settings for
          manual recovery. Restore reads the portable records only.
        </p>
        <p>Restore only into a new, empty local profile. Restart Ragtime before using it again.</p>
        <label htmlFor="desktop-backup-password">Backup password</label>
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
        <p id="desktop-password-hint">Use at least {minimumLength} characters.</p>
        <div id="desktop-backup-actions" role="group" aria-label="Backup actions">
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
            className="btn btn-sm btn-secondary"
            disabled={locked || !passwordReady}
            onClick={() => void transfer('restore')}
          >
            Restore backup
          </button>
        </div>
      </section>
      <section id="desktop-chat-transfer" aria-labelledby="desktop-chat-transfer-title">
        <h2 id="desktop-chat-transfer-title">Chat files</h2>
        <p>
          Import or export chats as readable, versioned JSON. These data-only files include branches
          and attachments, but exclude PDM vault chats, paired server sign-ins, saved secrets, tasks
          and live access grants. Anyone with the file can read the conversations.
        </p>
        <div id="desktop-chat-actions" role="group" aria-label="Chat file actions">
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
    </div>
  );
}
