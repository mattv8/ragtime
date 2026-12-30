import { invoke } from '@tauri-apps/api/core';
import { invokeDesktop } from '@/api/desktopTransport';
import { useLayoutEffect, useRef, useState } from 'react';
import type { Lifecycle } from '../DesktopApp';
import '../styles/desktop-support.css';

interface DesktopSupportProps {
  version: string;
  platform: string;
  step: string;
  failed?: boolean;
  failedLaunchId?: string;
  onSwitchStatus?: (status: Lifecycle | null) => void;
  previous?: string | null;
  recovered?: boolean;
  recoveries?: string[];
}

const systems = new Map([
  ['darwin', 'macOS'],
  ['macos', 'macOS'],
  ['win32', 'Windows'],
  ['windows', 'Windows'],
  ['linux', 'Linux'],
]);
const steps = new Set([
  'integrity',
  'key',
  'upgrade',
  'first',
  'ordinary',
  'service',
  'starting',
  'storage',
  'server',
  'opening',
  'ready',
  'reconnecting',
  'error',
  'closing',
  'upgrade_rolled_back',
  'preparing storage',
  'starting ragtime',
  'opening chat',
]);

function selectDetails(field: HTMLTextAreaElement | null) {
  field?.focus();
  field?.select();
}

export function DesktopSupport({
  version,
  platform,
  step,
  failed,
  failedLaunchId,
  onSwitchStatus,
  previous,
  recovered,
  recoveries = [],
}: DesktopSupportProps) {
  const [busy, setBusy] = useState(false);
  const mounted = useRef(false);
  useLayoutEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);
  const [error, setError] = useState('');
  const [copy, setCopy] = useState<'idle' | 'copied' | 'manual'>('idle');
  const build = /^\d+\.\d+\.\d+$/.test(version) ? version : 'unknown';
  const os = systems.get(platform.toLowerCase()) ?? 'unknown';
  const stage = steps.has(step.toLowerCase()) ? step : 'unknown';
  const details = `Ragtime Desktop: ${build}\nOS: ${os}\nStep: ${stage}`;
  const modifier = os === 'macOS' ? 'Cmd' : 'Ctrl';
  const trayOffered = os === 'macOS' || os === 'Windows';

  async function copyDetails() {
    try {
      await navigator.clipboard.writeText(details);
      setCopy('copied');
    } catch {
      setCopy('manual');
    }
  }

  async function run(command: string, args: Record<string, string>, failure: string) {
    setBusy(true);
    setError('');
    setCopy('idle');
    try {
      const restarting =
        !failed && command === 'desktop_switch_profile'
          ? await invokeDesktop<boolean>(command, args)
          : await invoke<boolean | void>(
              command,
              command === 'desktop_switch_profile' && failedLaunchId
                ? { ...args, launchId: failedLaunchId }
                : args,
            );
      if (command === 'desktop_open_folder' || !restarting) setBusy(false);
    } catch {
      if (command === 'desktop_switch_profile' && onSwitchStatus && mounted.current) {
        const next = await invoke<Lifecycle>('desktop_status').catch(() => null);
        if (!mounted.current) return;
        if (
          !failedLaunchId ||
          next?.state !== 'ready' ||
          next.activity?.launch_id !== failedLaunchId ||
          next.activity.restart
        ) {
          onSwitchStatus(next);
          setBusy(false);
          return;
        }
      }
      setError(failure);
      setBusy(false);
    }
  }

  return (
    <section id="desktop-support" aria-label={failed ? 'Startup support' : 'About Ragtime Desktop'}>
      {!failed && <h2>About Ragtime Desktop {build}</h2>}
      <div id="desktop-support-actions">
        <button
          type="button"
          className="btn btn-secondary btn-sm"
          disabled={busy}
          onClick={() =>
            run('desktop_open_folder', { kind: 'logs' }, 'Could not open the log folder.')
          }
        >
          Open log folder
        </button>
        {!failed && (
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            disabled={busy}
            onClick={() =>
              run('desktop_open_folder', { kind: 'data' }, 'Could not open the data folder.')
            }
          >
            Open data folder
          </button>
        )}
        <button type="button" className="btn btn-secondary btn-sm" onClick={copyDetails}>
          Copy details
        </button>
        {failed && previous && (
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            disabled={busy}
            onClick={() =>
              run(
                'desktop_install_previous',
                { version: previous },
                'Could not install the previous version.',
              )
            }
          >
            Use previous version {previous}
          </button>
        )}
      </div>
      {copy === 'copied' && <span role="status">Details copied.</span>}
      {copy === 'manual' && (
        <label>
          Copy these details manually:
          <textarea readOnly rows={3} value={details} ref={selectDetails} />
        </label>
      )}
      {(failed || recovered || recoveries.length > 0) && (
        <details id="desktop-profile-recovery">
          <summary>Profile recovery</summary>
          {recovered ? (
            <>
              <p>Unlock your system key store before returning to the original profile.</p>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={busy}
                onClick={() =>
                  run(
                    'desktop_switch_profile',
                    { action: 'original' },
                    'Could not switch to the original profile.',
                  )
                }
              >
                Use original profile
              </button>
            </>
          ) : failed ? (
            <>
              <p>
                First unlock your system key store and try again. A new profile keeps your original
                data and keys separate. It starts empty.
              </p>
              <p>To restore a backup in the new profile, choose Settings &gt; Restore backup.</p>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                disabled={busy}
                onClick={() =>
                  run(
                    'desktop_switch_profile',
                    { action: 'empty' },
                    'Could not create an empty profile.',
                  )
                }
              >
                Create empty profile
              </button>
            </>
          ) : null}
          {recoveries.map((id) => (
            <button
              type="button"
              key={id}
              data-recovery-id={id}
              className="btn btn-secondary btn-sm"
              disabled={busy}
              onClick={() =>
                run(
                  'desktop_switch_profile',
                  { action: `resume:${id}` },
                  'Could not reopen this recovery profile.',
                )
              }
            >
              Open recovery profile {id.slice(0, 8)}
            </button>
          ))}
        </details>
      )}
      {busy && <span role="status">Working…</span>}
      {error && <span role="alert">{error}</span>}
      {!failed && (
        <details id="desktop-keyboard-help">
          <summary>{trayOffered ? 'Keyboard shortcuts and tray' : 'Keyboard shortcuts'}</summary>
          <ul id="desktop-shortcut-list">
            <li>
              {modifier}+N starts a chat. {modifier}+, opens Settings. {modifier}+W closes the
              window.
            </li>
            <li>Hold {modifier} and press + or − to zoom, or 0 to reset.</li>
            <li>By default, Enter adds a line and Ctrl+Enter sends the message.</li>
            {trayOffered && (
              <li>
                With the system tray enabled, closing the window keeps Ragtime running. Quit from
                the tray to stop it.
              </li>
            )}
            {os === 'Linux' && <li>Closing the window quits Ragtime.</li>}
          </ul>
        </details>
      )}
    </section>
  );
}
