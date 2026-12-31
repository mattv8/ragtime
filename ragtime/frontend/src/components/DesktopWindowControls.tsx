import { invoke } from '@tauri-apps/api/core';
import { getCurrentWindow } from '@tauri-apps/api/window';

export function DesktopWindowControls() {
  return (
    <div id="desktop-window-controls">
      <button
        type="button"
        aria-label="Minimize"
        onClick={() =>
          void getCurrentWindow()
            .minimize()
            .catch(() => {})
        }
      >
        <svg viewBox="0 0 10 10" stroke="currentColor" fill="none" aria-hidden="true">
          <path d="M1 5.5h8" />
        </svg>
      </button>
      <button
        type="button"
        aria-label="Maximize or restore"
        onClick={() =>
          void getCurrentWindow()
            .toggleMaximize()
            .catch(() => {})
        }
      >
        <svg viewBox="0 0 10 10" stroke="currentColor" fill="none" aria-hidden="true">
          <rect x="1.5" y="1.5" width="7" height="7" />
        </svg>
      </button>
      <button
        type="button"
        aria-label="Close"
        onClick={() => void invoke('desktop_close').catch(() => {})}
      >
        <svg viewBox="0 0 10 10" stroke="currentColor" fill="none" aria-hidden="true">
          <path d="M1.5 1.5l7 7m0-7l-7 7" />
        </svg>
      </button>
    </div>
  );
}
