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
        —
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
        □
      </button>
      <button
        type="button"
        aria-label="Close"
        onClick={() => void invoke('desktop_close').catch(() => {})}
      >
        ×
      </button>
    </div>
  );
}
