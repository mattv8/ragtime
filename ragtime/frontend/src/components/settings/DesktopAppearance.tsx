import type { ColorMode, ThemePackId } from '@/theme';
import { ThemePackPicker } from './ThemePackPicker';
import './desktop-appearance.css';

export const DESKTOP_ZOOM_MIN = 80;
export const DESKTOP_ZOOM_MAX = 200;
export const DESKTOP_ZOOM_STEP = 10;

const MODE_OPTIONS: ReadonlyArray<{ value: ColorMode; label: string }> = [
  { value: 'system', label: 'System' },
  { value: 'light', label: 'Light' },
  { value: 'dark', label: 'Dark' },
];

interface DesktopAppearanceProps {
  theme: ThemePackId;
  mode: ColorMode;
  zoom: number;
  onThemeChange: (theme: ThemePackId) => void;
  onModeChange: (mode: ColorMode) => void;
  onZoomChange: (zoom: number) => void;
  error?: string;
}

function clampZoom(percent: number): number {
  return Math.min(DESKTOP_ZOOM_MAX, Math.max(DESKTOP_ZOOM_MIN, percent));
}

export function DesktopAppearance(props: DesktopAppearanceProps): JSX.Element {
  const { theme, mode, zoom, onThemeChange, onModeChange, onZoomChange, error } = props;
  const canZoomOut = zoom > DESKTOP_ZOOM_MIN;
  const canZoomIn = zoom < DESKTOP_ZOOM_MAX;

  return (
    <section
      id="desktop-appearance"
      className="desktop-appearance"
      aria-labelledby="desktop-appearance-title"
    >
      {/* The accordion already shows this title; keep the heading for aria-labelledby only. */}
      <h3
        id="desktop-appearance-title"
        style={{
          position: 'absolute',
          width: 1,
          height: 1,
          padding: 0,
          margin: -1,
          overflow: 'hidden',
          clip: 'rect(0, 0, 0, 0)',
          whiteSpace: 'nowrap',
          border: 0,
        }}
      >
        Appearance
      </h3>

      <div className="form-group">
        <span className="desktop-appearance-label" id="desktop-appearance-theme-label">
          Theme
        </span>
        <div role="group" aria-labelledby="desktop-appearance-theme-label">
          <ThemePackPicker value={theme} onChange={onThemeChange} />
        </div>
      </div>

      <div
        className="form-group"
        id="desktop-appearance-mode"
        role="group"
        aria-labelledby="desktop-appearance-mode-label"
      >
        <span className="desktop-appearance-label" id="desktop-appearance-mode-label">
          Color mode
        </span>
        <div className="desktop-appearance-options">
          {MODE_OPTIONS.map((option) => (
            <button
              key={option.value}
              type="button"
              className="btn"
              aria-pressed={mode === option.value}
              data-desktop-mode={option.value}
              onClick={() => onModeChange(option.value)}
            >
              {option.label}
            </button>
          ))}
        </div>
      </div>

      <div
        className="form-group"
        id="desktop-appearance-zoom"
        role="group"
        aria-labelledby="desktop-appearance-zoom-label"
      >
        <span className="desktop-appearance-label" id="desktop-appearance-zoom-label">
          Zoom
        </span>
        <div className="desktop-appearance-options">
          <button
            type="button"
            className="btn desktop-appearance-zoom-button"
            aria-label="Zoom out"
            disabled={!canZoomOut}
            onClick={() => onZoomChange(clampZoom(zoom - DESKTOP_ZOOM_STEP))}
          >
            −
          </button>
          <output
            className="desktop-appearance-zoom-value"
            aria-live="polite"
            data-desktop-zoom={zoom}
          >
            {zoom}%
          </output>
          <button
            type="button"
            className="btn desktop-appearance-zoom-button"
            aria-label="Zoom in"
            disabled={!canZoomIn}
            onClick={() => onZoomChange(clampZoom(zoom + DESKTOP_ZOOM_STEP))}
          >
            +
          </button>
        </div>
      </div>

      {error && (
        <p className="field-error" role="alert">
          {error}
        </p>
      )}
    </section>
  );
}
