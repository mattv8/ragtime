import type { ReactNode } from 'react';
import { ExternalLink } from 'lucide-react';
import { InlineCopyButton } from '../shared/InlineCopyButton';

export interface DeviceCodeAuthPanelProps {
  /** Stable outer hook, e.g. `copilot-auth-wizard`. */
  id: string;
  title: string;
  /** Provider name used in the waiting copy, e.g. `GitHub`. */
  providerName: string;
  deviceCode: string;
  verificationUri: string;
  /** Visible and accessible name of the browser control. */
  openLabel: string;
  onCopySuccess: () => void;
  onCopyError: () => void;
  onOpenAuthorization: () => void;
  onCancel: () => void;
}

/**
 * Device-code sign-in: copy, open and wait are independent controls, so a
 * failed clipboard write never blocks opening the authorization page.
 */
export function DeviceCodeAuthPanel({
  id,
  title,
  providerName,
  deviceCode,
  verificationUri,
  openLabel,
  onCopySuccess,
  onCopyError,
  onOpenAuthorization,
  onCancel,
}: DeviceCodeAuthPanelProps) {
  return (
    <section className="settings-auth-wizard" id={id} aria-labelledby={`${id}-title`}>
      <div id={`${id}-title`} style={{ fontWeight: 700, marginBottom: '0.5rem' }}>
        {title}
      </div>
      <div>
        <div>
          <strong>Copy your device code</strong>
        </div>
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '0.5rem',
            marginTop: '0.45rem',
            flexWrap: 'wrap',
          }}
        >
          <code
            style={{
              fontSize: '1.1rem',
              fontWeight: 700,
              letterSpacing: '0.08em',
              padding: '0.35rem 0.55rem',
            }}
          >
            {deviceCode}
          </code>
          <InlineCopyButton
            copyText={deviceCode}
            className="copilot-device-copy-btn"
            title="Copy device code"
            ariaLabel="Copy device code"
            copiedTitle="Device code copied"
            copiedAriaLabel="Device code copied"
            iconSize={16}
            feedbackMs={2000}
            onCopySuccess={onCopySuccess}
            onCopyError={onCopyError}
          />
        </div>
      </div>
      <div style={{ marginTop: '0.65rem' }}>
        <div>
          <strong>Open the authorization page</strong>
        </div>
        <button
          type="button"
          className="btn btn-sm btn-secondary"
          onClick={onOpenAuthorization}
          style={{
            marginTop: '0.45rem',
            display: 'inline-flex',
            alignItems: 'center',
            gap: '0.4rem',
            fontSize: '1.05rem',
            fontWeight: 700,
          }}
        >
          {openLabel}
          <ExternalLink size={16} />
        </button>
        <div className="muted" style={{ marginTop: '0.45rem' }}>
          {verificationUri}
        </div>
      </div>
      <div role="status" style={{ marginTop: '0.65rem' }}>
        <strong>Waiting for authorization</strong>
        <div className="muted" style={{ marginTop: '0.45rem' }}>
          After you approve access in {providerName}, Ragtime will connect automatically.
        </div>
      </div>
      <div style={{ marginTop: '0.65rem' }}>
        <button type="button" className="btn btn-sm btn-secondary" onClick={onCancel}>
          Cancel
        </button>
      </div>
    </section>
  );
}

export interface AuthorizationCodePanelProps {
  /** Stable outer hook, e.g. `claude-code-auth-wizard`. */
  id: string;
  title: string;
  description: ReactNode;
  /** Visible and accessible name of the browser control. */
  reopenLabel: string;
  code: string;
  placeholder: string;
  /** True while the code is being exchanged; disables input and submit. */
  busy: boolean;
  onReopen: () => void;
  onCodeChange: (code: string) => void;
  onSubmit: (code: string) => void;
  onCancel: () => void;
}

/**
 * Browser sign-in that ends with a pasted authorization code. Reopen, paste,
 * submit and cancel are separate controls.
 */
export function AuthorizationCodePanel({
  id,
  title,
  description,
  reopenLabel,
  code,
  placeholder,
  busy,
  onReopen,
  onCodeChange,
  onSubmit,
  onCancel,
}: AuthorizationCodePanelProps) {
  const inputId = `${id}-code`;
  return (
    <section className="settings-auth-wizard" id={id} aria-labelledby={`${id}-title`}>
      <div id={`${id}-title`} style={{ fontWeight: 700, marginBottom: '0.5rem' }}>
        {title}
      </div>
      <div className="muted" style={{ marginBottom: '0.65rem' }}>
        {description}
      </div>
      <button type="button" className="btn btn-sm btn-secondary" onClick={onReopen}>
        {reopenLabel}
        <ExternalLink size={14} />
      </button>
      <label htmlFor={inputId} style={{ display: 'block', marginTop: '0.65rem' }}>
        Authorization code
      </label>
      <input
        id={inputId}
        type="text"
        value={code}
        onChange={(event) => onCodeChange(event.target.value)}
        placeholder={placeholder}
        style={{ marginTop: '0.35rem' }}
        disabled={busy}
      />
      <div
        style={{
          marginTop: '0.65rem',
          display: 'flex',
          gap: '0.5rem',
          flexWrap: 'wrap',
        }}
      >
        <button
          type="button"
          className="btn btn-sm"
          onClick={() => onSubmit(code.trim())}
          disabled={busy || code.trim() === ''}
        >
          Submit code
        </button>
        <button type="button" className="btn btn-sm btn-secondary" onClick={onCancel}>
          Cancel
        </button>
      </div>
    </section>
  );
}
