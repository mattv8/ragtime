import { AlertTriangle, CheckCircle, Circle, Info, XCircle } from 'lucide-react';
import type { VaultPillTone } from '../../utils/solidworksPdmLink';

export function PdmPillIcon({
  tone,
  spinner,
  size = 14,
}: {
  tone: VaultPillTone;
  spinner?: boolean;
  size?: number;
}) {
  if (spinner)
    return (
      <span
        className="rc-polling-indicator"
        style={{ width: size, height: size }}
        aria-hidden="true"
      />
    );
  const Icon =
    tone === 'success'
      ? CheckCircle
      : tone === 'warning'
        ? AlertTriangle
        : tone === 'info'
          ? Info
          : tone === 'danger'
            ? XCircle
            : Circle;
  return <Icon size={size} aria-hidden="true" />;
}
