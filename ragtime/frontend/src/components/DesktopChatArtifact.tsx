import { invokeDesktop as invoke } from '@/api/desktopTransport';
import { useLayoutEffect, useRef, useState } from 'react';
import { apiFetch } from '@/api/client';
import type { ToolCallEvent } from '@/types';

const ARTIFACT_LIFETIME_MS = 15 * 60 * 1000;
const MAX_ARTIFACT_BYTES = 32 * 1024 * 1024;
const EXPORT_FORMATS = ['step', 'stl', '3mf', 'glb'];

function record(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === 'object' && !Array.isArray(value);
}

function parseArtifact(event: ToolCallEvent) {
  if (
    event.type !== 'tool' ||
    (event.channel !== undefined && event.channel !== 'commentary') ||
    typeof event.tool !== 'string' ||
    !/^desktop_cad_[a-f0-9]{16}$/.test(event.tool) ||
    event.connection ||
    event.mcp ||
    typeof event.output !== 'string'
  )
    return null;
  let envelope: unknown;
  try {
    envelope = JSON.parse(event.output);
  } catch {
    return null;
  }
  if (!record(envelope) || envelope.ok !== true || !record(envelope.result)) return null;
  const { artifact_id: id, format, file_name: name, size_bytes: size, sha256 } = envelope.result;
  if (
    typeof id !== 'string' ||
    !/^[a-f0-9]{32}$/.test(id) ||
    typeof format !== 'string' ||
    name !== `model.${format}` ||
    typeof size !== 'number' ||
    !Number.isSafeInteger(size) ||
    size <= 0 ||
    size > MAX_ARTIFACT_BYTES ||
    typeof sha256 !== 'string' ||
    !/^[a-f0-9]{64}$/.test(sha256)
  )
    return null;
  if (format === 'png') {
    if (event.input?.operation !== 'model.preview') return null;
  } else if (
    !EXPORT_FORMATS.includes(format) ||
    event.input?.operation !== 'model.export' ||
    !record(event.input.arguments) ||
    event.input.arguments.format !== format
  )
    return null;
  return { id, name, previewable: format === 'png' };
}

export default function DesktopChatArtifact({
  event,
  timestamp,
}: {
  event: ToolCallEvent;
  timestamp?: string;
}) {
  const artifact = parseArtifact(event);
  if (!artifact) return null;
  return <ArtifactControls key={artifact.id} {...artifact} timestamp={timestamp} />;
}

function ArtifactControls({
  id,
  name,
  previewable,
  timestamp,
}: {
  id: string;
  name: string;
  previewable: boolean;
  timestamp?: string;
}) {
  const [expires] = useState(() => {
    const created = timestamp ? Date.parse(timestamp) : Date.now();
    return Math.min(created, Date.now()) + ARTIFACT_LIFETIME_MS;
  });
  const [expired, setExpired] = useState(() => !(expires > Date.now()));
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const [preview, setPreview] = useState<string | null>(null);
  const request = useRef<AbortController | null>(null);
  const previewUrl = useRef<string | null>(null);

  useLayoutEffect(() => {
    if (expired) return;
    const invalidate = () => {
      request.current?.abort();
      setExpired(true);
    };
    const timer = window.setTimeout(invalidate, expires - Date.now());
    window.addEventListener('ragtime-desktop-tools-changed', invalidate);
    return () => {
      request.current?.abort();
      if (previewUrl.current) URL.revokeObjectURL(previewUrl.current);
      previewUrl.current = null;
      window.clearTimeout(timer);
      window.removeEventListener('ragtime-desktop-tools-changed', invalidate);
    };
  }, [expired, expires]);

  async function run(action: 'save' | 'preview') {
    if (request.current) return;
    if (expires <= Date.now()) {
      setExpired(true);
      return;
    }
    const controller = new AbortController();
    request.current = controller;
    const { signal } = controller;
    setBusy(true);
    setMessage('');
    try {
      if (action === 'save') {
        const saved = await invoke<boolean>('desktop_save_artifact', { id });
        if (!signal.aborted) setMessage(saved ? 'Saved.' : 'Save canceled.');
      } else {
        const response = await apiFetch(`/desktop/engineering/preview/${id}`, { signal });
        if (signal.aborted) return;
        if (response.status === 404 || response.status === 410) {
          setExpired(true);
          return;
        }
        if (!response.ok || response.headers.get('content-type')?.split(';')[0] !== 'image/png')
          throw new Error();
        const blob = await response.blob();
        if (!signal.aborted) {
          previewUrl.current = URL.createObjectURL(blob);
          setPreview(previewUrl.current);
        }
      }
    } catch (error) {
      if (signal.aborted) return;
      if (error === 'This export is no longer available') setExpired(true);
      else
        setMessage(
          action === 'save'
            ? 'Could not save. Choose a new file name and try again.'
            : 'Could not load preview. Try again.',
        );
    } finally {
      request.current = null;
      if (!signal.aborted) setBusy(false);
    }
  }

  if (expired) return <p role="status">{name} expired or access changed. Generate it again.</p>;
  return (
    <div data-desktop-chat-artifact={id}>
      <div
        role="group"
        aria-label={`SolidWorks ${name}`}
        style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 'var(--space-2)' }}
      >
        <button
          type="button"
          className="btn btn-sm"
          disabled={busy}
          onClick={() => void run('save')}
        >
          Save {name}
        </button>
        {previewable && !preview && (
          <button
            type="button"
            className="btn btn-sm"
            disabled={busy}
            onClick={() => void run('preview')}
          >
            Preview {name}
          </button>
        )}
        {(busy || message) && <span role="status">{busy ? 'Working…' : message}</span>}
      </div>
      {preview && <img src={preview} alt="SolidWorks model preview" style={{ maxWidth: '100%' }} />}
    </div>
  );
}
