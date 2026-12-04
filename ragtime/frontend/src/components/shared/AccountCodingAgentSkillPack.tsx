import { useEffect, useRef, useState } from 'react';
import { apiFetch, isResponseAuthContextCurrent } from '@/api/client';
import { sessionLifecycle } from '@/auth/sessionLifecycle';
import { CopyableSnippet, GuideNote } from './CodingAgentSetupPrimitives';

type Profile = 'opencode' | 'claude-code' | 'codex';
interface Manifest {
  client: Profile;
  skills_revision: string;
  skill_count: number;
  bytes: number;
  filename: string;
  install_dir: string;
  windows_install_dir: string;
  reload: string;
}
type PackState = {
  manifest?: Manifest;
  loading?: boolean;
  downloading?: boolean;
  downloaded?: boolean;
  error?: 'manifest' | 'download' | 'session' | 'unavailable' | 'stale';
};
const profiles: { id: Profile; label: string }[] = [
  { id: 'opencode', label: 'OpenCode' },
  { id: 'claude-code', label: 'Claude Code' },
  { id: 'codex', label: 'Codex' },
];
const endpoint = '/indexes/userspace/development/skill-pack';

function parseManifest(value: unknown, profile: Profile): Manifest {
  if (!value || typeof value !== 'object') throw new Error('Invalid manifest');
  const data = value as Partial<Manifest>;
  if (
    data.client !== profile ||
    typeof data.skills_revision !== 'string' ||
    !/^[a-zA-Z0-9_-]{1,128}$/.test(data.skills_revision) ||
    !Number.isSafeInteger(data.skill_count) ||
    (data.skill_count ?? 0) < 1 ||
    !Number.isSafeInteger(data.bytes) ||
    (data.bytes ?? 0) < 1 ||
    (data.bytes ?? 0) > 5 * 1024 * 1024 ||
    typeof data.filename !== 'string' ||
    !/^[a-zA-Z0-9][a-zA-Z0-9._-]*\.zip$/.test(data.filename) ||
    typeof data.install_dir !== 'string' ||
    !/^~\/[a-zA-Z0-9._/-]+$/.test(data.install_dir) ||
    data.install_dir.split('/').some((part) => part === '..' || part === '.') ||
    typeof data.windows_install_dir !== 'string' ||
    !data.windows_install_dir.trim() ||
    typeof data.reload !== 'string' ||
    !data.reload.trim()
  )
    throw new Error('Invalid manifest');
  return data as Manifest;
}

export function AccountCodingAgentSkillPack() {
  const [open, setOpen] = useState(false);
  const [profile, setProfile] = useState<Profile>('opencode');
  const [packs, setPacks] = useState<Partial<Record<Profile, PackState>>>({});
  const controller = useRef(new AbortController());
  const downloadRef = useRef<HTMLButtonElement>(null);
  const focusAfterRetry = useRef<Profile | null>(null);
  const selected = useRef(profile);
  const busyDownloads = useRef(new Set<Profile>());
  selected.current = profile;
  useEffect(() => {
    if (controller.current.signal.aborted) controller.current = new AbortController();
    const active = controller.current;
    return () => active.abort();
  }, []);
  const update = (id: Profile, patch: Partial<PackState>) =>
    setPacks((current) => ({ ...current, [id]: { ...current[id], ...patch } }));
  const checkResponse = (response: Response, signal: AbortSignal) => {
    if (signal.aborted || !isResponseAuthContextCurrent(response))
      throw new DOMException('Obsolete response', 'AbortError');
  };
  const fetchManifest = async (id: Profile, signal: AbortSignal): Promise<Manifest> => {
    const response = await apiFetch(`${endpoint}/manifest?${new URLSearchParams({ client: id })}`, {
      signal,
    });
    checkResponse(response, signal);
    if (!response.ok) throw response.status;
    const value: unknown = await response.json();
    checkResponse(response, signal);
    return parseManifest(value, id);
  };
  const errorKind = (error: unknown, fallback: 'manifest' | 'download'): PackState['error'] =>
    error === 401 ? 'session' : error === 403 ? 'unavailable' : fallback;
  const load = async (id: Profile, retry = false) => {
    const signal = controller.current.signal;
    const context = sessionLifecycle.capture('session');
    update(id, { loading: true, ...(retry ? {} : { error: undefined }) });
    try {
      const manifest = await fetchManifest(id, signal);
      if (signal.aborted || !sessionLifecycle.isCurrent(context)) return;
      update(id, { manifest, loading: false, error: undefined });
      if (retry && selected.current === id) focusAfterRetry.current = id;
    } catch (error) {
      if (
        !signal.aborted &&
        sessionLifecycle.isCurrent(context) &&
        !(error instanceof DOMException && error.name === 'AbortError')
      )
        update(id, { loading: false, error: errorKind(error, 'manifest') });
    }
  };
  const state = packs[profile] ?? {};
  useEffect(() => {
    if (
      focusAfterRetry.current === profile &&
      state.manifest &&
      !state.loading &&
      !state.downloading &&
      !state.error
    ) {
      downloadRef.current?.focus();
      focusAfterRetry.current = null;
    }
  }, [profile, state.manifest, state.loading, state.downloading, state.error]);
  const download = async (id: Profile, manifest: Manifest) => {
    if (busyDownloads.current.has(id)) return;
    busyDownloads.current.add(id);
    const signal = controller.current.signal;
    const context = sessionLifecycle.capture('session');
    update(id, { downloading: true, downloaded: false });
    try {
      let current = manifest;
      let response = await apiFetch(
        `${endpoint}?${new URLSearchParams({ client: id, revision: current.skills_revision })}`,
        { signal },
      );
      checkResponse(response, signal);
      if (response.status === 409) {
        current = await fetchManifest(id, signal);
        if (signal.aborted || !sessionLifecycle.isCurrent(context)) return;
        update(id, { manifest: current });
        response = await apiFetch(
          `${endpoint}?${new URLSearchParams({ client: id, revision: current.skills_revision })}`,
          { signal },
        );
        checkResponse(response, signal);
      }
      if (!response.ok) throw response.status;
      if (response.headers.get('X-Ragtime-Guidance-Revision') !== current.skills_revision)
        throw new Error('Revision mismatch');
      const blob = await response.blob();
      checkResponse(response, signal);
      if (!sessionLifecycle.isCurrent(context)) return;
      if (blob.size !== current.bytes) throw new Error('Archive size mismatch');
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = current.filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
      update(id, { downloading: false, downloaded: true, error: undefined });
    } catch (error) {
      if (
        !signal.aborted &&
        sessionLifecycle.isCurrent(context) &&
        !(error instanceof DOMException && error.name === 'AbortError')
      )
        update(id, {
          downloading: false,
          downloaded: false,
          error: error === 409 ? 'stale' : errorKind(error, 'download'),
        });
    } finally {
      busyDownloads.current.delete(id);
    }
  };
  const manifest = state.manifest;
  const label = profiles.find((item) => item.id === profile)!.label;
  const filename = manifest?.filename ?? '';
  return (
    <div
      id="userspace-account-agent-skill-pack"
      className="coding-agent-skill-pack"
      data-userspace-disclosure="account-agent-skill-pack"
    >
      <button
        type="button"
        className="coding-agent-skill-pack-toggle"
        aria-expanded={open}
        aria-controls={open ? 'userspace-account-agent-skill-pack-body' : undefined}
        onClick={() => {
          setOpen(!open);
          if (!open && !packs[profile]) void load(profile);
        }}
      >
        Optional: Ragtime skills for CLI agents{' '}
        <span className="coding-agent-skill-pack-hint">For OpenCode, Claude Code, and Codex</span>
      </button>
      {open && (
        <div id="userspace-account-agent-skill-pack-body" className="coding-agent-skill-pack-body">
          <p>
            Adds Ragtime workflow guidance to a local coding agent. The download holds skills only:
            no MCP settings, endpoint, or credentials. The connection above works without it.
          </p>
          <div
            id="userspace-account-agent-skill-pack-formats"
            className="coding-agent-setup-client-picker"
            role="group"
            aria-label="Skill format"
          >
            {profiles.map((item) => (
              <button
                key={item.id}
                type="button"
                className="btn btn-secondary btn-sm coding-agent-client-btn"
                data-skill-profile={item.id}
                aria-pressed={profile === item.id}
                aria-controls="userspace-account-agent-skill-pack-profile"
                onClick={() => {
                  setProfile(item.id);
                  if (!packs[item.id]) void load(item.id);
                }}
              >
                {item.label}
              </button>
            ))}
          </div>
          <section
            id="userspace-account-agent-skill-pack-profile"
            className="coding-agent-skill-pack-profile"
            data-skill-profile-panel={profile}
            aria-label={`${label} skills`}
            aria-busy={!!(state.loading || state.downloading)}
          >
            {state.loading && !manifest && (
              <div className="coding-agent-skill-pack-profile-header">
                <h5>{label} skills</h5>
              </div>
            )}
            {state.loading && (
              <p className="coding-agent-skill-pack-loading" role="status">
                <span className="userspace-toolbar-live-spinner" aria-hidden="true" />
                Loading skill pack details…
              </p>
            )}
            {manifest && state.error !== 'unavailable' && (
              <>
                <div className="coding-agent-skill-pack-profile-header">
                  <h5>{label} skills</h5>
                  <ul
                    id="userspace-account-agent-skill-pack-details"
                    className="coding-agent-skill-pack-meta"
                    aria-label="Skill pack details"
                  >
                    <li className="badge badge-muted">{manifest.skill_count} skills</li>
                    <li className="badge badge-muted">
                      Revision{' '}
                      <code title={manifest.skills_revision}>
                        {manifest.skills_revision.slice(0, 8)}
                      </code>
                    </li>
                    <li className="badge badge-muted">{Math.ceil(manifest.bytes / 1024)} KB</li>
                  </ul>
                </div>
                <div className="coding-agent-skill-pack-action">
                  <button
                    ref={downloadRef}
                    type="button"
                    className="btn btn-primary btn-sm"
                    data-skill-pack-action="download"
                    aria-disabled={!!state.downloading}
                    aria-busy={!!state.downloading}
                    onClick={() => {
                      if (!state.downloading) void download(profile, manifest);
                    }}
                  >
                    {state.downloading
                      ? 'Preparing download…'
                      : state.downloaded
                        ? 'Download again'
                        : `Download ${label} skills`}
                  </button>
                  <code className="coding-agent-skill-pack-filename">{filename}</code>
                </div>
              </>
            )}
            <p className="coding-agent-skill-pack-status" role="status" aria-live="polite">
              {state.downloaded && (
                <>
                  {' '}
                  <span className="coding-agent-skill-pack-status-icon" aria-hidden="true">
                    ✓
                  </span>{' '}
                  Downloaded {filename}
                </>
              )}
            </p>
            {state.error === 'unavailable' ? (
              <GuideNote>
                Skill downloads aren't available for your account. Your connector setup above is not
                affected.
              </GuideNote>
            ) : (
              state.error && (
                <div
                  className="coding-agent-skill-pack-error"
                  role="alert"
                  data-skill-pack-error={state.error}
                >
                  <strong>
                    {state.error === 'session'
                      ? 'Your Ragtime session expired.'
                      : state.error === 'manifest'
                        ? "Couldn't load the skill pack."
                        : 'Download failed.'}
                  </strong>
                  <p>
                    {state.error === 'session'
                      ? 'Sign in again in another tab, then retry.'
                      : state.error === 'stale'
                        ? 'Skills were updated. Download again.'
                        : state.error === 'manifest'
                          ? "Ragtime didn't respond. Your connector setup above is not affected."
                          : 'Nothing was installed.'}
                  </p>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    aria-disabled={!!(state.loading || state.downloading)}
                    data-skill-pack-action={manifest ? 'retry-download' : 'retry-manifest'}
                    onClick={() => {
                      if (state.loading || state.downloading) return;
                      if (manifest) {
                        focusAfterRetry.current = profile;
                        void download(profile, manifest);
                      } else void load(profile, true);
                    }}
                  >
                    {state.loading || state.downloading
                      ? 'Retrying…'
                      : manifest
                        ? 'Retry download'
                        : 'Retry'}
                  </button>
                </div>
              )
            )}
            {manifest && state.error !== 'unavailable' && (
              <ol
                id="userspace-account-agent-skill-pack-install-steps"
                className="coding-agent-guide-steps"
              >
                <li>
                  Unzip into <code>{manifest.install_dir}</code>
                  <CopyableSnippet
                    label="Copy unzip command"
                    value={`unzip -o ${filename} -d ${manifest.install_dir}`}
                  />
                  <span className="coding-agent-skill-pack-alt-path">
                    Windows: <code>{manifest.windows_install_dir}</code>
                  </span>
                </li>
                <li>{manifest.reload}</li>
                <li>
                  Ask the agent to list its <code>ragtime-*</code> skills to confirm.
                </li>
              </ol>
            )}
          </section>
        </div>
      )}
    </div>
  );
}
