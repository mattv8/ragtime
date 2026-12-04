import { useEffect, useRef, useState } from 'react';
import { apiFetch, isResponseAuthContextCurrent } from '@/api/client';
import { sessionLifecycle } from '@/auth/sessionLifecycle';
import { Check } from 'lucide-react';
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
  retrying?: boolean;
  interrupted?: boolean;
  error?: 'manifest' | 'download' | 'session' | 'stale';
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
  const [unavailable, setUnavailable] = useState(false);
  const unavailableRef = useRef(false);
  const sessionBlocked = useRef(false);
  const controller = useRef(new AbortController());
  const downloadRef = useRef<HTMLButtonElement>(null);
  const focusAfterRetry = useRef<Profile | null>(null);
  const selected = useRef(profile);
  const busyDownloads = useRef(new Set<Profile>());
  selected.current = profile;
  useEffect(() => {
    if (controller.current.signal.aborted) controller.current = new AbortController();
    return () => controller.current.abort();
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
    error === 401 ? 'session' : fallback;
  const denyAccount = () => {
    unavailableRef.current = true;
    setUnavailable(true);
    controller.current.abort();
    controller.current = new AbortController();
    busyDownloads.current.clear();
    focusAfterRetry.current = null;
    setPacks((current) =>
      Object.fromEntries(
        Object.entries(current).map(([id, value]) => [
          id,
          { ...value, loading: false, downloading: false, retrying: false },
        ]),
      ),
    );
  };
  const handleFailure = (
    error: unknown,
    signal: AbortSignal,
    context: ReturnType<typeof sessionLifecycle.capture>,
    onFailure: () => void,
  ) => {
    if (
      signal.aborted ||
      !sessionLifecycle.isCurrent(context) ||
      (error instanceof DOMException && error.name === 'AbortError')
    )
      return;
    focusAfterRetry.current = null;
    if (error === 403) denyAccount();
    else onFailure();
  };
  const load = async (id: Profile, retry = false, silent = false) => {
    if (unavailableRef.current || sessionBlocked.current) return;
    const signal = controller.current.signal;
    const context = sessionLifecycle.capture('session');
    if (!silent)
      update(id, { loading: true, retrying: retry, ...(retry ? {} : { error: undefined }) });
    try {
      const manifest = await fetchManifest(id, signal);
      if (signal.aborted || !sessionLifecycle.isCurrent(context)) return;
      update(id, { manifest, loading: false, retrying: false, error: undefined });
      if (retry && selected.current === id) focusAfterRetry.current = id;
    } catch (error) {
      handleFailure(error, signal, context, () => {
        setPacks((current) => ({
          ...current,
          [id]: {
            ...current[id],
            loading: false,
            retrying: false,
            error:
              silent && current[id]?.manifest && error !== 401
                ? undefined
                : errorKind(error, 'manifest'),
          },
        }));
      });
    }
  };
  const loadRef = useRef(load);
  loadRef.current = load;
  useEffect(() => {
    let generation = sessionLifecycle.generation;
    return sessionLifecycle.subscribe((event) => {
      if (event.context.generation === generation) return;
      generation = event.context.generation;
      controller.current.abort();
      controller.current = new AbortController();
      const interrupted = busyDownloads.current.has(profile);
      busyDownloads.current.clear();
      focusAfterRetry.current = null;
      const authenticated = event.type === 'renewed' || event.type === 'adopted';
      sessionBlocked.current = !authenticated;
      unavailableRef.current = false;
      setUnavailable(false);
      setPacks((current) =>
        !current[profile] && (!open || authenticated)
          ? {}
          : {
              [profile]: {
                ...current[profile],
                loading: false,
                downloading: false,
                retrying: false,
                interrupted: interrupted || current[profile]?.interrupted,
                error: authenticated ? undefined : 'session',
              },
            },
      );
      if (authenticated && open) void loadRef.current(profile, false, true);
    });
  }, [open, profile]);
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
    if (unavailableRef.current || sessionBlocked.current || busyDownloads.current.has(id)) return;
    busyDownloads.current.add(id);
    const signal = controller.current.signal;
    const context = sessionLifecycle.capture('session');
    update(id, {
      downloading: true,
      downloaded: false,
      interrupted: false,
      retrying: !!packs[id]?.error,
    });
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
      update(id, { downloading: false, downloaded: true, retrying: false, error: undefined });
    } catch (error) {
      handleFailure(error, signal, context, () => {
        update(id, {
          downloading: false,
          downloaded: false,
          retrying: false,
          error: error === 409 ? 'stale' : errorKind(error, 'download'),
        });
      });
    } finally {
      if (!signal.aborted) busyDownloads.current.delete(id);
    }
  };
  const manifest = state.manifest;
  const label = profiles.find((item) => item.id === profile)!.label;
  const filename = manifest?.filename ?? '';
  const status = unavailable
    ? 'idle'
    : state.loading
      ? state.retrying
        ? 'retrying'
        : 'loading'
      : state.downloading
        ? state.retrying
          ? 'retrying'
          : 'downloading'
        : state.error
          ? 'idle'
          : state.interrupted
            ? 'interrupted'
            : state.downloaded
              ? 'downloaded'
              : 'idle';
  return (
    <div
      id="userspace-account-agent-skill-pack"
      className="coding-agent-skill-pack"
      data-userspace-disclosure="account-agent-skill-pack"
    >
      <h4
        id="userspace-account-agent-skill-pack-heading"
        className="coding-agent-skill-pack-heading"
      >
        <button
          id="userspace-account-agent-skill-pack-toggle"
          type="button"
          className="coding-agent-skill-pack-toggle"
          aria-expanded={open}
          aria-controls={open ? 'userspace-account-agent-skill-pack-body' : undefined}
          aria-describedby="userspace-account-agent-skill-pack-hint"
          onClick={() => {
            setOpen(!open);
            if (!open && !unavailable) {
              if (sessionBlocked.current) update(profile, { error: 'session' });
              else if (
                !packs[profile]?.manifest &&
                !packs[profile]?.loading &&
                !packs[profile]?.error
              )
                void load(profile);
            }
          }}
        >
          Optional: Ragtime skills for CLI agents{' '}
          <span
            id="userspace-account-agent-skill-pack-hint"
            className="coding-agent-skill-pack-hint"
            aria-hidden="true"
          >
            For OpenCode, Claude Code, and Codex
          </span>
        </button>
      </h4>
      <div
        id="userspace-account-agent-skill-pack-body"
        className="coding-agent-skill-pack-body"
        data-skill-pack-open={open}
      >
        {open && (
          <>
            <p>
              Skills add Ragtime workflow guidance to a local coding agent. They don't connect it.
              The download holds skills only: no MCP settings, endpoint, or credentials. To connect
              OpenCode, use the OpenCode V2 tab above. To connect Claude Code or Codex, open a
              workspace and go to <strong>Agent access → Coding Agent Setup</strong>.
            </p>
            {unavailable && (
              <div
                id="userspace-account-agent-skill-pack-unavailable"
                data-skill-pack-error="unavailable"
              >
                <GuideNote>
                  Skill downloads aren't available for your account. You can still connect an agent
                  without them.
                </GuideNote>
              </div>
            )}
            <div
              id="userspace-account-agent-skill-pack-formats"
              className="coding-agent-setup-client-picker"
              role="group"
              aria-label="Skill format"
              aria-describedby={
                unavailable ? 'userspace-account-agent-skill-pack-unavailable' : undefined
              }
            >
              {profiles.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className="btn btn-secondary btn-sm coding-agent-client-btn"
                  data-skill-profile={item.id}
                  aria-pressed={profile === item.id}
                  aria-disabled={unavailable || undefined}
                  aria-controls="userspace-account-agent-skill-pack-profile"
                  onClick={() => {
                    if (unavailable) return;
                    setProfile(item.id);
                    if (sessionBlocked.current) {
                      update(item.id, { error: 'session' });
                      return;
                    }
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
              {!unavailable && state.loading && !manifest && (
                <div className="coding-agent-skill-pack-profile-header">
                  <h5>{label} skills</h5>
                </div>
              )}
              {manifest && !unavailable && (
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
                  <div className="coding-agent-skill-pack-action" data-skill-pack-actions={profile}>
                    <button
                      ref={downloadRef}
                      type="button"
                      className="btn btn-primary btn-sm"
                      data-skill-pack-action="download"
                      aria-disabled={!!state.downloading || sessionBlocked.current}
                      aria-busy={!!state.downloading}
                      onClick={() => {
                        if (!state.downloading && !sessionBlocked.current)
                          void download(profile, manifest);
                      }}
                    >
                      {state.downloading && (
                        <span className="userspace-toolbar-live-spinner" aria-hidden="true" />
                      )}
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
            </section>
          </>
        )}
        <p
          id="userspace-account-agent-skill-pack-status"
          className="coding-agent-skill-pack-status"
          role="status"
          aria-live="polite"
          data-skill-pack-status={status}
        >
          {(status === 'loading' || (status === 'retrying' && state.loading)) && (
            <span className="userspace-toolbar-live-spinner" aria-hidden="true" />
          )}
          {status === 'loading' && `Loading ${label} skill pack details…`}
          {status === 'retrying' &&
            (state.loading ? `Retrying ${label} skill pack details…` : 'Retrying download…')}
          {status === 'downloading' && 'Preparing download…'}
          {status === 'downloaded' && (
            <>
              <Check
                size={14}
                strokeWidth={2.5}
                aria-hidden="true"
                className="coding-agent-skill-pack-status-icon"
              />{' '}
              Downloaded {filename}
            </>
          )}
          {status === 'interrupted' &&
            'Download stopped when your session refreshed. Select Download to try again.'}
        </p>
        {open && !unavailable && state.error && (
          <div
            className="coding-agent-skill-pack-error"
            role={state.loading || state.downloading ? undefined : 'alert'}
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
                    ? "Ragtime didn't respond. Your agent connection is not affected."
                    : 'Nothing was installed.'}
            </p>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              aria-disabled={!!(state.loading || state.downloading) || sessionBlocked.current}
              data-skill-pack-action={manifest ? 'retry-download' : 'retry-manifest'}
              onClick={() => {
                if (state.loading || state.downloading || sessionBlocked.current) return;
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
        )}
        {open && manifest && !unavailable && (
          <ol
            id="userspace-account-agent-skill-pack-install-steps"
            className="coding-agent-guide-steps"
          >
            <li>
              Updating? First move the old <code>ragtime-*</code> folders out of{' '}
              <code>{manifest.install_dir}</code>, so skills Ragtime no longer ships don't linger.
              Leave your other skills where they are.
            </li>
            <li>
              From the folder that holds <code>{filename}</code> (usually Downloads), unzip into{' '}
              <code>{manifest.install_dir}</code>:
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
      </div>
    </div>
  );
}
