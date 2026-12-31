import { useEffect, useMemo, useRef, useState } from 'react';
import {
  cancelDesktopFolder,
  cancelDesktopGitSource,
  listDesktopFolders,
  listDesktopGitSources,
  refreshDesktopGitSource,
  removeDesktopFolder,
  removeDesktopGitSource,
  scanDesktopFolder,
  type DesktopIndexSource,
  type DesktopSourceOptions,
} from '@/api/desktopIndexer';

const pollInterval = 1000;

export type DesktopGitState = 'unknown' | 'available' | 'missing';

function normalizeFolder(folder: DesktopIndexSource): DesktopIndexSource {
  return {
    ...folder,
    source_kind: 'folder',
    search_mode: folder.search_mode ?? 'text',
    include_code: folder.include_code ?? false,
    file_patterns: folder.file_patterns ?? [],
    exclude_patterns: folder.exclude_patterns ?? [],
  };
}

const isScanning = (sources: DesktopIndexSource[] | undefined) =>
  Boolean(sources?.some((source) => source.state === 'scanning'));

/**
 * Loads Desktop local folders and Git repositories as independent lists, polls while any
 * source is scanning, and runs source mutations. A failure in one list never clears or blocks
 * the other, and a transient Git failure never reports Git as missing. Folder and Git action
 * errors are kept apart so each error stays in its own section.
 */
export function useDesktopSources() {
  const [folderSources, setFolderSources] = useState<DesktopIndexSource[]>();
  const [gitSources, setGitSources] = useState<DesktopIndexSource[]>();
  const [gitState, setGitState] = useState<DesktopGitState>('unknown');
  const [foldersFailed, setFoldersFailed] = useState(false);
  const [gitFailed, setGitFailed] = useState(false);
  const [revision, setRevision] = useState(0);
  const [settledRevision, setSettledRevision] = useState(0);
  const [selectionRevision, setSelectionRevision] = useState(0);
  const [folderActionError, setFolderActionError] = useState('');
  const [gitActionError, setGitActionError] = useState('');
  const [actionStatus, setActionStatus] = useState('');
  const [busy, setBusy] = useState(false);
  const generation = useRef(0);

  useEffect(() => {
    const currentGeneration = generation;
    const token = ++currentGeneration.current;
    const isCurrent = () => currentGeneration.current === token;
    let timer: ReturnType<typeof setTimeout> | undefined;

    async function refresh() {
      const [folders, git] = await Promise.allSettled([
        listDesktopFolders(),
        listDesktopGitSources(),
      ]);
      if (!isCurrent()) return;

      let nextFolders: DesktopIndexSource[] | undefined;
      if (folders.status === 'fulfilled') {
        nextFolders = folders.value.map(normalizeFolder);
        setFolderSources(nextFolders);
        setFoldersFailed(false);
      } else {
        setFoldersFailed(true);
      }

      let nextGit: DesktopIndexSource[] | undefined;
      if (git.status === 'fulfilled') {
        nextGit = git.value.sources;
        setGitSources(nextGit);
        setGitState(git.value.git_available ? 'available' : 'missing');
        setGitFailed(false);
      } else {
        setGitFailed(true);
      }

      // Signals that a reload cycle finished, whether or not it succeeded.
      setSettledRevision((value) => value + 1);

      if (isScanning(nextFolders) || isScanning(nextGit)) {
        timer = setTimeout(() => void refresh(), pollInterval);
      }
    }

    void refresh();
    return () => {
      currentGeneration.current++;
      clearTimeout(timer);
    };
  }, [revision]);

  const allSources = useMemo(
    () => [...(folderSources ?? []), ...(gitSources ?? [])],
    [folderSources, gitSources],
  );

  function reload() {
    setRevision((value) => value + 1);
  }

  function notifyToolsChanged() {
    setSelectionRevision((value) => value + 1);
    window.dispatchEvent(new Event('ragtime-desktop-tools-changed'));
    reload();
  }

  async function runSourceAction(
    source: DesktopIndexSource,
    operation: () => Promise<unknown>,
    failure: string,
  ) {
    const setError = source.source_kind === 'git' ? setGitActionError : setFolderActionError;
    setBusy(true);
    setError('');
    try {
      await operation();
      reload();
    } catch {
      setError(failure);
    } finally {
      setBusy(false);
    }
  }

  async function scanFolder(source: DesktopIndexSource, changes?: Partial<DesktopSourceOptions>) {
    await scanDesktopFolder(source.id, changes);
    reload();
  }

  async function refreshGit(
    source: DesktopIndexSource,
    params?: Partial<DesktopSourceOptions> & { git_token?: string; branch?: string },
  ) {
    await refreshDesktopGitSource(source.id, params ?? {});
    reload();
  }

  async function cancelScan(source: DesktopIndexSource) {
    await runSourceAction(
      source,
      () =>
        source.source_kind === 'folder'
          ? cancelDesktopFolder(source.id)
          : cancelDesktopGitSource(source.id),
      `Could not cancel the scan for ${source.label}. Try again.`,
    );
  }

  async function removeSource(source: DesktopIndexSource) {
    await runSourceAction(
      source,
      async () => {
        if (source.source_kind === 'folder') {
          await removeDesktopFolder(source.id);
          setFolderSources((current) => current?.filter((item) => item.id !== source.id));
        } else {
          await removeDesktopGitSource(source.id);
          setGitSources((current) => current?.filter((item) => item.id !== source.id));
        }
        setSelectionRevision((value) => value + 1);
        window.dispatchEvent(new Event('ragtime-desktop-tools-changed'));
      },
      `Could not remove ${source.label}. Try again.`,
    );
  }

  return {
    folderSources,
    gitSources,
    allSources,
    gitState,
    foldersFailed,
    gitFailed,
    busy,
    folderActionError,
    gitActionError,
    actionStatus,
    selectionRevision,
    settledRevision,
    setFolderActionError,
    setActionStatus,
    reload,
    notifyToolsChanged,
    scanFolder,
    refreshGit,
    cancelScan,
    removeSource,
  };
}
