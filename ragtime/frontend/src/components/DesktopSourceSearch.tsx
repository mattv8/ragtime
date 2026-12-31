import { useEffect, useRef, useState, type RefObject } from 'react';
import { previewDesktopFile, searchDesktopSources } from '@/api/desktopIndexer';
import type { DesktopIndexSource, DesktopSearchMatch } from '@/api/desktopIndexer';
import { useDialogFocusTrap } from '@/hooks/useDialogFocusTrap';

export interface DesktopSourceSearchProps {
  sources: DesktopIndexSource[];
  resetKey: string;
  initialScope?: string;
}

export interface DesktopSourceSearchDialogProps extends DesktopSourceSearchProps {
  isOpen: boolean;
  onClose: () => void;
  returnFocusRef?: RefObject<HTMLElement | null>;
}

interface DesktopSourceSearchBodyProps extends DesktopSourceSearchProps {
  searchInputRef?: RefObject<HTMLInputElement>;
}

function DesktopSourceSearchBody({
  sources,
  resetKey,
  initialScope = '',
  searchInputRef,
}: DesktopSourceSearchBodyProps) {
  const [query, setQuery] = useState('');
  const [scope, setScope] = useState(initialScope);
  const [matches, setMatches] = useState<DesktopSearchMatch[]>();
  const [preview, setPreview] = useState<{ match: DesktopSearchMatch; content: string }>();
  const [loading, setLoading] = useState<'search' | 'preview'>();
  const [error, setError] = useState('');
  const generation = useRef(0);
  const appliedInitialScope = useRef(initialScope);

  useEffect(() => {
    resetResults();
    setQuery('');
  }, [resetKey]);

  useEffect(() => {
    if (appliedInitialScope.current === initialScope) return;
    appliedInitialScope.current = initialScope;
    setScope(initialScope);
    resetResults();
  }, [initialScope]);

  useEffect(() => {
    if (
      scope &&
      !sources.some(
        (source) => `${source.source_kind}:${source.id}` === scope && source.state !== 'reselect',
      )
    ) {
      setScope('');
      resetResults();
    }
  }, [sources, scope]);

  function resetResults() {
    generation.current++;
    setMatches(undefined);
    setPreview(undefined);
    setError('');
    setLoading(undefined);
  }

  async function search() {
    if (!query.trim() || loading === 'search') return;
    resetResults();
    const current = generation.current;
    setLoading('search');
    try {
      const results = scope.startsWith('folder:')
        ? await searchDesktopSources(query.trim(), { grant_id: scope.slice(7) })
        : scope.startsWith('git:')
          ? await searchDesktopSources(query.trim(), { source_id: scope })
          : await searchDesktopSources(query.trim());
      if (current === generation.current) setMatches(results);
    } catch {
      if (current === generation.current)
        setError('Search failed. Check the source status and try again.');
    } finally {
      if (current === generation.current) setLoading(undefined);
    }
  }

  async function showPreview(match: DesktopSearchMatch, matchSourceId: string) {
    const current = ++generation.current;
    setPreview(undefined);
    setError('');
    setLoading('preview');
    try {
      const { content } = await previewDesktopFile(
        match.path,
        match.source_kind === 'git' || matchSourceId.startsWith('git:')
          ? { source_id: matchSourceId }
          : { grant_id: match.grant_id ?? matchSourceId.replace(/^folder:/, '') },
      );
      if (current === generation.current) setPreview({ match, content });
    } catch {
      if (current === generation.current)
        setError('Could not preview this file. Scan the source again.');
    } finally {
      if (current === generation.current) setLoading(undefined);
    }
  }

  return (
    <>
      <form
        id="desktop-folder-query"
        role="search"
        aria-label="Indexed files"
        onSubmit={(event) => {
          event.preventDefault();
          void search();
        }}
      >
        <select
          aria-label="Source"
          value={scope}
          onChange={(event) => {
            resetResults();
            setScope(event.target.value);
          }}
        >
          <option value="">All sources</option>
          {sources.map((source) => (
            <option
              key={`${source.source_kind}:${source.id}`}
              value={`${source.source_kind}:${source.id}`}
              disabled={source.state === 'reselect'}
            >
              {source.source_kind === 'git' ? `Git: ${source.label}` : source.label}
              {source.state === 'reselect' && ' (select again)'}
            </option>
          ))}
        </select>
        <input
          ref={searchInputRef}
          type="search"
          aria-label="Search files"
          placeholder="Search indexed text"
          value={query}
          onChange={(event) => {
            resetResults();
            setQuery(event.target.value);
          }}
        />
        <button className="btn btn-sm" disabled={!query.trim() || loading === 'search'}>
          Search
        </button>
      </form>
      <div role="status">
        {loading === 'preview' && 'Loading preview…'}
        {loading === 'search' && 'Searching…'}
        {!loading &&
          matches &&
          (matches.length
            ? `Matches: ${matches.length}`
            : 'No matches. Try different words or another source.')}
      </div>
      {error && <p role="alert">{error}</p>}
      {!!matches?.length && (
        <ul id="desktop-folder-results">
          {matches.map((match) => {
            const matchSourceId =
              match.source_id ??
              (match.grant_id
                ? `${match.source_kind === 'git' ? 'git' : 'folder'}:${match.grant_id}`
                : '');
            const key = JSON.stringify([matchSourceId, match.path, match.ordinal]);
            return (
              <li key={key} data-folder-result={key}>
                <button
                  type="button"
                  aria-expanded={preview?.match === match}
                  onClick={() => {
                    if (preview?.match === match) setPreview(undefined);
                    else void showPreview(match, matchSourceId);
                  }}
                >
                  {
                    sources.find((source) => `${source.source_kind}:${source.id}` === matchSourceId)
                      ?.label
                  }{' '}
                  / {match.path}
                </button>
                <p>{match.content}</p>
                {preview?.match === match && (
                  <pre id="desktop-folder-preview" tabIndex={0} aria-label="File preview">
                    {preview.content}
                  </pre>
                )}
              </li>
            );
          })}
        </ul>
      )}
    </>
  );
}

export function DesktopSourceSearch(props: DesktopSourceSearchProps) {
  return (
    <section
      id="desktop-folder-search"
      className="card"
      aria-labelledby="desktop-folder-search-title"
    >
      <h2 id="desktop-folder-search-title">Search files</h2>
      <DesktopSourceSearchBody {...props} />
    </section>
  );
}

function DesktopSourceSearchModal({
  onClose,
  returnFocusRef,
  ...props
}: Omit<DesktopSourceSearchDialogProps, 'isOpen'>) {
  const dialogRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const backdropPointerDownRef = useRef(false);
  useDialogFocusTrap(dialogRef, inputRef, { onEscape: onClose, returnFocusRef });

  return (
    <div
      className="modal-overlay"
      onMouseDown={(event) => {
        backdropPointerDownRef.current = event.target === event.currentTarget;
      }}
      onClick={(event) => {
        if (backdropPointerDownRef.current && event.target === event.currentTarget) onClose();
        backdropPointerDownRef.current = false;
      }}
    >
      <div
        id="desktop-source-search-dialog"
        className="modal-content"
        role="dialog"
        aria-modal="true"
        aria-labelledby="desktop-folder-search-dialog-title"
        ref={dialogRef}
        onClick={(event) => event.stopPropagation()}
      >
        <div className="modal-header">
          <h2 id="desktop-folder-search-dialog-title">Search indexed files</h2>
          <button type="button" className="close-btn" aria-label="Close search" onClick={onClose}>
            ×
          </button>
        </div>
        <div className="modal-body">
          <p>Search indexed files and code on this computer. No AI model needed.</p>
          <DesktopSourceSearchBody {...props} searchInputRef={inputRef} />
        </div>
      </div>
    </div>
  );
}

export function DesktopSourceSearchDialog({ isOpen, ...props }: DesktopSourceSearchDialogProps) {
  if (!isOpen) return null;
  return <DesktopSourceSearchModal {...props} />;
}
