import { useEffect, useId, useMemo, useState } from 'react';
import type { Dispatch, RefObject, SetStateAction } from 'react';
import { Search, X } from 'lucide-react';

export interface SearchFilterState {
  input: string;
  tags: string[];
  debouncedInput: string;
  queries: string[];
  hasActiveFilters: boolean;
  setInput: (value: string) => void;
  setTags: Dispatch<SetStateAction<string[]>>;
  clear: () => void;
}

interface SearchFilterBarProps {
  state: SearchFilterState;
  inputRef?: RefObject<HTMLInputElement>;
  placeholder: string;
  ariaLabel: string;
  className?: string;
  onClick?: () => void;
  completionCandidates?: string[];
  disabled?: boolean;
}

export function normalizeSearchFilterText(value: string): string {
  return (
    value
      .toLowerCase()
      // Treat "&" and "and" as interchangeable so, e.g., a search for
      // "backup and restore" still matches a "Backup & Restore" label.
      // Surround the replacement with spaces so unspaced forms ("a&b") and
      // spaced forms ("a & b") canonicalize identically once whitespace is
      // collapsed below.
      .replace(/&/g, ' and ')
      .replace(/\s+/g, ' ')
      .trim()
  );
}

export function searchFilterTextMatchesQuery(
  text: string | null | undefined,
  queries: string[],
): boolean {
  if (queries.length === 0) {
    return true;
  }

  const normalized = normalizeSearchFilterText(text || '');
  return queries.some((query) => normalized.includes(query));
}

function getSearchFilterCompletionCandidate(
  input: string,
  completionCandidates?: string[],
): string | null {
  const normalizedInput = normalizeSearchFilterText(input);
  if (!normalizedInput || !completionCandidates?.length) {
    return null;
  }

  for (const candidate of completionCandidates) {
    const normalizedCandidate = normalizeSearchFilterText(candidate);
    if (!normalizedCandidate || normalizedCandidate === normalizedInput) {
      continue;
    }
    if (normalizedCandidate.startsWith(normalizedInput)) {
      return candidate;
    }
  }

  return null;
}

function readSearchFilterStateFromUrl(queryParam: string): { input: string; tags: string[] } {
  const params = new URLSearchParams(window.location.search);
  const rawSearch = params.get(queryParam) || '';
  const tags = rawSearch
    .split(',')
    .map((value) => value.trim())
    .filter(Boolean);

  return { input: '', tags };
}

function writeSearchFilterStateToUrl(queryParam: string, input: string, tags: string[]): void {
  const params = new URLSearchParams(window.location.search);
  const searchValue = [...tags, input]
    .map((value) => value.trim())
    .filter(Boolean)
    .join(',');

  if (searchValue) {
    params.set(queryParam, searchValue);
  } else {
    params.delete(queryParam);
  }

  const nextSearch = params.toString();
  const nextUrl = `${window.location.pathname}${nextSearch ? `?${nextSearch}` : ''}${window.location.hash}`;
  window.history.replaceState(null, '', nextUrl);
}

function useSearchFilterState(initialState: { input: string; tags: string[] }): SearchFilterState {
  const [tags, setTags] = useState<string[]>(initialState.tags);
  const [input, setInput] = useState(initialState.input);
  const [debouncedInput, setDebouncedInput] = useState('');

  useEffect(() => {
    const timer = setTimeout(() => setDebouncedInput(input), 200);
    return () => clearTimeout(timer);
  }, [input]);

  const queries = useMemo(() => {
    const liveInput = normalizeSearchFilterText(debouncedInput);
    return [...tags.map(normalizeSearchFilterText), ...(liveInput ? [liveInput] : [])].filter(
      Boolean,
    );
  }, [tags, debouncedInput]);

  return {
    input,
    tags,
    debouncedInput,
    queries,
    hasActiveFilters:
      tags.length > 0 || input.trim().length > 0 || debouncedInput.trim().length > 0,
    setInput,
    setTags,
    clear: () => {
      setTags([]);
      setInput('');
    },
  };
}

export function useUrlSearchFilterState(
  queryParam = 'search',
  options?: { persistInUrl?: boolean },
): SearchFilterState {
  const persistInUrl = options?.persistInUrl ?? true;
  const initialState = useMemo(
    () => (persistInUrl ? readSearchFilterStateFromUrl(queryParam) : { input: '', tags: [] }),
    [persistInUrl, queryParam],
  );
  const state = useSearchFilterState(initialState);

  useEffect(() => {
    if (!persistInUrl) return;
    writeSearchFilterStateToUrl(queryParam, state.input, state.tags);
  }, [persistInUrl, queryParam, state.input, state.tags]);

  return state;
}

export function useLocalSearchFilterState(): SearchFilterState {
  return useSearchFilterState({ input: '', tags: [] });
}

export function SearchFilterBar({
  state,
  inputRef,
  placeholder,
  ariaLabel,
  className = '',
  onClick,
  completionCandidates,
  disabled = false,
}: SearchFilterBarProps) {
  const completionHintId = useId();
  const completionCandidate = useMemo(
    () => getSearchFilterCompletionCandidate(state.input, completionCandidates),
    [completionCandidates, state.input],
  );

  const addTag = (rawTag: string) => {
    const tag = rawTag.trim();
    if (tag && !state.tags.includes(tag)) {
      state.setTags((prev) => [...prev, tag]);
    }
  };

  return (
    <div
      className={`settings-filter-search${className ? ` ${className}` : ''}`}
      role="search"
      aria-label={ariaLabel}
      onClick={() => {
        if (disabled) {
          return;
        }
        onClick?.();
        inputRef?.current?.focus();
      }}
    >
      <Search size={16} className="settings-filter-search-icon" aria-hidden="true" />
      {state.tags.map((tag, index) => (
        <span key={`${tag}-${index}`} className="settings-filter-tag">
          {tag}
          <button
            type="button"
            className="settings-filter-tag-remove"
            disabled={disabled}
            onClick={(event) => {
              event.stopPropagation();
              state.setTags((prev) => prev.filter((_, tagIndex) => tagIndex !== index));
            }}
            aria-label={`Remove filter: ${tag}`}
          >
            <X size={12} />
          </button>
        </span>
      ))}
      <input
        ref={inputRef}
        type="text"
        placeholder={state.tags.length === 0 ? placeholder : ''}
        value={state.input}
        disabled={disabled}
        onChange={(event) => {
          const value = event.target.value;
          if (value.endsWith(',')) {
            addTag(value.slice(0, -1));
            state.setInput('');
          } else {
            state.setInput(value);
          }
        }}
        onKeyDown={(event) => {
          if (disabled) {
            return;
          }
          if (event.key === 'Tab' && state.input.trim()) {
            if (completionCandidates) {
              if (completionCandidate) {
                event.preventDefault();
                state.setInput(completionCandidate);
              }
              return;
            }
          }

          if ((event.key === 'Tab' || event.key === 'Enter') && state.input.trim()) {
            event.preventDefault();
            addTag(state.input);
            state.setInput('');
          }
          if (event.key === 'Backspace' && !state.input && state.tags.length > 0) {
            state.setTags((prev) => prev.slice(0, -1));
          }
        }}
        onBlur={() => {
          if (disabled) {
            return;
          }
          addTag(state.input);
          state.setInput('');
        }}
        aria-label={ariaLabel}
        aria-describedby={completionCandidate ? completionHintId : undefined}
      />
      {completionCandidate && (
        <span id={completionHintId} className="muted" aria-live="polite">
          Tab to complete: {completionCandidate}
        </span>
      )}
      {(state.tags.length > 0 || state.input.trim()) && (
        <button
          type="button"
          className="settings-filter-clear"
          disabled={disabled}
          onClick={(event) => {
            event.stopPropagation();
            state.clear();
          }}
          aria-label="Clear all filters"
        >
          <X size={16} />
        </button>
      )}
    </div>
  );
}
