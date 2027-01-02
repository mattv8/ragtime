import { useEffect, useState } from 'react';
import type { ReactNode } from 'react';

import '../../styles/desktop-settings.css';
import {
  SearchFilterBar,
  searchFilterTextMatchesQuery,
  useLocalSearchFilterState,
} from '../shared/SearchFilterBar';
import { SettingsAccordionSection } from './SettingsAccordionSection';

export const DESKTOP_SETTINGS_SECTION_IDS = [
  'llm-providers',
  'ragtime-server',
  'mcp-servers',
  'appearance',
  'startup',
  'agent-behavior',
  'data',
  'help',
] as const;

export type DesktopSettingsSectionId = (typeof DESKTOP_SETTINGS_SECTION_IDS)[number];

export interface DesktopSettingsSection {
  content: ReactNode;
  status?: ReactNode;
}

export interface DesktopSettingsRequest {
  id: DesktopSettingsSectionId;
  request: number;
}

interface DesktopSettingsProps {
  sections: Record<DesktopSettingsSectionId, DesktopSettingsSection>;
  requestedSection?: DesktopSettingsRequest;
  initialOpen?: DesktopSettingsSectionId[];
}

interface DesktopSettingsSectionDefinition {
  title: string;
  searchText: string;
}

const SECTION_DEFINITIONS: Record<DesktopSettingsSectionId, DesktopSettingsSectionDefinition> = {
  'llm-providers': {
    title: 'AI Models',
    searchText:
      'ai models llm providers provider model api key sign in claude copilot codex ollama lm studio openrouter default executable',
  },
  'ragtime-server': {
    title: 'Ragtime servers',
    searchText: 'ragtime server servers pair paired company sign in hosted tools knowledge remote',
  },
  'mcp-servers': {
    title: 'MCP servers',
    searchText:
      'mcp servers tools connections oauth command remote stdio http sse bearer headers json',
  },
  appearance: {
    title: 'Appearance',
    searchText: 'appearance theme mode zoom out in display colors light dark system',
  },
  startup: {
    title: 'Startup & background',
    searchText: 'startup login tray hidden launch background',
  },
  'agent-behavior': {
    title: 'Agent behavior',
    searchText: 'agent behavior skills iterations tool output context window scratchpad',
  },
  data: {
    title: 'Data & backups',
    searchText: 'data backup backups restore transfer import export password encrypted chats json',
  },
  help: {
    title: 'Help & diagnostics',
    searchText: 'help support shortcuts shortcut recovery about updates diagnostics',
  },
};

function createOpenState(
  openIds: DesktopSettingsSectionId[],
): Record<DesktopSettingsSectionId, boolean> {
  return Object.fromEntries(
    DESKTOP_SETTINGS_SECTION_IDS.map((id) => [id, openIds.includes(id)]),
  ) as Record<DesktopSettingsSectionId, boolean>;
}

function getResultsMessage(visibleCount: number, isFiltering: boolean): string {
  if (!isFiltering) {
    return '';
  }
  if (visibleCount === 0) {
    return 'No settings match this filter.';
  }
  return `${visibleCount} matching ${visibleCount === 1 ? 'section' : 'sections'}.`;
}

export function DesktopSettings({
  sections,
  requestedSection,
  initialOpen = [],
}: DesktopSettingsProps): JSX.Element {
  const [remembered, setRemembered] = useState(() => createOpenState(initialOpen));
  const [manuallyToggled, setManuallyToggled] = useState<DesktopSettingsSectionId[]>([]);
  const [pinnedId, setPinnedId] = useState<DesktopSettingsSectionId | null>(null);
  const filter = useLocalSearchFilterState();
  const isFiltering = filter.queries.length > 0;

  const requestedId = requestedSection?.id;
  const requestNumber = requestedSection?.request;

  useEffect(() => {
    if (requestedId === undefined) {
      return;
    }
    setRemembered((current) => ({ ...current, [requestedId]: true }));
    setManuallyToggled((current) => current.filter((id) => id !== requestedId));
    setPinnedId(requestedId);
  }, [requestedId, requestNumber]);

  // A navigation pin only applies to the filter session it was made in. Any
  // edit that starts or clears the query drops it, so a pin made while unfiltered
  // cannot keep a nonmatching section visible later. This keys off the immediate
  // input state, not the debounced query, so clear-and-retype cannot keep a pin.
  // Manual toggles reset when the query is cleared.
  const hasSearchInput = filter.tags.length > 0 || filter.input.trim().length > 0;
  useEffect(() => {
    setPinnedId(null);
    if (!hasSearchInput) {
      setManuallyToggled([]);
    }
  }, [hasSearchInput]);

  const matchesFilter = (id: DesktopSettingsSectionId): boolean =>
    searchFilterTextMatchesQuery(SECTION_DEFINITIONS[id].searchText, filter.queries);

  const isOpen = (id: DesktopSettingsSectionId): boolean => {
    const openedBySearch = isFiltering && matchesFilter(id) && !manuallyToggled.includes(id);
    return openedBySearch || remembered[id];
  };

  const isVisible = (id: DesktopSettingsSectionId): boolean =>
    !isFiltering || id === pinnedId || matchesFilter(id);

  const toggleSection = (id: DesktopSettingsSectionId): void => {
    const nextOpen = !isOpen(id);
    setRemembered((current) => ({ ...current, [id]: nextOpen }));
    setManuallyToggled((current) => (current.includes(id) ? current : [...current, id]));
  };

  const visibleCount = DESKTOP_SETTINGS_SECTION_IDS.filter(isVisible).length;

  return (
    <section id="desktop-settings" className="desktop-settings" aria-label="Settings">
      <div id="desktop-settings-toolbar" className="desktop-settings-toolbar">
        <SearchFilterBar
          state={filter}
          placeholder="Filter settings"
          ariaLabel="Filter settings"
          className="desktop-settings-search"
        />
      </div>
      <p id="desktop-settings-results" className="desktop-settings-results" role="status">
        {getResultsMessage(visibleCount, isFiltering)}
      </p>
      <div id="desktop-settings-sections" className="desktop-settings-sections">
        {DESKTOP_SETTINGS_SECTION_IDS.map((id) => (
          // Hidden wrappers keep every section subtree mounted, so child state
          // such as sign-in flows, MCP drafts and transfers survives filtering.
          <div
            key={id}
            id={`desktop-settings-item-${id}`}
            data-desktop-settings-item={id}
            hidden={!isVisible(id)}
          >
            <SettingsAccordionSection
              id={id}
              highlightId={`desktop-settings-${id}`}
              title={SECTION_DEFINITIONS[id].title}
              open={isOpen(id)}
              onToggle={toggleSection}
              status={sections[id].status}
            >
              {sections[id].content}
            </SettingsAccordionSection>
          </div>
        ))}
      </div>
    </section>
  );
}
