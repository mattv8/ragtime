import { useCallback, useState } from 'react';
import { TOOL_TYPE_INFO } from '@/types';
import type {
  HostedCatalogItem,
  LocalPairedServerView,
  PairedServerState,
} from '@/types/desktopPairing';
import {
  SearchFilterBar,
  searchFilterTextMatchesQuery,
  useLocalSearchFilterState,
} from './shared/SearchFilterBar';
import { ToolCardShell } from './ToolCardShell';
import { ToolGroupSection } from './ToolGroupSection';

const COLLAPSED_SECTIONS_KEY = 'ragtime-desktop-hosted-tool-sections';
const UNGROUPED_GROUP_ID = 'ungrouped';

export interface DesktopPairedToolsPanelsProps {
  servers: LocalPairedServerView[];
  refreshingIds?: ReadonlySet<string>;
  refreshErrors?: Readonly<Record<string, string>>;
  onRefresh: (serverId: string) => void;
  onOpenSettings: (serverId?: string) => void;
  onReauthenticate?: (server: LocalPairedServerView) => void;
}

type Tone = 'success' | 'error' | 'neutral';
type Availability = 'available' | 'unavailable' | 'offline' | 'auth_expired';

interface ItemHealth {
  label: string;
  reason?: string;
  tone: Tone;
  availability: Availability;
}

interface ToolSection {
  id: string;
  title: string;
  description?: string | null;
  items: HostedCatalogItem[];
  totalCount: number;
}

const STATE_LABELS: Record<PairedServerState, string> = {
  online: 'Online',
  offline: 'Offline',
  auth_expired: 'Sign-in expired',
  checking: 'Checking…',
};

function scopedId(base: string, serverId: string, single: boolean): string {
  return single ? base : `${base}-${serverId}`;
}

function readCollapsedSections(): Set<string> {
  try {
    const parsed: unknown = JSON.parse(window.localStorage.getItem(COLLAPSED_SECTIONS_KEY) ?? '[]');
    return new Set(
      Array.isArray(parsed) ? parsed.filter((id): id is string => typeof id === 'string') : [],
    );
  } catch {
    return new Set();
  }
}

function writeCollapsedSections(ids: ReadonlySet<string>) {
  try {
    window.localStorage.setItem(COLLAPSED_SECTIONS_KEY, JSON.stringify([...ids]));
  } catch {
    // Storage is unavailable; the collapse state lasts for this view only.
  }
}

/** The human tool type, so a card's second line names what the tool is rather than its server. */
function toolTypeLabel(toolType: string): string {
  const info = (TOOL_TYPE_INFO as Record<string, { name: string } | undefined>)[toolType];
  if (info) return info.name;
  if (toolType === 'knowledge_index' || toolType === 'filesystem_indexer') return 'Knowledge Index';
  if (toolType === 'git_index' || toolType === 'git_indexer') return 'Git Repository Index';
  return toolType;
}

function formatCheckedAt(iso: string): string {
  const date = new Date(iso);
  return Number.isNaN(date.getTime())
    ? 'unknown'
    : date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}

/** A server that is offline or expired never shows an old green heartbeat. */
function itemHealth(server: LocalPairedServerView, item: HostedCatalogItem): ItemHealth {
  if (server.state === 'auth_expired') {
    return { label: 'Sign in required', tone: 'error', availability: 'auth_expired' };
  }
  if (server.state === 'offline') {
    return { label: 'Offline', tone: 'error', availability: 'offline' };
  }
  if (server.state === 'checking') {
    return { label: 'Checking…', tone: 'neutral', availability: 'unavailable' };
  }
  if (item.available) return { label: 'Available', tone: 'success', availability: 'available' };
  if (item.unavailable_code === 'heartbeat_failed') {
    return {
      label: 'Unavailable',
      reason: 'Heartbeat failed',
      tone: 'error',
      availability: 'unavailable',
    };
  }
  if (item.unavailable_code === 'heartbeat_missing') {
    return {
      label: 'Unavailable',
      reason: 'No recent heartbeat',
      tone: 'neutral',
      availability: 'unavailable',
    };
  }
  return { label: 'Unavailable', tone: 'neutral', availability: 'unavailable' };
}

function itemSearchText(item: HostedCatalogItem): string {
  return [item.name, item.description, item.tool_type, item.group_name ?? ''].join(' ');
}

/** Buckets items by group ID in one pass, so each group reads its items without rescanning. */
function bucketByGroup(items: HostedCatalogItem[]): Map<string, HostedCatalogItem[]> {
  const buckets = new Map<string, HostedCatalogItem[]>();
  for (const item of items) {
    if (!item.group_id) continue;
    const bucket = buckets.get(item.group_id);
    if (bucket) bucket.push(item);
    else buckets.set(item.group_id, [item]);
  }
  return buckets;
}

function buildSections(
  server: LocalPairedServerView,
  visibleItems: HostedCatalogItem[],
): ToolSection[] {
  const groupIds = new Set(server.groups.map((group) => group.id));
  const isUngrouped = (item: HostedCatalogItem) => !item.group_id || !groupIds.has(item.group_id);
  const totalByGroup = bucketByGroup(server.items);
  const visibleByGroup = bucketByGroup(visibleItems);
  const groups: ToolSection[] = [...server.groups]
    .sort((a, b) => a.sort_order - b.sort_order || a.name.localeCompare(b.name))
    .map((group) => ({
      id: group.id,
      title: group.name,
      description: group.description,
      items: visibleByGroup.get(group.id) ?? [],
      totalCount: totalByGroup.get(group.id)?.length ?? 0,
    }));
  const ungroupedTotal = server.items.filter(isUngrouped).length;
  if (ungroupedTotal > 0) {
    groups.push({
      id: `hosted-group:${server.id}:${UNGROUPED_GROUP_ID}`,
      title: 'Ungrouped',
      description: null,
      items: visibleItems.filter(isUngrouped),
      totalCount: ungroupedTotal,
    });
  }
  return groups;
}

function HostedToolCard({
  server,
  item,
}: {
  server: LocalPairedServerView;
  item: HostedCatalogItem;
}) {
  const health = itemHealth(server, item);
  return (
    <ToolCardShell
      id={`desktop-hosted-tool-${server.id}-${item.item_id}`}
      dataToolSource="hosted"
      dataToolAvailability={health.availability}
      toolType={item.tool_type}
      title={item.name}
      subtitle={toolTypeLabel(item.tool_type)}
      description={item.description}
      allowWrite={item.effective_allow_write}
      skillCount={item.skill_count > 0 ? item.skill_count : undefined}
      health={
        <span className="paired-tool-health">
          <span className="tool-badge" data-tone={health.tone}>
            {health.label}
          </span>
          {health.reason && <span className="paired-tool-health-reason">{health.reason}</span>}
        </span>
      }
    />
  );
}

interface PairedServerToolsPanelProps {
  server: LocalPairedServerView;
  single: boolean;
  refreshing: boolean;
  refreshFailed: boolean;
  collapsed: ReadonlySet<string>;
  onToggleSection: (sectionId: string) => void;
  onRefresh: (serverId: string) => void;
  onOpenSettings: (serverId?: string) => void;
  onReauthenticate?: (server: LocalPairedServerView) => void;
}

function PairedServerToolsPanel({
  server,
  single,
  refreshing,
  refreshFailed,
  collapsed,
  onToggleSection,
  onRefresh,
  onOpenSettings,
  onReauthenticate,
}: PairedServerToolsPanelProps) {
  const search = useLocalSearchFilterState();
  const visibleItems = server.items.filter((item) =>
    searchFilterTextMatchesQuery(itemSearchText(item), search.queries),
  );
  const sections = buildSections(server, visibleItems).filter(
    (section) => !search.hasActiveFilters || section.items.length > 0,
  );
  const sectionHealth =
    server.state === 'auth_expired'
      ? { tone: 'error' as const, label: 'Sign in required' }
      : server.state === 'offline'
        ? { tone: 'error' as const, label: 'Offline' }
        : null;
  const emptyMessage =
    server.state === 'online'
      ? 'No tools are shared with your account. Ask a server admin for access.'
      : 'No tools are listed for this server yet.';

  return (
    <section
      id={scopedId('desktop-tools-paired-server', server.id, single)}
      className="card desktop-paired-tools-panel"
      data-tools-panel="paired-server"
      data-paired-server-id={server.id}
      data-server-state={server.state}
    >
      <div className="card-header desktop-paired-tools-header">
        <h2>
          Tools from <span className="paired-server-host">{server.host}</span>
        </h2>
        <div className="desktop-paired-tools-status">
          <span className="tool-badge" data-server-status={server.state}>
            {STATE_LABELS[server.state]}
          </span>
          <span className="tool-badge">
            {`${server.available_count} of ${server.total_count} available`}
          </span>
          <time className="muted" dateTime={server.last_checked_at}>
            {`Checked ${formatCheckedAt(server.last_checked_at)}`}
          </time>
        </div>
        <div className="desktop-paired-tools-actions">
          <button
            id={scopedId('desktop-tools-paired-server-refresh', server.id, single)}
            type="button"
            className="btn btn-sm btn-secondary"
            disabled={refreshing}
            onClick={() => onRefresh(server.id)}
          >
            {refreshing ? 'Checking…' : 'Refresh'}
          </button>
          <button
            id={scopedId('desktop-tools-paired-server-manage', server.id, single)}
            type="button"
            className="btn btn-sm btn-secondary"
            onClick={() => onOpenSettings(server.id)}
          >
            Manage
          </button>
        </div>
      </div>

      <div
        id={scopedId('desktop-tools-paired-server-toolbar', server.id, single)}
        className="desktop-paired-tools-toolbar"
      >
        {server.items.length > 1 && (
          <SearchFilterBar
            state={search}
            placeholder="Filter tools"
            ariaLabel={`Filter tools from ${server.host}`}
          />
        )}
      </div>

      {server.state === 'offline' && (
        <div className="desktop-paired-tools-banner" data-banner="offline">
          <p>{`${server.host} is offline. Its tools stay listed but can't run until it responds.`}</p>
          <button
            type="button"
            className="btn btn-sm btn-secondary"
            disabled={refreshing}
            onClick={() => onRefresh(server.id)}
          >
            Retry
          </button>
        </div>
      )}
      {server.state === 'auth_expired' && (
        <div className="desktop-paired-tools-banner" data-banner="auth_expired">
          <p>
            {`Sign-in expired for ${server.host}. ${onReauthenticate ? 'Sign in again to restore its tools.' : 'Use Manage to sign in again.'}`}
          </p>
          {onReauthenticate && (
            <button
              type="button"
              className="btn btn-sm btn-primary"
              onClick={() => onReauthenticate(server)}
            >
              Sign in again
            </button>
          )}
        </div>
      )}

      {refreshFailed && (
        <p className="paired-server-refresh-error" role="alert">
          {`Could not refresh ${server.host}. Try again.`}
        </p>
      )}

      {server.items.length === 0 ? (
        <p className="desktop-paired-tools-empty">{emptyMessage}</p>
      ) : sections.length === 0 ? (
        <p className="desktop-paired-tools-empty">No tools match this filter.</p>
      ) : (
        sections.map((section) => {
          const sectionId = `hosted-${server.id}-${section.id}`;
          return (
            <ToolGroupSection
              key={section.id}
              sectionId={sectionId}
              title={section.title}
              description={section.description || undefined}
              toolCount={section.items.length}
              totalCount={section.totalCount}
              disabledCount={0}
              health={sectionHealth}
              collapsed={collapsed.has(sectionId)}
              onToggle={onToggleSection}
              emptyMessage="No tools in this group."
            >
              <div id={`tools-section-${sectionId}-grid`} className="tools-grid" role="list">
                {section.items.map((item) => (
                  <div key={item.item_id} role="listitem">
                    <HostedToolCard server={server} item={item} />
                  </div>
                ))}
              </div>
            </ToolGroupSection>
          );
        })
      )}
    </section>
  );
}

/** Renders nothing when no server is paired, so an unpaired Desktop stays uncluttered. */
export function DesktopPairedToolsPanels({
  servers,
  refreshingIds,
  refreshErrors,
  onRefresh,
  onOpenSettings,
  onReauthenticate,
}: DesktopPairedToolsPanelsProps) {
  const [collapsed, setCollapsed] = useState<Set<string>>(readCollapsedSections);
  const toggleSection = useCallback(
    (sectionId: string) => {
      const next = new Set(collapsed);
      if (next.has(sectionId)) next.delete(sectionId);
      else next.add(sectionId);
      setCollapsed(next);
      writeCollapsedSections(next);
    },
    [collapsed],
  );

  if (servers.length === 0) return null;
  const single = servers.length === 1;
  return (
    <>
      {servers.map((server) => (
        <PairedServerToolsPanel
          key={server.id}
          server={server}
          single={single}
          refreshing={refreshingIds?.has(server.id) ?? false}
          refreshFailed={refreshErrors?.[server.id] !== undefined}
          collapsed={collapsed}
          onToggleSection={toggleSection}
          onRefresh={onRefresh}
          onOpenSettings={onOpenSettings}
          onReauthenticate={onReauthenticate}
        />
      ))}
    </>
  );
}
