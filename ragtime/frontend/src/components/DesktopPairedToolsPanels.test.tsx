import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import type { HostedCatalogItem, LocalPairedServerView } from '@/types/desktopPairing';
import { DesktopPairedToolsPanels } from './DesktopPairedToolsPanels';

afterEach(() => {
  cleanup();
  window.localStorage.clear();
});

const item: HostedCatalogItem = {
  kind: 'tool_config',
  item_id: 't1',
  slug: 'sales',
  name: 'Sales Warehouse',
  tool_type: 'postgres',
  description: 'Read sales data.',
  group_id: null,
  group_name: null,
  effective_allow_write: false,
  available: true,
  unavailable_code: null,
  skill_count: 2,
};

function server(overrides: Partial<LocalPairedServerView> = {}): LocalPairedServerView {
  return {
    id: 'a1b2c3d4e5f60718',
    origin: 'https://ragtime.example.com',
    host: 'ragtime.example.com',
    state: 'online',
    account_label: 'alex@example.com',
    last_checked_at: '2026-12-31T16:55:00Z',
    available_count: 1,
    total_count: 1,
    groups: [],
    items: [item],
    ...overrides,
  };
}

function renderPanels(servers: LocalPairedServerView[], onRefresh = vi.fn()) {
  return render(
    <DesktopPairedToolsPanels servers={servers} onRefresh={onRefresh} onOpenSettings={vi.fn()} />,
  );
}

it('renders nothing while no server is paired', () => {
  const { container } = renderPanels([]);

  expect(container.innerHTML).toBe('');
});

it('shows an available hosted tool under a single-server panel', () => {
  renderPanels([server()]);

  const panel = document.getElementById('desktop-tools-paired-server');
  expect(panel?.getAttribute('data-tools-panel')).toBe('paired-server');
  expect(panel?.getAttribute('data-server-state')).toBe('online');
  expect(screen.getByRole('heading', { name: /Tools from ragtime\.example\.com/ })).toBeTruthy();

  const card = document.getElementById('desktop-hosted-tool-a1b2c3d4e5f60718-t1');
  expect(card?.getAttribute('data-tool-source')).toBe('hosted');
  expect(card?.getAttribute('data-tool-availability')).toBe('available');
  expect(card?.textContent).toContain('Available');
  expect(card?.textContent).toContain('2 skills');
  expect(card?.querySelector('.tool-card-connection-sub')?.textContent).toBe('PostgreSQL Database');
});

it.each([
  ['knowledge_index', 'Knowledge Index'],
  ['git_index', 'Git Repository Index'],
])('names a %s hosted tool by its tool type instead of its server', (toolType, label) => {
  renderPanels([server({ items: [{ ...item, tool_type: toolType }] })]);

  const card = document.getElementById('desktop-hosted-tool-a1b2c3d4e5f60718-t1');
  expect(card?.querySelector('.tool-card-connection-sub')?.textContent).toBe(label);
});

it('replaces stale green heartbeats with an offline banner and offline badges', () => {
  renderPanels([server({ state: 'offline' })]);

  expect(screen.getByText(/is offline\. Its tools stay listed/)).toBeTruthy();
  const card = document.getElementById('desktop-hosted-tool-a1b2c3d4e5f60718-t1');
  expect(card?.getAttribute('data-tool-availability')).toBe('offline');
  expect(card?.textContent).toContain('Offline');
  expect(card?.textContent).not.toContain('Available');
});

it('labels a failed heartbeat and asks to sign in again for an expired server', () => {
  const { unmount } = renderPanels([
    server({
      items: [{ ...item, available: false, unavailable_code: 'heartbeat_failed' }],
      available_count: 0,
    }),
  ]);
  expect(screen.getByText('Unavailable').getAttribute('data-tone')).toBe('error');
  expect(screen.getByText('Heartbeat failed').className).toBe('paired-tool-health-reason');
  unmount();

  renderPanels([server({ state: 'auth_expired', available_count: 0 })]);
  expect(screen.getByText(/Sign-in expired for ragtime\.example\.com/)).toBeTruthy();
  expect(screen.getAllByText('Sign in required').length).toBeGreaterThan(0);
});

it('lays hosted tools out in a list grid so the card grid spacing applies', () => {
  renderPanels([server()]);

  const sectionGrid = document.querySelector('.tools-grid');
  expect(sectionGrid?.getAttribute('role')).toBe('list');
  const listItem = sectionGrid?.querySelector('[role="listitem"]');
  expect(listItem?.querySelector('#desktop-hosted-tool-a1b2c3d4e5f60718-t1')).not.toBeNull();
});

it('shows a refresh failure as an alert for that server only', () => {
  render(
    <DesktopPairedToolsPanels
      servers={[server()]}
      refreshErrors={{ a1b2c3d4e5f60718: 'network down' }}
      onRefresh={vi.fn()}
      onOpenSettings={vi.fn()}
    />,
  );

  expect(screen.getByRole('alert').textContent).toBe(
    'Could not refresh ragtime.example.com. Try again.',
  );
});

it('announces offline and expired banners through the live region only, not a second status', () => {
  renderPanels([server({ state: 'offline' })]);

  expect(document.querySelector('[data-banner="offline"]')?.getAttribute('role')).toBeNull();
});

it('scopes ids per server and forwards refresh requests', () => {
  const onRefresh = vi.fn();
  const second = server({ id: 'ffffeeeeddddcccc', host: 'other.example.com' });
  renderPanels([server(), second], onRefresh);

  expect(document.getElementById('desktop-tools-paired-server-a1b2c3d4e5f60718')).not.toBeNull();
  expect(document.getElementById('desktop-tools-paired-server-ffffeeeeddddcccc')).not.toBeNull();

  fireEvent.click(
    document.getElementById('desktop-tools-paired-server-refresh-ffffeeeeddddcccc') as HTMLElement,
  );
  expect(onRefresh).toHaveBeenCalledWith('ffffeeeeddddcccc');
});

it('collapses a group section and remembers it for hosted tools', () => {
  const grouped = server({
    groups: [
      { id: 'hosted-group:a1b2c3d4e5f60718:g1', name: 'Databases', description: '', sort_order: 0 },
    ],
    items: [{ ...item, group_id: 'hosted-group:a1b2c3d4e5f60718:g1', group_name: 'Databases' }],
  });
  renderPanels([grouped]);

  const toggle = screen.getByRole('button', { name: /Databases/ });
  expect(toggle.getAttribute('aria-expanded')).toBe('true');
  fireEvent.click(toggle);

  expect(toggle.getAttribute('aria-expanded')).toBe('false');
  expect(window.localStorage.getItem('ragtime-desktop-hosted-tool-sections')).toContain(
    'hosted-a1b2c3d4e5f60718-hosted-group:a1b2c3d4e5f60718:g1',
  );
});
