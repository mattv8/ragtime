import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import type { HostedCatalogItem, LocalPairedServerView } from '@/types/desktopPairing';
import { DesktopPairedServers, type DesktopPairedServersProps } from './DesktopPairedServers';

afterEach(cleanup);

const item: HostedCatalogItem = {
  kind: 'tool_config',
  item_id: 't1',
  slug: 'sales',
  name: 'Sales',
  tool_type: 'postgres',
  description: '',
  group_id: null,
  group_name: null,
  effective_allow_write: false,
  available: true,
  unavailable_code: null,
  skill_count: 0,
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

function props(overrides: Partial<DesktopPairedServersProps> = {}): DesktopPairedServersProps {
  return {
    servers: [],
    onConnect: vi.fn().mockResolvedValue(server()),
    onCancelConnect: vi.fn().mockResolvedValue(undefined),
    onRefresh: vi.fn().mockResolvedValue(server()),
    onUnpair: vi.fn().mockResolvedValue({ removed: true, partial_unpair: false }),
    ...overrides,
  };
}

function addressInput(): HTMLInputElement {
  return document.getElementById('desktop-paired-server-address') as HTMLInputElement;
}

function submitAddress(address: string) {
  fireEvent.change(addressInput(), { target: { value: address } });
  fireEvent.click(screen.getByRole('button', { name: 'Sign in and pair' }));
}

it('shows the pairing form without a pair-another button when no server is paired', () => {
  render(<DesktopPairedServers {...props()} />);

  expect(document.getElementById('desktop-paired-server-form')).not.toBeNull();
  expect(document.getElementById('desktop-paired-server-add')).toBeNull();
});

it('reports an empty address as an invalid URL and keeps focus in the address field', async () => {
  render(<DesktopPairedServers {...props()} />);

  submitAddress('   ');

  expect((await screen.findByRole('alert')).textContent).toContain('Enter the server address');
  await waitFor(() => expect(document.activeElement).toBe(addressInput()));
  expect(addressInput().getAttribute('aria-invalid')).toBe('true');
  expect(addressInput().getAttribute('aria-describedby')).toBe('desktop-paired-server-error');
});

it('shows a neutral notice for a cancelled sign-in without marking the address invalid', async () => {
  const onConnect = vi
    .fn()
    .mockRejectedValue(JSON.stringify({ code: 'cancelled', message: 'Sign-in was cancelled.' }));
  render(<DesktopPairedServers {...props({ onConnect })} />);

  submitAddress('https://ragtime.example.com');

  expect(await screen.findByText('Sign-in cancelled.')).toBeTruthy();
  expect(screen.queryByRole('alert')).toBeNull();
  expect(addressInput().getAttribute('aria-invalid')).toBe('false');
});

it('offers Retry instead of the pairing form when the server list fails to load', () => {
  const onReload = vi.fn();
  render(
    <DesktopPairedServers {...props({ loadError: 'Could not load paired servers.', onReload })} />,
  );

  expect(screen.getByRole('alert').textContent).toContain('Could not load paired servers.');
  expect(document.getElementById('desktop-paired-server-form')).toBeNull();
  fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
  expect(onReload).toHaveBeenCalledTimes(1);
});

it('keeps the pairing form hidden while an already-paired list is still loading', () => {
  render(<DesktopPairedServers {...props({ loading: true })} />);

  expect(document.getElementById('desktop-paired-server-form')).toBeNull();
  expect(screen.getByText('Loading paired servers…')).toBeTruthy();
});

it('shows Unpairing… and locks the confirmation until the unpair settles', async () => {
  const onUnpair = vi.fn(() => new Promise<never>(() => {}));
  render(<DesktopPairedServers {...props({ servers: [server()], onUnpair })} />);

  fireEvent.click(screen.getByRole('button', { name: 'Unpair' }));
  fireEvent.click(await screen.findByRole('button', { name: 'Confirm unpair' }));

  const busy = await screen.findByRole('button', { name: 'Unpairing…' });
  expect(busy.hasAttribute('disabled')).toBe(true);
  expect(screen.getByRole('button', { name: 'Cancel' }).hasAttribute('disabled')).toBe(true);
});

it('focuses the Manage target for a server the parent asks about', async () => {
  const { rerender } = render(<DesktopPairedServers {...props({ servers: [server()] })} />);

  rerender(
    <DesktopPairedServers
      {...props({
        servers: [server()],
        focusServerRequest: { serverId: 'a1b2c3d4e5f60718', action: 'manage', request: 1 },
      })}
    />,
  );

  await waitFor(() =>
    expect(document.activeElement).toBe(document.getElementById('desktop-paired-server-refresh')),
  );
});

it('shows the shared refresh state as a disabled Checking… button and a row error', () => {
  const refreshed = server();
  render(
    <DesktopPairedServers
      {...props({
        servers: [refreshed],
        onRefresh: vi.fn().mockResolvedValue(null),
        refreshingIds: new Set([refreshed.id]),
        refreshErrors: { [refreshed.id]: 'Could not refresh server. Try again.' },
      })}
    />,
  );

  const checking = screen.getByRole('button', { name: 'Checking…' });
  expect(checking.hasAttribute('disabled')).toBe(true);
  expect(screen.getByRole('alert').textContent).toBe(
    'Could not refresh ragtime.example.com. Try again.',
  );
});

it('parses a JSON pairing error from the native shell and returns focus to the address', async () => {
  const onConnect = vi
    .fn()
    .mockRejectedValue(
      JSON.stringify({ code: 'unreachable', message: 'Could not reach that server.' }),
    );
  render(<DesktopPairedServers {...props({ onConnect })} />);

  submitAddress('https://ragtime.example.com');

  expect((await screen.findByRole('alert')).textContent).toContain('Could not reach that server.');
  await waitFor(() => expect(document.activeElement).toBe(addressInput()));
});

it('offers a one-click retry with the canonical origin after an origin mismatch', async () => {
  const onConnect = vi
    .fn()
    .mockRejectedValueOnce(
      JSON.stringify({
        code: 'origin_mismatch',
        message: 'Use the canonical address.',
        canonical_origin: 'https://ragtime.hammerton.com',
      }),
    )
    .mockResolvedValueOnce(server({ origin: 'https://ragtime.hammerton.com' }));
  render(<DesktopPairedServers {...props({ onConnect })} />);

  submitAddress('https://hammerton.com');
  fireEvent.click(await screen.findByRole('button', { name: 'Use https://ragtime.hammerton.com' }));

  await waitFor(() =>
    expect(onConnect).toHaveBeenLastCalledWith(
      'https://ragtime.hammerton.com',
      expect.any(String),
      undefined,
    ),
  );
});

it('locks the address and focuses Cancel sign-in while the browser sign-in is pending', async () => {
  const onConnect = vi.fn<DesktopPairedServersProps['onConnect']>(
    () => new Promise<LocalPairedServerView>(() => {}),
  );
  const onCancelConnect = vi.fn().mockResolvedValue(undefined);
  render(<DesktopPairedServers {...props({ onConnect, onCancelConnect })} />);

  submitAddress('https://ragtime.example.com');

  const cancel = await screen.findByRole('button', { name: 'Cancel sign-in' });
  await waitFor(() => expect(document.activeElement).toBe(cancel));
  expect(document.getElementById('desktop-paired-server')?.getAttribute('data-pairing-state')).toBe(
    'waiting',
  );
  expect(addressInput().hasAttribute('readonly')).toBe(true);
  expect(screen.getByText(/This request expires after 3 minutes/)).toBeTruthy();

  fireEvent.click(cancel);
  const operationId = vi.mocked(onConnect).mock.calls[0][1];
  expect(onCancelConnect).toHaveBeenCalledWith(operationId);
});

it('re-authenticates an expired server with its origin and server ID', async () => {
  const onConnect = vi.fn().mockResolvedValue(server());
  const expired = server({ state: 'auth_expired' });
  render(<DesktopPairedServers {...props({ servers: [expired], onConnect })} />);

  fireEvent.click(screen.getByRole('button', { name: 'Sign in again' }));

  await waitFor(() =>
    expect(onConnect).toHaveBeenCalledWith(
      'https://ragtime.example.com',
      expect.any(String),
      'a1b2c3d4e5f60718',
    ),
  );
});

it('cancels an unpair with Escape and returns focus to the Unpair button', async () => {
  render(<DesktopPairedServers {...props({ servers: [server()] })} />);

  fireEvent.click(screen.getByRole('button', { name: 'Unpair' }));

  const cancel = await screen.findByRole('button', { name: 'Cancel' });
  await waitFor(() => expect(document.activeElement).toBe(cancel));
  const confirm = screen.getByRole('button', { name: 'Confirm unpair' });
  expect(confirm.getAttribute('aria-describedby')).toBe('desktop-paired-server-unpair-prompt');
  expect(screen.getByText(/Chats and local tools stay/)).toBeTruthy();

  fireEvent.keyDown(cancel, { key: 'Escape' });

  const unpair = await screen.findByRole('button', { name: 'Unpair' });
  await waitFor(() => expect(document.activeElement).toBe(unpair));
});

it('unpairs a server and shows a durable notice when the remote revoke was partial', async () => {
  const onUnpair = vi.fn().mockResolvedValue({ removed: true, partial_unpair: true });
  render(<DesktopPairedServers {...props({ servers: [server()], onUnpair })} />);

  fireEvent.click(screen.getByRole('button', { name: 'Unpair' }));
  fireEvent.click(await screen.findByRole('button', { name: 'Confirm unpair' }));

  await waitFor(() => expect(onUnpair).toHaveBeenCalledWith('a1b2c3d4e5f60718'));
  expect(await screen.findByText(/Revoke it from your account there/)).toBeTruthy();
});

it('uses scoped ids and a no-tools message for each server in a multi-server list', () => {
  const second = server({
    id: 'ffffeeeeddddcccc',
    host: 'other.example.com',
    total_count: 0,
    available_count: 0,
  });
  render(<DesktopPairedServers {...props({ servers: [server(), second] })} />);

  expect(document.querySelectorAll('[data-paired-server-id]')).toHaveLength(2);
  expect(document.getElementById('desktop-paired-server-refresh-ffffeeeeddddcccc')).not.toBeNull();
  expect(
    screen.getByText('No tools are shared with your account. Ask a server admin for access.'),
  ).toBeTruthy();
  expect(screen.getByRole('button', { name: 'Pair another server' })).toBeTruthy();
});
