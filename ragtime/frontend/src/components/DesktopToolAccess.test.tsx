import { invoke } from '@tauri-apps/api/core';
import { bindDesktopLaunch } from '@/api/desktopTransport';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { apiFetch } from '@/api/client';
import { DesktopCompany, DesktopToolAccess } from './DesktopToolAccess';

vi.mock('@/api/client', () => ({ apiFetch: vi.fn() }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }));
const request = vi.mocked(apiFetch);
const grants = () => Response.json({ options: { cad: 'CAD' }, selected: ['cad'] });
const empty = () => Response.json({ options: {}, selected: [] });
const changed = 'ragtime-desktop-tools-changed';
afterEach(() => {
  bindDesktopLaunch(undefined);
  cleanup();
  vi.resetAllMocks();
});

it('reloads on grant changes and focus, discarding late reads', async () => {
  let finish!: (response: Response) => void;
  request
    .mockReturnValueOnce(
      new Promise((resolve) => {
        finish = resolve;
      }),
    )
    .mockResolvedValueOnce(grants());
  render(<DesktopToolAccess conversationId="one" recipient="Local model" />);
  expect(screen.getByRole('status').textContent).toMatch(/loading/i);
  expect(screen.getByText(/Local model/)).toBeTruthy();
  await act(async () => {
    window.dispatchEvent(new Event(changed));
  });
  expect(request.mock.calls[0][1]?.signal?.aborted).toBe(true);
  await act(async () => finish(empty()));
  expect((screen.getByRole('checkbox', { name: 'CAD' }) as HTMLInputElement).checked).toBe(true);
  request.mockResolvedValueOnce(empty());
  await act(async () => {
    fireEvent.focus(window);
  });
  expect(screen.queryByRole('checkbox')).toBeNull();
  expect(screen.getByRole('status').textContent).toMatch(/no tools/i);
});

it('retries failed loads and ignores an old chat update after switching', async () => {
  request.mockRejectedValueOnce(new Error()).mockResolvedValueOnce(grants());
  const view = render(<DesktopToolAccess conversationId="one" />);
  await screen.findByRole('alert');
  fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
  const checkbox = await screen.findByRole('checkbox');
  let finish!: (response: Response) => void;
  request
    .mockReturnValueOnce(
      new Promise((resolve) => {
        finish = resolve;
      }),
    )
    .mockResolvedValueOnce(empty());
  fireEvent.click(checkbox);
  view.rerender(<DesktopToolAccess conversationId="two" />);
  await act(async () => finish(grants()));
  expect(request.mock.calls[2][1]?.signal?.aborted).toBe(true);
  expect(screen.queryByRole('checkbox')).toBeNull();
});

it('lists company tools and retries a failed disconnect without stale results', async () => {
  bindDesktopLaunch('active');
  request.mockResolvedValueOnce(Response.json({ resource: null, tools: [] }));
  await act(async () => {
    render(<DesktopCompany />);
  });
  const resource = 'https://example.org/catalog';
  const notify = vi.fn();
  window.addEventListener(changed, notify);
  try {
    vi.mocked(invoke).mockResolvedValueOnce({ resource, tools: ['Inventory'] });
    fireEvent.change(screen.getByLabelText('Company route'), { target: { value: resource } });
    fireEvent.click(screen.getByRole('button', { name: 'Sign in with browser' }));
    expect(invoke).toHaveBeenCalledWith('desktop_connect_company', {
      resource,
      launchId: 'active',
    });
    expect(await screen.findByText('Inventory')).toBeTruthy();
    expect(notify).toHaveBeenCalledOnce();
    request.mockResolvedValueOnce(new Response(null, { status: 500 }));
    fireEvent.click(screen.getByRole('button', { name: 'Disconnect' }));
    await screen.findByRole('alert');
    expect(screen.queryByText('Inventory')).toBeNull();
    // A failed remote revoke still clears the local grant.
    expect(notify).toHaveBeenCalledTimes(2);
    request.mockResolvedValueOnce(new Response(null, { status: 204 }));
    fireEvent.click(screen.getByRole('button', { name: 'Retry disconnect' }));
    await screen.findByRole('button', { name: 'Sign in with browser' });
    expect(notify).toHaveBeenCalledTimes(3);
  } finally {
    window.removeEventListener(changed, notify);
  }
});
