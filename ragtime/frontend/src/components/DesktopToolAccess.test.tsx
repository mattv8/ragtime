import { bindDesktopLaunch } from '@/api/desktopTransport';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { apiFetch } from '@/api/client';
import { DesktopToolAccess } from './DesktopToolAccess';

vi.mock('@/api/client', () => ({ apiFetch: vi.fn() }));
const request = vi.mocked(apiFetch);
const grants = () => Response.json({ options: { cad: 'CAD' }, selected: ['cad'] });
const empty = () => Response.json({ options: {}, selected: [] });
const changed = 'ragtime-desktop-tools-changed';
it('groups MCP grants by source without changing local selections', async () => {
  request.mockResolvedValueOnce(
    Response.json({
      options: { cad: 'CAD', 'mcp:one:search': 'Search' },
      selected: ['cad'],
      sources: { 'mcp:one:search': 'Inventory' },
    }),
  );
  render(<DesktopToolAccess conversationId="one" />);
  expect(await screen.findByRole('group', { name: 'MCP: Inventory' })).toBeTruthy();
  request.mockResolvedValueOnce(
    Response.json({
      options: { cad: 'CAD', 'mcp:one:search': 'Search' },
      selected: ['cad', 'mcp:one:search'],
      sources: { 'mcp:one:search': 'Inventory' },
    }),
  );
  fireEvent.click(screen.getByRole('checkbox', { name: 'Search' }));
  expect(JSON.parse(String(request.mock.calls[1][1]?.body))).toEqual({
    ids: ['cad', 'mcp:one:search'],
  });
});

it('sends the catalog revision with the complete MCP selection and reloads after a stale rejection', async () => {
  request.mockResolvedValueOnce(
    Response.json({
      options: { cad: 'CAD', 'mcp:one:a': 'Search', 'mcp:one:b': 'Read' },
      selected: ['cad', 'mcp:one:a'],
      sources: { 'mcp:one:a': 'Inventory', 'mcp:one:b': 'Inventory' },
      mcp_revision: 12,
    }),
  );
  render(<DesktopToolAccess conversationId="one" />);
  const read = await screen.findByRole('checkbox', { name: 'Read' });
  request.mockResolvedValueOnce(new Response(null, { status: 409 }));
  fireEvent.click(read);
  expect(JSON.parse(String(request.mock.calls[1][1]?.body))).toEqual({
    ids: ['cad', 'mcp:one:a', 'mcp:one:b'],
    mcp_revision: 12,
  });
  expect((await screen.findByRole('alert')).textContent).toMatch(/changed.*reload/i);
  request.mockResolvedValueOnce(
    Response.json({
      options: { cad: 'CAD', 'mcp:one:b': 'Read' },
      selected: ['cad'],
      sources: { 'mcp:one:b': 'Inventory' },
      mcp_revision: 13,
    }),
  );
  fireEvent.click(screen.getByRole('button', { name: /reload/i }));
  expect(
    ((await screen.findByRole('checkbox', { name: 'Read' })) as HTMLInputElement).checked,
  ).toBe(false);
  expect(request).toHaveBeenCalledTimes(3);
  expect(request.mock.calls[2][1]?.method).toBeUndefined();
});

it('keeps servers with duplicate names separate from each other and local grants', async () => {
  request.mockResolvedValueOnce(
    Response.json({
      options: { cad: 'CAD', 'mcp:one:a': 'A', 'mcp:two:b': 'B' },
      selected: [],
      sources: { 'mcp:one:a': 'Local tools', 'mcp:two:b': 'Local tools' },
      mcp_revision: 1,
    }),
  );
  const view = render(<DesktopToolAccess conversationId="one" />);
  await screen.findByRole('checkbox', { name: 'A' });
  expect(view.container.querySelectorAll('fieldset')).toHaveLength(3);
  expect(view.container.querySelector('[data-desktop-tool-source="one"]')).toBeTruthy();
  expect(view.container.querySelector('[data-desktop-tool-source="two"]')).toBeTruthy();
  expect(screen.getByText(/server.*arguments/i)).toBeTruthy();
});

it('groups MCP tool names containing newlines under their server', async () => {
  request.mockResolvedValueOnce(
    Response.json({
      options: { 'mcp:one:line\nbreak': 'Multiline' },
      selected: [],
      sources: { 'mcp:one:line\nbreak': 'Remote' },
    }),
  );
  const view = render(<DesktopToolAccess conversationId="one" />);
  await screen.findByRole('checkbox', { name: 'Multiline' });
  expect(view.container.querySelector('[data-desktop-tool-source="one"]')).toBeTruthy();
});

it('identifies a remote server named Local tools even without local options', async () => {
  request.mockResolvedValueOnce(
    Response.json({
      options: { 'mcp:server:a': 'A' },
      selected: [],
      sources: { 'mcp:server:a': 'Local tools' },
    }),
  );
  render(<DesktopToolAccess conversationId="one" />);
  expect(await screen.findByRole('group', { name: 'MCP: Local tools' })).toBeTruthy();
});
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
