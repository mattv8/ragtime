import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { apiFetch } from '@/api/client';
import { DesktopMcpServers } from './DesktopMcpServers';

vi.mock('@/api/client', () => ({ apiFetch: vi.fn() }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }));
const request = vi.mocked(apiFetch);
afterEach(() => {
  request.mockResolvedValue(new Response(null, { status: 204 }));
  cleanup();
  vi.resetAllMocks();
});

it('requires a fresh test before saving an edited draft', async () => {
  request.mockResolvedValueOnce(Response.json([]));
  render(<DesktopMcpServers />);
  await screen.findByRole('button', { name: 'Add server' });
  fireEvent.click(screen.getByRole('button', { name: 'Add server' }));
  fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'Example' } });
  fireEvent.change(screen.getByLabelText('URL'), { target: { value: 'https://example.org/mcp' } });
  expect((screen.getByRole('button', { name: 'Save' }) as HTMLButtonElement).disabled).toBe(true);
  request.mockResolvedValueOnce(Response.json({ id: 'test-1', status: 'ready', tools: [] }));
  fireEvent.click(screen.getByRole('button', { name: 'Test connection' }));
  await waitFor(() =>
    expect((screen.getByRole('button', { name: 'Save' }) as HTMLButtonElement).disabled).toBe(
      false,
    ),
  );
  request.mockResolvedValueOnce(new Response(null, { status: 204 }));
  fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'Changed' } });
  expect((screen.getByRole('button', { name: 'Save' }) as HTMLButtonElement).disabled).toBe(true);
  await waitFor(() =>
    expect(request).toHaveBeenCalledWith(
      '/desktop/mcp/servers/test/test-1',
      expect.objectContaining({ method: 'DELETE' }),
    ),
  );
});

it('imports a local command as a draft without executing it', async () => {
  request.mockResolvedValueOnce(Response.json([]));
  render(<DesktopMcpServers />);
  fireEvent.click(await screen.findByRole('button', { name: 'Add server' }));
  fireEvent.change(screen.getByLabelText('Import JSON'), {
    target: { value: '{"name":"Local","command":"/bin/tool","args":["serve"]}' },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Import draft' }));
  expect((screen.getByLabelText('Command') as HTMLInputElement).value).toBe('/bin/tool');
  expect(request).toHaveBeenCalledTimes(1);
  expect(
    (screen.getByRole('button', { name: 'Test connection' }) as HTMLButtonElement).disabled,
  ).toBe(true);
});

it('cancels an operation returned after the draft was closed', async () => {
  let finish!: (response: Response) => void;
  request.mockResolvedValueOnce(Response.json([]));
  render(<DesktopMcpServers />);
  fireEvent.click(await screen.findByRole('button', { name: 'Add server' }));
  fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'Example' } });
  request.mockReturnValueOnce(
    new Promise((resolve) => {
      finish = resolve;
    }),
  );
  fireEvent.click(screen.getByRole('button', { name: 'Test connection' }));
  fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
  request.mockResolvedValueOnce(new Response(null, { status: 204 }));
  finish(Response.json({ id: 'late', status: 'testing' }));
  await waitFor(() =>
    expect(request).toHaveBeenCalledWith('/desktop/mcp/servers/test/late', { method: 'DELETE' }),
  );
  expect(screen.queryByRole('button', { name: 'Save' })).toBeNull();
});

it('saves only the ready receipt and invalidates an expired receipt', async () => {
  request.mockResolvedValueOnce(Response.json([]));
  render(<DesktopMcpServers />);
  fireEvent.click(await screen.findByRole('button', { name: 'Add server' }));
  fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'Example' } });
  request.mockResolvedValueOnce(Response.json({ id: 'receipt', status: 'ready', tools: [] }));
  fireEvent.click(screen.getByRole('button', { name: 'Test connection' }));
  await waitFor(() =>
    expect((screen.getByRole('button', { name: 'Save' }) as HTMLButtonElement).disabled).toBe(
      false,
    ),
  );
  request
    .mockResolvedValueOnce(new Response(null, { status: 410 }))
    .mockResolvedValueOnce(new Response(null, { status: 204 }));
  fireEvent.click(screen.getByRole('button', { name: 'Save' }));
  await screen.findByRole('alert');
  expect(request.mock.calls[2][0]).toBe('/desktop/mcp/servers');
  expect(JSON.parse(String(request.mock.calls[2][1]?.body))).toEqual({ test_id: 'receipt' });
  expect((screen.getByRole('button', { name: 'Save' }) as HTMLButtonElement).disabled).toBe(true);
});

it('omits unchanged credentials on edit and sends explicit clear values', async () => {
  request.mockResolvedValueOnce(
    Response.json([
      {
        id: 's1',
        name: 'Private',
        transport: 'streamable_http',
        url: 'https://example.org/mcp',
        args: [],
        auth_mode: 'headers',
        has_secrets: true,
        status: 'ready',
        tools: [],
      },
    ]),
  );
  render(<DesktopMcpServers />);
  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }));
  request.mockResolvedValueOnce(Response.json({ id: 'one', status: 'failed' }));
  fireEvent.click(screen.getByRole('button', { name: 'Test connection' }));
  await screen.findByRole('alert');
  const first = JSON.parse(String(request.mock.calls[1][1]?.body));
  expect(request.mock.calls[0][0]).toBe('/desktop/mcp/servers');
  expect(request.mock.calls[1][0]).toBe('/desktop/mcp/servers/test');
  expect(first.server_id).toBe('s1');
  expect(first.config).not.toHaveProperty('env');
  expect(first.config.auth).toEqual({ mode: 'headers' });
  request.mockResolvedValueOnce(new Response(null, { status: 204 }));
  fireEvent.change(screen.getByLabelText('Headers handling'), { target: { value: 'clear' } });
  request.mockResolvedValueOnce(Response.json({ id: 'two', status: 'failed' }));
  fireEvent.click(screen.getByRole('button', { name: 'Test connection' }));
  await waitFor(() => expect(request).toHaveBeenCalledTimes(4));
  expect(JSON.parse(String(request.mock.calls[3][1]?.body)).config.auth.headers).toEqual({});
});

it('discards typed credentials when connection identity changes', async () => {
  request.mockResolvedValueOnce(
    Response.json([
      {
        id: 's1',
        name: 'Private',
        transport: 'streamable_http',
        url: 'https://example.org/mcp',
        args: [],
        auth_mode: 'bearer',
        has_secrets: true,
        status: 'ready',
        tools: [],
      },
    ]),
  );
  render(<DesktopMcpServers />);
  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }));
  fireEvent.change(screen.getByLabelText('Token handling'), { target: { value: 'replace' } });
  fireEvent.change(screen.getByLabelText('Token'), { target: { value: 'secret' } });
  fireEvent.change(screen.getByLabelText('URL'), {
    target: { value: 'https://other.example/mcp' },
  });
  expect((screen.getByLabelText('Token') as HTMLInputElement).value).toBe('');
  request.mockResolvedValueOnce(Response.json({ id: 'three', status: 'failed' }));
  fireEvent.click(screen.getByRole('button', { name: 'Test connection' }));
  await screen.findByRole('alert');
  const body = JSON.parse(String(request.mock.calls[1][1]?.body));
  expect(JSON.stringify(body)).not.toContain('secret');
});

it('uses the edit receipt with PUT on the server route', async () => {
  request.mockResolvedValueOnce(
    Response.json([
      {
        id: 's1',
        name: 'Private',
        transport: 'streamable_http',
        url: 'https://example.org/mcp',
        args: [],
        auth_mode: 'none',
        has_secrets: false,
        status: 'ready',
        tools: [],
      },
    ]),
  );
  render(<DesktopMcpServers />);
  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }));
  request.mockResolvedValueOnce(Response.json({ id: 'receipt', status: 'ready', tools: [] }));
  fireEvent.click(screen.getByRole('button', { name: 'Test connection' }));
  await waitFor(() =>
    expect((screen.getByRole('button', { name: 'Save' }) as HTMLButtonElement).disabled).toBe(
      false,
    ),
  );
  request.mockResolvedValueOnce(Response.json({})).mockResolvedValueOnce(Response.json([]));
  fireEvent.click(screen.getByRole('button', { name: 'Save' }));
  await waitFor(() =>
    expect(request).toHaveBeenCalledWith(
      '/desktop/mcp/servers/s1',
      expect.objectContaining({
        method: 'PUT',
        body: JSON.stringify({ test_id: 'receipt' }),
      }),
    ),
  );
});

it('requires a command even after explicit local execution confirmation', async () => {
  request.mockResolvedValueOnce(Response.json([]));
  render(<DesktopMcpServers />);
  fireEvent.click(await screen.findByRole('button', { name: 'Add server' }));
  fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'Local' } });
  fireEvent.change(screen.getByLabelText('Transport'), { target: { value: 'stdio' } });
  fireEvent.click(screen.getByRole('checkbox', { name: /testing runs this command/i }));
  expect(
    (screen.getByRole('button', { name: 'Test connection' }) as HTMLButtonElement).disabled,
  ).toBe(true);
  expect((screen.getByLabelText('Command') as HTMLInputElement).placeholder).toContain(
    '/absolute/',
  );
});

it('rejects malformed imports without changing the existing draft', async () => {
  request.mockResolvedValueOnce(Response.json([]));
  render(<DesktopMcpServers />);
  fireEvent.click(await screen.findByRole('button', { name: 'Add server' }));
  fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'Original' } });
  fireEvent.change(screen.getByLabelText('Import JSON'), {
    target: { value: '{"name":"Broken","args":"bad","auth":{"mode":"bearer","token":2}}' },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Import draft' }));
  expect(screen.getByRole('alert')).toBeTruthy();
  expect((screen.getByLabelText('Name') as HTMLInputElement).value).toBe('Original');
});

it('retains credentials explicitly supplied by an import', async () => {
  request.mockResolvedValueOnce(Response.json([]));
  render(<DesktopMcpServers />);
  fireEvent.click(await screen.findByRole('button', { name: 'Add server' }));
  fireEvent.change(screen.getByLabelText('Import JSON'), {
    target: {
      value: JSON.stringify({
        name: 'Imported',
        transport: 'streamable_http',
        url: 'https://example.org/mcp',
        auth: { mode: 'bearer', token: 'imported-secret' },
      }),
    },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Import draft' }));
  expect((screen.getByLabelText('Token') as HTMLInputElement).value).toBe('imported-secret');
  expect((screen.getByLabelText('Import JSON') as HTMLTextAreaElement).value).toBe('');
  request.mockResolvedValueOnce(Response.json({ id: 'test', status: 'failed' }));
  fireEvent.click(screen.getByRole('button', { name: 'Test connection' }));
  await screen.findByRole('alert');
  expect(JSON.parse(String(request.mock.calls[1][1]?.body)).config.auth.token).toBe(
    'imported-secret',
  );
});

it('rejects blank credential replacement rather than silently retaining it', async () => {
  request.mockResolvedValueOnce(
    Response.json([
      {
        id: 's1',
        name: 'Private',
        transport: 'streamable_http',
        url: 'https://example.org/mcp',
        args: [],
        auth_mode: 'bearer',
        has_secrets: true,
        status: 'ready',
        tools: [],
      },
    ]),
  );
  render(<DesktopMcpServers />);
  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }));
  fireEvent.change(screen.getByLabelText('Token handling'), { target: { value: 'replace' } });
  fireEvent.click(screen.getByRole('button', { name: 'Test connection' }));
  expect(screen.getByRole('alert')).toBeTruthy();
  expect(request).toHaveBeenCalledTimes(1);
});

it('prevents adding a server while refresh start is pending', async () => {
  request.mockResolvedValueOnce(
    Response.json([
      {
        id: 's1',
        name: 'Private',
        transport: 'streamable_http',
        url: 'https://example.org/mcp',
        args: [],
        auth_mode: 'none',
        has_secrets: false,
        status: 'ready',
        tools: [],
      },
    ]),
  );
  render(<DesktopMcpServers />);
  request.mockReturnValueOnce(new Promise(() => {}));
  fireEvent.click(await screen.findByRole('button', { name: 'Refresh' }));
  expect((screen.getByRole('button', { name: 'Add server' }) as HTMLButtonElement).disabled).toBe(
    true,
  );
});

it('starts a fresh OAuth edit test without altering the saved connection first', async () => {
  request.mockResolvedValueOnce(
    Response.json([
      {
        id: 'oauth-id',
        name: 'OAuth',
        transport: 'streamable_http',
        url: 'https://example.org/mcp',
        args: [],
        auth_mode: 'oauth',
        has_secrets: true,
        status: 'ready',
        tools: [],
      },
    ]),
  );
  render(<DesktopMcpServers />);
  fireEvent.click(await screen.findByRole('button', { name: 'Reauthenticate' }));
  request.mockResolvedValueOnce(
    Response.json({
      id: 'fresh',
      status: 'sign_in',
      authorization_url: 'https://example.org/auth',
    }),
  );
  fireEvent.click(screen.getByRole('button', { name: 'Test connection' }));
  await screen.findByRole('button', { name: 'Open sign-in' });
  const body = JSON.parse(String(request.mock.calls[1][1]?.body));
  expect(body.server_id).toBe('oauth-id');
  expect(body.reauthorize).toBe(true);
  expect(request.mock.calls[1][0]).toBe('/desktop/mcp/servers/test');
  expect(request.mock.calls).toHaveLength(2);
});

it('does not offer unusable bearer clearing and directs users to None', async () => {
  request.mockResolvedValueOnce(
    Response.json([
      {
        id: 's1',
        name: 'Private',
        transport: 'streamable_http',
        url: 'https://example.org/mcp',
        args: [],
        auth_mode: 'bearer',
        has_secrets: true,
        status: 'ready',
        tools: [],
      },
    ]),
  );
  render(<DesktopMcpServers />);
  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }));
  expect(screen.queryByRole('option', { name: 'Clear' })).toBeNull();
  expect(screen.getByText(/select none to remove/i)).toBeTruthy();
});

it('wipes imported secrets on cancel and reopening', async () => {
  request.mockResolvedValueOnce(Response.json([]));
  render(<DesktopMcpServers />);
  fireEvent.click(await screen.findByRole('button', { name: 'Add server' }));
  fireEvent.change(screen.getByLabelText('Import JSON'), { target: { value: 'private' } });
  fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
  fireEvent.click(screen.getByRole('button', { name: 'Add server' }));
  expect((screen.getByLabelText('Import JSON') as HTMLTextAreaElement).value).toBe('');
});

it('rejects non-string import enum values', async () => {
  request.mockResolvedValueOnce(Response.json([]));
  render(<DesktopMcpServers />);
  fireEvent.click(await screen.findByRole('button', { name: 'Add server' }));
  fireEvent.change(screen.getByLabelText('Import JSON'), {
    target: { value: '{"name":"Broken","transport":["stdio"]}' },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Import draft' }));
  expect(screen.getByRole('alert')).toBeTruthy();
  fireEvent.change(screen.getByLabelText('Import JSON'), {
    target: { value: '{"name":"Broken","auth":{"mode":["oauth"]}}' },
  });
  fireEvent.click(screen.getByRole('button', { name: 'Import draft' }));
  expect(screen.getByRole('alert')).toBeTruthy();
});

it('reconciles completed refreshes before allowing a new operation', async () => {
  const server = {
    id: 's1',
    name: 'Remote',
    transport: 'streamable_http',
    url: 'https://example.org/mcp',
    args: [],
    auth_mode: 'none',
    has_secrets: false,
    status: 'ready',
    tools: [],
  };
  request.mockResolvedValueOnce(Response.json([server]));
  render(<DesktopMcpServers />);
  const notify = vi.fn();
  window.addEventListener('ragtime-desktop-tools-changed', notify);
  request
    .mockResolvedValueOnce(Response.json({ id: 'refresh', status: 'testing' }))
    .mockResolvedValueOnce(Response.json({ id: 'refresh', status: 'ready', tools: [] }))
    .mockResolvedValueOnce(Response.json([server]));
  fireEvent.click(await screen.findByRole('button', { name: 'Refresh' }));
  await waitFor(() => expect(notify).toHaveBeenCalledOnce(), { timeout: 3000 });
  expect(request).toHaveBeenCalledWith('/desktop/mcp/servers/test/refresh', undefined);
  expect((screen.getByRole('button', { name: 'Add server' }) as HTMLButtonElement).disabled).toBe(
    false,
  );
  window.removeEventListener('ragtime-desktop-tools-changed', notify);
});

it('holds refresh pending through polling and reconciles after cancellation', async () => {
  const server = {
    id: 's1',
    name: 'Remote',
    transport: 'streamable_http',
    url: 'https://example.org/mcp',
    args: [],
    auth_mode: 'none',
    has_secrets: false,
    status: 'ready',
    tools: [],
  };
  request.mockResolvedValueOnce(Response.json([server]));
  render(<DesktopMcpServers />);
  request.mockResolvedValueOnce(Response.json({ id: 'refresh', status: 'testing' }));
  fireEvent.click(await screen.findByRole('button', { name: 'Refresh' }));
  const cancel = await screen.findByRole('button', { name: 'Cancel' });
  expect((screen.getByRole('button', { name: 'Add server' }) as HTMLButtonElement).disabled).toBe(
    true,
  );
  let finish!: (response: Response) => void;
  request.mockReturnValueOnce(
    new Promise((resolve) => {
      finish = resolve;
    }),
  );
  const notify = vi.fn();
  window.addEventListener('ragtime-desktop-tools-changed', notify);
  fireEvent.click(cancel);
  expect((screen.getByRole('button', { name: 'Add server' }) as HTMLButtonElement).disabled).toBe(
    true,
  );
  request.mockResolvedValueOnce(Response.json([server]));
  finish(new Response(null, { status: 404 }));
  await waitFor(() => expect(notify).toHaveBeenCalledOnce());
  expect(request).toHaveBeenCalledWith('/desktop/mcp/servers', undefined);
  expect((screen.getByRole('button', { name: 'Add server' }) as HTMLButtonElement).disabled).toBe(
    false,
  );
  window.removeEventListener('ragtime-desktop-tools-changed', notify);
});

it('notifies grants after deleting a refresh receipt received after unmount', async () => {
  const server = {
    id: 's1',
    name: 'Remote',
    transport: 'streamable_http',
    url: 'https://example.org/mcp',
    args: [],
    auth_mode: 'none',
    has_secrets: false,
    status: 'ready',
    tools: [],
  };
  request.mockResolvedValueOnce(Response.json([server]));
  const view = render(<DesktopMcpServers />);
  let finishStart!: (response: Response) => void;
  let finishDelete!: (response: Response) => void;
  request.mockReturnValueOnce(
    new Promise((resolve) => {
      finishStart = resolve;
    }),
  );
  fireEvent.click(await screen.findByRole('button', { name: 'Refresh' }));
  const notify = vi.fn();
  window.addEventListener('ragtime-desktop-tools-changed', notify);
  view.unmount();
  request.mockReturnValueOnce(
    new Promise((resolve) => {
      finishDelete = resolve;
    }),
  );
  finishStart(Response.json({ id: 'late-refresh', status: 'ready' }));
  await waitFor(() =>
    expect(request).toHaveBeenCalledWith('/desktop/mcp/servers/test/late-refresh', {
      method: 'DELETE',
    }),
  );
  expect(notify).not.toHaveBeenCalled();
  finishDelete(new Response(null, { status: 404 }));
  await waitFor(() => expect(notify).toHaveBeenCalledOnce());
  window.removeEventListener('ragtime-desktop-tools-changed', notify);
});

it('disables cancellation while a terminal refresh is reconciling', async () => {
  const server = {
    id: 's1',
    name: 'Remote',
    transport: 'streamable_http',
    url: 'https://example.org/mcp',
    args: [],
    auth_mode: 'none',
    has_secrets: false,
    status: 'ready',
    tools: [],
  };
  request.mockResolvedValueOnce(Response.json([server]));
  render(<DesktopMcpServers />);
  let finishLoad!: (response: Response) => void;
  request
    .mockResolvedValueOnce(Response.json({ id: 'done', status: 'ready', tools: [] }))
    .mockReturnValueOnce(
      new Promise((resolve) => {
        finishLoad = resolve;
      }),
    );
  fireEvent.click(await screen.findByRole('button', { name: 'Refresh' }));
  await waitFor(() => expect(request).toHaveBeenCalledTimes(3));
  expect((screen.getByRole('button', { name: 'Cancel' }) as HTMLButtonElement).disabled).toBe(true);
  expect((screen.getByRole('button', { name: 'Add server' }) as HTMLButtonElement).disabled).toBe(
    true,
  );
  finishLoad(Response.json([server]));
  await waitFor(() =>
    expect((screen.getByRole('button', { name: 'Add server' }) as HTMLButtonElement).disabled).toBe(
      false,
    ),
  );
});

const localServer = {
  id: 'local-1',
  name: 'Local tools',
  transport: 'stdio',
  command: '/opt/tools/serve',
  args: ['--secret-flag'],
  cwd: '/opt/tools',
  auth_mode: 'none',
  has_secrets: false,
  status: 'ready',
  tools: [],
};

it('labels status and transport without showing local arguments in collapsed rows', async () => {
  request.mockResolvedValueOnce(Response.json([localServer]));
  render(<DesktopMcpServers />);
  const article = await screen.findByText('Local tools');
  const card = article.closest('article') as HTMLElement;
  const badge = within(card).getByText('Ready');
  expect(badge.className).toContain('mcp-status-badge');
  expect(badge.getAttribute('data-mcp-status')).toBe('ready');
  expect(within(card).getByText('Local command (stdio)')).toBeTruthy();
  expect(card.textContent).not.toContain('·');
  expect(card.textContent).not.toContain('stdio ·');
  expect(card.textContent).not.toContain('--secret-flag');
});

it('uses readable transport labels for HTTP and legacy SSE servers', async () => {
  request.mockResolvedValueOnce(
    Response.json([
      {
        ...localServer,
        id: 'h',
        name: 'Remote',
        transport: 'streamable_http',
        url: 'https://x.example/mcp',
        command: undefined,
      },
      {
        ...localServer,
        id: 's',
        name: 'Legacy',
        transport: 'sse',
        url: 'https://y.example/sse',
        command: undefined,
      },
    ]),
  );
  render(<DesktopMcpServers />);
  const remote = (await screen.findByText('Remote')).closest('article') as HTMLElement;
  const legacy = screen.getByText('Legacy').closest('article') as HTMLElement;
  expect(within(remote).getByText('Streamable HTTP')).toBeTruthy();
  expect(within(legacy).getByText('Legacy SSE')).toBeTruthy();
  expect(document.body.textContent).not.toContain('streamable_http');
});

it('removes a server only after inline confirmation and never calls window.confirm', async () => {
  const native = vi.spyOn(window, 'confirm');
  request.mockResolvedValueOnce(Response.json([localServer]));
  render(<DesktopMcpServers />);
  fireEvent.click(await screen.findByRole('button', { name: 'Remove' }));
  expect(request).toHaveBeenCalledTimes(1);
  fireEvent.click(screen.getByRole('button', { name: 'Cancel removal' }));
  expect(screen.getByRole('button', { name: 'Remove' })).toBeTruthy();
  expect(request).toHaveBeenCalledTimes(1);
  fireEvent.click(screen.getByRole('button', { name: 'Remove' }));
  request
    .mockResolvedValueOnce(new Response(null, { status: 204 }))
    .mockResolvedValueOnce(Response.json([]));
  fireEvent.click(screen.getByRole('button', { name: 'Confirm remove' }));
  await waitFor(() =>
    expect(request).toHaveBeenCalledWith(
      '/desktop/mcp/servers/local-1',
      expect.objectContaining({ method: 'DELETE' }),
    ),
  );
  expect(native).not.toHaveBeenCalled();
  native.mockRestore();
});

it('confirms a local command refresh inline before starting the test', async () => {
  const native = vi.spyOn(window, 'confirm');
  request.mockResolvedValueOnce(Response.json([localServer]));
  render(<DesktopMcpServers />);
  fireEvent.click(await screen.findByRole('button', { name: 'Refresh' }));
  expect(request).toHaveBeenCalledTimes(1);
  fireEvent.click(screen.getByRole('button', { name: 'Cancel refresh' }));
  expect(request).toHaveBeenCalledTimes(1);
  fireEvent.click(screen.getByRole('button', { name: 'Refresh' }));
  request.mockResolvedValueOnce(Response.json({ id: 'local-refresh', status: 'testing' }));
  fireEvent.click(screen.getByRole('button', { name: 'Confirm refresh' }));
  await waitFor(() =>
    expect(request).toHaveBeenCalledWith(
      '/desktop/mcp/servers/local-1/refresh',
      expect.objectContaining({ method: 'POST' }),
    ),
  );
  expect(native).not.toHaveBeenCalled();
  native.mockRestore();
});

it('labels every server status in words and marks the badge with its state', async () => {
  request.mockResolvedValueOnce(
    Response.json([
      { ...localServer, id: 'a', name: 'Waiting', status: 'sign_in' },
      { ...localServer, id: 'b', name: 'Broken', status: 'failed' },
    ]),
  );
  render(<DesktopMcpServers />);
  const waiting = (await screen.findByText('Waiting')).closest('article') as HTMLElement;
  const broken = screen.getByText('Broken').closest('article') as HTMLElement;
  expect(within(waiting).getByText('Sign in required').getAttribute('data-mcp-status')).toBe(
    'sign_in',
  );
  expect(within(broken).getByText('Failed').getAttribute('data-mcp-status')).toBe('failed');
  expect(document.body.textContent).not.toContain('sign_in');
});

async function runTest(result: unknown) {
  request.mockResolvedValueOnce(Response.json([]));
  render(<DesktopMcpServers />);
  fireEvent.click(await screen.findByRole('button', { name: 'Add server' }));
  fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'Example' } });
  request.mockResolvedValueOnce(Response.json(result));
  fireEvent.click(screen.getByRole('button', { name: 'Test connection' }));
}

it('explains a ready test in plain language', async () => {
  await runTest({ id: 'ok', status: 'ready', tools: [] });
  expect(await screen.findByText('Connection works. Review the tools and save.')).toBeTruthy();
});

it('asks the user to finish sign-in in plain language', async () => {
  await runTest({ id: 'sign', status: 'sign_in', authorization_url: 'https://example.org/auth' });
  expect(await screen.findByText('Finish sign-in in your browser.')).toBeTruthy();
});

it('shows the redacted failure reason when the test returns one', async () => {
  await runTest({ id: 'bad', status: 'failed', error: 'Server rejected the token.' });
  expect((await screen.findByRole('alert')).textContent).toBe('Server rejected the token.');
});

it('falls back to a generic failure message when no reason is returned', async () => {
  await runTest({ id: 'bad', status: 'failed' });
  expect((await screen.findByRole('alert')).textContent).toBe(
    'Test failed. Check your configuration and try again.',
  );
});

it('renders a refresh outcome inside the server that was refreshed', async () => {
  const server = {
    id: 's1',
    name: 'Remote',
    transport: 'streamable_http',
    url: 'https://example.org/mcp',
    args: [],
    auth_mode: 'none',
    has_secrets: false,
    status: 'ready',
    tools: [],
  };
  request
    .mockResolvedValueOnce(Response.json([server]))
    .mockResolvedValueOnce(
      Response.json({
        id: 'refresh-failed',
        status: 'failed',
        error: 'Server rejected the token.',
      }),
    )
    .mockResolvedValueOnce(Response.json([server]));
  render(<DesktopMcpServers />);
  fireEvent.click(await screen.findByRole('button', { name: 'Refresh' }));

  const card = document.querySelector('[data-mcp-server="s1"]') as HTMLElement;
  expect(await within(card).findByText('Server rejected the token.')).toBeTruthy();
  expect(screen.getAllByRole('alert')).toHaveLength(1);
});

it('moves focus into the removal prompt and back to Remove when cancelled', async () => {
  request.mockResolvedValueOnce(Response.json([localServer]));
  render(<DesktopMcpServers />);
  fireEvent.click(await screen.findByRole('button', { name: 'Remove' }));

  const prompt = screen.getByText('Remove this server?');
  const confirm = screen.getByRole('button', { name: 'Confirm remove' });
  expect(confirm.className).toContain('btn-danger');
  expect(confirm.getAttribute('aria-describedby')).toBe(prompt.id);
  expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Cancel removal' }));

  fireEvent.click(screen.getByRole('button', { name: 'Cancel removal' }));
  expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Remove' }));
});

it('moves focus to Add server after a confirmed removal', async () => {
  request.mockResolvedValueOnce(Response.json([localServer]));
  render(<DesktopMcpServers />);
  fireEvent.click(await screen.findByRole('button', { name: 'Remove' }));
  request
    .mockResolvedValueOnce(new Response(null, { status: 204 }))
    .mockResolvedValueOnce(Response.json([]));
  fireEvent.click(screen.getByRole('button', { name: 'Confirm remove' }));

  await waitFor(() =>
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Add server' })),
  );
});

it('moves focus into the local refresh prompt and back to Refresh when cancelled', async () => {
  request.mockResolvedValueOnce(Response.json([localServer]));
  render(<DesktopMcpServers />);
  fireEvent.click(await screen.findByRole('button', { name: 'Refresh' }));

  const prompt = screen.getByText(/to refresh Local tools\?/);
  const confirm = screen.getByRole('button', { name: 'Confirm refresh' });
  expect(confirm.getAttribute('aria-describedby')).toBe(prompt.id);
  expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Cancel refresh' }));

  fireEvent.click(screen.getByRole('button', { name: 'Cancel refresh' }));
  expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Refresh' }));
});

it('uses one transport label set for the select and the server list', async () => {
  request.mockResolvedValueOnce(Response.json([]));
  render(<DesktopMcpServers />);
  fireEvent.click(await screen.findByRole('button', { name: 'Add server' }));
  const select = screen.getByLabelText('Transport');
  expect(within(select).getByRole('option', { name: 'Streamable HTTP' })).toBeTruthy();
  expect(within(select).getByRole('option', { name: 'Legacy SSE' })).toBeTruthy();
  expect(within(select).getByRole('option', { name: 'Local command (stdio)' })).toBeTruthy();
});

it('links the command help text to the command input', async () => {
  request.mockResolvedValueOnce(Response.json([]));
  render(<DesktopMcpServers />);
  fireEvent.click(await screen.findByRole('button', { name: 'Add server' }));
  fireEvent.change(screen.getByLabelText('Transport'), { target: { value: 'stdio' } });

  const command = screen.getByLabelText('Command');
  const help = document.getElementById(command.getAttribute('aria-describedby') ?? '');
  expect(help?.textContent).toContain('PATH lookup');
});

it('keeps JSON import under its own disclosure and the test actions in one row', async () => {
  request.mockResolvedValueOnce(Response.json([]));
  render(<DesktopMcpServers />);
  fireEvent.click(await screen.findByRole('button', { name: 'Add server' }));

  const summary = screen.getByText('Import from JSON');
  expect(summary.tagName).toBe('SUMMARY');
  expect(summary.closest('details')?.id).toBe('desktop-mcp-import-json');

  const row = screen.getByRole('button', { name: 'Save' }).parentElement as HTMLElement;
  expect(row.className).toContain('mcp-server-actions');
  expect(within(row).getByRole('button', { name: 'Test connection' })).toBeTruthy();
  expect(within(row).getByRole('button', { name: 'Cancel' })).toBeTruthy();
});
