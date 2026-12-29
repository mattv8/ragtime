import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { apiFetch } from '@/api/client';
import { DesktopConnections } from './DesktopConnections';

vi.mock('@/api/client', () => ({ apiFetch: vi.fn() }));
const request = vi.mocked(apiFetch);
const base = '/desktop/connections';
const saved = { id: 'a', name: 'Stock', kind: 'postgres', host: 'db.test', table: 'items' };
const change = (label: string, value: string) =>
  fireEvent.change(screen.getByLabelText(label), { target: { value } });
const button = (name: string) => screen.getByRole('button', { name }) as HTMLButtonElement;
const click = async (name: string) => {
  await act(async () => {
    fireEvent.click(button(name));
  });
};

async function open(items = [saved]) {
  request.mockResolvedValueOnce(Response.json(items));
  await act(async () => {
    render(<DesktopConnections />);
  });
  expect(request).toHaveBeenCalledWith(base);
}

function expectPost(path: string, body: unknown) {
  const [url, options] = request.mock.calls[request.mock.calls.length - 1];
  expect(url).toBe(base + path);
  expect(options?.method).toBe('POST');
  expect(JSON.parse(String(options?.body))).toEqual(body);
}

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

it('saves only the last verified settings and clears credentials', async () => {
  await open([]);
  change('Name', 'Stock');
  change('Host', 'db.test');
  change('Port', '5432');
  change('Username', 'reader');
  change('Database', 'inventory');
  change('Table', 'items');
  change('Password', 'sample');
  const data = {
    kind: 'postgres',
    name: 'Stock',
    host: 'db.test',
    port: 5432,
    username: 'reader',
    database: 'inventory',
    table: 'items',
    password: 'sample',
  };
  expect(button('Save connection').disabled).toBe(true);
  request.mockResolvedValueOnce(Response.json({ ok: true }));
  await click('Test connection');
  expectPost('/test', data);
  expect(button('Save connection').disabled).toBe(false);
  change('Table', 'other');
  expect(button('Save connection').disabled).toBe(true);
  request.mockResolvedValueOnce(Response.json({ ok: false }));
  await click('Test connection');
  expect(screen.getByRole('alert')).toBeTruthy();
  expect(button('Save connection').disabled).toBe(true);
  change('Table', 'items');
  request.mockResolvedValueOnce(Response.json({ ok: true }));
  await click('Test connection');
  request.mockResolvedValueOnce(Response.json(saved));
  const changed = vi.fn();
  window.addEventListener('ragtime-desktop-tools-changed', changed, { once: true });
  await click('Save connection');
  expect(changed).toHaveBeenCalledOnce();
  expectPost('', data);
  expect(button('Read Stock')).toBeTruthy();
  expect((screen.getByLabelText('Password') as HTMLInputElement).value).toBe('');
});

it('drops secrets on destination changes and sends only applicable Odoo fields', async () => {
  await open();
  change('Password', 'sample');
  change('Host', 'db.test');
  expect((screen.getByLabelText('Password') as HTMLInputElement).value).toBe('');
  change('Password', 'sample');
  change('Type', 'http');
  expect((screen.getByLabelText('Bearer token (optional)') as HTMLInputElement).value).toBe('');
  change('Type', 'odoo');
  change('Name', 'Orders');
  change('Host', 'erp.test');
  change('Port', '22');
  change('Username', 'reader');
  change('Password', 'sample');
  const key = `SHA256:${'a'.repeat(43)}`;
  change('SSH host key', key);
  change('Database', 'orders');
  change('Executable path', '/bin/odoo');
  change('Odoo user ID', '1');
  await click('Test connection');
  expect(request).toHaveBeenCalledTimes(1);
  change('Odoo user ID', '2');
  request.mockResolvedValueOnce(Response.json({ ok: true }));
  await click('Test connection');
  expectPost('/test', {
    kind: 'odoo',
    name: 'Orders',
    host: 'erp.test',
    port: 22,
    username: 'reader',
    password: 'sample',
    host_key: key,
    database: 'orders',
    path: '/bin/odoo',
    odoo_user_id: 2,
  });
});

it.each([
  ['postgres', { limit: 10 }],
  ['mysql', { limit: 10 }],
  ['mssql', { limit: 10 }],
  ['http', {}],
  ['ssh', { command: 'hostname' }],
  ['odoo', { model: 'res.users', fields: ['id'], query: '', limit: 1 }],
] as const)('uses a fixed %s read and displays only text', async (kind, body) => {
  await open([{ ...saved, kind }]);
  request.mockResolvedValueOnce(Response.json({ value: '<b>test</b>' }));
  await click('Read Stock');
  expectPost('/a/read', body);
  expect(screen.getByText(/<b>test<\/b>/).tagName).toBe('PRE');
});

it('discards late reads after switching connections and removing one', async () => {
  await open([saved, { ...saved, id: 'b', name: 'Sales' }]);
  let finish!: (response: Response) => void;
  request.mockReturnValueOnce(
    new Promise((resolve) => {
      finish = resolve;
    }),
  );
  await click('Read Stock');
  request.mockResolvedValueOnce(Response.json({ value: 'current' }));
  await click('Read Sales');
  expect(screen.getByText(/current/)).toBeTruthy();
  request.mockResolvedValueOnce(Response.json(null));
  const changed = vi.fn();
  window.addEventListener('ragtime-desktop-tools-changed', changed, { once: true });
  await click('Remove Sales');
  expect(changed).toHaveBeenCalledOnce();
  expect(request).toHaveBeenLastCalledWith(`${base}/b`, { method: 'DELETE' });
  await act(async () => finish(Response.json({ value: 'stale' })));
  expect(screen.queryByText(/current|stale|Sales/)).toBeNull();
});
