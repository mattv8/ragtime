import { invoke } from '@tauri-apps/api/core';
import { bindDesktopLaunch } from '@/api/desktopTransport';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { apiFetch } from '@/api/client';
import { DesktopEngineering } from './DesktopEngineering';

vi.mock('@/api/client', () => ({ apiFetch: vi.fn() }));
vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }));

const request = vi.mocked(apiFetch);
const native = vi.mocked(invoke);
const ok = (result: unknown) => Response.json({ ok: true, result });
const vault = { vault: 'Parts', user: 'PDM user #1', identity: 'opaque' };
const id = '0123456789abcdef0123456789abcdef';
const click = async (name: string) => {
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name }));
  });
};
const expectPost = (route: string, data: unknown) => {
  expect(request).toHaveBeenLastCalledWith(
    `/desktop/engineering/${route}`,
    expect.objectContaining({
      method: 'POST',
      body: JSON.stringify(data),
    }),
  );
};

beforeEach(() => bindDesktopLaunch('active'));
afterEach(() => {
  bindDesktopLaunch(undefined);
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.resetAllMocks();
});

async function open(document: string | null = null, selected: typeof vault | null = null) {
  request.mockResolvedValueOnce(Response.json({ document, vault: selected }));
  await act(async () => {
    render(<DesktopEngineering />);
  });
  expect(request).toHaveBeenCalledTimes(1);
  expect(request.mock.calls[0][0]).toBe('/desktop/engineering/selection');
  expect(native).not.toHaveBeenCalled();
}

async function connect() {
  await open();
  request.mockResolvedValueOnce(ok({ vaults: [vault] }));
  await click('Check signed-in vaults');
  expectPost('execute', { operation: 'pdm.status', arguments: {} });
  expect(request).toHaveBeenCalledTimes(2);
  expect(
    screen.getByText(
      'Uses your signed-in account. PDM may show its own sign-in dialog. Check the account before connecting.',
    ),
  ).toBeTruthy();
  request.mockResolvedValueOnce(ok({ vault: 'Parts', user: 'sample-user' }));
  await click('Connect to vault');
  expectPost('vault', { vault: 'Parts', identity: 'opaque' });
  expect(screen.getByText(/sample-user/)).toBeTruthy();
  expect(screen.queryByText(/opaque/)).toBeNull();
}

it('scopes searches and reads to the explicit connection and clears on identity change', async () => {
  await connect();
  const ids = { document_id: 42, folder_id: 2 };
  request.mockResolvedValueOnce(ok({ items: [{ ...ids, name: 'Pin.sldprt', path: 'private' }] }));
  fireEvent.change(screen.getByRole('searchbox'), { target: { value: 'pin' } });
  await click('Search');
  expectPost('execute', { operation: 'pdm.search', arguments: { query: 'pin' } });
  for (const [action, operation] of [
    ['Look up', 'pdm.lookup'],
    ['References', 'pdm.references'],
  ]) {
    request.mockResolvedValueOnce(ok({ revision: 'SAMPLE-12' }));
    await click(action);
    expectPost('execute', { operation, arguments: ids });
    expect(screen.getByText(/SAMPLE-12/)).toBeTruthy();
  }
  request
    .mockResolvedValueOnce(ok({ vaults: [{ ...vault, identity: 'other' }] }))
    .mockResolvedValueOnce(ok({}));
  await act(async () => {
    fireEvent.focus(window);
  });
  expect(request).toHaveBeenLastCalledWith('/desktop/engineering/vault', { method: 'DELETE' });
  expect(screen.queryByText(/sample-user|SAMPLE-12|Pin.sldprt/)).toBeNull();
  expect(screen.queryByRole('searchbox')).toBeNull();
});

it('fails closed when periodic verification fails without exposing exceptions', async () => {
  vi.useFakeTimers();
  await connect();
  request.mockRejectedValueOnce(new Error('private')).mockResolvedValueOnce(ok({}));
  await act(async () => {
    await vi.advanceTimersByTimeAsync(15000);
  });
  expect(request).toHaveBeenLastCalledWith('/desktop/engineering/vault', { method: 'DELETE' });
  expect(screen.queryByText(/sample-user|private/)).toBeNull();
  expect(screen.getByRole('alert')).toBeTruthy();
});

async function selectPart() {
  await open();
  native.mockResolvedValueOnce({ ok: true, result: { file_name: 'Bolt.sldprt' } });
  await click('Choose part');
  expect(native).toHaveBeenCalledWith('desktop_pick_document', { launchId: 'active' });
}

it('shows only a generated PNG, revokes its URL and saves exports only on request', async () => {
  const revokeObjectURL = vi.fn();
  vi.stubGlobal('URL', { createObjectURL: vi.fn(() => 'blob:preview'), revokeObjectURL });
  await selectPart();
  request
    .mockResolvedValueOnce(ok({ artifact_id: id, file_name: 'Bolt.png' }))
    .mockResolvedValueOnce(new Response('png', { headers: { 'Content-Type': 'image/png' } }));
  await click('Preview');
  expect(request).toHaveBeenLastCalledWith(`/desktop/engineering/preview/${id}`);
  expect(screen.getByRole('img').getAttribute('src')).toBe('blob:preview');
  request.mockResolvedValueOnce(ok({ artifact_id: id, file_name: 'Bolt.step' }));
  await click('Export');
  expectPost('execute', { operation: 'model.export', arguments: { format: 'step' } });
  expect(revokeObjectURL).toHaveBeenCalledWith('blob:preview');
  expect(screen.queryByRole('img')).toBeNull();
  expect(native).toHaveBeenCalledTimes(1);
  native.mockResolvedValueOnce(true);
  await click('Save');
  expect(native).toHaveBeenLastCalledWith('desktop_save_artifact', { id, launchId: 'active' });
});

it('releases the active PNG on unmount', async () => {
  const revokeObjectURL = vi.fn();
  vi.stubGlobal('URL', { createObjectURL: () => 'blob:active', revokeObjectURL });
  await selectPart();
  request
    .mockResolvedValueOnce(ok({ artifact_id: id, file_name: 'Bolt.png' }))
    .mockResolvedValueOnce(new Response('png', { headers: { 'Content-Type': 'image/png' } }));
  await click('Preview');
  expect(revokeObjectURL).not.toHaveBeenCalled();
  cleanup();
  expect(revokeObjectURL).toHaveBeenCalledWith('blob:active');
});

it('rejects non-PNG previews and clears the previous summary', async () => {
  await selectPart();
  request
    .mockResolvedValueOnce(ok({ material: 'Steel' }))
    .mockResolvedValueOnce(ok({ artifact_id: id, file_name: 'Bolt.png' }))
    .mockResolvedValueOnce(
      new Response('<svg/>', { headers: { 'Content-Type': 'image/svg+xml' } }),
    );
  await click('Summary');
  expect(screen.getByText(/Steel/)).toBeTruthy();
  await click('Preview');
  expect(screen.queryByText(/Steel/)).toBeNull();
  expect(screen.queryByRole('img')).toBeNull();
  expect(screen.getByRole('alert')).toBeTruthy();
});

it('discards a late summary after revoking the part', async () => {
  await selectPart();
  let resolve!: (response: Response) => void;
  request
    .mockReturnValueOnce(
      new Promise((done) => {
        resolve = done;
      }),
    )
    .mockResolvedValueOnce(ok({}));
  await click('Summary');
  await click('Remove part');
  expect(request).toHaveBeenLastCalledWith('/desktop/engineering/document', { method: 'DELETE' });
  await act(async () => resolve(ok({ material: 'Steel' })));
  expect(screen.queryByText(/Steel|Bolt/)).toBeNull();
});

it('reports missing software without choosing a document', async () => {
  await open();
  request.mockResolvedValueOnce(
    Response.json({
      ok: false,
      error: { code: 'solidworks_not_installed', message: 'CAD missing' },
    }),
  );
  await click('Check SolidWorks');
  expectPost('execute', { operation: 'status', arguments: {} });
  expect(screen.getByRole('alert').textContent).toBe('CAD missing');
  expect(native).not.toHaveBeenCalled();
});

it('restores both grants without connecting and keeps results when verification is busy', async () => {
  await open('Gear.sldprt', vault);
  expect(screen.getByText('Gear.sldprt')).toBeTruthy();
  request.mockResolvedValueOnce(ok({ items: [{ document_id: 1, folder_id: 2, name: 'Wheel' }] }));
  fireEvent.change(screen.getByRole('searchbox'), { target: { value: 'wheel' } });
  await click('Search');
  request.mockResolvedValueOnce(
    Response.json({ ok: false, error: { code: 'host_busy', message: 'Busy' } }),
  );
  await act(async () => {
    fireEvent.focus(window);
  });
  expect(screen.getByText('Wheel')).toBeTruthy();
  expectPost('execute', { operation: 'pdm.status', arguments: {} });
});

it.each([
  ['Remove part', 'document'],
  ['Disconnect vault', 'vault'],
])('retries failed %s without keeping a usable grant', async (action, resource) => {
  await open(resource === 'document' ? 'Gear.sldprt' : null, resource === 'vault' ? vault : null);
  const changed = vi.fn();
  window.addEventListener('ragtime-desktop-tools-changed', changed, { once: true });
  request.mockRejectedValueOnce(new Error());
  await click(action);
  expect(screen.getByRole('alert')).toBeTruthy();
  expect(screen.queryByRole('searchbox')).toBeNull();
  expect(screen.queryByRole('button', { name: 'Summary' })).toBeNull();
  request.mockResolvedValueOnce(ok({}));
  await click('Retry removal');
  expect(request).toHaveBeenLastCalledWith(`/desktop/engineering/${resource}`, {
    method: 'DELETE',
  });
  expect(changed).toHaveBeenCalledOnce();
  expect(screen.queryByRole('alert')).toBeNull();
});

it('announces explicit CAD and PDM selections', async () => {
  const changed = vi.fn();
  window.addEventListener('ragtime-desktop-tools-changed', changed);
  try {
    await connect();
    native.mockResolvedValueOnce({ ok: true, result: { file_name: 'Bolt.sldprt' } });
    await click('Choose part');
    expect(changed).toHaveBeenCalledTimes(2);
  } finally {
    window.removeEventListener('ragtime-desktop-tools-changed', changed);
  }
});
