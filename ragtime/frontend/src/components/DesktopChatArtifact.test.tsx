import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { invoke } from '@tauri-apps/api/core';
import { bindDesktopLaunch } from '@/api/desktopTransport';
import { apiFetch } from '@/api/client';
import type { ToolCallEvent } from '@/types';
import DesktopChatArtifact from './DesktopChatArtifact';

vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }));
vi.mock('@/api/client', () => ({ apiFetch: vi.fn() }));

const id = '0123456789abcdef0123456789abcdef';
const result = {
  artifact_id: id,
  file_name: 'model.png',
  format: 'png',
  size_bytes: 42,
  sha256: 'b'.repeat(64),
};
const event: ToolCallEvent = {
  type: 'tool',
  channel: 'commentary',
  tool: 'desktop_cad_47813253bde96d34',
  input: { operation: 'model.preview', arguments: { view: 'front' } },
  output: JSON.stringify({ ok: true, result }),
};
const revoke = () =>
  act(() => {
    window.dispatchEvent(new Event('ragtime-desktop-tools-changed'));
  });
const preview = () =>
  new Response(new Uint8Array(42), { headers: { 'Content-Type': 'image/png' } });

beforeEach(() => {
  bindDesktopLaunch('active');
  vi.stubGlobal(
    'URL',
    class extends URL {
      static createObjectURL = vi.fn(() => 'blob:cad');
      static revokeObjectURL = vi.fn();
    },
  );
});

afterEach(() => {
  bindDesktopLaunch(undefined);
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.resetAllMocks();
});

it('previews only on request, saves by native ID and revokes on unmount', async () => {
  vi.mocked(apiFetch).mockResolvedValue(preview());
  vi.mocked(invoke).mockResolvedValue(true);
  const view = render(<DesktopChatArtifact event={event} />);
  expect(apiFetch).not.toHaveBeenCalled();
  expect(invoke).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button', { name: 'Preview model.png' }));
  expect((await screen.findByRole('img')).getAttribute('src')).toBe('blob:cad');
  expect(apiFetch).toHaveBeenCalledWith(
    `/desktop/engineering/preview/${id}`,
    expect.objectContaining({ signal: expect.any(AbortSignal) }),
  );
  fireEvent.click(screen.getByRole('button', { name: 'Save model.png' }));
  await screen.findByText('Saved.');
  expect(invoke).toHaveBeenCalledWith('desktop_save_artifact', { id, launchId: 'active' });
  view.unmount();
  expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:cad');
});

it('removes expired actions on a missing preview', async () => {
  vi.mocked(apiFetch).mockResolvedValue(new Response(null, { status: 404 }));
  render(<DesktopChatArtifact event={event} />);
  fireEvent.click(screen.getByRole('button', { name: 'Preview model.png' }));
  await screen.findByText(/expired/i);
  expect(screen.queryByRole('button')).toBeNull();
  expect(URL.createObjectURL).not.toHaveBeenCalled();
});

it('expires the preview after the service lifetime without a second read', async () => {
  vi.useFakeTimers();
  vi.mocked(apiFetch).mockResolvedValue(preview());
  const view = render(<DesktopChatArtifact event={event} timestamp={new Date().toISOString()} />);
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Preview model.png' }));
  });
  expect(screen.getByRole('img')).toBeDefined();
  act(() => {
    vi.advanceTimersByTime(15 * 60 * 1000);
  });
  expect(screen.getByText(/expired/i)).toBeDefined();
  expect(screen.queryByRole('img')).toBeNull();
  view.unmount();
  expect(URL.revokeObjectURL).toHaveBeenCalledTimes(1);
  expect(apiFetch).toHaveBeenCalledTimes(1);
});

it('never offers save for a historical export after expiry', () => {
  render(<DesktopChatArtifact event={event} timestamp="2020-01-01T00:00:00Z" />);
  expect(screen.queryByRole('button')).toBeNull();
  expect(invoke).not.toHaveBeenCalled();
});

it('ignores a pending preview after switching to a different artifact', async () => {
  let finish!: (response: Response) => void;
  vi.mocked(apiFetch).mockReturnValue(
    new Promise((resolve) => {
      finish = resolve;
    }),
  );
  const view = render(<DesktopChatArtifact event={event} />);
  fireEvent.click(screen.getByRole('button', { name: 'Preview model.png' }));
  view.rerender(
    <DesktopChatArtifact
      event={{
        ...event,
        output: JSON.stringify({ ok: true, result: { ...result, artifact_id: 'c'.repeat(32) } }),
      }}
    />,
  );
  await act(async () => finish(preview()));
  expect(URL.createObjectURL).not.toHaveBeenCalled();
  expect(vi.mocked(apiFetch).mock.calls[0][1]?.signal?.aborted).toBe(true);
});

it('drops a preview when native save reports expiry', async () => {
  vi.mocked(apiFetch).mockResolvedValue(preview());
  vi.mocked(invoke).mockRejectedValue('This export is no longer available');
  render(<DesktopChatArtifact event={event} />);
  fireEvent.click(screen.getByRole('button', { name: 'Preview model.png' }));
  await screen.findByRole('img');
  fireEvent.click(screen.getByRole('button', { name: 'Save model.png' }));
  await screen.findByText(/expired/i);
  expect(screen.queryByRole('img')).toBeNull();
  expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:cad');
});

it('invalidates a visible preview and ignores late saves when tools change', async () => {
  vi.mocked(apiFetch).mockResolvedValue(preview());
  let finish!: (saved: boolean) => void;
  vi.mocked(invoke).mockReturnValue(
    new Promise((resolve) => {
      finish = resolve;
    }),
  );
  render(<DesktopChatArtifact event={event} />);
  fireEvent.click(screen.getByRole('button', { name: 'Preview model.png' }));
  await screen.findByRole('img');
  fireEvent.click(screen.getByRole('button', { name: 'Save model.png' }));
  revoke();
  await act(async () => finish(true));
  expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:cad');
  expect(screen.queryByRole('img')).toBeNull();
  expect(screen.queryByRole('button')).toBeNull();
  expect(screen.queryByText('Saved.')).toBeNull();
});

it('ignores a preview which finishes after revocation', async () => {
  let finish!: (response: Response) => void;
  vi.mocked(apiFetch).mockReturnValue(
    new Promise((resolve) => {
      finish = resolve;
    }),
  );
  render(<DesktopChatArtifact event={event} />);
  fireEvent.click(screen.getByRole('button', { name: 'Preview model.png' }));
  revoke();
  await act(async () => finish(preview()));
  expect(URL.createObjectURL).not.toHaveBeenCalled();
  expect(screen.queryByRole('button')).toBeNull();
});

it.each([
  { tool: 'desktop_cad_123' },
  { tool: 'desktop_company_47813253bde96d34' },
  { input: { operation: 'model.summary' } },
  { output: JSON.stringify({ ok: false, result }) },
  { output: JSON.stringify({ ok: true, result: { ...result, artifact_id: '../bad' } }) },
  { output: JSON.stringify({ ok: true, result: { ...result, file_name: '../bad' } }) },
  { output: `\`\`\`json\n${event.output}\n\`\`\`` },
])('ignores untrusted output or unrelated tool %j', (override) => {
  render(<DesktopChatArtifact event={{ ...event, ...override }} />);
  expect(screen.queryByRole('button')).toBeNull();
  expect(invoke).not.toHaveBeenCalled();
  expect(apiFetch).not.toHaveBeenCalled();
});
