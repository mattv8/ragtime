// @vitest-environment node
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { invoke, isTauri } from '@tauri-apps/api/core';
import { sessionLifecycle } from '@/auth/sessionLifecycle';
import { api, apiFetch, getResponseAuthContext } from './client';
import {
  beginDesktopActivation,
  bindDesktopLaunch,
  desktopEventSource,
  desktopFetch,
  isDesktop,
} from './desktopTransport';

vi.mock('@tauri-apps/api/core', () => ({
  invoke: vi.fn(),
  isTauri: vi.fn(() => true),
  Channel: class {
    onmessage?: (event: unknown) => void;
  },
}));

beforeEach(() => bindDesktopLaunch('active'));

afterEach(() => {
  bindDesktopLaunch(undefined);
  vi.restoreAllMocks();
  vi.resetAllMocks();
});

it('never submits an old write after activation switches or accepts a late old response', async () => {
  bindDesktopLaunch('older');
  const gate = beginDesktopActivation();
  const write = desktopFetch('/auth/me', { method: 'PATCH', body: '{}' });
  bindDesktopLaunch('newer');
  gate(true);
  await expect(write).rejects.toMatchObject({ name: 'AbortError', retiredLaunch: true });
  expect(invoke).not.toHaveBeenCalled();
  const native = bridge();
  const read = desktopFetch('/auth/me');
  expect(native.args.request).toMatchObject({ launchId: 'newer' });
  bindDesktopLaunch('third');
  native.send({ kind: 'head', status: 200 });
  await expect(read).rejects.toMatchObject({ name: 'AbortError' });
  expect(vi.mocked(invoke).mock.calls.filter(([cmd]) => cmd === 'desktop_request')).toHaveLength(1);
});

function bridge() {
  let fail!: (reason: Error) => void;
  const pending = new Promise<never>((_, reject) => {
    fail = reject;
  });
  vi.mocked(invoke).mockReturnValueOnce(pending).mockResolvedValue(undefined);
  return {
    fail,
    get args() {
      return vi.mocked(invoke).mock.calls[0][1] as {
        request: { id: string; contentType?: string; body?: string };
        events: { onmessage: (event: unknown) => void };
      };
    },
    send(event: unknown) {
      this.args.events.onmessage(event);
    },
  };
}

it('holds pending startup requests until native confirmation and drops them on failure', async () => {
  const first = beginDesktopActivation();
  const mutation = desktopFetch('/indexes/conversations', { method: 'POST' });
  expect(invoke).not.toHaveBeenCalled();
  first(false);
  await expect(mutation).rejects.toMatchObject({ name: 'AbortError' });
  const second = beginDesktopActivation();
  const native = bridge();
  const load = desktopFetch('/indexes/conversations');
  expect(invoke).not.toHaveBeenCalled();
  first(true);
  expect(invoke).not.toHaveBeenCalled();
  second(true);
  await vi.waitFor(() => expect(invoke).toHaveBeenCalledTimes(1));
  native.send({ kind: 'head', status: 200 });
  native.send({ kind: 'end' });
  expect((await load).ok).toBe(true);
});

it('keeps auth provenance without expiring the browser session or forwarding credentials', async () => {
  const native = bridge();
  const expire = vi.spyOn(sessionLifecycle, 'expire');
  expect(isDesktop()).toBe(true);
  expect(isTauri).toHaveBeenCalled();
  const result = apiFetch('/health?check=1', {
    credentials: 'include',
    headers: { Authorization: 'ignored', Cookie: 'ignored' },
  });
  expect(invoke).toHaveBeenCalledWith('desktop_request', {
    request: { id: expect.any(String), launchId: 'active', method: 'GET', path: '/health?check=1' },
    events: native.args.events,
  });
  native.send({
    kind: 'head',
    status: 401,
    contentType: 'text/plain',
    contentDisposition: 'inline',
  });
  const response = await result;
  expect(getResponseAuthContext(response)).toEqual(sessionLifecycle.capture('session'));
  expect(expire).not.toHaveBeenCalled();
  expect(response.status).toBe(401);
  expect(response.headers.get('content-disposition')).toBe('inline');
  expect(response.headers.get('content-type')).toBe('text/plain');
  native.send({ kind: 'chunk', data: 'AP8=' });
  native.send({ kind: 'chunk', data: 'AQ==' });
  native.send({ kind: 'end' });
  expect(new Uint8Array(await response.arrayBuffer())).toEqual(new Uint8Array([0, 255, 1]));
});

it('uses the generated multipart boundary and returns no body for 204', async () => {
  const native = bridge();
  const body = new FormData();
  body.append('item', 'test');
  const result = desktopFetch('/upload', { method: 'POST', body });
  await vi.waitFor(() => expect(invoke).toHaveBeenCalled());
  const { contentType, body: encoded } = native.args.request;
  expect(contentType).toMatch(/^multipart\/form-data; boundary=.+/);
  const decoded = await new Response(atob(encoded!), {
    headers: { 'Content-Type': contentType! },
  }).formData();
  expect(decoded.get('item')).toBe('test');
  native.send({ kind: 'head', status: 204 });
  native.send({ kind: 'end' });
  expect((await result).body).toBeNull();
});

it.each(['https://example.org', '//example.org', '/\\example.org', 'relative', '/\n/example.org'])(
  'rejects nonlocal path %j before invoking',
  async (path) => {
    await expect(desktopFetch(path)).rejects.toThrow();
    expect(invoke).not.toHaveBeenCalled();
  },
);

it('rejects an abort before sending', async () => {
  await expect(desktopFetch('/health', { signal: AbortSignal.abort() })).rejects.toMatchObject({
    name: 'AbortError',
  });
  expect(invoke).not.toHaveBeenCalled();
});

it.each(['waiting', 'reading', 'cancel'])('cancels once: %s', async (phase) => {
  const native = bridge();
  const controller = new AbortController();
  const result = desktopFetch('/stream', { signal: controller.signal });
  if (phase === 'waiting') {
    controller.abort();
    await expect(result).rejects.toMatchObject({ name: 'AbortError' });
  } else {
    native.send({ kind: 'head', status: 200 });
    const response = await result;
    if (phase === 'cancel') await response.body!.cancel();
    else {
      controller.abort();
      await expect(response.text()).rejects.toMatchObject({ name: 'AbortError' });
    }
  }
  controller.abort();
  expect(invoke).toHaveBeenCalledTimes(2);
  expect(invoke).toHaveBeenLastCalledWith('desktop_cancel', { id: native.args.request.id });
});

it.each([true, false])('surfaces invoke rejection (received head: %s)', async (headed) => {
  const native = bridge();
  const result = desktopFetch('/stream');
  if (headed) native.send({ kind: 'head', status: 200 });
  native.fail(new Error('disconnected'));
  await expect(headed ? (await result).text() : result).rejects.toThrow('disconnected');
});

it.each(['awaiting headers', 'reading acknowledgement', 'reading denial'])(
  'marks delivery unknown when rebinding a dispatched chat POST while %s',
  async (phase) => {
    const native = bridge();
    const send = api.sendMessageBackground('original-chat', 'One explicit send');
    await vi.waitFor(() => expect(invoke).toHaveBeenCalledOnce());
    expect(native.args.request).toMatchObject({
      launchId: 'active',
      method: 'POST',
      path: '/indexes/conversations/original-chat/messages/background',
    });
    if (phase !== 'awaiting headers') {
      native.send({ kind: 'head', status: phase === 'reading denial' ? 403 : 200 });
      native.send({ kind: 'chunk', data: btoa('{"part":') });
      await Promise.resolve();
    }
    bindDesktopLaunch('replacement');
    native.send({ kind: 'end' });
    const result = await send.catch((error) => error);
    expect(result).toMatchObject({ name: 'AbortError', deliveryUnconfirmed: true });
    expect(result).not.toHaveProperty('retiredLaunch');
    expect(vi.mocked(invoke).mock.calls.map(([cmd]) => cmd)).toEqual([
      'desktop_request',
      'desktop_cancel',
    ]);
  },
);

it('classifies only a native pre-dispatch launch refusal as retired', async () => {
  vi.mocked(invoke).mockRejectedValueOnce('DESKTOP_LAUNCH_RETIRED');
  await expect(
    desktopFetch('/indexes/conversations/old/messages/background', { method: 'POST', body: '{}' }),
  ).rejects.toMatchObject({ name: 'AbortError', retiredLaunch: true });
  expect(invoke).toHaveBeenCalledTimes(1);
  const ambiguous = new Error('Desktop session unavailable');
  vi.mocked(invoke).mockRejectedValueOnce(ambiguous);
  await expect(desktopFetch('/stream')).rejects.toBe(ambiguous);
});

it('rejects chunks before a head', async () => {
  const native = bridge();
  const result = desktopFetch('/stream');
  native.send({ kind: 'chunk', data: 'AQ==' });
  await expect(result).rejects.toThrow();
});

it('dispatches split UTF-8, CRLF, multiline and named SSE events and closes quietly', async () => {
  const native = bridge();
  const source = desktopEventSource('/events');
  const message = vi.fn();
  const named = vi.fn();
  source.onmessage = message;
  source.onerror = vi.fn();
  source.addEventListener('health', named);
  native.send({ kind: 'head', status: 200, contentType: 'text/event-stream; charset=utf-8' });
  const input = ':ping\r\ndata: café\r\ndata: title\r\n\r\nevent: health\nid: 3\ndata: ok\n\n';
  for (const byte of new TextEncoder().encode(input)) {
    native.send({ kind: 'chunk', data: btoa(String.fromCharCode(byte)) });
  }
  await vi.waitFor(() => expect(named).toHaveBeenCalled());
  expect(message).toHaveBeenCalledWith(expect.objectContaining({ data: 'café\ntitle' }));
  expect(named).toHaveBeenCalledWith(expect.objectContaining({ data: 'ok', lastEventId: '3' }));
  source.close();
  expect(source.onerror).not.toHaveBeenCalled();
  expect(invoke).toHaveBeenLastCalledWith('desktop_cancel', { id: native.args.request.id });
});
