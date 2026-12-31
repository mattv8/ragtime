import { invoke, Channel, isTauri } from '@tauri-apps/api/core';

type DesktopEvent =
  | { kind: 'head'; status: number; contentType?: string; contentDisposition?: string }
  | { kind: 'chunk'; data: string }
  | { kind: 'end' };

const MAX_REQUEST_BYTES = 32 * 1024 * 1024;
const BASE64_BLOCK_BYTES = 3 * 8192;

let activation: Promise<boolean> | undefined;

const bootstrapPaths = new Set(['/desktop/profile', '/auth/me', '/desktop/provider']);
let launch: { id: string; phase: 'opening' | 'ready'; controller: AbortController } | undefined;

function retiredLaunch() {
  return Object.assign(new DOMException('The desktop session changed.', 'AbortError'), {
    retiredLaunch: true,
  });
}

/** A fresh binding gets a new signal even when the native launch ID is unchanged. */
export function desktopLaunchSignal(id: string): AbortSignal | undefined {
  return launch?.id === id && launch.phase === 'ready' ? launch.controller.signal : undefined;
}

export function deliveryUnconfirmed() {
  return Object.assign(new DOMException('Delivery unconfirmed.', 'AbortError'), {
    deliveryUnconfirmed: true,
  });
}

export function isDesktopDeliveryUnconfirmed(error: unknown): boolean {
  return (
    error instanceof DOMException &&
    'deliveryUnconfirmed' in error &&
    error.deliveryUnconfirmed === true
  );
}

export const PICKER_UNAVAILABLE_MESSAGE =
  'Could not open the file window. Restart Ragtime and try again.';

/** The native shell rejects with this plain string when the OS file picker cannot open. */
export function isPickerUnavailable(error: unknown): boolean {
  return error === 'Could not open the file picker';
}

/** Revoke queued bodies and live response streams, even when the same service resumes. */
export function bindDesktopLaunch(id: string | undefined, phase: 'opening' | 'ready' = 'ready') {
  const previous = launch;
  launch = id ? { id, phase, controller: new AbortController() } : undefined;
  previous?.controller.abort();
}

type ProfileCommand =
  | 'desktop_data_transfer'
  | 'desktop_check_update'
  | 'desktop_install_update'
  | 'desktop_pick_document'
  | 'desktop_save_artifact'
  | 'desktop_pick_folder'
  | 'desktop_pick_folder_draft'
  | 'desktop_connect_company'
  | 'desktop_cancel_company_connect'
  | 'desktop_switch_profile';

/** The native shell rejects a command bound to a retired launch with these plain strings. */
function isRetiredLaunchRejection(reason: unknown): boolean {
  return (
    typeof reason === 'string' &&
    (reason === 'DESKTOP_LAUNCH_RETIRED' || reason.includes('Desktop session'))
  );
}

export async function invokeDesktop<T>(command: ProfileCommand, args?: Record<string, unknown>) {
  const scope = launch;
  if (!scope || scope.phase !== 'ready' || activation) {
    throw new DOMException('Desktop session unavailable', 'AbortError');
  }
  let result: T;
  try {
    result = await invoke<T>(command, { ...args, launchId: scope.id });
  } catch (reason) {
    if (scope.controller.signal.aborted || isRetiredLaunchRejection(reason)) {
      throw retiredLaunch();
    }
    throw reason;
  }
  scope.controller.signal.throwIfAborted();
  return result;
}

/** The first painted workbench may schedule requests before storage promotion. */
export function beginDesktopActivation() {
  let settle!: (accepted: boolean) => void;
  const gate = new Promise<boolean>((resolve) => {
    settle = resolve;
  });
  activation = gate;
  return (accepted: boolean) => {
    const current = activation === gate;
    if (current) activation = undefined;
    settle(accepted && current);
  };
}

export function isDesktop(): boolean {
  return isTauri();
}

async function encodeBody(stream: ReadableStream<Uint8Array>, signal?: AbortSignal | null) {
  const reader = stream.getReader();
  const cancel = () => void reader.cancel().catch(() => {});
  signal?.addEventListener('abort', cancel);
  const parts: string[] = [];
  let remaining = '';
  let size = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      signal?.throwIfAborted();
      if (done) return parts.join('') + btoa(remaining);
      size += value.length;
      if (size > MAX_REQUEST_BYTES) {
        cancel();
        throw new RangeError('Desktop request body too large');
      }
      for (let i = 0; i < value.length; i += BASE64_BLOCK_BYTES) {
        const bytes = remaining + String.fromCharCode(...value.subarray(i, i + BASE64_BLOCK_BYTES));
        const complete = bytes.length - (bytes.length % 3);
        parts.push(btoa(bytes.slice(0, complete)));
        remaining = bytes.slice(complete);
      }
    }
  } finally {
    signal?.removeEventListener('abort', cancel);
    reader.releaseLock();
  }
}

export async function desktopFetch(path: string, options: RequestInit = {}): Promise<Response> {
  if (!path.startsWith('/') || path.startsWith('//') || /[\\#\r\n\t]/.test(path)) {
    throw new TypeError('Expected a local desktop path');
  }
  const scope = launch;
  if (
    !scope ||
    (scope.phase === 'opening' &&
      ((options.method ?? 'GET').toUpperCase() !== 'GET' || !bootstrapPaths.has(path)))
  ) {
    throw retiredLaunch();
  }
  const { body } = options;
  const launchSignal = scope.controller.signal;
  const signal = options.signal ? AbortSignal.any([launchSignal, options.signal]) : launchSignal;
  if (activation && !(await activation)) throw retiredLaunch();
  if (launchSignal.aborted) throw retiredLaunch();
  signal.throwIfAborted();
  const request = new Request('https://desktop.invalid/', { method: options.method, body });
  const contentType =
    (body instanceof FormData ? null : new Headers(options.headers).get('content-type')) ??
    request.headers.get('content-type');
  let encoded: string | undefined;
  try {
    if (request.body) encoded = await encodeBody(request.body, signal);
    signal.throwIfAborted();
  } catch (error) {
    if (launchSignal.aborted) throw retiredLaunch();
    throw error;
  }
  const id = crypto.randomUUID();
  const events = new Channel<DesktopEvent>();
  return new Promise<Response>((resolve, reject) => {
    let finished = false;
    let headed = false;
    let controller: ReadableStreamDefaultController<Uint8Array> | undefined;

    function finish() {
      finished = true;
      signal?.removeEventListener('abort', abort);
      events.onmessage = () => {};
    }

    function fail(error: unknown) {
      if (finished) return;
      finish();
      if (headed) controller?.error(error);
      else reject(error);
    }

    function cancel(error: unknown) {
      if (finished) return;
      fail(error);
      void invoke('desktop_cancel', { id }).catch(() => {});
    }

    function abort() {
      // Once IPC has the request, cancellation cannot prove a write was rejected.
      // This applies while waiting for the head and while consuming the body.
      if (launchSignal.aborted && request.method === 'POST') {
        cancel(deliveryUnconfirmed());
      } else {
        cancel(signal.reason);
      }
    }

    events.onmessage = (event) => {
      try {
        if (event.kind === 'head' && !headed) {
          const { status, contentType, contentDisposition } = event;
          const headers = new Headers();
          if (contentType) headers.set('Content-Type', contentType);
          if (contentDisposition) headers.set('Content-Disposition', contentDisposition);
          const noBody = request.method === 'HEAD' || [204, 205, 304].includes(status);
          const stream = noBody
            ? null
            : new ReadableStream<Uint8Array>({
                start(target) {
                  controller = target;
                },
                cancel,
              });
          resolve(new Response(stream, { status, headers }));
          headed = true;
        } else if (event.kind === 'chunk' && controller) {
          controller.enqueue(Uint8Array.from(atob(event.data), (char) => char.charCodeAt(0)));
        } else if (event.kind === 'end' && headed) {
          finish();
          controller?.close();
        } else {
          throw new TypeError('Invalid desktop response sequence');
        }
      } catch (error) {
        cancel(error);
      }
    };
    signal?.addEventListener('abort', abort);
    invoke('desktop_request', {
      request: {
        id,
        launchId: scope.id,
        method: request.method,
        path,
        ...(contentType && { contentType }),
        ...(encoded !== undefined && { body: encoded }),
      },
      events,
    }).catch((reason) =>
      fail(!headed && reason === 'DESKTOP_LAUNCH_RETIRED' ? retiredLaunch() : reason),
    );
  });
}

async function readEvents(body: ReadableStream<Uint8Array>, source: EventSource) {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader();
  let line = '';
  let afterCR = false;
  let type = '';
  let lastEventId = '';
  let data: string[] = [];
  function consume(text: string) {
    if (!text) {
      if (data.length) {
        source.dispatchEvent(
          new MessageEvent(type || 'message', { data: data.join('\n'), lastEventId }),
        );
      }
      type = '';
      data = [];
      return;
    }
    const colon = text.indexOf(':');
    const field = colon < 0 ? text : text.slice(0, colon);
    const value = colon < 0 ? '' : text.slice(colon + 1).replace(/^ /, '');
    if (field === 'event') type = value;
    if (field === 'data') data.push(value);
    if (field === 'id' && !value.includes('\0')) lastEventId = value;
  }
  while (source.readyState === source.OPEN) {
    const { done, value } = await reader.read();
    if (done) return;
    for (const char of value) {
      if (source.readyState !== source.OPEN) return;
      if (char === '\n' || char === '\r') {
        if (!(afterCR && char === '\n')) consume(line);
        line = '';
      } else {
        line += char;
      }
      afterCR = char === '\r';
    }
  }
}

class DesktopEventSource extends EventTarget implements EventSource {
  declare addEventListener: EventSource['addEventListener'];
  declare removeEventListener: EventSource['removeEventListener'];
  readonly CONNECTING = 0;
  readonly OPEN = 1;
  readonly CLOSED = 2;
  readonly withCredentials = false;
  readyState: number = this.CONNECTING;
  onopen: EventSource['onopen'] = null;
  onmessage: EventSource['onmessage'] = null;
  onerror: EventSource['onerror'] = null;
  private readonly controller = new AbortController();
  private retry?: ReturnType<typeof setTimeout>;

  constructor(readonly url: string) {
    super();
    this.addEventListener('open', (event) => this.onopen?.(event));
    this.addEventListener('message', (event) => this.onmessage?.(event));
    this.addEventListener('error', (event) => this.onerror?.(event));
    void this.connect();
  }

  close(): void {
    this.readyState = this.CLOSED;
    clearTimeout(this.retry);
    this.controller.abort();
  }

  private async connect() {
    const { signal } = this.controller;
    try {
      const response = await desktopFetch(this.url, { signal });
      if (signal.aborted) return;
      const mime = response.headers.get('content-type')?.split(';')[0].trim().toLowerCase();
      if (response.status !== 200 || !response.body || mime !== 'text/event-stream') {
        this.close();
        this.dispatchEvent(new Event('error'));
        return;
      }
      this.readyState = this.OPEN;
      this.dispatchEvent(new Event('open'));
      await readEvents(response.body, this);
    } catch {
      // A disconnected stream and EOF both trigger EventSource reconnection.
    }
    if (signal.aborted) return;
    this.readyState = this.CONNECTING;
    this.retry = setTimeout(() => void this.connect(), 3000);
    this.dispatchEvent(new Event('error'));
  }
}

export function desktopEventSource(path: string): EventSource {
  return new DesktopEventSource(path);
}
