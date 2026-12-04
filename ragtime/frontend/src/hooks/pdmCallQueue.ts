interface Request {
  priority: boolean;
  signal: AbortSignal;
  run: () => Promise<unknown>;
  resolve: (value: unknown) => void;
  reject: (error: unknown) => void;
}

const queues = new Map<string, { running: boolean; waiting: Request[] }>();

function drain(toolId: string) {
  const queue = queues.get(toolId);
  if (!queue || queue.running) return;
  const request = queue.waiting.shift();
  if (!request) {
    queues.delete(toolId);
    return;
  }
  queue.running = true;
  let released = false;
  const release = () => {
    if (released) return;
    released = true;
    request.signal.removeEventListener('abort', release);
    queue.running = false;
    drain(toolId);
  };
  request.signal.addEventListener('abort', release, { once: true });
  try {
    void request.run().then(request.resolve, request.reject).finally(release);
  } catch (error) {
    request.reject(error);
    release();
  }
}

export function enqueuePdmCall<T>(
  toolId: string,
  request: { priority: boolean; signal: AbortSignal; run: () => Promise<T> },
): Promise<T> {
  return new Promise((resolve, reject) => {
    if (request.signal.aborted) {
      reject(new DOMException('Aborted', 'AbortError'));
      return;
    }
    const queue = queues.get(toolId) ?? { running: false, waiting: [] };
    queues.set(toolId, queue);
    const entry: Request = { ...request, resolve: (value) => resolve(value as T), reject };
    const onAbort = () => {
      const index = queue.waiting.indexOf(entry);
      if (index >= 0) {
        queue.waiting.splice(index, 1);
        reject(new DOMException('Aborted', 'AbortError'));
        drain(toolId);
      }
    };
    request.signal.addEventListener('abort', onAbort, { once: true });
    const originalRun = entry.run;
    entry.run = () => {
      request.signal.removeEventListener('abort', onAbort);
      return originalRun();
    };
    const firstBackground = queue.waiting.findIndex((item) => !item.priority);
    if (entry.priority && firstBackground >= 0) queue.waiting.splice(firstBackground, 0, entry);
    else queue.waiting.push(entry);
    drain(toolId);
  });
}
