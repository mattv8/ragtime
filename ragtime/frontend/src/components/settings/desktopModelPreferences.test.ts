import { afterEach, describe, expect, it, vi } from 'vitest';
import { apiFetch } from '@/api/client';
import type { AvailableModelsResponse } from '@/types';
import {
  createPreferenceSaveQueue,
  enqueuePreferenceSave,
  parseDesktopCatalog,
  savePreferencesNow,
  withPendingPreferences,
  enqueueDefaultModelSave,
  runSerializedCatalogMutation,
  publishCatalogToQueue,
} from './desktopModelPreferences';

vi.mock('@/api/client', () => ({ apiFetch: vi.fn() }));
const fetchMock = vi.mocked(apiFetch);
const payload = {
  models: [
    {
      provider: 'openai',
      id: 'a',
      name: 'A',
      display_name: 'Display',
      selector_label: 'Selector',
      context_limit: 8192,
    },
    { provider: 'anthropic', id: 'a', name: 'B' },
  ],
  default_model: 'openai::a',
  allowed_models: ['openai::a', 'anthropic::a'],
  current_model: null,
  allowed_openapi_models: [],
  provider_states: [],
} as AvailableModelsResponse;
const preferences = { defaultModel: 'openai::a', allowed: ['openai::a'] };
const response = () => ({ ok: true, json: async () => payload }) as Response;
const deferred = () => {
  let resolve!: (response: Response) => void;
  const promise = new Promise<Response>((done) => {
    resolve = done;
  });
  return { promise, resolve };
};
afterEach(() => {
  vi.useRealTimers();
  vi.resetAllMocks();
});

describe('desktop model preferences', () => {
  it('publishes refreshed preferences and rejects a vanished queued default locally', async () => {
    const queue = createPreferenceSaveQueue();
    const original = parseDesktopCatalog(payload);
    const refreshed = { ...original, models: original.models.slice(0, 1), allowed: ['openai::a'] };
    const onError = vi.fn();
    const onSynced = vi.fn();
    queue.subscriber = { onError, onSynced, onSaved: vi.fn() };
    const gate = deferred();
    const mutation = runSerializedCatalogMutation(queue, async () => {
      await gate.promise;
      publishCatalogToQueue(queue, refreshed, { notifySubscriber: true });
    });
    enqueueDefaultModelSave(queue, 'anthropic::a', () => original, vi.fn());
    gate.resolve(response());
    await mutation;
    expect(queue.authoritativeCatalog).toEqual(refreshed);
    expect(queue.confirmed).toEqual({ defaultModel: 'openai::a', allowed: ['openai::a'] });
    expect(fetchMock).not.toHaveBeenCalled();
    expect(onSynced).toHaveBeenCalledWith(refreshed);
    expect(onError).toHaveBeenCalledWith(expect.stringContaining('no longer available'));
  });
  it('serializes catalog mutation and resolves queued default against the latest catalog', async () => {
    const gate = deferred();
    const queue = createPreferenceSaveQueue();
    let latest = { ...parseDesktopCatalog(payload), allowed: ['openai::a'] };
    fetchMock.mockResolvedValue(response());
    const mutation = runSerializedCatalogMutation(queue, async () => {
      await gate.promise;
      latest = parseDesktopCatalog(payload);
    });
    enqueueDefaultModelSave(queue, 'openai::a', () => latest, vi.fn());
    expect(queue.getPending()?.defaultModel).toBe('openai::a');
    expect(fetchMock).not.toHaveBeenCalled();
    gate.resolve(response());
    await mutation;
    await vi.waitFor(() => expect(fetchMock).toHaveBeenCalledOnce());
    expect(JSON.parse(String(fetchMock.mock.calls[0][1]?.body))).toEqual({
      default_model: 'openai::a',
    });
  });

  it('omits allowed_models on default save after an old catalog publish so late refresh additions survive', async () => {
    const queue = createPreferenceSaveQueue();
    const oldCatalog = parseDesktopCatalog(payload);
    const lateRefreshed = {
      ...payload,
      models: [...payload.models, { provider: 'openai', id: 'new', name: 'New' }],
      default_model: 'openai::a',
      allowed_models: ['openai::a', 'anthropic::a', 'openai::new'],
    } as AvailableModelsResponse;
    fetchMock.mockResolvedValue({ ok: true, json: async () => lateRefreshed } as Response);
    const onSynced = vi.fn();
    queue.subscriber = { onSynced, onSaved: vi.fn(), onError: vi.fn() };
    await expect(
      runSerializedCatalogMutation(queue, async () => {
        throw new Error('timed out');
      }),
    ).rejects.toThrow('timed out');
    enqueueDefaultModelSave(queue, 'openai::a', () => oldCatalog, vi.fn());
    expect(fetchMock).not.toHaveBeenCalled();
    publishCatalogToQueue(queue, oldCatalog);
    await vi.waitFor(() => expect(fetchMock).toHaveBeenCalledOnce());
    expect(JSON.parse(String(fetchMock.mock.calls[0][1]?.body))).toEqual({
      default_model: 'openai::a',
    });
    await vi.waitFor(() =>
      expect(queue.authoritativeCatalog?.allowed).toEqual([
        'openai::a',
        'anthropic::a',
        'openai::new',
      ]),
    );
    expect(onSynced).toHaveBeenCalledWith(parseDesktopCatalog(lateRefreshed));
  });

  it('waits for an active preference write before starting a catalog mutation', async () => {
    const gate = deferred();
    fetchMock.mockReturnValue(gate.promise);
    const queue = createPreferenceSaveQueue();
    enqueuePreferenceSave(queue, preferences, vi.fn());
    const task = vi.fn(async () => {});
    const mutation = runSerializedCatalogMutation(queue, task);
    expect(task).not.toHaveBeenCalled();
    gate.resolve(response());
    await mutation;
    expect(task).toHaveBeenCalledOnce();
  });

  it('holds preference writes while reconciling and releases them on publish', async () => {
    fetchMock.mockResolvedValue(response());
    const queue = createPreferenceSaveQueue();
    const onMutatingChange = vi.fn();
    queue.subscriber = { onSynced: vi.fn(), onSaved: vi.fn(), onError: vi.fn(), onMutatingChange };
    await expect(
      runSerializedCatalogMutation(queue, async () => {
        throw new Error('timed out');
      }),
    ).rejects.toThrow('timed out');
    expect(queue.reconciling).toBe(true);
    expect(onMutatingChange).toHaveBeenLastCalledWith(true);
    enqueuePreferenceSave(queue, preferences, vi.fn());
    expect(fetchMock).not.toHaveBeenCalled();
    publishCatalogToQueue(queue, parseDesktopCatalog(payload));
    expect(queue.reconciling).toBe(false);
    expect(onMutatingChange).toHaveBeenLastCalledWith(false);
    await vi.waitFor(() => expect(fetchMock).toHaveBeenCalledOnce());
  });

  it('preserves presentation fields and raw ids and rejects invalid catalogs', () => {
    expect(parseDesktopCatalog(payload).models[0]).toEqual(payload.models[0]);
    const prefixed = {
      ...payload,
      models: [{ ...payload.models[0], id: 'openai::a' }],
      default_model: 'openai::openai::a',
      allowed_models: ['openai::openai::a'],
    };
    expect(parseDesktopCatalog(prefixed).models[0].id).toBe('openai::a');
    expect(() => parseDesktopCatalog({ ...payload, allowed_models: ['a'] })).toThrow();
    expect(() =>
      parseDesktopCatalog({ ...payload, models: [payload.models[0], payload.models[0]] }),
    ).toThrow();
    expect(() =>
      parseDesktopCatalog({
        ...payload,
        default_model: 'anthropic::a',
        allowed_models: ['openai::a'],
      }),
    ).toThrow();
    expect(() =>
      parseDesktopCatalog({ ...payload, models: [{ ...payload.models[0], name: '' }] }),
    ).toThrow();
    expect(() =>
      parseDesktopCatalog({ ...payload, models: null } as unknown as AvailableModelsResponse),
    ).toThrow();
  });

  it('coalesces rapid writes, overlays pending values, and rejects superseded saves', async () => {
    const first = deferred();
    fetchMock.mockReturnValueOnce(first.promise).mockResolvedValue(response());
    const queue = createPreferenceSaveQueue();
    enqueuePreferenceSave(queue, preferences, vi.fn());
    const superseded = savePreferencesNow(queue, preferences, vi.fn());
    const rejected = expect(superseded).rejects.toThrow('superseded');
    const latest = { defaultModel: 'anthropic::a', allowed: ['anthropic::a', 'removed::id'] };
    const saved = savePreferencesNow(queue, latest, vi.fn());
    expect(withPendingPreferences(parseDesktopCatalog(payload), queue).allowed).toEqual([
      'anthropic::a',
    ]);
    first.resolve(response());
    await rejected;
    await expect(saved).resolves.toEqual(parseDesktopCatalog(payload));
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(JSON.parse(String(fetchMock.mock.calls[1][1]?.body)).default_model).toBe('anthropic::a');
  });

  it('rolls back only preferences without overwriting newer catalog fields', async () => {
    const first = deferred();
    fetchMock.mockReturnValue(first.promise);
    const queue = createPreferenceSaveQueue();
    const original = parseDesktopCatalog(payload);
    queue.syncConfirmed(original);
    let current = {
      ...original,
      models: original.models.slice(1),
      providerStates: [
        {
          provider: 'openai' as const,
          baseUrl: null,
          configured: true,
          connected: true,
          available: true,
          hasKey: true,
        },
      ],
    };
    queue.subscriber = {
      onSynced: vi.fn(),
      onSaved: vi.fn(),
      onError: (_message, rollback) => {
        current = { ...current, ...rollback };
      },
    };
    enqueuePreferenceSave(queue, preferences, vi.fn());
    first.resolve({ ok: false } as Response);
    await vi.waitFor(() => expect(queue.inFlight).toBe(false));
    expect(current.models).toEqual(original.models.slice(1));
    expect(current.providerStates).toHaveLength(1);
    expect(queue.confirmed).toEqual({
      defaultModel: original.defaultModel,
      allowed: original.allowed,
    });
  });

  it('rejects failed saves', async () => {
    fetchMock.mockResolvedValue({ ok: false } as Response);
    await expect(
      savePreferencesNow(createPreferenceSaveQueue(), preferences, vi.fn()),
    ).rejects.toThrow('could not be saved');
  });

  it('aborts a timed out save', async () => {
    vi.useFakeTimers();
    fetchMock.mockReturnValue(new Promise(() => {}));
    const queue = createPreferenceSaveQueue();
    const onReconcile = vi.fn();
    queue.subscriber = { onSynced: vi.fn(), onSaved: vi.fn(), onError: vi.fn(), onReconcile };
    const save = savePreferencesNow(queue, preferences, vi.fn());
    const rejected = expect(save).rejects.toThrow('could not be saved');
    await vi.advanceTimersByTimeAsync(20_000);
    await rejected;
    expect(fetchMock.mock.calls[0][1]?.signal?.aborted).toBe(true);
    expect(onReconcile).toHaveBeenCalledTimes(1);
  });

  it('cancels active and queued saves without sending the queued one', async () => {
    fetchMock.mockReturnValue(new Promise(() => {}));
    const queue = createPreferenceSaveQueue();
    const onReconcile = vi.fn();
    queue.subscriber = { onSynced: vi.fn(), onSaved: vi.fn(), onError: vi.fn(), onReconcile };
    const activeController = new AbortController();
    const queuedController = new AbortController();
    const active = savePreferencesNow(queue, preferences, vi.fn(), activeController.signal);
    const queued = savePreferencesNow(queue, preferences, vi.fn(), queuedController.signal);
    const activeRejected = expect(active).rejects.toMatchObject({ name: 'AbortError' });
    const queuedRejected = expect(queued).rejects.toMatchObject({ name: 'AbortError' });
    queuedController.abort();
    expect(onReconcile).not.toHaveBeenCalled();
    activeController.abort();
    await Promise.all([activeRejected, queuedRejected]);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(onReconcile).not.toHaveBeenCalled();
    expect(fetchMock.mock.calls[0][1]?.signal?.aborted).toBe(false);
  });
});
