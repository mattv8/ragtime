import { apiFetch } from '@/api/client';
import { isDesktopProviderId, type DesktopProviderId } from '@/desktopProviders';
import type { AvailableModel, AvailableModelsResponse } from '@/types';
import { toScopedModelIdentifier } from '@/utils/modelSelection';

export interface CatalogProviderState {
  provider: DesktopProviderId;
  baseUrl: string | null;
  configured: boolean;
  connected: boolean;
  available: boolean;
  hasKey: boolean;
}

export interface CatalogData {
  models: AvailableModel[];
  defaultModel: string | null;
  allowed: string[];
  providerStates: CatalogProviderState[];
}

export type Preferences = Pick<CatalogData, 'defaultModel' | 'allowed'>;
export type ResolvedPreferences = Preferences & {
  omitAllowedModels?: boolean;
  knownModels?: string[];
};
export type PreferencesResolver = (
  catalog: CatalogData | null,
) => ResolvedPreferences | { error: string } | null;
export interface PreferenceSubscriber {
  onSynced: (catalog: CatalogData) => void;
  onError: (message: string, rollback?: Preferences) => void;
  onSaved: (saved: Preferences) => void;
  onReconcile?: () => void;
  onMutatingChange?: (mutating: boolean) => void;
}

interface QueueItem {
  preferences: Preferences;
  omitAllowedModels?: boolean;
  knownModels?: string[];
  onChanged: () => void;
  onReconcile?: () => void;
  resolvePreferences?: PreferencesResolver;
  resolve?: (catalog: CatalogData) => void;
  reject?: (error: Error) => void;
  signal?: AbortSignal;
  cleanup?: () => void;
}

export interface PreferenceSaveQueue {
  confirmed: Preferences | null;
  authoritativeCatalog: CatalogData | null;
  inFlight: boolean;
  mutating: boolean;
  reconciling: boolean;
  idleResolvers: Array<() => void>;
  active: Preferences | null;
  queued: QueueItem | null;
  subscriber: PreferenceSubscriber | null;
  getPending: () => Preferences | null;
  syncConfirmed: (preferences: Preferences) => void;
}

const copyPreferences = (preferences: Preferences): Preferences => ({
  defaultModel: preferences.defaultModel,
  allowed: [...preferences.allowed],
});

const PREFERENCES_SAVE_TIMEOUT_MS = 20_000;
const abortError = () => new DOMException('Preferences save was aborted.', 'AbortError');

export function createPreferenceSaveQueue(): PreferenceSaveQueue {
  const queue: PreferenceSaveQueue = {
    confirmed: null,
    authoritativeCatalog: null,
    inFlight: false,
    mutating: false,
    reconciling: false,
    idleResolvers: [],
    active: null,
    queued: null,
    subscriber: null,
    getPending: () => {
      const pending = queue.queued?.preferences ?? queue.active;
      return pending ? copyPreferences(pending) : null;
    },
    syncConfirmed: (preferences) => {
      queue.confirmed = copyPreferences(preferences);
    },
  };
  return queue;
}

export function isQueueBusy(queue: PreferenceSaveQueue): boolean {
  return queue.mutating || queue.reconciling;
}

function notifyBusy(queue: PreferenceSaveQueue): void {
  queue.subscriber?.onMutatingChange?.(isQueueBusy(queue));
}

export function publishCatalogToQueue(
  queue: PreferenceSaveQueue,
  catalog: CatalogData,
  options?: { notifySubscriber?: boolean },
): void {
  queue.reconciling = false;
  queue.authoritativeCatalog = catalog;
  queue.syncConfirmed(catalog);
  if (options?.notifySubscriber && !queue.inFlight && !queue.queued)
    queue.subscriber?.onSynced(catalog);
  notifyBusy(queue);
  if (!queue.mutating && !queue.inFlight && queue.queued) void flushPreferences(queue);
}

export function parseDesktopCatalog(data: AvailableModelsResponse): CatalogData {
  if (!data || !Array.isArray(data.models) || !Array.isArray(data.allowed_models))
    throw new Error('Invalid catalog');
  const models = data.models.map((model) => {
    if (
      !model ||
      !isDesktopProviderId(model.provider) ||
      typeof model.id !== 'string' ||
      !model.id.trim() ||
      typeof model.name !== 'string' ||
      !model.name.trim()
    )
      throw new Error('Invalid model');
    return model;
  });
  const ids = new Set(models.map(toScopedModelIdentifier));
  if (
    ids.size !== models.length ||
    data.allowed_models.some((id) => typeof id !== 'string' || !ids.has(id)) ||
    (data.default_model != null &&
      (typeof data.default_model !== 'string' ||
        !ids.has(data.default_model) ||
        !data.allowed_models.includes(data.default_model)))
  )
    throw new Error('Invalid preferences');
  const providerStates = (data.provider_states ?? [])
    .filter((state) => isDesktopProviderId(state.provider))
    .map((state) => ({
      provider: state.provider as DesktopProviderId,
      baseUrl: state.base_url ?? null,
      configured: Boolean(state.configured),
      connected: Boolean(state.connected),
      available: Boolean(state.available),
      hasKey: Boolean(state.has_key),
    }));
  return {
    models,
    defaultModel: data.default_model ?? null,
    allowed: [...data.allowed_models],
    providerStates,
  };
}

export function withPendingPreferences(base: CatalogData, queue: PreferenceSaveQueue): CatalogData {
  const pending = queue.getPending();
  if (!pending) return base;
  const ids = new Set(base.models.map(toScopedModelIdentifier));
  const allowed = pending.allowed.filter((id) => ids.has(id));
  const defaultModel =
    pending.defaultModel && ids.has(pending.defaultModel)
      ? pending.defaultModel
      : base.defaultModel;
  if (defaultModel && !allowed.includes(defaultModel)) allowed.push(defaultModel);
  return { ...base, defaultModel, allowed };
}

async function flushPreferences(queue: PreferenceSaveQueue): Promise<void> {
  if (queue.inFlight || isQueueBusy(queue)) return;
  queue.inFlight = true;
  while (queue.queued) {
    const item = queue.queued;
    queue.queued = null;
    if (item.resolvePreferences) {
      const resolved = item.resolvePreferences(queue.authoritativeCatalog);
      if (!resolved || 'error' in resolved) {
        const message = resolved?.error ?? 'The selected model is no longer available.';
        queue.active = null;
        item.cleanup?.();
        item.reject?.(new Error(message));
        if (queue.authoritativeCatalog) queue.subscriber?.onSynced(queue.authoritativeCatalog);
        queue.subscriber?.onError(message);
        continue;
      }
      item.preferences = { defaultModel: resolved.defaultModel, allowed: resolved.allowed };
      item.omitAllowedModels = resolved.omitAllowedModels;
      item.knownModels = resolved.knownModels;
    }
    queue.active = item.preferences;
    const controller = new AbortController();
    const abort = () => controller.abort();
    const timeout = setTimeout(abort, PREFERENCES_SAVE_TIMEOUT_MS);
    let removeAbortListener = () => {};
    const aborted = new Promise<never>((_, reject) => {
      const rejectAbort = () => reject(abortError());
      controller.signal.addEventListener('abort', rejectAbort, { once: true });
      removeAbortListener = () => controller.signal.removeEventListener('abort', rejectAbort);
      if (controller.signal.aborted) rejectAbort();
    });
    let response: Response;
    try {
      try {
        const payload = item.omitAllowedModels
          ? { default_model: item.preferences.defaultModel }
          : {
              default_model: item.preferences.defaultModel,
              allowed_models: item.preferences.allowed,
              ...(item.knownModels ? { known_models: item.knownModels } : {}),
            };
        response = await Promise.race([
          apiFetch('/desktop/provider/preferences', {
            method: 'PATCH',
            headers: { 'Content-Type': 'application/json' },
            signal: controller.signal,
            body: JSON.stringify(payload),
          }),
          aborted,
        ]);
        if (!response.ok) {
          if (response.status === 409 || response.status === 422) item.onReconcile?.();
          throw new Error('Save failed');
        }
      } catch {
        const error = item.signal?.aborted
          ? abortError()
          : new Error('Preferences could not be saved. Try again.');
        queue.active = null;
        item.reject?.(error);
        if (controller.signal.aborted || item.signal?.aborted) item.onReconcile?.();
        else if (!queue.queued && !item.reject) {
          if (queue.authoritativeCatalog) queue.subscriber?.onSynced(queue.authoritativeCatalog);
          queue.subscriber?.onError(error.message, queue.confirmed ?? undefined);
        }
        continue;
      }
      queue.syncConfirmed(item.preferences);
      item.onChanged();
      queue.subscriber?.onSaved(item.preferences);
      try {
        const parsed = parseDesktopCatalog(await Promise.race([response.json(), aborted]));
        publishCatalogToQueue(queue, parsed);
        queue.active = null;
        item.resolve?.(parsed);
        if (item.signal?.aborted || (!queue.queued && !item.resolve)) {
          if (queue.subscriber) queue.subscriber.onSynced(parsed);
          else item.onReconcile?.();
        }
      } catch {
        const error = item.signal?.aborted
          ? abortError()
          : new Error(
              'Preferences were saved, but the updated model list could not be read. Reload models.',
            );
        queue.active = null;
        item.reject?.(error);
        if (controller.signal.aborted || item.signal?.aborted) item.onReconcile?.();
        else if (!queue.queued && !item.reject)
          queue.subscriber?.onError(error.message, queue.confirmed ?? undefined);
      }
    } finally {
      clearTimeout(timeout);
      removeAbortListener();
      item.cleanup?.();
    }
  }
  queue.inFlight = false;
  queue.idleResolvers.splice(0).forEach((resolve) => resolve());
}

const RELOADING_MESSAGE = 'Models are reloading. Try again.';

function setMutating(queue: PreferenceSaveQueue, mutating: boolean): void {
  queue.mutating = mutating;
  notifyBusy(queue);
}

// A write queued behind a failed catalog mutation was built against the pre-mutation catalog.
function discardQueuedWrite(queue: PreferenceSaveQueue): void {
  const item = queue.queued;
  if (!item) return;
  queue.queued = null;
  item.cleanup?.();
  item.reject?.(new Error(RELOADING_MESSAGE));
  queue.subscriber?.onError(RELOADING_MESSAGE);
}

export async function runSerializedCatalogMutation<T>(
  queue: PreferenceSaveQueue,
  task: () => Promise<T>,
): Promise<T> {
  while (queue.inFlight || queue.mutating)
    await new Promise<void>((resolve) => queue.idleResolvers.push(resolve));
  setMutating(queue, true);
  try {
    return await task();
  } catch (error) {
    // Hold writes until a reload publishes the authoritative catalog; a queued write was built on the old one.
    queue.reconciling = true;
    discardQueuedWrite(queue);
    throw error;
  } finally {
    setMutating(queue, false);
    queue.idleResolvers.splice(0).forEach((resolve) => resolve());
    void flushPreferences(queue);
  }
}

function enqueue(queue: PreferenceSaveQueue, item: QueueItem): void {
  queue.queued?.cleanup?.();
  queue.queued?.reject?.(new Error('Preferences save was superseded.'));
  queue.queued = item;
  void flushPreferences(queue);
}

export function enqueuePreferenceSave(
  queue: PreferenceSaveQueue,
  next: Preferences,
  onChanged: () => void,
): void {
  enqueue(queue, { preferences: copyPreferences(next), onChanged });
}

export function enqueueDefaultModelSave(
  queue: PreferenceSaveQueue,
  defaultModel: string,
  getLatestCatalog: () => CatalogData,
  onChanged: () => void,
  onReconcile?: () => void,
): void {
  const resolvePreferences = (authoritative: CatalogData | null) => {
    const catalog = authoritative ?? getLatestCatalog();
    if (!catalog.models.some((model) => toScopedModelIdentifier(model) === defaultModel))
      return { error: 'The selected model is no longer available.' };
    const allowed = [...catalog.allowed];
    if (!allowed.includes(defaultModel)) allowed.push(defaultModel);
    return { defaultModel, allowed, omitAllowedModels: true };
  };
  const initial = getLatestCatalog();
  enqueue(queue, {
    preferences: { defaultModel, allowed: [...initial.allowed] },
    omitAllowedModels: true,
    resolvePreferences,
    onChanged,
    onReconcile,
  });
}

export function savePreferencesNow(
  queue: PreferenceSaveQueue,
  next: Preferences,
  onChanged: () => void,
  signal?: AbortSignal,
  onReconcile?: () => void,
  resolvePreferences?: PreferencesResolver,
): Promise<CatalogData> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(abortError());
      return;
    }
    const item: QueueItem = {
      preferences: copyPreferences(next),
      onChanged,
      resolve,
      reject,
      signal,
      onReconcile: onReconcile ?? queue.subscriber?.onReconcile,
      resolvePreferences,
    };
    const cancelQueued = () => {
      if (queue.queued === item) {
        queue.queued = null;
        item.cleanup?.();
      }
      reject(abortError());
    };
    signal?.addEventListener('abort', cancelQueued, { once: true });
    item.cleanup = () => signal?.removeEventListener('abort', cancelQueued);
    enqueue(queue, item);
  });
}
