import type { AvailableModel } from '@/types';
import { normalizeProviderAlias } from '@/utils/modelProviders';

export function toScopedModelIdentifier(model: Pick<AvailableModel, 'provider' | 'id'>): string {
  return `${model.provider}::${model.id}`;
}

export function parseScopedModelKey(selectionKey: string): { provider: string; modelId: string } {
  const delimiter = selectionKey.indexOf('::');
  return delimiter < 0
    ? { provider: '', modelId: selectionKey }
    : { provider: selectionKey.slice(0, delimiter), modelId: selectionKey.slice(delimiter + 2) };
}

export function toggleScopedModelSelection(
  currentSelection: Set<string>,
  model: AvailableModel,
  options?: { replaceSameModelId?: boolean },
): Set<string> {
  const key = toScopedModelIdentifier(model);
  const next = new Set(currentSelection);
  if (next.has(key)) {
    next.delete(key);
  } else {
    if (options?.replaceSameModelId !== false) {
      for (const selected of next) {
        if (parseScopedModelKey(selected).modelId === model.id) next.delete(selected);
      }
    }
    next.add(key);
  }
  return next;
}

function modelIdVariants(modelId: string): Set<string> {
  const raw = modelId.trim().replace(/^\/+/, '').toLowerCase();
  if (!raw) return new Set();
  const variants = new Set([raw]);
  if (raw.includes('/')) variants.add(raw.split('/').slice(1).join('/'));
  return variants;
}

export function initSelectedFromAllowed(
  models: AvailableModel[],
  allowedModels: string[],
  options?: { emptyMeansAll?: boolean },
): Set<string> {
  if (!allowedModels.length) {
    return new Set(options?.emptyMeansAll === false ? [] : models.map(toScopedModelIdentifier));
  }
  const scoped = allowedModels.some((value) => value.includes('::'));
  const legacyIds = new Set(
    allowedModels.map((value) => value.trim().toLowerCase()).filter(Boolean),
  );
  return new Set(
    models
      .filter((model) => {
        const variants = modelIdVariants(model.id);
        if (!scoped) return [...variants].some((variant) => legacyIds.has(variant));
        return allowedModels.some((allowed) => {
          const [provider, modelId] = allowed.trim().split('::', 2);
          if (normalizeProviderAlias(provider) !== model.provider || !modelId) return false;
          const allowedVariants = modelIdVariants(modelId);
          return [...variants].some((variant) => allowedVariants.has(variant));
        });
      })
      .map(toScopedModelIdentifier),
  );
}

export function selectNextDefaultModel(
  models: AvailableModel[],
  allowedIds: Set<string>,
  preferredProvider?: string,
): AvailableModel | null {
  const allowed = models.filter((model) => allowedIds.has(toScopedModelIdentifier(model)));
  return (
    allowed.find((model) => model.provider === preferredProvider && model.is_latest) ??
    allowed.find((model) => model.provider === preferredProvider) ??
    allowed.find((model) => model.is_latest) ??
    allowed[0] ??
    null
  );
}

export function formatContextWindowShort(tokens: number | null | undefined): string | null {
  if (tokens == null || tokens <= 0) return null;
  if (tokens >= 1_000_000) {
    return `${(tokens / 1_000_000).toFixed(tokens % 1_000_000 === 0 ? 0 : 1).replace(/\.0$/, '')}M context`;
  }
  if (tokens >= 1000) return `${Math.round(tokens / 1000)}K context`;
  return `${tokens} context`;
}
