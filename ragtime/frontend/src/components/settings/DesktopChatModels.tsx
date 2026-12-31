import { useEffect, useRef, useState } from 'react';
import { ModelSelector } from '@/components/ModelSelector';
import { ModelFilterModal } from '@/components/ModelFilterModal';
import {
  parseScopedModelKey,
  selectNextDefaultModel,
  toggleScopedModelSelection,
  toScopedModelIdentifier,
} from '@/utils/modelSelection';
import {
  createPreferenceSaveQueue,
  enqueueDefaultModelSave,
  isQueueBusy,
  savePreferencesNow,
  withPendingPreferences,
  type CatalogData,
  type PreferenceSaveQueue,
  type PreferenceSubscriber,
} from './desktopModelPreferences';

export interface DesktopChatModelsProps {
  catalog: CatalogData;
  onCatalogUpdated: (next: CatalogData) => void;
  onChanged: () => void;
  onReconcileCatalog?: () => void;
  preferencesQueue?: PreferenceSaveQueue;
  getLatestCatalog?: () => CatalogData;
  refreshBusy?: boolean;
}

export function DesktopChatModels({
  catalog,
  onCatalogUpdated,
  onChanged,
  onReconcileCatalog,
  preferencesQueue,
  getLatestCatalog,
  refreshBusy = false,
}: DesktopChatModelsProps) {
  const localQueue = useRef(createPreferenceSaveQueue());
  const queue = preferencesQueue ?? localQueue.current;
  const catalogRef = useRef(catalog);
  const modalSaveController = useRef<AbortController | null>(null);
  const openedCatalogIdsRef = useRef(new Set<string>());
  catalogRef.current = catalog;
  const [error, setError] = useState('');
  const [statusMessage, setStatusMessage] = useState('');
  const [filterModalOpen, setFilterModalOpen] = useState(false);
  const [draftSelected, setDraftSelected] = useState<Set<string>>(new Set());
  const [modalSaving, setModalSaving] = useState(false);
  const [modalSaveError, setModalSaveError] = useState<string | null>(null);
  const [queueMutating, setQueueMutating] = useState(() => isQueueBusy(queue));
  const effectiveCatalog = withPendingPreferences(catalog, queue);
  const pickerModels = effectiveCatalog.models.filter((model) => {
    const id = toScopedModelIdentifier(model);
    return effectiveCatalog.allowed.includes(id) || effectiveCatalog.defaultModel === id;
  });
  const defaultPickerModels = pickerModels.length ? pickerModels : effectiveCatalog.models;
  const defaultUnchecked = Boolean(
    effectiveCatalog.defaultModel && !draftSelected.has(effectiveCatalog.defaultModel),
  );
  const promotedModel =
    defaultUnchecked && draftSelected.size
      ? selectNextDefaultModel(
          effectiveCatalog.models,
          draftSelected,
          parseScopedModelKey(effectiveCatalog.defaultModel!).provider,
        )
      : null;
  const nextDefaultNotice = promotedModel
    ? `${promotedModel.selector_label || promotedModel.name} will become the default model when you save.`
    : null;

  useEffect(() => {
    const subscriber: PreferenceSubscriber = {
      onSynced: (next) => {
        catalogRef.current = next;
        onCatalogUpdated(next);
      },
      onError: (message, rollback) => {
        if (rollback)
          onCatalogUpdated({
            ...catalogRef.current,
            defaultModel: rollback.defaultModel,
            allowed: rollback.allowed,
          });
        setStatusMessage('');
        setError(message);
      },
      onSaved: () => setStatusMessage('Default model saved.'),
      onReconcile: onReconcileCatalog,
      onMutatingChange: setQueueMutating,
    };
    queue.subscriber = subscriber;
    setQueueMutating(isQueueBusy(queue));
    return () => {
      if (queue.subscriber === subscriber) queue.subscriber = null;
    };
  }, [queue, onCatalogUpdated, onReconcileCatalog]);
  useEffect(() => {
    if (!queue.getPending())
      queue.syncConfirmed({ defaultModel: catalog.defaultModel, allowed: catalog.allowed });
  }, [catalog, queue]);
  useEffect(() => {
    if (!filterModalOpen) return;
    const liveIds = new Set(effectiveCatalog.models.map(toScopedModelIdentifier));
    const added = [...liveIds].filter(
      (id) => !openedCatalogIdsRef.current.has(id) && effectiveCatalog.allowed.includes(id),
    );
    liveIds.forEach((id) => openedCatalogIdsRef.current.add(id));
    setDraftSelected((previous) => {
      const next = new Set([...previous].filter((id) => liveIds.has(id)));
      added.forEach((id) => next.add(id));
      return next.size === previous.size && [...next].every((id) => previous.has(id))
        ? previous
        : next;
    });
  }, [effectiveCatalog.models, effectiveCatalog.allowed, filterModalOpen]);

  function handleDefaultChange(chosenKey: string) {
    const current = withPendingPreferences(catalogRef.current, queue);
    const liveIds = new Set(catalogRef.current.models.map(toScopedModelIdentifier));
    const allowed = current.allowed.filter((id) => liveIds.has(id));
    const next = {
      defaultModel: chosenKey,
      allowed: allowed.includes(chosenKey) ? allowed : [...allowed, chosenKey],
    };
    setError('');
    setStatusMessage('');
    onCatalogUpdated({ ...current, ...next });
    enqueueDefaultModelSave(
      queue,
      chosenKey,
      getLatestCatalog ?? (() => catalogRef.current),
      onChanged,
      onReconcileCatalog,
    );
  }

  function openFilterModal() {
    const liveIds = new Set(effectiveCatalog.models.map(toScopedModelIdentifier));
    openedCatalogIdsRef.current = new Set(liveIds);
    setDraftSelected(new Set(effectiveCatalog.allowed.filter((id) => liveIds.has(id))));
    setModalSaveError(null);
    setFilterModalOpen(true);
  }

  async function handleSaveFilter() {
    if (modalSaveController.current) return;
    const current = withPendingPreferences(catalogRef.current, queue);
    const liveIds = new Set(catalogRef.current.models.map(toScopedModelIdentifier));
    const selected = new Set([...draftSelected].filter((id) => liveIds.has(id)));
    if (!selected.size) {
      setModalSaveError('Select at least one available model.');
      return;
    }
    const currentDefault = current.defaultModel;
    const promoted = currentDefault
      ? selectNextDefaultModel(
          current.models,
          selected,
          parseScopedModelKey(currentDefault).provider,
        )
      : selectNextDefaultModel(current.models, selected);
    const nextDefault =
      currentDefault && selected.has(currentDefault)
        ? currentDefault
        : promoted && toScopedModelIdentifier(promoted);
    if (!nextDefault) {
      setModalSaveError('Select at least one available model.');
      return;
    }
    // Rebase at dispatch: keep models the catalog auto-shown after the modal opened.
    const resolvePreferences = (authoritative: CatalogData | null) => {
      const latest = authoritative ?? catalogRef.current;
      const liveNow = new Set(latest.models.map(toScopedModelIdentifier));
      const autoShown = latest.allowed.filter(
        (id) => liveNow.has(id) && !openedCatalogIdsRef.current.has(id),
      );
      const allowed = [...new Set([...selected, ...autoShown])].filter((id) => liveNow.has(id));
      if (!liveNow.has(nextDefault) || !allowed.length)
        return { error: 'Select at least one available model.' };
      if (!allowed.includes(nextDefault)) allowed.push(nextDefault);
      return { defaultModel: nextDefault, allowed, knownModels: [...liveNow] };
    };
    const controller = new AbortController();
    modalSaveController.current = controller;
    setModalSaving(true);
    setModalSaveError(null);
    try {
      const synced = await savePreferencesNow(
        queue,
        { defaultModel: nextDefault, allowed: [...selected] },
        onChanged,
        controller.signal,
        onReconcileCatalog,
        resolvePreferences,
      );
      if (controller.signal.aborted) return;
      onCatalogUpdated(synced);
      setFilterModalOpen(false);
      setStatusMessage(
        nextDefault !== currentDefault && promoted
          ? `Chat models updated. Default model changed to ${promoted.selector_label || promoted.name}.`
          : 'Chat models updated.',
      );
    } catch {
      if (!controller.signal.aborted)
        setModalSaveError('Preferences could not be saved. Try again.');
    } finally {
      if (modalSaveController.current === controller) {
        modalSaveController.current = null;
        setModalSaving(false);
      }
    }
  }

  return (
    <section id="desktop-chat-models" aria-labelledby="desktop-chat-models-title">
      <h3 id="desktop-chat-models-title" tabIndex={-1}>
        Chat models
      </h3>
      <p role="status" className="rc-visually-hidden">
        {statusMessage}
      </p>
      {error && (
        <p className="desktop-ai-models-error" role="alert">
          {error}
        </p>
      )}
      {catalog.models.length > 0 && !effectiveCatalog.defaultModel && (
        <p className="desktop-provider-warning">Choose a default model to start chatting.</p>
      )}
      <div className="desktop-chat-models-grid">
        <div id="desktop-default-chat-model">
          <label
            id="desktop-default-chat-model-label"
            htmlFor="desktop-default-chat-model-trigger"
            className="desktop-chat-models-label"
          >
            Default chat model
          </label>
          <ModelSelector
            variant="full"
            triggerId="desktop-default-chat-model-trigger"
            ariaLabelledBy="desktop-default-chat-model-label"
            models={defaultPickerModels}
            selectedModelId={effectiveCatalog.defaultModel ?? ''}
            onModelChange={handleDefaultChange}
            getModelSelectionKey={toScopedModelIdentifier}
            placeholder="Select default chat model"
          />
          <p className="desktop-chat-models-help">New chats start with this model.</p>
        </div>
        <div id="desktop-available-models">
          <span className="desktop-chat-models-label">Available models</span>
          <button
            id="desktop-chat-models-configure"
            type="button"
            className="btn btn-sm btn-secondary"
            aria-describedby={
              !effectiveCatalog.defaultModel ? 'desktop-available-models-summary' : undefined
            }
            disabled={!effectiveCatalog.defaultModel || refreshBusy || queueMutating}
            onClick={openFilterModal}
          >
            Configure chat models
          </button>
          <p id="desktop-available-models-summary">
            {effectiveCatalog.defaultModel
              ? `${effectiveCatalog.models.filter((model) => effectiveCatalog.allowed.includes(toScopedModelIdentifier(model))).length} of ${catalog.models.length} shown in chat`
              : 'Choose a default model first.'}
          </p>
        </div>
      </div>
      <ModelFilterModal
        isOpen={filterModalOpen}
        dialogId="desktop-chat"
        title="Allowed Chat Models"
        onClose={() => {
          modalSaveController.current?.abort();
          modalSaveController.current = null;
          setModalSaving(false);
          setFilterModalOpen(false);
          setModalSaveError(null);
        }}
        allModels={effectiveCatalog.models}
        modelsLoading={false}
        selectedModels={draftSelected}
        allowedHelpText="Choose which models appear in chat. Unchecking the default model promotes another selected model when you save."
        toggleModel={(model) =>
          setDraftSelected((prev) =>
            toggleScopedModelSelection(prev, model, { replaceSameModelId: false }),
          )
        }
        selectAll={(visible) =>
          setDraftSelected((prev) => {
            const next = new Set(prev);
            (visible ?? effectiveCatalog.models).forEach((model) =>
              next.add(toScopedModelIdentifier(model)),
            );
            return next;
          })
        }
        deselectAll={(visible) =>
          setDraftSelected((prev) => {
            const next = new Set(prev);
            (visible ?? effectiveCatalog.models).forEach((model) =>
              next.delete(toScopedModelIdentifier(model)),
            );
            return next;
          })
        }
        currentDefaultModelId={effectiveCatalog.defaultModel}
        nextDefaultNotice={nextDefaultNotice}
        minSelected={1}
        saveError={modalSaveError}
        savingAllowed={modalSaving}
        showContextLimit
        onSaveAllowed={handleSaveFilter}
      />
    </section>
  );
}
