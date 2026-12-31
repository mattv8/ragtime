import { useState, useMemo, useRef, useId, useEffect } from 'react';
import { createPortal } from 'react-dom';
import { useDialogFocusTrap } from '@/hooks/useDialogFocusTrap';
import { formatContextWindowShort, toScopedModelIdentifier } from '@/utils/modelSelection';
import type { AvailableModel } from '@/types';
import { formatProviderDisplayName } from '@/utils/modelDisplay';

function labelsMatch(a: string | undefined, b: string | undefined): boolean {
  return (a || '').trim().toLowerCase() === (b || '').trim().toLowerCase();
}

function normalizeGroupLabel(value: string | null | undefined): string {
  const label = (value || '').trim();
  return /^other\b/i.test(label) ? '' : label;
}

export interface ModelFilterModalProps {
  isOpen: boolean;
  title: string;
  onClose: () => void;
  /** All discovered models across providers. */
  allModels: AvailableModel[];
  modelsLoading: boolean;
  /** Currently allowed scoped model ids ("provider::id"). Empty set = all allowed. */
  selectedModels: Set<string>;
  /** Helper text shown below the filter actions. */
  allowedHelpText: string;
  /** Toggle a single model selection (handles same-id-different-provider replacement). */
  toggleModel: (model: AvailableModel) => void;
  /** Replace selection with all models. */
  selectAll: (visibleModels?: AvailableModel[]) => void;
  /** Replace selection with empty set. */
  deselectAll: (visibleModels?: AvailableModel[]) => void;
  /** Persist allowed model list. */
  onSaveAllowed: () => Promise<void> | void;
  savingAllowed?: boolean;
  dialogId?: 'desktop-chat' | 'web-chat' | 'web-openapi';
  currentDefaultModelId?: string | null;
  nextDefaultNotice?: string | null;
  minSelected?: number;
  saveError?: string | null;
  showContextLimit?: boolean;
}

export function ModelFilterModal(props: ModelFilterModalProps) {
  if (!props.isOpen) return null;
  return createPortal(<ModelFilterDialogInner {...props} />, document.body);
}

function ModelFilterDialogInner({
  title,
  onClose,
  allModels,
  modelsLoading,
  selectedModels,
  allowedHelpText,
  toggleModel,
  selectAll,
  deselectAll,
  onSaveAllowed,
  savingAllowed,
  dialogId,
  currentDefaultModelId,
  nextDefaultNotice,
  minSelected = 0,
  saveError,
  showContextLimit,
}: ModelFilterModalProps) {
  const titleId = useId();
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const initialFocusRef = useRef<HTMLElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const previouslyLoadingRef = useRef(modelsLoading);
  useDialogFocusTrap(dialogRef, initialFocusRef, {
    onEscape: onClose,
  });
  useEffect(() => {
    if (
      previouslyLoadingRef.current &&
      !modelsLoading &&
      allModels.length > 0 &&
      dialogRef.current?.contains(document.activeElement)
    ) {
      searchInputRef.current?.focus();
    }
    previouslyLoadingRef.current = modelsLoading;
  }, [modelsLoading, allModels.length]);
  const [filterText, setFilterText] = useState('');

  const formatCombinedGroupLabel = (modelProvider: string, family: string): string => {
    if (modelProvider && family) {
      return `${modelProvider} ${family}`;
    }
    return modelProvider || family;
  };

  const filteredAllowed = useMemo(() => {
    const lc = filterText.trim().toLowerCase();
    return allModels.filter(
      (m) =>
        lc === '' ||
        m.name.toLowerCase().includes(lc) ||
        m.id.toLowerCase().includes(lc) ||
        m.provider.toLowerCase().includes(lc) ||
        (m.model_provider_label || '').toLowerCase().includes(lc) ||
        (m.model_family || m.group || '').toLowerCase().includes(lc),
    );
  }, [allModels, filterText]);

  const groupedAllowed = useMemo(() => {
    const providerOrder: string[] = [];
    const providerGroups: Record<string, Record<string, Record<string, AvailableModel[]>>> = {};
    filteredAllowed.forEach((m) => {
      if (!providerGroups[m.provider]) {
        providerGroups[m.provider] = {};
        providerOrder.push(m.provider);
      }
      const providerLabel = formatProviderDisplayName(m.provider);
      let modelProvider = normalizeGroupLabel(m.model_provider_label);
      if (labelsMatch(modelProvider, providerLabel)) {
        modelProvider = '';
      }
      let family = normalizeGroupLabel(m.model_family || m.group);
      if (labelsMatch(family, modelProvider || providerLabel)) {
        family = '';
      }
      if (!providerGroups[m.provider][modelProvider])
        providerGroups[m.provider][modelProvider] = {};
      if (!providerGroups[m.provider][modelProvider][family])
        providerGroups[m.provider][modelProvider][family] = [];
      providerGroups[m.provider][modelProvider][family].push(m);
    });
    return { providerOrder, providerGroups };
  }, [filteredAllowed]);

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        className="modal-content modal-medium model-filter-dialog"
        data-model-filter-dialog={dialogId ?? 'web-chat'}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-header">
          <h3 id={titleId}>{title}</h3>
          <button
            ref={(element) => {
              if (modelsLoading || allModels.length === 0) initialFocusRef.current = element;
            }}
            type="button"
            className="modal-close"
            aria-label="Close"
            onClick={onClose}
          >
            &times;
          </button>
        </div>

        <div className="modal-body">
          {modelsLoading ? (
            <p className="muted">Loading available models...</p>
          ) : allModels.length === 0 ? (
            <p className="muted">
              No models available. Please configure API keys or local providers and save settings
              first.
            </p>
          ) : (
            <>
              <div className="model-filter-search">
                <input
                  type="text"
                  placeholder="Filter models..."
                  value={filterText}
                  onChange={(e) => setFilterText(e.target.value)}
                  aria-label="Filter models"
                  ref={(element) => {
                    initialFocusRef.current = element;
                    searchInputRef.current = element;
                  }}
                />
              </div>
              <div className="model-filter-actions">
                <button
                  type="button"
                  className="btn btn-sm btn-secondary"
                  disabled={
                    Boolean(savingAllowed) ||
                    (Boolean(filterText.trim()) && filteredAllowed.length === 0)
                  }
                  onClick={() => selectAll(filterText.trim() ? filteredAllowed : allModels)}
                >
                  {filterText.trim() ? `Select ${filteredAllowed.length} shown` : 'Select all'}
                </button>
                <button
                  type="button"
                  className="btn btn-sm btn-secondary"
                  disabled={
                    Boolean(savingAllowed) ||
                    (Boolean(filterText.trim()) && filteredAllowed.length === 0)
                  }
                  onClick={() => deselectAll(filterText.trim() ? filteredAllowed : allModels)}
                >
                  {filterText.trim() ? `Deselect ${filteredAllowed.length} shown` : 'Deselect all'}
                </button>
                <span className="model-filter-count">
                  {selectedModels.size} of {allModels.length} selected
                </span>
              </div>
              <p className="field-help model-filter-help">{allowedHelpText}</p>
              <div className="model-filter-list" data-model-filter-list="true">
                {filteredAllowed.length === 0 && filterText.trim() && (
                  <p className="model-filter-empty">
                    No models match &ldquo;{filterText.trim()}&rdquo;.
                  </p>
                )}
                {groupedAllowed.providerOrder.map((provider) => (
                  <div key={provider} data-model-filter-provider={provider}>
                    <div className="family-group-header">{formatProviderDisplayName(provider)}</div>
                    {Object.keys(groupedAllowed.providerGroups[provider])
                      .sort()
                      .map((modelProvider) => (
                        <div key={modelProvider || '__default_provider__'} className="model-group">
                          {Object.keys(groupedAllowed.providerGroups[provider][modelProvider])
                            .sort()
                            .map((groupName) => (
                              <div
                                key={groupName || '__default_family__'}
                                data-model-filter-group={
                                  formatCombinedGroupLabel(modelProvider, groupName) || 'default'
                                }
                              >
                                {formatCombinedGroupLabel(modelProvider, groupName) && (
                                  <div className="model-group-header">
                                    {formatCombinedGroupLabel(modelProvider, groupName)}
                                  </div>
                                )}
                                {groupedAllowed.providerGroups[provider][modelProvider][
                                  groupName
                                ].map((model) => (
                                  <label
                                    key={`${model.provider}:${model.id}`}
                                    className="model-filter-item"
                                    data-model-id={toScopedModelIdentifier(model)}
                                  >
                                    <input
                                      type="checkbox"
                                      disabled={Boolean(savingAllowed)}
                                      checked={selectedModels.has(`${model.provider}::${model.id}`)}
                                      onChange={() => toggleModel(model)}
                                    />
                                    <span className="model-filter-name">
                                      {model.display_name ||
                                        (model.id !== model.name ? model.id : model.name)}
                                      {model.is_latest && (
                                        <span className="model-filter-badge">LATEST</span>
                                      )}
                                      {currentDefaultModelId === toScopedModelIdentifier(model) && (
                                        <span className="model-filter-badge model-filter-badge-default">
                                          Default
                                        </span>
                                      )}
                                    </span>
                                    {showContextLimit &&
                                      formatContextWindowShort(model.context_limit) && (
                                        <span className="model-filter-context">
                                          {formatContextWindowShort(model.context_limit)}
                                        </span>
                                      )}
                                  </label>
                                ))}
                              </div>
                            ))}
                        </div>
                      ))}
                  </div>
                ))}
              </div>
            </>
          )}
        </div>

        <div className="model-filter-feedback">
          <div className="model-filter-live-status" role="status">
            {nextDefaultNotice && <p className="model-filter-notice">{nextDefaultNotice}</p>}
            {minSelected > 0 && selectedModels.size < minSelected && (
              <p className="model-filter-validation">Select at least one model to show in chat.</p>
            )}
            {minSelected <= 0 && selectedModels.size === 0 && allModels.length > 0 && (
              <p className="model-filter-validation">With none selected, every model is allowed.</p>
            )}
          </div>
          {saveError && (
            <p className="model-filter-error" role="alert">
              {saveError}
            </p>
          )}
        </div>

        <div className="modal-footer">
          <button type="button" className="btn btn-secondary" onClick={onClose}>
            Cancel
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => {
              void onSaveAllowed();
            }}
            disabled={
              modelsLoading ||
              allModels.length === 0 ||
              !!savingAllowed ||
              selectedModels.size < minSelected
            }
          >
            {savingAllowed ? 'Saving...' : 'Save Filter'}
          </button>
        </div>
      </div>
    </div>
  );
}
