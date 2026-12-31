import { useState, useRef, useEffect, useLayoutEffect, useMemo, useCallback, useId } from 'react';
import type { ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { X } from 'lucide-react';
import { MiniLoadingSpinner } from './shared/MiniLoadingSpinner';
import { useAnchoredMenuPosition } from '@/hooks/useAnchoredMenuPosition';
import { formatProviderDisplayName } from '@/utils/modelDisplay';
import { normalizeProviderAlias } from '@/utils/modelProviders';

// Generic model interface that both AvailableModel and LLMModel satisfy
interface BaseModel {
  id: string;
  name: string;
  provider?: string;
  model_provider?: string;
  group?: string;
  model_provider_label?: string;
  model_family?: string;
  display_name?: string;
  selector_label?: string;
  host_provider_label?: string;
  model_variant?: string;
  is_latest?: boolean;
}

interface ModelSelectorProps<T extends BaseModel> {
  models: T[];
  selectedModelId: string;
  onModelChange: (modelId: string) => void;
  getModelSelectionKey?: (model: T) => string;
  disabled?: boolean;
  routeActive?: boolean;
  loading?: boolean;
  placeholder?: string;
  /** Variant: 'compact' for chat header, 'full' for settings forms */
  variant?: 'compact' | 'full';
  triggerIcon?: ReactNode;
  triggerClassName?: string;
  triggerId?: string;
  ariaLabel?: string;
  ariaLabelledBy?: string;
  describedBy?: string;
  invalid?: boolean;
  /** Where the root menu should prefer to open. */
  placement?: 'bottom-start' | 'top-end';
  /** Override label shown when selectedModelId does not match any available model. */
  unmatchedLabel?: string;
  /** Compact (<=480px) trigger text: provider name (default) or model name. */
  compactDisplay?: 'provider' | 'model';
}

/**
 * Generic node in the hover-menu tree. A node is either a grouping node with
 * `children` (further submenus) or a leaf-level node whose `models` are the
 * concrete model rows shown in the deepest submenu.
 */
interface MenuNode<T extends BaseModel> {
  key: string;
  label: string;
  subtitle?: string;
  latestModel: T;
  children?: MenuNode<T>[];
  models?: T[];
}

type MenuSide = 'left' | 'right';

type MenuPosition = {
  side: MenuSide;
  left?: number;
  right?: number;
  top?: number;
  bottom?: number;
  maxHeight: number;
};

const ESTIMATED_SUBMENU_WIDTH = 240;
const SUBMENU_GAP = 2;
const VIEWPORT_PADDING = 8;
const MAX_SUBMENU_HEIGHT = 350;
const ESTIMATED_SUBMENU_ROW_HEIGHT = 36;
const MIN_SUBMENU_HEIGHT = 80;
const LOCAL_SINGLE_SERVER_HOSTS = new Set(['ollama', 'lmstudio', 'llama_cpp', 'omlx']);

function stripRedundantProviderAffix(
  label: string,
  providerLabel: string,
  preservePrefix = false,
): string {
  const trimmedLabel = label.trim();
  const trimmedProvider = providerLabel.trim();
  if (!trimmedLabel || !trimmedProvider) return trimmedLabel;
  const lowerLabel = trimmedLabel.toLowerCase();
  const lowerProvider = trimmedProvider.toLowerCase();
  if (!preservePrefix && lowerLabel.startsWith(`${lowerProvider} `)) {
    const stripped = trimmedLabel.slice(trimmedProvider.length).trim();
    if (stripped) return stripped;
  }
  const suffix = ` (${lowerProvider})`;
  if (lowerLabel.endsWith(suffix)) {
    const stripped = trimmedLabel.slice(0, trimmedLabel.length - suffix.length).trim();
    if (stripped) return stripped;
  }
  return trimmedLabel;
}

function singleProviderModelLabel(model: BaseModel, omitLabels: string[]): string {
  const baseName = (model.display_name || model.name || '').trim().toLowerCase();
  let label = modelTriggerDisplayName(model);
  for (const omit of omitLabels) {
    const normalizedOmit = omit.trim().toLowerCase();
    const duplicatedPrefix = Boolean(
      normalizedOmit &&
      label.trim().toLowerCase().startsWith(`${normalizedOmit} ${normalizedOmit} `),
    );
    const preservePrefix =
      !duplicatedPrefix &&
      (Boolean(normalizedOmit && baseName.startsWith(`${normalizedOmit} `)) ||
        Boolean(model.model_family && labelsMatch(model.model_family, omit)));
    label = stripRedundantProviderAffix(label, omit, preservePrefix);
  }
  return label;
}
function hostProviderLabel(model: BaseModel): string {
  return model.host_provider_label || formatProviderDisplayName(model.provider);
}

function hostProviderKey(model: BaseModel): string {
  return (
    normalizeProviderAlias(model.provider || '') || hostProviderLabel(model).trim().toLowerCase()
  );
}

function modelDisplayName(model: BaseModel): string {
  return model.display_name || model.name || model.id;
}

function modelTriggerDisplayName(model: BaseModel): string {
  if (model.selector_label) {
    return model.selector_label;
  }
  const displayName = modelDisplayName(model).trim();
  const providerLabel = modelProviderLabel(model).trim();
  const familyLabel = modelFamilyLabel(model).trim();
  const parts: string[] = [];
  if (providerLabel && !providerLabel.startsWith('Other')) {
    parts.push(providerLabel);
  }
  if (familyLabel && !familyLabel.startsWith('Other') && !labelsMatch(familyLabel, providerLabel)) {
    parts.push(familyLabel);
  }
  if (displayName && !parts.some((part) => labelsMatch(part, displayName))) {
    parts.push(displayName);
  }
  return parts.join(' ') || displayName;
}

function modelFamilyLabel(model: BaseModel): string {
  if (model.model_family || model.group) return model.model_family || model.group || 'Other';
  return normalizeProviderAlias(model.provider || '') === 'openai_compatible'
    ? hostProviderLabel(model)
    : 'Other';
}

function modelProviderLabel(model: BaseModel): string {
  return model.model_provider_label || hostProviderLabel(model) || 'Other';
}

function modelProviderKey(model: BaseModel): string {
  return (
    normalizeProviderAlias(model.model_provider || '') ||
    modelProviderLabel(model).trim().toLowerCase()
  );
}

function sortOtherLast(a: string, b: string): number {
  if (a.startsWith('Other') && !b.startsWith('Other')) return 1;
  if (!a.startsWith('Other') && b.startsWith('Other')) return -1;
  return a.localeCompare(b);
}

function labelsMatch(a: string | undefined, b: string | undefined): boolean {
  return (a || '').trim().toLowerCase() === (b || '').trim().toLowerCase();
}

function modelVariantLabel(model: BaseModel): string {
  return model.model_variant || modelDisplayName(model);
}

function shouldGroupModelVariants<T extends BaseModel>(
  groups: Map<string, T[]>,
  totalModels: number,
): boolean {
  if (totalModels < 12) return false;
  return groups.size > 1 && groups.size < totalModels;
}

function inferCompactFamilyLabel(model: BaseModel): string | null {
  const id = model.id.toLowerCase();
  if (id.includes('claude-haiku-4-5') || id.includes('claude-haiku-4.5')) {
    return 'Haiku';
  }
  if (id.includes('claude-haiku-4')) {
    return 'Haiku';
  }
  if (
    id.includes('claude-3-5-haiku') ||
    id.includes('claude-3.5-haiku') ||
    id.includes('claude-3-haiku')
  ) {
    return 'Haiku';
  }
  if (id.includes('claude-sonnet-4')) {
    return 'Claude Sonnet 4';
  }
  if (id.includes('claude-opus-4')) {
    return 'Claude Opus 4';
  }
  if (id.includes('claude')) {
    return 'Claude';
  }
  return null;
}

function inferCompactFamilyLabelFromId(modelId: string): string | null {
  const scopedId = modelId.toLowerCase().replace(/^.*::/, '');
  const slashIndex = scopedId.indexOf('/');
  const normalizedId =
    slashIndex > 0 &&
    ['anthropic', 'github_copilot'].includes(
      normalizeProviderAlias(scopedId.slice(0, slashIndex)) || '',
    )
      ? scopedId.slice(slashIndex + 1)
      : scopedId;
  return inferCompactFamilyLabel({
    id: normalizedId,
    name: modelId,
  });
}

/**
 * Model selector dropdown with expandable submenus on hover.
 *
 * Shows only the latest model per group by default. When hovering over a group,
 * an expandable submenu opens to the right allowing selection of specific model versions.
 */
export function ModelSelector<T extends BaseModel>({
  models,
  selectedModelId,
  onModelChange,
  getModelSelectionKey,
  disabled,
  routeActive = true,
  loading,
  placeholder = 'Select model',
  variant = 'compact',
  triggerIcon,
  triggerClassName,
  triggerId,
  ariaLabel,
  ariaLabelledBy,
  describedBy,
  invalid,
  placement = 'bottom-start',
  unmatchedLabel,
  compactDisplay = 'provider',
}: ModelSelectorProps<T>) {
  const [isOpen, setIsOpen] = useState(false);
  const [triggerWidth, setTriggerWidth] = useState(0);
  const [expandedPath, setExpandedPath] = useState<string[]>([]);
  const [submenuPositions, setSubmenuPositions] = useState<MenuPosition[]>([]);
  const [rootChildSide, setRootChildSide] = useState<MenuSide>('right');
  const [searchQuery, setSearchQuery] = useState('');
  const containerRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const dropdownRef = useRef<HTMLDivElement>(null);
  const searchInputRef = useRef<HTMLInputElement>(null);
  const expandTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const collapseTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const hasAutoFocusedOpenRef = useRef(false);
  const idPrefix = useId();
  const popupId = `${idPrefix}-popup`;
  const valueId = `${idPrefix}-value`;
  const pendingFocusDepthRef = useRef<number | null>(null);
  // Refs to item elements per depth so we can measure for submenu positioning.
  const itemRefs = useRef<Map<number, Map<string, HTMLDivElement>>>(new Map());
  // Refs to the submenu container elements at each depth (depth = submenu index + 1).
  const submenuRefs = useRef<Map<number, HTMLDivElement>>(new Map());
  const dropdownPosition = useAnchoredMenuPosition({
    open: isOpen,
    triggerRef: containerRef,
    menuRef: dropdownRef,
    placement,
    measureKey: searchQuery,
  });

  const selectionKeyFor = useCallback(
    (model: T): string => {
      return getModelSelectionKey ? getModelSelectionKey(model) : model.id;
    },
    [getModelSelectionKey],
  );

  const isModelSelected = useCallback(
    (model: T): boolean => {
      return selectedModelId === selectionKeyFor(model);
    },
    [selectedModelId, selectionKeyFor],
  );

  // Build host → provider → family → models tree. Collapse straight to a flat
  // model list when a single provider (or local server) is configured, and
  // collapse the host level when one multi-publisher aggregator is in play.
  const { menuTree, isSingleProvider, singleProviderOmitLabels } = useMemo(() => {
    const byHost = new Map<string, Map<string, Map<string, T[]>>>();
    const hostLabels = new Map<string, string>();
    const providerLabels = new Map<string, string>();

    models.forEach((model) => {
      const host = hostProviderLabel(model) || 'Other';
      const hostKey = hostProviderKey(model) || 'other';
      const provider = modelProviderLabel(model);
      const providerKey = modelProviderKey(model) || 'other';
      const family = modelFamilyLabel(model);

      hostLabels.set(hostKey, host);
      providerLabels.set(`${hostKey}::${providerKey}`, provider);

      if (!byHost.has(hostKey)) byHost.set(hostKey, new Map());
      const providers = byHost.get(hostKey)!;
      if (!providers.has(providerKey)) providers.set(providerKey, new Map());
      const families = providers.get(providerKey)!;
      if (!families.has(family)) families.set(family, []);
      families.get(family)!.push(model);
    });

    const hostEntries = [...byHost.entries()];
    if (hostEntries.length === 1) {
      const [onlyHostKey, providersByKey] = hostEntries[0];
      const providerEntries = [...providersByKey.entries()];
      if (providerEntries.length <= 1 || LOCAL_SINGLE_SERVER_HOSTS.has(onlyHostKey)) {
        const omit: string[] = [];
        const hostLabel = hostLabels.get(onlyHostKey) || '';
        if (hostLabel && !hostLabel.startsWith('Other')) omit.push(hostLabel);
        if (providerEntries.length === 1) {
          const [providerKey] = providerEntries[0];
          const providerLabel = providerLabels.get(`${onlyHostKey}::${providerKey}`) || '';
          if (
            providerLabel &&
            !providerLabel.startsWith('Other') &&
            !omit.some((item) => labelsMatch(item, providerLabel))
          ) {
            omit.push(providerLabel);
          }
        }
        return {
          menuTree: [] as MenuNode<T>[],
          isSingleProvider: true,
          singleProviderOmitLabels: omit,
        };
      }
    }

    const buildFamilyNodes = (
      hostKey: string,
      providerKey: string,
      familiesByName: Map<string, T[]>,
    ): MenuNode<T>[] => {
      return [...familiesByName.entries()]
        .map(([family, familyModels]) => {
          const latestModel = familyModels.find((m) => m.is_latest) || familyModels[0];
          const modelsByVariant = new Map<string, T[]>();

          familyModels.forEach((model) => {
            const variant = modelVariantLabel(model);
            if (!modelsByVariant.has(variant)) modelsByVariant.set(variant, []);
            modelsByVariant.get(variant)!.push(model);
          });

          const children = shouldGroupModelVariants(modelsByVariant, familyModels.length)
            ? [...modelsByVariant.entries()].map(([variant, variantModels]) => ({
                key: `${hostKey}::${providerKey}::${family}::${variant.toLowerCase()}`,
                label: variant,
                latestModel: variantModels.find((m) => m.is_latest) || variantModels[0],
                models: variantModels,
              }))
            : undefined;

          return {
            key: `${hostKey}::${providerKey}::${family}`,
            label: family,
            latestModel,
            ...(children ? { children } : { models: familyModels }),
          };
        })
        .sort((a, b) => sortOtherLast(a.label, b.label));
    };

    const buildProviderNodes = (
      hostKey: string,
      providersByKey: Map<string, Map<string, T[]>>,
    ): MenuNode<T>[] => {
      return [...providersByKey.entries()]
        .map(([providerKey, familiesByName]) => {
          const children = buildFamilyNodes(hostKey, providerKey, familiesByName);
          const providerLabel = providerLabels.get(`${hostKey}::${providerKey}`) || providerKey;
          const onlyChild = children.length === 1 ? children[0] : undefined;
          if (onlyChild && labelsMatch(providerLabel, onlyChild.label)) {
            return {
              ...onlyChild,
              key: `${hostKey}::${providerKey}`,
              label: providerLabel,
            };
          }

          const latestModel =
            children.find((c) => c.latestModel.is_latest)?.latestModel ||
            children[0]?.latestModel ||
            models[0];
          return {
            key: `${hostKey}::${providerKey}`,
            label: providerLabel,
            latestModel,
            children,
          };
        })
        .sort((a, b) => sortOtherLast(a.label, b.label));
    };

    const buildHostChildren = (
      hostKey: string,
      providersByKey: Map<string, Map<string, T[]>>,
    ): MenuNode<T>[] => {
      const providerEntries = [...providersByKey.entries()];
      if (providerEntries.length === 1) {
        const [[providerKey, familiesByName]] = providerEntries;
        const hostLabel = hostLabels.get(hostKey) || hostKey;
        const providerLabel = providerLabels.get(`${hostKey}::${providerKey}`) || providerKey;

        if (labelsMatch(hostLabel, providerLabel)) {
          return buildFamilyNodes(hostKey, providerKey, familiesByName);
        }
      }

      return buildProviderNodes(hostKey, providersByKey);
    };

    // Collapse host tier when there's only one configured host (multi-publisher aggregator).
    if (hostEntries.length <= 1) {
      const [hostKey, providersByKey] = hostEntries[0] || ['', new Map()];
      return {
        menuTree: buildHostChildren(hostKey, providersByKey),
        isSingleProvider: false,
        singleProviderOmitLabels: [] as string[],
      };
    }

    return {
      menuTree: hostEntries
        .map(([hostKey, providersByKey]) => {
          const children = buildHostChildren(hostKey, providersByKey);
          const hostLabel = hostLabels.get(hostKey) || hostKey;
          const onlyChild = children.length === 1 ? children[0] : undefined;
          if (onlyChild && labelsMatch(onlyChild.label, hostLabel)) {
            return { ...onlyChild, key: hostKey, label: hostLabel };
          }
          const latestModel = children[0]?.latestModel || models[0];
          return {
            key: hostKey,
            label: hostLabel,
            latestModel,
            children,
          };
        })
        .sort((a, b) => sortOtherLast(a.label, b.label)),
      isSingleProvider: false,
      singleProviderOmitLabels: [] as string[],
    };
  }, [models]);

  useEffect(() => {
    if (!isSingleProvider) return;
    if (expandTimeoutRef.current) {
      clearTimeout(expandTimeoutRef.current);
      expandTimeoutRef.current = null;
    }
    if (collapseTimeoutRef.current) {
      clearTimeout(collapseTimeoutRef.current);
      collapseTimeoutRef.current = null;
    }
    setExpandedPath((prev) => (prev.length ? [] : prev));
    setSubmenuPositions((prev) => (prev.length ? [] : prev));
  }, [isSingleProvider]);

  // Resolve the chain of nodes corresponding to the current expanded path so
  // rendering can pull each level's child list directly.
  const expandedNodes = useMemo((): MenuNode<T>[] => {
    const chain: MenuNode<T>[] = [];
    let level: MenuNode<T>[] | undefined = menuTree;
    for (const key of expandedPath) {
      if (!level) break;
      const next: MenuNode<T> | undefined = level.find((n) => n.key === key);
      if (!next) break;
      chain.push(next);
      level = next.children;
    }
    return chain;
  }, [menuTree, expandedPath]);

  // Flat filtered list when search is active. Searches across every model in
  // every group (including non-latest variants) so users can jump straight to
  // a specific version without expanding submenus.
  const filteredModels = useMemo((): T[] => {
    const needle = searchQuery.trim().toLowerCase();
    if (!needle) return [];
    return models.filter((model) => {
      const haystack = [
        modelDisplayName(model),
        model.name,
        model.id,
        model.provider || '',
        model.model_provider || '',
        model.group || '',
        model.model_family || '',
        model.model_provider_label || '',
        hostProviderLabel(model),
        model.selector_label || '',
      ]
        .filter(Boolean)
        .join(' ')
        .toLowerCase();
      return haystack.includes(needle);
    });
  }, [models, searchQuery]);
  const isSearching = searchQuery.trim().length > 0;

  // Find current selection display
  const selectedModel = useMemo(() => {
    return models.find((m) => selectionKeyFor(m) === selectedModelId);
  }, [models, selectedModelId, selectionKeyFor]);

  // Display text for the button
  const displayText = useMemo(() => {
    if (!selectedModel) {
      return (
        unmatchedLabel ||
        inferCompactFamilyLabelFromId(selectedModelId) ||
        selectedModelId ||
        placeholder
      );
    }
    return modelTriggerDisplayName(selectedModel);
  }, [selectedModel, selectedModelId, placeholder, unmatchedLabel]);

  const responsiveDisplayText = useMemo(() => {
    if (!selectedModel) {
      return displayText;
    }
    if (compactDisplay === 'model') {
      return selectedModel.name || displayText;
    }
    return modelProviderLabel(selectedModel) || displayText;
  }, [compactDisplay, displayText, selectedModel]);

  // Decide whether the root-level child submenu will open left or right based
  // on space around the dropdown. Drives root-row chevron direction.
  const computeRootChildSide = useCallback(() => {
    const dropdownEl = dropdownRef.current;
    if (!dropdownEl) return;
    const rect = dropdownEl.getBoundingClientRect();
    const spaceOnRight = window.innerWidth - rect.right;
    const spaceOnLeft = rect.left;
    const openLeft =
      spaceOnRight < ESTIMATED_SUBMENU_WIDTH + SUBMENU_GAP && spaceOnLeft > spaceOnRight;
    setRootChildSide(openLeft ? 'left' : 'right');
  }, []);

  useLayoutEffect(() => {
    if (!isOpen) return;
    const measure = () => {
      setTriggerWidth(containerRef.current?.getBoundingClientRect().width || 0);
      computeRootChildSide();
    };
    measure();
    window.addEventListener('resize', measure);
    return () => {
      window.removeEventListener('resize', measure);
    };
  }, [isOpen, computeRootChildSide]);

  // The root portal's rect includes its fixed position only after the preceding
  // layout update has committed. Calculate its child-menu direction then.
  useLayoutEffect(() => {
    if (isOpen && dropdownPosition) computeRootChildSide();
  }, [isOpen, dropdownPosition, computeRootChildSide]);

  const closeMenu = useCallback((returnFocus = false) => {
    setIsOpen(false);
    setExpandedPath([]);
    setSubmenuPositions([]);
    setSearchQuery('');
    pendingFocusDepthRef.current = null;
    if (returnFocus) {
      triggerRef.current?.focus();
    }
  }, []);

  const isNodeInsidePicker = useCallback(
    (node: Node | null) =>
      Boolean(
        node && (containerRef.current?.contains(node) || dropdownRef.current?.contains(node)),
      ),
    [],
  );

  useEffect(() => {
    if ((!routeActive || disabled) && isOpen) closeMenu(false);
  }, [routeActive, disabled, isOpen, closeMenu]);

  useEffect(() => {
    if (!isOpen) return;
    function handleFocusIn(event: FocusEvent) {
      if (event.target instanceof Node && !isNodeInsidePicker(event.target)) closeMenu(false);
    }
    document.addEventListener('focusin', handleFocusIn);
    return () => document.removeEventListener('focusin', handleFocusIn);
  }, [isOpen, isNodeInsidePicker, closeMenu]);

  // Close dropdown when clicking outside
  useEffect(() => {
    function handleClickOutside(event: MouseEvent) {
      const target = event.target as Node;
      if (
        containerRef.current &&
        !containerRef.current.contains(target) &&
        !dropdownRef.current?.contains(target)
      ) {
        closeMenu(false);
      }
    }

    if (isOpen) {
      document.addEventListener('mousedown', handleClickOutside);
      return () => document.removeEventListener('mousedown', handleClickOutside);
    }
  }, [isOpen, closeMenu]);

  // Dismiss dropdown on Escape from anywhere inside the menu or trigger.
  useEffect(() => {
    if (!isOpen) return;
    function handleEscape(event: KeyboardEvent) {
      if (event.key !== 'Escape') return;
      const activeEl = document.activeElement;
      const insidePicker =
        isNodeInsidePicker(activeEl) ||
        isNodeInsidePicker(event.target instanceof Node ? event.target : null);
      if (!insidePicker) {
        if (activeEl && activeEl !== document.body && activeEl !== document.documentElement) return;
        closeMenu(false);
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      if (searchQuery && activeEl === searchInputRef.current) {
        setSearchQuery('');
      } else {
        closeMenu(true);
      }
    }
    document.addEventListener('keydown', handleEscape);
    return () => document.removeEventListener('keydown', handleEscape);
  }, [isOpen, searchQuery, closeMenu, isNodeInsidePicker]);

  // Reset search and focus search input (or first menu item) when the dropdown opens.
  useEffect(() => {
    if (!isOpen) {
      hasAutoFocusedOpenRef.current = false;
      setSearchQuery('');
      return;
    }
    if (dropdownPosition && !hasAutoFocusedOpenRef.current) {
      hasAutoFocusedOpenRef.current = true;
      if (searchInputRef.current) {
        searchInputRef.current.focus();
      } else {
        dropdownRef.current
          ?.querySelector<HTMLButtonElement>('button.model-selector-item')
          ?.focus();
      }
    }
  }, [isOpen, dropdownPosition]);

  // Focus the first item in a submenu opened via keyboard navigation.
  useEffect(() => {
    const targetDepth = pendingFocusDepthRef.current;
    if (targetDepth === null) return;
    if (expandedPath.length < targetDepth) return;
    const firstItem = submenuRefs.current
      .get(targetDepth)
      ?.querySelector<HTMLButtonElement>('button.model-selector-item');
    if (firstItem) {
      pendingFocusDepthRef.current = null;
      firstItem.focus();
    }
  }, [expandedPath, submenuPositions]);

  // Clean up timeouts on unmount
  useEffect(() => {
    return () => {
      if (expandTimeoutRef.current) clearTimeout(expandTimeoutRef.current);
      if (collapseTimeoutRef.current) clearTimeout(collapseTimeoutRef.current);
    };
  }, []);

  // Compute submenu position when hovering or expanding an item at `level`.
  // Anchors downward when the submenu fits below the row; flips upward when
  // closer to the bottom edge so models are never clipped off-screen.
  const computeSubmenuPosition = useCallback(
    (level: number, node: MenuNode<T>, preferredSide: MenuSide): MenuPosition | null => {
      const itemEl = itemRefs.current.get(level)?.get(node.key);
      // The parent container is the dropdown (level 0) or the submenu at depth = level.
      const parentEl = level === 0 ? dropdownRef.current : submenuRefs.current.get(level);
      if (!itemEl || !parentEl) return null;
      const itemRect = itemEl.getBoundingClientRect();
      const parentRect = parentEl.getBoundingClientRect();
      const maxWidth = Math.max(0, window.innerWidth - 2 * VIEWPORT_PADDING);
      const estimatedWidth = Math.min(ESTIMATED_SUBMENU_WIDTH, maxWidth);
      const rowCount = Math.max(1, node.children?.length ?? node.models?.length ?? 1);
      const estimatedHeight = Math.min(
        MAX_SUBMENU_HEIGHT,
        rowCount * ESTIMATED_SUBMENU_ROW_HEIGHT + VIEWPORT_PADDING,
      );
      const spaceBelow = Math.max(0, window.innerHeight - itemRect.top - VIEWPORT_PADDING);
      const spaceAbove = Math.max(0, itemRect.bottom - VIEWPORT_PADDING);
      const openUpward =
        estimatedHeight > spaceBelow && (estimatedHeight <= spaceAbove || spaceAbove > spaceBelow);
      const vertical: Pick<MenuPosition, 'top' | 'bottom' | 'maxHeight'> = openUpward
        ? {
            top: undefined,
            bottom: Math.max(VIEWPORT_PADDING, window.innerHeight - itemRect.bottom),
            maxHeight: Math.min(MAX_SUBMENU_HEIGHT, Math.max(MIN_SUBMENU_HEIGHT, spaceAbove)),
          }
        : {
            top: Math.max(VIEWPORT_PADDING, itemRect.top),
            bottom: undefined,
            maxHeight: Math.min(MAX_SUBMENU_HEIGHT, Math.max(MIN_SUBMENU_HEIGHT, spaceBelow)),
          };
      const fitsRight =
        parentRect.right + SUBMENU_GAP + estimatedWidth <= window.innerWidth - VIEWPORT_PADDING;
      const fitsLeft = parentRect.left - SUBMENU_GAP - estimatedWidth >= VIEWPORT_PADDING;
      if (fitsRight && (preferredSide === 'right' || !fitsLeft)) {
        return { ...vertical, side: 'right', left: parentRect.right + SUBMENU_GAP };
      }
      if (fitsLeft) {
        return {
          ...vertical,
          side: 'left',
          right: window.innerWidth - parentRect.left + SUBMENU_GAP,
        };
      }
      return {
        ...vertical,
        side: 'right',
        left: Math.max(
          VIEWPORT_PADDING,
          Math.min(
            parentRect.right - estimatedWidth,
            window.innerWidth - estimatedWidth - VIEWPORT_PADDING,
          ),
        ),
      };
    },
    [],
  );

  // Measure rendered submenus so coarse-pointer (44px) or wrapped rows flip
  // upward if their actual bottom edge overflows the viewport.
  useLayoutEffect(() => {
    if (!expandedPath.length || !submenuPositions.length) return;
    let changed = false;
    const nextPositions = submenuPositions.map((pos, idx) => {
      if (!pos || pos.top === undefined) return pos;
      const depth = idx + 1;
      const submenuEl = submenuRefs.current.get(depth);
      const itemEl = itemRefs.current.get(idx)?.get(expandedPath[idx]);
      if (!submenuEl || !itemEl) return pos;
      const rect = submenuEl.getBoundingClientRect();
      if (rect.bottom <= window.innerHeight - VIEWPORT_PADDING) return pos;
      const itemRect = itemEl.getBoundingClientRect();
      const spaceBelow = Math.max(0, window.innerHeight - itemRect.top - VIEWPORT_PADDING);
      const spaceAbove = Math.max(0, itemRect.bottom - VIEWPORT_PADDING);
      if (spaceAbove <= spaceBelow) return pos;
      changed = true;
      return {
        ...pos,
        top: undefined,
        bottom: Math.max(VIEWPORT_PADDING, window.innerHeight - itemRect.bottom),
        maxHeight: Math.min(MAX_SUBMENU_HEIGHT, Math.max(MIN_SUBMENU_HEIGHT, spaceAbove)),
      };
    });
    if (changed) setSubmenuPositions(nextPositions);
  }, [expandedPath, submenuPositions]);

  // Side at which children of `level` will open. Level 0 uses rootChildSide;
  // deeper levels inherit from the submenu that contains them.
  const childSideForLevel = useCallback(
    (level: number): MenuSide => {
      if (level === 0) return rootChildSide;
      const parentSubmenu = submenuPositions[level - 1];
      return parentSubmenu?.side || rootChildSide;
    },
    [rootChildSide, submenuPositions],
  );

  const cancelCollapse = useCallback(() => {
    if (collapseTimeoutRef.current) {
      clearTimeout(collapseTimeoutRef.current);
      collapseTimeoutRef.current = null;
    }
  }, []);

  const cancelExpand = useCallback(() => {
    if (expandTimeoutRef.current) {
      clearTimeout(expandTimeoutRef.current);
      expandTimeoutRef.current = null;
    }
  }, []);

  const hasFocusedSubmenu = useCallback((minDepth = 1): boolean => {
    const activeEl = document.activeElement;
    if (!activeEl) return false;
    for (const [depth, el] of submenuRefs.current.entries()) {
      if (depth >= minDepth && el.contains(activeEl)) return true;
    }
    return false;
  }, []);

  const scheduleCollapseAll = useCallback(() => {
    cancelExpand();
    collapseTimeoutRef.current = setTimeout(() => {
      if (hasFocusedSubmenu(1)) return;
      setExpandedPath([]);
      setSubmenuPositions([]);
    }, 500);
  }, [cancelExpand, hasFocusedSubmenu]);

  const handleItemMouseEnter = useCallback(
    (level: number, node: MenuNode<T>) => {
      cancelCollapse();
      cancelExpand();
      const hasChildren = (node.children?.length || 0) > 0 || (node.models?.length || 0) > 0;
      if (!hasChildren) {
        // Defer collapsing deeper levels so diagonal mouse movement toward a
        // sibling submenu doesn't immediately destroy the open submenu.
        collapseTimeoutRef.current = setTimeout(() => {
          if (hasFocusedSubmenu(level + 1)) return;
          setExpandedPath((prev) => prev.slice(0, level));
          setSubmenuPositions((prev) => prev.slice(0, level));
        }, 120);
        return;
      }
      const delay = level === 0 ? 150 : 120;
      expandTimeoutRef.current = setTimeout(() => {
        if (hasFocusedSubmenu(level + 1)) return;
        const preferred = childSideForLevel(level);
        const position = computeSubmenuPosition(level, node, preferred);
        setExpandedPath((prev) => [...prev.slice(0, level), node.key]);
        setSubmenuPositions((prev) => {
          const next = prev.slice(0, level);
          if (position) next.push(position);
          return next;
        });
      }, delay);
    },
    [cancelCollapse, cancelExpand, childSideForLevel, computeSubmenuPosition, hasFocusedSubmenu],
  );

  const handleSubmenuMouseEnter = useCallback(() => {
    cancelCollapse();
  }, [cancelCollapse]);

  const handleSubmenuMouseLeave = useCallback(() => {
    scheduleCollapseAll();
  }, [scheduleCollapseAll]);

  const openSubmenuNow = useCallback(
    (level: number, node: MenuNode<T>) => {
      cancelCollapse();
      cancelExpand();
      const preferred = childSideForLevel(level);
      const position = computeSubmenuPosition(level, node, preferred);
      pendingFocusDepthRef.current = level + 1;
      setExpandedPath((prev) => [...prev.slice(0, level), node.key]);
      setSubmenuPositions((prev) => {
        const next = prev.slice(0, level);
        if (position) next.push(position);
        return next;
      });
    },
    [cancelCollapse, cancelExpand, childSideForLevel, computeSubmenuPosition],
  );

  const focusSiblingItem = useCallback((current: HTMLElement, delta: 1 | -1) => {
    const listContainer = current.closest(
      '.model-selector-dropdown-inner, .model-selector-submenu-inner',
    );
    if (!listContainer) return;
    const buttons = Array.from(
      listContainer.querySelectorAll<HTMLButtonElement>('button.model-selector-item'),
    );
    if (buttons.length === 0) return;
    const rowItem = current.classList.contains('model-selector-expand-btn')
      ? current.parentElement?.querySelector<HTMLButtonElement>('button.model-selector-item')
      : current;
    const index = buttons.indexOf(rowItem as HTMLButtonElement);
    const nextIndex = index === -1 ? 0 : (index + delta + buttons.length) % buttons.length;
    buttons[nextIndex]?.focus();
  }, []);

  const handleVerticalRowKeyDown = useCallback(
    (e: React.KeyboardEvent<HTMLElement>): boolean => {
      if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return false;
      e.preventDefault();
      focusSiblingItem(e.currentTarget, e.key === 'ArrowDown' ? 1 : -1);
      return true;
    },
    [focusSiblingItem],
  );

  const collapseSubmenuFromLevel = useCallback(
    (level: number) => {
      cancelExpand();
      cancelCollapse();
      pendingFocusDepthRef.current = null;
      setExpandedPath((prev) => prev.slice(0, level));
      setSubmenuPositions((prev) => prev.slice(0, level));
    },
    [cancelExpand, cancelCollapse],
  );

  const collapseSubmenuToParent = useCallback((depth: number, parentNodeKey: string) => {
    pendingFocusDepthRef.current = null;
    setExpandedPath((prev) => prev.slice(0, depth - 1));
    setSubmenuPositions((prev) => prev.slice(0, depth - 1));
    const parentEl = itemRefs.current.get(depth - 1)?.get(parentNodeKey);
    parentEl?.querySelector<HTMLButtonElement>('button.model-selector-item')?.focus();
  }, []);

  const handleSelectModel = useCallback(
    (modelId: string) => {
      if (disabled) return;
      onModelChange(modelId);
      closeMenu(true);
    },
    [disabled, onModelChange, closeMenu],
  );

  const handleSelectNode = useCallback(
    (node: MenuNode<T>) => {
      handleSelectModel(selectionKeyFor(node.latestModel));
    },
    [handleSelectModel, selectionKeyFor],
  );

  const setItemRef = useCallback((level: number, nodeKey: string, el: HTMLDivElement | null) => {
    let levelMap = itemRefs.current.get(level);
    if (!levelMap) {
      levelMap = new Map();
      itemRefs.current.set(level, levelMap);
    }
    if (el) {
      levelMap.set(nodeKey, el);
    } else {
      levelMap.delete(nodeKey);
    }
  }, []);

  const setSubmenuRef = useCallback((depth: number, el: HTMLDivElement | null) => {
    if (el) {
      submenuRefs.current.set(depth, el);
    } else {
      submenuRefs.current.delete(depth);
    }
  }, []);

  const containsSelectedModel = useCallback(
    (node: MenuNode<T>): boolean => {
      if (node.models?.some(isModelSelected)) return true;
      return !!node.children?.some(containsSelectedModel);
    },
    [isModelSelected],
  );

  if (models.length === 0) {
    const emptyTriggerClassName =
      variant === 'full'
        ? 'model-selector-trigger model-selector-trigger-full'
        : 'model-selector-trigger';
    const emptyTriggerClasses = `${emptyTriggerClassName}${triggerClassName ? ` ${triggerClassName}` : ''}`;
    const emptyTitle = loading ? 'Loading models...' : selectedModelId || placeholder;
    return (
      <div
        className={`model-selector is-disabled ${variant === 'full' ? 'model-selector-full' : ''}`}
        title={emptyTitle}
      >
        <button
          type="button"
          id={triggerId}
          className={emptyTriggerClasses}
          disabled
          title={emptyTitle}
          aria-label={
            ariaLabel ??
            (ariaLabelledBy
              ? undefined
              : loading
                ? 'Model: Loading models'
                : `Model: ${selectedModelId || placeholder}`)
          }
          aria-labelledby={
            !ariaLabel && ariaLabelledBy ? `${ariaLabelledBy} ${valueId}` : undefined
          }
          aria-describedby={describedBy}
          aria-invalid={invalid || undefined}
        >
          {triggerIcon ? (
            <span className="model-selector-icon" aria-hidden="true">
              {triggerIcon}
            </span>
          ) : null}
          <span id={valueId} className="model-selector-text">
            {loading ? (
              <>
                <MiniLoadingSpinner variant="icon" size={12} title="Loading models..." /> Loading...
              </>
            ) : (
              selectedModelId || placeholder
            )}
          </span>
        </button>
      </div>
    );
  }

  const triggerButtonClassName =
    variant === 'full'
      ? 'model-selector-trigger model-selector-trigger-full'
      : 'model-selector-trigger';

  const triggerClasses = `${triggerButtonClassName}${triggerClassName ? ` ${triggerClassName}` : ''}`;

  // Render a single grouping row (host/provider/family). Used at every depth
  // for non-leaf nodes; leaf model rows are rendered separately below.
  const renderGroupRow = (node: MenuNode<T>, level: number, classNameBase: string) => {
    const isExpanded = expandedPath[level] === node.key;
    const isSelected = containsSelectedModel(node);
    const hasChildren = (node.children?.length || 0) > 0 || (node.models?.length || 0) > 0;
    const childSide = childSideForLevel(level);
    const chevron = childSide === 'left' ? '‹' : '›';
    const directionClass = hasChildren ? ` has-${childSide}-submenu` : '';
    return (
      <div
        key={node.key}
        data-model-selector-group-row={node.key}
        ref={(el) => setItemRef(level, node.key, el)}
        className={`model-selector-group${directionClass} ${isExpanded ? 'is-expanded' : ''}${isSelected ? ' is-selected' : ''}`}
        onMouseEnter={() => handleItemMouseEnter(level, node)}
      >
        <button
          type="button"
          className={`model-selector-item ${classNameBase}${directionClass} ${isSelected ? 'is-selected' : ''}`}
          aria-current={isSelected ? 'true' : undefined}
          onClick={() => handleSelectNode(node)}
          onKeyDown={(e) => {
            if (handleVerticalRowKeyDown(e)) return;
            if (hasChildren && e.key === (childSide === 'left' ? 'ArrowLeft' : 'ArrowRight')) {
              e.preventDefault();
              openSubmenuNow(level, node);
            }
          }}
        >
          <span className="model-selector-item-main">
            <span className="model-selector-item-name">{node.label}</span>
            {node.subtitle && <span className="model-selector-item-meta">{node.subtitle}</span>}
          </span>
        </button>
        {hasChildren && (
          <button
            type="button"
            className="model-selector-expand-btn"
            aria-expanded={isExpanded}
            aria-controls={isExpanded ? `${idPrefix}-submenu-${level + 1}` : undefined}
            aria-label={`Show ${node.label} models`}
            onClick={() =>
              isExpanded ? collapseSubmenuFromLevel(level) : openSubmenuNow(level, node)
            }
            onKeyDown={(e) => {
              if (handleVerticalRowKeyDown(e)) return;
              if (e.key === (childSide === 'left' ? 'ArrowLeft' : 'ArrowRight')) {
                e.preventDefault();
                openSubmenuNow(level, node);
              }
            }}
          >
            <span className="model-selector-expand-indicator" aria-hidden="true">
              {chevron}
            </span>
          </button>
        )}
      </div>
    );
  };

  return (
    <div
      ref={containerRef}
      className={`model-selector ${disabled ? 'is-disabled' : ''} ${variant === 'full' ? 'model-selector-full' : ''}`}
      title={disabled ? displayText || 'Select model' : undefined}
    >
      <button
        ref={triggerRef}
        type="button"
        id={triggerId}
        className={triggerClasses}
        onClick={() => {
          if (disabled) return;
          if (isOpen) {
            closeMenu(false);
          } else {
            setIsOpen(true);
          }
        }}
        disabled={disabled}
        title={displayText || 'Select model'}
        aria-expanded={isOpen}
        aria-haspopup="dialog"
        aria-controls={isOpen ? popupId : undefined}
        aria-label={ariaLabel ?? (ariaLabelledBy ? undefined : `Model: ${displayText}`)}
        aria-labelledby={!ariaLabel && ariaLabelledBy ? `${ariaLabelledBy} ${valueId}` : undefined}
        aria-describedby={describedBy}
        aria-invalid={invalid || undefined}
      >
        {triggerIcon ? (
          <span className="model-selector-icon" aria-hidden="true">
            {triggerIcon}
          </span>
        ) : null}
        <span id={valueId} className="model-selector-text model-selector-text-default">
          {displayText}
        </span>
        <span className="model-selector-text model-selector-text-responsive">
          {responsiveDisplayText}
        </span>
      </button>

      {isOpen &&
        !disabled &&
        createPortal(
          <div
            id={popupId}
            data-model-selector-popup="true"
            role="dialog"
            aria-label="Select model"
            className="model-selector-dropdown"
            ref={dropdownRef}
            style={
              dropdownPosition
                ? {
                    top: dropdownPosition.top,
                    left: dropdownPosition.left,
                    maxHeight: dropdownPosition.maxHeight,
                    maxWidth: dropdownPosition.maxWidth,
                    minWidth:
                      variant === 'full' && triggerWidth
                        ? Math.min(triggerWidth, dropdownPosition.maxWidth)
                        : undefined,
                    visibility: 'visible',
                  }
                : { visibility: 'hidden' }
            }
            onMouseEnter={cancelCollapse}
            onMouseLeave={scheduleCollapseAll}
          >
            {/* Inline search filter */}
            <div className="model-selector-search">
              <input
                ref={searchInputRef}
                type="text"
                className="model-selector-search-input"
                placeholder="Search models..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'ArrowDown') {
                    e.preventDefault();
                    dropdownRef.current
                      ?.querySelector<HTMLButtonElement>(
                        '.model-selector-dropdown-inner button.model-selector-item',
                      )
                      ?.focus();
                  }
                }}
                aria-label="Filter models"
              />
              {searchQuery && (
                <button
                  type="button"
                  className="model-selector-search-clear"
                  onClick={() => {
                    setSearchQuery('');
                    searchInputRef.current?.focus();
                  }}
                  title="Clear search"
                  aria-label="Clear search"
                >
                  <X size={12} />
                </button>
              )}
            </div>

            {/* Scrollable inner container for root menu items */}
            <div
              className="model-selector-dropdown-inner"
              style={
                dropdownPosition
                  ? {
                      maxHeight: Math.min(360, Math.max(0, dropdownPosition.maxHeight - 36)),
                    }
                  : undefined
              }
            >
              {isSearching ? (
                filteredModels.length === 0 ? (
                  <div className="model-selector-empty">No models match "{searchQuery.trim()}"</div>
                ) : (
                  filteredModels.map((model) => {
                    const key = selectionKeyFor(model);
                    const isSelected = isModelSelected(model);
                    const hostLabel = hostProviderLabel(model);
                    return (
                      <button
                        key={key}
                        type="button"
                        className={`model-selector-item ${isSelected ? 'is-selected' : ''}`}
                        aria-current={isSelected ? 'true' : undefined}
                        onClick={() => handleSelectModel(key)}
                        onKeyDown={handleVerticalRowKeyDown}
                        title={model.id}
                      >
                        <span className="model-selector-item-main">
                          <span className="model-selector-item-name">
                            {model.selector_label || modelTriggerDisplayName(model)}
                          </span>
                        </span>
                        {hostLabel && !hostLabel.startsWith('Other') && (
                          <span className="model-selector-expand-indicator" aria-hidden="true">
                            {hostLabel}
                          </span>
                        )}
                      </button>
                    );
                  })
                )
              ) : isSingleProvider ? (
                models.map((model) => {
                  const key = selectionKeyFor(model);
                  const isSelected = isModelSelected(model);
                  return (
                    <button
                      key={key}
                      type="button"
                      className={`model-selector-item ${isSelected ? 'is-selected' : ''}`}
                      aria-current={isSelected ? 'true' : undefined}
                      onClick={() => handleSelectModel(key)}
                      onKeyDown={handleVerticalRowKeyDown}
                      title={model.id}
                    >
                      <span className="model-selector-item-main">
                        <span className="model-selector-item-name">
                          {singleProviderModelLabel(model, singleProviderOmitLabels)}
                        </span>
                      </span>
                      {model.is_latest && (
                        <span className="model-selector-latest-badge">Latest</span>
                      )}
                    </button>
                  );
                })
              ) : (
                menuTree.map((node) => renderGroupRow(node, 0, 'model-selector-group-item'))
              )}
            </div>

            {/* One submenu portal per open level. Each shows the children (or
              leaf models) of the corresponding expanded node. */}
            {!isSearching &&
              !isSingleProvider &&
              expandedNodes.map((node, idx) => {
                const depth = idx + 1;
                const position = submenuPositions[idx];
                if (!position) return null;
                const maxWidth = Math.min(
                  ESTIMATED_SUBMENU_WIDTH,
                  Math.max(0, window.innerWidth - 2 * VIEWPORT_PADDING),
                );
                const childChevronSide = position.side;
                const chevron = childChevronSide === 'left' ? '‹' : '›';
                const submenuClass = `model-selector-submenu${position.side === 'left' ? ' opens-left' : ''}`;
                const isLeaf = !node.children && !!node.models;
                const collapseKey = position.side === 'left' ? 'ArrowRight' : 'ArrowLeft';
                const expandKey = childChevronSide === 'left' ? 'ArrowLeft' : 'ArrowRight';
                return (
                  <div
                    key={`${node.key}-${depth}`}
                    id={`${idPrefix}-submenu-${depth}`}
                    data-model-selector-submenu={depth}
                    data-model-selector-group={node.key}
                    ref={(el) => setSubmenuRef(depth, el)}
                    className={submenuClass}
                    style={{
                      top: position.top,
                      bottom: position.bottom,
                      left: position.side === 'right' ? position.left : undefined,
                      right: position.side === 'left' ? position.right : undefined,
                      maxWidth,
                    }}
                    onMouseEnter={handleSubmenuMouseEnter}
                    onMouseLeave={handleSubmenuMouseLeave}
                  >
                    <div
                      className="model-selector-submenu-inner"
                      style={{ maxHeight: position.maxHeight }}
                    >
                      {isLeaf
                        ? (node.models || []).map((model) => {
                            const isSelected = isModelSelected(model);
                            return (
                              <button
                                key={selectionKeyFor(model)}
                                type="button"
                                className={`model-selector-item model-selector-subitem ${
                                  isSelected ? 'is-selected' : ''
                                }`}
                                aria-current={isSelected ? 'true' : undefined}
                                onClick={() => handleSelectModel(selectionKeyFor(model))}
                                onKeyDown={(e) => {
                                  if (handleVerticalRowKeyDown(e)) return;
                                  if (e.key === collapseKey) {
                                    e.preventDefault();
                                    collapseSubmenuToParent(depth, node.key);
                                  }
                                }}
                              >
                                <span className="model-selector-item-name">
                                  {modelDisplayName(model)}
                                </span>
                                {model.is_latest && (
                                  <span className="model-selector-latest-badge">Latest</span>
                                )}
                              </button>
                            );
                          })
                        : (node.children || []).map((child) => {
                            const isExpanded = expandedPath[depth] === child.key;
                            const isSelected = containsSelectedModel(child);
                            const hasChildren =
                              (child.children?.length || 0) > 0 || (child.models?.length || 0) > 0;
                            const directionClass = hasChildren
                              ? ` has-${childChevronSide}-submenu`
                              : '';
                            return (
                              <div
                                key={child.key}
                                data-model-selector-group-row={child.key}
                                ref={(el) => setItemRef(depth, child.key, el)}
                                className={`model-selector-group${directionClass} ${isExpanded ? 'is-expanded' : ''}${isSelected ? ' is-selected' : ''}`}
                                onMouseEnter={() => handleItemMouseEnter(depth, child)}
                              >
                                <button
                                  type="button"
                                  className={`model-selector-item model-selector-subitem${directionClass} ${
                                    isSelected ? 'is-selected' : ''
                                  }`}
                                  aria-current={isSelected ? 'true' : undefined}
                                  onClick={() => handleSelectNode(child)}
                                  onKeyDown={(e) => {
                                    if (handleVerticalRowKeyDown(e)) return;
                                    if (hasChildren && e.key === expandKey) {
                                      e.preventDefault();
                                      openSubmenuNow(depth, child);
                                    } else if (e.key === collapseKey) {
                                      e.preventDefault();
                                      collapseSubmenuToParent(depth, node.key);
                                    }
                                  }}
                                >
                                  <span className="model-selector-item-name">{child.label}</span>
                                </button>
                                {hasChildren && (
                                  <button
                                    type="button"
                                    className="model-selector-expand-btn"
                                    aria-expanded={isExpanded}
                                    aria-controls={
                                      isExpanded ? `${idPrefix}-submenu-${depth + 1}` : undefined
                                    }
                                    aria-label={`Show ${child.label} models`}
                                    onClick={() =>
                                      isExpanded
                                        ? collapseSubmenuFromLevel(depth)
                                        : openSubmenuNow(depth, child)
                                    }
                                    onKeyDown={(e) => {
                                      if (handleVerticalRowKeyDown(e)) return;
                                      if (e.key === expandKey) {
                                        e.preventDefault();
                                        openSubmenuNow(depth, child);
                                      } else if (e.key === collapseKey) {
                                        e.preventDefault();
                                        collapseSubmenuToParent(depth, node.key);
                                      }
                                    }}
                                  >
                                    <span
                                      className="model-selector-expand-indicator"
                                      aria-hidden="true"
                                    >
                                      {chevron}
                                    </span>
                                  </button>
                                )}
                              </div>
                            );
                          })}
                    </div>
                  </div>
                );
              })}
          </div>,
          document.body,
        )}
    </div>
  );
}
