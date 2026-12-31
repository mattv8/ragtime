import {
  lazy,
  Suspense,
  useState,
  useEffect,
  useLayoutEffect,
  useRef,
  useCallback,
  useMemo,
  useDeferredValue,
  memo,
  isValidElement,
  type ReactNode,
  type CSSProperties,
  type MouseEvent as ReactMouseEvent,
} from 'react';
import { createPortal } from 'react-dom';
import ReactMarkdown, { type Components } from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import katex from 'katex';
import 'katex/dist/katex.min.css';
import { diffLines } from 'diff';
import Chart from 'chart.js/auto';
import type { Chart as ChartInstance, ChartConfiguration } from 'chart.js';
import {
  Copy,
  Check,
  Pencil,
  Slash,
  Trash2,
  Maximize2,
  Minimize2,
  X,
  AlertCircle,
  AlertTriangle,
  RefreshCw,
  Play,
  FileText,
  Bug,
  ChevronDown,
  ChevronRight,
  ChevronLeft,
  ChevronsLeft,
  ChevronsRight,
  ChevronUp,
  Bot,
  MessageSquare,
  MessageSquarePlus,
  BrainCircuit,
  Clock,
  Diff,
  Wrench,
  Database,
  Search,
  Terminal,
  BarChart3,
  Globe,
  Code,
  FolderSearch,
  Image as ImageIcon,
  Link,
  Share2,
  GitBranch,
  Download,
  ArrowLeft,
} from 'lucide-react';
import { api, type ChatTaskStreamEvent } from '@/api';
import {
  deliveryUnconfirmed,
  desktopEventSource,
  desktopLaunchSignal,
  isDesktop,
  isDesktopDeliveryUnconfirmed,
} from '@/api/desktopTransport';
import { formatPublicErrorDetail, getPublicErrorDetail } from '@/api/publicErrorDetail';
import { parseModelArtifact } from '@/utils/modelArtifact';
import { ModelArtifactCard } from './ModelArtifactCard';
import { ModelArtifactModalHost } from './ModelArtifactModalHost';
import { closeModelArtifactModal } from './modelArtifactModalStore';
import { SolidWorksToolResult } from './SolidWorksToolResult';
import {
  solidWorksToolPillName,
  isSolidWorksToolCall,
  parseSolidWorksResult,
} from '@/utils/solidworksToolResult';
import {
  ModelArtifactActions,
  ModelArtifactActionsHost,
  messageModelArtifacts,
} from './ModelArtifactActions';
import { getThemeFontFamily, subscribeToThemeChanges } from '@/theme';
import { isDesktopProviderId, providerNames, type Provider } from '@/desktopProviders';
import type {
  Conversation,
  ConversationSummary,
  ConversationToolOptionState,
  ChatContextReference,
  ChatMessage,
  ChatTask,
  User,
  UserDirectoryEntry,
  ContentPart,
  ConversationMember,
  UserSpaceAvailableTool,
  ProviderPromptDebugRecord,
  MessageEvent,
  WorkspaceChatStateResponse,
  LlmProviderWire,
  UserSpaceFile,
  UserSpaceSnapshotFileDiff,
  ConversationBranchKind,
  ConversationBranchPointInfo,
  ConversationBranchSummary,
  ConversationBranchSearchMatch,
  AvailableModel,
  RetryVisualizationRequest,
  ToolConnectionRef,
  ToolMcpMetadata,
  RefreshLiveVisualizationResponse,
  SwitchVisualizationBranchResponse,
  VisualizationBranchSummary,
  VisualizationToolType,
  ConversationWindowEntry,
  ConversationWindowMetadata,
} from '@/types';
import { useConversationWindow } from '@/hooks/useConversationWindow';
import { useDesktopChatTools } from '@/hooks/useDesktopChatTools';
import {
  clearDesktopScroll,
  desktopScrollKey,
  useDesktopChatScroll,
} from '@/hooks/useDesktopChatScroll';
import { useConversationSummaryScopes } from '@/hooks/useConversationSummaryScopes';
import { ChatLoadingState } from './ChatLoadingState';
import { ReceivedConversationShares } from './ReceivedConversationShares';
import {
  FileAttachment,
  AttachmentPreviewList,
  attachmentsToContentParts,
  formatAttachmentSize,
  resizeAttachmentImageDataUrl,
  type AttachmentFile,
} from './FileAttachment';
import { ModelSelector } from './ModelSelector';
import { useChatSendMode } from '@/hooks/useChatSendMode';
import { QueueRaceError, useConversationMessageQueue } from '@/hooks/useConversationMessageQueue';
import { ChatSendModeControl } from './ChatSendModeControl';
import { QueuedMessagesStrip } from './QueuedMessagesStrip';
import '../styles/chat-composer.css';
import { ResizeHandle } from './ResizeHandle';
import { ChatMessageNavigator, type ChatMessageNavigationEntry } from './ChatMessageNavigator';
import { HtmlComponentDisplay, type HtmlComponentData } from './HtmlComponentDisplay';
import { calculateConversationContextUsage } from '@/utils/contextUsage';
import {
  archiveCutoffIso,
  cursorFromLastRow,
  hasMorePages,
  isEligibleStandaloneConversation,
  mergeSummaryPages,
  orderInitialCandidates,
  shouldHydrateHistoryForSearch,
  type ConversationCursor,
} from '@/utils/conversationLoading';
import {
  applyUserSpaceToolAvailabilityCap,
  fetchUserSpaceToolCatalog,
  getCappedUserSpaceToolIdSet,
  resolveDefaultSelectedToolIds,
  type UserSpaceToolSelection,
} from '@/utils/userSpaceTools';
import { useUserSpaceToolHealthEvents } from '@/utils/useUserSpaceToolHealthEvents';
import {
  KNOWN_PROVIDER_KEYS,
  modelIdentifierInList,
  parseScopedModelIdentifier,
  providersSame,
  resolvedModelSelectionKey,
  resolveProviderModelSelection,
  toProviderScopedModelKey,
} from '@/utils/modelProviders';
import {
  formatChatTimestamp,
  getCookieValue,
  setSessionCookieValue,
  clampNumber,
  isInterruptDismissed,
  dismissInterruptAlert,
  clearInterruptDismiss,
  resolveInterruptDismissTransition,
} from '@/utils';
import {
  getDenialNoticeSeenId,
  getLatestDenialMessageId,
  hasDenialRequestId,
  invalidateDenialNoticeSeen,
  isDenialOnlyMessage,
  markDenialNoticeSeen,
} from '@/utils/denialNotices';
import type { InterruptChatStateSnapshot } from '@/utils/cookies';
import { ContextUsagePie } from './shared/ContextUsagePie';
import { FileDiffOverlay } from './shared/FileDiffOverlay';
import type { FileDiffOverlayEntry } from './shared/FileDiffOverlay';
import { MemberManagementButton } from './shared/MemberManagementButton';
import { MemberManagementModal } from './shared/MemberManagementModal';
import { MiniLoadingSpinner } from './shared/MiniLoadingSpinner';
import { NoticeDialog } from './shared/NoticeDialog';
import { DenialNotice } from './shared/DenialNotice';
import {
  ToolSelectorDropdown,
  type ToolGroupInfo,
  type ToolSelectorMenuItem,
  type ToolSelectorStatusBadge,
  type ToolSelectorToolGroup,
} from './shared/ToolSelectorDropdown';
import { UserSpaceFileDiffView, formatDiffStatus } from './shared/UserSpaceFileDiffView';
import { ThemeChromeIcon } from './shared/ThemeChromeIcon';
import { FileTypeIcon } from './shared/FileTypeIcon';
import { useToast, ToastContainer } from './shared/Toast';
import { useAvailableModels } from '@/contexts/AvailableModelsContext';
import {
  EMPTY_RICH_SEGMENTS,
  RichChatInput,
  plainTextToSegments,
  segmentsAreEmpty,
  segmentsToPlainText,
  serializeRichChatSegments,
  type RichChatInputHandle,
  type RichChatSegment,
} from './RichChatInput';

const DesktopChatArtifact = lazy(() => import('./DesktopChatArtifact'));

const CHAT_DIAGNOSTIC_COMMAND_TOOL_ID = 'run_chat_diagnostic_command';

const CHAT_BUILT_IN_TOOLS: UserSpaceAvailableTool[] = [
  {
    id: CHAT_DIAGNOSTIC_COMMAND_TOOL_ID,
    name: 'Local terminal',
    tool_type: 'built-in',
    description: 'Run read-only diagnostic shell commands in a chat sandbox.',
  },
  {
    id: 'web_search',
    name: 'Web search',
    tool_type: 'built-in',
    description: 'Search the web from a chat sandbox.',
  },
  {
    id: 'web_read_pdf',
    name: 'Read PDF',
    tool_type: 'built-in',
    description: 'Extract targeted text from a web PDF.',
  },
  {
    id: 'web_browse',
    name: 'Web browse',
    tool_type: 'built-in',
    description: 'Browse a specific URL from a chat sandbox.',
  },
];

const CHAT_BUILT_IN_TOOL_IDS = CHAT_BUILT_IN_TOOLS.map((tool) => tool.id);
const CHAT_BUILT_IN_TOOL_ID_SET = new Set(CHAT_BUILT_IN_TOOL_IDS);
const WEB_BROWSE_TOOL_ID = 'web_browse';
const WEB_READ_PDF_TOOL_ID = 'web_read_pdf';
const WORKSPACE_SUBAGENTS_TOOL_ID = 'spawn_subagents';
const SUBAGENT_HANDOFF_TOOL_ID = 'submit_subagent_handoff';
const COMPACTION_TASK_USER_MESSAGE = '__ragtime_compaction__';

function isCompactionTask(task: ChatTask | null | undefined): boolean {
  return task?.user_message === COMPACTION_TASK_USER_MESSAGE;
}

interface QueuedCompactionMessage {
  id: string;
  conversationId: string;
  compactionStatus: 'compacting' | 'compacted';
  serializedMessage: string;
  displayContent: string | ContentPart[];
  inputText: string;
  inputSegments?: RichChatSegment[];
  attachments: AttachmentFile[];
  timestamp: string;
}

interface CompactionReviewMarker {
  messageIndex: number;
  messageId?: string;
  summary: string;
  timestamp?: string;
}
const WORKSPACE_BUILT_IN_TOOL_ID_SET = new Set(['web_search', 'web_read_pdf', 'web_browse']);
const WORKSPACE_BUILT_IN_TOOLS = CHAT_BUILT_IN_TOOLS.filter((tool) =>
  WORKSPACE_BUILT_IN_TOOL_ID_SET.has(tool.id),
);
const WORKSPACE_SUBAGENTS_TOOL: UserSpaceAvailableTool = {
  id: WORKSPACE_SUBAGENTS_TOOL_ID,
  name: 'Subagents',
  tool_type: 'workspace-built-in',
  description:
    'Allow this workspace chat to spawn read-linked child agents for parallel work and review.',
};
const VISIBLE_CHAT_BUILT_IN_TOOLS = CHAT_BUILT_IN_TOOLS.filter(
  (tool) => tool.id !== WEB_READ_PDF_TOOL_ID,
);
const VISIBLE_WORKSPACE_BUILT_IN_TOOLS = WORKSPACE_BUILT_IN_TOOLS.filter(
  (tool) => tool.id !== WEB_READ_PDF_TOOL_ID,
);

function getToolVisualName(toolId: string): string {
  return toolId === WEB_READ_PDF_TOOL_ID ? WEB_BROWSE_TOOL_ID : toolId;
}

function maskHiddenToolNames(text: string): string {
  return text.split(WEB_READ_PDF_TOOL_ID).join(WEB_BROWSE_TOOL_ID);
}

function normalizeDisabledBuiltInToolIds(disabledToolIds: string[]): string[] {
  const normalized = new Set(disabledToolIds.filter((id) => CHAT_BUILT_IN_TOOL_ID_SET.has(id)));

  // Keep read_pdf as an internal implementation detail of web_browse when browse is enabled.
  if (!normalized.has(WEB_BROWSE_TOOL_ID)) {
    normalized.delete(WEB_READ_PDF_TOOL_ID);
  }

  return CHAT_BUILT_IN_TOOL_IDS.filter((id) => normalized.has(id));
}

interface CodeBlockProps {
  inline?: boolean;
  className?: string;
  children?: ReactNode | ReactNode[];
}

interface BranchRenderGroup {
  anchorIndex: number;
  selectionKey: string;
  sourceBranchPointIndex: number;
  branches: ConversationBranchSummary[];
}

interface BranchSearchAnchorHint {
  conversationId: string;
  branchId: string;
  branchPointIndex: number;
}

interface ChatKeywordFocusHint {
  conversationId: string;
  query: string;
  preferBranchAnchor: boolean;
  token: number;
}

interface BranchSearchPreviewRestore {
  conversation: Conversation;
  previewBranchId: string;
}

function wrapFirstMatchingText(
  containers: HTMLElement[],
  query: string,
): { highlight: HTMLElement; unwrap: () => void } | null {
  const needle = query.trim().toLowerCase();
  if (!needle) return null;

  for (const container of containers) {
    const walker = document.createTreeWalker(container, NodeFilter.SHOW_TEXT, {
      acceptNode: (node) => {
        const text = node.textContent || '';
        if (!text.trim()) return NodeFilter.FILTER_SKIP;
        const parent = node.parentElement;
        if (!parent) return NodeFilter.FILTER_SKIP;
        if (parent.closest('.chat-search-focus-highlight, .chat-search-highlight, script, style')) {
          return NodeFilter.FILTER_SKIP;
        }
        return NodeFilter.FILTER_ACCEPT;
      },
    });

    let currentNode = walker.nextNode();
    while (currentNode) {
      const textNode = currentNode as Text;
      const text = textNode.textContent || '';
      const matchIndex = text.toLowerCase().indexOf(needle);
      if (matchIndex >= 0) {
        const range = document.createRange();
        range.setStart(textNode, matchIndex);
        range.setEnd(textNode, matchIndex + needle.length);
        const highlight = document.createElement('span');
        highlight.className = 'chat-search-focus-highlight';
        try {
          range.surroundContents(highlight);
          return {
            highlight,
            unwrap: () => {
              const parent = highlight.parentNode;
              if (!parent) return;
              while (highlight.firstChild) {
                parent.insertBefore(highlight.firstChild, highlight);
              }
              parent.removeChild(highlight);
              parent.normalize();
            },
          };
        } catch {
          return null;
        }
      }
      currentNode = walker.nextNode();
    }
  }

  return null;
}

// In-chat find: a browser-style "find in this chat" implementation that operates
// on the rendered messages DOM. Matches are wrapped in <mark> elements and the
// active one is given an additional focus class so paging stays stable.
interface InChatSearchOptions {
  matchCase: boolean;
  wholeWord: boolean;
}

// Shared default with stable identity so downstream memo keys do not churn.
const EMPTY_IN_CHAT_SEARCH_OPTIONS: InChatSearchOptions = Object.freeze({
  matchCase: false,
  wholeWord: false,
});

function expandCollapsedReasoningForTarget(target: HTMLElement): Promise<void> {
  const reasoningBlock = target.closest<HTMLElement>('.reasoning-block');
  if (!reasoningBlock) return Promise.resolve();
  const reasoningContent = reasoningBlock.querySelector<HTMLElement>('.reasoning-content');
  if (!reasoningContent || !reasoningContent.classList.contains('reasoning-content-collapsed')) {
    return Promise.resolve();
  }
  const header = reasoningBlock.querySelector<HTMLButtonElement>('.reasoning-header');
  if (!header) return Promise.resolve();

  return new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      reasoningContent.removeEventListener('transitionend', onTransitionEnd);
      window.clearTimeout(timeoutId);
      resolve();
    };
    const onTransitionEnd = (event: TransitionEvent) => {
      if (event.target === reasoningContent && event.propertyName === 'max-height') {
        finish();
      }
    };
    const timeoutId = window.setTimeout(finish, 450);
    reasoningContent.addEventListener('transitionend', onTransitionEnd);

    header.click();

    // Reduced-motion or interrupted transition fallback.
    window.requestAnimationFrame(() => {
      window.requestAnimationFrame(() => {
        if (reasoningContent.classList.contains('reasoning-content-expanded')) {
          finish();
        }
      });
    });
  });
}

const IN_CHAT_SEARCH_MATCH_CLASS = 'chat-in-chat-search-match';
const IN_CHAT_SEARCH_ACTIVE_CLASS = 'chat-in-chat-search-match-active';
const IN_CHAT_SEARCH_CSS_HIGHLIGHT_NAME = 'ragtime-chat-search-match';
const IN_CHAT_SEARCH_CSS_ACTIVE_HIGHLIGHT_NAME = 'ragtime-chat-search-active';
const IN_CHAT_SEARCH_DEBOUNCE_MS = 200;
const IN_CHAT_SEARCH_CHUNK_BUDGET_MS = 12;
const IN_CHAT_SEARCH_PROGRESS_INTERVAL_MS = 100;

type InChatSearchMatchTarget = {
  mode: 'css' | 'dom';
  element: HTMLElement | null;
  range: Range | null;
};

interface CssHighlightApi {
  HighlightCtor: new (...ranges: Range[]) => { add?: (range: Range) => void };
  registry: {
    set: (name: string, highlight: unknown) => void;
    delete: (name: string) => void;
  };
}

function buildInChatSearchRegex(query: string, options: InChatSearchOptions): RegExp | null {
  const trimmed = query;
  if (!trimmed) return null;
  const escaped = trimmed.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const pattern = options.wholeWord ? `(?:^|\\b)${escaped}(?:\\b|$)` : escaped;
  try {
    return new RegExp(pattern, options.matchCase ? 'g' : 'gi');
  } catch {
    return null;
  }
}

function textMatchesInChatSearchQuery(
  text: string,
  query: string,
  options: InChatSearchOptions,
): boolean {
  if (!text || !query) return false;
  const regex = buildInChatSearchRegex(query, options);
  if (!regex) return false;
  regex.lastIndex = 0;
  return regex.test(text);
}

function getCssHighlightApi(): CssHighlightApi | null {
  const browserWindow = window as Window & {
    Highlight?: CssHighlightApi['HighlightCtor'];
    CSS?: typeof CSS & { highlights?: CssHighlightApi['registry'] };
  };
  const HighlightCtor = browserWindow.Highlight;
  const registry = browserWindow.CSS?.highlights;
  if (typeof HighlightCtor !== 'function' || !registry) return null;
  return { HighlightCtor, registry };
}

function deleteInChatSearchCssHighlights(): void {
  const api = getCssHighlightApi();
  api?.registry.delete(IN_CHAT_SEARCH_CSS_HIGHLIGHT_NAME);
  api?.registry.delete(IN_CHAT_SEARCH_CSS_ACTIVE_HIGHLIGHT_NAME);
}

function clearInChatSearchActiveHighlight(previous: InChatSearchMatchTarget | null): void {
  if (previous?.mode === 'dom') {
    previous.element?.classList.remove(IN_CHAT_SEARCH_ACTIVE_CLASS);
  }
  const api = getCssHighlightApi();
  api?.registry.delete(IN_CHAT_SEARCH_CSS_ACTIVE_HIGHLIGHT_NAME);
}

function applyInChatSearchActiveHighlight(target: InChatSearchMatchTarget | null): void {
  if (!target) return;
  if (target.mode === 'dom') {
    target.element?.classList.add(IN_CHAT_SEARCH_ACTIVE_CLASS);
    return;
  }
  if (!target.range) return;
  const api = getCssHighlightApi();
  if (!api) return;
  api.registry.set(IN_CHAT_SEARCH_CSS_ACTIVE_HIGHLIGHT_NAME, new api.HighlightCtor(target.range));
}

function getRangeParentElement(range: Range | null): HTMLElement | null {
  if (!range) return null;
  const node = range.commonAncestorContainer;
  return node.nodeType === Node.ELEMENT_NODE ? (node as HTMLElement) : (node.parentElement ?? null);
}

function shouldYieldInChatSearchChunk(chunkStartedAt: number): boolean {
  return performance.now() - chunkStartedAt >= IN_CHAT_SEARCH_CHUNK_BUDGET_MS;
}

function waitForNextInChatSearchChunk(): Promise<void> {
  return new Promise((resolve) => {
    const browserWindow = window as Window & {
      requestIdleCallback?: (callback: IdleRequestCallback, options?: IdleRequestOptions) => number;
    };
    if (typeof browserWindow.requestIdleCallback === 'function') {
      browserWindow.requestIdleCallback(() => resolve(), { timeout: 80 });
      return;
    }
    window.requestAnimationFrame(() => resolve());
  });
}

function collectInChatSearchTextNodes(root: HTMLElement): Text[] {
  const nodes: Text[] = [];
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode: (node) => {
      const text = node.textContent;
      if (!text) return NodeFilter.FILTER_SKIP;
      const parent = (node as Text).parentElement;
      if (!parent) return NodeFilter.FILTER_SKIP;
      if (parent.closest('script, style, .chat-in-chat-search, .chat-input-area')) {
        return NodeFilter.FILTER_SKIP;
      }
      return NodeFilter.FILTER_ACCEPT;
    },
  });
  let current = walker.nextNode();
  while (current) {
    nodes.push(current as Text);
    current = walker.nextNode();
  }
  return nodes;
}

function clearInChatSearchHighlights(root: HTMLElement): void {
  deleteInChatSearchCssHighlights();
  const marks = root.querySelectorAll<HTMLElement>(`mark.${IN_CHAT_SEARCH_MATCH_CLASS}`);
  if (marks.length === 0) return;
  const parents = new Set<Node>();
  marks.forEach((mark) => {
    const parent = mark.parentNode;
    if (!parent) return;
    parents.add(parent);
    while (mark.firstChild) parent.insertBefore(mark.firstChild, mark);
    parent.removeChild(mark);
  });
  parents.forEach((parent) => {
    try {
      (parent as Element).normalize?.();
    } catch {
      // ignore — non-element parents do not support normalize
    }
  });
}

let lastInChatSearchProgressReportedAt = 0;

function reportInChatSearchProgress(
  matches: InChatSearchMatchTarget[],
  onProgress?: (matches: InChatSearchMatchTarget[]) => void,
  force = false,
): number {
  if (!onProgress) return performance.now();
  const now = performance.now();
  if (!force && now - lastInChatSearchProgressReportedAt < IN_CHAT_SEARCH_PROGRESS_INTERVAL_MS) {
    return lastInChatSearchProgressReportedAt;
  }
  lastInChatSearchProgressReportedAt = now;
  onProgress(matches.slice());
  return now;
}

async function applyInChatSearchHighlights(
  root: HTMLElement,
  regex: RegExp,
  options: {
    shouldCancel: () => boolean;
    onProgress?: (matches: InChatSearchMatchTarget[]) => void;
  },
): Promise<InChatSearchMatchTarget[] | null> {
  const created: InChatSearchMatchTarget[] = [];
  const textNodes = collectInChatSearchTextNodes(root);
  if (textNodes.length === 0) return created;
  const cssApi = getCssHighlightApi();

  if (cssApi) {
    const highlight = new cssApi.HighlightCtor();
    cssApi.registry.set(IN_CHAT_SEARCH_CSS_HIGHLIGHT_NAME, highlight);
    let chunkStartedAt = performance.now();

    for (const node of textNodes) {
      if (options.shouldCancel()) return null;
      if (!node.isConnected || !root.contains(node)) continue;
      const text = node.textContent ?? '';

      regex.lastIndex = 0;
      let match: RegExpExecArray | null;
      while ((match = regex.exec(text)) !== null) {
        if (options.shouldCancel()) return null;
        if (match[0].length === 0) {
          regex.lastIndex += 1;
          continue;
        }
        const range = document.createRange();
        range.setStart(node, match.index);
        range.setEnd(node, match.index + match[0].length);
        highlight.add?.(range);
        created.push({
          mode: 'css',
          element: node.parentElement,
          range,
        });

        reportInChatSearchProgress(created, options.onProgress);
        if (shouldYieldInChatSearchChunk(chunkStartedAt)) {
          await waitForNextInChatSearchChunk();
          chunkStartedAt = performance.now();
        }
      }
    }

    reportInChatSearchProgress(created, options.onProgress, true);
    return created;
  }

  let chunkStartedAt = performance.now();

  for (const node of textNodes) {
    if (options.shouldCancel()) return null;
    if (!node.isConnected || !root.contains(node)) continue;
    const text = node.textContent ?? '';
    const matches: Array<{ start: number; end: number }> = [];

    regex.lastIndex = 0;
    let match: RegExpExecArray | null;
    while ((match = regex.exec(text)) !== null) {
      if (options.shouldCancel()) return null;
      if (match[0].length === 0) {
        regex.lastIndex += 1;
        continue;
      }
      matches.push({ start: match.index, end: match.index + match[0].length });
      if (shouldYieldInChatSearchChunk(chunkStartedAt)) {
        await waitForNextInChatSearchChunk();
        chunkStartedAt = performance.now();
      }
    }

    if (matches.length === 0) continue;

    const fragment = document.createDocumentFragment();
    let cursor = 0;

    for (const rangeInfo of matches) {
      if (rangeInfo.start > cursor) {
        fragment.appendChild(document.createTextNode(text.slice(cursor, rangeInfo.start)));
      }
      const mark = document.createElement('mark');
      mark.className = IN_CHAT_SEARCH_MATCH_CLASS;
      mark.textContent = text.slice(rangeInfo.start, rangeInfo.end);
      fragment.appendChild(mark);
      created.push({ mode: 'dom', element: mark, range: null });
      cursor = rangeInfo.end;
    }

    if (cursor < text.length) {
      fragment.appendChild(document.createTextNode(text.slice(cursor)));
    }

    try {
      node.parentNode?.replaceChild(fragment, node);
    } catch {
      // best-effort: skip text nodes that were detached by a concurrent render
    }

    reportInChatSearchProgress(created, options.onProgress);
    if (shouldYieldInChatSearchChunk(chunkStartedAt)) {
      await waitForNextInChatSearchChunk();
      chunkStartedAt = performance.now();
    }
  }

  reportInChatSearchProgress(created, options.onProgress, true);
  return created;
}

function getConversationBranchAnchorIndex(
  branchPointIndex: number,
  branchKind: ConversationBranchKind | null | undefined,
  messageCount: number,
): number {
  if (messageCount <= 0) return 0;
  const target = getConversationBranchAnchorTargetIndex(branchPointIndex, branchKind);
  return Math.max(0, Math.min(target, messageCount - 1));
}

function getConversationBranchAnchorTargetIndex(
  branchPointIndex: number,
  branchKind: ConversationBranchKind | null | undefined,
): number {
  return branchKind === 'delete' ? branchPointIndex - 1 : branchPointIndex;
}

function getConversationBranchSelectionKey(branchPointIndex: number, anchorIndex: number): string {
  return `${branchPointIndex}:${anchorIndex}`;
}

// Renders markdown code blocks with inset styling and copy support
function CodeBlock({ className, children }: CodeBlockProps) {
  const [copied, setCopied] = useState(false);

  const codeText = useMemo(() => {
    if (!children) return '';
    const raw = Array.isArray(children) ? children.join('') : String(children);
    return raw.replace(/\n$/, '');
  }, [children]);

  const language = useMemo(() => {
    if (!className) return 'text';
    return className.replace('language-', '') || 'text';
  }, [className]);

  const isLatexBlock = useMemo(() => {
    const normalized = language.toLowerCase();
    return (
      normalized === 'latex' ||
      normalized === 'tex' ||
      normalized === 'katex' ||
      normalized === 'math'
    );
  }, [language]);

  const renderedLatex = useMemo(() => {
    if (!isLatexBlock || !codeText.trim()) {
      return { html: null as string | null, error: null as string | null };
    }

    try {
      const html = katex.renderToString(codeText, {
        displayMode: true,
        throwOnError: true,
        strict: 'warn',
      });

      return { html, error: null as string | null };
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : 'Invalid LaTeX expression.';

      const html = katex.renderToString(codeText, {
        displayMode: true,
        throwOnError: false,
        strict: 'ignore',
      });

      return {
        html,
        error: errorMessage,
      };
    }
  }, [codeText, isLatexBlock]);

  const handleCopy = useCallback(async () => {
    try {
      await navigator.clipboard.writeText(codeText);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch (err) {
      console.error('Failed to copy code block:', err);
    }
  }, [codeText]);

  if (isLatexBlock && renderedLatex.html) {
    return (
      <div className="markdown-codeblock markdown-codeblock-latex">
        <div className="markdown-codeblock-header">
          <span className="markdown-codeblock-lang">latex</span>
          <button
            type="button"
            className={`markdown-codeblock-copy ${copied ? 'is-copied' : ''}`}
            onClick={handleCopy}
            aria-label={copied ? 'LaTeX copied' : 'Copy LaTeX'}
          >
            {copied ? <Check size={14} /> : <Copy size={14} />}
            <span>{copied ? 'Copied' : 'Copy'}</span>
          </button>
        </div>
        <div
          className="markdown-latex-render"
          dangerouslySetInnerHTML={{ __html: renderedLatex.html }}
        />
        {renderedLatex.error && (
          <div className="markdown-latex-error">
            <p className="markdown-latex-error-message">
              Rendered with LaTeX parse warning: {renderedLatex.error}
            </p>
            <pre className="markdown-latex-source">
              <code>{codeText}</code>
            </pre>
          </div>
        )}
      </div>
    );
  }

  return (
    <div className="markdown-codeblock">
      <div className="markdown-codeblock-header">
        <span className="markdown-codeblock-lang">{language}</span>
        <button
          type="button"
          className={`markdown-codeblock-copy ${copied ? 'is-copied' : ''}`}
          onClick={handleCopy}
          aria-label={copied ? 'Code copied' : 'Copy code'}
        >
          {copied ? <Check size={14} /> : <Copy size={14} />}
          <span>{copied ? 'Copied' : 'Copy'}</span>
        </button>
      </div>
      <pre className="markdown-codeblock-pre">
        <code className={className}>{codeText}</code>
      </pre>
    </div>
  );
}

const PreBlock = ({
  children,
  ...rest
}: React.HTMLAttributes<HTMLPreElement> & { children?: ReactNode }) => {
  if (
    isValidElement<{ className?: string; children?: ReactNode }>(children) &&
    children.type === 'code'
  ) {
    return <CodeBlock {...children.props} />;
  }
  return <pre {...rest}>{children}</pre>;
};

type MarkdownTableSnapshot = {
  columns: string[];
  rows: string[][];
};

function normalizeMarkdownTableCell(value: string | null | undefined): string {
  return (value || '').replace(/\s+/g, ' ').trim();
}

function extractMarkdownTableSnapshot(
  tableElement: HTMLTableElement | null,
): MarkdownTableSnapshot | null {
  if (!tableElement) return null;

  const headerCells = Array.from(tableElement.querySelectorAll('thead tr:first-child th'));
  const bodyRows = Array.from(tableElement.querySelectorAll('tbody tr'));
  const rows = bodyRows.map((row) =>
    Array.from(row.querySelectorAll('td, th')).map((cell) =>
      normalizeMarkdownTableCell(cell.textContent),
    ),
  );

  let columns = headerCells.map((cell) => normalizeMarkdownTableCell(cell.textContent));
  if (columns.length === 0 && rows.length > 0) {
    columns = rows[0].map((_, index) => `Column ${index + 1}`);
  }
  if (columns.length === 0) return null;

  const width = columns.length;
  const normalizedRows = rows.map((row) => {
    if (row.length < width)
      return [...row, ...Array.from({ length: width - row.length }, () => '')];
    return row.slice(0, width);
  });
  return { columns, rows: normalizedRows };
}

type MarkdownTableProps = React.TableHTMLAttributes<HTMLTableElement> & {
  children?: ReactNode;
  conversationId?: string;
  workspaceId?: string;
  enableExport?: boolean;
  node?: unknown;
};

const MarkdownTable = memo(function MarkdownTable({
  children,
  conversationId,
  workspaceId,
  enableExport = false,
  node: _node,
  ...tableProps
}: MarkdownTableProps) {
  const tableRef = useRef<HTMLTableElement>(null);
  const [isExportingXlsx, setIsExportingXlsx] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');

  const getSnapshot = useCallback(() => extractMarkdownTableSnapshot(tableRef.current), []);
  const exportFilenameBase = 'markdown-table';

  const handleDownloadMarkdownTableCsv = useCallback(() => {
    const snapshot = getSnapshot();
    if (!snapshot) return;
    downloadCsv(
      snapshot.columns,
      snapshot.rows,
      sanitizeDownloadFilename(exportFilenameBase, 'csv'),
    );
  }, [getSnapshot]);

  const handleDownloadMarkdownTableXlsx = useCallback(async () => {
    if (!conversationId || isExportingXlsx) return;
    const snapshot = getSnapshot();
    if (!snapshot) return;
    setIsExportingXlsx(true);
    try {
      await api.downloadConversationExport(
        conversationId,
        {
          filename: sanitizeDownloadFilename(exportFilenameBase, 'xlsx'),
          format: 'xlsx',
          title: 'Markdown table',
          source_kind: 'table',
          table: snapshot,
        },
        workspaceId,
      );
    } catch (err) {
      console.error('Failed to download markdown table XLSX export:', err);
    } finally {
      setIsExportingXlsx(false);
    }
  }, [conversationId, getSnapshot, isExportingXlsx, workspaceId]);

  useEffect(() => {
    const table = tableRef.current;
    if (!table) return;

    const normalizedSearch = searchQuery.trim().toLowerCase();
    const rows = Array.from(table.querySelectorAll('tbody tr'));
    for (const row of rows) {
      const rowText = normalizeMarkdownTableCell(row.textContent).toLowerCase();
      const matches = !normalizedSearch || rowText.includes(normalizedSearch);
      (row as HTMLTableRowElement).style.display = matches ? '' : 'none';
    }

    return () => {
      for (const row of rows) {
        (row as HTMLTableRowElement).style.display = '';
      }
    };
  }, [searchQuery, children]);

  const exportControls = enableExport ? (
    <div className="viz-version-anchor markdown-table-export-anchor">
      <div className="datatable-controls">
        <input
          type="search"
          className="dt-input datatable-search-input"
          placeholder="Search table..."
          value={searchQuery}
          onChange={(event) => setSearchQuery(event.target.value)}
          aria-label="Search markdown table"
        />
      </div>
      <VisualizationExportControls
        onCsv={handleDownloadMarkdownTableCsv}
        onXlsx={conversationId ? handleDownloadMarkdownTableXlsx : undefined}
        isExportingXlsx={isExportingXlsx}
      />
    </div>
  ) : null;

  return (
    <div className="markdown-table-export-wrapper">
      {exportControls}
      <div className="markdown-table-scroll">
        <table {...tableProps} ref={tableRef}>
          {children}
        </table>
      </div>
    </div>
  );
});

const markdownComponents: Components = {
  pre: PreBlock,
};

// Some models emit display math glued to surrounding text, e.g.
//   $$h(x,t) =
//   \begin{cases} ...
//   \end{cases}$$
// remark-math wants the `$$` fences on their own lines. We only split when a
// line contains exactly one `$$` (so an opener/closer of a multi-line block);
// inline `$$x$$` pairs and lines inside fenced code blocks are left alone.
function normalizeMarkdownMathFences(content: string): string {
  let inFence = false;
  return content
    .split('\n')
    .map((line) => {
      if (/^\s*(```|~~~)/.test(line)) {
        inFence = !inFence;
        return line;
      }
      if (inFence) return line;
      const count = (line.match(/\$\$/g) ?? []).length;
      if (count !== 1) return line;
      return line
        .replace(/^(\s*)\$\$(\S.*)$/, '$1$$$$\n$1$2')
        .replace(/^(.*\S)\$\$\s*$/, '$1\n$$$$');
    })
    .join('\n');
}

// Memoized markdown component to prevent re-parsing on every render
// Only re-renders when content actually changes
export const MemoizedMarkdown = memo(function MemoizedMarkdown({
  content,
  conversationId,
  workspaceId,
  enableTableExports = false,
}: {
  content: string;
  conversationId?: string;
  workspaceId?: string;
  enableTableExports?: boolean;
}) {
  const normalized = useMemo(() => normalizeMarkdownMathFences(content), [content]);
  const components = useMemo<Components>(
    () => ({
      ...markdownComponents,
      table: ({ node, ...props }) => (
        <MarkdownTable
          {...props}
          node={node}
          conversationId={conversationId}
          workspaceId={workspaceId}
          enableExport={enableTableExports}
        />
      ),
    }),
    [conversationId, enableTableExports, workspaceId],
  );
  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm, remarkMath]}
      rehypePlugins={[rehypeKatex]}
      components={components}
    >
      {normalized}
    </ReactMarkdown>
  );
});

// Tool call info for display during streaming
export interface ActiveToolCall {
  tool: string;
  input?: Record<string, unknown>;
  output?: string;
  presentation?: {
    kind?: string;
    rerun_kind?: string;
    visibility?: string;
  };
  connection?: {
    tool_config_id: string;
    tool_config_name?: string;
    tool_type?: string;
    connection_mode?: string;
  };
  mcp?: ToolMcpMetadata;
  status: 'running' | 'complete';
  generating_lines?: number;
}

function hasConversationToolWriteAccessLevel(tool: UserSpaceAvailableTool): boolean {
  return tool.access_level === 'read_write';
}

function getConversationToolAclWriteBlockedDescription(): string {
  return 'This conversation only has Read access to this tool via its access policy. An admin must grant Read+Write before writes can be enabled here.';
}

export function isToolEffectivelyWritableForConversation(
  tool: UserSpaceAvailableTool,
  options: ConversationToolOptionState = {},
): boolean {
  if (!hasConversationToolWriteAccessLevel(tool)) return false;
  if (options.read_only_enabled === true) return false;
  if (options.write_access_enabled === true) return true;
  return tool.allow_write === true;
}

export function getConversationToolGroupWriteMenuItem(
  tools: UserSpaceAvailableTool[],
  toolOptions: Record<string, ConversationToolOptionState>,
  savingTools: boolean,
): Pick<ToolSelectorMenuItem, 'label' | 'checked' | 'disabled' | 'description'> | null {
  if (tools.length === 0) return null;

  const eligibleTools = tools.filter(hasConversationToolWriteAccessLevel);
  if (eligibleTools.length === 0) {
    return {
      label: 'Write access unavailable for this group',
      checked: false,
      disabled: true,
      description: getConversationToolAclWriteBlockedDescription(),
    };
  }

  const checked = eligibleTools.every((tool) =>
    isToolEffectivelyWritableForConversation(tool, toolOptions[tool.id] || {}),
  );
  const eligibleLabel =
    eligibleTools.length === tools.length
      ? 'Enable write access for all tools in this group'
      : `Enable write access for ${eligibleTools.length} eligible tool${eligibleTools.length === 1 ? '' : 's'} in this group`;

  return {
    label: eligibleLabel,
    checked,
    disabled: savingTools || false,
    description:
      eligibleTools.length === tools.length
        ? undefined
        : 'Only tools with Read+Write access can be changed here.',
  };
}

export function applyConversationToolGroupWriteToggle(
  tools: UserSpaceAvailableTool[],
  previous: Record<string, ConversationToolOptionState>,
  checked: boolean,
): Record<string, ConversationToolOptionState> {
  const nextOptions: Record<string, ConversationToolOptionState> = { ...previous };

  for (const tool of tools) {
    const current = nextOptions[tool.id] || {};
    if (!hasConversationToolWriteAccessLevel(tool)) {
      const { write_access_enabled: _write, read_only_enabled: _readOnly, ...rest } = current;
      if (Object.keys(rest).length === 0) {
        delete nextOptions[tool.id];
      } else {
        nextOptions[tool.id] = rest;
      }
      continue;
    }

    if (!checked) {
      if (tool.allow_write === true) {
        const { write_access_enabled: _write, ...rest } = current;
        if (rest.read_only_enabled === true) {
          const { read_only_enabled: _readOnly, ...afterReadOnly } = rest;
          if (Object.keys(afterReadOnly).length === 0) {
            delete nextOptions[tool.id];
          } else {
            nextOptions[tool.id] = afterReadOnly;
          }
        } else if (Object.keys(rest).length === 0) {
          delete nextOptions[tool.id];
        } else {
          nextOptions[tool.id] = rest;
        }
      } else {
        nextOptions[tool.id] = { ...current, write_access_enabled: true };
        delete nextOptions[tool.id].read_only_enabled;
      }
      continue;
    }

    if (tool.allow_write === true) {
      nextOptions[tool.id] = { ...current, read_only_enabled: true };
      delete nextOptions[tool.id].write_access_enabled;
    } else {
      const { write_access_enabled: _write, ...rest } = current;
      if (Object.keys(rest).length === 0) {
        delete nextOptions[tool.id];
      } else {
        nextOptions[tool.id] = rest;
      }
    }
  }

  return nextOptions;
}

function getToolCallPillName(
  toolCall: Pick<ActiveToolCall, 'tool' | 'connection' | 'mcp'>,
): string {
  const connectionName = toolCall.connection?.tool_config_name?.trim();
  if (connectionName) return connectionName;

  const mcpServerName = toolCall.mcp?.server_name?.trim();
  const mcpToolName = toolCall.mcp?.tool_name?.trim();
  if (mcpServerName && mcpToolName) return `${mcpServerName}:${mcpToolName}`;
  if (mcpServerName) return mcpServerName;

  if (toolCall.tool === CHAT_DIAGNOSTIC_COMMAND_TOOL_ID) return 'Local terminal';
  if (toolCall.tool === 'run_terminal_command') return 'Workspace terminal';

  return getToolVisualName(toolCall.tool);
}

// Local render event to keep streaming items in arrival order
type StreamingRenderEvent =
  | { type: 'content'; channel?: 'final'; content: string }
  | { type: 'tool'; channel?: 'commentary'; toolCall: ActiveToolCall }
  | { type: 'reasoning'; channel?: 'analysis'; content: string; durationSeconds?: number };

type ChatEventChannel = 'analysis' | 'commentary' | 'final';

type ReasoningEventLike = {
  type?: string;
  channel?: unknown;
  content?: unknown;
  reasoning?: unknown;
  reasoning_text?: unknown;
  reasoning_content?: unknown;
  reasoning_summary?: unknown;
  reasoning_summary_text?: unknown;
  reasoning_details?: unknown;
  thinking?: unknown;
  duration_seconds?: unknown;
  durationSeconds?: unknown;
};

function getChatEventChannel(event: { type?: string; channel?: unknown }): ChatEventChannel {
  if (event.channel === 'analysis' || event.channel === 'commentary' || event.channel === 'final') {
    return event.channel;
  }
  if (event.type === 'reasoning') return 'analysis';
  if (event.type === 'tool') return 'commentary';
  return 'final';
}

function reasoningTextFromValue(value: unknown): string {
  if (typeof value === 'string') return value;
  if (Array.isArray(value)) return value.map(reasoningTextFromValue).join('');
  if (!value || typeof value !== 'object') return '';

  const record = value as Record<string, unknown>;
  return firstStringValue(
    record.cot_summary,
    record.text,
    record.delta,
    record.summary_text,
    record.thinking,
    record.reasoning,
    record.reasoning_text,
    record.reasoning_content,
    record.reasoning_summary,
    record.reasoning_summary_text,
    record.summary,
    record.content,
  );
}

function firstStringValue(...values: unknown[]): string {
  for (const value of values) {
    const text = reasoningTextFromValue(value);
    if (text.length > 0) return text;
  }
  return '';
}

function getReasoningEventContent(event: ReasoningEventLike): string {
  if (getChatEventChannel(event) !== 'analysis' && event.type !== 'reasoning') return '';
  return firstStringValue(
    event.content,
    event.reasoning,
    event.reasoning_text,
    event.reasoning_content,
    event.reasoning_summary,
    event.reasoning_summary_text,
    event.reasoning_details,
    event.thinking,
  );
}

function getReasoningEventDurationSeconds(event: ReasoningEventLike): number | undefined {
  const value =
    typeof event.durationSeconds === 'number'
      ? event.durationSeconds
      : typeof event.duration_seconds === 'number'
        ? event.duration_seconds
        : undefined;
  return Number.isFinite(value) ? value : undefined;
}

function isVisualizationToolName(toolName?: string): boolean {
  return (
    toolName === 'create_chart' ||
    toolName === 'create_datatable' ||
    toolName === 'create_html_component'
  );
}

function isVisualizationToolCall(toolCall?: Pick<ActiveToolCall, 'tool'>): boolean {
  return isVisualizationToolName(toolCall?.tool);
}

function isModelArtifactToolCall(toolCall: ActiveToolCall): boolean {
  return parseModelArtifact(toolCall) !== null;
}

// `event` is a dynamically-shaped streaming JSON payload from the SSE backend;
// every field access below is defensively optional-chained.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
function normalizeStreamingToolEvent(event: any): StreamingRenderEvent {
  const nestedToolCall =
    event?.toolCall && typeof event.toolCall === 'object' ? event.toolCall : undefined;
  const hasTopLevelOutput =
    event && typeof event === 'object' && Object.prototype.hasOwnProperty.call(event, 'output');
  const hasNestedOutput =
    nestedToolCall && Object.prototype.hasOwnProperty.call(nestedToolCall, 'output');
  const outputValue = hasTopLevelOutput ? event?.output : nestedToolCall?.output;

  return {
    type: 'tool' as const,
    channel: 'commentary' as const,
    toolCall: {
      tool: event?.tool ?? nestedToolCall?.tool ?? '',
      input: event?.input ?? nestedToolCall?.input,
      output: normalizeToolOutputValue(outputValue),
      presentation: event?.presentation ?? nestedToolCall?.presentation,
      connection: event?.connection ?? nestedToolCall?.connection,
      mcp: event?.mcp ?? nestedToolCall?.mcp,
      status: hasTopLevelOutput || hasNestedOutput ? 'complete' : 'running',
      generating_lines: event?.generating_lines ?? nestedToolCall?.generating_lines,
    },
  };
}

function normalizeToolOutputValue(value: unknown): string | undefined {
  if (value === undefined || value === null) return undefined;
  if (typeof value === 'string') return value;
  if (typeof value === 'number' || typeof value === 'boolean') return String(value);

  try {
    return JSON.stringify(value, null, 2);
  } catch {
    return String(value);
  }
}

// Parse table metadata from SQL tool output
// Format: <!--TABLEDATA:{"columns":[...],"rows":[...]}-->
interface TableData {
  columns: string[];
  rows: unknown[][];
}

const RETRY_CONTEXT_EVENT_LIMIT = 12;
const RETRY_CONTEXT_OUTPUT_LIMIT = 12000;

type VisualizationRetrySiblingEvent = {
  type: string;
  tool?: string;
  input?: Record<string, unknown>;
  output?: string;
  connection?: ToolConnectionRef;
};

function truncateRetryContextOutput(output: string | undefined): string | undefined {
  if (!output || output.length <= RETRY_CONTEXT_OUTPUT_LIMIT) return output;
  return `${output.slice(0, RETRY_CONTEXT_OUTPUT_LIMIT)}\n...[truncated ${output.length - RETRY_CONTEXT_OUTPUT_LIMIT} chars]`;
}

function buildVisualizationRetryContextEvents(
  siblingEvents?: VisualizationRetrySiblingEvent[],
): RetryVisualizationRequest['context_events'] {
  if (!siblingEvents) return [];
  return siblingEvents
    .filter((event) => event.type === 'tool')
    .slice(-RETRY_CONTEXT_EVENT_LIMIT)
    .map((event) => ({
      type: event.type,
      tool: event.tool,
      input: event.input,
      output: truncateRetryContextOutput(event.output),
      connection: event.connection,
    }));
}

function parseTableMetadata(output: string): { tableData: TableData | null; displayText: string } {
  const startMarker = '<!--TABLEDATA:';
  const endMarker = '-->';
  if (!output.startsWith(startMarker)) {
    return { tableData: null, displayText: output };
  }

  const withoutMalformedMetadata = () => {
    const lineEndIdx = output.indexOf('\n');
    return lineEndIdx === -1 ? '' : output.slice(lineEndIdx + 1).replace(/^\r?\n/, '');
  };

  const lineEndIdx = output.indexOf('\n');
  const metadataSearchEnd = lineEndIdx === -1 ? output.length - 1 : lineEndIdx - 1;
  const endIdx = output.lastIndexOf(endMarker, metadataSearchEnd);
  if (endIdx < startMarker.length) {
    return { tableData: null, displayText: withoutMalformedMetadata() };
  }

  const jsonStr = output.substring(startMarker.length, endIdx);

  try {
    const tableData = JSON.parse(jsonStr) as TableData;
    let contentStart = endIdx + endMarker.length;
    if (output.startsWith('\r\n', contentStart)) {
      contentStart += 2;
    } else if (output[contentStart] === '\r' || output[contentStart] === '\n') {
      contentStart += 1;
    }

    const displayText = output.slice(contentStart);
    return { tableData, displayText };
  } catch {
    return {
      tableData: null,
      displayText: output.slice(endIdx + endMarker.length).replace(/^\r?\n/, ''),
    };
  }
}

// Parse chart data from create_chart tool output
interface ChartConfig {
  type: 'bar' | 'line' | 'pie' | 'doughnut' | 'scatter' | 'radar' | 'polarArea';
  data: {
    labels: string[];
    datasets: {
      label: string;
      data: number[];
      backgroundColor?: string | string[];
      borderColor?: string;
      borderWidth?: number;
    }[];
  };
  options?: Record<string, unknown>;
}

// Global URL regex for efficient linkification
const URL_PATTERN = /(https?:\/\/[^\s<]+[^<.,:;"')\]\s])/g;

function safeHttpHref(value: string | null | undefined): string | undefined {
  const raw = typeof value === 'string' ? value.trim() : '';
  if (!raw) return undefined;
  try {
    const parsed = new URL(raw);
    return parsed.protocol === 'http:' || parsed.protocol === 'https:'
      ? parsed.toString()
      : undefined;
  } catch {
    return undefined;
  }
}

const MODEL_REMOVED_FROM_CHAT_MODELS_MESSAGE =
  'Selected model has been removed from Chat Models. Select another model to continue.';

function branchStartsGeneration(branchKind: ConversationBranchKind): boolean {
  return branchKind === 'edit' || branchKind === 'replay';
}

const resolveConversationModelSelection = resolveProviderModelSelection<AvailableModel>;

interface DesktopModelMetaLike {
  automatic_default_model?: string | null;
  default_model?: string | null;
}

function resolveDesktopAdmittedModel(
  storedModel: string | null | undefined,
  models: AvailableModel[],
  defaultBareModel?: string | null,
): AvailableModel | undefined {
  const parsed = parseScopedModelIdentifier(storedModel);
  const modelId = parsed.modelId.trim();
  if (!modelId) return undefined;
  if (parsed.provider) {
    return models.find(
      (model) => providersSame(model.provider, parsed.provider) && model.id === modelId,
    );
  }
  if (defaultBareModel && modelId !== defaultBareModel) {
    return undefined;
  }
  return models.find((model) => model.id === modelId);
}

function pickDesktopDefaultModel(
  models: AvailableModel[],
  meta?: DesktopModelMetaLike | null,
): AvailableModel | undefined {
  const autoMatch = resolveDesktopAdmittedModel(
    meta?.automatic_default_model,
    models,
    meta?.default_model,
  );
  if (autoMatch) return autoMatch;
  if (meta?.default_model) {
    const bareMatch = models.find((model) => model.id === meta.default_model);
    if (bareMatch) return bareMatch;
  }
  return models[0];
}

function conversationUpdatedAtMs(conversation: Conversation | null | undefined): number {
  const parsed = Date.parse(conversation?.updated_at || '');
  return Number.isFinite(parsed) ? parsed : 0;
}

function windowEntryKey(message: ChatMessage, index: number): string {
  if (message.message_id) return message.message_id;
  const source = `${message.role}\u0000${message.timestamp}\u0000${JSON.stringify(message.content)}`;
  let hash = 2166136261;
  for (let position = 0; position < source.length; position += 1) {
    hash = Math.imul(hash ^ source.charCodeAt(position), 16777619);
  }
  return `legacy:${(hash >>> 0).toString(16)}:${index}`;
}

export function mergeConversationFromWorkspaceSnapshot(
  current: Conversation,
  incoming: Conversation,
): Conversation {
  const incomingUpdatedAt = conversationUpdatedAtMs(incoming);
  const currentUpdatedAt = conversationUpdatedAtMs(current);
  const incomingIsNewer = incomingUpdatedAt > currentUpdatedAt;
  const mergedChildConversationIds = Array.from(
    new Set([
      ...(current.subagent_conversation_ids || []),
      ...(incoming.subagent_conversation_ids || []),
    ]),
  );
  const branchIdentityChanged = incoming.active_branch_id !== current.active_branch_id;
  // A branch identity and its messages are one authoritative unit.  In
  // particular, do not combine a new active_branch_id with an older local
  // message list: that renders the selected branch with the wrong suffix.
  // Empty payloads are normally lightweight workspace snapshots, except when
  // they genuinely select a different (and possibly empty) branch.
  if (!branchIdentityChanged && current.messages.length > 0 && incoming.messages.length === 0) {
    return {
      ...current,
      ...incoming,
      model: incomingIsNewer ? incoming.model || current.model : current.model || incoming.model,
      messages: current.messages,
      subagent_conversation_ids: mergedChildConversationIds,
    };
  }
  const shouldUseIncomingPair = branchIdentityChanged
    ? incomingUpdatedAt >= currentUpdatedAt
    : incomingIsNewer ||
      incoming.messages.length > current.messages.length ||
      (incoming.messages.length === current.messages.length &&
        incomingUpdatedAt >= currentUpdatedAt);

  return {
    ...current,
    ...incoming,
    model: incomingIsNewer ? incoming.model || current.model : current.model || incoming.model,
    active_branch_id: shouldUseIncomingPair ? incoming.active_branch_id : current.active_branch_id,
    // Preserve optimistic local messages when the workspace snapshot has the same timestamp,
    // while always keeping them paired with their original branch identity.
    messages: shouldUseIncomingPair ? incoming.messages : current.messages,
    subagent_conversation_ids: mergedChildConversationIds,
  };
}

// Helper component to parse URLs and render them as clickable links
export const LinkifiedText = memo(function LinkifiedText({ text }: { text: string }) {
  if (typeof text !== 'string') return <>{text}</>;

  const parts = text.split(URL_PATTERN);
  if (parts.length === 1) {
    return <>{text}</>;
  }

  return (
    <>
      {parts.map((part, i) => {
        if (part.match(URL_PATTERN)) {
          const href = safeHttpHref(part);
          if (!href) return part;
          return (
            <a
              key={i}
              href={href}
              target="_blank"
              rel="noopener noreferrer"
              className="chat-link"
              onClick={(e) => e.stopPropagation()}
            >
              {part}
            </a>
          );
        }
        return part;
      })}
    </>
  );
});

function ChatImageModal({
  imageUrl,
  alt,
  onClose,
}: {
  imageUrl: string;
  alt: string;
  onClose: () => void;
}) {
  const overlayRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        onClose();
      }
    };

    document.addEventListener('keydown', handleKeyDown);
    overlayRef.current?.focus();
    return () => {
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [onClose]);

  return createPortal(
    <div
      ref={overlayRef}
      className="image-modal-overlay"
      data-chat-image-modal
      onClick={onClose}
      onKeyDown={(event) => event.key === 'Escape' && onClose()}
      role="dialog"
      aria-modal="true"
      tabIndex={-1}
    >
      <div className="image-modal-content" onClick={(event) => event.stopPropagation()}>
        <button className="image-modal-close" onClick={onClose} title="Close">
          <X size={24} />
        </button>
        <img src={imageUrl} alt={alt} />
      </div>
    </div>,
    document.body,
  );
}

interface VisualizationDataConnection {
  component_kind?: string;
  component_id?: string;
  component_name?: string;
  component_type?: string;
  request?: Record<string, unknown> | string;
  result_mapping?: Record<string, unknown>;
  visualization_mapping?: Record<string, unknown>;
  source_tool?: string;
  source_tool_config_id?: string;
  source_tool_type?: string;
  source_input?: Record<string, unknown>;
  refresh_interval_seconds?: number;
}

interface ChartData {
  __chart__: true;
  config: ChartConfig;
  description?: string;
  data_connection?: VisualizationDataConnection;
}

// Parse datatable data from create_datatable tool output
interface DataTableConfig {
  columns: { title: string }[];
  data: unknown[][];
  pageLength?: number;
  searching?: boolean;
  ordering?: boolean;
  paging?: boolean;
  info?: boolean;
  [key: string]: unknown; // Allow additional DataTables options
}

interface DataTableData {
  __datatable__: true;
  title: string;
  config: DataTableConfig;
  description?: string;
  data_connection?: VisualizationDataConnection;
}

// `html_component` follows the datatable rule: a component id plus a request payload
// is enough for the backend to re-run the query and re-push `data` into the frame.
function hasRefreshableVisualizationConnection(
  dataConnection: VisualizationDataConnection | undefined,
  toolType: VisualizationToolType,
): boolean {
  if (!dataConnection) return false;
  const componentId = String(
    dataConnection.component_id || dataConnection.source_tool_config_id || '',
  ).trim();
  const requestPayload = dataConnection.request ?? dataConnection.source_input;
  if (!componentId || requestPayload == null) return false;
  if (toolType === 'chart') {
    return Boolean(dataConnection.result_mapping || dataConnection.visualization_mapping);
  }
  return true;
}

interface StoredChatLayout {
  showSidebar: boolean;
  sidebarWidth: number;
  inputAreaHeight: number;
  isInputAreaCollapsed: boolean;
  isMessagesCollapsed: boolean;
  isManualResize: boolean;
}

const CHAT_LAYOUT_COOKIE_PREFIX = 'chat_layout_';

function getChatLayoutCookieName(userId: string): string {
  return `${CHAT_LAYOUT_COOKIE_PREFIX}${encodeURIComponent(userId)}`;
}

function readStoredChatLayout(cookieName: string): StoredChatLayout | null {
  const raw = getCookieValue(cookieName);
  if (!raw) return null;

  try {
    const parsed = JSON.parse(raw) as Partial<StoredChatLayout>;
    const inputAreaHeight =
      typeof parsed.inputAreaHeight === 'number' ? parsed.inputAreaHeight : 72;
    return {
      showSidebar: parsed.showSidebar ?? true,
      sidebarWidth: typeof parsed.sidebarWidth === 'number' ? parsed.sidebarWidth : 280,
      inputAreaHeight,
      isInputAreaCollapsed: Boolean(parsed.isInputAreaCollapsed),
      isMessagesCollapsed: Boolean(parsed.isMessagesCollapsed),
      // Older cookies predate this flag and encoded manual sizing implicitly.
      isManualResize:
        typeof parsed.isManualResize === 'boolean' ? parsed.isManualResize : inputAreaHeight > 96,
    };
  } catch {
    return null;
  }
}

function parseChartData(output: string): ChartData | null {
  try {
    const parsed = JSON.parse(output);
    if (parsed && parsed.__chart__ === true && parsed.config) {
      return parsed as ChartData;
    }
  } catch {
    // Not JSON or not chart data
  }
  return null;
}

function parseDataTableData(output: string): DataTableData | null {
  try {
    const parsed = JSON.parse(output);
    if (parsed && parsed.__datatable__ === true && parsed.config) {
      return parsed as DataTableData;
    }
  } catch {
    // Failed to parse JSON as datatable data
  }
  return null;
}

function parseHtmlComponentData(output: string): HtmlComponentData | null {
  try {
    const parsed = JSON.parse(output);
    if (parsed && parsed.__html_component__ === true && typeof parsed.html === 'string') {
      return parsed as HtmlComponentData;
    }
  } catch {
    // Failed to parse JSON as html component data
  }
  return null;
}

function sanitizeDownloadFilename(filename: string, extension: string): string {
  const safeExtension = extension.replace(/[^a-z0-9]+/gi, '').toLowerCase() || 'txt';
  const raw = (filename || 'export').trim().replace(/[\\/]+/g, '_');
  const safe =
    raw
      // Intentionally strip ASCII control characters from user-supplied filenames.
      // eslint-disable-next-line no-control-regex
      .replace(/[\x00-\x1f\x7f]/g, '')
      .replace(/\s+/g, '_')
      .replace(/[^A-Za-z0-9._ -]/g, '_')
      .replace(/^[. _-]+|[. _-]+$/g, '') || 'export';
  const withoutExtension = safe.replace(/\.[A-Za-z0-9]+$/, '');
  return `${withoutExtension || 'export'}.${safeExtension}`;
}

function spreadsheetSafeValue(value: unknown): string {
  if (value == null) return '';
  const text = typeof value === 'string' ? value : String(value);
  return /^[=+\-@]/.test(text) ? `\t${text}` : text;
}

function serializeCsv(columns: unknown[], rows: unknown[][]): string {
  const escapeCell = (value: unknown) => {
    const text = spreadsheetSafeValue(value);
    return /[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
  };
  return [columns, ...rows].map((row) => row.map(escapeCell).join(',')).join('\r\n') + '\r\n';
}

function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

function downloadCsv(columns: unknown[], rows: unknown[][], filename: string): void {
  downloadBlob(
    new Blob([`\ufeff${serializeCsv(columns, rows)}`], { type: 'text/csv;charset=utf-8' }),
    sanitizeDownloadFilename(filename, 'csv'),
  );
}

function getDataTableColumns(tableData: DataTableData): string[] {
  return (tableData.config.columns || []).map((column, index) => {
    if (typeof column === 'string') return column;
    return String((column as { title?: unknown }).title || `Column ${index + 1}`);
  });
}

function getChartTable(chartData: ChartData): { columns: string[]; rows: unknown[][] } {
  const labels = Array.isArray(chartData.config.data.labels) ? chartData.config.data.labels : [];
  const datasets = Array.isArray(chartData.config.data.datasets)
    ? chartData.config.data.datasets
    : [];
  const columns = [
    'Label',
    ...datasets.map((dataset, index) => dataset.label || `Dataset ${index + 1}`),
  ];
  const rows = labels.map((label, rowIndex) => [
    label,
    ...datasets.map((dataset) =>
      Array.isArray(dataset.data) ? (dataset.data[rowIndex] ?? '') : '',
    ),
  ]);
  return { columns, rows };
}

// Tabular html component `data` ({ columns: string[], rows: object[] | unknown[][] }) as an
// exportable table; non-tabular payloads (arbitrary dict/list) yield null so export controls hide.
function getHtmlComponentTable(
  data: HtmlComponentData,
): { columns: string[]; rows: unknown[][] } | null {
  const payload = data.data;
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) return null;
  const { columns, rows } = payload as { columns?: unknown; rows?: unknown };
  if (!Array.isArray(columns) || !Array.isArray(rows)) return null;
  if (columns.length === 0 || !columns.every((column) => typeof column === 'string')) return null;
  const columnNames = columns as string[];
  return {
    columns: columnNames,
    rows: rows.map((row) => {
      if (Array.isArray(row)) return row;
      if (row && typeof row === 'object') {
        const record = row as Record<string, unknown>;
        return columnNames.map((column) => record[column] ?? '');
      }
      return [row];
    }),
  };
}

function validateDataTableData(tableData: DataTableData): string | null {
  const columns = tableData.config.columns;
  const rows = tableData.config.data;

  if (!Array.isArray(columns)) {
    return 'Table render failed: columns must be an array.';
  }
  if (!Array.isArray(rows)) {
    return 'Table render failed: rows must be an array.';
  }

  const columnCount = columns.length;
  for (let rowIndex = 0; rowIndex < rows.length; rowIndex += 1) {
    const row = rows[rowIndex];
    if (!Array.isArray(row)) {
      return `Table render failed: row ${rowIndex + 1} is not an array.`;
    }
    if (row.length !== columnCount) {
      return `Table render failed: row ${rowIndex + 1} has ${row.length} cells but ${columnCount} columns are configured.`;
    }
  }

  return null;
}

function normalizeDataTableErrorMessage(message: string): string {
  const trimmed = message.trim();
  const withoutPrefix = trimmed.replace(
    /^DataTables warning:\s*table id=[^-]+-\s*/i,
    'Table render failed: ',
  );
  return withoutPrefix
    .replace(/\s*For more information about this error, please see.*$/i, '')
    .trim();
}

// Component to render a simple data table (for SQL results with table metadata)
const DataTable = memo(function DataTable({ data }: { data: TableData }) {
  return (
    <div className="tool-result-table-wrapper">
      <table className="tool-result-table">
        <thead>
          <tr>
            {data.columns.map((col, i) => (
              <th key={i}>{col}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {data.rows.map((row, rowIdx) => (
            <tr key={rowIdx}>
              {row.map((cell, cellIdx) => (
                <td key={cellIdx}>
                  {cell === null ? (
                    <span className="null-value">NULL</span>
                  ) : typeof cell === 'string' ? (
                    <LinkifiedText text={cell} />
                  ) : (
                    String(cell)
                  )}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <div className="tool-result-row-count">
        ({data.rows.length} row{data.rows.length !== 1 ? 's' : ''})
      </div>
    </div>
  );
});

// Component to render a Chart.js chart
interface LiveRefreshControlsProps {
  canRefresh?: boolean;
  isRefreshDisabled?: boolean;
  refreshDisabledReason?: string | null;
  isRefreshing?: boolean;
  refreshError?: string | null;
  onRefresh?: (event: React.MouseEvent) => void;
  branches?: VisualizationBranchSummary[];
  activeBranchId?: string | null;
  isSwitchingBranch?: boolean;
  onSelectBranch?: (branchId: string) => void;
}

const VisualizationBranchControls = memo(function VisualizationBranchControls({
  branches = [],
  activeBranchId = null,
  isSwitching = false,
  onSelectBranch,
}: {
  branches?: VisualizationBranchSummary[];
  activeBranchId?: string | null;
  isSwitching?: boolean;
  onSelectBranch?: (branchId: string) => void;
}) {
  if (!branches || branches.length < 2 || !onSelectBranch) return null;
  const activeIndex = Math.max(
    0,
    branches.findIndex((branch) => branch.id === activeBranchId),
  );
  const activeBranch = branches[activeIndex] || branches[0];
  const previousBranch = branches[activeIndex - 1];
  const nextBranch = branches[activeIndex + 1];
  return (
    <div className="visualization-branch-controls" aria-label="Visualization versions">
      <button
        type="button"
        className="visualization-branch-btn"
        onClick={() => previousBranch && onSelectBranch(previousBranch.id)}
        disabled={isSwitching || !previousBranch}
        title="Previous version"
      >
        <ChevronLeft size={12} />
      </button>
      <span className="visualization-branch-label">
        Version {activeIndex + 1} of {branches.length}
        {activeBranch?.created_at && (
          <>
            {' '}
            &middot;{' '}
            <span title={activeBranch.created_at}>
              {formatChatTimestamp(activeBranch.created_at)}
            </span>
          </>
        )}
      </span>
      <button
        type="button"
        className="visualization-branch-btn"
        onClick={() => nextBranch && onSelectBranch(nextBranch.id)}
        disabled={isSwitching || !nextBranch}
        title="Next version"
      >
        <ChevronRight size={12} />
      </button>
      {isSwitching && <MiniLoadingSpinner variant="icon" size={12} />}
    </div>
  );
});

// Shared anchor row that appears below a chart/datatable: refresh button + version nav + inline error.
// Mirrors the chat-branch-nav placement pattern for visual consistency.
const VisualizationVersionAnchor = memo(function VisualizationVersionAnchor({
  canRefresh,
  isRefreshDisabled,
  refreshDisabledReason,
  isRefreshing,
  refreshError,
  onRefresh,
  branches,
  activeBranchId,
  isSwitchingBranch,
  onSelectBranch,
  extraControls,
}: LiveRefreshControlsProps & { extraControls?: React.ReactNode }) {
  const hasBranchControls = !!(branches && branches.length >= 2 && onSelectBranch);
  const showRefresh = !!(canRefresh && onRefresh);
  if (!showRefresh && !hasBranchControls && !refreshError && !extraControls) return null;
  return (
    <div className="viz-version-anchor">
      {showRefresh && (
        <button
          className="live-data-refresh-btn"
          onClick={onRefresh}
          disabled={isRefreshing || isRefreshDisabled}
          title={refreshDisabledReason || 'Refresh live data'}
        >
          {isRefreshing ? (
            <MiniLoadingSpinner variant="icon" size={12} />
          ) : (
            <ThemeChromeIcon fallback={<RefreshCw size={12} />} codicon="refresh" size={12} />
          )}
          <span>Refresh live data</span>
        </button>
      )}
      <VisualizationBranchControls
        branches={branches}
        activeBranchId={activeBranchId}
        isSwitching={isSwitchingBranch}
        onSelectBranch={onSelectBranch}
      />
      {extraControls}
      {refreshError && <p className="live-data-refresh-error">{refreshError}</p>}
    </div>
  );
});

const VisualizationExportControls = memo(function VisualizationExportControls({
  onCsv,
  onXlsx,
  onPng,
  disabled = false,
  isExportingXlsx = false,
}: {
  onCsv?: () => void;
  onXlsx?: () => void;
  onPng?: () => void;
  disabled?: boolean;
  isExportingXlsx?: boolean;
}) {
  const [isMenuOpen, setIsMenuOpen] = useState(false);
  const hoverTimerRef = useRef<number | null>(null);
  const closeTimerRef = useRef<number | null>(null);

  const clearHoverTimer = useCallback(() => {
    if (hoverTimerRef.current != null) {
      window.clearTimeout(hoverTimerRef.current);
      hoverTimerRef.current = null;
    }
  }, []);

  const clearCloseTimer = useCallback(() => {
    if (closeTimerRef.current != null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  }, []);

  const scheduleMenuOpen = useCallback(() => {
    if (disabled) return;
    clearHoverTimer();
    clearCloseTimer();
    hoverTimerRef.current = window.setTimeout(() => {
      setIsMenuOpen(true);
      hoverTimerRef.current = null;
    }, 300);
  }, [clearCloseTimer, clearHoverTimer, disabled]);

  const scheduleMenuClose = useCallback(() => {
    clearHoverTimer();
    clearCloseTimer();
    closeTimerRef.current = window.setTimeout(() => {
      setIsMenuOpen(false);
      closeTimerRef.current = null;
    }, 220);
  }, [clearCloseTimer, clearHoverTimer]);

  const closeMenu = useCallback(() => {
    clearHoverTimer();
    clearCloseTimer();
    setIsMenuOpen(false);
  }, [clearCloseTimer, clearHoverTimer]);

  const handleButtonClick = useCallback(() => {
    if (disabled) return;
    clearHoverTimer();
    clearCloseTimer();
    setIsMenuOpen((current) => !current);
  }, [clearCloseTimer, clearHoverTimer, disabled]);

  const handleOptionClick = useCallback(
    (handler?: () => void) => {
      if (!handler || disabled) return;
      handler();
      closeMenu();
    },
    [closeMenu, disabled],
  );

  useEffect(
    () => () => {
      clearHoverTimer();
      clearCloseTimer();
    },
    [clearCloseTimer, clearHoverTimer],
  );

  if (!onCsv && !onXlsx && !onPng) return null;
  return (
    <div
      className="visualization-export-controls"
      aria-label="Export visualization"
      onMouseEnter={scheduleMenuOpen}
      onMouseLeave={scheduleMenuClose}
      onFocus={scheduleMenuOpen}
      onBlur={scheduleMenuClose}
    >
      <button
        type="button"
        className="visualization-export-btn"
        onClick={handleButtonClick}
        disabled={disabled}
        title="Download export"
        aria-label="Download export"
        aria-haspopup="menu"
        aria-expanded={isMenuOpen}
      >
        {isExportingXlsx ? (
          <MiniLoadingSpinner variant="icon" size={12} />
        ) : (
          <ThemeChromeIcon fallback={<Download size={12} />} codicon="ellipsis" size={12} />
        )}
      </button>
      {isMenuOpen && (
        <div
          className="visualization-export-menu"
          role="menu"
          aria-label="Export formats"
          onMouseEnter={scheduleMenuOpen}
          onMouseLeave={scheduleMenuClose}
        >
          {onCsv && (
            <button
              type="button"
              className="visualization-export-menu-item"
              onClick={() => handleOptionClick(onCsv)}
              disabled={disabled}
              role="menuitem"
            >
              <span>CSV</span>
            </button>
          )}
          {onXlsx && (
            <button
              type="button"
              className="visualization-export-menu-item"
              onClick={() => handleOptionClick(onXlsx)}
              disabled={disabled || isExportingXlsx}
              role="menuitem"
            >
              <span>XLSX</span>
            </button>
          )}
          {onPng && (
            <button
              type="button"
              className="visualization-export-menu-item"
              onClick={() => handleOptionClick(onPng)}
              disabled={disabled}
              role="menuitem"
            >
              <span>PNG</span>
            </button>
          )}
        </div>
      )}
    </div>
  );
});

const ChartDisplay = memo(function ChartDisplay({
  chartData,
  canRefresh = false,
  isRefreshDisabled = false,
  refreshDisabledReason = null,
  isRefreshing = false,
  refreshError = null,
  onRefresh,
  branches = [],
  activeBranchId = null,
  isSwitchingBranch = false,
  onSelectBranch,
}: { chartData: ChartData } & LiveRefreshControlsProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const chartInstanceRef = useRef<ChartInstance | null>(null);
  const [isExpanded, setIsExpanded] = useState(false);
  const chartFilenameBase = chartData.description?.trim() || 'chart';

  // Get theme colors from CSS variables
  const getThemeColors = useCallback(() => {
    const root = document.documentElement;
    const styles = getComputedStyle(root);
    return {
      textColor: styles.getPropertyValue('--color-text-secondary').trim() || '#9ca3af',
      textMuted: styles.getPropertyValue('--color-text-muted').trim() || '#6b7280',
      gridColor: styles.getPropertyValue('--color-border').trim() || '#374151',
      fontFamily: getThemeFontFamily(),
    };
  }, []);

  const createChart = useCallback(() => {
    try {
      if (canvasRef.current && containerRef.current) {
        // Destroy previous chart if exists
        if (chartInstanceRef.current) {
          chartInstanceRef.current.destroy();
        }

        const colors = getThemeColors();
        Chart.defaults.font.family = colors.fontFamily;
        const dpr = window.devicePixelRatio || 1;

        // Calculate display size
        const containerWidth = containerRef.current.clientWidth - 32;
        const displayHeight = Math.min(350, containerWidth * 0.6);

        // Set canvas backing store size (scaled for DPI)
        canvasRef.current.width = containerWidth * dpr;
        canvasRef.current.height = displayHeight * dpr;

        // Set CSS display size
        canvasRef.current.style.width = containerWidth + 'px';
        canvasRef.current.style.height = displayHeight + 'px';

        // Theme-aware options for axes and legends
        const themeFont = { family: colors.fontFamily };
        const themeOptions = {
          color: colors.textColor,
          font: themeFont,
          plugins: {
            legend: {
              labels: {
                color: colors.textColor,
                font: themeFont,
              },
            },
            title: {
              color: colors.textColor,
              font: themeFont,
            },
          },
          scales: {
            x: {
              ticks: { color: colors.textColor, font: themeFont },
              grid: { color: colors.gridColor },
            },
            y: {
              ticks: { color: colors.textColor, font: themeFont },
              grid: { color: colors.gridColor },
            },
          },
        };

        // Deep merge theme options with user config
        const config = {
          ...chartData.config,
          options: {
            responsive: false,
            maintainAspectRatio: false,
            devicePixelRatio: dpr,
            animation: { duration: 400 },
            ...themeOptions,
            ...chartData.config.options,
            plugins: {
              ...Object(themeOptions.plugins),
              ...Object(chartData.config.options?.plugins),
            },
            scales: {
              ...Object(themeOptions.scales),
              ...Object(chartData.config.options?.scales),
            },
          },
        };

        chartInstanceRef.current = new Chart(canvasRef.current, config as ChartConfiguration);
      }
    } catch (err) {
      console.error('Failed to create chart:', err);
    }
  }, [chartData, getThemeColors]);

  useEffect(() => {
    // Small delay to ensure container is sized
    const timeoutId = setTimeout(createChart, 50);

    return () => {
      clearTimeout(timeoutId);
      if (chartInstanceRef.current) {
        chartInstanceRef.current.destroy();
        chartInstanceRef.current = null;
      }
    };
  }, [chartData, createChart]);

  // Recreate the chart when the theme pack or color mode changes so canvas-rendered
  // fonts and colors (which cannot inherit CSS) track the active theme.
  useEffect(() => {
    const unsubscribe = subscribeToThemeChanges(() => {
      createChart();
    });
    return unsubscribe;
  }, [createChart]);

  const handleDownloadChartCsv = useCallback(() => {
    const { columns, rows } = getChartTable(chartData);
    downloadCsv(columns, rows, sanitizeDownloadFilename(chartFilenameBase, 'csv'));
  }, [chartData, chartFilenameBase]);

  const handleDownloadChartPng = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const filename = sanitizeDownloadFilename(chartFilenameBase, 'png');
    canvas.toBlob((blob) => {
      if (blob) downloadBlob(blob, filename);
    }, 'image/png');
  }, [chartFilenameBase]);

  return (
    <div className={`chart-with-anchor${isExpanded ? ' chart-with-anchor-expanded' : ''}`}>
      <div
        className={`chart-container${isExpanded ? ' chart-container-expanded' : ''}`}
        ref={containerRef}
      >
        <button
          className="chart-resize-btn"
          onClick={() => setIsExpanded((e) => !e)}
          title={isExpanded ? 'Collapse chart' : 'Expand chart'}
        >
          <ThemeChromeIcon
            fallback={isExpanded ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
            codicon={isExpanded ? 'screen-normal' : 'screen-full'}
            size={14}
          />
        </button>
        <canvas ref={canvasRef}></canvas>
        {chartData.description && (
          <p className="chart-description">
            <LinkifiedText text={chartData.description} />
          </p>
        )}
      </div>
      <VisualizationVersionAnchor
        canRefresh={canRefresh}
        isRefreshDisabled={isRefreshDisabled}
        refreshDisabledReason={refreshDisabledReason}
        isRefreshing={isRefreshing}
        refreshError={refreshError}
        onRefresh={onRefresh}
        branches={branches}
        activeBranchId={activeBranchId}
        isSwitchingBranch={isSwitchingBranch}
        onSelectBranch={onSelectBranch}
        extraControls={
          <VisualizationExportControls
            onCsv={handleDownloadChartCsv}
            onPng={handleDownloadChartPng}
          />
        }
      />
    </div>
  );
});

// Component to render an interactive DataTable using DataTables.js
interface DataTablePageInfo {
  page: number;
  pages: number;
  recordsDisplay: number;
}

// Shared search + paging controls rendered both in the datatable header and the viz-version-anchor.
const DataTableControls = memo(function DataTableControls({
  searchingEnabled,
  pagingEnabled,
  searchQuery,
  onSearchChange,
  pageInfo,
  onPage,
}: {
  searchingEnabled: boolean;
  pagingEnabled: boolean;
  searchQuery: string;
  onSearchChange: (value: string) => void;
  pageInfo: DataTablePageInfo;
  onPage: (page: number) => void;
}) {
  const hasMultiplePages = pagingEnabled && pageInfo.pages > 1;
  if (!searchingEnabled && !hasMultiplePages) return null;
  const atFirst = pageInfo.page <= 0;
  const atLast = pageInfo.page >= pageInfo.pages - 1;
  return (
    <div className="datatable-controls">
      {searchingEnabled && (
        <input
          className="dt-input datatable-search-input"
          type="search"
          placeholder="Search…"
          value={searchQuery}
          onChange={(e) => onSearchChange(e.target.value)}
          aria-label="Search table"
        />
      )}
      {hasMultiplePages && (
        <div className="datatable-paging" aria-label="Table pagination">
          <button
            type="button"
            className="datatable-paging-btn"
            onClick={() => onPage(0)}
            disabled={atFirst}
            title="First page"
            aria-label="First page"
          >
            <ChevronsLeft size={12} />
          </button>
          <button
            type="button"
            className="datatable-paging-btn"
            onClick={() => onPage(pageInfo.page - 1)}
            disabled={atFirst}
            title="Previous page"
            aria-label="Previous page"
          >
            <ChevronLeft size={12} />
          </button>
          <span className="datatable-paging-info">
            Page {pageInfo.page + 1} of {pageInfo.pages}
          </span>
          <button
            type="button"
            className="datatable-paging-btn"
            onClick={() => onPage(pageInfo.page + 1)}
            disabled={atLast}
            title="Next page"
            aria-label="Next page"
          >
            <ChevronRight size={12} />
          </button>
          <button
            type="button"
            className="datatable-paging-btn"
            onClick={() => onPage(pageInfo.pages - 1)}
            disabled={atLast}
            title="Last page"
            aria-label="Last page"
          >
            <ChevronsRight size={12} />
          </button>
        </div>
      )}
    </div>
  );
});

const DataTableDisplay = memo(function DataTableDisplay({
  tableData,
  conversationId,
  workspaceId,
  canRefresh = false,
  isRefreshDisabled = false,
  refreshDisabledReason = null,
  isRefreshing = false,
  refreshError = null,
  onRefresh,
  branches = [],
  activeBranchId = null,
  isSwitchingBranch = false,
  onSelectBranch,
  onDisplayError,
}: {
  tableData: DataTableData;
  conversationId?: string;
  workspaceId?: string;
  onDisplayError?: (message: string) => void;
} & LiveRefreshControlsProps) {
  // Minimal structural types for the untyped DataTables (jQuery plugin) API
  // surface that this component actually uses.
  interface DataTablePageInfoRaw {
    page: number;
    pages: number;
    recordsDisplay: number;
  }
  interface DataTableApi {
    page: {
      (page: number): DataTableApi;
      info(): DataTablePageInfoRaw;
    };
    draw(mode?: string): DataTableApi;
    search(query: string): DataTableApi;
    destroy(remove?: boolean): void;
  }
  interface DataTableConfigExtras {
    pageLength?: number;
    searching?: boolean;
    columnDefs?: unknown[];
  }
  interface DataTableColumn {
    render?: unknown;
    [key: string]: unknown;
  }

  const containerRef = useRef<HTMLDivElement>(null);
  const tableInstanceRef = useRef<DataTableApi | null>(null);
  const lastNotifiedErrorRef = useRef<string | null>(null);
  // Persist page index across re-inits (e.g. visualization branch switches).
  // The DataTables instance is destroyed when tableData changes, which would
  // otherwise reset paging to page 0. We snapshot the active page on each
  // re-init and restore it (clamped) after the new instance is built.
  const persistedPageRef = useRef<number>(0);
  const [error, setError] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [pageInfo, setPageInfo] = useState<DataTablePageInfo>({
    page: 0,
    pages: 1,
    recordsDisplay: 0,
  });
  const [isExportingXlsx, setIsExportingXlsx] = useState(false);

  const rowCount = Array.isArray(tableData.config.data) ? tableData.config.data.length : 0;
  const configuredPageLength = Number((tableData.config as DataTableConfigExtras).pageLength);
  const effectivePageLength =
    Number.isFinite(configuredPageLength) && configuredPageLength > 0
      ? configuredPageLength
      : rowCount > 10
        ? 10
        : Math.max(rowCount, 1);
  const searchingEnabled = (tableData.config as DataTableConfigExtras).searching !== false;
  const pagingEnabled = rowCount > effectivePageLength;

  const reportDisplayError = useCallback(
    (message: string) => {
      const normalizedMessage = normalizeDataTableErrorMessage(message);
      setError(normalizedMessage);
      if (lastNotifiedErrorRef.current !== normalizedMessage) {
        lastNotifiedErrorRef.current = normalizedMessage;
        onDisplayError?.(normalizedMessage);
      }
    },
    [onDisplayError],
  );

  const handlePage = useCallback((page: number) => {
    persistedPageRef.current = page;
    if (!tableInstanceRef.current) return;
    try {
      tableInstanceRef.current.page(page).draw('page');
    } catch {
      /* ignore */
    }
  }, []);

  const exportFilenameBase = tableData.title?.trim() || 'table-data';
  const handleDownloadDataTableCsv = useCallback(() => {
    downloadCsv(
      getDataTableColumns(tableData),
      tableData.config.data || [],
      sanitizeDownloadFilename(exportFilenameBase, 'csv'),
    );
  }, [exportFilenameBase, tableData]);

  const handleDownloadDataTableXlsx = useCallback(async () => {
    if (!conversationId || isExportingXlsx) return;
    setIsExportingXlsx(true);
    try {
      await api.downloadConversationExport(
        conversationId,
        {
          filename: sanitizeDownloadFilename(exportFilenameBase, 'xlsx'),
          format: 'xlsx',
          title: tableData.title || 'Table data',
          source_kind: 'datatable',
          table: {
            columns: getDataTableColumns(tableData),
            rows: tableData.config.data || [],
          },
          visualization_payload: tableData as unknown as Record<string, unknown>,
          data_connection: tableData.data_connection as Record<string, unknown> | undefined,
        },
        workspaceId,
      );
    } catch (err) {
      console.error('Failed to download XLSX export:', err);
    } finally {
      setIsExportingXlsx(false);
    }
  }, [conversationId, exportFilenameBase, isExportingXlsx, tableData, workspaceId]);

  const renderExportControls = () => (
    <VisualizationExportControls
      onCsv={handleDownloadDataTableCsv}
      onXlsx={conversationId ? handleDownloadDataTableXlsx : undefined}
      isExportingXlsx={isExportingXlsx}
    />
  );

  useEffect(() => {
    lastNotifiedErrorRef.current = null;
    setError(null);
    // Small delay to ensure DOM is ready
    const timeoutId = setTimeout(() => {
      try {
        // @ts-expect-error jQuery is loaded from CDN
        const $ = window.jQuery;
        if (!$) {
          reportDisplayError('jQuery not loaded');
          return;
        }
        if (!$.fn.DataTable) {
          reportDisplayError('DataTables.js not loaded');
          return;
        }

        const validationError = validateDataTableData(tableData);
        if (validationError) {
          reportDisplayError(validationError);
          return;
        }

        if (containerRef.current) {
          const wrapper = containerRef.current.querySelector('.datatable-table-wrapper');
          if (!wrapper) return;

          // Snapshot the current page before destroying so we can restore it
          // after re-init (e.g. when switching visualization branches).
          if (tableInstanceRef.current) {
            try {
              const info = tableInstanceRef.current.page.info();
              if (info && typeof info.page === 'number') {
                persistedPageRef.current = info.page;
              }
            } catch {
              /* ignore */
            }
            try {
              // Pass `true` to fully remove the table element from the DOM.
              // Without this, DataTables leaves the previous <thead>/<tbody>
              // attached, which mismatches the new column config on re-init
              // and triggers "Cannot read properties of undefined (reading
              // 'mData')" when DataTables walks stale <th> cells.
              (tableInstanceRef.current as { destroy: (remove?: boolean) => void }).destroy(true);
            } catch {
              // Ignore destroy errors
            }
            tableInstanceRef.current = null;
          }

          // Always create a fresh table element to guarantee no stale DOM
          // from a previous DataTables instance leaks into the new init.
          wrapper.innerHTML = '';
          const tableEl = document.createElement('table');
          tableEl.className = 'display';
          tableEl.style.width = '100%';
          wrapper.appendChild(tableEl);

          // Prepare columns with linkification support
          const existingColumns = tableData.config.columns || [];
          const preparedColumns = existingColumns.map((col: DataTableColumn) => {
            const existingRender = col.render;
            return {
              ...col,
              render: (data: unknown, type: string, row: unknown, meta: unknown) => {
                let val = data;
                // Call existing renderer if it exists
                if (typeof existingRender === 'function') {
                  val = existingRender(data, type, row, meta);
                } else if (
                  typeof existingRender === 'string' &&
                  $.fn.dataTable.render[existingRender]
                ) {
                  // Handle built-in renderers if they are passed as strings (rare but possible)
                  val = $.fn.dataTable.render[existingRender]()(data, type, row, meta);
                }

                if (type === 'display' && typeof val === 'string' && val.match(URL_PATTERN)) {
                  // Replace URLs with clickable <a> tags
                  return val.replace(
                    URL_PATTERN,
                    '<a href="$1" target="_blank" rel="noopener noreferrer" class="chat-link">$1</a>',
                  );
                }
                return val;
              },
            };
          });

          // Initialize DataTable — disable all built-in layout rows; we render search + paging in React.
          const dataTableNamespace = $.fn.dataTable;
          const previousErrMode = dataTableNamespace?.ext?.errMode;
          let dataTablesError: string | null = null;
          if (dataTableNamespace?.ext) {
            dataTableNamespace.ext.errMode = (
              _settings: unknown,
              _techNote: unknown,
              message: string,
            ) => {
              dataTablesError = message || 'DataTables render failed';
            };
          }
          try {
            tableInstanceRef.current = $(tableEl).DataTable({
              ...tableData.config,
              pageLength: effectivePageLength,
              paging: pagingEnabled,
              columns: preparedColumns,
              destroy: true, // Allow re-initialization
              columnDefs: [
                ...(Array.isArray((tableData.config as DataTableConfigExtras).columnDefs)
                  ? ((tableData.config as DataTableConfigExtras).columnDefs as unknown[])
                  : []),
              ],
              layout: {
                ...(tableData.config.layout || {}),
                topStart: null,
                topEnd: null,
                bottomStart: null,
                bottomEnd: null,
              },
            });
          } finally {
            if (dataTableNamespace?.ext) {
              dataTableNamespace.ext.errMode = previousErrMode;
            }
          }
          if (dataTablesError) {
            throw new Error(dataTablesError);
          }

          // Sync page state with DataTables draws
          const syncPageInfo = () => {
            try {
              const info = tableInstanceRef.current!.page.info();
              setPageInfo({
                page: info.page,
                pages: info.pages,
                recordsDisplay: info.recordsDisplay,
              });
            } catch {
              /* ignore */
            }
          };
          $(tableEl).off('draw.dt.pageInfo').on('draw.dt.pageInfo', syncPageInfo);

          // Restore persisted page (clamped to the new page count) before the
          // first sync so the user stays on the same page across branch swaps.
          try {
            const info = tableInstanceRef.current!.page.info();
            const totalPages = Math.max(1, info?.pages ?? 1);
            const targetPage = Math.min(persistedPageRef.current, totalPages - 1);
            if (targetPage > 0) {
              tableInstanceRef.current!.page(targetPage).draw('page');
            }
          } catch {
            /* ignore */
          }

          syncPageInfo();

          // Re-apply any active search query after (re-)init
          if (searchQuery) {
            try {
              tableInstanceRef.current!.search(searchQuery).draw();
            } catch {
              /* ignore */
            }
          }
        }
      } catch (err) {
        console.error('Failed to create datatable:', err);
        reportDisplayError(err instanceof Error ? err.message : String(err));
      }
    }, 100);

    return () => {
      clearTimeout(timeoutId);
      if (tableInstanceRef.current) {
        try {
          (tableInstanceRef.current as { destroy: (remove?: boolean) => void }).destroy(true);
        } catch {
          // Ignore destroy errors
        }
        tableInstanceRef.current = null;
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- table re-init is driven by tableData only; paging/search are applied by dedicated effects below
  }, [reportDisplayError, tableData]);

  // Wire custom search input to DataTable instance
  useEffect(() => {
    if (!tableInstanceRef.current) return;
    try {
      tableInstanceRef.current.search(searchQuery).draw();
    } catch {
      /* ignore */
    }
  }, [searchQuery]);

  if (error) {
    const fallbackColumns = Array.isArray(tableData.config.columns) ? tableData.config.columns : [];
    const fallbackRows = Array.isArray(tableData.config.data)
      ? tableData.config.data.filter((row): row is unknown[] => Array.isArray(row))
      : [];
    const fallbackColumnCount = Math.max(
      fallbackColumns.length,
      ...fallbackRows.map((row) => row.length),
      1,
    );
    // Fallback to simple table if DataTables fails
    return (
      <>
        <div className="datatable-container">
          {tableData.title && (
            <div className="datatable-header">
              <h4 className="datatable-title">{tableData.title}</h4>
            </div>
          )}
          <div className="tool-result-table-wrapper">
            <table className="tool-result-table">
              <thead>
                <tr>
                  {Array.from({ length: fallbackColumnCount }, (_, i) => {
                    const col = fallbackColumns[i];
                    return (
                      <th key={i}>
                        {typeof col === 'string' ? col : col?.title || `Column ${i + 1}`}
                      </th>
                    );
                  })}
                </tr>
              </thead>
              <tbody>
                {fallbackRows.map((row, rowIdx) => (
                  <tr key={rowIdx}>
                    {Array.from({ length: fallbackColumnCount }, (_, cellIdx) => row[cellIdx]).map(
                      (cell, cellIdx) => (
                        <td key={cellIdx}>
                          {cell === null ? (
                            'NULL'
                          ) : typeof cell === 'string' ? (
                            <LinkifiedText text={cell} />
                          ) : (
                            String(cell)
                          )}
                        </td>
                      ),
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
        <VisualizationVersionAnchor
          canRefresh={canRefresh}
          isRefreshDisabled={isRefreshDisabled}
          refreshDisabledReason={refreshDisabledReason}
          isRefreshing={isRefreshing}
          refreshError={refreshError}
          onRefresh={onRefresh}
          branches={branches}
          activeBranchId={activeBranchId}
          isSwitchingBranch={isSwitchingBranch}
          onSelectBranch={onSelectBranch}
          extraControls={renderExportControls()}
        />
      </>
    );
  }

  const renderControls = () => (
    <>
      <DataTableControls
        searchingEnabled={searchingEnabled}
        pagingEnabled={pagingEnabled}
        searchQuery={searchQuery}
        onSearchChange={setSearchQuery}
        pageInfo={pageInfo}
        onPage={handlePage}
      />
      {renderExportControls()}
    </>
  );
  const hasMultiplePages = pagingEnabled && pageInfo.pages > 1;
  const headerHasAnchor =
    searchingEnabled ||
    hasMultiplePages ||
    !!(canRefresh && onRefresh) ||
    !!(branches && branches.length >= 2 && onSelectBranch) ||
    !!refreshError;

  return (
    <>
      <div className="datatable-container" ref={containerRef}>
        {(tableData.title || headerHasAnchor) && (
          <div className="datatable-header">
            {tableData.title && <h4 className="datatable-title">{tableData.title}</h4>}
            <VisualizationVersionAnchor
              canRefresh={canRefresh}
              isRefreshDisabled={isRefreshDisabled}
              refreshDisabledReason={refreshDisabledReason}
              isRefreshing={isRefreshing}
              refreshError={refreshError}
              onRefresh={onRefresh}
              branches={branches}
              activeBranchId={activeBranchId}
              isSwitchingBranch={isSwitchingBranch}
              onSelectBranch={onSelectBranch}
              extraControls={renderControls()}
            />
          </div>
        )}
        <div className="datatable-table-wrapper">
          {/* Table element is created/destroyed dynamically by the effect to
              avoid stale <thead>/<tbody> leaking between (re-)inits, which
              causes DataTables "mData undefined" on branch switches. */}
        </div>
        {tableData.description && <p className="datatable-description">{tableData.description}</p>}
      </div>
      <VisualizationVersionAnchor
        canRefresh={canRefresh}
        isRefreshDisabled={isRefreshDisabled}
        refreshDisabledReason={refreshDisabledReason}
        isRefreshing={isRefreshing}
        refreshError={refreshError}
        onRefresh={onRefresh}
        branches={branches}
        activeBranchId={activeBranchId}
        isSwitchingBranch={isSwitchingBranch}
        onSelectBranch={onSelectBranch}
        extraControls={renderControls()}
      />
    </>
  );
});

interface ParsedUserSpaceWriteResult {
  toolName:
    | 'upsert_userspace_file'
    | 'patch_userspace_file'
    | 'move_userspace_file'
    | 'delete_userspace_file';
  op: 'upsert' | 'patch' | 'move' | 'delete';
  status: string;
  path: string;
  oldPath: string | null;
  message: string;
  error: string | null;
  actionRequired: string | null;
  writeSignature: string | null;
  persisted: boolean;
  rejected: boolean;
  noChanges: boolean;
  file: UserSpaceFile | null;
  details: string[];
}

interface ParsedUserSpaceWriteBatch {
  toolName:
    | 'upsert_userspace_file'
    | 'patch_userspace_file'
    | 'move_userspace_file'
    | 'delete_userspace_file';
  isBatch: boolean;
  // The "primary" entry, used for legacy single-file rendering paths.
  // For a batched payload this is just the first entry; for a single-file
  // payload this is the only entry.
  primary: ParsedUserSpaceWriteResult;
  entries: ParsedUserSpaceWriteResult[];
  summary: {
    total: number;
    persisted: number;
    rejected: number;
    noChanges: number;
    withViolations: number;
  };
  aggregateMessage: string;
  aggregateStatus: string;
}

const USERSPACE_WRITE_TOOL_NAMES = new Set([
  'upsert_userspace_file',
  'patch_userspace_file',
  'move_userspace_file',
  'delete_userspace_file',
]);
const USERSPACE_STRUCTURED_JSON_TOOL_NAMES = new Set([
  'assay_userspace_code',
  'discover_userspace_primitives',
  'validate_userspace_code',
]);
const USERSPACE_STRUCTURED_JSON_TITLES: Record<string, string> = {
  assay_userspace_code: 'Code assay',
  discover_userspace_primitives: 'Primitive discovery',
  validate_userspace_code: 'Code validation',
};
const VALIDATION_DIAGNOSTIC_LABELS: Record<string, string> = {
  entrypoint: 'Entrypoint',
  live_data: 'Live data',
  imports: 'Imports',
  typescript: 'TypeScript',
  runtime: 'Runtime',
  policy: 'Policy',
  other: 'Other',
};
const VALIDATION_VISIBLE_ITEM_LIMIT = 3;
const USERSPACE_DIFFABLE_TOOL_NAMES = new Set(['upsert_userspace_file', 'patch_userspace_file']);
const USERSPACE_WRITE_DIFF_CACHE_MAX_ENTRIES = 100;

interface ParsedUserSpaceReadResult {
  path: string;
  message: string;
  content: string | null;
  isRejected: boolean;
  status: string;
  startLine: number | null;
  endLine: number | null;
  totalLines: number | null;
}

interface ParsedUserSpaceListEntry {
  path: string;
  entryType: 'file' | 'directory';
  sizeBytes: number;
  updatedAt: string | null;
}

interface ParsedUserSpaceListResult {
  message: string;
  status: string;
  count: number;
  entries: ParsedUserSpaceListEntry[];
  fileCount: number;
  directoryCount: number;
  totalSizeBytes: number;
  truncated: boolean;
}

interface ParsedUserSpaceReadBatch {
  isBatch: boolean;
  primary: ParsedUserSpaceReadResult;
  entries: ParsedUserSpaceReadResult[];
  summary: {
    total: number;
    read: number;
    rejected: number;
  };
  aggregateMessage: string;
  aggregateStatus: string;
}

interface ParsedUserSpaceStructuredJsonResult {
  toolName: string;
  title: string;
  message: string;
  summaryRows: Array<{ label: string; value: string }>;
  formattedJson: string;
  payload: Record<string, unknown>;
}

interface ParsedUserspaceToolPayload {
  toolName: string;
  status: string;
  path: string;
  message: string;
  error: string | null;
  rejected: boolean;
  persisted: boolean;
  persistedWithViolations: boolean;
  retryable: boolean;
  failureClass: string;
  nextBestTool: string;
  actionRequired: string | null;
  writeSignature: string | null;
  filePath: string | null;
  fileContent: string | null;
  startLine: number | null;
  endLine: number | null;
  totalLines: number | null;
  details: string[];
}

function findJsonKeyIndex(source: string, key: string, fromIndex = 0): number {
  return source.indexOf(`"${key}"`, fromIndex);
}

function findValueStart(source: string, key: string, fromIndex = 0): number {
  const keyIndex = findJsonKeyIndex(source, key, fromIndex);
  if (keyIndex === -1) return -1;
  const colonIndex = source.indexOf(':', keyIndex);
  return colonIndex === -1 ? -1 : colonIndex + 1;
}

function readJsonStringLiteral(
  source: string,
  fromIndex: number,
): { value: string; nextIndex: number } | null {
  const quoteIndex = source.indexOf('"', fromIndex);
  if (quoteIndex === -1) return null;

  let value = '';
  let escaped = false;

  for (let index = quoteIndex + 1; index < source.length; index += 1) {
    const ch = source[index];

    if (escaped) {
      switch (ch) {
        case 'n':
          value += '\n';
          break;
        case 'r':
          value += '\r';
          break;
        case 't':
          value += '\t';
          break;
        case 'b':
          value += '\b';
          break;
        case 'f':
          value += '\f';
          break;
        case '"':
          value += '"';
          break;
        case '\\':
          value += '\\';
          break;
        case 'u': {
          const hex = source.slice(index + 1, index + 5);
          if (/^[0-9a-fA-F]{4}$/.test(hex)) {
            value += String.fromCharCode(Number.parseInt(hex, 16));
            index += 4;
          }
          break;
        }
        default:
          value += ch;
          break;
      }
      escaped = false;
      continue;
    }

    if (ch === '\\') {
      escaped = true;
      continue;
    }

    if (ch === '"') {
      return { value, nextIndex: index + 1 };
    }

    value += ch;
  }

  return { value, nextIndex: source.length };
}

function readJsonLiteral(
  source: string,
  fromIndex: number,
): { value: string; nextIndex: number } | null {
  let index = fromIndex;
  while (index < source.length && /\s/.test(source[index])) index += 1;
  if (index >= source.length) return null;

  const terminators = new Set([',', '}', '\n', '\r']);
  let value = '';
  while (index < source.length) {
    const ch = source[index];
    if (terminators.has(ch)) break;
    value += ch;
    index += 1;
  }

  return { value: value.trim(), nextIndex: index };
}

function readJsonBoolean(source: string, fromIndex: number): boolean | null {
  const literal = readJsonLiteral(source, fromIndex);
  if (!literal) return null;
  if (literal.value === 'true') return true;
  if (literal.value === 'false') return false;
  return null;
}

function readJsonNumber(source: string, fromIndex: number): number | null {
  const literal = readJsonLiteral(source, fromIndex);
  if (!literal) return null;
  const value = Number(literal.value);
  return Number.isFinite(value) ? value : null;
}

function extractJsonObjectSource(source: string, key: string): string | null {
  const startIndex = findValueStart(source, key);
  if (startIndex === -1) return null;

  const objectStart = source.indexOf('{', startIndex);
  if (objectStart === -1) return null;

  let depth = 0;
  let inString = false;
  let escaped = false;

  for (let index = objectStart; index < source.length; index += 1) {
    const ch = source[index];

    if (inString) {
      if (escaped) {
        escaped = false;
      } else if (ch === '\\') {
        escaped = true;
      } else if (ch === '"') {
        inString = false;
      }
      continue;
    }

    if (ch === '"') {
      inString = true;
      continue;
    }

    if (ch === '{') {
      depth += 1;
    } else if (ch === '}') {
      depth -= 1;
      if (depth === 0) {
        return source.slice(objectStart, index + 1);
      }
    }
  }

  return source.slice(objectStart);
}

function readJsonStringField(source: string, key: string): string | null {
  const valueStart = findValueStart(source, key);
  if (valueStart === -1) return null;
  const parsed = readJsonStringLiteral(source, valueStart);
  return parsed ? parsed.value : null;
}

function readJsonBooleanField(source: string, key: string): boolean | null {
  const valueStart = findValueStart(source, key);
  if (valueStart === -1) return null;
  return readJsonBoolean(source, valueStart);
}

function readJsonNumberField(source: string, key: string): number | null {
  const valueStart = findValueStart(source, key);
  if (valueStart === -1) return null;
  return readJsonNumber(source, valueStart);
}

function readJsonStringArrayField(source: string, key: string): string[] {
  const arrayStart = findValueStart(source, key);
  if (arrayStart === -1) return [];

  const bracketStart = source.indexOf('[', arrayStart);
  if (bracketStart === -1) return [];

  const values: string[] = [];
  let index = bracketStart + 1;

  while (index < source.length) {
    while (index < source.length && /[\s,]/.test(source[index])) index += 1;
    if (index >= source.length || source[index] === ']') break;

    if (source[index] === '"') {
      const parsed = readJsonStringLiteral(source, index);
      if (!parsed) break;
      if (parsed.value.trim().length > 0) values.push(parsed.value);
      index = parsed.nextIndex;
      continue;
    }

    const literal = readJsonLiteral(source, index);
    if (!literal) break;
    if (literal.value.trim().length > 0) values.push(literal.value.trim());
    index = literal.nextIndex;
  }

  return values;
}

function readJsonObjectArrayField(source: string, key: string): string[] {
  const arrayStart = findValueStart(source, key);
  if (arrayStart === -1) return [];

  const bracketStart = source.indexOf('[', arrayStart);
  if (bracketStart === -1) return [];

  const values: string[] = [];
  let objectStart = -1;
  let depth = 0;
  let inString = false;
  let escaped = false;

  for (let index = bracketStart + 1; index < source.length; index += 1) {
    const ch = source[index];

    if (inString) {
      if (escaped) {
        escaped = false;
      } else if (ch === '\\') {
        escaped = true;
      } else if (ch === '"') {
        inString = false;
      }
      continue;
    }

    if (ch === '"') {
      inString = true;
      continue;
    }

    if (ch === '{') {
      if (depth === 0) objectStart = index;
      depth += 1;
      continue;
    }

    if (ch === '}') {
      if (depth > 0) {
        depth -= 1;
        if (depth === 0 && objectStart !== -1) {
          values.push(source.slice(objectStart, index + 1));
          objectStart = -1;
        }
      }
      continue;
    }

    if (ch === ']' && depth === 0) {
      break;
    }
  }

  if (depth > 0 && objectStart !== -1) {
    values.push(source.slice(objectStart));
  }

  return values;
}

function isLikelyTruncatedToolOutput(source: string): boolean {
  return (
    /\.\.\. \[[\d,]+ characters omitted\] \.\.\./.test(source) || source.includes('... (truncated)')
  );
}

function asJsonRecord(value: unknown): Record<string, unknown> | null {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function formatStructuredSummaryValue(value: unknown): string {
  if (typeof value === 'string') return value.trim();
  if (typeof value === 'number' && Number.isFinite(value)) return String(value);
  if (typeof value === 'boolean') return value ? 'yes' : 'no';
  if (Array.isArray(value)) return String(value.length);
  const record = asJsonRecord(value);
  if (record) return String(Object.keys(record).length);
  return '';
}

function getUserspaceStructuredJsonTitle(toolName: string): string {
  return USERSPACE_STRUCTURED_JSON_TITLES[toolName] || 'Structured result';
}

function parseJsonRecordValue(output: string): Record<string, unknown> | null {
  const normalized = output.replace(/^\uFEFF/, '').trim();
  if (!normalized) return null;

  const firstParse = JSON.parse(normalized) as unknown;
  if (typeof firstParse === 'string') {
    const nested = firstParse.replace(/^\uFEFF/, '').trim();
    if (!nested) return null;
    return asJsonRecord(JSON.parse(nested));
  }

  return asJsonRecord(firstParse);
}

function parseNestedJsonRecordValue(
  output: string | undefined | null,
): Record<string, unknown> | null {
  if (!output) return null;
  try {
    return parseJsonRecordValue(output);
  } catch {
    return null;
  }
}

function parseUserspaceStructuredJsonToolResult(
  toolName: string,
  output?: string | null,
): ParsedUserSpaceStructuredJsonResult | null {
  if (!USERSPACE_STRUCTURED_JSON_TOOL_NAMES.has(toolName) || !output) return null;

  const parsed = parseNestedJsonRecordValue(output);
  if (!parsed) return null;

  const rows: Array<{ label: string; value: string }> = [];
  const pushRow = (label: string, value: unknown) => {
    const formatted = formatStructuredSummaryValue(value);
    if (formatted) rows.push({ label, value: formatted });
  };

  const message = typeof parsed.message === 'string' ? parsed.message.trim() : '';

  if (toolName === 'discover_userspace_primitives') {
    const capabilities = asJsonRecord(parsed.capabilities);
    const session = asJsonRecord(parsed.session);
    const auth = asJsonRecord(session?.auth);
    const capabilityFlags = capabilities
      ? Object.entries(capabilities).filter(
          ([key, value]) => key.startsWith('can_') && typeof value === 'boolean',
        )
      : [];
    const enabledCapabilities = capabilityFlags.filter(([, value]) => value === true).length;
    const endpoints = asJsonRecord(capabilities?.endpoints);
    const objectBuckets = Array.isArray(capabilities?.object_buckets)
      ? capabilities.object_buckets.length
      : null;
    pushRow('Workspace', parsed.workspace_id);
    pushRow(
      'Session',
      parsed.include_session === true
        ? 'included'
        : parsed.include_session === false
          ? 'not included'
          : null,
    );
    pushRow(
      'Capabilities',
      capabilityFlags.length > 0
        ? `${enabledCapabilities}/${capabilityFlags.length} enabled`
        : null,
    );
    pushRow('Endpoints', endpoints ? Object.keys(endpoints).length : null);
    pushRow('Object buckets', objectBuckets);
    pushRow('Auth methods', Array.isArray(auth?.methods) ? auth.methods.length : null);
  } else if (toolName === 'assay_userspace_code') {
    const workspace = asJsonRecord(parsed.workspace);
    const summary = asJsonRecord(workspace?.summary);
    const structure = asJsonRecord(workspace?.structure);
    const diagnostics = asJsonRecord(parsed.diagnostics);
    const totalFiles = summary?.total_files ?? diagnostics?.total_files;
    const inspectedFiles = summary?.inspected_file_count ?? diagnostics?.inspected_file_count;
    pushRow(
      'Files',
      typeof inspectedFiles === 'number' && typeof totalFiles === 'number'
        ? `${inspectedFiles}/${totalFiles} inspected`
        : totalFiles,
    );
    pushRow(
      'Dashboard',
      summary?.has_dashboard_entry === true || diagnostics?.has_dashboard_entry === true
        ? 'found'
        : 'missing',
    );
    pushRow(
      'Entrypoint',
      structure?.authoritative_entrypoint ||
        (structure?.has_runtime_entrypoint ? 'configured' : 'missing'),
    );
    pushRow('Live data', workspace?.live_data_contract ? 'available' : null);
  } else if (toolName === 'validate_userspace_code') {
    const validation = asJsonRecord(parsed.validation);
    const validatedFiles = Array.isArray(validation?.validated_files)
      ? validation.validated_files.filter(
          (item): item is string => typeof item === 'string' && item.trim().length > 0,
        )
      : [];
    pushRow('Validated files', validatedFiles.length);
    pushRow('Errors', validation?.error_count);
    pushRow('Runtime errors', validation?.runtime_error_count);
    pushRow('Runtime warnings', validation?.runtime_warning_count);
    pushRow('Contract errors', validation?.contract_error_count);
  }

  return {
    toolName,
    title: getUserspaceStructuredJsonTitle(toolName),
    message,
    summaryRows: rows,
    formattedJson: JSON.stringify(parsed, null, 2),
    payload: parsed,
  };
}

function parseUserspaceToolPayload(output?: string | null): ParsedUserspaceToolPayload | null {
  if (!output) return null;

  const parsed = parseNestedJsonRecordValue(output);
  if (parsed) {
    const file =
      parsed.file && typeof parsed.file === 'object'
        ? (parsed.file as Record<string, unknown>)
        : null;
    const diagnostics =
      parsed.diagnostics && typeof parsed.diagnostics === 'object'
        ? (parsed.diagnostics as Record<string, unknown>)
        : null;
    const path =
      typeof parsed.path === 'string' && parsed.path.trim()
        ? parsed.path.trim()
        : typeof file?.path === 'string' && file.path.trim()
          ? file.path.trim()
          : '';

    return {
      toolName: typeof parsed.tool === 'string' ? parsed.tool : '',
      status: typeof parsed.status === 'string' ? parsed.status : '',
      path,
      message: typeof parsed.message === 'string' ? parsed.message.trim() : '',
      error: typeof parsed.error === 'string' && parsed.error.trim() ? parsed.error.trim() : null,
      rejected: parsed.rejected === true,
      persisted: parsed.persisted === true,
      persistedWithViolations: parsed.persisted_with_violations === true,
      retryable: parsed.retryable !== false,
      failureClass: typeof parsed.failure_class === 'string' ? parsed.failure_class : '',
      nextBestTool: typeof parsed.next_best_tool === 'string' ? parsed.next_best_tool : '',
      actionRequired:
        typeof parsed.action_required === 'string' && parsed.action_required.trim()
          ? parsed.action_required.trim()
          : null,
      writeSignature:
        typeof parsed.write_signature === 'string' && parsed.write_signature.trim()
          ? parsed.write_signature.trim()
          : null,
      filePath: typeof file?.path === 'string' && file.path.trim() ? file.path.trim() : null,
      fileContent: typeof file?.content === 'string' ? file.content : null,
      startLine: typeof diagnostics?.start_line === 'number' ? diagnostics.start_line : null,
      endLine: typeof diagnostics?.end_line === 'number' ? diagnostics.end_line : null,
      totalLines: typeof diagnostics?.total_lines === 'number' ? diagnostics.total_lines : null,
      details: [
        ...(Array.isArray(parsed.contract_violations)
          ? parsed.contract_violations.filter(
              (item): item is string => typeof item === 'string' && item.trim().length > 0,
            )
          : []),
        ...(Array.isArray(parsed.warnings)
          ? parsed.warnings.filter(
              (item): item is string => typeof item === 'string' && item.trim().length > 0,
            )
          : []),
      ],
    };
  }

  // Fall through to tolerant field extraction for truncated payloads.

  const parsedFile = extractJsonObjectSource(output, 'file');
  const parsedDiagnostics = extractJsonObjectSource(output, 'diagnostics');

  const path =
    readJsonStringField(output, 'path') ||
    (parsedFile ? readJsonStringField(parsedFile, 'path') : null) ||
    '';
  if (!path) return null;

  return {
    toolName: readJsonStringField(output, 'tool') || '',
    status: readJsonStringField(output, 'status') || '',
    path,
    message: readJsonStringField(output, 'message') || '',
    error: readJsonStringField(output, 'error'),
    rejected: readJsonBooleanField(output, 'rejected') === true,
    persisted: readJsonBooleanField(output, 'persisted') === true,
    persistedWithViolations: readJsonBooleanField(output, 'persisted_with_violations') === true,
    retryable: readJsonBooleanField(output, 'retryable') !== false,
    failureClass: readJsonStringField(output, 'failure_class') || '',
    nextBestTool: readJsonStringField(output, 'next_best_tool') || '',
    actionRequired: readJsonStringField(output, 'action_required'),
    writeSignature: readJsonStringField(output, 'write_signature'),
    filePath: parsedFile ? (readJsonStringField(parsedFile, 'path') ?? null) : null,
    fileContent: parsedFile ? (readJsonStringField(parsedFile, 'content') ?? null) : null,
    startLine: parsedDiagnostics ? readJsonNumberField(parsedDiagnostics, 'start_line') : null,
    endLine: parsedDiagnostics ? readJsonNumberField(parsedDiagnostics, 'end_line') : null,
    totalLines: parsedDiagnostics ? readJsonNumberField(parsedDiagnostics, 'total_lines') : null,
    details: [
      ...readJsonStringArrayField(output, 'contract_violations'),
      ...readJsonStringArrayField(output, 'warnings'),
    ],
  };
}

function parseUserspaceListToolResult(
  toolName: string,
  output?: string | null,
): ParsedUserSpaceListResult | null {
  if (toolName !== 'list_userspace_files') return null;
  if (!output) return null;

  const buildResult = (
    entries: ParsedUserSpaceListEntry[],
    message: string,
    status: string,
    count: number,
    truncated: boolean,
  ): ParsedUserSpaceListResult => {
    let fileCount = 0;
    let directoryCount = 0;
    let totalSizeBytes = 0;

    entries.forEach((entry) => {
      if (entry.entryType === 'directory') {
        directoryCount += 1;
      } else {
        fileCount += 1;
        totalSizeBytes += entry.sizeBytes;
      }
    });

    entries.sort((a, b) => {
      if (a.entryType !== b.entryType) {
        return a.entryType === 'directory' ? -1 : 1;
      }
      return a.path.localeCompare(b.path);
    });

    return {
      message,
      status,
      count,
      entries,
      fileCount,
      directoryCount,
      totalSizeBytes,
      truncated,
    };
  };

  const parsed = parseNestedJsonRecordValue(output);

  if (parsed) {
    const filesRaw = Array.isArray(parsed.files) ? (parsed.files as unknown[]) : [];
    const entries: ParsedUserSpaceListEntry[] = [];

    for (const item of filesRaw) {
      if (!item || typeof item !== 'object') continue;
      const rec = item as Record<string, unknown>;
      const path = typeof rec.path === 'string' ? rec.path.trim() : '';
      if (!path) continue;
      const rawType = typeof rec.entry_type === 'string' ? rec.entry_type : 'file';
      const entryType: 'file' | 'directory' = rawType === 'directory' ? 'directory' : 'file';
      const sizeBytes =
        typeof rec.size_bytes === 'number' && Number.isFinite(rec.size_bytes)
          ? Math.max(0, rec.size_bytes as number)
          : 0;
      const updatedAt = typeof rec.updated_at === 'string' ? rec.updated_at : null;
      entries.push({ path, entryType, sizeBytes, updatedAt });
    }

    const count = typeof parsed.count === 'number' ? (parsed.count as number) : entries.length;
    const message = typeof parsed.message === 'string' ? (parsed.message as string) : '';
    const status = typeof parsed.status === 'string' ? (parsed.status as string) : '';

    return buildResult(entries, message, status, count, false);
  }

  const entries = readJsonObjectArrayField(output, 'files')
    .map((itemSource): ParsedUserSpaceListEntry | null => {
      const path = readJsonStringField(itemSource, 'path');
      if (!path) return null;
      const rawType = readJsonStringField(itemSource, 'entry_type') || 'file';
      return {
        path: path.trim(),
        entryType: rawType === 'directory' ? 'directory' : 'file',
        sizeBytes: Math.max(0, readJsonNumberField(itemSource, 'size_bytes') ?? 0),
        updatedAt: readJsonStringField(itemSource, 'updated_at'),
      };
    })
    .filter((entry): entry is ParsedUserSpaceListEntry => Boolean(entry && entry.path));

  const count = readJsonNumberField(output, 'count') ?? entries.length;
  const message = readJsonStringField(output, 'message') || '';
  const status = readJsonStringField(output, 'status') || '';
  const truncated = isLikelyTruncatedToolOutput(output);

  if (entries.length === 0 && count === 0 && !message && !status) return null;

  return buildResult(entries, message, status, count, truncated);
}

function parseUserspaceReadToolResult(
  toolName: string,
  output?: string | null,
): ParsedUserSpaceReadResult | null {
  if (toolName !== 'read_userspace_file') return null;
  const parsed = parseUserspaceToolPayload(output);
  if (!parsed) return null;

  const fileContent = parsed.fileContent;
  const path = parsed.path || parsed.filePath || '';
  if (!path) return null;

  return {
    path,
    message: parsed.message,
    content: fileContent,
    isRejected: parsed.rejected || parsed.status.includes('rejected'),
    status: parsed.status,
    startLine: parsed.startLine,
    endLine: parsed.endLine,
    totalLines: parsed.totalLines,
  };
}

function parseUserspaceReadBatch(
  toolName: string,
  output?: string | null,
): ParsedUserSpaceReadBatch | null {
  if (toolName !== 'read_userspace_file') return null;
  if (!output) return null;

  const parsedJson = parseNestedJsonRecordValue(output);

  const isBatch = Boolean(
    parsedJson && parsedJson.batch === true && Array.isArray(parsedJson.files),
  );

  if (!isBatch) {
    const single = parseUserspaceReadToolResult(toolName, output);
    if (!single) return null;
    return {
      isBatch: false,
      primary: single,
      entries: [single],
      summary: {
        total: 1,
        read: single.isRejected ? 0 : 1,
        rejected: single.isRejected ? 1 : 0,
      },
      aggregateMessage: single.message,
      aggregateStatus: single.status,
    };
  }

  const filesRaw = parsedJson!.files as unknown[];
  const entries: ParsedUserSpaceReadResult[] = [];
  for (const item of filesRaw) {
    if (!item || typeof item !== 'object') continue;
    const e = item as Record<string, unknown>;
    const fileObj =
      e.file && typeof e.file === 'object' ? (e.file as Record<string, unknown>) : null;
    const entryPath =
      typeof e.path === 'string' && (e.path as string).trim()
        ? (e.path as string).trim()
        : typeof fileObj?.path === 'string' && (fileObj!.path as string).trim()
          ? (fileObj!.path as string).trim()
          : '';
    if (!entryPath) continue;
    const status = typeof e.status === 'string' ? e.status : '';
    const fileContent =
      fileObj && typeof fileObj.content === 'string' ? (fileObj.content as string) : null;
    const diagnostics =
      e.diagnostics && typeof e.diagnostics === 'object'
        ? (e.diagnostics as Record<string, unknown>)
        : null;
    entries.push({
      path: entryPath,
      message: typeof e.message === 'string' ? (e.message as string).trim() : '',
      content: fileContent,
      isRejected: e.rejected === true || status.includes('rejected'),
      status,
      startLine:
        typeof diagnostics?.start_line === 'number' ? (diagnostics.start_line as number) : null,
      endLine: typeof diagnostics?.end_line === 'number' ? (diagnostics.end_line as number) : null,
      totalLines:
        typeof diagnostics?.total_lines === 'number' ? (diagnostics.total_lines as number) : null,
    });
  }

  if (entries.length === 0) return null;

  const summarySrc =
    parsedJson!.summary && typeof parsedJson!.summary === 'object'
      ? (parsedJson!.summary as Record<string, unknown>)
      : {};
  const numericOrCount = (key: string, fallback: () => number): number => {
    const v = summarySrc[key];
    return typeof v === 'number' ? v : fallback();
  };

  const summary = {
    total: numericOrCount('total', () => entries.length),
    read: numericOrCount('read', () => entries.filter((e) => !e.isRejected).length),
    rejected: numericOrCount('rejected', () => entries.filter((e) => e.isRejected).length),
  };

  const aggregateMessage =
    typeof parsedJson!.message === 'string' ? (parsedJson!.message as string) : '';
  const aggregateStatus =
    typeof parsedJson!.status === 'string' ? (parsedJson!.status as string) : '';

  return {
    isBatch: true,
    primary: entries[0],
    entries,
    summary,
    aggregateMessage,
    aggregateStatus,
  };
}

function normalizeUserspaceSnippetContent(content: string): string {
  const lines = content.split('\n');
  if (lines.length === 0) return content;

  const numberedLineCount = lines.filter((line) => /^\s*\d+\s*\|\s?/.test(line)).length;
  if (numberedLineCount === 0 || numberedLineCount < Math.ceil(lines.length / 2)) {
    return content;
  }

  return lines.map((line) => line.replace(/^\s*\d+\s*\|\s?/, '')).join('\n');
}

const userspaceWriteDiffCache = new Map<string, UserSpaceSnapshotFileDiff>();

function trimUserspaceWriteDiffCache(): void {
  while (userspaceWriteDiffCache.size > USERSPACE_WRITE_DIFF_CACHE_MAX_ENTRIES) {
    const oldestKey = userspaceWriteDiffCache.keys().next().value;
    if (oldestKey === undefined) {
      break;
    }
    userspaceWriteDiffCache.delete(oldestKey);
  }
}

function parseUserspaceWriteToolResult(
  toolName: string,
  output?: string | null,
): ParsedUserSpaceWriteResult | null {
  if (!USERSPACE_WRITE_TOOL_NAMES.has(toolName)) {
    return null;
  }

  const parsed = parseUserspaceToolPayload(output);
  if (!parsed) {
    return null;
  }

  const status = parsed.status;
  const file =
    parsed.fileContent != null
      ? ({
          path: parsed.filePath || parsed.path,
          content: parsed.fileContent,
          updated_at: parsed.writeSignature || '',
        } as UserSpaceFile)
      : null;
  const path = parsed.path;
  if (!path) return null;

  const op: 'upsert' | 'patch' | 'move' | 'delete' =
    toolName === 'upsert_userspace_file'
      ? 'upsert'
      : toolName === 'patch_userspace_file'
        ? 'patch'
        : toolName === 'move_userspace_file'
          ? 'move'
          : 'delete';

  return {
    toolName: toolName as ParsedUserSpaceWriteResult['toolName'],
    op,
    status,
    path,
    oldPath: null,
    message: parsed.message,
    error: parsed.error,
    actionRequired: parsed.actionRequired,
    writeSignature: parsed.writeSignature,
    persisted: parsed.persisted || status.startsWith('persisted'),
    rejected: parsed.rejected || status.includes('rejected'),
    noChanges: status === 'no_changes',
    file,
    details: parsed.details,
  };
}

function entryStringList(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value.filter((item): item is string => typeof item === 'string' && item.trim().length > 0);
}

function parseUserspaceWriteBatch(
  toolName: string,
  output?: string | null,
): ParsedUserSpaceWriteBatch | null {
  if (!USERSPACE_WRITE_TOOL_NAMES.has(toolName)) return null;
  if (!output) return null;

  const opForTool: 'upsert' | 'patch' | 'move' | 'delete' =
    toolName === 'upsert_userspace_file'
      ? 'upsert'
      : toolName === 'patch_userspace_file'
        ? 'patch'
        : toolName === 'move_userspace_file'
          ? 'move'
          : 'delete';

  // Try tolerant JSON parse first to detect a batched `files` collection.
  const parsedJson = parseNestedJsonRecordValue(output);

  const isBatch = Boolean(
    parsedJson && parsedJson.batch === true && Array.isArray(parsedJson.files),
  );

  if (!isBatch) {
    const single = parseUserspaceWriteToolResult(toolName, output);
    if (!single) return null;
    return {
      toolName: toolName as ParsedUserSpaceWriteBatch['toolName'],
      isBatch: false,
      primary: single,
      entries: [single],
      summary: {
        total: 1,
        persisted: single.persisted ? 1 : 0,
        rejected: single.rejected ? 1 : 0,
        noChanges: single.noChanges ? 1 : 0,
        withViolations: 0,
      },
      aggregateMessage: single.message,
      aggregateStatus: single.status,
    };
  }

  const filesRaw = parsedJson!.files as unknown[];
  const entries: ParsedUserSpaceWriteResult[] = [];
  for (const item of filesRaw) {
    if (!item || typeof item !== 'object') continue;
    const e = item as Record<string, unknown>;
    const entryOpRaw = typeof e.op === 'string' ? e.op : opForTool;
    const entryOp: 'upsert' | 'patch' | 'move' | 'delete' =
      entryOpRaw === 'upsert' ||
      entryOpRaw === 'patch' ||
      entryOpRaw === 'move' ||
      entryOpRaw === 'delete'
        ? entryOpRaw
        : opForTool;
    const entryStatus = typeof e.status === 'string' ? e.status : '';
    const fileObj =
      e.file && typeof e.file === 'object' ? (e.file as Record<string, unknown>) : null;
    const entryPath =
      typeof e.new_path === 'string' && e.new_path.trim()
        ? (e.new_path as string).trim()
        : typeof e.path === 'string' && e.path.trim()
          ? (e.path as string).trim()
          : typeof fileObj?.path === 'string' && (fileObj!.path as string).trim()
            ? (fileObj!.path as string).trim()
            : '';
    if (!entryPath) continue;
    const writeSig =
      typeof e.write_signature === 'string' && e.write_signature.trim()
        ? e.write_signature.trim()
        : null;
    const fileForEntry: UserSpaceFile | null =
      fileObj && typeof fileObj.content === 'string'
        ? ({
            path:
              typeof fileObj.path === 'string' && fileObj.path.trim()
                ? (fileObj.path as string).trim()
                : entryPath,
            content: fileObj.content as string,
            updated_at: writeSig || '',
          } as UserSpaceFile)
        : null;
    const entryToolName: ParsedUserSpaceWriteResult['toolName'] =
      entryOp === 'upsert'
        ? 'upsert_userspace_file'
        : entryOp === 'patch'
          ? 'patch_userspace_file'
          : entryOp === 'move'
            ? 'move_userspace_file'
            : 'delete_userspace_file';
    entries.push({
      toolName: entryToolName,
      op: entryOp,
      status: entryStatus,
      path: entryPath,
      oldPath:
        typeof e.old_path === 'string' && (e.old_path as string).trim()
          ? (e.old_path as string).trim()
          : null,
      message: typeof e.message === 'string' ? (e.message as string).trim() : '',
      error:
        typeof e.error === 'string' && (e.error as string).trim()
          ? (e.error as string).trim()
          : null,
      actionRequired:
        typeof e.action_required === 'string' && (e.action_required as string).trim()
          ? (e.action_required as string).trim()
          : null,
      writeSignature: writeSig,
      persisted: e.persisted === true || entryStatus.startsWith('persisted'),
      rejected: e.rejected === true || entryStatus.includes('rejected'),
      noChanges: entryStatus === 'no_changes',
      file: fileForEntry,
      details: [...entryStringList(e.contract_violations), ...entryStringList(e.warnings)],
    });
  }

  if (entries.length === 0) return null;

  const summarySrc =
    parsedJson!.summary && typeof parsedJson!.summary === 'object'
      ? (parsedJson!.summary as Record<string, unknown>)
      : {};
  const numericOrCount = (key: string, fallback: () => number): number => {
    const v = summarySrc[key];
    return typeof v === 'number' ? v : fallback();
  };

  const summary = {
    total: numericOrCount('total', () => entries.length),
    persisted: numericOrCount('persisted', () => entries.filter((e) => e.persisted).length),
    rejected: numericOrCount('rejected', () => entries.filter((e) => e.rejected).length),
    noChanges: numericOrCount('no_changes', () => entries.filter((e) => e.noChanges).length),
    withViolations: numericOrCount(
      'with_violations',
      () => entries.filter((e) => e.status === 'persisted_with_violations').length,
    ),
  };

  const aggregateMessage =
    typeof parsedJson!.message === 'string' ? (parsedJson!.message as string) : '';
  const aggregateStatus =
    typeof parsedJson!.status === 'string' ? (parsedJson!.status as string) : '';

  return {
    toolName: toolName as ParsedUserSpaceWriteBatch['toolName'],
    isBatch: true,
    primary: entries[0],
    entries,
    summary,
    aggregateMessage,
    aggregateStatus,
  };
}

function formatUserspaceWriteSummary(result: ParsedUserSpaceWriteResult): string {
  const lines: string[] = [result.message || `${result.toolName} completed for ${result.path}.`];
  if (result.error) {
    lines.push(`Error: ${result.error}`);
  }
  if (result.actionRequired) {
    lines.push(`Action required: ${result.actionRequired}`);
  }
  if (result.details.length > 0) {
    lines.push('', ...result.details.map((detail) => `- ${detail}`));
  }
  return lines.filter(Boolean).join('\n');
}

function buildUserspaceToolDiffCacheKey(
  snapshotId: string,
  result: ParsedUserSpaceWriteResult,
): string {
  return `${snapshotId}:${result.path}:${result.writeSignature || result.file?.updated_at || result.status}`;
}

function calculateUserspaceDiffLineCounts(
  before: string,
  after: string,
): { additions: number; deletions: number } {
  const changes = diffLines(before, after);
  let additions = 0;
  let deletions = 0;

  for (const change of changes) {
    const raw = change.value;
    const lines = raw.endsWith('\n') ? raw.slice(0, -1).split('\n') : raw.split('\n');
    if (change.added) {
      additions += lines.length;
    } else if (change.removed) {
      deletions += lines.length;
    }
  }

  return { additions, deletions };
}

function mergeUserspaceWriteDiff(
  baselineDiff: UserSpaceSnapshotFileDiff,
  result: ParsedUserSpaceWriteResult,
): UserSpaceSnapshotFileDiff {
  const nextAfterContent = result.file?.content ?? baselineDiff.after_content;
  const nextAfterPath = result.file?.path ?? baselineDiff.after_path ?? result.path;
  const { additions, deletions } = calculateUserspaceDiffLineCounts(
    baselineDiff.before_content,
    nextAfterContent,
  );

  return {
    ...baselineDiff,
    path: result.path,
    after_path: nextAfterPath,
    after_content: nextAfterContent,
    additions,
    deletions,
    is_deleted_in_current: false,
    is_untracked_in_current: baselineDiff.status === 'A' || baselineDiff.is_untracked_in_current,
  };
}

// Component to display a tool call with collapsible details
// Memoized to prevent re-renders when tool call data hasn't changed
interface ToolCallDisplayProps {
  toolCall: ActiveToolCall;
  defaultExpanded?: boolean;
  conversationId?: string;
  workspaceId?: string;
  allowRerun?: boolean;
  siblingEvents?: VisualizationRetrySiblingEvent[];
  messageId?: string;
  messageIndex?: number;
  eventIndex?: number;
  onRetrySuccess?: (newOutput: string) => void;
  onLiveVisualizationRefreshSuccess?: (
    response: RefreshLiveVisualizationResponse | SwitchVisualizationBranchResponse,
  ) => void;
  onVisualizationDisplayError?: (message: string) => void;
  onOpenWorkspaceFile?: (path: string) => void;
  onOpenSubagentConversation?: (conversationId: string) => void;
  inChatSearchQuery?: string;
  inChatSearchOptions?: InChatSearchOptions;
}

interface ScreenshotToolOutput {
  preview_image_url?: string;
  mcp?: ToolMcpMetadata;
  render?: {
    width?: number;
    height?: number;
    effective_wait_after_load_ms?: number;
  };
  screenshot?: {
    preview_image_url?: string;
    render?: {
      width?: number;
      height?: number;
      effective_wait_after_load_ms?: number;
    };
  };
}

function formatToolRuntimeDisplayName(toolId: string): string {
  const uppercaseSegments = new Set([
    'api',
    'csv',
    'html',
    'http',
    'https',
    'json',
    'mcp',
    'odoo',
    'pdf',
    'sql',
    'ssh',
    'ui',
    'url',
  ]);
  return getToolVisualName(toolId)
    .split('_')
    .filter(Boolean)
    .map((segment) =>
      uppercaseSegments.has(segment.toLowerCase())
        ? segment.toUpperCase()
        : segment.charAt(0).toUpperCase() + segment.slice(1),
    )
    .join(' ');
}

function parseLoadedToolNamesOutput(
  toolCall: Pick<ActiveToolCall, 'tool' | 'status' | 'output'>,
): string[] | null {
  if (toolCall.tool !== 'load_tool_skills' || toolCall.status !== 'complete' || !toolCall.output) {
    return null;
  }

  let parsed: Record<string, unknown> | null = null;
  try {
    parsed = asJsonRecord(JSON.parse(toolCall.output));
  } catch {
    return null;
  }
  if (!parsed) return null;
  if (parsed.status !== 'ok') return null;
  if (parsed.transition_kind !== 'load') return null;
  if (parsed.bindings_changed !== true) return null;
  if (!Array.isArray(parsed.loaded_tool_names) || parsed.loaded_tool_names.length === 0) {
    return null;
  }

  const loadedToolNames: string[] = [];
  for (const value of parsed.loaded_tool_names) {
    if (typeof value !== 'string') return null;
    const trimmed = value.trim();
    if (!trimmed) return null;
    loadedToolNames.push(trimmed);
  }

  return loadedToolNames;
}

interface ParsedTerminalOutput {
  status: string;
  command?: string;
  cwd: string;
  exit_code: number;
  stdout: string;
  stderr: string;
  error?: string;
  timed_out?: boolean;
  truncated?: boolean;
}

const TERMINAL_TOOL_NAMES = new Set(['run_terminal_command', CHAT_DIAGNOSTIC_COMMAND_TOOL_ID]);
const TERMINAL_TOOL_CONNECTION_TYPES = new Set(['ssh_shell', 'windows_shell']);
const SQL_TOOL_CONNECTION_TYPES = new Set(['postgres', 'mysql', 'mssql', 'influxdb']);
const TERMINAL_PRESENTATION_KIND = 'terminal';
const USERSPACE_EXEC_RERUN_KIND = 'userspace_exec';
const CONVERSATION_TOOL_RERUN_KIND = 'conversation_tool';
const CHAT_DIAGNOSTIC_RERUN_KIND = 'chat_diagnostic';
const HIDDEN_TOOL_VISIBILITY = 'hidden';
const TERMINAL_RERUN_KINDS = new Set([
  USERSPACE_EXEC_RERUN_KIND,
  CONVERSATION_TOOL_RERUN_KIND,
  CHAT_DIAGNOSTIC_RERUN_KIND,
]);

function normalizedPresentationValue(value?: string | null): string {
  return (value || '').trim().toLowerCase();
}

function isTerminalToolCall(toolCall: ActiveToolCall): boolean {
  if (normalizedPresentationValue(toolCall.presentation?.kind) === TERMINAL_PRESENTATION_KIND) {
    return true;
  }

  if (TERMINAL_TOOL_NAMES.has(toolCall.tool)) return true;

  const toolType = toolCall.connection?.tool_type?.trim().toLowerCase();
  const connectionMode = normalizedPresentationValue(toolCall.connection?.connection_mode);
  return Boolean(
    (toolType && TERMINAL_TOOL_CONNECTION_TYPES.has(toolType)) ||
    (toolType === 'odoo_shell' && connectionMode === 'ssh'),
  );
}

function isHiddenToolCall(toolCall: Pick<ActiveToolCall, 'presentation'>): boolean {
  return normalizedPresentationValue(toolCall.presentation?.visibility) === HIDDEN_TOOL_VISIBILITY;
}

function isSqlToolCall(toolCall: ActiveToolCall): boolean {
  const toolType = toolCall.connection?.tool_type?.trim().toLowerCase();
  return Boolean(toolType && SQL_TOOL_CONNECTION_TYPES.has(toolType));
}

function isConversationToolRerunnable(toolCall: ActiveToolCall): boolean {
  const toolType = toolCall.connection?.tool_type?.trim().toLowerCase();
  const connectionMode = normalizedPresentationValue(toolCall.connection?.connection_mode);
  return Boolean(
    toolCall.connection?.tool_config_id &&
    ((toolType && TERMINAL_TOOL_CONNECTION_TYPES.has(toolType)) ||
      (toolType === 'odoo_shell' && connectionMode === 'ssh') ||
      (toolType && SQL_TOOL_CONNECTION_TYPES.has(toolType))),
  );
}

function getPresentationRerunKind(toolCall: ActiveToolCall): string | null {
  const rerunKind = normalizedPresentationValue(toolCall.presentation?.rerun_kind);
  return TERMINAL_RERUN_KINDS.has(rerunKind) ? rerunKind : null;
}

function canRerunToolCall(toolCall: ActiveToolCall): boolean {
  if (getPresentationRerunKind(toolCall)) {
    return true;
  }
  if (toolCall.tool === CHAT_DIAGNOSTIC_COMMAND_TOOL_ID) {
    return true;
  }
  if (isConversationToolRerunnable(toolCall)) {
    return true;
  }
  return toolCall.tool === 'run_terminal_command';
}

function getTerminalRerunKind(toolCall: ActiveToolCall): string | null {
  const presentationRerunKind = getPresentationRerunKind(toolCall);
  if (presentationRerunKind) {
    return presentationRerunKind;
  }
  if (toolCall.tool === CHAT_DIAGNOSTIC_COMMAND_TOOL_ID) {
    return CHAT_DIAGNOSTIC_RERUN_KIND;
  }
  if (isConversationToolRerunnable(toolCall)) {
    return CONVERSATION_TOOL_RERUN_KIND;
  }
  return toolCall.tool === 'run_terminal_command' ? USERSPACE_EXEC_RERUN_KIND : null;
}

function decodeJsonStringFragment(fragment: string): string {
  let safeFragment = fragment.replace(/\.\.\. \(truncated\)\s*$/, '');
  safeFragment = safeFragment.replace(/\\(?:u[0-9a-fA-F]{0,3})?$/, '');
  try {
    return JSON.parse(`"${safeFragment}"`);
  } catch {
    return safeFragment
      .replace(/\\n/g, '\n')
      .replace(/\\r/g, '\r')
      .replace(/\\t/g, '\t')
      .replace(/\\"/g, '"')
      .replace(/\\\\/g, '\\');
  }
}

function extractJsonStringPropertyFragment(source: string, property: string): string | undefined {
  const marker = new RegExp(`"${property}"\\s*:\\s*"`);
  const match = marker.exec(source);
  if (!match) return undefined;

  const start = match.index + match[0].length;
  let escaped = false;
  let fragment = '';

  for (let index = start; index < source.length; index += 1) {
    const char = source[index];
    if (escaped) {
      fragment += char;
      escaped = false;
      continue;
    }
    if (char === '\\') {
      fragment += char;
      escaped = true;
      continue;
    }
    if (char === '"') {
      return decodeJsonStringFragment(fragment);
    }
    fragment += char;
  }

  return decodeJsonStringFragment(fragment);
}

function parseTruncatedTerminalOutput(output: string): ParsedTerminalOutput | null {
  const hasLegacyTruncationMarker = output.includes('... (truncated)');
  const hasOmittedCharsMarker = /\.\.\. \[[\d,]+ characters omitted\] \.\.\./.test(output);
  if (!hasLegacyTruncationMarker && !hasOmittedCharsMarker) return null;
  if (!/"exit_code"\s*:/.test(output)) return null;
  if (!/"(?:stdout|stderr|error)"\s*:/.test(output)) return null;

  const exitCodeMatch = /"exit_code"\s*:\s*(-?\d+)/.exec(output);
  if (!exitCodeMatch) return null;

  const status = extractJsonStringPropertyFragment(output, 'status') ?? 'unknown';
  const command = extractJsonStringPropertyFragment(output, 'command');
  const cwd = extractJsonStringPropertyFragment(output, 'cwd') ?? '.';
  const stdout = extractJsonStringPropertyFragment(output, 'stdout') ?? '';
  const stderr = extractJsonStringPropertyFragment(output, 'stderr') ?? '';
  const error = extractJsonStringPropertyFragment(output, 'error');

  return {
    status,
    command,
    cwd,
    exit_code: Number(exitCodeMatch[1]),
    stdout,
    stderr,
    error,
    timed_out: /"timed_out"\s*:\s*true/.test(output),
    truncated: true,
  };
}

function parseTerminalOutput(output: string | undefined | null): ParsedTerminalOutput | null {
  if (!output) return null;
  try {
    const parsed = JSON.parse(output) as Record<string, unknown>;
    const exitCodeRaw = parsed.exit_code;
    const hasTerminalText =
      typeof parsed.stdout === 'string' ||
      typeof parsed.stderr === 'string' ||
      typeof parsed.error === 'string';
    const hasValidExitCode =
      typeof exitCodeRaw === 'number' ||
      (typeof exitCodeRaw === 'string' && /^-?\d+$/.test(exitCodeRaw));

    if (!hasTerminalText || !hasValidExitCode) return null;

    return {
      status: String(parsed.status ?? 'unknown'),
      command: typeof parsed.command === 'string' ? parsed.command : undefined,
      cwd: String(parsed.cwd ?? '.'),
      exit_code: Number(parsed.exit_code ?? 0),
      stdout: String(parsed.stdout ?? ''),
      stderr: String(parsed.stderr ?? ''),
      error: typeof parsed.error === 'string' ? parsed.error : undefined,
      timed_out: Boolean(parsed.timed_out),
      truncated: Boolean(parsed.truncated),
    };
  } catch {
    return parseTruncatedTerminalOutput(output);
  }
}

interface ParsedWebSearchResult {
  title: string;
  url: string;
  snippet: string;
  score?: number;
  favicon?: string;
  engine?: string;
}

interface ParsedWebSearchOutput {
  status: string;
  ok: boolean;
  blocked: boolean;
  error: string;
  query: string;
  provider: string;
  answer: string;
  results: ParsedWebSearchResult[];
  resultCount: number;
  engineUrl: string;
  durationMs?: number;
}

interface ParsedWebBrowseLink {
  url: string;
  text: string;
}

interface ParsedWebBrowseOutput {
  status: string;
  ok: boolean;
  error: string;
  url: string;
  requestedUrl: string;
  statusCode: number | null;
  title: string;
  text: string;
  textLength: number;
  truncated: boolean;
  links: ParsedWebBrowseLink[];
  consoleErrors: string[];
  durationMs?: number;
}

function parseWebSearchOutput(output: string | undefined | null): ParsedWebSearchOutput | null {
  if (!output) return null;
  const parsed = parseNestedJsonRecordValue(output);
  if (!parsed || parsed.tool !== 'web_search') return null;

  const rawResults = Array.isArray(parsed.results) ? parsed.results : [];
  const results: ParsedWebSearchResult[] = [];
  for (const item of rawResults) {
    if (!item || typeof item !== 'object') continue;
    const record = item as Record<string, unknown>;
    const url = typeof record.url === 'string' ? record.url : '';
    const title = typeof record.title === 'string' ? record.title : '';
    if (!url || !title) continue;
    const snippet = typeof record.snippet === 'string' ? record.snippet : '';
    const result: ParsedWebSearchResult = { title, url, snippet };
    if (typeof record.score === 'number') result.score = record.score;
    if (typeof record.favicon === 'string' && record.favicon.trim()) {
      result.favicon = record.favicon;
    }
    if (typeof record.engine === 'string' && record.engine.trim()) {
      result.engine = record.engine;
    }
    results.push(result);
  }

  return {
    status: typeof parsed.status === 'string' ? parsed.status : 'unknown',
    ok: parsed.ok === true,
    blocked: parsed.blocked === true,
    error: typeof parsed.error === 'string' ? parsed.error : '',
    query: typeof parsed.query === 'string' ? parsed.query : '',
    provider: typeof parsed.provider === 'string' ? parsed.provider : '',
    answer: typeof parsed.answer === 'string' ? parsed.answer : '',
    results,
    resultCount: typeof parsed.result_count === 'number' ? parsed.result_count : results.length,
    engineUrl: typeof parsed.engine_url === 'string' ? parsed.engine_url : '',
    durationMs: typeof parsed.duration_ms === 'number' ? parsed.duration_ms : undefined,
  };
}

function parseWebBrowseOutput(output: string | undefined | null): ParsedWebBrowseOutput | null {
  if (!output) return null;
  const parsed = parseNestedJsonRecordValue(output);
  if (!parsed || parsed.tool !== 'web_browse') return null;

  const rawLinks = Array.isArray(parsed.links) ? parsed.links : [];
  const links: ParsedWebBrowseLink[] = [];
  for (const item of rawLinks) {
    if (!item || typeof item !== 'object') continue;
    const record = item as Record<string, unknown>;
    const url = typeof record.url === 'string' ? record.url : '';
    if (!url) continue;
    const text = typeof record.text === 'string' ? record.text : '';
    links.push({ url, text });
  }

  const rawConsoleErrors = Array.isArray(parsed.console_errors) ? parsed.console_errors : [];
  const consoleErrors: string[] = [];
  for (const item of rawConsoleErrors) {
    if (typeof item === 'string' && item.trim()) consoleErrors.push(item);
  }

  const statusCodeRaw = parsed.status_code;
  let statusCode: number | null = null;
  if (typeof statusCodeRaw === 'number' && Number.isFinite(statusCodeRaw)) {
    statusCode = statusCodeRaw;
  }

  return {
    status: typeof parsed.status === 'string' ? parsed.status : 'unknown',
    ok: parsed.ok === true,
    error: typeof parsed.error === 'string' ? parsed.error : '',
    url: typeof parsed.url === 'string' ? parsed.url : '',
    requestedUrl: typeof parsed.requested_url === 'string' ? parsed.requested_url : '',
    statusCode,
    title: typeof parsed.title === 'string' ? parsed.title : '',
    text: typeof parsed.text === 'string' ? parsed.text : '',
    textLength: typeof parsed.text_length === 'number' ? parsed.text_length : 0,
    truncated: parsed.truncated === true,
    links,
    consoleErrors,
    durationMs: typeof parsed.duration_ms === 'number' ? parsed.duration_ms : undefined,
  };
}

interface ParsedKnowledgeSearchResult {
  indexName: string;
  source: string;
  content: string;
  truncated: boolean;
  score?: number;
}

interface ParsedKnowledgeSearchIndexSummary {
  name: string;
  resultCount: number;
  ok: boolean;
}

interface ParsedKnowledgeSearchErrorDetail {
  indexName: string;
  message: string;
}

interface ParsedKnowledgeSearchOutput {
  tool: string;
  status: string;
  ok: boolean;
  query: string;
  indexName: string;
  k: number;
  maxCharsPerResult: number;
  indexesSearched: ParsedKnowledgeSearchIndexSummary[];
  totalResults: number;
  results: ParsedKnowledgeSearchResult[];
  errors: string[];
  errorDetails: ParsedKnowledgeSearchErrorDetail[];
  message: string;
  durationMs?: number;
  declaredTotalResults?: number;
}

interface ParsedSchemaSearchColumn {
  name: string;
  type: string;
  details?: string;
}

interface ParsedSchemaSearchSectionItem {
  label: string;
  value: string;
}

interface ParsedSchemaSearchResult {
  qualifiedName: string;
  schemaName: string;
  objectName: string;
  objectKind: string;
  similarity: number | null;
  description: string;
  estimatedRows: string;
  columns: ParsedSchemaSearchColumn[];
  primaryKeys: string[];
  foreignKeys: ParsedSchemaSearchSectionItem[];
  indexes: ParsedSchemaSearchSectionItem[];
}

interface ParsedSchemaSearchOutput {
  tool: string;
  query: string;
  message: string;
  results: ParsedSchemaSearchResult[];
}

const KNOWLEDGE_SEARCH_TOOL_NAME = 'search_knowledge';

function isKnowledgeSearchToolName(toolName: string): boolean {
  return toolName === KNOWLEDGE_SEARCH_TOOL_NAME;
}

function isSchemaSearchToolName(toolName: string): boolean {
  return /^search_.+_schema$/.test(toolName);
}

function buildKnowledgeSearchIndexSummaries(
  results: ParsedKnowledgeSearchResult[],
  errorDetails: ParsedKnowledgeSearchErrorDetail[] = [],
): ParsedKnowledgeSearchIndexSummary[] {
  const summaries = new Map<string, ParsedKnowledgeSearchIndexSummary>();

  for (const result of results) {
    if (!result.indexName) continue;
    const existing = summaries.get(result.indexName);
    if (existing) {
      existing.resultCount += 1;
      continue;
    }
    summaries.set(result.indexName, { name: result.indexName, resultCount: 1, ok: true });
  }

  for (const error of errorDetails) {
    if (!error.indexName) continue;
    const existing = summaries.get(error.indexName);
    if (existing) {
      existing.ok = false;
      continue;
    }
    summaries.set(error.indexName, { name: error.indexName, resultCount: 0, ok: false });
  }

  return Array.from(summaries.values());
}

function normalizeKnowledgeSearchPayload(
  parsed: Record<string, unknown>,
  parsedTool: string,
): ParsedKnowledgeSearchOutput {
  const rawResults = Array.isArray(parsed.results) ? parsed.results : [];
  const results: ParsedKnowledgeSearchResult[] = [];
  for (const item of rawResults) {
    if (!item || typeof item !== 'object') continue;
    const record = item as Record<string, unknown>;
    const source = typeof record.source === 'string' ? record.source : '';
    const content = typeof record.content === 'string' ? record.content : '';
    const indexName = typeof record.index_name === 'string' ? record.index_name : '';
    const truncated = record.truncated === true;
    if (!source && !content) continue;
    const result: ParsedKnowledgeSearchResult = { indexName, source, content, truncated };
    if (typeof record.score === 'number' && Number.isFinite(record.score)) {
      result.score = record.score;
    }
    results.push(result);
  }

  const rawIndexes = Array.isArray(parsed.indexes_searched) ? parsed.indexes_searched : [];
  const indexesSearched: ParsedKnowledgeSearchIndexSummary[] = [];
  for (const item of rawIndexes) {
    if (!item || typeof item !== 'object') continue;
    const record = item as Record<string, unknown>;
    const name = typeof record.name === 'string' ? record.name : '';
    if (!name) continue;
    const resultCountRaw = record.result_count;
    const resultCount =
      typeof resultCountRaw === 'number' && Number.isFinite(resultCountRaw) ? resultCountRaw : 0;
    indexesSearched.push({ name, resultCount, ok: record.ok !== false });
  }

  const rawErrors = Array.isArray(parsed.errors) ? parsed.errors : [];
  const errors: string[] = [];
  for (const item of rawErrors) {
    if (typeof item === 'string' && item.trim()) errors.push(item.trim());
  }

  const rawErrorDetails = Array.isArray(parsed.error_details) ? parsed.error_details : [];
  const errorDetails: ParsedKnowledgeSearchErrorDetail[] = [];
  for (const item of rawErrorDetails) {
    if (!item || typeof item !== 'object') continue;
    const record = item as Record<string, unknown>;
    const message = typeof record.message === 'string' ? record.message : '';
    if (!message.trim()) continue;
    errorDetails.push({
      indexName: typeof record.index_name === 'string' ? record.index_name : '',
      message,
    });
  }

  const derivedIndexes =
    indexesSearched.length > 0
      ? indexesSearched
      : buildKnowledgeSearchIndexSummaries(results, errorDetails);

  const totalResultsRaw = parsed.total_results;
  const totalResults =
    typeof totalResultsRaw === 'number' && Number.isFinite(totalResultsRaw)
      ? totalResultsRaw
      : results.length;

  return {
    tool: parsedTool,
    status: typeof parsed.status === 'string' ? parsed.status : 'unknown',
    ok: parsed.ok === true,
    query: typeof parsed.query === 'string' ? parsed.query : '',
    indexName: typeof parsed.index_name === 'string' ? parsed.index_name : '',
    k: typeof parsed.k === 'number' && Number.isFinite(parsed.k) ? parsed.k : 0,
    maxCharsPerResult:
      typeof parsed.max_chars_per_result === 'number' &&
      Number.isFinite(parsed.max_chars_per_result)
        ? parsed.max_chars_per_result
        : 0,
    indexesSearched: derivedIndexes,
    totalResults,
    results,
    errors,
    errorDetails,
    message: typeof parsed.message === 'string' ? parsed.message : '',
    durationMs:
      typeof parsed.duration_ms === 'number' && Number.isFinite(parsed.duration_ms)
        ? parsed.duration_ms
        : undefined,
    declaredTotalResults: totalResults,
  };
}

function parseLegacyKnowledgeSearchOutput(
  output: string,
  toolName: string,
): ParsedKnowledgeSearchOutput | null {
  const normalized = output.trim();
  if (!normalized) return null;

  if (
    /^No relevant documentation found/i.test(normalized) ||
    /^No relevant documents found/i.test(normalized)
  ) {
    return {
      tool: toolName,
      status: 'no_results',
      ok: true,
      query: '',
      indexName: '',
      k: 0,
      maxCharsPerResult: 0,
      indexesSearched: [],
      totalResults: 0,
      results: [],
      errors: [],
      errorDetails: [],
      message: normalized,
    };
  }

  if (/^(Search failed:|Error:)/i.test(normalized)) {
    const messageLines = normalized
      .split('\n')
      .map((line) => line.trim())
      .filter(Boolean);
    const errorMessage = messageLines.join(' ');
    return {
      tool: toolName,
      status: 'error',
      ok: false,
      query: '',
      indexName: '',
      k: 0,
      maxCharsPerResult: 0,
      indexesSearched: [],
      totalResults: 0,
      results: [],
      errors: [errorMessage],
      errorDetails: [{ indexName: '', message: errorMessage }],
      message: errorMessage,
    };
  }

  const foundMatch = normalized.match(/^Found\s+(\d+)\s+relevant\s+documents?:?/i);
  if (!foundMatch) return null;

  const totalResults = Number.parseInt(foundMatch[1] || '0', 10) || 0;
  const firstBlankLine = normalized.indexOf('\n\n');
  const body = firstBlankLine >= 0 ? normalized.slice(firstBlankLine + 2) : '';
  const rawBlocks = body
    .split(/\n\n---\n\n/g)
    .map((block) => block.trim())
    .filter(Boolean);
  const results: ParsedKnowledgeSearchResult[] = rawBlocks
    .map((block) => {
      const newlineIndex = block.indexOf('\n');
      const header = newlineIndex >= 0 ? block.slice(0, newlineIndex).trim() : block.trim();
      const content = newlineIndex >= 0 ? block.slice(newlineIndex + 1).trim() : '';
      const headerMatch = header.match(/^\[([^\]]+)\]\s+(.*?):\s*$/s);
      const indexName = headerMatch?.[1]?.trim() || '';
      const source = headerMatch?.[2]?.trim() || header.replace(/:\s*$/, '');
      return {
        indexName,
        source,
        content,
        truncated: /\.\.\. \(truncated\)\s*$/m.test(content),
      };
    })
    .filter((entry) => entry.source || entry.content);

  return {
    tool: toolName,
    status: results.length > 0 ? 'completed' : 'no_results',
    ok: results.length > 0,
    query: '',
    indexName:
      results.length > 0 && results.every((entry) => entry.indexName === results[0].indexName)
        ? results[0].indexName || ''
        : '',
    k: 0,
    maxCharsPerResult: 0,
    indexesSearched: buildKnowledgeSearchIndexSummaries(results),
    totalResults: totalResults || results.length,
    results,
    errors: [],
    errorDetails: [],
    message: foundMatch[0].replace(/\s+$/, ''),
    declaredTotalResults: totalResults || undefined,
  };
}

function parseKnowledgeSearchOutput(
  output: string | undefined | null,
  toolName: string,
): ParsedKnowledgeSearchOutput | null {
  if (!output || !isKnowledgeSearchToolName(toolName)) return null;
  const parsed = parseNestedJsonRecordValue(output);
  const parsedTool = typeof parsed?.tool === 'string' ? parsed.tool : '';
  if (parsed && isKnowledgeSearchToolName(parsedTool)) {
    return normalizeKnowledgeSearchPayload(parsed, parsedTool);
  }
  return parseLegacyKnowledgeSearchOutput(output, toolName);
}

function parseSchemaSearchOutput(
  output: string | undefined | null,
  toolName: string,
  input?: Record<string, unknown>,
): ParsedSchemaSearchOutput | null {
  if (!output || !isSchemaSearchToolName(toolName)) return null;

  const normalized = output.trim();
  if (!normalized) return null;

  const blocks = normalized
    .split(/^---+\s*$/m)
    .map((block) => block.trim())
    .filter(Boolean);
  if (blocks.length === 0) return null;

  const results: ParsedSchemaSearchResult[] = [];

  for (const block of blocks) {
    const lines = block.split('\n');
    const header = (lines[0] || '').trim();
    const headerMatch = header.match(/^\[([^\]]+)\]\s+\(similarity:\s*([0-9.]+)\)/i);
    if (!headerMatch) continue;

    const qualifiedName = headerMatch[1] || '';
    const [schemaName, ...objectParts] = qualifiedName.split('.');
    const objectName = objectParts.join('.') || qualifiedName;
    const similarity = Number.parseFloat(headerMatch[2] || '');

    const result: ParsedSchemaSearchResult = {
      qualifiedName,
      schemaName: objectParts.length > 0 ? schemaName : '',
      objectName,
      objectKind: '',
      similarity: Number.isFinite(similarity) ? similarity : null,
      description: '',
      estimatedRows: '',
      columns: [],
      primaryKeys: [],
      foreignKeys: [],
      indexes: [],
    };

    let section: 'columns' | 'primary' | 'foreign' | 'indexes' | '' = '';

    for (let index = 1; index < lines.length; index += 1) {
      const rawLine = lines[index] || '';
      const line = rawLine.trim();
      if (!line) continue;

      const kindMatch = line.match(/^#\s+(TABLE|VIEW):\s+(.+)$/i);
      if (kindMatch) {
        result.objectKind = kindMatch[1].toUpperCase();
        continue;
      }

      if (line.startsWith('Description: ')) {
        result.description = line.slice('Description: '.length).trim();
        continue;
      }

      if (line.startsWith('Estimated rows: ')) {
        result.estimatedRows = line.slice('Estimated rows: '.length).trim();
        continue;
      }

      if (line === '## Columns:') {
        section = 'columns';
        continue;
      }
      if (line === '## Primary Key:') {
        section = 'primary';
        continue;
      }
      if (line === '## Foreign Keys:') {
        section = 'foreign';
        continue;
      }
      if (line === '## Indexes:') {
        section = 'indexes';
        continue;
      }

      if (section === 'columns' && line.startsWith('- ')) {
        const columnText = line.slice(2).trim();
        const parts = columnText.split(/\s+-\s+|\s+--\s+/);
        const head = parts.shift() || columnText;
        const details = parts.join(' - ').trim();
        const headMatch = head.match(/^([^:]+):\s+(.+)$/);
        result.columns.push({
          name: headMatch?.[1]?.trim() || head,
          type: headMatch?.[2]?.trim() || '',
          ...(details ? { details } : {}),
        });
        continue;
      }

      if (section === 'primary') {
        result.primaryKeys.push(line.replace(/^[-*]\s*/, '').trim());
        continue;
      }

      if ((section === 'foreign' || section === 'indexes') && line.startsWith('- ')) {
        const itemText = line.slice(2).trim();
        const itemMatch = itemText.match(/^([^:]+):\s+(.+)$/);
        const item = {
          label: itemMatch?.[1]?.trim() || itemText,
          value: itemMatch?.[2]?.trim() || '',
        };
        if (section === 'foreign') result.foreignKeys.push(item);
        else result.indexes.push(item);
      }
    }

    if (
      !result.objectKind &&
      !result.description &&
      !result.estimatedRows &&
      result.columns.length === 0
    ) {
      continue;
    }

    results.push(result);
  }

  if (results.length === 0) return null;

  const query = typeof input?.query === 'string' ? input.query : '';
  return {
    tool: toolName,
    query,
    message: `Found ${results.length} schema match${results.length === 1 ? '' : 'es'}.`,
    results,
  };
}

interface ParsedWebReadPdfMatch {
  text: string;
  matchStart: number | null;
  matchEnd: number | null;
}

interface ParsedWebReadPdfOutput {
  ok: boolean;
  error: string;
  url: string;
  requestedUrl: string;
  query: string;
  text: string;
  textLength: number;
  textStartChar: number | null;
  textEndChar: number | null;
  truncated: boolean;
  matches: ParsedWebReadPdfMatch[];
  durationMs?: number;
}

function parsePartialWebReadPdfOutput(output: string): ParsedWebReadPdfOutput | null {
  const mode = readJsonStringField(output, 'mode');
  const tool = readJsonStringField(output, 'tool');
  if (mode !== 'pdf_read' && tool !== WEB_READ_PDF_TOOL_ID && tool !== WEB_BROWSE_TOOL_ID)
    return null;

  const text = readJsonStringField(output, 'text') ?? '';
  const textLength = readJsonNumberField(output, 'text_length');
  const durationMs = readJsonNumberField(output, 'duration_ms');
  const ok = readJsonBooleanField(output, 'ok');

  return {
    ok: ok !== false,
    error: readJsonStringField(output, 'error') ?? '',
    url: readJsonStringField(output, 'url') ?? '',
    requestedUrl: readJsonStringField(output, 'requested_url') ?? '',
    query: readJsonStringField(output, 'query') ?? '',
    text,
    textLength: textLength ?? text.length,
    textStartChar: readJsonNumberField(output, 'text_start_char'),
    textEndChar: readJsonNumberField(output, 'text_end_char'),
    truncated: readJsonBooleanField(output, 'truncated') ?? true,
    matches: [],
    durationMs: durationMs ?? undefined,
  };
}

function parseWebReadPdfOutput(output: string | undefined | null): ParsedWebReadPdfOutput | null {
  if (!output) return null;
  const parsed = parseNestedJsonRecordValue(output);
  if (!parsed) return parsePartialWebReadPdfOutput(output);
  if (
    parsed.tool !== WEB_READ_PDF_TOOL_ID &&
    !(parsed.tool === WEB_BROWSE_TOOL_ID && parsed.mode === 'pdf_read')
  ) {
    return parsePartialWebReadPdfOutput(output);
  }

  const rawMatches = Array.isArray(parsed.matches) ? parsed.matches : [];
  const matches: ParsedWebReadPdfMatch[] = [];
  for (const item of rawMatches) {
    if (!item || typeof item !== 'object') continue;
    const record = item as Record<string, unknown>;
    const text = typeof record.text === 'string' ? record.text : '';
    const matchStartRaw = record.match_start_char;
    const matchEndRaw = record.match_end_char;
    const matchStart =
      typeof matchStartRaw === 'number' && Number.isFinite(matchStartRaw) ? matchStartRaw : null;
    const matchEnd =
      typeof matchEndRaw === 'number' && Number.isFinite(matchEndRaw) ? matchEndRaw : null;
    if (!text && matchStart == null && matchEnd == null) continue;
    matches.push({ text, matchStart, matchEnd });
  }

  const textStartRaw = parsed.text_start_char;
  const textEndRaw = parsed.text_end_char;
  const textLengthRaw = parsed.text_length;
  const text = typeof parsed.text === 'string' ? parsed.text : '';

  return {
    ok: parsed.ok === true,
    error: typeof parsed.error === 'string' ? parsed.error : '',
    url: typeof parsed.url === 'string' ? parsed.url : '',
    requestedUrl: typeof parsed.requested_url === 'string' ? parsed.requested_url : '',
    query: typeof parsed.query === 'string' ? parsed.query : '',
    text,
    textLength:
      typeof textLengthRaw === 'number' && Number.isFinite(textLengthRaw)
        ? textLengthRaw
        : text.length,
    textStartChar:
      typeof textStartRaw === 'number' && Number.isFinite(textStartRaw) ? textStartRaw : null,
    textEndChar: typeof textEndRaw === 'number' && Number.isFinite(textEndRaw) ? textEndRaw : null,
    truncated: parsed.truncated === true,
    matches,
    durationMs: typeof parsed.duration_ms === 'number' ? parsed.duration_ms : undefined,
  };
}

export const ToolCallDisplay = memo(function ToolCallDisplay({
  toolCall,
  defaultExpanded = false,
  conversationId,
  workspaceId,
  allowRerun = true,
  siblingEvents,
  messageId,
  messageIndex,
  eventIndex,
  onRetrySuccess,
  onLiveVisualizationRefreshSuccess,
  onVisualizationDisplayError,
  onOpenWorkspaceFile,
  onOpenSubagentConversation,
  inChatSearchQuery = '',
  inChatSearchOptions = EMPTY_IN_CHAT_SEARCH_OPTIONS,
}: ToolCallDisplayProps) {
  const [manuallyExpanded, setManuallyExpanded] = useState(defaultExpanded);
  const [copiedButtonKey, setCopiedButtonKey] = useState<string | null>(null);
  const copyFeedbackTimer = useRef<number | null>(null);
  const [isRetrying, setIsRetrying] = useState(false);
  const [retryOutput, setRetryOutput] = useState<string | null>(null);
  const [retryError, setRetryError] = useState<string | null>(null);
  const [retryProgressText, setRetryProgressText] = useState<string | null>(null);
  const [isRefreshingLiveData, setIsRefreshingLiveData] = useState(false);
  const [liveDataRefreshError, setLiveDataRefreshError] = useState<string | null>(null);
  const [visualizationBranches, setVisualizationBranches] = useState<VisualizationBranchSummary[]>(
    [],
  );
  const [activeVisualizationBranchId, setActiveVisualizationBranchId] = useState<string | null>(
    null,
  );
  const [isSwitchingVisualizationBranch, setIsSwitchingVisualizationBranch] = useState(false);
  const retryProgressTimers = useRef<number[]>([]);
  const visualToolName = useMemo(() => getToolVisualName(toolCall.tool), [toolCall.tool]);
  const toolCallPillName = isSolidWorksToolCall(toolCall)
    ? solidWorksToolPillName(toolCall)
    : getToolCallPillName(toolCall);
  const [isRerunning, setIsRerunning] = useState(false);
  const [zoomedImage, setZoomedImage] = useState<string | null>(null);
  const [zoomedImageAlt, setZoomedImageAlt] = useState('Screenshot full view');
  // Per-entry diff state keyed by snapshot+path+writeSignature so a batched
  // tool call can load each file's diff independently and a partial failure
  // does not blank the entire card.
  const [userspaceDiffMap, setUserspaceDiffMap] = useState<Map<string, UserSpaceSnapshotFileDiff>>(
    () => new Map(),
  );
  const [userspaceDiffLoadingMap, setUserspaceDiffLoadingMap] = useState<Map<string, boolean>>(
    () => new Map(),
  );
  const [userspaceDiffErrorMap, setUserspaceDiffErrorMap] = useState<Map<string, string>>(
    () => new Map(),
  );
  const [userspaceCurrentSnapshotId, setUserspaceCurrentSnapshotId] = useState<string | null>(null);
  const [showUserspaceDiffOverlay, setShowUserspaceDiffOverlay] = useState(false);
  const [userspaceOverlayActiveIndex, setUserspaceOverlayActiveIndex] = useState<number>(0);
  const [hydratedUserspaceListEntries, setHydratedUserspaceListEntries] = useState<
    ParsedUserSpaceListEntry[] | null
  >(null);
  const [isHydratingUserspaceList, setIsHydratingUserspaceList] = useState(false);
  const [hydratedUserspaceListError, setHydratedUserspaceListError] = useState<string | null>(null);
  const latestOutput = retryOutput || toolCall.output;
  const activeOutput = isRerunning ? retryOutput : latestOutput;
  const parsedTerminalOutput = useMemo(() => parseTerminalOutput(latestOutput), [latestOutput]);

  // Visualization tools render inline and surface parse failures as failed tool calls.
  const isVisualizationTool = isVisualizationToolCall(toolCall);
  // Only chart/datatable support AI repair; html components get a Reload button instead.
  const canRetryVisualization =
    toolCall.tool === 'create_chart' || toolCall.tool === 'create_datatable';
  const isTerminalCommand = isTerminalToolCall(toolCall) || Boolean(parsedTerminalOutput);
  const isSqlTool = isSqlToolCall(toolCall);
  const rerunKind = getTerminalRerunKind(toolCall);
  const canRerun = allowRerun && canRerunToolCall(toolCall);
  const hasRerunContext =
    rerunKind === USERSPACE_EXEC_RERUN_KIND
      ? Boolean(workspaceId)
      : rerunKind === CONVERSATION_TOOL_RERUN_KIND
        ? Boolean(conversationId && toolCall.connection?.tool_config_id)
        : rerunKind === CHAT_DIAGNOSTIC_RERUN_KIND
          ? Boolean(conversationId)
          : false;
  const activeTerminalOutput = activeOutput;

  // Parse terminal output for terminal-style rendering
  const terminalOutput = useMemo(() => {
    if (!isTerminalCommand) return null;
    return parseTerminalOutput(activeTerminalOutput);
  }, [activeTerminalOutput, isTerminalCommand]);

  // Check if this tool call failed based on output content
  const hasErrorInOutput = useMemo(() => {
    const output = activeOutput;
    if (!output) return false;

    // Prefer structured JSON status checks (avoids false positives on keys like "error_count": 0)
    try {
      const parsed = JSON.parse(output) as Record<string, unknown>;
      if (parsed && typeof parsed === 'object') {
        if (parsed.rejected === true || parsed.success === false) return true;
        if (parsed.ok === false) return true;
        if (typeof parsed.status === 'string') {
          const status = parsed.status.toLowerCase();
          if (
            status.includes('failed') ||
            status.includes('error') ||
            status.includes('rejected')
          ) {
            return true;
          }
        }
        if (typeof parsed.error === 'string' && parsed.error.trim().length > 0) return true;
        return false;
      }
    } catch {
      // Non-JSON output: fall through to conservative text checks
    }

    const outputLower = output.toLowerCase();
    return (
      /(^|\n)\s*error\s*[:-]/i.test(output) ||
      outputLower.includes('validation error') ||
      outputLower.includes('exception') ||
      outputLower.includes('traceback') ||
      outputLower.includes('tool error') ||
      outputLower.includes('failed')
    );
  }, [activeOutput]);

  // Effective output (use retry output if available)
  const effectiveOutput = activeOutput || '';
  const isSolidWorksTool = isSolidWorksToolCall(toolCall);
  const solidWorksResult = useMemo(
    () =>
      isSolidWorksTool
        ? parseSolidWorksResult(effectiveOutput, toolCall.input, toolCall.status)
        : null,
    [effectiveOutput, isSolidWorksTool, toolCall.input, toolCall.status],
  );
  const solidWorksResultId = useMemo(() => {
    if (!isSolidWorksTool) return '';
    if (eventIndex !== undefined) return `solidworks-result-${messageId ?? 'm'}-${eventIndex}`;
    const source = `${toolCall.tool}\0${JSON.stringify(toolCall.input)}`;
    let hash = 2166136261;
    for (let position = 0; position < source.length; position += 1) {
      hash = Math.imul(hash ^ source.charCodeAt(position), 16777619);
    }
    return `solidworks-result-${messageId ?? 'm'}-${(hash >>> 0).toString(16)}`;
  }, [eventIndex, isSolidWorksTool, messageId, toolCall.input, toolCall.tool]);
  const modelArtifact = useMemo(
    () => (hasErrorInOutput ? null : parseModelArtifact({ ...toolCall, output: effectiveOutput })),
    [hasErrorInOutput, toolCall, effectiveOutput],
  );
  const isUserspaceStructuredJsonTool = USERSPACE_STRUCTURED_JSON_TOOL_NAMES.has(toolCall.tool);

  // Split into two memos: the searchable string composition (expensive — stringifies
  // tool input) only re-runs when tool-call data changes; the regex test only re-runs
  // when the query or options change.
  const inChatSearchableText = useMemo(() => {
    if (!inChatSearchQuery) return '';
    const inputText = toolCall.input ? JSON.stringify(toolCall.input) : '';
    return [
      visualToolName,
      toolCall.tool,
      toolCall.connection?.tool_config_name,
      toolCall.connection?.tool_type,
      inputText,
      effectiveOutput,
      retryError ?? '',
    ]
      .filter(Boolean)
      .join('\n');
  }, [
    effectiveOutput,
    inChatSearchQuery,
    retryError,
    toolCall.connection?.tool_config_name,
    toolCall.connection?.tool_type,
    toolCall.input,
    toolCall.tool,
    visualToolName,
  ]);
  const inChatSearchForcesExpanded = useMemo(() => {
    if (!inChatSearchableText) return false;
    return textMatchesInChatSearchQuery(
      inChatSearchableText,
      inChatSearchQuery,
      inChatSearchOptions,
    );
  }, [inChatSearchableText, inChatSearchOptions, inChatSearchQuery]);

  const expanded = manuallyExpanded || inChatSearchForcesExpanded;

  const userspaceWriteBatch = useMemo(() => {
    if (hasErrorInOutput) {
      return parseUserspaceWriteBatch(toolCall.tool, toolCall.output);
    }
    return parseUserspaceWriteBatch(toolCall.tool, effectiveOutput);
  }, [effectiveOutput, hasErrorInOutput, toolCall.output, toolCall.tool]);

  // Legacy single-result alias for the (still single-file) read/render
  // paths. The full batched entries list is available on userspaceWriteBatch.
  const userspaceWriteResult = userspaceWriteBatch?.primary ?? null;

  // Only diffable ops (upsert/patch) drive the diff loader. Move/delete
  // entries are rendered as path rows without diff fetches.
  const diffableEntries = useMemo<ParsedUserSpaceWriteResult[]>(() => {
    if (!userspaceWriteBatch || !workspaceId) return [];
    return userspaceWriteBatch.entries.filter(
      (entry) =>
        USERSPACE_DIFFABLE_TOOL_NAMES.has(entry.toolName) &&
        entry.persisted &&
        !entry.rejected &&
        !entry.noChanges,
    );
  }, [userspaceWriteBatch, workspaceId]);

  useEffect(() => {
    if (!expanded || !workspaceId || diffableEntries.length === 0) {
      return;
    }

    let cancelled = false;

    const loadOne = async (
      snapshotId: string,
      entry: ParsedUserSpaceWriteResult,
      cacheKey: string,
    ): Promise<UserSpaceSnapshotFileDiff> => {
      const cached = userspaceWriteDiffCache.get(cacheKey);
      if (cached) return cached;

      let finalDiff: UserSpaceSnapshotFileDiff;
      try {
        const baselineDiff = await api.getUserSpaceSnapshotFileDiff(
          workspaceId,
          snapshotId,
          entry.path,
        );
        finalDiff =
          entry.file?.content != null ? mergeUserspaceWriteDiff(baselineDiff, entry) : baselineDiff;
      } catch {
        const currentFile = await api.getUserSpaceFile(workspaceId, entry.path);
        const afterContent = entry.file?.content ?? currentFile.content ?? '';
        const lines = afterContent.split('\n').length;
        finalDiff = {
          workspace_id: workspaceId,
          snapshot_id: snapshotId,
          path: entry.path,
          status: 'A',
          before_content: '',
          after_content: afterContent,
          additions: lines,
          deletions: 0,
          is_binary: false,
          is_deleted_in_current: false,
          is_untracked_in_current: false,
        };
      }
      userspaceWriteDiffCache.set(cacheKey, finalDiff);
      trimUserspaceWriteDiffCache();
      return finalDiff;
    };

    const loadAll = async () => {
      try {
        const timeline = await api.getUserSpaceSnapshotTimeline(workspaceId);
        const snapshotId = timeline.current_snapshot_id ?? null;
        if (!snapshotId) {
          throw new Error('No snapshot baseline is available for this workspace yet.');
        }

        if (!cancelled) {
          setUserspaceCurrentSnapshotId(snapshotId);
        }

        // Mark all entries loading up-front so the UI shows progress for
        // each card even before its individual fetch completes.
        if (!cancelled) {
          setUserspaceDiffLoadingMap(() => {
            const next = new Map<string, boolean>();
            for (const entry of diffableEntries) {
              next.set(buildUserspaceToolDiffCacheKey(snapshotId, entry), true);
            }
            return next;
          });
          setUserspaceDiffErrorMap(() => new Map());
        }

        // Capped concurrency: process entries in small parallel batches
        // so a 20-file batched call does not flood the snapshot API.
        const concurrency = 4;
        const queue = [...diffableEntries];
        const runners: Promise<void>[] = [];
        const runOne = async () => {
          while (queue.length > 0) {
            const entry = queue.shift();
            if (!entry) break;
            const cacheKey = buildUserspaceToolDiffCacheKey(snapshotId, entry);
            try {
              const diff = await loadOne(snapshotId, entry, cacheKey);
              if (cancelled) return;
              setUserspaceDiffMap((prev) => {
                const next = new Map(prev);
                next.set(cacheKey, diff);
                return next;
              });
            } catch (err) {
              if (cancelled) return;
              const message = err instanceof Error ? err.message : 'Failed to load file diff';
              setUserspaceDiffErrorMap((prev) => {
                const next = new Map(prev);
                next.set(cacheKey, message);
                return next;
              });
            } finally {
              if (!cancelled) {
                setUserspaceDiffLoadingMap((prev) => {
                  const next = new Map(prev);
                  next.delete(cacheKey);
                  return next;
                });
              }
            }
          }
        };
        for (let i = 0; i < Math.min(concurrency, diffableEntries.length); i += 1) {
          runners.push(runOne());
        }
        await Promise.all(runners);
      } catch (err) {
        if (cancelled) return;
        const message = err instanceof Error ? err.message : 'Failed to load file diffs';
        // Mark every entry errored so cards show the reason.
        setUserspaceDiffLoadingMap(() => new Map());
        setUserspaceDiffErrorMap(() => {
          const next = new Map<string, string>();
          for (const entry of diffableEntries) {
            // Without a snapshot id we can't form the canonical key, so
            // use the path as a fallback identifier.
            next.set(`__error__:${entry.path}`, message);
          }
          return next;
        });
      }
    };

    void loadAll();

    return () => {
      cancelled = true;
    };
  }, [expanded, workspaceId, diffableEntries]);

  const userspaceReadBatch = useMemo(() => {
    if (toolCall.tool !== 'read_userspace_file') return null;
    return parseUserspaceReadBatch(toolCall.tool, effectiveOutput);
  }, [effectiveOutput, toolCall.tool]);

  const userspaceListResult = useMemo(() => {
    if (toolCall.tool !== 'list_userspace_files') return null;
    return parseUserspaceListToolResult(toolCall.tool, effectiveOutput);
  }, [effectiveOutput, toolCall.tool]);

  const userspaceStructuredJsonResult = useMemo(() => {
    return parseUserspaceStructuredJsonToolResult(toolCall.tool, effectiveOutput);
  }, [effectiveOutput, toolCall.tool]);

  useEffect(() => {
    if (toolCall.tool !== 'list_userspace_files' || !workspaceId || !expanded) {
      setHydratedUserspaceListEntries(null);
      setHydratedUserspaceListError(null);
      setIsHydratingUserspaceList(false);
      return;
    }
    if (!userspaceListResult?.truncated) {
      setHydratedUserspaceListEntries(null);
      setHydratedUserspaceListError(null);
      setIsHydratingUserspaceList(false);
      return;
    }

    let cancelled = false;
    setIsHydratingUserspaceList(true);
    setHydratedUserspaceListError(null);

    const hydrate = async () => {
      try {
        const files = await api.listUserSpaceFiles(workspaceId, { includeDirs: false });
        if (cancelled) return;
        const mapped = files
          .map((file) => ({
            path: file.path,
            entryType: file.entry_type === 'directory' ? ('directory' as const) : ('file' as const),
            sizeBytes: Number.isFinite(file.size_bytes) ? Math.max(0, file.size_bytes) : 0,
            updatedAt: file.updated_at || null,
          }))
          .filter((entry) => entry.entryType === 'file' && entry.path.trim().length > 0)
          .sort((a, b) => a.path.localeCompare(b.path));
        setHydratedUserspaceListEntries(mapped);
      } catch (err) {
        if (cancelled) return;
        const message =
          err instanceof Error ? err.message : 'Failed to load full workspace file list.';
        setHydratedUserspaceListError(message);
        setHydratedUserspaceListEntries(null);
      } finally {
        if (!cancelled) {
          setIsHydratingUserspaceList(false);
        }
      }
    };

    void hydrate();

    return () => {
      cancelled = true;
    };
  }, [expanded, toolCall.tool, userspaceListResult?.truncated, workspaceId]);

  const userspaceReadResult = userspaceReadBatch?.primary ?? null;

  const userspaceReadDiff = useMemo((): UserSpaceSnapshotFileDiff | null => {
    if (
      !userspaceReadResult ||
      userspaceReadResult.isRejected ||
      userspaceReadResult.content == null
    )
      return null;
    const normalizedContent = normalizeUserspaceSnippetContent(userspaceReadResult.content);
    const lines = normalizedContent.split('\n').length;
    return {
      workspace_id: '',
      snapshot_id: '',
      path: userspaceReadResult.path,
      status: 'R',
      before_content: '',
      after_content: normalizedContent,
      additions: lines,
      deletions: 0,
      is_binary: false,
      is_deleted_in_current: false,
      is_untracked_in_current: false,
    };
  }, [userspaceReadResult]);

  const screenshotPreview = useMemo(() => {
    if (toolCall.tool !== 'capture_userspace_screenshot' || (!effectiveOutput && !toolCall.mcp)) {
      return null;
    }
    let parsed = {} as ScreenshotToolOutput;
    try {
      parsed = effectiveOutput ? (JSON.parse(effectiveOutput) as ScreenshotToolOutput) : parsed;
    } catch {
      parsed = {} as ScreenshotToolOutput;
    }

    const nested =
      parsed.screenshot && typeof parsed.screenshot === 'object' ? parsed.screenshot : null;
    const mcpResponse = asJsonRecord(parsed.mcp?.response) ?? asJsonRecord(toolCall.mcp?.response);
    const url =
      typeof parsed.preview_image_url === 'string'
        ? parsed.preview_image_url.trim()
        : typeof nested?.preview_image_url === 'string'
          ? nested.preview_image_url.trim()
          : typeof mcpResponse?.preview_image_url === 'string'
            ? mcpResponse.preview_image_url.trim()
            : '';
    if (!url) return null;
    const render = parsed.render ?? nested?.render;
    const width = Number(render?.width || mcpResponse?.effective_width || 0);
    const height = Number(render?.height || mcpResponse?.effective_height || 0);
    const effectiveWait = Number(
      render?.effective_wait_after_load_ms || mcpResponse?.effective_wait_after_load_ms || 0,
    );
    return {
      imageUrl: url,
      width: Number.isFinite(width) && width > 0 ? width : null,
      height: Number.isFinite(height) && height > 0 ? height : null,
      effectiveWait: Number.isFinite(effectiveWait) && effectiveWait > 0 ? effectiveWait : null,
    };
  }, [effectiveOutput, toolCall.mcp, toolCall.tool]);
  const screenshotPreviewForDisplay = !hasErrorInOutput ? screenshotPreview : null;
  const shouldRenderScreenshotOnly = screenshotPreviewForDisplay != null;

  // Check if this is a chart tool
  const chartData = useMemo(() => {
    if (toolCall.tool === 'create_chart' && effectiveOutput && !hasErrorInOutput) {
      return parseChartData(effectiveOutput);
    }
    return null;
  }, [toolCall.tool, effectiveOutput, hasErrorInOutput]);

  // Parse web_search / web_browse structured payloads for pretty rendering
  const webSearchOutput = useMemo(() => {
    if (toolCall.tool !== 'web_search' || !effectiveOutput) return null;
    return parseWebSearchOutput(effectiveOutput);
  }, [toolCall.tool, effectiveOutput]);

  const webBrowseOutput = useMemo(() => {
    if (toolCall.tool !== 'web_browse' || !effectiveOutput) return null;
    return parseWebBrowseOutput(effectiveOutput);
  }, [toolCall.tool, effectiveOutput]);

  const webReadPdfOutput = useMemo(() => {
    if (toolCall.tool !== WEB_READ_PDF_TOOL_ID || !effectiveOutput) return null;
    return parseWebReadPdfOutput(effectiveOutput);
  }, [toolCall.tool, effectiveOutput]);

  const knowledgeSearchOutput = useMemo(() => {
    if (!isKnowledgeSearchToolName(toolCall.tool) || !effectiveOutput) return null;
    return parseKnowledgeSearchOutput(effectiveOutput, toolCall.tool);
  }, [toolCall.tool, effectiveOutput]);

  const schemaSearchOutput = useMemo(() => {
    if (!isSchemaSearchToolName(toolCall.tool) || !effectiveOutput) return null;
    return parseSchemaSearchOutput(effectiveOutput, toolCall.tool, toolCall.input);
  }, [toolCall.input, toolCall.tool, effectiveOutput]);

  // Check if this is a datatable tool
  const datatableData = useMemo(() => {
    if (toolCall.tool === 'create_datatable' && effectiveOutput && !hasErrorInOutput) {
      const result = parseDataTableData(effectiveOutput);
      return result;
    }
    return null;
  }, [toolCall.tool, effectiveOutput, hasErrorInOutput]);

  // Check if this is an html component tool
  const htmlComponentData = useMemo(() => {
    if (toolCall.tool === 'create_html_component' && effectiveOutput && !hasErrorInOutput) {
      return parseHtmlComponentData(effectiveOutput);
    }
    return null;
  }, [toolCall.tool, effectiveOutput, hasErrorInOutput]);
  const htmlComponentConnection = htmlComponentData?.data_connection as
    | VisualizationDataConnection
    | undefined;
  const htmlComponentTable = useMemo(
    () => (htmlComponentData ? getHtmlComponentTable(htmlComponentData) : null),
    [htmlComponentData],
  );
  const [isExportingHtmlComponentXlsx, setIsExportingHtmlComponentXlsx] = useState(false);

  const visualizationToolType: VisualizationToolType | null =
    toolCall.tool === 'create_chart'
      ? 'chart'
      : toolCall.tool === 'create_datatable'
        ? 'datatable'
        : toolCall.tool === 'create_html_component'
          ? 'html_component'
          : null;
  const visualizationDataConnection =
    chartData?.data_connection ?? datatableData?.data_connection ?? htmlComponentConnection;
  const hasRefreshableLiveVisualization = Boolean(
    visualizationToolType &&
    hasRefreshableVisualizationConnection(visualizationDataConnection, visualizationToolType),
  );
  const hasPersistedVisualizationContext =
    Boolean(conversationId) && typeof eventIndex === 'number';
  const refreshDisabledReason =
    hasRefreshableLiveVisualization && !hasPersistedVisualizationContext
      ? 'Refresh available when response finishes'
      : null;

  useEffect(() => {
    let cancelled = false;
    if (
      !conversationId ||
      !visualizationToolType ||
      typeof eventIndex !== 'number' ||
      !hasRefreshableLiveVisualization
    ) {
      setVisualizationBranches([]);
      setActiveVisualizationBranchId(null);
      return;
    }
    void api
      .listVisualizationBranches(
        conversationId,
        {
          tool_type: visualizationToolType,
          ...(messageId ? { message_id: messageId } : {}),
          ...(typeof messageIndex === 'number' ? { message_index: messageIndex } : {}),
          event_index: eventIndex,
        },
        workspaceId,
      )
      .then((result) => {
        if (cancelled) return;
        setVisualizationBranches(result.branches || []);
        setActiveVisualizationBranchId(result.active_branch_id || null);
      })
      .catch(() => {
        if (cancelled) return;
        setVisualizationBranches([]);
        setActiveVisualizationBranchId(null);
      });
    return () => {
      cancelled = true;
    };
  }, [
    conversationId,
    eventIndex,
    hasRefreshableLiveVisualization,
    messageId,
    messageIndex,
    visualizationToolType,
    workspaceId,
  ]);

  // Determine if this visualization tool call actually failed
  // (either error in output OR parsing failed for visualization tools)
  const isFailed = useMemo(() => {
    if (hasErrorInOutput) return true;
    // If it's a visualization tool with output but parsing failed, that's also a failure
    if (isVisualizationTool && toolCall.output && toolCall.status === 'complete') {
      if (toolCall.tool === 'create_chart' && !chartData) return true;
      if (toolCall.tool === 'create_datatable' && !datatableData) return true;
      if (toolCall.tool === 'create_html_component' && !htmlComponentData) return true;
    }
    return false;
  }, [
    hasErrorInOutput,
    isVisualizationTool,
    toolCall.output,
    toolCall.status,
    toolCall.tool,
    chartData,
    datatableData,
    htmlComponentData,
  ]);

  // Parse table metadata from output if present (for SQL results)
  const { tableData, displayText } = useMemo(() => {
    if (!effectiveOutput) return { tableData: null, displayText: '' };
    return parseTableMetadata(effectiveOutput);
  }, [effectiveOutput]);
  const handleDownloadResultTableCsv = useCallback(() => {
    if (!tableData) return;
    downloadCsv(
      tableData.columns,
      tableData.rows,
      sanitizeDownloadFilename(`${toolCall.tool || 'results'}-results`, 'csv'),
    );
  }, [tableData, toolCall.tool]);
  const visibleDisplayText =
    toolCall.tool === WEB_READ_PDF_TOOL_ID ? maskHiddenToolNames(displayText) : displayText;

  // Memoize formatted input to avoid recalculating on every render
  const inputDisplay = useMemo(() => {
    if (!toolCall.input) return '';
    // Try to find the query or code in common field names
    const queryFields = ['query', 'sql', 'code', 'command', 'python_code'];
    for (const field of queryFields) {
      if (toolCall.input[field] && typeof toolCall.input[field] === 'string') {
        return toolCall.input[field] as string;
      }
    }
    // Fall back to JSON
    return JSON.stringify(toolCall.input, null, 2);
  }, [toolCall.input]);

  const mcpDisplay = useMemo(() => {
    if (!toolCall.mcp) return null;
    const serverLabel = toolCall.mcp.server_name || toolCall.mcp.server_id || 'MCP server';
    const toolName = toolCall.mcp.tool_name || toolCall.tool;
    return {
      title: `${serverLabel} / ${toolName}`,
      request: JSON.stringify(toolCall.mcp.request ?? {}, null, 2),
      response: JSON.stringify(toolCall.mcp.response ?? {}, null, 2),
    };
  }, [toolCall.mcp, toolCall.tool]);

  const copyToClipboard = useCallback(
    async (text: string, type: 'query' | 'result', buttonId = 'default') => {
      try {
        await navigator.clipboard.writeText(text);
        const key = `${type}:${buttonId}`;
        setCopiedButtonKey(key);
        if (copyFeedbackTimer.current != null) {
          window.clearTimeout(copyFeedbackTimer.current);
        }
        copyFeedbackTimer.current = window.setTimeout(() => {
          setCopiedButtonKey((current) => (current === key ? null : current));
        }, 2000);
      } catch (err) {
        console.error('Failed to copy:', err);
      }
    },
    [],
  );

  const isCopiedButton = useCallback(
    (type: 'query' | 'result', buttonId: string) => copiedButtonKey === `${type}:${buttonId}`,
    [copiedButtonKey],
  );
  useEffect(
    () => () => {
      if (copyFeedbackTimer.current != null) {
        window.clearTimeout(copyFeedbackTimer.current);
      }
    },
    [],
  );

  const clearRetryProgressTimers = useCallback(() => {
    retryProgressTimers.current.forEach((timerId) => window.clearTimeout(timerId));
    retryProgressTimers.current = [];
  }, []);

  useEffect(() => () => clearRetryProgressTimers(), [clearRetryProgressTimers]);

  // Handle retry for visualization tools
  const handleRetry = useCallback(
    async (e: React.MouseEvent) => {
      e.preventDefault();
      e.stopPropagation();

      if (!canRetryVisualization) return;
      if (!conversationId) {
        setRetryError('Cannot retry: missing conversation context');
        return;
      }

      // Find deterministic source data from nearby tool calls when available.
      let sourceData: { columns: string[]; rows: unknown[][] } | null = null;

      if (siblingEvents) {
        for (const event of [...siblingEvents].reverse()) {
          if (event.type === 'tool' && event.output) {
            const metadata = parseTableMetadata(event.output);
            if (metadata.tableData) {
              sourceData = {
                columns: metadata.tableData.columns,
                rows: metadata.tableData.rows,
              };
              break;
            }
          }
        }
      }

      setIsRetrying(true);
      setRetryError(null);
      setRetryProgressText('Checking source data...');
      clearRetryProgressTimers();
      retryProgressTimers.current = [
        window.setTimeout(() => setRetryProgressText('Re-running source query if needed...'), 1000),
        window.setTimeout(() => setRetryProgressText('Repairing visualization data...'), 2500),
        window.setTimeout(() => setRetryProgressText('Validating repaired output...'), 5000),
      ];

      try {
        const toolType = toolCall.tool === 'create_chart' ? 'chart' : 'datatable';
        const request: RetryVisualizationRequest = {
          tool_type: toolType,
          ...(sourceData ? { source_data: sourceData } : {}),
          title: toolType === 'chart' ? 'Chart' : 'Data',
          allow_ai_repair: true,
          allow_source_rerun: true,
          failed_tool_input: toolCall.input,
          failed_tool_output: toolCall.output,
          context_events: buildVisualizationRetryContextEvents(siblingEvents),
          ...(messageId ? { message_id: messageId } : {}),
          ...(typeof messageIndex === 'number' ? { message_index: messageIndex } : {}),
          ...(typeof eventIndex === 'number' ? { event_index: eventIndex } : {}),
        };

        const result = await api.retryVisualization(conversationId, request, workspaceId);

        if (result.success && result.output) {
          setRetryOutput(result.output);
          onRetrySuccess?.(result.output);
        } else {
          setRetryError(result.error || 'Unknown error');
          setManuallyExpanded(true);
        }
      } catch (err) {
        setRetryError(err instanceof Error ? err.message : 'Request failed');
        setManuallyExpanded(true);
      } finally {
        clearRetryProgressTimers();
        setRetryProgressText(null);
        setIsRetrying(false);
      }
    },
    [
      canRetryVisualization,
      clearRetryProgressTimers,
      conversationId,
      eventIndex,
      messageId,
      messageIndex,
      siblingEvents,
      toolCall.input,
      toolCall.output,
      toolCall.tool,
      onRetrySuccess,
      workspaceId,
    ],
  );

  const handleHtmlComponentXlsxExport = useCallback(async () => {
    if (
      !conversationId ||
      !htmlComponentData ||
      !htmlComponentTable ||
      isExportingHtmlComponentXlsx
    ) {
      return;
    }
    const title = htmlComponentData.title?.trim() || 'HTML component';
    setIsExportingHtmlComponentXlsx(true);
    try {
      await api.downloadConversationExport(
        conversationId,
        {
          filename: sanitizeDownloadFilename(title, 'xlsx'),
          format: 'xlsx',
          source_kind: 'table',
          title,
          table: htmlComponentTable,
        },
        workspaceId,
      );
    } catch (err) {
      console.error('Failed to download XLSX export:', err);
    } finally {
      setIsExportingHtmlComponentXlsx(false);
    }
  }, [
    conversationId,
    htmlComponentData,
    htmlComponentTable,
    isExportingHtmlComponentXlsx,
    workspaceId,
  ]);

  // Persist user-edited html component markup as a new visualization version so the
  // original stays reachable through the version controls.
  const handleHtmlComponentSave = useCallback(
    async (html: string) => {
      if (!conversationId) {
        throw new Error('Cannot save: missing conversation context');
      }
      if (typeof eventIndex !== 'number') {
        throw new Error('Cannot save: missing component event context');
      }
      const result = await api.updateHtmlComponent(
        conversationId,
        {
          ...(messageId ? { message_id: messageId } : {}),
          ...(typeof messageIndex === 'number' ? { message_index: messageIndex } : {}),
          event_index: eventIndex,
          html,
        },
        workspaceId,
      );
      if (!result.success || !result.output) {
        throw new Error(result.error || 'Failed to save component');
      }
      setRetryOutput(result.output);
      setVisualizationBranches(result.branches || []);
      setActiveVisualizationBranchId(result.active_branch_id || null);
      setLiveDataRefreshError(null);
      onLiveVisualizationRefreshSuccess?.(result);
    },
    [
      conversationId,
      eventIndex,
      messageId,
      messageIndex,
      onLiveVisualizationRefreshSuccess,
      workspaceId,
    ],
  );

  const handleLiveDataRefresh = useCallback(
    async (e: React.MouseEvent) => {
      e.preventDefault();
      e.stopPropagation();
      if (!conversationId) {
        setLiveDataRefreshError('Cannot refresh: missing conversation context');
        return;
      }
      if (typeof eventIndex !== 'number') {
        setLiveDataRefreshError('Cannot refresh: missing visualization event context');
        return;
      }

      if (!visualizationToolType) {
        setLiveDataRefreshError('Cannot refresh: unsupported visualization tool');
        return;
      }
      setIsRefreshingLiveData(true);
      setLiveDataRefreshError(null);
      try {
        const result = await api.refreshLiveVisualization(
          conversationId,
          {
            tool_type: visualizationToolType,
            ...(messageId ? { message_id: messageId } : {}),
            ...(typeof messageIndex === 'number' ? { message_index: messageIndex } : {}),
            event_index: eventIndex,
          },
          workspaceId,
        );
        if (!result.success || !result.output) {
          throw new Error(result.error || 'Live data refresh failed');
        }
        setRetryOutput(result.output);
        setVisualizationBranches(result.branches || []);
        setActiveVisualizationBranchId(result.active_branch_id || null);
        onLiveVisualizationRefreshSuccess?.(result);
      } catch (err) {
        const errorMsg = err instanceof Error ? err.message : 'Live data refresh failed';
        setLiveDataRefreshError(errorMsg);
      } finally {
        setIsRefreshingLiveData(false);
      }
    },
    [
      conversationId,
      eventIndex,
      messageId,
      messageIndex,
      onLiveVisualizationRefreshSuccess,
      visualizationToolType,
      workspaceId,
    ],
  );

  const handleVisualizationBranchSelect = useCallback(
    async (branchId: string) => {
      if (!conversationId || !branchId || branchId === activeVisualizationBranchId) return;
      setIsSwitchingVisualizationBranch(true);
      setLiveDataRefreshError(null);
      try {
        const result = await api.switchVisualizationBranch(
          conversationId,
          { branch_id: branchId },
          workspaceId,
        );
        if (!result.success || !result.output) {
          throw new Error(result.error || 'Visualization version switch failed');
        }
        setRetryOutput(result.output);
        setVisualizationBranches(result.branches || []);
        setActiveVisualizationBranchId(result.active_branch_id || branchId);
        onLiveVisualizationRefreshSuccess?.(result);
      } catch (err) {
        const errorMsg = err instanceof Error ? err.message : 'Visualization version switch failed';
        setLiveDataRefreshError(errorMsg);
      } finally {
        setIsSwitchingVisualizationBranch(false);
      }
    },
    [activeVisualizationBranchId, conversationId, onLiveVisualizationRefreshSuccess, workspaceId],
  );

  // Handle re-run for terminal commands
  const handleRerunCommand = useCallback(
    async (e: React.MouseEvent) => {
      e.stopPropagation();
      if (!canRerun || !rerunKind || isRerunning || !inputDisplay) return;
      setIsRerunning(true);
      setRetryOutput(null);
      setRetryError(null);
      try {
        if (rerunKind === USERSPACE_EXEC_RERUN_KIND) {
          if (!workspaceId) return;
          const result = await api.execWorkspaceCommand(
            workspaceId,
            inputDisplay,
            (toolCall.input?.timeout_seconds as number) || 30,
            (toolCall.input?.cwd as string) || undefined,
          );
          const payload = {
            tool: 'run_terminal_command',
            status: result.timed_out
              ? 'command_timed_out'
              : result.exit_code !== 0
                ? 'command_failed'
                : 'completed',
            cwd: result.cwd ?? (toolCall.input?.cwd as string) ?? '.',
            exit_code: result.exit_code ?? 0,
            ...(result.stdout ? { stdout: result.stdout } : {}),
            ...(result.stderr ? { stderr: result.stderr } : {}),
            ...(result.timed_out ? { timed_out: true } : {}),
            ...(result.truncated ? { truncated: true } : {}),
          };
          setRetryOutput(JSON.stringify(payload, null, 2));
          return;
        }

        if (
          rerunKind === CONVERSATION_TOOL_RERUN_KIND ||
          rerunKind === CHAT_DIAGNOSTIC_RERUN_KIND
        ) {
          if (!conversationId) return;
          const toolConfigId = toolCall.connection?.tool_config_id;
          if (rerunKind === CONVERSATION_TOOL_RERUN_KIND && !toolConfigId) return;
          const result = await api.retryTerminalToolCall(
            conversationId,
            rerunKind === CONVERSATION_TOOL_RERUN_KIND
              ? {
                  tool_config_id: toolConfigId,
                  input: toolCall.input || {},
                }
              : {
                  builtin_tool_id: CHAT_DIAGNOSTIC_COMMAND_TOOL_ID,
                  input: toolCall.input || {},
                },
            workspaceId,
          );
          if (result.output) {
            setRetryOutput(result.output);
            return;
          }
          if (!result.success) {
            throw new Error(result.error || 'Re-run failed');
          }
          throw new Error('Re-run produced no output');
        }
      } catch (err) {
        setRetryError(err instanceof Error ? err.message : 'Re-run failed');
      } finally {
        setIsRerunning(false);
      }
    },
    [
      canRerun,
      rerunKind,
      isRerunning,
      inputDisplay,
      workspaceId,
      conversationId,
      toolCall.connection,
      toolCall.input,
    ],
  );

  // Determine the tool-type icon (always visible)
  const getToolIcon = () => {
    if (toolCall.tool === WEB_READ_PDF_TOOL_ID) return <FileText size={14} />;
    const name = visualToolName.toLowerCase();
    if (name.includes('sql') || name.includes('database') || name.includes('db'))
      return <Database size={14} />;
    if (name.includes('search') || name.includes('retrieval') || name.includes('index'))
      return <Search size={14} />;
    if (name.includes('chart') || name.includes('datatable') || name.includes('visuali'))
      return <BarChart3 size={14} />;
    if (
      name.includes('shell') ||
      name.includes('command') ||
      name.includes('ssh') ||
      name.includes('terminal') ||
      name.includes('exec')
    )
      return <Terminal size={14} />;
    if (name.includes('screenshot') || name.includes('image') || name.includes('preview'))
      return <ImageIcon size={14} />;
    if (
      name.includes('file') ||
      name.includes('read') ||
      name.includes('write') ||
      name.includes('userspace')
    )
      return <FileText size={14} />;
    if (
      name.includes('web') ||
      name.includes('http') ||
      name.includes('url') ||
      name.includes('fetch') ||
      name.includes('browse')
    )
      return <Globe size={14} />;
    if (name.includes('code') || name.includes('odoo') || name.includes('python'))
      return <Code size={14} />;
    if (name.includes('schema') || name.includes('pdm') || name.includes('metadata'))
      return <FolderSearch size={14} />;
    return <Wrench size={14} />;
  };

  // Determine the status icon (overrides tool icon when active)
  const getStatusIcon = () => {
    if (toolCall.status === 'running' || isRerunning) {
      return <MiniLoadingSpinner variant="icon" size={14} />;
    }
    if (isFailed && isVisualizationTool) {
      return <AlertCircle size={14} className="tool-call-error-icon" />;
    }
    if (isFailed && isTerminalCommand) {
      return <AlertCircle size={14} className="tool-call-error-icon" />;
    }
    return null;
  };

  const statusIcon = getStatusIcon();
  const toolIcon = getToolIcon();
  const userspaceWriteSummary = userspaceWriteResult
    ? formatUserspaceWriteSummary(userspaceWriteResult)
    : '';
  const loadedToolNames = useMemo(() => parseLoadedToolNamesOutput(toolCall), [toolCall]);

  // Helper to look up an entry's diff/loading/error from the per-entry maps.
  const getEntryDiffState = (entry: ParsedUserSpaceWriteResult) => {
    if (!userspaceCurrentSnapshotId) {
      return {
        cacheKey: '',
        diff: null as UserSpaceSnapshotFileDiff | null,
        loading: false,
        error: userspaceDiffErrorMap.get(`__error__:${entry.path}`) ?? null,
      };
    }
    const cacheKey = buildUserspaceToolDiffCacheKey(userspaceCurrentSnapshotId, entry);
    return {
      cacheKey,
      diff: userspaceDiffMap.get(cacheKey) ?? null,
      loading: Boolean(userspaceDiffLoadingMap.get(cacheKey)),
      error:
        userspaceDiffErrorMap.get(cacheKey) ??
        userspaceDiffErrorMap.get(`__error__:${entry.path}`) ??
        null,
    };
  };

  // Build the list of overlay entries (in entry order) for the batched
  // FileDiffOverlay. Non-diffable ops still appear in the nav so the
  // overlay reflects the full batch.
  const userspaceOverlayEntries = useMemo<FileDiffOverlayEntry[]>(() => {
    if (!userspaceWriteBatch) return [];
    return userspaceWriteBatch.entries.map((entry, index) => {
      const state = getEntryDiffState(entry);
      return {
        key: `${entry.op}:${entry.path}:${entry.writeSignature ?? index}`,
        path: entry.path,
        op: entry.op,
        diff: state.diff,
        loading: state.loading,
        error: state.error,
      };
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    userspaceWriteBatch,
    userspaceDiffMap,
    userspaceDiffLoadingMap,
    userspaceDiffErrorMap,
    userspaceCurrentSnapshotId,
  ]);

  // Special rendering for chart tool - show chart inline without collapsible.
  // Keep these returns after every hook in this component so tool-call output
  // transitions cannot change the hook count between renders.
  if (isHiddenToolCall(toolCall)) {
    return null;
  }

  if (loadedToolNames) {
    const label =
      loadedToolNames.length === 1
        ? `Loaded tool ${formatToolRuntimeDisplayName(loadedToolNames[0])}`
        : `Loaded tools ${loadedToolNames.map(formatToolRuntimeDisplayName).join(', ')}`;
    return (
      <div className="tool-call-load-tools-flat">
        <span className="tool-call-load-tools-flat-icon" aria-hidden="true">
          <Wrench size={14} />
        </span>
        <span className="tool-call-load-tools-flat-label">{label}</span>
      </div>
    );
  }

  if (chartData) {
    const canRefreshChart =
      hasRefreshableVisualizationConnection(chartData.data_connection, 'chart') &&
      Boolean(conversationId);
    return (
      <div className="tool-call tool-call-chart tool-call-complete">
        <ChartDisplay
          chartData={chartData}
          canRefresh={canRefreshChart}
          isRefreshDisabled={!hasPersistedVisualizationContext}
          refreshDisabledReason={refreshDisabledReason}
          isRefreshing={isRefreshingLiveData}
          refreshError={liveDataRefreshError}
          onRefresh={handleLiveDataRefresh}
          branches={visualizationBranches}
          activeBranchId={activeVisualizationBranchId}
          isSwitchingBranch={isSwitchingVisualizationBranch}
          onSelectBranch={handleVisualizationBranchSelect}
        />
      </div>
    );
  }

  // Special rendering for datatable tool - show table inline without collapsible
  if (datatableData) {
    const canRefreshTable =
      hasRefreshableVisualizationConnection(datatableData.data_connection, 'datatable') &&
      Boolean(conversationId);
    return (
      <div className="tool-call tool-call-datatable tool-call-complete">
        <DataTableDisplay
          tableData={datatableData}
          conversationId={conversationId}
          workspaceId={workspaceId}
          canRefresh={canRefreshTable}
          isRefreshDisabled={!hasPersistedVisualizationContext}
          refreshDisabledReason={refreshDisabledReason}
          isRefreshing={isRefreshingLiveData}
          refreshError={liveDataRefreshError}
          onRefresh={handleLiveDataRefresh}
          branches={visualizationBranches}
          activeBranchId={activeVisualizationBranchId}
          isSwitchingBranch={isSwitchingVisualizationBranch}
          onSelectBranch={handleVisualizationBranchSelect}
          onDisplayError={onVisualizationDisplayError}
        />
      </div>
    );
  }

  // Special rendering for html component tool - sandboxed iframe inline without collapsible.
  // The anchor/description are injected here so HtmlComponentDisplay never imports ChatPanel.
  if (htmlComponentData) {
    const canRefreshComponent =
      hasRefreshableVisualizationConnection(htmlComponentConnection, 'html_component') &&
      Boolean(conversationId);
    const componentTitle = htmlComponentData.title?.trim() || 'HTML component';
    const exportControls = htmlComponentTable ? (
      <VisualizationExportControls
        onCsv={() =>
          downloadCsv(htmlComponentTable.columns, htmlComponentTable.rows, componentTitle)
        }
        onXlsx={conversationId ? handleHtmlComponentXlsxExport : undefined}
        isExportingXlsx={isExportingHtmlComponentXlsx}
      />
    ) : undefined;
    return (
      <div className="tool-call tool-call-html-component tool-call-complete">
        <HtmlComponentDisplay
          component={htmlComponentData}
          onDisplayError={onVisualizationDisplayError}
          onSaveHtml={
            allowRerun !== false && hasPersistedVisualizationContext
              ? handleHtmlComponentSave
              : undefined
          }
          descriptionNode={
            htmlComponentData.description ? (
              <LinkifiedText text={htmlComponentData.description} />
            ) : undefined
          }
          anchor={
            <VisualizationVersionAnchor
              canRefresh={canRefreshComponent}
              isRefreshDisabled={!hasPersistedVisualizationContext}
              refreshDisabledReason={refreshDisabledReason}
              isRefreshing={isRefreshingLiveData}
              refreshError={liveDataRefreshError}
              onRefresh={handleLiveDataRefresh}
              branches={visualizationBranches}
              activeBranchId={activeVisualizationBranchId}
              isSwitchingBranch={isSwitchingVisualizationBranch}
              onSelectBranch={handleVisualizationBranchSelect}
              extraControls={exportControls}
            />
          }
        />
      </div>
    );
  }

  // Dedicated subagent orchestration UI: avoid raw JSON for spawn_subagents.
  if (toolCall.tool === WORKSPACE_SUBAGENTS_TOOL_ID) {
    return (
      <SubAgentToolDisplay
        toolCall={toolCall}
        workspaceId={workspaceId}
        parentConversationId={conversationId}
        onOpenWorkspaceFile={onOpenWorkspaceFile}
        onOpenSubagentConversation={onOpenSubagentConversation}
        showToolCalls={true}
      />
    );
  }

  const openUserspaceOverlayAt = (index: number) => {
    setUserspaceOverlayActiveIndex(index);
    setShowUserspaceDiffOverlay(true);
  };

  const renderUserspaceWriteEntry = (
    entry: ParsedUserSpaceWriteResult,
    index: number,
    options: { showSummaryFallback: boolean; batched?: boolean },
  ): ReactNode => {
    const { diff, loading, error } = getEntryDiffState(entry);
    const isDiffable =
      USERSPACE_DIFFABLE_TOOL_NAMES.has(entry.toolName) ||
      entry.op === 'upsert' ||
      entry.op === 'patch';
    const showDiffCard = isDiffable && !loading && Boolean(diff);
    const fallbackText = entry.error
      ? entry.error
      : entry.message
        ? entry.message
        : options.showSummaryFallback
          ? userspaceWriteSummary || displayText || (toolCall.output ?? '')
          : '';
    const statusGlyph =
      entry.op === 'delete'
        ? 'D'
        : entry.op === 'move'
          ? 'R'
          : (diff?.status ?? (entry.rejected ? 'X' : 'M'));
    const opLabel =
      entry.op === 'upsert'
        ? 'Upsert'
        : entry.op === 'patch'
          ? 'Patch'
          : entry.op === 'move'
            ? 'Move'
            : 'Delete';
    const batched = Boolean(options.batched);
    const sectionClass = batched
      ? 'tool-call-section tool-call-userspace-batched-entry'
      : 'tool-call-section';
    const metaText = batched
      ? entry.rejected
        ? entry.error || entry.message || 'Rejected'
        : entry.noChanges
          ? 'No changes'
          : ''
      : (diff ? formatDiffStatus(diff.status) : null) ||
        entry.message ||
        (entry.rejected ? 'Rejected' : entry.noChanges ? 'No changes' : 'Updated');
    const diffCounts = diff ? `+${diff.additions} -${diff.deletions}` : '';

    return (
      <div className={sectionClass} key={`${entry.op}:${entry.path}:${index}`}>
        {!batched && (
          <div className="tool-call-section-header">
            <span className="tool-call-section-label">{`${opLabel}:`}</span>
            {showDiffCard ? (
              <button
                type="button"
                className="tool-call-retry-btn"
                onClick={() => openUserspaceOverlayAt(index)}
                title="Open full diff"
              >
                <Diff size={12} />
                <span>Full Diff</span>
              </button>
            ) : (
              <button
                className="tool-call-copy-btn"
                onClick={() =>
                  copyToClipboard(fallbackText || entry.path, 'result', `userspace-write-${index}`)
                }
                title="Copy result"
              >
                {isCopiedButton('result', `userspace-write-${index}`) ? (
                  <Check size={12} />
                ) : (
                  <Copy size={12} />
                )}
              </button>
            )}
          </div>
        )}
        <div className="tool-call-userspace-write-summary">
          <div className="tool-call-userspace-write-summary-row">
            <FileTypeIcon path={entry.path} size={13} />
            {batched && (
              <span className="tool-call-userspace-batched-op" title={opLabel}>
                {opLabel}
              </span>
            )}
            {onOpenWorkspaceFile ? (
              <button
                className="tool-call-userspace-write-path tool-call-userspace-write-path-link"
                title={entry.oldPath ? `${entry.oldPath} → ${entry.path}` : entry.path}
                onClick={() => onOpenWorkspaceFile(entry.path)}
              >
                {entry.oldPath ? `${entry.oldPath} → ${entry.path}` : entry.path}
              </button>
            ) : (
              <span
                className="tool-call-userspace-write-path"
                title={entry.oldPath ? `${entry.oldPath} → ${entry.path}` : entry.path}
              >
                {entry.oldPath ? `${entry.oldPath} → ${entry.path}` : entry.path}
              </span>
            )}
            {batched && diffCounts && (
              <span className="tool-call-userspace-batched-counts">{diffCounts}</span>
            )}
            <span
              className={`userspace-snapshot-diff-status userspace-snapshot-diff-status-${String(statusGlyph).toLowerCase()}`}
            >
              {statusGlyph}
            </span>
            {batched && showDiffCard && (
              <button
                type="button"
                className="tool-call-userspace-batched-action"
                onClick={() => openUserspaceOverlayAt(index)}
                title="Open full diff"
              >
                <Diff size={12} />
              </button>
            )}
          </div>
          {metaText && (
            <div className="tool-call-userspace-write-meta">
              {metaText}
              {!batched && diffCounts ? ` | ${diffCounts}` : ''}
            </div>
          )}
        </div>
        {loading && (
          <div className="tool-call-userspace-diff-loading">
            <MiniLoadingSpinner variant="icon" size={14} />
            <span>Loading diff from current snapshot...</span>
          </div>
        )}
        {!loading && !diff && fallbackText && !batched && (
          <pre className="tool-call-code">{fallbackText}</pre>
        )}
        {error && <div className="tool-call-userspace-diff-error">{error}</div>}
        {showDiffCard && diff && (
          <div className="tool-call-userspace-diff-card">
            <UserSpaceFileDiffView
              diff={diff}
              beforeLabel="Last Snapshot"
              afterLabel="Tool Result"
              compact
              maxLines={batched ? 14 : undefined}
            />
          </div>
        )}
      </div>
    );
  };

  const renderUserspaceResultBody = (): ReactNode => {
    if (solidWorksResult) {
      return (
        <SolidWorksToolResult
          parsed={solidWorksResult}
          rawOutput={effectiveOutput}
          resultId={solidWorksResultId}
          maskText={maskHiddenToolNames}
          artifactShown={Boolean(modelArtifact)}
          renderMarkdown={(markdown) => <MemoizedMarkdown content={markdown} />}
        />
      );
    }
    if (isKnowledgeSearchToolName(toolCall.tool) && knowledgeSearchOutput) {
      const search = knowledgeSearchOutput;
      const toolTitle =
        toolCall.tool === KNOWLEDGE_SEARCH_TOOL_NAME
          ? 'Knowledge search'
          : `Index search (${search.indexName || toolCall.tool})`;
      const isErrorState = !search.ok || search.status === 'error' || search.errors.length > 0;
      const queryText = search.query || (toolCall.input?.query as string) || '';
      const visibleResultCount = search.results.length;
      const declaredResultCount = search.declaredTotalResults ?? search.totalResults;
      const hasTruncatedResultSet = declaredResultCount > visibleResultCount;

      const metaParts: string[] = [];
      if (search.indexName) {
        metaParts.push(`index: ${search.indexName}`);
      } else if (search.indexesSearched.length > 0) {
        metaParts.push(
          `${search.indexesSearched.length} index${search.indexesSearched.length === 1 ? '' : 'es'}`,
        );
      }
      metaParts.push(
        hasTruncatedResultSet
          ? `${visibleResultCount}/${declaredResultCount} results shown`
          : `${visibleResultCount} result${visibleResultCount === 1 ? '' : 's'}`,
      );
      if (search.k > 0) metaParts.push(`k=${search.k}`);
      if (typeof search.durationMs === 'number') {
        metaParts.push(`${Math.round(search.durationMs)} ms`);
      }

      const indexSummary = search.indexesSearched
        .filter((idx) => idx.name)
        .map((idx) => {
          const displayCount = hasTruncatedResultSet
            ? `${idx.resultCount}+`
            : String(idx.resultCount);
          return (
            <span
              className={`tool-call-knowledge-index-chip ${idx.ok ? 'tool-call-knowledge-index-chip-ok' : 'tool-call-knowledge-index-chip-error'}`}
              key={idx.name}
              title={
                idx.ok
                  ? hasTruncatedResultSet
                    ? `At least ${idx.resultCount} visible result${idx.resultCount === 1 ? '' : 's'} for ${idx.name}; full output was truncated`
                    : `${idx.resultCount} result${idx.resultCount === 1 ? '' : 's'}`
                  : 'Search failed'
              }
            >
              <span className="tool-call-knowledge-index-chip-name">{idx.name}</span>
              <span className="tool-call-knowledge-index-chip-count">
                {idx.ok ? displayCount : 'error'}
              </span>
            </span>
          );
        });

      return (
        <div className="tool-call-section tool-call-knowledge-section">
          <div className="tool-call-section-header">
            <span className="tool-call-section-label">
              <Database size={12} />
              <span>{toolTitle}</span>
            </span>
            <div className="tool-call-terminal-header-actions">
              <button
                className="tool-call-copy-btn"
                onClick={() =>
                  copyToClipboard(effectiveOutput, 'result', `knowledge-search-${toolCall.tool}`)
                }
                title="Copy JSON"
              >
                {isCopiedButton('result', `knowledge-search-${toolCall.tool}`) ? (
                  <Check size={12} />
                ) : (
                  <Copy size={12} />
                )}
              </button>
            </div>
          </div>
          {queryText && (
            <div className="tool-call-web-query" title={queryText}>
              <Database size={12} aria-hidden="true" />
              <span>{queryText}</span>
              <button
                className="tool-call-copy-btn"
                onClick={() =>
                  copyToClipboard(queryText, 'query', `knowledge-search-query-${toolCall.tool}`)
                }
                title="Copy query"
              >
                {isCopiedButton('query', `knowledge-search-query-${toolCall.tool}`) ? (
                  <Check size={12} />
                ) : (
                  <Copy size={12} />
                )}
              </button>
            </div>
          )}
          <div className="tool-call-web-meta">{metaParts.join(' \u00b7 ')}</div>
          {indexSummary.length > 0 && (
            <div className="tool-call-knowledge-index-chips">{indexSummary}</div>
          )}
          {search.message && <div className="tool-call-knowledge-message">{search.message}</div>}
          {hasTruncatedResultSet && (
            <div className="tool-call-knowledge-result-truncated">
              Only {visibleResultCount} of {declaredResultCount} results were available in this
              stored output; the original tool output was truncated.
            </div>
          )}
          {isErrorState && search.errors.length > 0 && (
            <div className="tool-call-web-error">
              <AlertCircle size={12} />
              <span>{search.errors.join(' \u00b7 ')}</span>
            </div>
          )}
          {search.results.length > 0 ? (
            <ol className="tool-call-knowledge-results">
              {search.results.map((result, idx) => (
                <li
                  className="tool-call-knowledge-result"
                  key={`${result.indexName || 'idx'}:${result.source}:${idx}`}
                >
                  <div className="tool-call-knowledge-result-head">
                    {result.indexName && (
                      <span
                        className="tool-call-knowledge-result-index"
                        title={`Index: ${result.indexName}`}
                      >
                        {result.indexName}
                      </span>
                    )}
                    <span className="tool-call-knowledge-result-source" title={result.source}>
                      {result.source}
                    </span>
                    {typeof result.score === 'number' && Number.isFinite(result.score) && (
                      <span
                        className="tool-call-knowledge-index-chip tool-call-knowledge-index-chip-ok"
                        title="Similarity score"
                      >
                        <span className="tool-call-knowledge-index-chip-name">score</span>
                        <span className="tool-call-knowledge-index-chip-count">
                          {result.score.toFixed(3)}
                        </span>
                      </span>
                    )}
                    <button
                      className="tool-call-copy-btn"
                      onClick={() =>
                        copyToClipboard(
                          result.source,
                          'result',
                          `knowledge-search-source-${toolCall.tool}-${idx}`,
                        )
                      }
                      title="Copy source path"
                    >
                      {isCopiedButton(
                        'result',
                        `knowledge-search-source-${toolCall.tool}-${idx}`,
                      ) ? (
                        <Check size={12} />
                      ) : (
                        <Copy size={12} />
                      )}
                    </button>
                  </div>
                  <pre className="tool-call-knowledge-result-content">{result.content}</pre>
                  {result.truncated && (
                    <div className="tool-call-knowledge-result-truncated">
                      truncated at {search.maxCharsPerResult} chars; retry with a higher
                      max_chars_per_result for the full chunk
                    </div>
                  )}
                </li>
              ))}
            </ol>
          ) : !isErrorState ? (
            <div className="tool-call-knowledge-empty">No results returned.</div>
          ) : null}
        </div>
      );
    }
    if (isKnowledgeSearchToolName(toolCall.tool)) {
      const fallbackMessage = effectiveOutput
        ? 'Tool output was not valid JSON, so it could not be formatted.'
        : toolCall.status === 'running'
          ? 'Waiting for tool output...'
          : 'No tool output was received.';
      return (
        <div className="tool-call-section">
          <div className="tool-call-section-header">
            <span className="tool-call-section-label">Result:</span>
            {effectiveOutput && (
              <button
                className="tool-call-copy-btn"
                onClick={() =>
                  copyToClipboard(
                    effectiveOutput,
                    'result',
                    `knowledge-search-fallback-${toolCall.tool}`,
                  )
                }
                title="Copy raw output"
              >
                {isCopiedButton('result', `knowledge-search-fallback-${toolCall.tool}`) ? (
                  <Check size={12} />
                ) : (
                  <Copy size={12} />
                )}
              </button>
            )}
          </div>
          <div className="tool-call-knowledge-empty">{fallbackMessage}</div>
        </div>
      );
    }
    if (isSchemaSearchToolName(toolCall.tool) && schemaSearchOutput) {
      const schemaResult = schemaSearchOutput;
      const queryText = schemaResult.query || (toolCall.input?.query as string) || '';
      return (
        <div className="tool-call-section tool-call-knowledge-section">
          <div className="tool-call-section-header">
            <span className="tool-call-section-label">
              <FolderSearch size={12} />
              <span>Schema search</span>
            </span>
            <div className="tool-call-terminal-header-actions">
              <button
                className="tool-call-copy-btn"
                onClick={() =>
                  copyToClipboard(effectiveOutput, 'result', `schema-search-${toolCall.tool}`)
                }
                title="Copy result"
              >
                {isCopiedButton('result', `schema-search-${toolCall.tool}`) ? (
                  <Check size={12} />
                ) : (
                  <Copy size={12} />
                )}
              </button>
            </div>
          </div>
          {queryText && (
            <div className="tool-call-web-query" title={queryText}>
              <FolderSearch size={12} aria-hidden="true" />
              <span>{queryText}</span>
              <button
                className="tool-call-copy-btn"
                onClick={() =>
                  copyToClipboard(queryText, 'query', `schema-search-query-${toolCall.tool}`)
                }
                title="Copy query"
              >
                {isCopiedButton('query', `schema-search-query-${toolCall.tool}`) ? (
                  <Check size={12} />
                ) : (
                  <Copy size={12} />
                )}
              </button>
            </div>
          )}
          <div className="tool-call-web-meta">{schemaResult.message}</div>
          <ol className="tool-call-knowledge-results">
            {schemaResult.results.map((result, idx) => (
              <li className="tool-call-knowledge-result" key={`${result.qualifiedName}:${idx}`}>
                <div className="tool-call-knowledge-result-head">
                  {result.schemaName && (
                    <span
                      className="tool-call-knowledge-result-index"
                      title={`Schema: ${result.schemaName}`}
                    >
                      {result.schemaName}
                    </span>
                  )}
                  <span className="tool-call-knowledge-result-source" title={result.qualifiedName}>
                    {result.qualifiedName}
                  </span>
                  {result.similarity != null && (
                    <span
                      className="tool-call-knowledge-index-chip tool-call-knowledge-index-chip-ok"
                      title="Similarity score"
                    >
                      <span className="tool-call-knowledge-index-chip-name">score</span>
                      <span className="tool-call-knowledge-index-chip-count">
                        {result.similarity.toFixed(3)}
                      </span>
                    </span>
                  )}
                </div>
                <div className="tool-call-web-meta">
                  {[
                    result.objectKind,
                    result.description,
                    result.estimatedRows ? `rows ${result.estimatedRows}` : '',
                  ]
                    .filter(Boolean)
                    .join(' · ')}
                </div>
                {result.columns.length > 0 && (
                  <div className="tool-call-userspace-json-group">
                    <div className="tool-call-userspace-json-group-title">Columns</div>
                    <ul className="tool-call-userspace-json-list">
                      {result.columns.map((column) => (
                        <li key={`${result.qualifiedName}:${column.name}`}>
                          <span>{column.name}</span>
                          <code>{[column.type, column.details].filter(Boolean).join(' | ')}</code>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
                {result.primaryKeys.length > 0 && (
                  <div className="tool-call-userspace-json-group">
                    <div className="tool-call-userspace-json-group-title">Primary key</div>
                    <div className="tool-call-userspace-json-path-list">
                      {result.primaryKeys.map((item) => (
                        <span key={`${result.qualifiedName}:pk:${item}`}>{item}</span>
                      ))}
                    </div>
                  </div>
                )}
                {result.foreignKeys.length > 0 && (
                  <div className="tool-call-userspace-json-group">
                    <div className="tool-call-userspace-json-group-title">Foreign keys</div>
                    <ul className="tool-call-userspace-json-list">
                      {result.foreignKeys.map((item) => (
                        <li key={`${result.qualifiedName}:fk:${item.label}`}>
                          <span>{item.label}</span>
                          <code>{item.value}</code>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
                {result.indexes.length > 0 && (
                  <div className="tool-call-userspace-json-group">
                    <div className="tool-call-userspace-json-group-title">Indexes</div>
                    <ul className="tool-call-userspace-json-list">
                      {result.indexes.map((item) => (
                        <li key={`${result.qualifiedName}:idx:${item.label}`}>
                          <span>{item.label}</span>
                          <code>{item.value}</code>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </li>
            ))}
          </ol>
        </div>
      );
    }
    if (isSchemaSearchToolName(toolCall.tool)) {
      const fallbackMessage = effectiveOutput
        ? 'Tool output was not valid JSON, so it could not be formatted.'
        : toolCall.status === 'running'
          ? 'Waiting for tool output...'
          : 'No tool output was received.';
      return (
        <div className="tool-call-section">
          <div className="tool-call-section-header">
            <span className="tool-call-section-label">Result:</span>
            {effectiveOutput && (
              <button
                className="tool-call-copy-btn"
                onClick={() =>
                  copyToClipboard(
                    effectiveOutput,
                    'result',
                    `schema-search-fallback-${toolCall.tool}`,
                  )
                }
                title="Copy raw output"
              >
                {isCopiedButton('result', `schema-search-fallback-${toolCall.tool}`) ? (
                  <Check size={12} />
                ) : (
                  <Copy size={12} />
                )}
              </button>
            )}
          </div>
          <div className="tool-call-knowledge-empty">{fallbackMessage}</div>
        </div>
      );
    }
    switch (toolCall.tool) {
      case 'upsert_userspace_file':
      case 'patch_userspace_file':
      case 'move_userspace_file':
      case 'delete_userspace_file': {
        if (!userspaceWriteBatch || !userspaceWriteResult) return null;
        const { entries, isBatch, summary, aggregateMessage } = userspaceWriteBatch;

        if (!isBatch) {
          return renderUserspaceWriteEntry(entries[0], 0, { showSummaryFallback: true });
        }

        return (
          <>
            <div className="tool-call-section">
              <div className="tool-call-section-header">
                <span className="tool-call-section-label">Batched result:</span>
                <button
                  className="tool-call-copy-btn"
                  onClick={() =>
                    copyToClipboard(
                      aggregateMessage || displayText || (toolCall.output ?? ''),
                      'result',
                      'userspace-write-batch-summary',
                    )
                  }
                  title="Copy summary"
                >
                  {isCopiedButton('result', 'userspace-write-batch-summary') ? (
                    <Check size={12} />
                  ) : (
                    <Copy size={12} />
                  )}
                </button>
              </div>
              <div className="tool-call-userspace-write-meta">
                {aggregateMessage ||
                  `Batched ${userspaceWriteBatch.toolName} across ${summary.total} file(s).`}
              </div>
            </div>
            <div className="tool-call-userspace-batched-list">
              {entries.map((entry, index) =>
                renderUserspaceWriteEntry(entry, index, {
                  showSummaryFallback: false,
                  batched: true,
                }),
              )}
            </div>
          </>
        );
      }

      case 'read_userspace_file': {
        if (!userspaceReadBatch) return null;
        const { entries, isBatch, summary, aggregateMessage } = userspaceReadBatch;

        const renderReadEntry = (
          entry: ParsedUserSpaceReadResult,
          idx: number,
          opts: { batched?: boolean } = {},
        ): ReactNode => {
          const batched = Boolean(opts.batched);
          const normalizedContent =
            entry.content != null ? normalizeUserspaceSnippetContent(entry.content) : null;
          const lineCount = normalizedContent ? normalizedContent.split('\n').length : 0;
          const entryDiff: UserSpaceSnapshotFileDiff | null =
            !entry.isRejected && normalizedContent != null
              ? {
                  workspace_id: '',
                  snapshot_id: '',
                  path: entry.path,
                  status: 'R',
                  before_content: '',
                  after_content: normalizedContent,
                  additions: lineCount,
                  deletions: 0,
                  is_binary: false,
                  is_deleted_in_current: false,
                  is_untracked_in_current: false,
                  starting_before_line: undefined,
                  starting_after_line: entry.startLine ?? undefined,
                }
              : null;
          const range =
            entry.startLine != null && entry.endLine != null
              ? entry.totalLines != null
                ? `Lines ${entry.startLine}-${entry.endLine} of ${entry.totalLines}`
                : `Lines ${entry.startLine}-${entry.endLine}`
              : null;
          const statusGlyph = entry.isRejected ? 'X' : 'R';
          const sectionClass = batched
            ? 'tool-call-section tool-call-userspace-batched-entry'
            : 'tool-call-section';
          const metaText = batched
            ? entry.isRejected
              ? entry.message || 'Rejected'
              : ''
            : entry.message || (entry.isRejected ? 'Rejected' : 'Read');
          return (
            <div className={sectionClass} key={`read:${entry.path}:${idx}`}>
              {!batched && (
                <div className="tool-call-section-header">
                  <span className="tool-call-section-label">Read:</span>
                  <button
                    className="tool-call-copy-btn"
                    onClick={() =>
                      copyToClipboard(
                        entry.content ?? entry.message ?? entry.path,
                        'result',
                        `userspace-read-${idx}`,
                      )
                    }
                    title="Copy result"
                  >
                    {isCopiedButton('result', `userspace-read-${idx}`) ? (
                      <Check size={12} />
                    ) : (
                      <Copy size={12} />
                    )}
                  </button>
                </div>
              )}
              <div className="tool-call-userspace-write-summary">
                <div className="tool-call-userspace-write-summary-row">
                  <FileTypeIcon path={entry.path} size={13} />
                  {batched && <span className="tool-call-userspace-batched-op">Read</span>}
                  {onOpenWorkspaceFile ? (
                    <button
                      className="tool-call-userspace-write-path tool-call-userspace-write-path-link"
                      title={entry.path}
                      onClick={() => onOpenWorkspaceFile(entry.path)}
                    >
                      {entry.path}
                    </button>
                  ) : (
                    <span className="tool-call-userspace-write-path" title={entry.path}>
                      {entry.path}
                    </span>
                  )}
                  {batched && range && (
                    <span className="tool-call-userspace-batched-counts">{range}</span>
                  )}
                  <span
                    className={`userspace-snapshot-diff-status userspace-snapshot-diff-status-${statusGlyph.toLowerCase()}`}
                  >
                    {statusGlyph}
                  </span>
                  {batched && (
                    <button
                      type="button"
                      className="tool-call-userspace-batched-action"
                      onClick={() =>
                        copyToClipboard(
                          entry.content ?? entry.message ?? entry.path,
                          'result',
                          `userspace-read-batch-${idx}`,
                        )
                      }
                      title="Copy snippet"
                    >
                      {isCopiedButton('result', `userspace-read-batch-${idx}`) ? (
                        <Check size={12} />
                      ) : (
                        <Copy size={12} />
                      )}
                    </button>
                  )}
                </div>
                {metaText && (
                  <div className="tool-call-userspace-write-meta">
                    {metaText}
                    {!batched && range ? ` | ${range}` : ''}
                  </div>
                )}
              </div>
              {entryDiff && (
                <div className="tool-call-userspace-diff-card">
                  <UserSpaceFileDiffView
                    diff={entryDiff}
                    beforeLabel="Read Snippet"
                    afterLabel="Read Snippet"
                    compact
                    highlightSingleColumnChanges={false}
                  />
                </div>
              )}
            </div>
          );
        };

        if (!isBatch) {
          if (!userspaceReadDiff || !userspaceReadResult) {
            return renderReadEntry(entries[0], 0);
          }
          return renderReadEntry(entries[0], 0);
        }

        return (
          <>
            <div className="tool-call-section">
              <div className="tool-call-section-header">
                <span className="tool-call-section-label">Batched read:</span>
                <button
                  className="tool-call-copy-btn"
                  onClick={() =>
                    copyToClipboard(
                      aggregateMessage || displayText || (toolCall.output ?? ''),
                      'result',
                      'userspace-read-batch-summary',
                    )
                  }
                  title="Copy summary"
                >
                  {isCopiedButton('result', 'userspace-read-batch-summary') ? (
                    <Check size={12} />
                  ) : (
                    <Copy size={12} />
                  )}
                </button>
              </div>
              <div className="tool-call-userspace-write-meta">
                {aggregateMessage || `Batched read across ${summary.total} file(s).`}
              </div>
            </div>
            <div className="tool-call-userspace-batched-list">
              {entries.map((entry, idx) => renderReadEntry(entry, idx, { batched: true }))}
            </div>
          </>
        );
      }

      case 'list_userspace_files': {
        if (!userspaceListResult) return null;
        const { entries, count, fileCount, totalSizeBytes, message, truncated } =
          userspaceListResult;
        const parsedFileEntries = entries.filter((entry) => entry.entryType === 'file');
        const visibleEntries = hydratedUserspaceListEntries ?? parsedFileEntries;
        const isHydrated = hydratedUserspaceListEntries != null;

        const formatSize = (bytes: number): string => {
          if (bytes <= 0) return '0 B';
          if (bytes < 1024) return `${bytes} B`;
          if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
          if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
          return `${(bytes / (1024 * 1024 * 1024)).toFixed(1)} GB`;
        };

        const formatUpdatedAt = (iso: string | null): string => {
          if (!iso) return '';
          const date = new Date(iso);
          if (Number.isNaN(date.getTime())) return '';
          return date.toLocaleString(undefined, {
            year: 'numeric',
            month: 'short',
            day: 'numeric',
            hour: '2-digit',
            minute: '2-digit',
          });
        };

        const summaryParts: string[] = [];
        if (fileCount > 0) summaryParts.push(`${fileCount} file${fileCount === 1 ? '' : 's'}`);
        if (fileCount > 0) summaryParts.push(formatSize(totalSizeBytes));
        const summaryText =
          summaryParts.length > 0 ? summaryParts.join(' \u00b7 ') : message || 'Empty workspace';

        const copyAllPaths = visibleEntries.map((e) => e.path).join('\n');

        return (
          <div className="tool-call-section">
            <div className="tool-call-section-header">
              <span className="tool-call-section-label">Workspace files:</span>
              <button
                className="tool-call-copy-btn"
                onClick={() =>
                  copyToClipboard(
                    copyAllPaths || (toolCall.output ?? ''),
                    'result',
                    'userspace-list-paths',
                  )
                }
                title="Copy all paths"
              >
                {isCopiedButton('result', 'userspace-list-paths') ? (
                  <Check size={12} />
                ) : (
                  <Copy size={12} />
                )}
              </button>
            </div>
            <div className="tool-call-userspace-list-summary">{summaryText}</div>
            {isHydratingUserspaceList && (
              <div className="tool-call-userspace-list-truncated">Loading full file list...</div>
            )}
            {hydratedUserspaceListError && (
              <div className="tool-call-userspace-list-truncated">{hydratedUserspaceListError}</div>
            )}
            {visibleEntries.length === 0 ? (
              <div className="tool-call-userspace-list-empty">
                {truncated
                  ? 'Tool output was truncated before any file entries could be parsed.'
                  : 'No files in this workspace.'}
              </div>
            ) : (
              <ul className="tool-call-userspace-list">
                {visibleEntries.map((entry) => {
                  const updated = formatUpdatedAt(entry.updatedAt);
                  return (
                    <li
                      key={`file:${entry.path}`}
                      className="tool-call-userspace-list-item tool-call-userspace-list-item-file"
                    >
                      <span className="tool-call-userspace-list-icon" aria-hidden="true">
                        <FileTypeIcon path={entry.path} size={14} />
                      </span>
                      {onOpenWorkspaceFile ? (
                        <button
                          type="button"
                          className="tool-call-userspace-write-path tool-call-userspace-write-path-link"
                          title={entry.path}
                          onClick={() => onOpenWorkspaceFile(entry.path)}
                        >
                          {entry.path}
                        </button>
                      ) : (
                        <span className="tool-call-userspace-write-path" title={entry.path}>
                          {entry.path}
                        </span>
                      )}
                      <span
                        className="tool-call-userspace-list-size"
                        title={`${entry.sizeBytes} bytes`}
                      >
                        {formatSize(entry.sizeBytes)}
                      </span>
                      {updated && (
                        <span
                          className="tool-call-userspace-list-updated"
                          title={entry.updatedAt ?? ''}
                        >
                          {updated}
                        </span>
                      )}
                    </li>
                  );
                })}
              </ul>
            )}
            {(truncated || count > entries.length) && !isHydrated && !isHydratingUserspaceList && (
              <div className="tool-call-userspace-list-truncated">
                Tool output was truncated. Some entries are omitted.
              </div>
            )}
          </div>
        );
      }

      case 'assay_userspace_code':
      case 'validate_userspace_code':
      case 'discover_userspace_primitives': {
        const title = getUserspaceStructuredJsonTitle(toolCall.tool);
        if (!userspaceStructuredJsonResult) {
          const fallbackMessage = effectiveOutput
            ? 'Tool output was not valid JSON, so it could not be formatted.'
            : toolCall.status === 'running'
              ? 'Waiting for tool output...'
              : 'No tool output was received.';
          return (
            <div className="tool-call-section tool-call-userspace-json-section">
              <div className="tool-call-section-header">
                <span className="tool-call-section-label">{title}:</span>
                {effectiveOutput && (
                  <button
                    className="tool-call-copy-btn"
                    onClick={() =>
                      copyToClipboard(
                        effectiveOutput,
                        'result',
                        `userspace-json-fallback-${toolCall.tool}`,
                      )
                    }
                    title="Copy raw output"
                  >
                    {isCopiedButton('result', `userspace-json-fallback-${toolCall.tool}`) ? (
                      <Check size={12} />
                    ) : (
                      <Copy size={12} />
                    )}
                  </button>
                )}
              </div>
              <div className="tool-call-userspace-json-message">{fallbackMessage}</div>
            </div>
          );
        }
        const payload = userspaceStructuredJsonResult.payload;
        const validationPayload = asJsonRecord(payload.validation);
        const diagnosticsPayload = asJsonRecord(payload.diagnostics);
        const capabilities = asJsonRecord(payload.capabilities);
        const endpoints = asJsonRecord(capabilities?.endpoints);
        const objectBuckets = Array.isArray(capabilities?.object_buckets)
          ? capabilities.object_buckets.filter(
              (item): item is string => typeof item === 'string' && item.trim().length > 0,
            )
          : [];
        const capabilityFlags = capabilities
          ? Object.entries(capabilities)
              .filter(([key, value]) => key.startsWith('can_') && typeof value === 'boolean')
              .map(([key, value]) => ({
                label: key.replace(/^can_/, '').split('_').join(' '),
                enabled: value === true,
              }))
          : [];
        const workspacePayload = asJsonRecord(payload.workspace);
        const assaySummary = asJsonRecord(workspacePayload?.summary);
        const assayStructure = asJsonRecord(workspacePayload?.structure);
        const inspectedFiles = Array.isArray(workspacePayload?.inspected_files)
          ? workspacePayload.inspected_files
              .map(asJsonRecord)
              .filter((item): item is Record<string, unknown> => Boolean(item))
          : [];
        const validationStatusOk = validationPayload?.ok === true;
        const validationStatusText = validationStatusOk
          ? 'Validation passed.'
          : 'Validation failed.';
        const validationMessageDetail = userspaceStructuredJsonResult.message.startsWith(
          validationStatusText,
        )
          ? userspaceStructuredJsonResult.message.slice(validationStatusText.length).trim()
          : userspaceStructuredJsonResult.message;
        const validationRuntimeProbe = asJsonRecord(validationPayload?.runtime_probe);
        const validatedFiles = Array.isArray(validationPayload?.validated_files)
          ? validationPayload.validated_files.filter(
              (item): item is string => typeof item === 'string' && item.trim().length > 0,
            )
          : [];
        const validationDiagnosticGroups =
          toolCall.tool === 'validate_userspace_code' && diagnosticsPayload
            ? Object.entries(VALIDATION_DIAGNOSTIC_LABELS)
                .map(([key, label]) => ({
                  key,
                  label,
                  items: Array.isArray(diagnosticsPayload[key])
                    ? diagnosticsPayload[key].filter(
                        (item): item is string =>
                          typeof item === 'string' && item.trim().length > 0,
                      )
                    : [],
                }))
                .filter((group) => group.items.length > 0)
            : [];
        const visibleValidatedFiles = validatedFiles.slice(0, VALIDATION_VISIBLE_ITEM_LIMIT);
        const hiddenValidatedFileCount = Math.max(
          0,
          validatedFiles.length - visibleValidatedFiles.length,
        );
        const visibleRuntimeProbeRows = validationRuntimeProbe
          ? [
              {
                label: 'Attempted',
                value:
                  typeof validationRuntimeProbe.attempted === 'boolean'
                    ? validationRuntimeProbe.attempted
                      ? 'Yes'
                      : 'No'
                    : null,
              },
              {
                label: 'Devserver',
                value:
                  typeof validationRuntimeProbe.devserver_running === 'boolean'
                    ? validationRuntimeProbe.devserver_running
                      ? 'Running'
                      : 'Not running'
                    : null,
              },
              {
                label: 'Preview status',
                value:
                  typeof validationRuntimeProbe.preview_status_code === 'number'
                    ? String(validationRuntimeProbe.preview_status_code)
                    : null,
              },
              {
                label: 'Directory listing',
                value:
                  typeof validationRuntimeProbe.directory_listing_detected === 'boolean'
                    ? validationRuntimeProbe.directory_listing_detected
                      ? 'Detected'
                      : 'Not detected'
                    : null,
              },
              {
                label: 'Blank screen',
                value:
                  typeof validationRuntimeProbe.blank_screen_detected === 'boolean'
                    ? validationRuntimeProbe.blank_screen_detected
                      ? 'Detected'
                      : 'Not detected'
                    : null,
              },
              {
                label: 'Error page',
                value:
                  typeof validationRuntimeProbe.error_page_detected === 'boolean'
                    ? validationRuntimeProbe.error_page_detected
                      ? 'Detected'
                      : 'Not detected'
                    : null,
              },
              {
                label: 'Console errors',
                value:
                  typeof validationRuntimeProbe.console_error_count === 'number'
                    ? String(validationRuntimeProbe.console_error_count)
                    : null,
              },
            ].filter(
              (row): row is { label: string; value: string } => typeof row.value === 'string',
            )
          : [];
        const visibleDiagnosticGroups = validationDiagnosticGroups.map((group) => ({
          ...group,
          visibleItems: group.items.slice(0, VALIDATION_VISIBLE_ITEM_LIMIT),
          hiddenCount: Math.max(0, group.items.length - VALIDATION_VISIBLE_ITEM_LIMIT),
        }));
        const actionRequired =
          typeof payload.action_required === 'string' && payload.action_required.trim().length > 0
            ? payload.action_required.trim()
            : null;
        return (
          <div className="tool-call-section tool-call-userspace-json-section">
            <div className="tool-call-section-header">
              <span className="tool-call-section-label">
                {userspaceStructuredJsonResult.title}:
              </span>
              <button
                className="tool-call-copy-btn"
                onClick={() =>
                  copyToClipboard(
                    userspaceStructuredJsonResult.formattedJson,
                    'result',
                    `userspace-json-${toolCall.tool}`,
                  )
                }
                title="Copy JSON"
              >
                {isCopiedButton('result', `userspace-json-${toolCall.tool}`) ? (
                  <Check size={12} />
                ) : (
                  <Copy size={12} />
                )}
              </button>
            </div>
            {toolCall.tool !== 'validate_userspace_code' &&
              userspaceStructuredJsonResult.message && (
                <div className="tool-call-userspace-json-message">
                  {userspaceStructuredJsonResult.message}
                </div>
              )}
            {userspaceStructuredJsonResult.summaryRows.length > 0 && (
              <dl className="tool-call-userspace-json-summary">
                {userspaceStructuredJsonResult.summaryRows.map((row) => (
                  <div
                    className="tool-call-userspace-json-summary-item"
                    key={`${row.label}:${row.value}`}
                  >
                    <dt>{row.label}</dt>
                    <dd>{row.value}</dd>
                  </div>
                ))}
              </dl>
            )}
            {toolCall.tool === 'validate_userspace_code' && (
              <>
                <div className="tool-call-userspace-json-message">
                  <strong
                    className={
                      validationStatusOk
                        ? 'tool-call-userspace-json-status-pass'
                        : 'tool-call-userspace-json-status-fail'
                    }
                  >
                    {validationStatusText}
                  </strong>
                </div>
                {validationMessageDetail && (
                  <div className="tool-call-userspace-json-message">{validationMessageDetail}</div>
                )}
                {visibleDiagnosticGroups.map((group) => (
                  <div className="tool-call-userspace-json-group" key={group.key}>
                    <div className="tool-call-userspace-json-group-title">{group.label}</div>
                    <ul className="tool-call-userspace-json-list">
                      {group.visibleItems.map((item, index) => (
                        <li key={`${group.key}:${index}`}>
                          <span title={item}>{item}</span>
                        </li>
                      ))}
                    </ul>
                    {group.hiddenCount > 0 && (
                      <div className="tool-call-userspace-json-message">
                        {group.hiddenCount} more omitted.
                      </div>
                    )}
                  </div>
                ))}
                {validatedFiles.length > 0 && (
                  <div className="tool-call-userspace-json-group">
                    <div className="tool-call-userspace-json-group-title">Validated files</div>
                    <ul className="tool-call-userspace-json-list">
                      {visibleValidatedFiles.map((path) => (
                        <li key={path}>
                          <FileTypeIcon path={path} size={12} />
                          {onOpenWorkspaceFile ? (
                            <button
                              type="button"
                              className="tool-call-userspace-json-path-button"
                              title={path}
                              onClick={() => onOpenWorkspaceFile(path)}
                            >
                              {path}
                            </button>
                          ) : (
                            <span title={path}>{path}</span>
                          )}
                        </li>
                      ))}
                    </ul>
                    {hiddenValidatedFileCount > 0 && (
                      <div className="tool-call-userspace-json-message">
                        {hiddenValidatedFileCount} more omitted.
                      </div>
                    )}
                  </div>
                )}
                {visibleRuntimeProbeRows.length > 0 && (
                  <div className="tool-call-userspace-json-group">
                    <div className="tool-call-userspace-json-group-title">Runtime probe</div>
                    <ul className="tool-call-userspace-json-list">
                      {visibleRuntimeProbeRows.map((row) => (
                        <li key={row.label}>
                          <span>{row.label}</span>
                          <code>{row.value}</code>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
                {actionRequired && (
                  <div className="tool-call-userspace-json-group">
                    <div className="tool-call-userspace-json-group-title">Action required</div>
                    <div className="tool-call-userspace-json-message">{actionRequired}</div>
                  </div>
                )}
              </>
            )}
            {toolCall.tool === 'discover_userspace_primitives' && (
              <>
                {capabilityFlags.length > 0 && (
                  <div className="tool-call-userspace-json-group">
                    <div className="tool-call-userspace-json-group-title">Capabilities</div>
                    <div className="tool-call-userspace-json-chip-list">
                      {capabilityFlags.map((capability) => (
                        <span
                          className={`tool-call-userspace-json-chip ${capability.enabled ? 'tool-call-userspace-json-chip-on' : 'tool-call-userspace-json-chip-off'}`}
                          key={capability.label}
                        >
                          {capability.label}
                        </span>
                      ))}
                    </div>
                  </div>
                )}
                {objectBuckets.length > 0 && (
                  <div className="tool-call-userspace-json-group">
                    <div className="tool-call-userspace-json-group-title">Object buckets</div>
                    <div className="tool-call-userspace-json-path-list">
                      {objectBuckets.map((bucket) => (
                        <span key={bucket}>{bucket}</span>
                      ))}
                    </div>
                  </div>
                )}
                {endpoints && Object.keys(endpoints).length > 0 && (
                  <div className="tool-call-userspace-json-group">
                    <div className="tool-call-userspace-json-group-title">Endpoints</div>
                    <ul className="tool-call-userspace-json-list">
                      {Object.entries(endpoints).map(([name, path]) => (
                        <li key={name}>
                          <span>{name.split('_').join(' ')}</span>
                          <code>{typeof path === 'string' ? path : String(path)}</code>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </>
            )}
            {toolCall.tool === 'assay_userspace_code' && (
              <>
                {(assaySummary || assayStructure) && (
                  <div className="tool-call-userspace-json-group">
                    <div className="tool-call-userspace-json-group-title">Workspace structure</div>
                    <ul className="tool-call-userspace-json-list">
                      {assayStructure &&
                        Object.entries(assayStructure).map(([name, value]) => (
                          <li key={name}>
                            <span>{name.split('_').join(' ')}</span>
                            <code>{formatStructuredSummaryValue(value) || String(value)}</code>
                          </li>
                        ))}
                    </ul>
                  </div>
                )}
                {inspectedFiles.length > 0 && (
                  <div className="tool-call-userspace-json-group">
                    <div className="tool-call-userspace-json-group-title">Inspected files</div>
                    <ul className="tool-call-userspace-json-list">
                      {inspectedFiles.map((file, idx) => {
                        const path = typeof file.path === 'string' ? file.path : `file-${idx + 1}`;
                        const chars =
                          typeof file.content_chars === 'number'
                            ? `${file.content_chars} chars`
                            : '';
                        const lines =
                          typeof file.line_count === 'number' ? `${file.line_count} lines` : '';
                        return (
                          <li key={`${path}:${idx}`}>
                            <FileTypeIcon path={path} size={12} />
                            {onOpenWorkspaceFile ? (
                              <button
                                type="button"
                                className="tool-call-userspace-json-path-button"
                                title={path}
                                onClick={() => onOpenWorkspaceFile(path)}
                              >
                                {path}
                              </button>
                            ) : (
                              <span>{path}</span>
                            )}
                            <code>{[lines, chars].filter(Boolean).join(' | ') || 'inspected'}</code>
                          </li>
                        );
                      })}
                    </ul>
                  </div>
                )}
              </>
            )}
          </div>
        );
      }

      case 'web_search': {
        if (!webSearchOutput) {
          return (
            <div className="tool-call-section">
              <div className="tool-call-section-header">
                <span className="tool-call-section-label">Result:</span>
                <button
                  className="tool-call-copy-btn"
                  onClick={() =>
                    copyToClipboard(displayText || effectiveOutput, 'result', 'web-search-fallback')
                  }
                  title="Copy result"
                >
                  {isCopiedButton('result', 'web-search-fallback') ? (
                    <Check size={12} />
                  ) : (
                    <Copy size={12} />
                  )}
                </button>
              </div>
              <pre className="tool-call-code">{displayText}</pre>
            </div>
          );
        }

        const search = webSearchOutput;
        const isErrorState = !search.ok || search.blocked || Boolean(search.error);
        const metaParts: string[] = [];
        if (search.provider) metaParts.push(search.provider);
        metaParts.push(`${search.resultCount} result${search.resultCount === 1 ? '' : 's'}`);
        if (typeof search.durationMs === 'number') {
          metaParts.push(`${search.durationMs} ms`);
        }
        const queryText = search.query || (toolCall.input?.query as string) || '';

        return (
          <div className="tool-call-section tool-call-web-section">
            <div className="tool-call-section-header">
              <span className="tool-call-section-label">
                <Search size={12} />
                <span>Web search</span>
              </span>
              <div className="tool-call-terminal-header-actions"></div>
            </div>
            {queryText && (
              <div className="tool-call-web-query" title={queryText}>
                <Search size={12} aria-hidden="true" />
                <span>{queryText}</span>
                <button
                  className="tool-call-copy-btn"
                  onClick={() => copyToClipboard(queryText, 'query', 'web-search-query')}
                  title="Copy query"
                >
                  {isCopiedButton('query', 'web-search-query') ? (
                    <Check size={12} />
                  ) : (
                    <Copy size={12} />
                  )}
                </button>
              </div>
            )}
            <div className="tool-call-web-meta">{metaParts.join(' \u00b7 ')}</div>
            {isErrorState && (
              <div className="tool-call-web-error">
                <AlertCircle size={12} />
                <span>
                  {search.error || (search.blocked ? 'Search was blocked.' : 'Search failed.')}
                </span>
              </div>
            )}
            {search.answer && (
              <div className="tool-call-web-answer">
                <div className="tool-call-web-answer-label">Answer</div>
                <div className="tool-call-web-answer-body">{search.answer}</div>
              </div>
            )}
            {search.results.length > 0 ? (
              <ol className="tool-call-web-results">
                {search.results.map((result, idx) => {
                  const resultHref = safeHttpHref(result.url);
                  return (
                    <li className="tool-call-web-result" key={`${result.url}-${idx}`}>
                      <div className="tool-call-web-result-head">
                        {result.favicon ? (
                          <img
                            src={result.favicon}
                            alt=""
                            className="tool-call-web-result-favicon"
                            loading="lazy"
                            onError={(e) => {
                              (e.target as HTMLImageElement).style.display = 'none';
                            }}
                          />
                        ) : (
                          <Globe
                            size={12}
                            className="tool-call-web-result-favicon-fallback"
                            aria-hidden="true"
                          />
                        )}
                        <a
                          className="tool-call-web-result-title"
                          href={resultHref}
                          target="_blank"
                          rel="noopener noreferrer"
                          title={result.url}
                        >
                          {result.title}
                        </a>
                        <button
                          className="tool-call-copy-btn"
                          onClick={() =>
                            copyToClipboard(result.url, 'result', `web-search-result-url-${idx}`)
                          }
                          title="Copy result URL"
                        >
                          {isCopiedButton('result', `web-search-result-url-${idx}`) ? (
                            <Check size={12} />
                          ) : (
                            <Copy size={12} />
                          )}
                        </button>
                      </div>
                      <a
                        className="tool-call-web-result-url"
                        href={resultHref}
                        target="_blank"
                        rel="noopener noreferrer"
                        title={result.url}
                      >
                        {result.url}
                      </a>
                      {result.snippet && (
                        <p className="tool-call-web-result-snippet">{result.snippet}</p>
                      )}
                      {result.engine && (
                        <div className="tool-call-web-result-engine">{result.engine}</div>
                      )}
                    </li>
                  );
                })}
              </ol>
            ) : !isErrorState ? (
              <div className="tool-call-web-empty">No results returned.</div>
            ) : null}
          </div>
        );
      }

      case 'web_browse': {
        if (!webBrowseOutput) {
          return (
            <div className="tool-call-section">
              <div className="tool-call-section-header">
                <span className="tool-call-section-label">Result:</span>
                <button
                  className="tool-call-copy-btn"
                  onClick={() =>
                    copyToClipboard(displayText || effectiveOutput, 'result', 'web-browse-fallback')
                  }
                  title="Copy result"
                >
                  {isCopiedButton('result', 'web-browse-fallback') ? (
                    <Check size={12} />
                  ) : (
                    <Copy size={12} />
                  )}
                </button>
              </div>
              <pre className="tool-call-code">{displayText}</pre>
            </div>
          );
        }

        const browse = webBrowseOutput;
        const isErrorState = !browse.ok || Boolean(browse.error);
        const finalUrl = browse.url || browse.requestedUrl;
        const requestedUrl = browse.requestedUrl || (toolCall.input?.url as string) || '';
        const finalHref = safeHttpHref(finalUrl);
        const requestedHref = safeHttpHref(requestedUrl);
        const showResolvedUrl = Boolean(finalUrl && finalUrl !== requestedUrl);
        const metaParts: string[] = [];
        if (browse.statusCode != null) metaParts.push(`HTTP ${browse.statusCode}`);
        if (browse.textLength > 0) metaParts.push(`${browse.textLength.toLocaleString()} chars`);
        if (browse.truncated) metaParts.push('truncated');
        if (typeof browse.durationMs === 'number') metaParts.push(`${browse.durationMs} ms`);

        return (
          <div className="tool-call-section tool-call-web-section">
            <div className="tool-call-section-header">
              <span className="tool-call-section-label">
                <Globe size={12} />
                <span>Web page</span>
              </span>
              <div className="tool-call-terminal-header-actions">
                {finalHref && (
                  <a
                    className="tool-call-copy-btn tool-call-web-open-btn"
                    href={finalHref}
                    target="_blank"
                    rel="noopener noreferrer"
                    title="Open in new tab"
                  >
                    <Link size={12} />
                  </a>
                )}
                {browse.text && (
                  <button
                    className="tool-call-copy-btn"
                    onClick={() => copyToClipboard(browse.text, 'result', 'web-browse-page-text')}
                    title="Copy page text"
                  >
                    {isCopiedButton('result', 'web-browse-page-text') ? (
                      <Check size={12} />
                    ) : (
                      <Copy size={12} />
                    )}
                  </button>
                )}
              </div>
            </div>
            {requestedUrl && (
              <div className="tool-call-web-query" title={requestedUrl}>
                {requestedHref ? (
                  <a
                    className="tool-call-web-query-link"
                    href={requestedHref}
                    target="_blank"
                    rel="noopener noreferrer"
                    title={requestedUrl}
                  >
                    <Globe size={12} aria-hidden="true" />
                    <span>{requestedUrl}</span>
                  </a>
                ) : (
                  <span className="tool-call-web-query-link" title={requestedUrl}>
                    <Globe size={12} aria-hidden="true" />
                    <span>{requestedUrl}</span>
                  </span>
                )}
                <button
                  className="tool-call-copy-btn"
                  onClick={() => copyToClipboard(requestedUrl, 'query', 'web-browse-requested-url')}
                  title="Copy URL"
                >
                  {isCopiedButton('query', 'web-browse-requested-url') ? (
                    <Check size={12} />
                  ) : (
                    <Copy size={12} />
                  )}
                </button>
              </div>
            )}
            <div className="tool-call-web-page-head">
              {browse.title && (
                <div className="tool-call-web-page-title" title={browse.title}>
                  {browse.title}
                </div>
              )}
              {showResolvedUrl && finalHref && (
                <a
                  className="tool-call-web-page-url"
                  href={finalHref}
                  target="_blank"
                  rel="noopener noreferrer"
                  title={finalUrl}
                >
                  {finalUrl}
                </a>
              )}
              {metaParts.length > 0 && (
                <div className="tool-call-web-meta">{metaParts.join(' \u00b7 ')}</div>
              )}
            </div>
            {isErrorState && (
              <div className="tool-call-web-error">
                <AlertCircle size={12} />
                <span>{browse.error || 'Browse failed.'}</span>
              </div>
            )}
            {browse.text && (
              <div className="tool-call-web-page-text-wrap">
                <pre className="tool-call-web-page-text">{browse.text}</pre>
              </div>
            )}
            {browse.links.length > 0 && (
              <details className="tool-call-web-links">
                <summary>
                  {browse.links.length} link{browse.links.length === 1 ? '' : 's'}
                </summary>
                <ul className="tool-call-web-links-list">
                  {browse.links.map((link, idx) => {
                    const linkHref = safeHttpHref(link.url);
                    return (
                      <li
                        key={`${link.url}-${idx}`}
                        className="tool-call-web-link-item tool-call-web-link-row"
                      >
                        {linkHref ? (
                          <a
                            href={linkHref}
                            target="_blank"
                            rel="noopener noreferrer"
                            title={link.url}
                          >
                            {link.text || link.url}
                          </a>
                        ) : (
                          <span title={link.url}>{link.text || link.url}</span>
                        )}
                        <button
                          className="tool-call-copy-btn"
                          onClick={() =>
                            copyToClipboard(link.url, 'result', `web-browse-link-${idx}`)
                          }
                          title="Copy link URL"
                        >
                          {isCopiedButton('result', `web-browse-link-${idx}`) ? (
                            <Check size={12} />
                          ) : (
                            <Copy size={12} />
                          )}
                        </button>
                      </li>
                    );
                  })}
                </ul>
              </details>
            )}
            {browse.consoleErrors.length > 0 && (
              <details className="tool-call-web-console-errors">
                <summary>
                  {browse.consoleErrors.length} console error
                  {browse.consoleErrors.length === 1 ? '' : 's'}
                </summary>
                <ul>
                  {browse.consoleErrors.map((err, idx) => (
                    <li key={idx}>{err}</li>
                  ))}
                </ul>
              </details>
            )}
          </div>
        );
      }

      case WEB_READ_PDF_TOOL_ID: {
        if (!webReadPdfOutput) {
          return (
            <div className="tool-call-section">
              <div className="tool-call-section-header">
                <span className="tool-call-section-label">Result:</span>
                <button
                  className="tool-call-copy-btn"
                  onClick={() =>
                    copyToClipboard(
                      visibleDisplayText || maskHiddenToolNames(effectiveOutput),
                      'result',
                      'web-read-pdf-fallback',
                    )
                  }
                  title="Copy result"
                >
                  {isCopiedButton('result', 'web-read-pdf-fallback') ? (
                    <Check size={12} />
                  ) : (
                    <Copy size={12} />
                  )}
                </button>
              </div>
              <pre className="tool-call-code">{visibleDisplayText}</pre>
            </div>
          );
        }

        const pdf = webReadPdfOutput;
        const isErrorState = !pdf.ok || Boolean(pdf.error);
        const finalUrl = pdf.url || pdf.requestedUrl;
        const requestedUrl = pdf.requestedUrl || (toolCall.input?.url as string) || finalUrl;
        const finalHref = safeHttpHref(finalUrl);
        const requestedHref = safeHttpHref(requestedUrl);
        const showResolvedUrl = Boolean(finalUrl && finalUrl !== requestedUrl);
        const metaParts: string[] = [];
        if (pdf.textLength > 0) {
          if (pdf.textStartChar != null && pdf.textEndChar != null) {
            metaParts.push(
              `chars ${pdf.textStartChar.toLocaleString()}\u2013${pdf.textEndChar.toLocaleString()} of ${pdf.textLength.toLocaleString()}`,
            );
          } else {
            metaParts.push(`${pdf.textLength.toLocaleString()} chars`);
          }
        }
        if (pdf.truncated) metaParts.push('truncated');
        if (pdf.matches.length > 0) {
          metaParts.push(`${pdf.matches.length} match${pdf.matches.length === 1 ? '' : 'es'}`);
        }
        if (typeof pdf.durationMs === 'number') metaParts.push(`${pdf.durationMs} ms`);

        return (
          <div className="tool-call-section tool-call-web-section">
            <div className="tool-call-section-header">
              <span className="tool-call-section-label">
                <FileText size={12} />
                <span>Web page</span>
              </span>
              <div className="tool-call-terminal-header-actions">
                {finalHref && (
                  <a
                    className="tool-call-copy-btn tool-call-web-open-btn"
                    href={finalHref}
                    target="_blank"
                    rel="noopener noreferrer"
                    title="Open in new tab"
                  >
                    <Link size={12} />
                  </a>
                )}
                {pdf.text && (
                  <button
                    className="tool-call-copy-btn"
                    onClick={() => copyToClipboard(pdf.text, 'result', 'web-read-pdf-text')}
                    title="Copy page text"
                  >
                    {isCopiedButton('result', 'web-read-pdf-text') ? (
                      <Check size={12} />
                    ) : (
                      <Copy size={12} />
                    )}
                  </button>
                )}
              </div>
            </div>
            {requestedUrl && (
              <div className="tool-call-web-query" title={requestedUrl}>
                {requestedHref ? (
                  <a
                    className="tool-call-web-query-link"
                    href={requestedHref}
                    target="_blank"
                    rel="noopener noreferrer"
                    title={requestedUrl}
                  >
                    <FileText size={12} aria-hidden="true" />
                    <span>{requestedUrl}</span>
                  </a>
                ) : (
                  <span className="tool-call-web-query-link" title={requestedUrl}>
                    <FileText size={12} aria-hidden="true" />
                    <span>{requestedUrl}</span>
                  </span>
                )}
                <button
                  className="tool-call-copy-btn"
                  onClick={() =>
                    copyToClipboard(requestedUrl, 'query', 'web-read-pdf-requested-url')
                  }
                  title="Copy URL"
                >
                  {isCopiedButton('query', 'web-read-pdf-requested-url') ? (
                    <Check size={12} />
                  ) : (
                    <Copy size={12} />
                  )}
                </button>
              </div>
            )}
            {pdf.query && (
              <div className="tool-call-web-page-head">
                <div className="tool-call-web-page-title" title={pdf.query}>
                  <Search size={12} aria-hidden="true" />
                  <span>{pdf.query}</span>
                </div>
              </div>
            )}
            {showResolvedUrl && finalHref && (
              <div className="tool-call-web-page-head">
                <a
                  className="tool-call-web-page-url"
                  href={finalHref}
                  target="_blank"
                  rel="noopener noreferrer"
                  title={finalUrl}
                >
                  {finalUrl}
                </a>
              </div>
            )}
            {metaParts.length > 0 && (
              <div className="tool-call-web-meta">{metaParts.join(' \u00b7 ')}</div>
            )}
            {isErrorState && (
              <div className="tool-call-web-error">
                <AlertCircle size={12} />
                <span>{pdf.error || 'Read failed.'}</span>
              </div>
            )}
            {pdf.matches.length > 0 && (
              <details className="tool-call-web-links" open>
                <summary>
                  {pdf.matches.length} match{pdf.matches.length === 1 ? '' : 'es'}
                </summary>
                <ul className="tool-call-web-links-list">
                  {pdf.matches.map((match, idx) => (
                    <li
                      key={`${match.matchStart ?? idx}-${idx}`}
                      className="tool-call-web-link-item"
                    >
                      {match.matchStart != null && (
                        <div className="tool-call-web-meta">
                          char {match.matchStart.toLocaleString()}
                          {match.matchEnd != null ? `\u2013${match.matchEnd.toLocaleString()}` : ''}
                        </div>
                      )}
                      {match.text && <pre className="tool-call-web-page-text">{match.text}</pre>}
                    </li>
                  ))}
                </ul>
              </details>
            )}
            {pdf.matches.length === 0 && pdf.text && (
              <div className="tool-call-web-page-text-wrap">
                <pre className="tool-call-web-page-text">{pdf.text}</pre>
              </div>
            )}
          </div>
        );
      }

      default: {
        return (
          <div className="tool-call-section">
            <div className="tool-call-section-header">
              <span className="tool-call-section-label">Result:</span>
              <div className="tool-call-terminal-header-actions">
                {tableData && (
                  <button
                    className="tool-call-copy-btn"
                    onClick={handleDownloadResultTableCsv}
                    title="Download CSV"
                    aria-label="Download CSV"
                  >
                    <Download size={12} />
                  </button>
                )}
                <button
                  className="tool-call-copy-btn"
                  onClick={() =>
                    copyToClipboard(
                      visibleDisplayText || maskHiddenToolNames(effectiveOutput),
                      'result',
                      'tool-default-result',
                    )
                  }
                  title="Copy result"
                >
                  {isCopiedButton('result', 'tool-default-result') ? (
                    <Check size={12} />
                  ) : (
                    <Copy size={12} />
                  )}
                </button>
              </div>
            </div>
            {tableData ? (
              <DataTable data={tableData} />
            ) : (
              <pre className="tool-call-code">{visibleDisplayText}</pre>
            )}
          </div>
        );
      }
    }
  };

  return (
    <>
      <div
        className={`tool-call tool-call-${toolCall.status}${isFailed ? ' tool-call-failed' : ''}`}
      >
        <div className="tool-call-header-row">
          <button
            className="tool-call-header"
            onClick={() =>
              setManuallyExpanded((current) => (inChatSearchForcesExpanded ? false : !current))
            }
          >
            <span className="tool-call-icon">{statusIcon || toolIcon}</span>
            {isTerminalCommand ? (
              <span className="tool-call-name tool-call-name-terminal">
                {inputDisplay || toolCall.tool}
              </span>
            ) : (
              <span className="tool-call-name">{solidWorksResult?.title ?? visualToolName}</span>
            )}
            {(isTerminalCommand || isSolidWorksTool) && toolCallPillName && (
              <span
                className={`tool-call-tool-pill${isSolidWorksTool ? ' tool-call-tool-pill-wide' : ''}`}
                title={toolCallPillName}
              >
                <span className="tool-call-tool-pill-label">{toolCallPillName}</span>
              </span>
            )}
            {toolCall.status === 'running' && toolCall.generating_lines ? (
              <span className="tool-call-progress">{toolCall.generating_lines} lines</span>
            ) : null}
            <span className="tool-call-toggle" aria-hidden="true">
              {expanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
            </span>
          </button>
          {allowRerun && isFailed && canRetryVisualization && !isRetrying && (
            <button
              type="button"
              className="tool-call-retry-btn"
              onClick={handleRetry}
              title="Retry creating visualization from source data"
            >
              <RefreshCw size={12} />
              <span>Retry</span>
            </button>
          )}
          {isRetrying && (
            <span
              className="tool-call-retrying"
              title="Retry checks existing source data first, then may rerun the source query and use AI to repair malformed visualization data."
            >
              <MiniLoadingSpinner variant="icon" size={12} />
              <span>{retryProgressText || 'Retrying...'}</span>
            </span>
          )}
        </div>
        {expanded && (
          <div className="tool-call-details">
            {retryError && (
              <div className="tool-call-section tool-call-error">
                <div className="tool-call-section-header">
                  <span className="tool-call-section-label">Retry Error:</span>
                </div>
                <pre className="tool-call-code tool-call-error-text">{retryError}</pre>
              </div>
            )}
            {inputDisplay &&
              !isSolidWorksTool &&
              !shouldRenderScreenshotOnly &&
              !userspaceWriteResult &&
              !userspaceReadResult &&
              !isUserspaceStructuredJsonTool &&
              toolCall.tool !== 'list_userspace_files' &&
              !isTerminalCommand &&
              toolCall.tool !== 'web_search' &&
              toolCall.tool !== 'web_browse' &&
              toolCall.tool !== WEB_READ_PDF_TOOL_ID &&
              !isKnowledgeSearchToolName(toolCall.tool) && (
                <div className="tool-call-section">
                  <div className="tool-call-section-header">
                    <span className="tool-call-section-label">Query:</span>
                    <div className="tool-call-terminal-header-actions">
                      <button
                        className="tool-call-copy-btn"
                        onClick={() => copyToClipboard(inputDisplay, 'query', 'generic-query')}
                        title="Copy query"
                      >
                        {isCopiedButton('query', 'generic-query') ? (
                          <Check size={12} />
                        ) : (
                          <Copy size={12} />
                        )}
                      </button>
                      {isSqlTool && canRerun && hasRerunContext && (
                        <button
                          className="tool-call-copy-btn tool-call-terminal-rerun-btn"
                          onClick={handleRerunCommand}
                          title="Replay query"
                          disabled={isRerunning}
                        >
                          {isRerunning ? (
                            <MiniLoadingSpinner variant="icon" size={12} />
                          ) : (
                            <Play size={12} />
                          )}
                        </button>
                      )}
                    </div>
                  </div>
                  <pre className="tool-call-code">{inputDisplay}</pre>
                </div>
              )}
            {mcpDisplay && !shouldRenderScreenshotOnly && (
              <div className="tool-call-section">
                <div className="tool-call-section-header">
                  <span className="tool-call-section-label">MCP:</span>
                  <span className="tool-call-section-label">{mcpDisplay.title}</span>
                </div>
                <pre className="tool-call-code">
                  Request: {mcpDisplay.request}
                  {'\n\n'}Response: {mcpDisplay.response}
                </pre>
              </div>
            )}
            {isTerminalCommand && terminalOutput ? (
              <div className="tool-call-section tool-call-terminal-section">
                <div className="tool-call-terminal-block">
                  <div className="tool-call-terminal-header-bar">
                    <span className="tool-call-terminal-cwd">
                      {terminalOutput.cwd === '.' ? '~' : `~/${terminalOutput.cwd}`}
                    </span>
                    <div className="tool-call-terminal-header-actions">
                      <button
                        className="tool-call-copy-btn"
                        onClick={() =>
                          copyToClipboard(inputDisplay, 'query', 'terminal-copy-command-complete')
                        }
                        title="Copy command"
                      >
                        {isCopiedButton('query', 'terminal-copy-command-complete') ? (
                          <Check size={12} />
                        ) : (
                          <Terminal size={12} />
                        )}
                      </button>
                      <button
                        className="tool-call-copy-btn"
                        onClick={() =>
                          copyToClipboard(
                            [terminalOutput.stdout, terminalOutput.stderr]
                              .filter(Boolean)
                              .join('\n') || inputDisplay,
                            'result',
                            'terminal-copy-output-complete',
                          )
                        }
                        title="Copy output"
                      >
                        {isCopiedButton('result', 'terminal-copy-output-complete') ? (
                          <Check size={12} />
                        ) : (
                          <Copy size={12} />
                        )}
                      </button>
                      {canRerun && hasRerunContext && (
                        <button
                          className="tool-call-copy-btn tool-call-terminal-rerun-btn"
                          onClick={handleRerunCommand}
                          title="Re-run command"
                          disabled={isRerunning}
                        >
                          {isRerunning ? (
                            <MiniLoadingSpinner variant="icon" size={12} />
                          ) : (
                            <Play size={12} />
                          )}
                        </button>
                      )}
                    </div>
                  </div>
                  <pre className="tool-call-terminal-output">
                    <span className="tool-call-terminal-prompt-line">$ {inputDisplay}</span>
                    {'\n'}
                    {terminalOutput.stdout}
                    {terminalOutput.stderr ? (
                      <span className="tool-call-terminal-stderr">{terminalOutput.stderr}</span>
                    ) : null}
                  </pre>
                  {terminalOutput.truncated && (
                    <div className="tool-call-terminal-notice">Output truncated</div>
                  )}
                  {terminalOutput.error && terminalOutput.status !== 'completed' && (
                    <div className="tool-call-terminal-error-banner">
                      <AlertCircle size={12} />
                      <span>{terminalOutput.error}</span>
                    </div>
                  )}
                </div>
              </div>
            ) : isTerminalCommand && (toolCall.status === 'running' || isRerunning) ? (
              <div className="tool-call-section tool-call-terminal-section">
                <div className="tool-call-terminal-block">
                  <div className="tool-call-terminal-header-bar">
                    <span className="tool-call-terminal-cwd">~</span>
                    <div className="tool-call-terminal-header-actions">
                      <button
                        className="tool-call-copy-btn"
                        onClick={() =>
                          copyToClipboard(inputDisplay, 'query', 'terminal-copy-command-running')
                        }
                        title="Copy command"
                      >
                        {isCopiedButton('query', 'terminal-copy-command-running') ? (
                          <Check size={12} />
                        ) : (
                          <Terminal size={12} />
                        )}
                      </button>
                      <button
                        className="tool-call-copy-btn"
                        onClick={() =>
                          copyToClipboard(
                            activeTerminalOutput || inputDisplay,
                            'result',
                            'terminal-copy-output-running',
                          )
                        }
                        title="Copy output"
                      >
                        {isCopiedButton('result', 'terminal-copy-output-running') ? (
                          <Check size={12} />
                        ) : (
                          <Copy size={12} />
                        )}
                      </button>
                      {canRerun && hasRerunContext && (
                        <button
                          className="tool-call-copy-btn tool-call-terminal-rerun-btn"
                          onClick={handleRerunCommand}
                          title="Re-run command"
                          disabled={isRerunning}
                        >
                          {isRerunning ? (
                            <MiniLoadingSpinner variant="icon" size={12} />
                          ) : (
                            <Play size={12} />
                          )}
                        </button>
                      )}
                    </div>
                  </div>
                  <pre className="tool-call-terminal-output">
                    <span className="tool-call-terminal-prompt-line">$ {inputDisplay}</span>
                    {'\n'}
                    <MiniLoadingSpinner variant="icon" size={12} />
                  </pre>
                </div>
              </div>
            ) : isTerminalCommand ? (
              <div className="tool-call-section tool-call-terminal-section">
                <div className="tool-call-terminal-block">
                  <div className="tool-call-terminal-header-bar">
                    <span className="tool-call-terminal-cwd">~</span>
                    <div className="tool-call-terminal-header-actions">
                      <button
                        className="tool-call-copy-btn"
                        onClick={() =>
                          copyToClipboard(inputDisplay, 'query', 'terminal-copy-command-empty')
                        }
                        title="Copy command"
                      >
                        {isCopiedButton('query', 'terminal-copy-command-empty') ? (
                          <Check size={12} />
                        ) : (
                          <Terminal size={12} />
                        )}
                      </button>
                      <button
                        className="tool-call-copy-btn"
                        onClick={() =>
                          copyToClipboard(
                            activeTerminalOutput || inputDisplay,
                            'result',
                            'terminal-copy-output-empty',
                          )
                        }
                        title="Copy output"
                      >
                        {isCopiedButton('result', 'terminal-copy-output-empty') ? (
                          <Check size={12} />
                        ) : (
                          <Copy size={12} />
                        )}
                      </button>
                      {canRerun && hasRerunContext && (
                        <button
                          className="tool-call-copy-btn tool-call-terminal-rerun-btn"
                          onClick={handleRerunCommand}
                          title="Re-run command"
                          disabled={isRerunning}
                        >
                          {isRerunning ? (
                            <MiniLoadingSpinner variant="icon" size={12} />
                          ) : (
                            <Play size={12} />
                          )}
                        </button>
                      )}
                    </div>
                  </div>
                  <pre className="tool-call-terminal-output">
                    <span className="tool-call-terminal-prompt-line">$ {inputDisplay}</span>
                    {'\n'}
                    <span className="tool-call-terminal-empty">No output</span>
                  </pre>
                </div>
              </div>
            ) : null}
            {(shouldRenderScreenshotOnly ||
              effectiveOutput ||
              isSolidWorksTool ||
              isUserspaceStructuredJsonTool ||
              isKnowledgeSearchToolName(toolCall.tool)) &&
              !isTerminalCommand &&
              (shouldRenderScreenshotOnly ? (
                <div className="tool-call-section">
                  <div className="tool-call-screenshot-meta">
                    {screenshotPreviewForDisplay.width && screenshotPreviewForDisplay.height
                      ? `${screenshotPreviewForDisplay.width}\u00d7${screenshotPreviewForDisplay.height}`
                      : 'Screenshot'}
                    {screenshotPreviewForDisplay.effectiveWait
                      ? ` | settled ${screenshotPreviewForDisplay.effectiveWait}ms`
                      : ''}
                  </div>
                  <img
                    src={screenshotPreviewForDisplay.imageUrl}
                    alt="Captured User Space screenshot"
                    className="tool-call-screenshot-image"
                    loading="lazy"
                    onClick={() => {
                      setZoomedImageAlt('Screenshot full view');
                      setZoomedImage(screenshotPreviewForDisplay.imageUrl);
                    }}
                    style={{ cursor: 'zoom-in' }}
                  />
                </div>
              ) : (
                renderUserspaceResultBody()
              ))}
          </div>
        )}
      </div>
      {modelArtifact && (
        <div className="tool-call-model-artifact" data-tool-call-model-artifact={modelArtifact.id}>
          <ModelArtifactCard artifact={modelArtifact} />
        </div>
      )}
      {zoomedImage && (
        <ChatImageModal
          imageUrl={zoomedImage}
          alt={zoomedImageAlt}
          onClose={() => setZoomedImage(null)}
        />
      )}
      {showUserspaceDiffOverlay && userspaceWriteBatch && (
        <FileDiffOverlay
          key="userspace-file-diff-overlay"
          entries={userspaceOverlayEntries}
          activeIndex={userspaceOverlayActiveIndex}
          title={userspaceWriteBatch.isBatch ? 'Userspace Batch Diff' : 'Userspace File Diff'}
          beforeLabel="Last Snapshot"
          afterLabel="Tool Result"
          onDismiss={() => setShowUserspaceDiffOverlay(false)}
          onOverlayClick={() => {}}
          onOverlayMouseEnter={() => {}}
          onOverlayMouseLeave={() => {}}
        />
      )}
    </>
  );
});

// Consolidated streaming content - groups content events between tool calls
// This avoids re-rendering markdown for every token and dramatically improves performance
interface StreamingSegment {
  type: 'content' | 'tool' | 'reasoning';
  content?: string; // For content/reasoning segments - consolidated text
  toolCall?: ActiveToolCall; // For tool segments
  isComplete?: boolean; // For reasoning segments - whether thinking has finished
  durationSeconds?: number; // For reasoning segments - persisted final elapsed time
  reasoningParts?: ReasoningPart[]; // For reasoning segments - ordered text/tool parts
}

function pushSubagentToolSegment(segments: StreamingSegment[], toolCall: ActiveToolCall) {
  if (toolCall.tool === SUBAGENT_HANDOFF_TOOL_ID) {
    // A child should hand off once, but if the model retries the tool call, show the latest output.
    const previousHandoffIndex = segments.findIndex(
      (segment) => segment.type === 'tool' && segment.toolCall?.tool === SUBAGENT_HANDOFF_TOOL_ID,
    );
    if (previousHandoffIndex >= 0) {
      segments.splice(previousHandoffIndex, 1);
    }
  }

  segments.push({ type: 'tool', toolCall });
}

// Memoized component for rendering streaming segments efficiently
// Collapsible reasoning/thinking display

export interface ReasoningPart {
  type: 'text' | 'tool';
  text?: string;
  toolCall?: ActiveToolCall;
}

export const ReasoningDisplay = memo(function ReasoningDisplay({
  content,
  isComplete,
  parts,
  durationSeconds,
  visibility = 'compact',
  showToolCalls = true,
  workspaceId,
  conversationId,
  onOpenWorkspaceFile,
  onOpenSubagentConversation,
  inChatSearchQuery = '',
  inChatSearchOptions = EMPTY_IN_CHAT_SEARCH_OPTIONS,
}: {
  content: string;
  isComplete: boolean;
  parts?: ReasoningPart[];
  durationSeconds?: number;
  visibility?: 'compact' | 'expanded' | 'hidden';
  showToolCalls?: boolean;
  workspaceId?: string;
  conversationId?: string;
  onOpenWorkspaceFile?: (path: string) => void;
  onOpenSubagentConversation?: (conversationId: string) => void;
  inChatSearchQuery?: string;
  inChatSearchOptions?: InChatSearchOptions;
}) {
  const [isExpanded, setIsExpanded] = useState(() => {
    if (visibility === 'expanded') return true;
    if (visibility === 'hidden') return false;
    return !isComplete; // compact: open while streaming, closed after
  });
  // Track whether the user has manually toggled, so we don't override their choice while streaming
  const userToggledRef = useRef(false);
  const [copied, setCopied] = useState(false);
  const contentRef = useRef<HTMLDivElement>(null);
  const shouldAutoScrollContentRef = useRef(true);
  const startTimeRef = useRef<number>(Date.now());
  const [elapsed, setElapsed] = useState(0);

  const handleToggle = useCallback(() => {
    userToggledRef.current = true;
    setIsExpanded((prev) => !prev);
  }, []);

  // Strip generated tool-call markup from reasoning text. Executed non-artifact
  // tools can render inline from structured commentary-channel events.
  const cleanToolCallXml = useCallback(
    (text: string) => {
      // Strip complete <tool_call>...</tool_call> blocks
      let cleaned = text.replace(/<tool_call>[\s\S]*?<\/tool_call>/g, '');
      // During streaming, truncate at any unclosed <tool_call> tag
      if (!isComplete) {
        const openIdx = cleaned.lastIndexOf('<tool_call>');
        if (openIdx !== -1 && cleaned.indexOf('</tool_call>', openIdx) === -1) {
          cleaned = cleaned.substring(0, openIdx);
        }
        // Also catch partially-typed opening tags (e.g. "<tool_c")
        const partial = cleaned.match(/<tool_c[^>]*$/);
        if (partial && partial.index !== undefined) {
          cleaned = cleaned.substring(0, partial.index);
        }
      }
      return cleaned.replace(/\n{3,}/g, '\n\n').trimEnd();
    },
    [isComplete],
  );

  const renderedParts = useMemo(() => {
    const raw = parts && parts.length > 0 ? parts : [{ type: 'text' as const, text: content }];
    return raw
      .map((part) => {
        if (part.type !== 'text' || !part.text) return part;
        const cleaned = cleanToolCallXml(part.text);
        if (!cleaned) return null;
        return { ...part, text: cleaned };
      })
      .filter(Boolean) as ReasoningPart[];
  }, [parts, content, cleanToolCallXml]);
  const artifactParts = useMemo(() => {
    if (!showToolCalls) return [];
    return renderedParts.flatMap((part, index) => {
      const toolCall = part.toolCall;
      if (!toolCall) return [];
      const artifact = parseModelArtifact(toolCall);
      return artifact ? [{ toolCall, artifact, index }] : [];
    });
  }, [renderedParts, showToolCalls]);
  const artifactIndexes = useMemo(
    () => new Set(artifactParts.map((part) => part.index)),
    [artifactParts],
  );

  const cleanedContent = useMemo(() => cleanToolCallXml(content), [content, cleanToolCallXml]);
  const hasInlineToolCalls =
    showToolCalls && renderedParts.some((part) => part.type === 'tool' && !!part.toolCall);

  // Elapsed timer while streaming
  useEffect(() => {
    if (isComplete) return;
    const interval = setInterval(() => {
      setElapsed(Math.floor((Date.now() - startTimeRef.current) / 1000));
    }, 1000);
    return () => clearInterval(interval);
  }, [isComplete]);

  const handleContentScroll = useCallback(() => {
    if (!contentRef.current) return;
    const { scrollTop, scrollHeight, clientHeight } = contentRef.current;
    shouldAutoScrollContentRef.current = scrollHeight - scrollTop - clientHeight < 24;
  }, []);

  // Auto-scroll reasoning content while streaming
  useEffect(() => {
    if (!isComplete && isExpanded && contentRef.current && shouldAutoScrollContentRef.current) {
      contentRef.current.scrollTop = contentRef.current.scrollHeight;
    }
  }, [content, isComplete, isExpanded]);

  useEffect(() => {
    if (!isComplete && isExpanded) {
      shouldAutoScrollContentRef.current = true;
    }
  }, [isComplete, isExpanded]);

  // Auto-collapse when thinking completes (compact mode) — but never override a manual toggle
  useEffect(() => {
    if (isComplete && visibility === 'compact' && !userToggledRef.current) {
      const timer = setTimeout(() => setIsExpanded(false), 600);
      return () => clearTimeout(timer);
    }
    // Reset manual toggle flag when completion state changes (new stream)
    if (!isComplete) {
      userToggledRef.current = false;
    }
  }, [isComplete, visibility]);

  // Respect visibility changes
  useEffect(() => {
    if (visibility === 'expanded') setIsExpanded(true);
    else if (visibility === 'hidden') setIsExpanded(false);
  }, [visibility]);

  // Metadata for header
  const charCount = cleanedContent.length;
  const toolCount = renderedParts.filter((part) => part.type === 'tool' && !!part.toolCall).length;

  // Summary: first meaningful line for compact header
  const summaryLine = useMemo(() => {
    const lines = cleanedContent
      .split('\n')
      .map((l) => l.trim())
      .filter((l) => l.length > 10);
    const first = (lines[0] || '').replace(/^\*\*(.+)\*\*$/, '$1');
    return first.length > 120 ? first.slice(0, 117) + '...' : first;
  }, [cleanedContent]);

  const formatElapsed = (s: number) => {
    if (s < 60) return `${s}s`;
    return `${Math.floor(s / 60)}m ${s % 60}s`;
  };
  const resolvedElapsed = isComplete ? (durationSeconds ?? elapsed) : elapsed;

  const handleCopy = useCallback(async () => {
    try {
      await navigator.clipboard.writeText(content);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch (err) {
      console.error('Failed to copy reasoning:', err);
    }
  }, [content]);

  const normalizeReasoningListIndentation = useCallback((text: string) => {
    const lines = text.split('\n');
    let inIndentedList = false;

    return lines
      .map((line) => {
        if (!line.trim()) {
          return '';
        }

        if (/^ {4,}(?:[*+-]\s|\d+[.)]\s)/.test(line)) {
          inIndentedList = true;
          return line.replace(/^ {4}/, '');
        }

        if (inIndentedList) {
          if (/^ {4,}\S/.test(line)) {
            return line.replace(/^ {4}/, '');
          }
          inIndentedList = false;
        }

        return line;
      })
      .join('\n');
  }, []);

  // Convert standalone **title** lines in reasoning text to ### markdown headers
  // so the model's section headings are visually distinct rather than showing raw asterisks.
  const formatReasoningText = useCallback(
    (text: string) => {
      let result = text.replace(/\r\n?/g, '\n');
      result = normalizeReasoningListIndentation(result);
      // Some streamed reasoning chunks place the next **Heading** immediately after
      // the previous sentence with no newline at all. Split those into their own block first.
      result = result.replace(/([^\n])(\*\*([A-Z][^*\n]{2,})\*\*)/g, '$1\n\n$2');
      result = result.replace(/(\*\*([A-Z][^*\n]{2,})\*\*)([^\n])/g, '$1\n\n$3');
      result = result.replace(/^\*\*([^*\n]+)\*\*\s*$/gm, (_, title) => `### ${title}`);
      // Ensure a blank line before and after headings so markdown always treats them as blocks.
      result = result.replace(/([^\n])\n(#{1,6} )/g, '$1\n\n$2');
      result = result.replace(/(#{1,6} [^\n]+)\n([^\n#])/g, '$1\n\n$2');
      result = result.replace(/\n{3,}/g, '\n\n');
      return result;
    },
    [normalizeReasoningListIndentation],
  );

  // Keep this after all hooks so hook order remains stable across renders.
  if (visibility === 'hidden' && isComplete && artifactParts.length === 0) return null;

  const reasoningBlock = (
    <div className={`reasoning-block ${isComplete ? 'reasoning-complete' : 'reasoning-active'}`}>
      <button className="reasoning-header" onClick={handleToggle} aria-expanded={isExpanded}>
        <BrainCircuit size={14} className="reasoning-icon" />
        <span className="reasoning-label">{isComplete ? 'Thought process' : 'Thinking...'}</span>
        <span className="reasoning-meta">
          {resolvedElapsed > 0 && (
            <span
              className="reasoning-meta-item"
              title={isComplete ? 'Reasoning time' : 'Elapsed time'}
            >
              <Clock size={10} /> {formatElapsed(resolvedElapsed)}
            </span>
          )}
          {showToolCalls && toolCount > 0 && (
            <span
              className="reasoning-meta-item"
              title={`${toolCount} tool call${toolCount !== 1 ? 's' : ''}`}
            >
              {toolCount} tool{toolCount !== 1 ? 's' : ''}
            </span>
          )}
          {isComplete && charCount > 0 && (
            <span
              className="reasoning-meta-item"
              title={`${charCount.toLocaleString()} characters`}
            >
              {charCount > 1000 ? `${(charCount / 1000).toFixed(1)}k` : charCount} chars
            </span>
          )}
        </span>
        <span className={`reasoning-chevron ${isExpanded ? 'expanded' : ''}`}>
          <ChevronDown size={14} />
        </span>
      </button>
      {/* Compact summary when collapsed and complete */}
      {!isExpanded && isComplete && summaryLine && (
        <div className="reasoning-summary">{summaryLine}</div>
      )}
      <div
        className={`reasoning-content ${isExpanded ? 'reasoning-content-expanded' : 'reasoning-content-collapsed'}`}
      >
        <div className="reasoning-content-inner" ref={contentRef} onScroll={handleContentScroll}>
          {hasInlineToolCalls ? (
            renderedParts.map((part, index) => {
              if (part.type === 'text') {
                return (
                  <div key={index} className="markdown-content">
                    <MemoizedMarkdown content={formatReasoningText(part.text ?? '')} />
                  </div>
                );
              }
              if (!part.toolCall || artifactIndexes.has(index)) return null;
              return (
                <div key={index} className="chat-tool-calls reasoning-embedded-tool">
                  <ToolCallDisplay
                    toolCall={part.toolCall}
                    defaultExpanded={false}
                    workspaceId={workspaceId}
                    conversationId={conversationId}
                    onOpenWorkspaceFile={onOpenWorkspaceFile}
                    onOpenSubagentConversation={onOpenSubagentConversation}
                    inChatSearchQuery={inChatSearchQuery}
                    inChatSearchOptions={inChatSearchOptions}
                  />
                </div>
              );
            })
          ) : (
            <div className="markdown-content">
              <MemoizedMarkdown content={formatReasoningText(cleanedContent)} />
            </div>
          )}
        </div>
        {isExpanded && isComplete && (
          <div className="reasoning-actions">
            <button className="reasoning-copy-btn" onClick={handleCopy} title="Copy reasoning">
              {copied ? <Check size={12} /> : <Copy size={12} />}
              <span>{copied ? 'Copied' : 'Copy'}</span>
            </button>
          </div>
        )}
      </div>
    </div>
  );
  return (
    <>
      {(visibility !== 'hidden' || !isComplete) && reasoningBlock}
      {artifactParts.map(({ toolCall, artifact, index }) => (
        <div className="chat-tool-calls" data-tool-call-model-artifact={artifact.id} key={index}>
          <ToolCallDisplay toolCall={toolCall} defaultExpanded={false} allowRerun={false} />
        </div>
      ))}
    </>
  );
});

const StreamingSegmentDisplay = memo(function StreamingSegmentDisplay({
  segment,
  showToolCalls,
  workspaceId,
  conversationId,
  onOpenWorkspaceFile,
  onOpenSubagentConversation,
  inChatSearchQuery = '',
  inChatSearchOptions = EMPTY_IN_CHAT_SEARCH_OPTIONS,
}: {
  segment: StreamingSegment;
  showToolCalls: boolean;
  workspaceId?: string;
  conversationId?: string;
  onOpenWorkspaceFile?: (path: string) => void;
  onOpenSubagentConversation?: (conversationId: string) => void;
  inChatSearchQuery?: string;
  inChatSearchOptions?: InChatSearchOptions;
}) {
  if (segment.type === 'tool' && segment.toolCall?.tool === SUBAGENT_HANDOFF_TOOL_ID) {
    return (
      <SubAgentHandoffDisplay
        toolCall={segment.toolCall}
        conversationId={conversationId}
        workspaceId={workspaceId}
      />
    );
  }

  if (segment.type === 'reasoning' && segment.content) {
    return (
      <ReasoningDisplay
        content={segment.content}
        isComplete={!!segment.isComplete}
        parts={segment.reasoningParts}
        durationSeconds={segment.durationSeconds}
        showToolCalls={showToolCalls}
        workspaceId={workspaceId}
        conversationId={conversationId}
        onOpenWorkspaceFile={onOpenWorkspaceFile}
        inChatSearchQuery={inChatSearchQuery}
        inChatSearchOptions={inChatSearchOptions}
      />
    );
  } else if (
    segment.type === 'tool' &&
    segment.toolCall &&
    showToolCalls &&
    !isHiddenToolCall(segment.toolCall)
  ) {
    if (segment.toolCall.tool === WORKSPACE_SUBAGENTS_TOOL_ID) {
      return (
        <ToolCallDisplay
          toolCall={segment.toolCall}
          defaultExpanded={false}
          workspaceId={workspaceId}
          conversationId={conversationId}
          onOpenWorkspaceFile={onOpenWorkspaceFile}
          onOpenSubagentConversation={onOpenSubagentConversation}
          inChatSearchQuery={inChatSearchQuery}
          inChatSearchOptions={inChatSearchOptions}
        />
      );
    }

    return (
      <div className="chat-tool-calls">
        <ToolCallDisplay
          toolCall={segment.toolCall}
          defaultExpanded={false}
          workspaceId={workspaceId}
          conversationId={conversationId}
          onOpenWorkspaceFile={onOpenWorkspaceFile}
          onOpenSubagentConversation={onOpenSubagentConversation}
          inChatSearchQuery={inChatSearchQuery}
          inChatSearchOptions={inChatSearchOptions}
        />
      </div>
    );
  } else if (segment.type === 'content' && segment.content) {
    // For streaming content, use plain text to avoid markdown re-parsing on every token
    // The final saved message will be properly rendered with markdown
    return (
      <div className="chat-message-text markdown-content">
        <MemoizedMarkdown
          content={segment.content}
          conversationId={conversationId}
          workspaceId={workspaceId}
          enableTableExports
        />
      </div>
    );
  }
  return null;
});

function extractSubagentHandoffOutput(toolCall: ActiveToolCall): string {
  const inputRecord = asJsonRecord(toolCall.input);
  const inputFinalOutput = inputRecord?.final_output;
  if (typeof inputFinalOutput === 'string' && inputFinalOutput.trim()) {
    return inputFinalOutput;
  }

  if (typeof toolCall.output === 'string' && toolCall.output.trim()) {
    try {
      const parsed = asJsonRecord(JSON.parse(toolCall.output));
      const outputFinalOutput = parsed?.final_output;
      if (typeof outputFinalOutput === 'string' && outputFinalOutput.trim()) {
        return outputFinalOutput;
      }
    } catch {
      return toolCall.output;
    }
  }

  return '';
}

const SubAgentHandoffDisplay = memo(function SubAgentHandoffDisplay({
  toolCall,
  conversationId,
  workspaceId,
}: {
  toolCall: ActiveToolCall;
  conversationId?: string;
  workspaceId?: string;
}) {
  const finalOutput = extractSubagentHandoffOutput(toolCall);

  return (
    <div className="subagent-handoff-output">
      <div className="subagent-handoff-separator" aria-hidden="true" />
      <div className="markdown-content subagent-handoff-markdown">
        {finalOutput ? (
          <MemoizedMarkdown
            content={finalOutput}
            conversationId={conversationId}
            workspaceId={workspaceId}
            enableTableExports={false}
          />
        ) : (
          <span className="chat-subagent-stream-empty">No subagent handoff output captured.</span>
        )}
      </div>
    </div>
  );
});

interface SubAgentRunInfo {
  conversationId: string;
  taskId: string;
  name: string;
  role: string;
  index: number;
  status: string;
  finalOutput?: string;
  fileScope?: string[];
  instructions?: string;
}

function parseStringArray(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value.filter((item): item is string => typeof item === 'string' && item.length > 0);
}

function recoverSubagentAgentsFromMalformedOutput(output: string): Record<string, string>[] {
  const conversationIds = Array.from(output.matchAll(/"conversation_id"\s*:\s*"([^"]+)"/g)).map(
    (match) => match[1],
  );
  const taskIds = Array.from(output.matchAll(/"task_id"\s*:\s*"([^"]+)"/g)).map(
    (match) => match[1],
  );
  const statuses = Array.from(output.matchAll(/"status"\s*:\s*"([^"]+)"/g)).map(
    (match) => match[1],
  );

  return conversationIds.map((conversationId, index) => ({
    conversation_id: conversationId,
    task_id: taskIds[index] ?? '',
    status: statuses[index] ?? '',
  }));
}

function parseSubagentToolCall(toolCall: ActiveToolCall): SubAgentRunInfo[] {
  const inputRecord = asJsonRecord(toolCall.input);
  const inputAgents = Array.isArray(inputRecord?.subagents) ? inputRecord.subagents : [];

  let outputRecord: Record<string, unknown> | null = null;
  let recoveredOutputAgents: Record<string, string>[] = [];
  if (typeof toolCall.output === 'string' && toolCall.output.trim().length > 0) {
    try {
      const parsed = JSON.parse(toolCall.output);
      outputRecord = asJsonRecord(parsed);
    } catch {
      outputRecord = null;
      recoveredOutputAgents = recoverSubagentAgentsFromMalformedOutput(toolCall.output);
      // Spurious "conversation_id" substrings inside final_output text can
      // inflate the recovered list; the input agent count is authoritative.
      if (inputAgents.length > 0 && recoveredOutputAgents.length > inputAgents.length) {
        recoveredOutputAgents = recoveredOutputAgents.slice(0, inputAgents.length);
      }
    }
  }
  const outputAgents = Array.isArray(outputRecord?.subagents)
    ? outputRecord.subagents
    : recoveredOutputAgents;

  const count = Math.max(inputAgents.length, outputAgents.length);
  if (count === 0) {
    // Defensive fallback: at least show that the tool was called.
    return [
      {
        conversationId: '',
        taskId: '',
        name: 'Subagents',
        role: 'worker',
        index: 0,
        status: toolCall.status === 'running' ? 'running' : 'completed',
      },
    ];
  }

  return Array.from({ length: count }, (_, index) => {
    const inputAgent = asJsonRecord(inputAgents[index]) || {};
    const outputAgent = asJsonRecord(outputAgents[index]) || {};
    const fallbackName = `Subagent ${index + 1}`;

    return {
      conversationId:
        typeof outputAgent.conversation_id === 'string'
          ? outputAgent.conversation_id
          : typeof inputAgent.conversation_id === 'string'
            ? inputAgent.conversation_id
            : '',
      taskId:
        typeof outputAgent.task_id === 'string'
          ? outputAgent.task_id
          : typeof inputAgent.task_id === 'string'
            ? inputAgent.task_id
            : '',
      name:
        typeof outputAgent.name === 'string' && outputAgent.name.trim().length > 0
          ? outputAgent.name
          : typeof inputAgent.name === 'string' && inputAgent.name.trim().length > 0
            ? inputAgent.name
            : fallbackName,
      role:
        typeof outputAgent.role === 'string' && outputAgent.role.trim().length > 0
          ? outputAgent.role
          : typeof inputAgent.role === 'string' && inputAgent.role.trim().length > 0
            ? inputAgent.role
            : 'worker',
      index,
      status:
        typeof outputAgent.status === 'string'
          ? outputAgent.status
          : toolCall.status === 'running'
            ? 'running'
            : 'completed',
      finalOutput: typeof outputAgent.final_output === 'string' ? outputAgent.final_output : '',
      fileScope: parseStringArray(
        outputAgent.file_scope ?? inputAgent.file_scope ?? outputRecord?.file_scope,
      ),
      instructions: typeof inputAgent.instructions === 'string' ? inputAgent.instructions : '',
    };
  });
}

const SubAgentStreamCard = memo(function SubAgentStreamCard({
  run,
  workspaceId,
  showToolCalls,
  onOpenWorkspaceFile,
  onOpenSubagentConversation,
}: {
  run: SubAgentRunInfo;
  workspaceId?: string;
  showToolCalls: boolean;
  onOpenWorkspaceFile?: (path: string) => void;
  onOpenSubagentConversation?: (conversationId: string) => void;
}) {
  const [segments, setSegments] = useState<StreamingSegment[]>([]);

  useEffect(() => {
    const controller = new AbortController();
    void (async () => {
      try {
        for await (const data of api.streamChatTask(
          run.taskId,
          0,
          controller.signal,
          workspaceId,
        )) {
          if (data.type === 'completion' || data.completed) break;
          const state = data.type === 'state' && data.state ? data.state : data;
          const nextSegments: StreamingSegment[] = [];
          const rawEvents = Array.isArray(state.events) ? state.events : [];
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          for (const ev of rawEvents as any[]) {
            const channel = getChatEventChannel(ev);
            if (channel === 'final' && ev.type === 'content') {
              nextSegments.push({ type: 'content', content: ev.content || '', isComplete: false });
              continue;
            }
            const reasoningContent = getReasoningEventContent(ev);
            if (channel === 'analysis' && reasoningContent) {
              nextSegments.push({
                type: 'reasoning',
                content: reasoningContent,
                isComplete: false,
              });
              continue;
            }
            if (ev.type === 'tool') {
              const normalizedToolEvent = normalizeStreamingToolEvent(ev) as Extract<
                StreamingRenderEvent,
                { type: 'tool' }
              >;
              pushSubagentToolSegment(nextSegments, normalizedToolEvent.toolCall);
            }
          }
          if (nextSegments.length === 0 && typeof state.content === 'string' && state.content) {
            nextSegments.push({ type: 'content', content: state.content, isComplete: false });
          }
          setSegments(nextSegments);
        }
      } catch (err) {
        if (!(err instanceof Error) || err.name !== 'AbortError') {
          console.error('Subagent stream error:', err);
        }
      }
    })();
    return () => controller.abort();
  }, [run.taskId, workspaceId]);

  const statusClass = (status: string) => {
    const normalized = status.toLowerCase();
    if (normalized === 'completed' || normalized === 'success')
      return 'chat-subagent-stream-status-completed';
    if (normalized === 'failed' || normalized === 'error')
      return 'chat-subagent-stream-status-failed';
    if (normalized === 'running') return 'chat-subagent-stream-status-running';
    return 'chat-subagent-stream-status-pending';
  };

  const openConversation = () => {
    if (!run.conversationId) return;
    onOpenSubagentConversation?.(run.conversationId);
  };

  const handleCardClick = (event: React.MouseEvent<HTMLDivElement>) => {
    const target = event.target as HTMLElement;
    if (target.closest('button, a, input, select, textarea, summary')) return;
    openConversation();
  };

  const handleCardKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    if (event.target !== event.currentTarget) return;
    if (event.key !== 'Enter' && event.key !== ' ') return;
    event.preventDefault();
    openConversation();
  };

  return (
    <div
      className={`chat-subagent-stream-card ${run.conversationId ? 'chat-subagent-stream-card-clickable' : ''}`}
      role={run.conversationId ? 'button' : undefined}
      tabIndex={run.conversationId ? 0 : undefined}
      aria-label={run.conversationId ? `Open ${run.name} chat session` : undefined}
      onClick={handleCardClick}
      onKeyDown={handleCardKeyDown}
    >
      <div className="chat-subagent-stream-header">
        <span className="chat-subagent-stream-title">{run.name}</span>
        <span className="chat-subagent-stream-role">{run.role}</span>
        <span className={`chat-subagent-stream-status ${statusClass(run.status)}`}>
          {run.status}
        </span>
        {run.fileScope && run.fileScope.length > 0 && (
          <span className="chat-subagent-stream-scope" title={run.fileScope.join(', ')}>
            scope: {run.fileScope.join(', ')}
          </span>
        )}
      </div>
      <div className="chat-subagent-stream-body">
        {run.instructions && (
          <div className="chat-subagent-user-prompt">
            <div className="chat-subagent-user-prompt-label">Prompt</div>
            <div className="markdown-content">
              <MemoizedMarkdown content={run.instructions} workspaceId={workspaceId} />
            </div>
          </div>
        )}
        {segments.length > 0 ? (
          segments.map((segment, idx) => (
            <StreamingSegmentDisplay
              key={`${run.taskId}-${idx}-${segment.type}`}
              segment={segment}
              showToolCalls={showToolCalls}
              workspaceId={workspaceId}
              conversationId={run.conversationId}
              onOpenWorkspaceFile={onOpenWorkspaceFile}
              onOpenSubagentConversation={onOpenSubagentConversation}
            />
          ))
        ) : (
          <div className="chat-subagent-stream-empty">Waiting for subagent output...</div>
        )}
      </div>
    </div>
  );
});

function messageContentToText(content: string | ContentPart[] | null | undefined): string {
  if (typeof content === 'string') return content;
  if (!Array.isArray(content)) return '';
  return content
    .map((part) => {
      if (part.type === 'text' && typeof part.text === 'string') return part.text;
      return '';
    })
    .filter(Boolean)
    .join('\n\n');
}

function buildSubagentTranscriptSegments(message: ChatMessage): StreamingSegment[] {
  const segments: StreamingSegment[] = [];
  const rawEvents = Array.isArray(message.events) ? message.events : [];

  if (rawEvents.length > 0) {
    for (const ev of rawEvents as Array<MessageEvent & Record<string, unknown>>) {
      const channel = getChatEventChannel(ev);
      if (channel === 'final' && ev.type === 'content' && typeof ev.content === 'string') {
        segments.push({ type: 'content', content: ev.content, isComplete: true });
        continue;
      }

      const reasoningContent = getReasoningEventContent(ev);
      if (channel === 'analysis' && reasoningContent) {
        segments.push({ type: 'reasoning', content: reasoningContent, isComplete: true });
        continue;
      }

      if (channel === 'commentary' && ev.type === 'tool') {
        const normalizedToolEvent = normalizeStreamingToolEvent(ev) as Extract<
          StreamingRenderEvent,
          { type: 'tool' }
        >;
        normalizedToolEvent.toolCall.status = 'complete';
        pushSubagentToolSegment(segments, normalizedToolEvent.toolCall);
      }
    }
  }

  if (segments.length === 0) {
    const content = messageContentToText(message.content);
    if (content) segments.push({ type: 'content', content, isComplete: true });
  }

  return segments;
}

const SubAgentTranscriptCard = memo(function SubAgentTranscriptCard({
  run,
  workspaceId,
  showToolCalls,
  onOpenWorkspaceFile,
  onOpenSubagentConversation,
}: {
  run: SubAgentRunInfo;
  workspaceId?: string;
  showToolCalls: boolean;
  onOpenWorkspaceFile?: (path: string) => void;
  onOpenSubagentConversation?: (conversationId: string) => void;
}) {
  const [conversation, setConversation] = useState<Conversation | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const normalizedStatus = run.status.toLowerCase();
  const isCompleted = normalizedStatus === 'completed' || normalizedStatus === 'success';
  const [isExpanded, setIsExpanded] = useState(!isCompleted);
  const wasCompletedRef = useRef(isCompleted);

  useEffect(() => {
    if (isCompleted === wasCompletedRef.current) return;
    setIsExpanded(!isCompleted);
    wasCompletedRef.current = isCompleted;
  }, [isCompleted]);

  useEffect(() => {
    if (!run.conversationId) {
      setLoadError('Subagent transcript is unavailable for this archived tool result.');
      return;
    }
    setLoadError(null);
    let cancelled = false;
    void (async () => {
      try {
        const child = await api.getConversation(run.conversationId, workspaceId);
        if (!cancelled) setConversation(child);
      } catch (err) {
        if (!cancelled) {
          setLoadError(err instanceof Error ? err.message : 'Failed to load subagent transcript');
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [run.conversationId, workspaceId]);

  const statusClass = (status: string) => {
    const normalized = status.toLowerCase();
    if (normalized === 'completed' || normalized === 'success')
      return 'chat-subagent-stream-status-completed';
    if (normalized === 'failed' || normalized === 'error')
      return 'chat-subagent-stream-status-failed';
    if (normalized === 'running') return 'chat-subagent-stream-status-running';
    return 'chat-subagent-stream-status-pending';
  };

  const promptText = useMemo(() => {
    if (run.instructions) return run.instructions;
    const firstUserMessage = conversation?.messages.find((message) => message.role === 'user');
    return messageContentToText(firstUserMessage?.content);
  }, [conversation?.messages, run.instructions]);

  const responseMessages = useMemo(() => {
    if (!conversation?.messages) return [];
    let skippedFirstUser = false;
    return conversation.messages.filter((message) => {
      if (!skippedFirstUser && message.role === 'user') {
        skippedFirstUser = true;
        return false;
      }
      return true;
    });
  }, [conversation?.messages]);

  const compactSummary = useMemo(() => {
    const responseText = responseMessages
      .map((message) => messageContentToText(message.content))
      .join('\n')
      .trim();
    const source = run.finalOutput || responseText || promptText || 'Subagent transcript ready.';
    const normalized = source.replace(/\s+/g, ' ').trim();
    if (!normalized) return 'Subagent transcript ready.';
    return normalized.length > 180 ? `${normalized.slice(0, 177)}...` : normalized;
  }, [promptText, responseMessages, run.finalOutput]);

  const openConversation = () => {
    if (!run.conversationId) return;
    onOpenSubagentConversation?.(run.conversationId);
  };

  const handleCardClick = (event: React.MouseEvent<HTMLDivElement>) => {
    const target = event.target as HTMLElement;
    if (target.closest('button, a, input, select, textarea, summary')) return;
    if (isCompleted && !isExpanded) {
      setIsExpanded(true);
      return;
    }
    openConversation();
  };

  const handleCardKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    if (event.target !== event.currentTarget) return;
    if (event.key !== 'Enter' && event.key !== ' ') return;
    event.preventDefault();
    if (isCompleted && !isExpanded) {
      setIsExpanded(true);
      return;
    }
    openConversation();
  };

  const hasTranscript = responseMessages.length > 0;
  const cardActionLabel =
    isCompleted && !isExpanded
      ? `Expand ${run.name} subagent card`
      : `Open ${run.name} chat session`;

  return (
    <div
      className={`chat-subagent-stream-card ${run.conversationId ? 'chat-subagent-stream-card-clickable' : ''} ${isCompleted && !isExpanded ? 'chat-subagent-stream-card-collapsed' : ''}`}
      role={run.conversationId ? 'button' : undefined}
      tabIndex={run.conversationId ? 0 : undefined}
      aria-label={run.conversationId ? cardActionLabel : undefined}
      onClick={handleCardClick}
      onKeyDown={handleCardKeyDown}
    >
      <div className="chat-subagent-stream-header">
        <span className="chat-subagent-stream-title">{run.name}</span>
        <span className="chat-subagent-stream-role">{run.role}</span>
        <span className={`chat-subagent-stream-status ${statusClass(run.status)}`}>
          {run.status}
        </span>
        {run.fileScope && run.fileScope.length > 0 && (
          <span className="chat-subagent-stream-scope" title={run.fileScope.join(', ')}>
            scope: {run.fileScope.join(', ')}
          </span>
        )}
        {isCompleted && (
          <button
            type="button"
            className="chat-subagent-transcript-toggle"
            onClick={() => setIsExpanded((expanded) => !expanded)}
            aria-expanded={isExpanded}
            aria-label={`${isExpanded ? 'Collapse' : 'Expand'} ${run.name} subagent transcript`}
          >
            <ChevronDown size={14} className={isExpanded ? 'expanded' : ''} />
          </button>
        )}
      </div>
      {isCompleted && !isExpanded ? (
        <div className="chat-subagent-transcript-summary" title={compactSummary}>
          {compactSummary}
        </div>
      ) : (
        <div className="chat-subagent-stream-body">
          {promptText && (
            <div className="chat-subagent-user-prompt">
              <div className="chat-subagent-user-prompt-label">Prompt</div>
              <div className="markdown-content">
                <MemoizedMarkdown content={promptText} workspaceId={workspaceId} />
              </div>
            </div>
          )}
          {hasTranscript ? (
            responseMessages.map((message, messageIndex) => (
              <div
                className={`chat-subagent-transcript-message chat-subagent-transcript-message-${message.role}`}
                key={message.message_id || `${run.taskId || run.index}-${messageIndex}`}
              >
                {buildSubagentTranscriptSegments(message).map((segment, segmentIndex) => (
                  <StreamingSegmentDisplay
                    key={`${message.message_id || messageIndex}-${segmentIndex}-${segment.type}`}
                    segment={segment}
                    showToolCalls={showToolCalls}
                    workspaceId={workspaceId}
                    conversationId={run.conversationId}
                    onOpenWorkspaceFile={onOpenWorkspaceFile}
                    onOpenSubagentConversation={onOpenSubagentConversation}
                  />
                ))}
              </div>
            ))
          ) : run.finalOutput ? (
            <div className="markdown-content">
              <MemoizedMarkdown
                content={run.finalOutput}
                conversationId={run.conversationId}
                workspaceId={workspaceId}
                enableTableExports={false}
              />
            </div>
          ) : loadError ? (
            <div className="chat-subagent-stream-empty">{loadError}</div>
          ) : conversation !== null ? (
            <div className="chat-subagent-stream-empty">No subagent transcript was recorded.</div>
          ) : (
            <div className="chat-subagent-stream-empty">Loading subagent transcript...</div>
          )}
        </div>
      )}
    </div>
  );
});

const SubAgentToolDisplay = memo(function SubAgentToolDisplay({
  toolCall,
  workspaceId,
  parentConversationId,
  onOpenWorkspaceFile,
  onOpenSubagentConversation,
  showToolCalls,
}: {
  toolCall: ActiveToolCall;
  workspaceId?: string;
  parentConversationId?: string;
  onOpenWorkspaceFile?: (path: string) => void;
  onOpenSubagentConversation?: (conversationId: string) => void;
  showToolCalls: boolean;
}) {
  const runs = useMemo(() => parseSubagentToolCall(toolCall), [toolCall]);
  const [childSummaries, setChildSummaries] = useState<ConversationSummary[]>([]);
  // Legacy truncated records never regain ids on re-render, so fetch summaries
  // at most once per parent/workspace instead of on every poll-driven re-render.
  const summariesFetchKeyRef = useRef<string | null>(null);

  useEffect(() => {
    if (!parentConversationId || runs.every((run) => Boolean(run.conversationId))) {
      return;
    }
    const fetchKey = `${parentConversationId}:${workspaceId ?? ''}`;
    if (summariesFetchKeyRef.current === fetchKey) {
      return;
    }
    summariesFetchKeyRef.current = fetchKey;
    let cancelled = false;
    void (async () => {
      try {
        const summaries = await api.getSubagentConversationSummaries(
          parentConversationId,
          workspaceId,
        );
        if (!cancelled) setChildSummaries(summaries);
      } catch (err) {
        console.error('Failed to load subagent summaries for recovery:', err);
        if (!cancelled) setChildSummaries([]);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [parentConversationId, workspaceId, runs]);

  const resolvedRuns = useMemo(() => {
    if (!parentConversationId || childSummaries.length === 0) {
      return runs;
    }
    if (runs.every((run) => Boolean(run.conversationId))) {
      return runs;
    }
    const remaining = childSummaries.slice();
    const consumedIds = new Set<string>();
    return runs.map((run) => {
      if (run.conversationId) return run;
      const expectedTitle = `${run.name} (${run.role})`;
      const titleIndex = remaining.findIndex(
        (summary) =>
          !consumedIds.has(summary.id) &&
          summary.title.toLowerCase() === expectedTitle.toLowerCase(),
      );
      const summary =
        titleIndex >= 0
          ? remaining[titleIndex]
          : remaining.find((candidate) => !consumedIds.has(candidate.id));
      if (summary) {
        consumedIds.add(summary.id);
        return { ...run, conversationId: summary.id };
      }
      return run;
    });
  }, [runs, childSummaries, parentConversationId]);

  const statusClass = (status: string) => {
    const normalized = status.toLowerCase();
    if (normalized === 'completed' || normalized === 'success')
      return 'chat-subagent-stream-status-completed';
    if (normalized === 'failed' || normalized === 'error')
      return 'chat-subagent-stream-status-failed';
    if (normalized === 'running') return 'chat-subagent-stream-status-running';
    return 'chat-subagent-stream-status-pending';
  };

  const aggregateStatus = useMemo(() => {
    if (runs.length === 0) return toolCall.status === 'running' ? 'running' : 'completed';
    if (runs.every((run) => ['completed', 'success'].includes(run.status.toLowerCase()))) {
      return 'completed';
    }
    if (runs.some((run) => ['failed', 'error'].includes(run.status.toLowerCase()))) {
      return 'failed';
    }
    return 'running';
  }, [runs, toolCall.status]);

  const isComplete = aggregateStatus === 'completed';
  const displayStatus = isComplete ? 'Done' : aggregateStatus === 'failed' ? 'Failed' : 'Running';

  return (
    <div className={`chat-subagent-tool-block chat-subagent-tool-block-${aggregateStatus}`}>
      <div className="chat-subagent-tool-header-row">
        <div className="chat-subagent-tool-header">
          <span className="chat-subagent-tool-icon">
            <Bot size={14} />
          </span>
          <span className="chat-subagent-tool-title">Subagents</span>
          <span className="chat-subagent-tool-count">
            {runs.length} agent{runs.length !== 1 ? 's' : ''}
          </span>
          <span className={`chat-subagent-stream-status ${statusClass(aggregateStatus)}`}>
            {displayStatus}
          </span>
        </div>
      </div>
      <div className="chat-subagent-tool-cards">
        {resolvedRuns.map((run) => (
          <SubAgentTranscriptCard
            key={run.taskId || run.conversationId || run.index}
            run={run}
            workspaceId={workspaceId}
            showToolCalls={showToolCalls}
            onOpenWorkspaceFile={onOpenWorkspaceFile}
            onOpenSubagentConversation={onOpenSubagentConversation}
          />
        ))}
      </div>
    </div>
  );
});

// Default context limit fallback when model not found in API response
const DEFAULT_CONTEXT_LIMIT = 8192;

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

function isAttachmentContentPart(value: unknown): value is ContentPart {
  if (!isRecord(value)) return false;
  return value.type === 'image_url' || value.type === 'file';
}

function isMultimodalContentPartArray(value: unknown[]): value is ContentPart[] {
  return value.every(
    (item) =>
      isRecord(item) && (item.type === 'text' || item.type === 'image_url' || item.type === 'file'),
  );
}

function isReasoningContentBlock(value: Record<string, unknown>): boolean {
  const blockType = typeof value.type === 'string' ? value.type.toLowerCase() : '';
  if (
    blockType === 'thinking' ||
    blockType === 'reasoning' ||
    blockType === 'reasoning.text' ||
    blockType === 'reasoning_content' ||
    blockType === 'reasoning_summary' ||
    blockType === 'reasoning_text' ||
    blockType === 'reasoning.summary' ||
    blockType === 'reasoning_summary_text' ||
    blockType === 'redacted_thinking' ||
    blockType.endsWith('reasoning.delta') ||
    blockType.endsWith('thinking.delta') ||
    blockType.endsWith('reasoning_text.delta') ||
    blockType.endsWith('reasoning_summary_text.delta')
  ) {
    return true;
  }

  if (value.thought === true) return true;

  return [
    'thinking',
    'reasoning',
    'reasoning_text',
    'reasoning_content',
    'reasoning_summary',
    'reasoning_summary_text',
    'cot_summary',
  ].some((key) => key in value);
}

function extractVisibleTextFromProviderContent(value: unknown): string {
  if (typeof value === 'string') return value;
  if (Array.isArray(value)) return value.map(extractVisibleTextFromProviderContent).join('');
  if (!isRecord(value)) return '';

  const channel = getChatEventChannel({
    type: typeof value.type === 'string' ? value.type : undefined,
    channel: value.channel,
  });
  if (channel === 'analysis') return '';
  if (isReasoningContentBlock(value)) return '';

  const blockType = typeof value.type === 'string' ? value.type.toLowerCase() : '';
  if (blockType === 'message') {
    return extractVisibleTextFromProviderContent(value.content);
  }
  if (blockType === 'output_text' || blockType === 'text') {
    return typeof value.text === 'string' ? value.text : '';
  }
  if (blockType === 'output_refusal' || blockType === 'refusal') {
    return extractVisibleTextFromProviderContent(value.refusal ?? value.text);
  }

  if (channel === 'final' || channel === 'commentary') {
    const nested = value.text ?? value.content ?? value.refusal;
    const nestedText = extractVisibleTextFromProviderContent(nested);
    if (nestedText) return nestedText;
  }

  if (typeof value.text === 'string') return value.text;
  if ('content' in value) return extractVisibleTextFromProviderContent(value.content);
  return '';
}

// Helper to extract text and attachments from message content
export function parseMessageContent(content: string | ContentPart[]): {
  text: string;
  attachments: ContentPart[];
} {
  if (typeof content === 'string') {
    // Try to parse as JSON content parts (for backward compatibility)
    try {
      const parsed = JSON.parse(content);
      if (Array.isArray(parsed)) {
        if (!isMultimodalContentPartArray(parsed)) {
          return {
            text: extractVisibleTextFromProviderContent(parsed),
            attachments: parsed.filter(isAttachmentContentPart),
          };
        }
        const text = parsed
          .filter((p): p is { type: 'text'; text: string } => p.type === 'text')
          .map((p) => p.text)
          .join('\n');
        const attachments = parsed.filter((p): p is ContentPart => p.type !== 'text');
        return { text, attachments };
      }
      if (isRecord(parsed)) {
        return { text: extractVisibleTextFromProviderContent(parsed), attachments: [] };
      }
    } catch {
      // Not JSON, treat as plain text
    }
    return { text: content, attachments: [] };
  }

  // Already parsed array
  const text = content
    .filter((p): p is { type: 'text'; text: string } => p.type === 'text')
    .map((p) => p.text)
    .join('\n');
  const attachments = content.filter((p): p is ContentPart => p.type !== 'text');
  return { text, attachments };
}

function normalizeChatMessageNavigatorPreviewText(text: string): string {
  return text.replace(/\s+/g, ' ').trim();
}

function getChatMessageNavigatorEntryKey(message: ChatMessage, messageIndex: number): string {
  if (message.message_id) return message.message_id;
  return `legacy-user-message-${messageIndex}:${message.timestamp || 'no-timestamp'}`;
}

function getChatMessageNavigatorAttachmentFallback(attachments: ContentPart[]): string {
  const count = attachments.length;
  return `${count} attachment${count === 1 ? '' : 's'}`;
}

function getChatMessageNavigatorPreview(message: ChatMessage): string {
  const { text, attachments } = parseMessageContent(message.content);
  const normalizedText = normalizeChatMessageNavigatorPreviewText(text);
  if (normalizedText) return normalizedText;
  if (attachments.length > 0) return getChatMessageNavigatorAttachmentFallback(attachments);
  return 'Message';
}

function extractCompactionSummary(content: ChatMessage['content']): string {
  const parsed = parseMessageContent(content);
  let summary = parsed.text.trim();
  let textContent = '';

  try {
    const parsedJson = JSON.parse(summary);
    if (Array.isArray(parsedJson)) {
      for (const item of parsedJson) {
        if (!item || typeof item !== 'object') continue;
        if (item.type === 'text' && item.text) {
          textContent += item.text;
        } else if (item.type === 'content' && item.content) {
          textContent += item.content;
        }
      }
    }
  } catch {
    const textMatch = summary.match(/['"]text['"]: ['"](.+?)['"]/s);
    if (textMatch) {
      textContent = textMatch[1];
    }
  }

  if (textContent) {
    summary = textContent.trim();
  }

  return summary.replace(/\\n/g, '\n');
}

// Component to display message attachments
interface MessageAttachmentsProps {
  attachments: ContentPart[];
  onImageClick?: (url: string) => void;
}

export const MessageAttachments = memo(function MessageAttachments({
  attachments,
  onImageClick,
}: MessageAttachmentsProps) {
  if (attachments.length === 0) return null;

  return (
    <div className="message-attachments">
      {attachments.map((attachment, idx) => {
        if (attachment.type === 'image_url') {
          return (
            <div key={idx} className="message-attachment">
              <img
                src={attachment.image_url.url}
                alt="Attached image"
                className="message-attachment-image"
                onClick={() => onImageClick?.(attachment.image_url.url)}
              />
            </div>
          );
        } else if (attachment.type === 'file') {
          return (
            <div key={idx} className="message-attachment message-attachment-file">
              <FileTypeIcon
                path={attachment.filename}
                className="message-attachment-file-icon"
                size={14}
              />
              <span className="message-attachment-file-name" title={attachment.file_path}>
                {attachment.filename}
              </span>
            </div>
          );
        }
        return null;
      })}
    </div>
  );
});

const ChatTitle = memo(({ title }: { title: string }) => {
  const [displayTitle, setDisplayTitle] = useState(title);
  const previousTitleRef = useRef(title);

  useEffect(() => {
    if (previousTitleRef.current === title) return;

    if (previousTitleRef.current === 'Untitled Chat' && title !== 'Untitled Chat') {
      let i = 0;
      setDisplayTitle('');
      const interval = setInterval(() => {
        i++;
        if (i <= title.length) {
          setDisplayTitle(title.substring(0, i));
        } else {
          clearInterval(interval);
        }
      }, 30);
      previousTitleRef.current = title;
      return () => clearInterval(interval);
    } else {
      setDisplayTitle(title);
      previousTitleRef.current = title;
    }
  }, [title]);

  return <>{displayTitle}</>;
});

// --- Conversation search + archive helpers ----------------------------------
// Per-user preference: how many days back the sidebar shows by default.
// Conversations older than this cutoff are "archived" and lazy-loaded only
// when the user opens the archive modal or types a search query.
const CHAT_ARCHIVE_AGE_DAYS_KEY_PREFIX = 'chat-archive-age-days:';
const CHAT_ARCHIVE_AGE_DAYS_DEFAULT = 30;
const CHAT_ARCHIVE_AGE_PRESET_DAYS = [1, 7, 30, 365] as const;

function normalizeArchiveAgePreset(days: number): number {
  if (!Number.isFinite(days) || days <= 1) return 1;
  if (days <= 7) return 7;
  if (days <= 30) return 30;
  return 365;
}

function getArchiveAgeLabel(days: number): string {
  const normalized = normalizeArchiveAgePreset(days);
  if (normalized === 1) return '1d';
  if (normalized === 7) return '1wk';
  if (normalized === 30) return '1mo';
  return '1yr';
}

function getNextArchiveAgePreset(days: number): number {
  const normalized = normalizeArchiveAgePreset(days);
  const index = CHAT_ARCHIVE_AGE_PRESET_DAYS.indexOf(
    normalized as (typeof CHAT_ARCHIVE_AGE_PRESET_DAYS)[number],
  );
  const nextIndex = index >= 0 ? (index + 1) % CHAT_ARCHIVE_AGE_PRESET_DAYS.length : 0;
  return CHAT_ARCHIVE_AGE_PRESET_DAYS[nextIndex];
}

function getArchiveAgeStorageKey(userId: string): string {
  return `${CHAT_ARCHIVE_AGE_DAYS_KEY_PREFIX}${userId}`;
}

function personalDraftKey(userId: string, conversationId: string): string {
  return `desktop-chat-draft:${encodeURIComponent(userId)}:${encodeURIComponent(conversationId)}`;
}

function composerPayload(text: string, attachments: AttachmentFile[]): string {
  return attachments.length ? JSON.stringify(attachmentsToContentParts(text, attachments)) : text;
}

function readPersonalDraft(key: string): string {
  try {
    return localStorage.getItem(key) ?? '';
  } catch {
    return '';
  }
}

function writePersonalDraft(key: string, text: string) {
  try {
    if (text) localStorage.setItem(key, text);
    else localStorage.removeItem(key);
  } catch {
    // The live composer still works if storage is unavailable or full.
  }
}

function readStoredArchiveAgeDays(userId: string): number {
  try {
    const raw = localStorage.getItem(getArchiveAgeStorageKey(userId));
    if (raw === null) return CHAT_ARCHIVE_AGE_DAYS_DEFAULT;
    const parsed = parseInt(raw, 10);
    if (!Number.isFinite(parsed) || parsed < 0) return CHAT_ARCHIVE_AGE_DAYS_DEFAULT;
    return normalizeArchiveAgePreset(parsed);
  } catch {
    return CHAT_ARCHIVE_AGE_DAYS_DEFAULT;
  }
}

function isConversationOlderThanWindow(conversation: Conversation, daysAgo: number): boolean {
  const cutoffIso = archiveCutoffIso(daysAgo);
  if (!cutoffIso) return false;
  const updatedAtMs = Date.parse(conversation.updated_at);
  const cutoffMs = Date.parse(cutoffIso);
  if (!Number.isFinite(updatedAtMs) || !Number.isFinite(cutoffMs)) {
    return false;
  }
  return updatedAtMs < cutoffMs;
}

type ConversationArchiveCursor = ConversationCursor;

const ARCHIVE_PAGE_SIZE = 50;

function getConversationWorkspaceId(conversation: Conversation): string | null {
  const camelWorkspaceId = (conversation as Conversation & { workspaceId?: string | null })
    .workspaceId;
  return conversation.workspace_id ?? camelWorkspaceId ?? null;
}

function getConversationMessageCount(conversation: Conversation | ConversationSummary): number {
  return (
    conversation.message_count ?? ('messages' in conversation ? conversation.messages.length : 0)
  );
}

function mergeConversationDenialSummary(
  summary: ConversationSummary,
  conversation: Conversation,
): ConversationSummary {
  return {
    ...summary,
    active_task_id: conversation.active_task_id,
    updated_at: conversation.updated_at,
    last_denial_message_id:
      conversation.last_denial_message_id ?? getLatestDenialMessageId(conversation.messages),
  };
}

interface PendingDenialIdentity {
  conversationId: string;
  requestId?: string;
  messageId?: string;
  errorMessage: string;
  errorToken: number;
}

function getTaskCompletionDenialDetail(event: ChatTaskStreamEvent) {
  return (
    getPublicErrorDetail(event.refusal) ??
    getPublicErrorDetail(event.public_detail) ??
    getPublicErrorDetail(event)
  );
}

function messageMatchesPendingDenial(
  message: Pick<ChatMessage, 'message_id' | 'events'>,
  pending: PendingDenialIdentity,
): boolean {
  if (pending.messageId && message.message_id !== pending.messageId) return false;
  if (
    pending.requestId &&
    !message.events?.some(
      (event) =>
        event.type === 'content_protection_denial' && event.request_id === pending.requestId,
    )
  ) {
    return false;
  }
  return Boolean(pending.messageId || pending.requestId);
}

// Best-effort plain-text view of a message for content searching. Mirrors
// what the user sees on screen, but flattens to a single string. Tool I/O
// blobs are intentionally excluded — they're noisy and rarely searchable.
function getConversationSearchText(conversation: Conversation): string {
  const parts: string[] = [conversation.title || ''];
  for (const msg of conversation.messages) {
    try {
      const { text } = parseMessageContent(msg.content);
      if (text) parts.push(text);
    } catch {
      // Ignore message parse failures — we don't want a single bad
      // message to make the whole conversation un-searchable.
    }
  }
  return parts.join('\n');
}

function buildConversationSnippet(
  conversation: Conversation,
  query: string,
  radius = 60,
): string | null {
  const needle = query.trim().toLowerCase();
  if (!needle) return null;
  // Skip if the title alone matches — the title is highlighted separately.
  if ((conversation.title || '').toLowerCase().includes(needle)) return null;
  for (const msg of conversation.messages) {
    let text: string;
    try {
      text = parseMessageContent(msg.content).text;
    } catch {
      continue;
    }
    if (!text) continue;
    const idx = text.toLowerCase().indexOf(needle);
    if (idx === -1) continue;
    const start = Math.max(0, idx - radius);
    const end = Math.min(text.length, idx + needle.length + radius);
    const prefix = start > 0 ? '…' : '';
    const suffix = end < text.length ? '…' : '';
    return `${prefix}${text.slice(start, end).replace(/\s+/g, ' ').trim()}${suffix}`;
  }
  return null;
}

function mapBranchSearchMatchesByConversation(
  matches: ConversationBranchSearchMatch[],
): Record<string, ConversationBranchSearchMatch> {
  const byConversation: Record<string, ConversationBranchSearchMatch> = {};
  for (const match of matches) {
    if (!match.conversation_id || byConversation[match.conversation_id]) continue;
    byConversation[match.conversation_id] = match;
  }
  return byConversation;
}

function getBranchSearchTooltip(match: ConversationBranchSearchMatch): string {
  const branchKindLabel = match.branch_kind ? `${match.branch_kind} branch` : 'branch';
  return `Open match in ${branchKindLabel} anchored near message ${match.branch_point_index + 1}.`;
}

function getBranchSearchLabel(match: ConversationBranchSearchMatch): string {
  const branchKindLabel = match.branch_kind
    ? `${match.branch_kind.charAt(0).toUpperCase()}${match.branch_kind.slice(1)} branch`
    : 'Branch';
  return `${branchKindLabel} at msg ${match.branch_point_index + 1}`;
}

function branchSearchMatchTargetsGroup(
  match: BranchSearchAnchorHint | null,
  group: BranchRenderGroup,
): boolean {
  if (!match) return false;
  return (
    group.sourceBranchPointIndex === match.branchPointIndex ||
    group.branches.some((branch) => branch.id === match.branchId)
  );
}

function useConversationBranchSearchMatches({
  enabled,
  query,
  conversationIds,
}: {
  enabled: boolean;
  query: string;
  conversationIds: string[];
}): Record<string, ConversationBranchSearchMatch> {
  const conversationIdsKey = useMemo(
    () => Array.from(new Set(conversationIds)).sort().join('\u0000'),
    [conversationIds],
  );
  const [matchesByConversationId, setMatchesByConversationId] = useState<
    Record<string, ConversationBranchSearchMatch>
  >({});

  useEffect(() => {
    const controller = new AbortController();
    const trimmedQuery = query.trim();
    const ids = conversationIdsKey.split('\u0000').filter(Boolean);
    if (!enabled || !trimmedQuery || ids.length === 0) {
      setMatchesByConversationId({});
      return () => controller.abort();
    }

    void api
      .searchConversationBranches(ids, trimmedQuery, controller.signal)
      .then((response) => {
        if (controller.signal.aborted) return;
        setMatchesByConversationId(mapBranchSearchMatchesByConversation(response.matches));
      })
      .catch(() => {
        if (controller.signal.aborted) return;
        setMatchesByConversationId({});
      });

    return () => {
      controller.abort();
    };
  }, [enabled, query, conversationIdsKey]);

  return matchesByConversationId;
}

function BranchSearchToggle({ enabled, onToggle }: { enabled: boolean; onToggle: () => void }) {
  const title = enabled ? 'Search includes chat branches' : 'Search chat branches';
  return (
    <button
      type="button"
      className={`chat-search-branch-toggle${enabled ? ' active' : ''}`}
      onClick={onToggle}
      title={title}
      aria-label={title}
      aria-pressed={enabled}
    >
      <GitBranch size={12} />
    </button>
  );
}

const HighlightedText = memo(function HighlightedText({
  text,
  query,
}: {
  text: string;
  query: string;
}) {
  if (!text) return null;
  const needle = query.trim();
  if (!needle) return <>{text}</>;
  const lowerText = text.toLowerCase();
  const lowerNeedle = needle.toLowerCase();
  const segments: ReactNode[] = [];
  let cursor = 0;
  let keyId = 0;
  while (cursor < text.length) {
    const matchIndex = lowerText.indexOf(lowerNeedle, cursor);
    if (matchIndex === -1) {
      segments.push(<span key={`s-${keyId++}`}>{text.slice(cursor)}</span>);
      break;
    }
    if (matchIndex > cursor) {
      segments.push(<span key={`s-${keyId++}`}>{text.slice(cursor, matchIndex)}</span>);
    }
    segments.push(
      <mark key={`m-${keyId++}`} className="chat-search-highlight">
        {text.slice(matchIndex, matchIndex + lowerNeedle.length)}
      </mark>,
    );
    cursor = matchIndex + lowerNeedle.length;
  }
  return <>{segments}</>;
});

export interface WorkspaceBuiltInToolControls {
  builtInTools: UserSpaceAvailableTool[];
  selectedBuiltInToolIds: Set<string>;
  onToggleBuiltInTool: (toolId: string) => void;
  onBulkBuiltInToggle: (selected: boolean) => void;
  saving: boolean;
  readOnly: boolean;
}

export type DesktopProviderError =
  | 'offline'
  | 'credentials'
  | 'quota'
  | 'rate_limited'
  | 'model_unavailable'
  | 'other';

export type DesktopActiveChatModel =
  | { status: 'ready'; modelId: string; modelName: string; provider: Provider }
  | { status: 'checking'; modelId?: string; provider?: Provider }
  | { status: 'unverified'; modelId?: string; provider?: Provider }
  | { status: 'unavailable'; modelId: string; provider?: Provider }
  | null;

function desktopProviderError(error: unknown): DesktopProviderError {
  if (
    error instanceof TypeError ||
    (error instanceof DOMException && error.name === 'NetworkError')
  )
    return 'offline';
  if (!isRecord(error)) return 'other';
  const detail = isRecord(error.error)
    ? error.error
    : isRecord(error.structuredDetail)
      ? error.structuredDetail
      : error;
  const code = detail.reason_code ?? detail.code ?? error.termination_reason ?? error.code;
  switch (code ?? error.status) {
    case 401:
    case 'credentials':
    case 'authentication':
    case 'invalid_api_key':
    case 'authentication_error':
    case 'unauthorized':
      return 'credentials';
    case 429:
    case 'rate_limited':
    case 'rate_limit_exceeded':
      return 'rate_limited';
    case 402:
    case 'payment_required':
    case 'quota':
    case 'insufficient_quota':
      return 'quota';
    case 'model_unavailable':
      return 'model_unavailable';
    case 'offline':
    case 'timeout':
    case 'network_error':
    case 'unavailable':
    case 'connection_error':
      return 'offline';
    default:
      return 'other';
  }
}

interface ChatPanelProps {
  desktop?: boolean;
  desktopRecipient?: string;
  onOpenDesktopTools?: () => void;
  onOpenDesktopIndexer?: () => void;
  onOpenDesktopPairedServers?: (serverId: string) => void;
  desktopRefreshingServerIds?: ReadonlySet<string>;
  desktopServerRefreshErrors?: Readonly<Record<string, string>>;
  onRefreshDesktopPairedServer?: (serverId: string) => void;
  desktopRouteActive?: boolean;
  focusComposerRequest?: number;
  onHasPersistedChatsChange?: (hasChats: boolean) => void;
  currentUser: User;
  desktopLaunchId?: string;
  desktopReconnecting?: boolean;
  pasteShortcut?: string;
  onDesktopProviderError?: (kind: DesktopProviderError | null, provider?: Provider) => void;
  onDesktopActiveModelChange?: (selection: DesktopActiveChatModel) => void;
  needsModel?: boolean;
  onOpenModelSetup?: () => void;
  activeProviderModel?: string | null;
  personalOnly?: boolean;
  debugMode?: boolean;
  initialConversationId?: string | null;
  chatCompactionThresholdPercent?: number;
  chatAutoCompactionThresholdPercent?: number;
  workspaceId?: string;
  workspaceChatState?: WorkspaceChatStateResponse | null;
  workspaceAvailableTools?: UserSpaceAvailableTool[];
  workspaceToolSelectionMode?: UserSpaceToolSelection['mode'];
  workspaceSelectedToolIds?: string[];
  workspaceSelectedToolGroupIds?: string[];
  workspaceToolGroups?: ToolGroupInfo[];
  onRequestEnableWorkspaceTool?: (toolId: string) => void;
  onWorkspaceBuiltInToolsChange?: (controls: WorkspaceBuiltInToolControls | null) => void;
  conversationShareableUserIds?: string[];
  onUserMessageSubmitted?: (message: string) => void | Promise<void>;
  onTaskComplete?: () => void;
  onConversationStateChange?: (hasLive: boolean, hasInterrupted: boolean) => void;
  onActiveConversationChange?: (conversationId: string | null) => void;
  onBranchSwitch?: (
    branchId: string | null,
    associatedSnapshotId: string | null,
  ) => void | Promise<void>;
  onFullscreenChange?: (fullscreen: boolean) => void;
  onOpenWorkspaceFile?: (path: string) => void;
  /**
   * Lets a parent insert a context reference chip at the message composer's
   * current caret position. The chat panel registers its inserter (or null on
   * unmount) so the workspace editor can weave references into the message as
   * the user selects code or clicks file actions.
   */
  onRegisterContextReferenceInserter?: (
    insert: ((reference: ChatContextReference) => void) | null,
  ) => void;
  onContextReferencesChange?: (references: ChatContextReference[]) => void;
  onOpenContextReference?: (reference: ChatContextReference) => void | Promise<void>;
  onMessageSnapshotRestored?: (details?: {
    rolledBackSnapshot?: boolean;
    requiresRuntimeRestart?: boolean;
  }) => void;
  /**
   * Fired by the chat panel whenever something happened that may have
   * created, mutated, or moved the workspace snapshot cursor:
   *   - chat branch creation (auto-snapshot)
   *   - per-message snapshot rollback (delete-with-restore)
   *   - live agent `create_userspace_snapshot` tool calls observed during
   *     a streaming assistant turn
   * The parent decides whether to refresh the snapshots panel.
   */
  onSnapshotsMaybeChanged?: () => void;
  inputBanner?: ReactNode;
  embedded?: boolean;
  readOnly?: boolean;
  readOnlyMessage?: string;
  allowAdminReadOnlyBypass?: boolean;
  onOpenShareModal?: () => void;
  canShareConversation?: boolean;
  onShareConversationAtMessage?: (messageIdx: number) => void;
}

export function ChatPanel({
  desktop = false,
  desktopRecipient,
  onOpenDesktopTools,
  onOpenDesktopIndexer,
  onOpenDesktopPairedServers,
  desktopRefreshingServerIds,
  desktopServerRefreshErrors,
  onRefreshDesktopPairedServer,
  desktopRouteActive = true,
  focusComposerRequest = 0,
  onHasPersistedChatsChange,
  currentUser,
  desktopLaunchId,
  desktopReconnecting = false,
  pasteShortcut = 'Ctrl+V',
  onDesktopProviderError,
  onDesktopActiveModelChange,
  needsModel = false,
  onOpenModelSetup,
  activeProviderModel,
  personalOnly = false,
  debugMode = false,
  initialConversationId,
  chatCompactionThresholdPercent = 80,
  chatAutoCompactionThresholdPercent = 99,
  workspaceId: requestedWorkspaceId,
  workspaceChatState: requestedWorkspaceChatState,
  workspaceAvailableTools,
  workspaceToolSelectionMode,
  workspaceSelectedToolIds,
  workspaceSelectedToolGroupIds,
  workspaceToolGroups,
  onRequestEnableWorkspaceTool,
  onWorkspaceBuiltInToolsChange,
  conversationShareableUserIds,
  onUserMessageSubmitted,
  onTaskComplete,
  onConversationStateChange,
  onActiveConversationChange,
  onBranchSwitch,
  onFullscreenChange,
  onOpenWorkspaceFile,
  onRegisterContextReferenceInserter,
  onContextReferencesChange,
  onOpenContextReference,
  onMessageSnapshotRestored,
  onSnapshotsMaybeChanged,
  inputBanner,
  embedded = false,
  readOnly = false,
  readOnlyMessage,
  allowAdminReadOnlyBypass = false,
  onOpenShareModal,
  canShareConversation: sharingAllowed = false,
  onShareConversationAtMessage,
}: ChatPanelProps) {
  const workspaceId = personalOnly ? undefined : requestedWorkspaceId;
  const workspaceChatState = personalOnly ? undefined : requestedWorkspaceChatState;
  const canShareConversation = !personalOnly && sharingAllowed;
  // Reset child-owned menus and portals without replacing the editor or scroll viewport.
  const floatingSession = useMemo(
    () => ({ key: JSON.stringify([desktopLaunchId, desktopReconnecting]) }),
    [desktopLaunchId, desktopReconnecting],
  );
  const currentFloatingSession = useRef(floatingSession);
  const canOpenFloatingUi = useCallback(
    () => !desktopReconnecting && currentFloatingSession.current === floatingSession,
    [desktopReconnecting, floatingSession],
  );
  const MIN_INPUT_AREA_HEIGHT = 72;
  const INPUT_AREA_COLLAPSE_THRESHOLD = 56;
  const AUTO_COMPACTION_KEEP_RECENT_PAIRS = 4;
  const AUTO_COMPACTION_COMPLETION_WINDOW_MS = 60_000;
  const chatLayoutCookieName = getChatLayoutCookieName(currentUser.id);
  const compactThresholdPercent = clampNumber(chatCompactionThresholdPercent, 1, 100);
  const autoCompactThresholdPercent = clampNumber(chatAutoCompactionThresholdPercent, 1, 100);

  const [toasts, toastActions] = useToast();

  const [conversations, setConversations] = useState<Conversation[]>([]);
  // Summary rows deliberately remain metadata-only; full transcripts are kept
  // exclusively in `conversations`/`activeConversation` after detail loading.
  const [conversationSummaries, setConversationSummaries] = useState<ConversationSummary[]>([]);
  const [standaloneNavigationTick, setStandaloneNavigationTick] = useState(0);
  const [activeConversation, setActiveConversation] = useState<Conversation | null>(null);
  const hasVisiblePersistedChats = useMemo(
    () =>
      conversationSummaries.some(
        (summary) => summary.message_count > 0 || summary.active_task_id !== null,
      ) ||
      (activeConversation !== null &&
        (activeConversation.messages.length > 0 || activeConversation.active_task_id !== null)),
    [conversationSummaries, activeConversation],
  );
  const [hasArchivedPersistedChats, setHasArchivedPersistedChats] = useState(false);
  const shouldProbeArchivedChats =
    onHasPersistedChatsChange !== undefined &&
    !workspaceId &&
    needsModel &&
    !hasVisiblePersistedChats;
  useEffect(() => {
    setHasArchivedPersistedChats(false);
    if (!shouldProbeArchivedChats) return;
    const controller = new AbortController();
    const probeArchivedChats = async () => {
      let cursor: ConversationArchiveCursor | null = null;
      let more = true;
      try {
        while (more) {
          const page = await api.listConversationSummaries(
            undefined,
            {
              limit: ARCHIVE_PAGE_SIZE,
              owner_scope: 'self',
              cursorUpdatedAt: cursor?.cursorUpdatedAt ?? null,
              cursorId: cursor?.cursorId ?? null,
            },
            controller.signal,
          );
          if (
            page.some((summary) => summary.message_count > 0 || summary.active_task_id !== null)
          ) {
            setHasArchivedPersistedChats(true);
            return;
          }
          cursor = cursorFromLastRow(page[page.length - 1]);
          more = hasMorePages(page, ARCHIVE_PAGE_SIZE) && cursor !== null;
        }
      } catch {
        // Archive probing is best-effort: keep the flag false on abort or fetch errors.
      }
    };
    void probeArchivedChats();
    return () => controller.abort();
  }, [shouldProbeArchivedChats, standaloneNavigationTick]);
  useEffect(() => {
    if (workspaceId || !personalOnly) return;
    const refreshAfterImport = () => setStandaloneNavigationTick((tick) => tick + 1);
    window.addEventListener('ragtime-desktop-chats-imported', refreshAfterImport);
    return () => window.removeEventListener('ragtime-desktop-chats-imported', refreshAfterImport);
  }, [personalOnly, workspaceId]);
  const hasPersistedChats = hasVisiblePersistedChats || hasArchivedPersistedChats;
  useEffect(() => {
    onHasPersistedChatsChange?.(hasPersistedChats);
  }, [hasPersistedChats, onHasPersistedChatsChange]);
  const [standaloneSelectedId, setStandaloneSelectedId] = useState<string | null>(
    initialConversationId?.trim() || null,
  );
  const [partialOptimisticEntries, setPartialOptimisticEntries] = useState<
    Array<{ conversationId: string; entry: ConversationWindowEntry }>
  >([]);
  const standaloneSelectedIdRef = useRef<string | null>(standaloneSelectedId);
  const standaloneWindow = useConversationWindow({
    conversationId: workspaceId ? null : standaloneSelectedId,
    enabled: !workspaceId,
  });
  const standaloneWindowRevision = standaloneWindow.revision;
  const updateStandaloneMetadata = standaloneWindow.updateMetadata;
  const loadStandaloneWindowMessage = standaloneWindow.loadMessage;
  const [expandedSubagentParents, setExpandedSubagentParents] = useState<Record<string, boolean>>(
    {},
  );
  const expandedSubagentParentsRef = useRef<Record<string, boolean>>({});
  const [subagentConversationsByParent, setSubagentConversationsByParent] = useState<
    Record<string, Conversation[]>
  >({});
  const [subagentLoadErrorsByParent, setSubagentLoadErrorsByParent] = useState<
    Record<string, string | null>
  >({});
  const [isConversationSwitchLoading, setIsConversationSwitchLoading] = useState(false);
  const [isCreatingFreshConversation, setIsCreatingFreshConversation] = useState(false);
  const [messageSegments, setMessageSegments] = useState<RichChatSegment[]>(EMPTY_RICH_SEGMENTS);
  // Mirror of the composer document for synchronous read access in imperative
  // handlers (e.g. deciding insert-vs-merge before React commits state).
  const messageSegmentsRef = useRef<RichChatSegment[]>(EMPTY_RICH_SEGMENTS);
  const [attachments, setAttachments] = useState<AttachmentFile[]>([]);
  const [queueItemErrors, setQueueItemErrors] = useState<Record<string, string>>({});
  const [isQueueing, setIsQueueing] = useState(false);
  const isQueueingRef = useRef(false);
  const attachmentsRef = useRef<AttachmentFile[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [deleteMessageError, setDeleteMessageError] = useState<string | null>(null);
  // Tracks which conversation the active stream belongs to so streaming output
  // is never rendered under a different conversation after the user switches chats.
  const [streamingConversationId, setStreamingConversationId] = useState<string | null>(null);
  const [isCompacting, setIsCompacting] = useState(false);
  const [compactingConversationId, setCompactingConversationId] = useState<string | null>(null);
  const [queuedCompactionMessage, setQueuedCompactionMessage] =
    useState<QueuedCompactionMessage | null>(null);
  const [compactionReviewMarker, setCompactionReviewMarker] =
    useState<CompactionReviewMarker | null>(null);
  const [retryingCompactionMarker, setRetryingCompactionMarker] = useState<{
    conversationId: string;
    messageId?: string;
    messageIndex: number;
  } | null>(null);
  const [isEditingCompactionReview, setIsEditingCompactionReview] = useState(false);
  const [compactionReviewDraft, setCompactionReviewDraft] = useState('');
  const [compactionReviewError, setCompactionReviewError] = useState<string | null>(null);
  const [isSavingCompactionReview, setIsSavingCompactionReview] = useState(false);
  const [compactionReviewOriginalSummary, setCompactionReviewOriginalSummary] =
    useState<string>('');

  const [streamingContent, setStreamingContent] = useState('');
  const [streamingEvents, setStreamingEvents] = useState<StreamingRenderEvent[]>([]);
  const [activeSubagentRuns, setActiveSubagentRuns] = useState<SubAgentRunInfo[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [, setDenialSeenVersion] = useState(0);
  const [pendingDenials, setPendingDenials] = useState(
    () => new Map<string, PendingDenialIdentity>(),
  );
  const pendingDenialsRef = useRef(new Map<string, PendingDenialIdentity>());
  const denialErrorTokenRef = useRef(0);
  const activeDenialErrorRef = useRef<PendingDenialIdentity | null>(null);
  const [showSidebar, setShowSidebar] = useState(!embedded);
  const [compactDesktop, setCompactDesktop] = useState(
    () =>
      desktop &&
      typeof window !== 'undefined' &&
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(max-width: 768px)').matches,
  );
  const [drawerOpen, setDrawerOpen] = useState(false);
  const drawerRef = useRef<HTMLDivElement>(null);
  const sidebarToggleRef = useRef<HTMLButtonElement>(null);
  const visibleSidebar = compactDesktop ? drawerOpen : showSidebar;
  const dismissDrawer = () => {
    setDrawerOpen(false);
    sidebarToggleRef.current?.focus();
  };
  const [sidebarWidth, setSidebarWidth] = useState(280);
  const [inputAreaHeight, setInputAreaHeight] = useState(MIN_INPUT_AREA_HEIGHT);
  const [isInputAreaCollapsed, setIsInputAreaCollapsed] = useState(false);
  const [isMessagesCollapsed, setIsMessagesCollapsed] = useState(false);
  const [isManualResize, setIsManualResize] = useState(false);
  const [isComposeMode, setIsComposeMode] = useState(false);
  const [autoResizeState, setAutoResizeState] = useState<'growing' | 'shrinking' | null>(null);
  const [editingTitle, setEditingTitle] = useState<string | null>(null);
  // Separate state for the chat-header rename input so its `autoFocus` does not
  // steal focus from the sidebar rename input when both would otherwise mount
  // simultaneously for the active conversation.
  const [editingHeaderTitle, setEditingHeaderTitle] = useState<string | null>(null);
  const [titleInput, setTitleInput] = useState('');
  const [editingMessageIdx, setEditingMessageIdx] = useState<number | null>(null);
  const [editMessageSegments, setEditMessageSegments] =
    useState<RichChatSegment[]>(EMPTY_RICH_SEGMENTS);
  const editMessageSegmentsRef = useRef<RichChatSegment[]>(EMPTY_RICH_SEGMENTS);
  const editRichInputRef = useRef<RichChatInputHandle>(null);
  // Which composer most recently held focus, so editor selections and file
  // actions insert reference chips into the box the user is actually using.
  const activeComposerRef = useRef<'main' | 'edit'>('main');
  const [editMessageAttachments, setEditMessageAttachments] = useState<AttachmentFile[]>([]);
  const [isSubmittingEdit, setIsSubmittingEdit] = useState(false);
  const [replayingMessageIdx, setReplayingMessageIdx] = useState<number | null>(null);
  const isReplayPendingRef = useRef(false);
  const [isReplayPending, setIsReplayPending] = useState(false);
  const [hitMaxIterations, setHitMaxIterations] = useState(false);

  useEffect(() => {
    const onStorage = () => {
      invalidateDenialNoticeSeen(currentUser.id);
      setDenialSeenVersion((version) => version + 1);
    };
    window.addEventListener('storage', onStorage);
    return () => window.removeEventListener('storage', onStorage);
  }, [currentUser.id]);

  const trackPendingDenial = useCallback(
    (
      conversationId: string,
      detail: ReturnType<typeof getPublicErrorDetail>,
      errorMessage: string,
      showBanner: boolean,
    ): PendingDenialIdentity | null => {
      if (!detail?.request_id && !detail?.denial_message_id) return null;
      const existing = pendingDenialsRef.current.get(conversationId);
      const sameIdentity =
        existing &&
        (!detail.request_id || existing.requestId === detail.request_id) &&
        (!detail.denial_message_id || existing.messageId === detail.denial_message_id);
      const pending: PendingDenialIdentity = sameIdentity
        ? existing
        : {
            conversationId,
            requestId: detail.request_id || undefined,
            messageId: detail.denial_message_id,
            errorMessage,
            errorToken: ++denialErrorTokenRef.current,
          };
      if (!sameIdentity) {
        pendingDenialsRef.current.set(conversationId, pending);
        setPendingDenials(new Map(pendingDenialsRef.current));
      }
      if (showBanner) {
        activeDenialErrorRef.current = pending;
        setError(errorMessage);
      }
      return pending;
    },
    [],
  );

  useEffect(() => {
    const activeDenialError = activeDenialErrorRef.current;
    if (activeDenialError && error !== activeDenialError.errorMessage) {
      activeDenialErrorRef.current = null;
    }
  }, [error]);

  // Chat branching state
  const [branchPoints, setBranchPoints] = useState<ConversationBranchPointInfo[]>([]);
  const [branchSwitching, setBranchSwitching] = useState(false);
  const [branchSelections, setBranchSelections] = useState<Record<string, string>>({});
  const [branchSearchAnchorHint, setBranchSearchAnchorHint] =
    useState<BranchSearchAnchorHint | null>(null);
  const [chatKeywordFocusHint, setChatKeywordFocusHint] = useState<ChatKeywordFocusHint | null>(
    null,
  );
  // In-chat find state — browser-like find scoped to the rendered messages
  // of the active conversation. Independent from the sidebar/workspace
  // search above so the global search experience is unaffected.
  const [inChatSearchOpen, setInChatSearchOpen] = useState(false);
  const [inChatSearchQuery, setInChatSearchQuery] = useState('');
  const [debouncedInChatSearchQuery, setDebouncedInChatSearchQuery] = useState('');
  const [inChatSearchMatchCase, setInChatSearchMatchCase] = useState(false);
  const [inChatSearchWholeWord, setInChatSearchWholeWord] = useState(false);
  const [inChatSearchIncludeBranches, setInChatSearchIncludeBranches] = useState(false);
  const [inChatSearchActiveIndex, setInChatSearchActiveIndex] = useState(0);
  const [inChatSearchTotal, setInChatSearchTotal] = useState(0);
  const [inChatSearchRunning, setInChatSearchRunning] = useState(false);
  const [inChatSearchFloating, setInChatSearchFloating] = useState(false);
  const [inChatSearchBranchMatches, setInChatSearchBranchMatches] = useState<
    ConversationBranchSearchMatch[]
  >([]);
  const [inChatSearchBranchIndex, setInChatSearchBranchIndex] = useState(0);
  const [inChatSearchActiveSource, setInChatSearchActiveSource] = useState<'visible' | 'branch'>(
    'visible',
  );
  const [inChatSearchInlineSize, setInChatSearchInlineSize] = useState<{
    width: number;
    height: number;
  } | null>(null);
  const inChatSearchInputRef = useRef<HTMLTextAreaElement | null>(null);
  const inChatSearchMarksRef = useRef<InChatSearchMatchTarget[]>([]);
  const inChatSearchActiveIndexRef = useRef(0);
  const previouslyActiveInChatMarkRef = useRef<InChatSearchMatchTarget | null>(null);
  const branchSearchPreviewRestoreRef = useRef<BranchSearchPreviewRestore | null>(null);
  const [copiedMessageIdx, setCopiedMessageIdx] = useState<number | null>(null);
  const [pendingDeleteIdx, setPendingDeleteIdx] = useState<number | null>(null);
  const autoCompactionTriggerKeyRef = useRef<string | null>(null);
  const activeConversationId = workspaceId
    ? (activeConversation?.id ?? null)
    : standaloneSelectedId;
  const draftKey =
    personalOnly && activeConversationId
      ? personalDraftKey(currentUser.id, activeConversationId)
      : null;
  const activeDraftKey = useRef<string | null>(null);
  const [unconfirmedDraft, setUnconfirmedDraft] = useState<string | null>(null);
  const deliveryWarning =
    draftKey && unconfirmedDraft === draftKey ? 'desktop-chat-delivery-warning' : undefined;
  const markDeliveryUnconfirmed = useCallback((key: string) => {
    writePersonalDraft(`unconfirmed:${key}`, '1');
    if (activeDraftKey.current === key) setUnconfirmedDraft(key);
  }, []);
  const clearDeliveryWarning = useCallback((key: string) => {
    writePersonalDraft(`unconfirmed:${key}`, '');
    setUnconfirmedDraft((current) => (current === key ? null : current));
  }, []);
  useLayoutEffect(() => {
    if (activeDraftKey.current === draftKey) return;
    activeDraftKey.current = draftKey;
    setUnconfirmedDraft(draftKey && readPersonalDraft(`unconfirmed:${draftKey}`) ? draftKey : null);
    setMessageSegments(
      draftKey ? plainTextToSegments(readPersonalDraft(draftKey)) : EMPTY_RICH_SEGMENTS,
    );
    setAttachments([]);
  }, [draftKey]);

  const clearSubmittedDraft = useCallback(
    (key: string, segments: RichChatSegment[]) => {
      const submitted = segmentsToPlainText(segments);
      if (readPersonalDraft(key) !== submitted) return;
      writePersonalDraft(key, '');
      clearDeliveryWarning(key);
      if (
        activeDraftKey.current === key &&
        segmentsToPlainText(messageSegmentsRef.current) === submitted
      ) {
        setMessageSegments(EMPTY_RICH_SEGMENTS);
      }
    },
    [clearDeliveryWarning],
  );

  useEffect(() => {
    standaloneSelectedIdRef.current = standaloneSelectedId;
  }, [standaloneSelectedId]);
  const ensureFullActiveConversation = useCallback(async (): Promise<Conversation> => {
    const selectedId = workspaceId ? (activeConversation?.id ?? null) : standaloneSelectedId;
    if (!selectedId) throw new Error('No conversation selected');
    if (activeConversation?.id === selectedId) return activeConversation;
    const conversation = await standaloneWindow.ensureFullConversation();
    // The selection can change while the full-detail request is in flight.  Do
    // not let a stale closure adopt that transcript into the newly selected chat.
    if (conversation.id !== selectedId || standaloneSelectedIdRef.current !== selectedId) {
      throw new Error('Conversation selection changed');
    }
    setActiveConversation(conversation);
    setConversations((current) => {
      const existing = current.some((item) => item.id === conversation.id);
      return existing
        ? current.map((item) => (item.id === conversation.id ? conversation : item))
        : [conversation, ...current];
    });
    return conversation;
  }, [activeConversation, standaloneSelectedId, standaloneWindow, workspaceId]);
  const activeConversationMetadata = useMemo<ConversationWindowMetadata | null>(() => {
    if (workspaceId) return activeConversation;
    if (activeConversation?.id === standaloneSelectedId) return activeConversation;
    return standaloneWindow.metadata;
  }, [activeConversation, standaloneSelectedId, standaloneWindow.metadata, workspaceId]);
  const conversationQueue = useConversationMessageQueue(
    activeConversationMetadata?.id ?? null,
    workspaceId,
  );
  const queueRefetch = conversationQueue.refetch;
  const visibleMessageEntries = useMemo<ConversationWindowEntry[]>(() => {
    if (activeConversation && activeConversation.id === activeConversationMetadata?.id) {
      return activeConversation.messages.map((message, index) => ({
        index,
        key: windowEntryKey(message, index),
        state: 'ready' as const,
        message,
        preview: null,
      }));
    }
    const optimistic = partialOptimisticEntries
      .filter((item) => item.conversationId === activeConversationMetadata?.id)
      .map((item) => item.entry);
    return [...standaloneWindow.entries, ...optimistic].sort(
      (left, right) => left.index - right.index,
    );
  }, [
    activeConversation,
    activeConversationMetadata?.id,
    partialOptimisticEntries,
    standaloneWindow.entries,
  ]);
  useEffect(() => {
    const conversationId = activeConversationMetadata?.id ?? activeConversationId;
    if (!conversationId) return;
    const pending = pendingDenials.get(conversationId);
    if (!pending) return;
    const noticeLoaded = visibleMessageEntries.some((entry) => {
      if (entry.state === 'ready') return messageMatchesPendingDenial(entry.message, pending);
      const previewMessage = {
        message_id: entry.preview.message_id ?? undefined,
        events: entry.preview.events ?? undefined,
      };
      return messageMatchesPendingDenial(previewMessage, pending);
    });
    if (!noticeLoaded) return;

    if (pendingDenialsRef.current.get(conversationId)?.errorToken === pending.errorToken) {
      pendingDenialsRef.current.delete(conversationId);
      setPendingDenials(new Map(pendingDenialsRef.current));
    }
    const activeError = activeDenialErrorRef.current;
    if (
      activeError?.conversationId === conversationId &&
      activeError.errorToken === pending.errorToken &&
      error === activeError.errorMessage
    ) {
      activeDenialErrorRef.current = null;
      setError(null);
      setIsConnectionError(false);
    }
  }, [
    activeConversationId,
    activeConversationMetadata?.id,
    error,
    pendingDenials,
    visibleMessageEntries,
  ]);

  const latestVisibleDenialMessageId = useMemo(() => {
    const readyMessages = visibleMessageEntries.flatMap((entry) =>
      entry.state === 'ready' ? [entry.message] : [],
    );
    return (
      activeConversationMetadata?.last_denial_message_id ?? getLatestDenialMessageId(readyMessages)
    );
  }, [activeConversationMetadata?.last_denial_message_id, visibleMessageEntries]);

  const handleDenialNoticeVisible = useCallback(
    (messageId: string) => {
      const conversationId = activeConversationMetadata?.id ?? activeConversationId;
      const selectedId = workspaceId
        ? (activeConversationRef.current?.id ?? null)
        : activeConversationId;
      if (
        currentUser.id === 'anonymous' ||
        !conversationId ||
        selectedId !== conversationId ||
        document.visibilityState !== 'visible' ||
        messageId !== latestVisibleDenialMessageId ||
        getDenialNoticeSeenId(currentUser.id, conversationId) === messageId
      ) {
        return;
      }

      markDenialNoticeSeen(currentUser.id, conversationId, messageId);
      setDenialSeenVersion((version) => version + 1);
    },
    [
      activeConversationMetadata?.id,
      activeConversationId,
      currentUser.id,
      latestVisibleDenialMessageId,
      workspaceId,
    ],
  );
  // Render metadata is deliberately not a partial Conversation.  Transcript
  // rows come exclusively from visibleMessageEntries; history actions hydrate
  // via ensureFullActiveConversation before touching positional data.
  const renderedConversation = activeConversationMetadata;
  // Tool configuration is metadata-only. Do not fetch an entire transcript just
  // to make the selected conversation's controls usable.
  const conversationForTools = activeConversation ?? activeConversationMetadata;
  const desktopChatTools = useDesktopChatTools(
    desktop ? (conversationForTools?.id ?? null) : null,
    desktop ? desktopLaunchId : null,
  );
  const persistedUserMessageEntries = useMemo<ChatMessageNavigationEntry[]>(() => {
    if (!activeConversationMetadata) return [];
    const hasPendingTailUserMessage =
      (Boolean(activeConversationMetadata.active_task_id) ||
        (isStreaming && streamingConversationId === activeConversationMetadata.id)) &&
      visibleMessageEntries.length > 0;

    return visibleMessageEntries.flatMap((entry, visibleIndex) => {
      if (entry.state !== 'ready') return [];
      const message = entry.message;
      const messageIndex = entry.index;
      if (message.role !== 'user') return [];
      const isPendingTailUserMessage =
        hasPendingTailUserMessage &&
        visibleIndex === visibleMessageEntries.length - 1 &&
        !message.message_id;
      if (isPendingTailUserMessage) return [];
      return [
        {
          key: getChatMessageNavigatorEntryKey(message, messageIndex),
          messageIndex,
          preview: getChatMessageNavigatorPreview(message),
        },
      ];
    });
  }, [activeConversationMetadata, isStreaming, streamingConversationId, visibleMessageEntries]);
  const hasMessageNavigationGutter =
    !isConversationSwitchLoading &&
    !isCreatingFreshConversation &&
    visibleMessageEntries.some((entry) => entry.state === 'ready' && entry.message.role === 'user');
  const persistedUserMessageEntriesRef = useRef<ChatMessageNavigationEntry[]>([]);
  const [activeUserMessageNavigationKey, setActiveUserMessageNavigationKey] = useState<
    string | null
  >(null);
  const branchGroupsByIndex = useMemo(() => {
    const messageCount =
      activeConversation && activeConversation.id === activeConversationMetadata?.id
        ? activeConversation.messages.length
        : standaloneWindow.totalMessageCount;
    const grouped = new Map<number, BranchRenderGroup[]>();

    for (const point of branchPoints) {
      const groupsForPoint = new Map<number, ConversationBranchSummary[]>();
      for (const branch of point.branches) {
        // Skip branches whose anchor message no longer exists in the current
        // (possibly optimistically truncated) message list. Use the branch-kind
        // specific target here so delete branches at the first removed message
        // can still attach to the previous surviving row.
        const anchorTarget = getConversationBranchAnchorTargetIndex(
          point.branch_point_index,
          branch.branch_kind,
        );
        if (anchorTarget < 0 || anchorTarget >= messageCount) continue;

        const anchorIndex = getConversationBranchAnchorIndex(
          point.branch_point_index,
          branch.branch_kind,
          messageCount,
        );
        const existing = groupsForPoint.get(anchorIndex);
        if (existing) {
          existing.push(branch);
        } else {
          groupsForPoint.set(anchorIndex, [branch]);
        }
      }

      for (const [anchorIndex, branches] of groupsForPoint.entries()) {
        const next = grouped.get(anchorIndex) ?? [];
        next.push({
          anchorIndex,
          selectionKey: getConversationBranchSelectionKey(point.branch_point_index, anchorIndex),
          sourceBranchPointIndex: point.branch_point_index,
          branches,
        });
        grouped.set(anchorIndex, next);
      }
    }

    for (const groups of grouped.values()) {
      groups.sort((left, right) => left.sourceBranchPointIndex - right.sourceBranchPointIndex);
    }

    return grouped;
  }, [
    activeConversation,
    activeConversationMetadata?.id,
    branchPoints,
    standaloneWindow.totalMessageCount,
  ]);
  const branchesById = useMemo(
    () =>
      new Map(
        branchPoints.flatMap((point) =>
          point.branches.map((branch) => [branch.id, branch] as const),
        ),
      ),
    [branchPoints],
  );

  useEffect(() => {
    if (
      !activeConversation ||
      !compactionReviewMarker ||
      isEditingCompactionReview ||
      isSavingCompactionReview
    )
      return;

    let nextIndex: number | null = null;
    if (compactionReviewMarker.messageId) {
      const foundIndex = activeConversation.messages.findIndex(
        (message) => message.message_id === compactionReviewMarker.messageId,
      );
      nextIndex = foundIndex >= 0 ? foundIndex : null;
    }
    if (
      nextIndex === null &&
      compactionReviewMarker.messageIndex >= 0 &&
      compactionReviewMarker.messageIndex < activeConversation.messages.length
    ) {
      nextIndex = compactionReviewMarker.messageIndex;
    }
    if (nextIndex === null) return;

    const message = activeConversation.messages[nextIndex];
    if (message.role !== 'compaction') return;

    const nextSummary = extractCompactionSummary(message.content);
    if (
      nextSummary === compactionReviewMarker.summary &&
      nextIndex === compactionReviewMarker.messageIndex &&
      message.message_id === compactionReviewMarker.messageId &&
      message.timestamp === compactionReviewMarker.timestamp
    ) {
      return;
    }

    setCompactionReviewMarker({
      messageIndex: nextIndex,
      messageId: message.message_id,
      summary: nextSummary,
      timestamp: message.timestamp,
    });
    setCompactionReviewDraft(nextSummary);
    setCompactionReviewOriginalSummary(nextSummary);
    setCompactionReviewError(null);
  }, [
    activeConversation,
    compactionReviewMarker,
    isEditingCompactionReview,
    isSavingCompactionReview,
  ]);

  useEffect(() => {
    if (!branchSearchAnchorHint || activeConversationId !== branchSearchAnchorHint.conversationId)
      return;
    const anchor = document.querySelector<HTMLElement>('.chat-branch-nav-search-highlight');
    if (!anchor) return;

    const frameId = window.requestAnimationFrame(() => {
      anchor.scrollIntoView({ behavior: 'smooth', block: 'center' });
    });
    const timeoutId = window.setTimeout(() => {
      setBranchSearchAnchorHint((current) =>
        current?.conversationId === branchSearchAnchorHint.conversationId &&
        current.branchId === branchSearchAnchorHint.branchId
          ? null
          : current,
      );
    }, 5000);

    return () => {
      window.cancelAnimationFrame(frameId);
      window.clearTimeout(timeoutId);
    };
  }, [activeConversationId, branchGroupsByIndex, branchSearchAnchorHint]);

  useEffect(() => {
    persistedUserMessageEntriesRef.current = persistedUserMessageEntries;
  }, [persistedUserMessageEntries]);

  const scheduleUserMessageNavigationActiveKeyUpdate = useCallback(() => {
    if (navigatorScrollFrameRef.current !== null) {
      return;
    }

    navigatorScrollFrameRef.current = window.requestAnimationFrame(() => {
      navigatorScrollFrameRef.current = null;
      const messagesRoot = chatMessagesRef.current;
      if (!messagesRoot || persistedUserMessageEntriesRef.current.length === 0) {
        pendingUserMessageNavigationTargetRef.current = null;
        setActiveUserMessageNavigationKey(null);
        return;
      }

      const pendingTarget = pendingUserMessageNavigationTargetRef.current;
      if (pendingTarget) {
        if (Math.abs(messagesRoot.scrollTop - pendingTarget.scrollTop) <= 1) {
          pendingUserMessageNavigationTargetRef.current = null;
        }
        setActiveUserMessageNavigationKey(pendingTarget.key);
        return;
      }

      const rootRect = messagesRoot.getBoundingClientRect();
      const focusLine = rootRect.top + rootRect.height * 0.25;
      const isAtBottom =
        messagesRoot.scrollHeight - messagesRoot.scrollTop - messagesRoot.clientHeight < 50;
      if (isAtBottom) {
        setActiveUserMessageNavigationKey(
          persistedUserMessageEntriesRef.current[persistedUserMessageEntriesRef.current.length - 1]
            ?.key ?? null,
        );
        return;
      }
      let nextActiveKey: string | null = null;

      for (const entry of persistedUserMessageEntriesRef.current) {
        const wrapper = userMessageWrapperElementsRef.current.get(entry.key);
        if (!wrapper) continue;
        const wrapperRect = wrapper.getBoundingClientRect();
        if (wrapperRect.top <= focusLine) {
          nextActiveKey = entry.key;
          continue;
        }
        if (nextActiveKey === null) {
          nextActiveKey = entry.key;
        }
        break;
      }

      setActiveUserMessageNavigationKey(
        nextActiveKey ?? persistedUserMessageEntriesRef.current[0]?.key ?? null,
      );
    });
  }, []);

  const getUserMessageWrapperRef = useCallback((entryKey: string) => {
    const existing = userMessageWrapperRefCallbacksRef.current.get(entryKey);
    if (existing) return existing;

    const callback = (element: HTMLDivElement | null) => {
      if (element) {
        userMessageWrapperElementsRef.current.set(entryKey, element);
      } else {
        userMessageWrapperElementsRef.current.delete(entryKey);
      }
    };
    userMessageWrapperRefCallbacksRef.current.set(entryKey, callback);
    return callback;
  }, []);

  const handleNavigateToUserMessage = useCallback((entry: ChatMessageNavigationEntry) => {
    const currentEntry = persistedUserMessageEntriesRef.current.find(
      (item) => item.key === entry.key,
    );
    if (!currentEntry) return;

    const wrapper = userMessageWrapperElementsRef.current.get(currentEntry.key);
    const messagesRoot = chatMessagesRef.current;
    if (!wrapper || !messagesRoot) return;

    shouldAutoScrollRef.current = false;
    setActiveUserMessageNavigationKey(currentEntry.key);
    const rootRect = messagesRoot.getBoundingClientRect();
    const wrapperRect = wrapper.getBoundingClientRect();
    const maxScrollTop = Math.max(0, messagesRoot.scrollHeight - messagesRoot.clientHeight);
    const targetScrollTop = clampNumber(
      messagesRoot.scrollTop + wrapperRect.top - rootRect.top - rootRect.height * 0.25,
      0,
      maxScrollTop,
    );
    pendingUserMessageNavigationTargetRef.current = {
      key: currentEntry.key,
      scrollTop: targetScrollTop,
    };
    messagesRoot.scrollTo({
      top: targetScrollTop,
      behavior: 'smooth',
    });
  }, []);

  const clearPendingUserMessageNavigationTarget = useCallback(() => {
    pendingUserMessageNavigationTargetRef.current = null;
  }, []);

  useEffect(() => {
    if (!chatKeywordFocusHint || activeConversationId !== chatKeywordFocusHint.conversationId)
      return;
    const messagesRoot = chatMessagesRef.current;
    if (!messagesRoot) return;

    let cancelled = false;
    let retryTimeoutId: number | null = null;
    let clearTimeoutId: number | null = null;
    let cleanupHighlight: (() => void) | null = null;

    const tryHighlight = (attempt = 0) => {
      if (cancelled) return;

      const messageWrappers = Array.from(
        messagesRoot.querySelectorAll<HTMLElement>('.chat-branch-wrapper'),
      );
      const branchAnchor = chatKeywordFocusHint.preferBranchAnchor
        ? messagesRoot.querySelector<HTMLElement>('.chat-branch-nav-search-highlight')
        : null;

      if (chatKeywordFocusHint.preferBranchAnchor && !branchAnchor) {
        if (attempt < 20) {
          retryTimeoutId = window.setTimeout(() => tryHighlight(attempt + 1), 120);
        }
        return;
      }

      let candidateContainers = messageWrappers;
      if (branchAnchor) {
        const branchWrapper = branchAnchor.closest<HTMLElement>('.chat-branch-wrapper');
        const branchWrapperIndex = branchWrapper ? messageWrappers.indexOf(branchWrapper) : -1;
        if (branchWrapperIndex >= 0) {
          candidateContainers = messageWrappers.slice(branchWrapperIndex);
        }
      }

      const wrapped =
        wrapFirstMatchingText(candidateContainers, chatKeywordFocusHint.query) ||
        (branchAnchor ? wrapFirstMatchingText(messageWrappers, chatKeywordFocusHint.query) : null);

      if (!wrapped) {
        if (attempt < 20) {
          retryTimeoutId = window.setTimeout(() => tryHighlight(attempt + 1), 120);
        }
        return;
      }

      cleanupHighlight = wrapped.unwrap;
      wrapped.highlight.scrollIntoView({ behavior: 'smooth', block: 'center' });
      clearTimeoutId = window.setTimeout(() => {
        cleanupHighlight?.();
        cleanupHighlight = null;
        setChatKeywordFocusHint((current) =>
          current?.token === chatKeywordFocusHint.token ? null : current,
        );
      }, 5000);
    };

    retryTimeoutId = window.setTimeout(() => tryHighlight(), 0);

    return () => {
      cancelled = true;
      if (retryTimeoutId !== null) {
        window.clearTimeout(retryTimeoutId);
      }
      if (clearTimeoutId !== null) {
        window.clearTimeout(clearTimeoutId);
      }
      cleanupHighlight?.();
    };
  }, [activeConversationId, chatKeywordFocusHint]);

  useEffect(() => {
    if (!inChatSearchOpen || !inChatSearchQuery.trim()) {
      setDebouncedInChatSearchQuery('');
      return;
    }

    const timeoutId = window.setTimeout(() => {
      setDebouncedInChatSearchQuery(inChatSearchQuery);
    }, IN_CHAT_SEARCH_DEBOUNCE_MS);
    return () => window.clearTimeout(timeoutId);
  }, [inChatSearchOpen, inChatSearchQuery]);

  // In-chat find: recompute highlights when query/options/active conversation
  // change, or when streaming/branch updates rerender the messages tree.
  const inChatSearchTrimmedQuery = debouncedInChatSearchQuery.trim();
  const activeInChatSearchOptions = useMemo<InChatSearchOptions>(
    () => ({
      matchCase: inChatSearchMatchCase,
      wholeWord: inChatSearchWholeWord,
    }),
    [inChatSearchMatchCase, inChatSearchWholeWord],
  );
  useEffect(() => {
    const root = chatMessagesRef.current;
    if (!root) return;

    const reset = () => {
      clearInChatSearchActiveHighlight(previouslyActiveInChatMarkRef.current);
      clearInChatSearchHighlights(root);
      inChatSearchMarksRef.current = [];
      previouslyActiveInChatMarkRef.current = null;
      setInChatSearchRunning(false);
      setInChatSearchTotal(0);
    };

    if (!inChatSearchOpen || !inChatSearchTrimmedQuery) {
      reset();
      return;
    }
    const regex = buildInChatSearchRegex(inChatSearchTrimmedQuery, activeInChatSearchOptions);
    if (!regex) {
      reset();
      return;
    }

    let cancelled = false;
    setInChatSearchRunning(true);

    const run = async () => {
      clearInChatSearchActiveHighlight(previouslyActiveInChatMarkRef.current);
      clearInChatSearchHighlights(root);
      inChatSearchMarksRef.current = [];
      previouslyActiveInChatMarkRef.current = null;
      setInChatSearchTotal(0);

      const marks = await applyInChatSearchHighlights(root, regex, {
        shouldCancel: () => cancelled,
        onProgress: (partialMarks) => {
          if (cancelled) return;
          inChatSearchMarksRef.current = partialMarks;
          setInChatSearchTotal(partialMarks.length);
          const clamped =
            partialMarks.length === 0
              ? 0
              : Math.min(Math.max(inChatSearchActiveIndexRef.current, 0), partialMarks.length - 1);
          clearInChatSearchActiveHighlight(previouslyActiveInChatMarkRef.current);
          const nextActive = partialMarks[clamped] ?? null;
          previouslyActiveInChatMarkRef.current = nextActive;
          if (inChatSearchActiveSource === 'visible') {
            applyInChatSearchActiveHighlight(nextActive);
          }
        },
      });

      if (cancelled || !marks) return;
      inChatSearchMarksRef.current = marks;
      setInChatSearchTotal(marks.length);
      setInChatSearchRunning(false);
      const clamped =
        marks.length === 0
          ? 0
          : Math.min(Math.max(inChatSearchActiveIndexRef.current, 0), marks.length - 1);
      if (clamped !== inChatSearchActiveIndexRef.current) {
        setInChatSearchActiveIndex(clamped);
      }
      inChatSearchActiveIndexRef.current = clamped;
      // Re-apply active class directly: marks array identity has changed, so
      // the active-mark effect would not re-fire on its own when index/total
      // happen to be unchanged after a re-highlight.
      const nextActive = marks[clamped] ?? null;
      clearInChatSearchActiveHighlight(previouslyActiveInChatMarkRef.current);
      previouslyActiveInChatMarkRef.current = nextActive;
      if (inChatSearchActiveSource === 'visible') {
        applyInChatSearchActiveHighlight(nextActive);
      }
    };

    void run().catch(() => {
      if (cancelled) return;
      setInChatSearchRunning(false);
    });

    return () => {
      cancelled = true;
    };
  }, [
    inChatSearchOpen,
    inChatSearchTrimmedQuery,
    activeInChatSearchOptions,
    activeConversationId,
    activeConversation?.active_branch_id,
    activeConversation?.messages.length,
    inChatSearchActiveSource,
    streamingContent,
    streamingEvents.length,
  ]);

  // Apply the active-match focus class + scroll into view whenever the
  // selection changes. Kept separate so paging does not retrigger a full
  // DOM rescan. Tracks the previously active mark via ref so toggling is
  // O(1) instead of clearing the class from every mark.
  useEffect(() => {
    inChatSearchActiveIndexRef.current = inChatSearchActiveIndex;
    const marks = inChatSearchMarksRef.current;
    const previous = previouslyActiveInChatMarkRef.current;
    const active = marks[inChatSearchActiveIndex] ?? null;
    if (previous && (previous !== active || inChatSearchActiveSource === 'branch')) {
      clearInChatSearchActiveHighlight(previous);
    }
    if (inChatSearchActiveSource === 'branch') {
      previouslyActiveInChatMarkRef.current = null;
      return;
    }
    previouslyActiveInChatMarkRef.current = active;
    if (!active) return;
    applyInChatSearchActiveHighlight(active);

    let cancelled = false;
    void (async () => {
      try {
        const targetElement = active.element ?? getRangeParentElement(active.range);
        if (targetElement) {
          await expandCollapsedReasoningForTarget(targetElement);
        }
        if (cancelled) return;
        if (active.mode === 'dom' && active.element) {
          active.element.scrollIntoView({ behavior: 'smooth', block: 'center' });
          return;
        }
        const rangeRect = active.range?.getBoundingClientRect();
        const messagesRoot = chatMessagesRef.current;
        if (rangeRect && messagesRoot) {
          const rootRect = messagesRoot.getBoundingClientRect();
          messagesRoot.scrollTo({
            top:
              messagesRoot.scrollTop +
              rangeRect.top -
              rootRect.top -
              rootRect.height / 2 +
              rangeRect.height / 2,
            behavior: 'smooth',
          });
          return;
        }
        targetElement?.scrollIntoView({ behavior: 'smooth', block: 'center' });
      } catch {
        // ignore scroll/expansion failures (e.g. detached node)
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [inChatSearchActiveIndex, inChatSearchActiveSource]);

  // Optional branch search mode for in-chat find. This fetches branch matches
  // for the active conversation and lets next/prev jump across branch results
  // when the currently rendered branch has no visible matches.
  useEffect(() => {
    if (
      !inChatSearchOpen ||
      !inChatSearchIncludeBranches ||
      !inChatSearchTrimmedQuery ||
      !activeConversationId
    ) {
      setInChatSearchBranchMatches([]);
      setInChatSearchBranchIndex(0);
      setInChatSearchActiveSource('visible');
      return;
    }
    let cancelled = false;
    void api
      .searchConversationBranches([activeConversationId], inChatSearchTrimmedQuery)
      .then((response) => {
        if (cancelled) return;
        const matches = response.matches.filter(
          (match) => match.conversation_id === activeConversationId,
        );
        setInChatSearchBranchMatches(matches);
        setInChatSearchBranchIndex(0);
        setInChatSearchActiveSource('visible');
      })
      .catch(() => {
        if (cancelled) return;
        setInChatSearchBranchMatches([]);
        setInChatSearchBranchIndex(0);
        setInChatSearchActiveSource('visible');
      });
    return () => {
      cancelled = true;
    };
  }, [
    inChatSearchOpen,
    inChatSearchIncludeBranches,
    inChatSearchTrimmedQuery,
    activeConversationId,
  ]);

  // Reset find when switching conversations so stale matches do not bleed
  // into the next chat.
  useEffect(() => {
    setInChatSearchOpen(false);
    setInChatSearchQuery('');
    setDebouncedInChatSearchQuery('');
    setInChatSearchActiveIndex(0);
    setInChatSearchTotal(0);
    setInChatSearchRunning(false);
    setInChatSearchBranchMatches([]);
    setInChatSearchBranchIndex(0);
    setInChatSearchActiveSource('visible');
    const restore = branchSearchPreviewRestoreRef.current;
    if (restore && restore.conversation.id !== activeConversationId) {
      setConversations((prev) =>
        prev.map((conversation) =>
          conversation.id === restore.conversation.id &&
          conversation.active_branch_id === restore.previewBranchId
            ? restore.conversation
            : conversation,
        ),
      );
      branchSearchPreviewRestoreRef.current = null;
    }
  }, [activeConversationId]);

  const restoreBranchSearchPreview = useCallback(() => {
    const restore = branchSearchPreviewRestoreRef.current;
    if (!restore) return;
    branchSearchPreviewRestoreRef.current = null;

    setActiveConversation((current) => {
      if (current?.id !== restore.conversation.id) return current;
      if (current.active_branch_id !== restore.previewBranchId) return current;
      return restore.conversation;
    });
    setConversations((prev) =>
      prev.map((conversation) =>
        conversation.id === restore.conversation.id &&
        conversation.active_branch_id === restore.previewBranchId
          ? restore.conversation
          : conversation,
      ),
    );
  }, []);

  // Responsive placement: drop the find bar below the header when the main
  // chat area is too narrow to host it inline alongside the header actions.
  useLayoutEffect(() => {
    if (!inChatSearchOpen) return;
    const main = chatMainRef.current;
    if (!main) return;
    const evaluate = () => {
      setInChatSearchFloating(main.clientWidth < 760);
    };
    evaluate();
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(evaluate);
    observer.observe(main);
    return () => observer.disconnect();
  }, [inChatSearchOpen]);

  const openInChatSearch = useCallback(async () => {
    if (!canOpenFloatingUi()) return;
    if (!activeConversation && activeConversationMetadata) {
      setInChatSearchRunning(true);
      try {
        await ensureFullActiveConversation();
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to load conversation for search');
        setInChatSearchRunning(false);
        return;
      }
    }
    if (!canOpenFloatingUi()) return;
    setInChatSearchOpen(true);
    // Focus the input after the DOM has had a chance to render it.
    requestAnimationFrame(() => {
      const input = inChatSearchInputRef.current;
      if (!input) return;
      input.focus();
      input.select();
    });
  }, [
    activeConversation,
    activeConversationMetadata,
    canOpenFloatingUi,
    ensureFullActiveConversation,
  ]);

  const closeInChatSearch = useCallback(() => {
    restoreBranchSearchPreview();
    setInChatSearchOpen(false);
    setInChatSearchActiveSource('visible');
    setBranchSearchAnchorHint(null);
    setChatKeywordFocusHint(null);
  }, [restoreBranchSearchPreview]);

  useEffect(() => {
    return () => {
      branchSearchPreviewRestoreRef.current = null;
    };
  }, []);

  // Cmd/Ctrl+F intercept when focus is inside this chat panel. Lets users
  // discover the in-chat find without reaching for the magnifier button.
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const handler = (event: KeyboardEvent) => {
      if (!(event.metaKey || event.ctrlKey) || event.altKey) return;
      if (event.key !== 'f' && event.key !== 'F') return;
      const main = chatMainRef.current;
      if (!main) return;
      const active = document.activeElement as Element | null;
      if (active && active !== document.body && !main.contains(active)) {
        return;
      }
      event.preventDefault();
      openInChatSearch();
    };
    window.addEventListener('keydown', handler);
    return () => window.removeEventListener('keydown', handler);
  }, [openInChatSearch]);

  const [showToolCalls, setShowToolCalls] = useState(() => {
    const saved = localStorage.getItem('chat-show-tool-calls');
    return saved !== null ? saved === 'true' : true;
  });
  const [lastSentMessage, setLastSentMessage] = useState<string>('');
  const [isConnectionError, setIsConnectionError] = useState(false);
  const [collapsedGroups, setCollapsedGroups] = useState<Record<string, boolean>>({});
  // Sidebar conversation search + archive lazy-load state. Archive holds
  // conversations older than the active cutoff; loaded only on demand to
  // keep ?view=chat boot fast for users with long histories.
  const [conversationSearchQuery, setConversationSearchQuery] = useState('');
  const [archiveAgeDays, setArchiveAgeDays] = useState<number>(() =>
    readStoredArchiveAgeDays(currentUser.id),
  );
  const [archivedConversations, setArchivedConversations] = useState<Conversation[]>([]);
  const [archivedConversationCount, setArchivedConversationCount] = useState<number | null>(null);
  const [archiveCountLoaded, setArchiveCountLoaded] = useState(false);
  const [archiveCountLoading, setArchiveCountLoading] = useState(false);
  const [archiveLoaded, setArchiveLoaded] = useState(false);
  const [archiveFullyLoaded, setArchiveFullyLoaded] = useState(false);
  const [archiveLoading, setArchiveLoading] = useState(false);
  const [archiveError, setArchiveError] = useState<string | null>(null);
  const [archiveCursor, setArchiveCursor] = useState<ConversationArchiveCursor | null>(null);
  const [workspaceArchivedConversations, setWorkspaceArchivedConversations] = useState<
    Conversation[]
  >([]);
  const [workspaceArchiveLoaded, setWorkspaceArchiveLoaded] = useState(false);
  const [workspaceArchiveLoading, setWorkspaceArchiveLoading] = useState(false);
  const [showArchiveModal, setShowArchiveModal] = useState(false);
  const archiveRestoreFocusRef = useRef<HTMLElement | null>(null);
  const closeArchiveModal = () => {
    setShowArchiveModal(false);
    archiveRestoreFocusRef.current?.focus();
    archiveRestoreFocusRef.current = null;
  };
  const [archiveSearchQuery, setArchiveSearchQuery] = useState('');
  const isAdmin = !personalOnly && currentUser.role === 'admin';
  const isReadOnly =
    (readOnly && !(allowAdminReadOnlyBypass && isAdmin)) ||
    Boolean(
      activeConversationMetadata?.is_subagent || activeConversationMetadata?.parent_conversation_id,
    );
  const effectiveReadOnlyMessage =
    readOnlyMessage ||
    'Workspace is read-only. Viewers can review messages but cannot send prompts.';
  const isActiveConversationCompacting = Boolean(
    isCompacting && activeConversation && compactingConversationId === activeConversation.id,
  );
  const hasQueuedCompactionMessageForActiveConversation = Boolean(
    activeConversation && queuedCompactionMessage?.conversationId === activeConversation.id,
  );

  // Inline confirmation for delete (conversation ID waiting for confirmation)
  const [deleteConfirmId, setDeleteConfirmId] = useState<string | null>(null);

  useEffect(() => {
    expandedSubagentParentsRef.current = expandedSubagentParents;
  }, [expandedSubagentParents]);

  useEffect(() => {
    setPendingDeleteIdx(null);
  }, [activeConversationId]);

  // Background task state
  const [activeTask, setActiveTask] = useState<ChatTask | null>(null);
  const [interruptedTask, setInterruptedTask] = useState<ChatTask | null>(null); // Last interrupted task for continue
  const [interruptedConversationIds, setInterruptedConversationIds] = useState<Set<string>>(
    new Set(),
  );
  const [interruptDismissed, setInterruptDismissed] = useState(false);
  const prevChatStateRef = useRef<InterruptChatStateSnapshot | undefined>(undefined);
  const [_isPollingTask, setIsPollingTask] = useState(false);

  const syncConversationActiveTaskId = useCallback(
    (conversationId: string, taskId: string | null) => {
      setConversations((prev) =>
        prev.map((conversation) => {
          if (conversation.id !== conversationId) return conversation;
          if ((conversation.active_task_id ?? null) === taskId) return conversation;
          return { ...conversation, active_task_id: taskId };
        }),
      );
      setActiveConversation((prev) => {
        if (!prev || prev.id !== conversationId) return prev;
        if ((prev.active_task_id ?? null) === taskId) return prev;
        return { ...prev, active_task_id: taskId };
      });
    },
    [],
  );

  // Read/reset dismiss cookie when workspaceId changes.
  // Seed prevHasInterruptedRef from the cookie: if the user already dismissed an
  // interrupted alert, treat prior state as "interrupted" so the first poll that
  // sees interrupted=true isn't mistaken for a fresh false -> true transition.
  useEffect(() => {
    if (workspaceId) {
      const dismissed = isInterruptDismissed(currentUser.id, workspaceId);
      setInterruptDismissed(dismissed);
      prevChatStateRef.current = undefined;
    } else {
      setInterruptDismissed(false);
      prevChatStateRef.current = undefined;
    }
  }, [workspaceId, currentUser.id]);

  // Un-dismiss automatically when a fresh interruption fires (false -> true transition).
  // On the very first render prevHasInterruptedRef is null (unset), so we skip the
  // transition check to avoid clearing a valid dismiss cookie on page refresh.
  useEffect(() => {
    const rawInterrupted = Boolean(interruptedTask) || interruptedConversationIds.size > 0;
    const hasLive = Boolean(activeTask) || conversations.some((c) => Boolean(c.active_task_id));
    if (!workspaceId) {
      prevChatStateRef.current = undefined;
      return;
    }

    const resolved = resolveInterruptDismissTransition(
      prevChatStateRef.current,
      rawInterrupted,
      hasLive,
      interruptDismissed,
    );

    if (resolved.shouldClearDismiss) {
      clearInterruptDismiss(currentUser.id, workspaceId);
      setInterruptDismissed(false);
    }

    prevChatStateRef.current = resolved.nextState;
  }, [
    interruptedTask,
    interruptedConversationIds,
    activeTask,
    conversations,
    workspaceId,
    currentUser.id,
    interruptDismissed,
  ]);

  // Notify parent of live/interrupted conversation state for workspace picker indicators
  // Reports effective interrupted state (false when dismissed) so workspace picker reflects dismissals
  useEffect(() => {
    if (!onConversationStateChange) return;
    const rawInterrupted = Boolean(interruptedTask) || interruptedConversationIds.size > 0;
    const hasInterrupted = rawInterrupted && !interruptDismissed;
    // Don't count conversations with stale active_task_ids as live
    const hasLiveTask = Boolean(activeTask) || conversations.some((c) => Boolean(c.active_task_id));
    // Report live and interrupted independently so the workspace picker can
    // show the spinner even when another conversation is interrupted.
    onConversationStateChange(hasLiveTask, hasInterrupted);
  }, [
    activeTask,
    conversations,
    interruptedTask,
    interruptedConversationIds,
    interruptDismissed,
    onConversationStateChange,
  ]);

  const lastSeenVersionRef = useRef<number>(0); // Track last seen version for delta polling
  const [standaloneBootstrapPending, setStandaloneBootstrapPending] = useState(
    () => !workspaceId && !initialConversationId?.trim(),
  );
  // Available models from shared context
  const {
    models: availableModels,
    loading: modelsLoading,
    error: modelsError,
    meta: modelsMeta,
    readiness: modelsReadiness,
    refresh: refreshModels,
    awaitReady: awaitModelsReady,
  } = useAvailableModels();
  const isModelsLoading = Boolean(
    modelsLoading ||
    modelsReadiness?.models_loading ||
    modelsReadiness?.copilot_refresh_in_progress,
  );
  const activeDesktopAdmittedModel = useMemo(
    () =>
      personalOnly && renderedConversation
        ? resolveDesktopAdmittedModel(
            renderedConversation.model,
            availableModels,
            modelsMeta?.default_model,
          )
        : undefined,
    [availableModels, modelsMeta?.default_model, personalOnly, renderedConversation],
  );
  const isActiveConversationKnownNonEmpty = activeConversation
    ? activeConversation.messages.length > 0
    : activeConversationMetadata
      ? !standaloneWindow.initialLoading &&
        ((activeConversationMetadata.message_count ?? 0) > 0 || visibleMessageEntries.length > 0)
      : false;
  const desktopModelUnavailable = Boolean(
    personalOnly &&
    !needsModel &&
    availableModels.length > 0 &&
    renderedConversation?.model &&
    !activeDesktopAdmittedModel &&
    isActiveConversationKnownNonEmpty,
  );
  const desktopModelChecking = Boolean(
    personalOnly &&
    !needsModel &&
    isModelsLoading &&
    renderedConversation?.model &&
    !activeDesktopAdmittedModel &&
    !desktopModelUnavailable,
  );
  const desktopChatRestoring = Boolean(
    personalOnly &&
    !needsModel &&
    (activeConversationId
      ? renderedConversation?.id !== activeConversationId || !renderedConversation?.model
      : standaloneBootstrapPending),
  );
  const unavailableDesktopModelShortId = renderedConversation?.model
    ? parseScopedModelIdentifier(renderedConversation.model).modelId || renderedConversation.model
    : '';
  const effectiveDesktopRecipient = useMemo(() => {
    if (personalOnly && activeDesktopAdmittedModel) {
      return isDesktopProviderId(activeDesktopAdmittedModel.provider)
        ? providerNames[activeDesktopAdmittedModel.provider]
        : activeDesktopAdmittedModel.host_provider_label || desktopRecipient;
    }
    if (desktopModelUnavailable || desktopModelChecking || desktopChatRestoring) return undefined;
    if (personalOnly && renderedConversation?.model) {
      const parsed = parseScopedModelIdentifier(renderedConversation.model);
      if (parsed.provider && isDesktopProviderId(parsed.provider))
        return providerNames[parsed.provider];
      if (modelsError) return undefined;
    }
    return desktopRecipient;
  }, [
    activeDesktopAdmittedModel,
    desktopModelUnavailable,
    desktopModelChecking,
    desktopChatRestoring,
    desktopRecipient,
    modelsError,
    personalOnly,
    renderedConversation?.model,
  ]);
  const desktopActiveChatModel = useMemo<DesktopActiveChatModel>(() => {
    if (!personalOnly || needsModel) return null;
    if (desktopChatRestoring) {
      return standaloneWindow.initialError ? { status: 'unverified' } : { status: 'checking' };
    }
    if (!renderedConversation?.model) return null;
    if (activeDesktopAdmittedModel && isDesktopProviderId(activeDesktopAdmittedModel.provider)) {
      return {
        status: 'ready',
        modelId: activeDesktopAdmittedModel.id,
        modelName: activeDesktopAdmittedModel.name || activeDesktopAdmittedModel.id,
        provider: activeDesktopAdmittedModel.provider,
      };
    }
    const parsed = parseScopedModelIdentifier(renderedConversation.model);
    const modelId = parsed.modelId || renderedConversation.model;
    const provider =
      parsed.provider && isDesktopProviderId(parsed.provider) ? parsed.provider : undefined;
    if (desktopModelUnavailable) return { status: 'unavailable', modelId, provider };
    if (desktopModelChecking) return { status: 'checking', modelId, provider };
    return { status: 'unverified', modelId, provider };
  }, [
    activeDesktopAdmittedModel,
    desktopModelUnavailable,
    desktopModelChecking,
    desktopChatRestoring,
    needsModel,
    personalOnly,
    renderedConversation?.model,
    standaloneWindow.initialError,
  ]);
  const activeModelCallback = useRef(onDesktopActiveModelChange);
  useLayoutEffect(() => {
    activeModelCallback.current = onDesktopActiveModelChange;
  }, [onDesktopActiveModelChange]);
  useEffect(() => {
    activeModelCallback.current?.(desktopActiveChatModel);
  }, [desktopActiveChatModel]);
  useEffect(
    () => () => {
      activeModelCallback.current?.(null);
    },
    [],
  );
  const sendBlockReason = desktopReconnecting
    ? 'Reconnecting…'
    : needsModel
      ? 'Connect a model first'
      : desktopModelUnavailable
        ? 'Choose another model to continue'
        : desktopModelChecking && isActiveConversationKnownNonEmpty
          ? 'Checking available models…'
          : null;
  const sendBlocked = sendBlockReason !== null;
  const sendDescription = desktopReconnecting
    ? 'desktop-chat-reconnecting'
    : needsModel
      ? 'desktop-chat-needs-model'
      : desktopModelUnavailable
        ? 'desktop-chat-model-unavailable'
        : undefined;
  const sendBlockRef = useRef(sendBlockReason);
  const providerCallback = useRef(onDesktopProviderError);
  const availableModelsRef = useRef(availableModels);
  const modelsMetaRef = useRef(modelsMeta);
  const activeConversationMetadataRef = useRef(activeConversationMetadata);
  useLayoutEffect(() => {
    sendBlockRef.current = sendBlockReason;
    providerCallback.current = onDesktopProviderError;
    availableModelsRef.current = availableModels;
    modelsMetaRef.current = modelsMeta;
    activeConversationMetadataRef.current = activeConversationMetadata;
  }, [
    sendBlockReason,
    onDesktopProviderError,
    availableModels,
    modelsMeta,
    activeConversationMetadata,
  ]);
  const reportDesktopProviderError = useCallback(
    (
      kind: DesktopProviderError | null,
      modelHint?: string | null,
      conversationId?: string | null,
    ) => {
      if (kind === null) {
        providerCallback.current?.(null);
        return;
      }
      const targetModel =
        modelHint ??
        (conversationId
          ? activeConversationRef.current?.id === conversationId
            ? activeConversationRef.current.model
            : activeConversationMetadataRef.current?.id === conversationId
              ? activeConversationMetadataRef.current.model
              : undefined
          : (activeConversationRef.current?.model ?? activeConversationMetadataRef.current?.model));
      const admitted = resolveDesktopAdmittedModel(
        targetModel,
        availableModelsRef.current,
        modelsMetaRef.current?.default_model,
      );
      const parsed = parseScopedModelIdentifier(targetModel);
      const candidate = admitted?.provider ?? parsed.provider;
      const provider = candidate && isDesktopProviderId(candidate) ? candidate : undefined;
      if (provider) {
        providerCallback.current?.(kind, provider);
      } else {
        providerCallback.current?.(kind);
      }
    },
    [],
  );
  const [isWorkspaceConversationMenuOpen, setIsWorkspaceConversationMenuOpen] = useState(false);
  const [workspaceConversationSearchQuery, setWorkspaceConversationSearchQuery] = useState('');
  const deferredConversationSearchQuery = useDeferredValue(conversationSearchQuery);
  const deferredWorkspaceConversationSearchQuery = useDeferredValue(
    workspaceConversationSearchQuery,
  );
  const deferredArchiveSearchQuery = useDeferredValue(archiveSearchQuery);
  const [sidebarBranchSearchEnabled, setSidebarBranchSearchEnabled] = useState(false);
  const [workspaceBranchSearchEnabled, setWorkspaceBranchSearchEnabled] = useState(false);
  const [archiveBranchSearchEnabled, setArchiveBranchSearchEnabled] = useState(false);
  const workspaceConversationSearchInputRef = useRef<HTMLInputElement | null>(null);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [conversationMembers, setConversationMembers] = useState<ConversationMember[]>([]);
  const [conversationToolSelectionMode, setConversationToolSelectionMode] =
    useState<UserSpaceToolSelection['mode']>('default_all');
  const [conversationToolIds, setConversationToolIds] = useState<string[]>([]);
  const [conversationToolGroupIds, setConversationToolGroupIds] = useState<string[]>([]);
  const [conversationToolOptions, setConversationToolOptions] = useState<
    Record<string, ConversationToolOptionState>
  >({});
  const conversationToolOptionsRef = useRef<Record<string, ConversationToolOptionState>>({});
  const [pendingConversationToolSelection, setPendingConversationToolSelection] = useState<{
    conversationId: string;
    selection: UserSpaceToolSelection;
  } | null>(null);
  const conversationToolSelectionSaveTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const conversationToolSelectionSaveSeqRef = useRef(0);
  const [conversationDisabledBuiltInToolIds, setConversationDisabledBuiltInToolIds] = useState<
    string[]
  >([]);
  const [availableTools, setAvailableTools] = useState<UserSpaceAvailableTool[]>([]);
  const conversationSearchTextById = useMemo(() => {
    const searchTextById = new Map<string, string>();
    if (
      !shouldHydrateHistoryForSearch(deferredConversationSearchQuery) &&
      !shouldHydrateHistoryForSearch(deferredWorkspaceConversationSearchQuery) &&
      !shouldHydrateHistoryForSearch(deferredArchiveSearchQuery)
    ) {
      return searchTextById;
    }
    for (const conversation of [
      ...conversations,
      ...archivedConversations,
      ...workspaceArchivedConversations,
    ]) {
      if (!searchTextById.has(conversation.id)) {
        searchTextById.set(conversation.id, getConversationSearchText(conversation).toLowerCase());
      }
    }
    return searchTextById;
  }, [
    conversations,
    archivedConversations,
    workspaceArchivedConversations,
    deferredConversationSearchQuery,
    deferredWorkspaceConversationSearchQuery,
    deferredArchiveSearchQuery,
  ]);
  const conversationMatchesCachedQuery = useCallback(
    (conversation: Conversation | ConversationSummary, query: string): boolean => {
      const needle = query.trim().toLowerCase();
      if (!needle) return true;
      if (!('messages' in conversation)) {
        return (conversation.title || '').toLowerCase().includes(needle);
      }
      return (
        conversationSearchTextById.get(conversation.id) ??
        getConversationSearchText(conversation).toLowerCase()
      ).includes(needle);
    },
    [conversationSearchTextById],
  );
  const [toolGroups, setToolGroups] = useState<ToolGroupInfo[]>([]);
  const [showMembersModal, setShowMembersModal] = useState(false);
  const [memberPickerUsers, setMemberPickerUsers] = useState<UserDirectoryEntry[]>([]);
  const [savingMembers, setSavingMembers] = useState(false);
  const [savingTools, setSavingTools] = useState(false);
  const [isConversationListLoading, setIsConversationListLoading] = useState(true);
  const [standaloneSidebarReady, setStandaloneSidebarReady] = useState(false);
  const isStandaloneSidebarLoading =
    !workspaceId && Boolean(standaloneSelectedId) && !standaloneSidebarReady;
  const standaloneSidebarScopeKey = `${currentUser.id}:${workspaceId ?? 'standalone'}:${archiveAgeDays}`;
  const standaloneSidebarScopeKeyRef = useRef<string | null>(null);
  const [isSidebarSummaryLoading, setIsSidebarSummaryLoading] = useState(false);
  const [sidebarSummaryError, setSidebarSummaryError] = useState<string | null>(null);
  const standaloneSummaryScopesLoadedRef = useRef(new Set<'self' | 'others'>());
  const [initialConversationLoadError, setInitialConversationLoadError] = useState<string | null>(
    null,
  );
  const standaloneSummaryCutoff = useMemo(() => archiveCutoffIso(archiveAgeDays), [archiveAgeDays]);
  const onStandaloneSummaryPage = useCallback((rows: ConversationSummary[]) => {
    setConversationSummaries((current) =>
      mergeSummaryPages(current, rows, { deletedIds: deletedConversationIdsRef.current }),
    );
  }, []);
  const standaloneSummaryScopes = useConversationSummaryScopes({
    enabled:
      !personalOnly &&
      !workspaceId &&
      !standaloneBootstrapPending &&
      (standaloneSidebarReady || !standaloneSelectedId),
    cutoffIso: standaloneSummaryCutoff ?? '',
    resetKey: standaloneSidebarScopeKey,
    onPage: onStandaloneSummaryPage,
  });
  useEffect(() => {
    if (!workspaceId && standaloneSelectedId && standaloneWindow.firstPageSettled) {
      setStandaloneBootstrapPending(false);
      setStandaloneSidebarReady(true);
    }
  }, [
    standaloneSelectedId,
    standaloneWindow.firstPageSettled,
    standaloneWindow.initialError,
    workspaceId,
  ]);
  const [searchHydrationLoading, setSearchHydrationLoading] = useState(false);
  const [searchHydrationError, setSearchHydrationError] = useState<string | null>(null);
  const [searchHydrationComplete, setSearchHydrationComplete] = useState(true);
  const [sidebarBranchSearchReadyQuery, setSidebarBranchSearchReadyQuery] = useState('');
  const [showPromptDebugModal, setShowPromptDebugModal] = useState(false);
  const [promptDebugRecords, setPromptDebugRecords] = useState<ProviderPromptDebugRecord[]>([]);
  const [promptDebugLoading, setPromptDebugLoading] = useState(false);
  const [promptDebugError, setPromptDebugError] = useState<string | null>(null);
  const [copiedPromptMessageKey, setCopiedPromptMessageKey] = useState<string | null>(null);
  const [promptDebugMessageIndex, setPromptDebugMessageIndex] = useState<number | null>(null);

  const useWorkspaceToolSource = Boolean(
    embedded && workspaceId && workspaceAvailableTools && workspaceSelectedToolIds,
  );

  const initialConversationIdRef = useRef<string | null>(
    initialConversationId && initialConversationId.trim() ? initialConversationId.trim() : null,
  );

  const sidebarBranchSearchConversationIds = useMemo(() => {
    if (workspaceId) return [];
    return Array.from(
      new Set(
        [...conversationSummaries, ...conversations, ...archivedConversations].map(
          (conversation) => conversation.id,
        ),
      ),
    );
  }, [workspaceId, conversationSummaries, conversations, archivedConversations]);

  const workspaceBranchSearchConversationIds = useMemo(() => {
    if (!workspaceId) return [];
    return Array.from(
      new Set(
        [...conversations, ...workspaceArchivedConversations].map(
          (conversation) => conversation.id,
        ),
      ),
    );
  }, [workspaceId, conversations, workspaceArchivedConversations]);

  const archiveBranchSearchConversationIds = useMemo(() => {
    if (workspaceId) return [];
    return Array.from(new Set(archivedConversations.map((conversation) => conversation.id)));
  }, [workspaceId, archivedConversations]);
  const sidebarBranchSearchMatches = useConversationBranchSearchMatches({
    enabled:
      sidebarBranchSearchEnabled &&
      !workspaceId &&
      !isSidebarSummaryLoading &&
      !searchHydrationLoading &&
      !archiveLoading &&
      sidebarBranchSearchReadyQuery === deferredConversationSearchQuery.trim(),
    query: deferredConversationSearchQuery,
    conversationIds: sidebarBranchSearchConversationIds,
  });
  const workspaceBranchSearchMatches = useConversationBranchSearchMatches({
    enabled: workspaceBranchSearchEnabled && Boolean(workspaceId),
    query: deferredWorkspaceConversationSearchQuery,
    conversationIds: workspaceBranchSearchConversationIds,
  });
  const archiveBranchSearchMatches = useConversationBranchSearchMatches({
    enabled: archiveBranchSearchEnabled && !workspaceId && showArchiveModal,
    query: deferredArchiveSearchQuery,
    conversationIds: archiveBranchSearchConversationIds,
  });

  useEffect(() => {
    if (initialConversationId && initialConversationId.trim()) {
      const nextInitialConversationId = initialConversationId.trim();
      if (initialConversationIdRef.current !== nextInitialConversationId) {
        initialConversationIdRef.current = nextInitialConversationId;
        if (!workspaceId) setStandaloneNavigationTick((tick) => tick + 1);
      }
    }
  }, [initialConversationId, workspaceId]);

  const conversationBaseToolSelection = useMemo<UserSpaceToolSelection>(
    () => ({
      mode: conversationToolSelectionMode,
      toolIds: conversationToolIds,
      toolGroupIds: conversationToolGroupIds,
    }),
    [conversationToolGroupIds, conversationToolIds, conversationToolSelectionMode],
  );
  const effectiveConversationToolSelection =
    pendingConversationToolSelection &&
    pendingConversationToolSelection.conversationId === activeConversation?.id
      ? pendingConversationToolSelection.selection
      : conversationBaseToolSelection;
  const workspaceToolSelection = useMemo<UserSpaceToolSelection>(
    () => ({
      mode:
        workspaceToolSelectionMode ??
        ((workspaceSelectedToolIds ?? []).length === 0 &&
        (workspaceSelectedToolGroupIds ?? []).length === 0
          ? 'default_all'
          : 'custom'),
      toolIds: workspaceSelectedToolIds ?? [],
      toolGroupIds: workspaceSelectedToolGroupIds ?? [],
    }),
    [workspaceSelectedToolGroupIds, workspaceSelectedToolIds, workspaceToolSelectionMode],
  );
  const effectiveAvailableTools = useMemo(
    () =>
      useWorkspaceToolSource
        ? applyUserSpaceToolAvailabilityCap(workspaceAvailableTools ?? [], workspaceToolSelection)
        : availableTools,
    [availableTools, useWorkspaceToolSource, workspaceAvailableTools, workspaceToolSelection],
  );
  const effectiveToolSelection = effectiveConversationToolSelection;
  const resolvedConversationToolIds = useMemo(
    () =>
      resolveDefaultSelectedToolIds(
        effectiveConversationToolSelection.toolIds,
        effectiveConversationToolSelection.toolGroupIds,
        effectiveAvailableTools,
        effectiveConversationToolSelection.mode,
      ),
    [effectiveAvailableTools, effectiveConversationToolSelection],
  );
  const resolvedEffectiveToolIds = useMemo(() => {
    if (!useWorkspaceToolSource) {
      return resolveDefaultSelectedToolIds(
        effectiveToolSelection.toolIds,
        effectiveToolSelection.toolGroupIds,
        effectiveAvailableTools,
        effectiveToolSelection.mode,
      );
    }
    return Array.from(
      getCappedUserSpaceToolIdSet(
        effectiveToolSelection,
        workspaceAvailableTools ?? [],
        workspaceToolSelection,
      ),
    );
  }, [
    effectiveAvailableTools,
    effectiveToolSelection,
    useWorkspaceToolSource,
    workspaceAvailableTools,
    workspaceToolSelection,
  ]);
  const resolvedConversationToolIdSet = useMemo(
    () => new Set(resolvedConversationToolIds),
    [resolvedConversationToolIds],
  );
  const resolvedEffectiveToolIdSet = useMemo(
    () => new Set(resolvedEffectiveToolIds),
    [resolvedEffectiveToolIds],
  );
  const effectiveSavingTools = savingTools;

  const effectiveToolGroupIds = useWorkspaceToolSource
    ? effectiveToolSelection.toolGroupIds
    : effectiveConversationToolSelection.toolGroupIds;
  const effectiveToolGroups = useWorkspaceToolSource ? (workspaceToolGroups ?? []) : toolGroups;
  const hasWorkspaceConversationContext = Boolean(
    workspaceId || activeConversation?.workspace_id || activeConversation?.workspaceId,
  );
  const conversationBuiltInTools = hasWorkspaceConversationContext
    ? [WORKSPACE_SUBAGENTS_TOOL, ...VISIBLE_WORKSPACE_BUILT_IN_TOOLS]
    : VISIBLE_CHAT_BUILT_IN_TOOLS;
  const chatMenuBuiltInTools = conversationBuiltInTools.filter(
    (tool) => tool.id !== WORKSPACE_SUBAGENTS_TOOL_ID,
  );
  const selectedConversationBuiltInToolIdSet = useMemo(() => {
    const disabledIds = new Set(conversationDisabledBuiltInToolIds);
    const selected = new Set(CHAT_BUILT_IN_TOOL_IDS.filter((id) => !disabledIds.has(id)));
    if (hasWorkspaceConversationContext && activeConversation?.subagents_enabled !== false) {
      selected.add(WORKSPACE_SUBAGENTS_TOOL_ID);
    }
    return selected;
  }, [
    activeConversation?.subagents_enabled,
    conversationDisabledBuiltInToolIds,
    hasWorkspaceConversationContext,
  ]);
  const effectiveToolGroupIdSet = useMemo(
    () => new Set(effectiveToolGroupIds),
    [effectiveToolGroupIds],
  );

  useUserSpaceToolHealthEvents({
    availableTools,
    selectedToolIds: resolvedConversationToolIdSet,
    setAvailableTools,
    toast: toastActions,
    enabled: !personalOnly && Boolean(activeConversation) && !useWorkspaceToolSource,
  });

  // Computed conversation ownership and permissions
  const conversationOwnerId = useMemo(() => {
    if (!conversationForTools) return null;
    const ownerMember = conversationMembers.find((m) => m.role === 'owner');
    return ownerMember?.user_id || conversationForTools.user_id || null;
  }, [conversationForTools, conversationMembers]);

  const myConversationRole = useMemo(() => {
    if (!conversationForTools || !currentUser) return null;
    const myMember = conversationMembers.find((m) => m.user_id === currentUser.id);
    return myMember?.role || null;
  }, [conversationForTools, currentUser, conversationMembers]);

  const isConversationOwner =
    myConversationRole === 'owner' || conversationForTools?.user_id === currentUser?.id;
  const isConversationViewer = myConversationRole === 'viewer';

  const saveConversationToolOptions = useCallback(
    async (
      nextOptions: Record<string, ConversationToolOptionState>,
      previousOptions: Record<string, ConversationToolOptionState>,
    ) => {
      if (!conversationForTools) return;
      conversationToolOptionsRef.current = nextOptions;
      setConversationToolOptions(nextOptions);
      setSavingTools(true);
      try {
        await api.updateConversationTools(conversationForTools.id, {
          tool_selection_mode: effectiveConversationToolSelection.mode,
          tool_config_ids: effectiveConversationToolSelection.toolIds,
          tool_group_ids: effectiveConversationToolSelection.toolGroupIds,
          disabled_builtin_tool_ids: conversationDisabledBuiltInToolIds,
          subagents_enabled: conversationForTools.subagents_enabled !== false,
          tool_options: nextOptions,
        });
      } catch (err) {
        conversationToolOptionsRef.current = previousOptions;
        setConversationToolOptions(previousOptions);
        setError(err instanceof Error ? err.message : 'Failed to update tool option');
      } finally {
        setSavingTools(false);
      }
    },
    [conversationForTools, conversationDisabledBuiltInToolIds, effectiveConversationToolSelection],
  );

  const handleToggleConversationToolOption = useCallback(
    async (
      toolId: string,
      optionKey: 'write_access_enabled' | 'read_only_enabled',
      nextValue: boolean,
    ) => {
      if (!conversationForTools || isConversationViewer) return;
      const previous = conversationToolOptionsRef.current;
      const nextOptions: Record<string, ConversationToolOptionState> = { ...previous };
      if (nextValue) {
        nextOptions[toolId] = { [optionKey]: true };
      } else {
        const current = nextOptions[toolId];
        if (current) {
          const { [optionKey]: _removed, ...rest } = current;
          if (Object.keys(rest).length === 0) {
            delete nextOptions[toolId];
          } else {
            nextOptions[toolId] = rest as ConversationToolOptionState;
          }
        }
      }
      await saveConversationToolOptions(nextOptions, previous);
    },
    [conversationForTools, isConversationViewer, saveConversationToolOptions],
  );

  const isConversationToolWritable = useCallback(
    (tool: UserSpaceAvailableTool): boolean => {
      return isToolEffectivelyWritableForConversation(tool, conversationToolOptions[tool.id] || {});
    },
    [conversationToolOptions],
  );

  const getToolMenuItems = useCallback(
    (tool: UserSpaceAvailableTool): ToolSelectorMenuItem[] => {
      if (!conversationForTools || isConversationViewer || tool.allow_write === undefined)
        return [];
      const options = conversationToolOptions[tool.id] || {};
      const disabled = savingTools || false;
      if (!hasConversationToolWriteAccessLevel(tool)) {
        return [
          {
            label: tool.allow_write
              ? 'Write access unavailable for this conversation'
              : 'Enable write access for this conversation only',
            checked: false,
            disabled: true,
            description: getConversationToolAclWriteBlockedDescription(),
            onChange: () => undefined,
          },
        ];
      }
      if (tool.allow_write) {
        return [
          {
            label: 'Make read-only for this conversation',
            checked: options.read_only_enabled === true,
            disabled,
            description: 'Override the global write setting and force this tool read-only here.',
            onChange: () =>
              handleToggleConversationToolOption(
                tool.id,
                'read_only_enabled',
                options.read_only_enabled !== true,
              ),
          },
        ];
      }
      return [
        {
          label: 'Enable write access for this conversation only',
          checked: options.write_access_enabled === true,
          disabled,
          onChange: () =>
            handleToggleConversationToolOption(
              tool.id,
              'write_access_enabled',
              options.write_access_enabled !== true,
            ),
        },
      ];
    },
    [
      conversationForTools,
      conversationToolOptions,
      handleToggleConversationToolOption,
      isConversationViewer,
      savingTools,
    ],
  );

  const getToolStatusBadge = useCallback(
    (tool: UserSpaceAvailableTool): ToolSelectorStatusBadge | null => {
      if (tool.allow_write === undefined) return null;
      const writable = isConversationToolWritable(tool);
      if (!writable) return null;
      const options = conversationToolOptions[tool.id] || {};
      const title =
        options.write_access_enabled === true
          ? 'Write access enabled for this conversation'
          : 'Write access enabled globally';
      return {
        label: 'Write',
        tone: 'write',
        scope: options.write_access_enabled === true ? 'conversation' : 'global',
        title,
      };
    },
    [conversationToolOptions, isConversationToolWritable],
  );

  const getToolGroupMenuItems = useCallback(
    (group: ToolSelectorToolGroup): ToolSelectorMenuItem[] => {
      if (!conversationForTools || isConversationViewer) return [];
      const tools = group.tools.filter((tool): tool is UserSpaceAvailableTool => Boolean(tool.id));
      if (tools.length === 0) return [];
      const groupItem = getConversationToolGroupWriteMenuItem(
        tools,
        conversationToolOptions,
        savingTools,
      );
      if (!groupItem) return [];
      return [
        {
          label: groupItem.label,
          checked: groupItem.checked,
          disabled: groupItem.disabled,
          description: groupItem.description,
          onChange: () => {
            const previous = conversationToolOptionsRef.current;
            const nextOptions = applyConversationToolGroupWriteToggle(
              tools,
              previous,
              groupItem.checked,
            );
            void saveConversationToolOptions(nextOptions, previous);
          },
        },
      ];
    },
    [
      conversationForTools,
      conversationToolOptions,
      isConversationViewer,
      saveConversationToolOptions,
      savingTools,
    ],
  );

  const hasWorkspaceChatCollaboration = Boolean(workspaceId);
  const canManageConversationMembers =
    !personalOnly &&
    Boolean(activeConversation) &&
    (hasWorkspaceChatCollaboration || isConversationOwner);
  const canUseConversationTools =
    !personalOnly &&
    Boolean(conversationForTools) &&
    !isReadOnly &&
    (hasWorkspaceChatCollaboration || !isConversationViewer);
  const showPromptDebugButton = Boolean(debugMode && isAdmin && activeConversation);

  const toggleFullscreen = useCallback(() => {
    const next = !isFullscreen;
    setIsFullscreen(next);
    onFullscreenChange?.(next);
  }, [isFullscreen, onFullscreenChange]);

  const loadPromptDebugRecords = useCallback(
    async (messageIndex: number | null) => {
      if (!activeConversation || !showPromptDebugButton) return;
      if (messageIndex === null) {
        setPromptDebugRecords([]);
        setPromptDebugError('No assistant message was selected for prompt debug.');
        return;
      }
      setPromptDebugLoading(true);
      setPromptDebugError(null);
      try {
        const records = await api.getConversationProviderDebugPrompts(
          activeConversation.id,
          messageIndex,
          workspaceId,
          200,
        );
        setPromptDebugRecords(records);
      } catch (err) {
        setPromptDebugError(
          err instanceof Error ? err.message : 'Failed to load prompt debug records.',
        );
      } finally {
        setPromptDebugLoading(false);
      }
    },
    [activeConversation, showPromptDebugButton, workspaceId],
  );

  const closePromptDebugModal = useCallback(() => {
    setShowPromptDebugModal(false);
    setPromptDebugMessageIndex(null);
  }, []);

  const openPromptDebugForAssistantMessage = useCallback(
    (messageIndex: number) => {
      if (!activeConversation) return;
      const msg = activeConversation.messages[messageIndex];
      if (!msg || msg.role !== 'assistant') return;
      setPromptDebugMessageIndex(messageIndex);
      setShowPromptDebugModal(true);
    },
    [activeConversation],
  );

  const copyPromptText = useCallback(async (messageKey: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedPromptMessageKey(messageKey);
      window.setTimeout(() => {
        setCopiedPromptMessageKey((current) => (current === messageKey ? null : current));
      }, 1500);
    } catch {
      setPromptDebugError('Failed to copy prompt text to clipboard.');
    }
  }, []);

  const formatPromptMessageContent = useCallback((content: unknown): string => {
    if (typeof content === 'string') return content;

    if (Array.isArray(content)) {
      return content
        .map((part) => {
          if (!part || typeof part !== 'object') return String(part ?? '');
          const typedPart = part as Record<string, unknown>;
          const partType = typedPart.type;
          if (partType === 'text') return String(typedPart.text ?? '');
          if (partType === 'image_url') return '[image]';
          if (partType === 'file')
            return `[file: ${String(typedPart.filename ?? typedPart.file_path ?? 'attachment')}]`;
          return JSON.stringify(typedPart, null, 2);
        })
        .join('\n');
    }

    if (content && typeof content === 'object') {
      return JSON.stringify(content, null, 2);
    }
    return String(content ?? '');
  }, []);

  const chronologicalPromptDebugRecords = useMemo(() => {
    return [...promptDebugRecords].sort(
      (a, b) => Date.parse(a.created_at) - Date.parse(b.created_at),
    );
  }, [promptDebugRecords]);

  const promptDebugCompactionMarker = useMemo(() => {
    if (!activeConversation) return null;
    for (let idx = activeConversation.messages.length - 1; idx >= 0; idx--) {
      const message = activeConversation.messages[idx];
      if (message.role !== 'compaction') continue;

      return {
        messageIndex: idx,
        messageId: message.message_id,
        summary: extractCompactionSummary(message.content),
        timestamp: message.timestamp,
      };
    }
    return null;
  }, [activeConversation]);

  const latestCompactionReviewMarker = useMemo<CompactionReviewMarker | null>(() => {
    if (!activeConversation) return null;
    for (let idx = activeConversation.messages.length - 1; idx >= 0; idx--) {
      const message = activeConversation.messages[idx];
      if (message.role !== 'compaction') continue;
      return {
        messageIndex: idx,
        messageId: message.message_id,
        summary: extractCompactionSummary(message.content),
        timestamp: message.timestamp,
      };
    }
    return null;
  }, [activeConversation]);

  useEffect(() => {
    if (!showPromptDebugModal || promptDebugMessageIndex === null) return;
    void loadPromptDebugRecords(promptDebugMessageIndex);
  }, [showPromptDebugModal, promptDebugMessageIndex, loadPromptDebugRecords]);

  // Image modal state
  const [modalImageUrl, setModalImageUrl] = useState<string | null>(null);
  useLayoutEffect(() => {
    if (currentFloatingSession.current !== floatingSession) {
      currentFloatingSession.current = floatingSession;
      setModalImageUrl(null);
      setShowArchiveModal(false);
      setDeleteConfirmId(null);
      setPendingDeleteIdx(null);
      setDeleteMessageError(null);
      setCompactionReviewMarker(null);
      closePromptDebugModal();
      closeInChatSearch();
    }
    if (desktopLaunchId !== undefined || desktopReconnecting) {
      closeModelArtifactModal();
      return closeModelArtifactModal;
    }
  }, [
    closeInChatSearch,
    closePromptDebugModal,
    desktopLaunchId,
    desktopReconnecting,
    floatingSession,
  ]);

  // Keep latest conversation available to long-lived async callbacks.
  const activeConversationRef = useRef<Conversation | null>(null);
  const workspaceIdRef = useRef(workspaceId);
  const branchSwitchingRef = useRef(false);
  const branchPointGenerationRef = useRef(0);
  const branchPointRequestsRef = useRef(new Map<string, Promise<ConversationBranchPointInfo[]>>());
  const branchPointsRef = useRef<ConversationBranchPointInfo[]>([]);
  const branchSwitchGenerationRef = useRef(0);
  const branchSelectionEpochRef = useRef(0);
  const compactingConversationIdRef = useRef<string | null>(null);
  const queuedCompactionMessageRef = useRef<QueuedCompactionMessage | null>(null);
  const sendQueuedAfterCompactionRef = useRef<((conversation: Conversation) => void) | null>(null);
  const settledCompactionTaskIdsRef = useRef<Set<string>>(new Set());
  const notifiedCompactionTaskIdsRef = useRef<Set<string>>(new Set());
  const streamingEventsRef = useRef<StreamingRenderEvent[]>([]);
  const streamingContentRef = useRef('');

  useEffect(() => {
    return () => {
      onFullscreenChange?.(false);
    };
  }, [onFullscreenChange]);

  useLayoutEffect(() => {
    activeConversationRef.current = activeConversation;
  }, [activeConversation]);

  useLayoutEffect(() => {
    workspaceIdRef.current = workspaceId;
    // This monotonically increasing context prevents an earlier request from
    // winning after the user visits another conversation and comes back.
    branchPointGenerationRef.current += 1;
  }, [activeConversation?.id, workspaceId]);

  useLayoutEffect(() => {
    branchSelectionEpochRef.current += 1;
  }, [activeConversation?.id, workspaceId]);

  useEffect(() => {
    queuedCompactionMessageRef.current = queuedCompactionMessage;
  }, [queuedCompactionMessage]);

  useEffect(() => {
    compactingConversationIdRef.current = compactingConversationId;
  }, [compactingConversationId]);

  useEffect(() => {
    if (needsModel && !desktopRouteActive && !activeConversationId) return;
    onActiveConversationChange?.(activeConversationId);
  }, [activeConversationId, onActiveConversationChange, needsModel, desktopRouteActive]);

  useEffect(() => {
    streamingEventsRef.current = streamingEvents;
  }, [streamingEvents]);

  useEffect(() => {
    streamingContentRef.current = streamingContent;
  }, [streamingContent]);

  const messagesEndRef = useRef<HTMLDivElement>(null);
  const chatMessagesRef = useRef<HTMLDivElement>(null);
  const historyPrependAnchorRef = useRef<{
    key: string;
    offset: number;
    operation: number | null;
  } | null>(null);
  const historyPrependOperationRef = useRef(0);
  const [completedHistoryPrependOperation, setCompletedHistoryPrependOperation] = useState(0);
  const historyAnchorRestoreInProgressRef = useRef(false);
  const userMessageWrapperElementsRef = useRef<Map<string, HTMLDivElement>>(new Map());
  const userMessageWrapperRefCallbacksRef = useRef<
    Map<string, (element: HTMLDivElement | null) => void>
  >(new Map());
  const standaloneLoadGenerationRef = useRef(0);
  const standaloneLoadAbortRef = useRef<AbortController | null>(null);
  const standaloneDetailAbortRef = useRef<AbortController | null>(null);
  const standaloneSummaryRetryAbortRef = useRef<AbortController | null>(null);
  const archiveLoadAbortRef = useRef<AbortController | null>(null);
  const summaryCursorRef = useRef<ConversationCursor | null>(null);
  const standaloneBootstrapCursorRef = useRef<ConversationCursor | null>(null);
  const deletedConversationIdsRef = useRef<Set<string>>(new Set());
  const shouldAutoScrollRef = useRef(true);
  const autoHydratedDeferredEntriesRef = useRef(new Map<string, Set<number>>());
  const [autoHydratingDeferredIndex, setAutoHydratingDeferredIndex] = useState<number | null>(null);
  const autoHydratingDeferredRequestRef = useRef(0);
  const autoHydratingDeferredIndexRef = useRef<number | null>(null);
  const navigatorScrollFrameRef = useRef<number | null>(null);
  const pendingUserMessageNavigationTargetRef = useRef<{
    key: string;
    scrollTop: number;
  } | null>(null);
  const inputRef = useRef<HTMLDivElement>(null);
  const handledFocusComposerRequestRef = useRef(0);
  useEffect(() => {
    if (
      focusComposerRequest > handledFocusComposerRequestRef.current &&
      desktopRouteActive &&
      inputRef.current
    ) {
      handledFocusComposerRequestRef.current = focusComposerRequest;
      inputRef.current.focus();
    }
  }, [
    focusComposerRequest,
    desktopRouteActive,
    activeConversation?.id,
    isInputAreaCollapsed,
    needsModel,
  ]);
  useEffect(() => {
    if (needsModel) {
      setIsInputAreaCollapsed(false);
      setIsMessagesCollapsed(false);
    }
  }, [needsModel, isInputAreaCollapsed, isMessagesCollapsed]);
  const richInputRef = useRef<RichChatInputHandle>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const compactionAbortControllerRef = useRef<AbortController | null>(null);
  const compactionTaskRef = useRef<string | null>(null);
  const processingTaskRef = useRef<string | null>(null);
  const taskStreamVersionRef = useRef<Map<string, number>>(new Map());
  // Tracks which streaming `create_userspace_snapshot` tool_end events have
  // already triggered an `onSnapshotsMaybeChanged` notification, keyed by
  // a stable string per (taskId, eventIndex). Cleared when the task ends.
  const notifiedSnapshotEventKeysRef = useRef<Set<string>>(new Set());
  const titleSourceRef = useRef<Map<string, EventSource>>(new Map());
  // Forward-reference to connectTaskStream so the conversation event SSE
  // handler (defined earlier in the component) can trigger task streaming
  // as soon as a task_started event arrives, without waiting for the
  // periodic task-state poll.
  const connectTaskStreamRef = useRef<((taskId: string, conversationId?: string) => void) | null>(
    null,
  );
  const watchCompactionTaskRef = useRef<((taskId: string, conversationId: string) => void) | null>(
    null,
  );
  const autoCompactionCompletionRef = useRef<{
    conversationId: string;
    messageKey: string;
    completedAt: number;
  } | null>(null);
  const workspaceConversationDropdownRef = useRef<HTMLDivElement>(null);
  const chatMainRef = useRef<HTMLDivElement>(null);
  const selectConversationRequestIdRef = useRef(0);
  const prevSidebarWidth = useRef(280);
  const showSidebarLiveRef = useRef(showSidebar);
  const sidebarWidthLiveRef = useRef(sidebarWidth);
  const prevInputAreaHeight = useRef(MIN_INPUT_AREA_HEIGHT);
  const inputAreaHeightLiveRef = useRef(MIN_INPUT_AREA_HEIGHT);
  const inputAreaCollapsedLiveRef = useRef(false);
  const messagesCollapsedLiveRef = useRef(false);
  const manualResizeLiveRef = useRef(false);
  const composeModeLiveRef = useRef(false);
  const composeRestoreRef = useRef<{
    height: number;
    manual: boolean;
    messagesCollapsed: boolean;
  } | null>(null);
  const composeAutoEnteredRef = useRef(false);
  const pendingPasteCheckRef = useRef(false);
  const markPendingPasteCheck = useCallback(() => {
    pendingPasteCheckRef.current = true;
  }, []);
  const prevInputLengthRef = useRef(0);
  const skipNextLayoutPersistRef = useRef(true);
  const [sendMode, setSendMode] = useChatSendMode(currentUser.id);

  useEffect(() => {
    composeModeLiveRef.current = isComposeMode;
  }, [isComposeMode]);

  useEffect(() => {
    // Expansion is deliberately local to this rendered conversation/panel.
    // Do not carry its temporary dimensions into another chat or user layout.
    const restore = composeRestoreRef.current;
    if (composeModeLiveRef.current && restore) {
      inputAreaHeightLiveRef.current = restore.height;
      manualResizeLiveRef.current = restore.manual;
      messagesCollapsedLiveRef.current = restore.messagesCollapsed;
      setInputAreaHeight(restore.height);
      setIsManualResize(restore.manual);
      setIsMessagesCollapsed(restore.messagesCollapsed);
    }
    composeRestoreRef.current = null;
    composeAutoEnteredRef.current = false;
    pendingPasteCheckRef.current = false;
    if (composeModeLiveRef.current) setIsComposeMode(false);
  }, [activeConversationId, currentUser.id]);

  const getConversationTailKey = useCallback((conversation: Conversation): string | null => {
    const lastMessage = conversation.messages[conversation.messages.length - 1];
    if (!lastMessage) return null;
    return `${lastMessage.message_id ?? lastMessage.timestamp ?? 'none'}:${conversation.messages.length}`;
  }, []);

  const markAutoCompactionCandidate = useCallback(
    (conversation: Conversation) => {
      const tailKey = getConversationTailKey(conversation);
      if (
        !tailKey ||
        conversation.messages[conversation.messages.length - 1]?.role === 'compaction'
      ) {
        return;
      }

      autoCompactionCompletionRef.current = {
        conversationId: conversation.id,
        messageKey: tailKey,
        completedAt: Date.now(),
      };
    },
    [getConversationTailKey],
  );

  useEffect(() => {
    showSidebarLiveRef.current = showSidebar;
  }, [showSidebar]);

  useEffect(() => {
    sidebarWidthLiveRef.current = sidebarWidth;
  }, [sidebarWidth]);

  useEffect(() => {
    inputAreaHeightLiveRef.current = inputAreaHeight;
  }, [inputAreaHeight]);

  useEffect(() => {
    inputAreaCollapsedLiveRef.current = isInputAreaCollapsed;
  }, [isInputAreaCollapsed]);

  useEffect(() => {
    messagesCollapsedLiveRef.current = isMessagesCollapsed;
  }, [isMessagesCollapsed]);

  useEffect(() => {
    manualResizeLiveRef.current = isManualResize;
  }, [isManualResize]);

  useEffect(() => {
    skipNextLayoutPersistRef.current = true;
    const stored = readStoredChatLayout(chatLayoutCookieName);

    if (!stored) {
      setShowSidebar(!embedded);
      setSidebarWidth(280);
      setInputAreaHeight(MIN_INPUT_AREA_HEIGHT);
      setIsInputAreaCollapsed(false);
      setIsMessagesCollapsed(false);
      setIsManualResize(false);
      prevSidebarWidth.current = 280;
      showSidebarLiveRef.current = !embedded;
      sidebarWidthLiveRef.current = 280;
      prevInputAreaHeight.current = MIN_INPUT_AREA_HEIGHT;
      inputAreaHeightLiveRef.current = MIN_INPUT_AREA_HEIGHT;
      inputAreaCollapsedLiveRef.current = false;
      messagesCollapsedLiveRef.current = false;
      manualResizeLiveRef.current = false;
      return;
    }

    const nextSidebarWidth = clampNumber(stored.sidebarWidth, 0, 480);
    const nextInputAreaHeight = Math.max(MIN_INPUT_AREA_HEIGHT, stored.inputAreaHeight);
    const nextIsInputAreaCollapsed = stored.isInputAreaCollapsed;
    const nextIsMessagesCollapsed = nextIsInputAreaCollapsed ? false : stored.isMessagesCollapsed;

    setShowSidebar(embedded ? false : stored.showSidebar);
    setSidebarWidth(nextSidebarWidth);
    showSidebarLiveRef.current = embedded ? false : stored.showSidebar;
    sidebarWidthLiveRef.current = nextSidebarWidth;
    setInputAreaHeight(nextInputAreaHeight);
    setIsInputAreaCollapsed(nextIsInputAreaCollapsed);
    setIsMessagesCollapsed(nextIsMessagesCollapsed);
    setIsManualResize(stored.isManualResize);

    if (nextSidebarWidth >= 120) {
      prevSidebarWidth.current = nextSidebarWidth;
    }
    prevInputAreaHeight.current = nextInputAreaHeight;
    inputAreaHeightLiveRef.current = nextInputAreaHeight;
    inputAreaCollapsedLiveRef.current = nextIsInputAreaCollapsed;
    messagesCollapsedLiveRef.current = nextIsMessagesCollapsed;
    manualResizeLiveRef.current = stored.isManualResize;
  }, [MIN_INPUT_AREA_HEIGHT, chatLayoutCookieName, embedded]);

  useEffect(() => {
    if (embedded || typeof window === 'undefined') {
      return;
    }

    const mediaQuery = window.matchMedia('(max-width: 768px)');

    const collapseOnMobile = (matches: boolean) => {
      if (desktop) {
        setCompactDesktop(matches);
        setDrawerOpen(false);
        return;
      }
      if (matches) {
        setShowSidebar(false);
      }
    };

    collapseOnMobile(mediaQuery.matches);

    const listener = (event: MediaQueryListEvent) => {
      collapseOnMobile(event.matches);
    };

    if (typeof mediaQuery.addEventListener === 'function') {
      mediaQuery.addEventListener('change', listener);
      return () => mediaQuery.removeEventListener('change', listener);
    }

    mediaQuery.addListener(listener);
    return () => mediaQuery.removeListener(listener);
  }, [desktop, embedded]);

  useLayoutEffect(() => {
    if (!desktopRouteActive) {
      setDrawerOpen(false);
      return;
    }
    if (!compactDesktop || !drawerOpen) return;
    drawerRef.current?.focus();
    const handleDrawerKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented) return;
      if (event.key === 'Escape') {
        event.preventDefault();
        setDrawerOpen(false);
        sidebarToggleRef.current?.focus();
        return;
      }
      if (event.key !== 'Tab') return;
      const drawer = drawerRef.current;
      if (!drawer) return;
      const focusable = Array.from(
        drawer.querySelectorAll<HTMLElement>(
          'a[href], button:not(:disabled), input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex]:not([tabindex="-1"])',
        ),
      ).filter((element) => {
        const style = getComputedStyle(element);
        return element.tabIndex >= 0 && style.display !== 'none' && style.visibility !== 'hidden';
      });
      const index = focusable.indexOf(document.activeElement as HTMLElement);
      if (!focusable.length) {
        event.preventDefault();
        drawer.focus();
      } else if (event.shiftKey && index <= 0) {
        event.preventDefault();
        focusable[focusable.length - 1].focus();
      } else if (!event.shiftKey && (index === -1 || index === focusable.length - 1)) {
        event.preventDefault();
        focusable[0].focus();
      }
    };
    document.addEventListener('keydown', handleDrawerKeyDown);
    return () => document.removeEventListener('keydown', handleDrawerKeyDown);
  }, [compactDesktop, desktopRouteActive, drawerOpen]);

  useEffect(() => {
    if (skipNextLayoutPersistRef.current) {
      skipNextLayoutPersistRef.current = false;
      return;
    }

    const persisted: StoredChatLayout = {
      showSidebar: embedded ? false : showSidebar,
      sidebarWidth: clampNumber(sidebarWidth, 0, 480),
      inputAreaHeight: Math.max(
        MIN_INPUT_AREA_HEIGHT,
        isComposeMode ? (composeRestoreRef.current?.height ?? inputAreaHeight) : inputAreaHeight,
      ),
      isInputAreaCollapsed,
      isMessagesCollapsed: isInputAreaCollapsed
        ? false
        : isComposeMode
          ? (composeRestoreRef.current?.messagesCollapsed ?? isMessagesCollapsed)
          : isMessagesCollapsed,
      isManualResize: isComposeMode
        ? (composeRestoreRef.current?.manual ?? isManualResize)
        : isManualResize,
    };

    setSessionCookieValue(chatLayoutCookieName, JSON.stringify(persisted));
  }, [
    MIN_INPUT_AREA_HEIGHT,
    chatLayoutCookieName,
    embedded,
    inputAreaHeight,
    isComposeMode,
    isInputAreaCollapsed,
    isManualResize,
    isMessagesCollapsed,
    showSidebar,
    sidebarWidth,
  ]);

  const handleResizeSidebar = useCallback(
    (delta: number) => {
      if (embedded) return;
      setSidebarWidth((prev) => {
        const next = Math.min(480, Math.max(0, prev + delta));
        if (next < 120) {
          if (prev >= 120) prevSidebarWidth.current = prev;
          showSidebarLiveRef.current = false;
          sidebarWidthLiveRef.current = prevSidebarWidth.current || prev || 280;
          setShowSidebar(false);
          return prevSidebarWidth.current || prev || 280;
        }
        prevSidebarWidth.current = next;
        showSidebarLiveRef.current = true;
        sidebarWidthLiveRef.current = next;
        return next;
      });
    },
    [embedded],
  );

  const handleResizeSidebarTo = useCallback(
    (nextValue: number) => {
      if (embedded) return;
      if (nextValue <= 0) {
        const restored = showSidebar
          ? sidebarWidth
          : prevSidebarWidth.current || sidebarWidth || 280;
        if (restored >= 120) {
          prevSidebarWidth.current = restored;
        }
        showSidebarLiveRef.current = false;
        sidebarWidthLiveRef.current = restored;
        setShowSidebar(false);
        return;
      }

      const next = Math.min(480, Math.max(180, nextValue));
      prevSidebarWidth.current = next;
      showSidebarLiveRef.current = true;
      sidebarWidthLiveRef.current = next;
      setShowSidebar(true);
      setSidebarWidth(next);
    },
    [embedded, showSidebar, sidebarWidth],
  );

  const commitResizeSidebar = useCallback(() => {
    setShowSidebar(showSidebarLiveRef.current);
    setSidebarWidth(sidebarWidthLiveRef.current);
  }, []);

  const getMaxInputAreaHeight = useCallback(() => {
    const chatMain = chatMainRef.current;
    if (!chatMain) return 600;

    const containerHeight = chatMain.clientHeight;
    let occupiedHeight = 0;

    for (const child of Array.from(chatMain.children)) {
      const el = child as HTMLElement;
      if (el.classList.contains('chat-input-area')) continue;
      // The transcript is the flex sibling displaced by the composer, not
      // fixed overhead. Counting it here makes the composer cap depend on its
      // current content/viewport height.
      if (el.classList.contains('chat-message-region')) continue;
      occupiedHeight += el.getBoundingClientRect().height;
    }

    const style = getComputedStyle(chatMain);
    const gap = parseFloat(style.rowGap || style.gap) || 0;
    const visibleChildren = Array.from(chatMain.children).filter(
      (child) => (child as HTMLElement).offsetParent !== null,
    ).length;
    return Math.max(0, containerHeight - occupiedHeight - gap * Math.max(0, visibleChildren - 1));
  }, []);

  const measureNaturalComposerHeight = useCallback(
    (editor = inputRef.current) => {
      if (!editor) return { needed: MIN_INPUT_AREA_HEIGHT, minimumNeeded: MIN_INPUT_AREA_HEIGHT };

      const px = (value: string) => Number.parseFloat(value) || 0;
      const verticalBoxOverhead = (element: HTMLElement) => {
        const style = getComputedStyle(element);
        return (
          px(style.paddingTop) +
          px(style.paddingBottom) +
          px(style.borderTopWidth) +
          px(style.borderBottomWidth)
        );
      };
      const verticalGap = (element: HTMLElement) => {
        const style = getComputedStyle(element);
        return px(style.rowGap || style.gap);
      };

      const area = editor.closest('.chat-input-area') as HTMLElement | null;
      const card = editor.closest('.chat-composer-card') as HTMLElement | null;
      const field = editor.closest('.chat-input-field') as HTMLElement | null;
      const footer = card?.querySelector<HTMLElement>('[data-chat-composer-footer]') ?? null;
      const previews = card?.querySelector<HTMLElement>('.chat-composer-attachments') ?? null;
      const readOnlyNote = area?.querySelector<HTMLElement>(':scope > .chat-readonly-note') ?? null;
      const modelNotice =
        area?.querySelector<HTMLElement>(
          ':scope > #desktop-chat-needs-model, :scope > #desktop-chat-model-unavailable',
        ) ?? null;

      const editorStyle = getComputedStyle(editor);
      const minimumEditorHeight = Math.max(px(editorStyle.minHeight), px(editorStyle.lineHeight));
      const previousScrollTop = field?.scrollTop ?? 0;
      const previousFlex = editor.style.flex;
      const previousHeight = editor.style.height;
      let naturalHeight: number;
      try {
        editor.style.flex = '0 0 auto';
        editor.style.height = 'auto';
        naturalHeight = editor.scrollHeight;
      } finally {
        editor.style.flex = previousFlex;
        editor.style.height = previousHeight;
        if (field && previousScrollTop > 0 && field.scrollTop !== previousScrollTop) {
          field.scrollTop = previousScrollTop;
        }
      }
      const editorHeight = Math.max(naturalHeight, minimumEditorHeight);
      const fieldOverhead = field ? verticalBoxOverhead(field) : 0;
      const footerHeight = footer?.getBoundingClientRect().height ?? 0;
      // The preview row is always mounted, but :empty hides it. Treating its
      // constrained box as content when empty recreates the initial clipping bug.
      const previewHeight = previews?.childElementCount
        ? previews.getBoundingClientRect().height
        : 0;
      const cardChildren = 2 + (previewHeight > 0 ? 1 : 0);
      const cardOverhead = card
        ? verticalBoxOverhead(card) + verticalGap(card) * Math.max(0, cardChildren - 1)
        : 0;
      const fixedCardHeight = fieldOverhead + footerHeight + previewHeight + cardOverhead;
      const readOnlyHeight = readOnlyNote?.getBoundingClientRect().height ?? 0;
      const modelNoticeHeight = modelNotice?.getBoundingClientRect().height ?? 0;
      const areaChildren = 1 + (readOnlyHeight > 0 ? 1 : 0) + (modelNoticeHeight > 0 ? 1 : 0);
      const areaOverhead = area
        ? verticalBoxOverhead(area) +
          verticalGap(area) * Math.max(0, areaChildren - 1) +
          readOnlyHeight +
          modelNoticeHeight
        : 0;

      return {
        needed: Math.ceil(editorHeight + fixedCardHeight + areaOverhead),
        minimumNeeded: Math.ceil(minimumEditorHeight + fixedCardHeight + areaOverhead),
      };
    },
    [MIN_INPUT_AREA_HEIGHT],
  );

  const isPointerOnScrollbarOrInlineEndPadding = (field: HTMLElement, clientX: number): boolean => {
    if (field.scrollHeight <= field.clientHeight) return false;
    const rect = field.getBoundingClientRect();
    const fieldStyle = getComputedStyle(field);
    const isRtl = fieldStyle.direction === 'rtl';
    const contentLeft = rect.left + field.clientLeft;
    const contentRight = contentLeft + field.clientWidth;
    if (clientX < contentLeft || clientX >= contentRight) return true;
    const inlineEndPadding =
      Number.parseFloat(isRtl ? fieldStyle.paddingLeft : fieldStyle.paddingRight) || 0;
    if (inlineEndPadding <= 0) return false;
    return isRtl
      ? clientX < contentLeft + inlineEndPadding
      : clientX >= contentRight - inlineEndPadding;
  };

  const handleInputFieldMouseDown = (event: ReactMouseEvent<HTMLDivElement>) => {
    if (
      isReadOnly ||
      event.button !== 0 ||
      event.shiftKey ||
      event.target !== event.currentTarget
    ) {
      return;
    }
    const editor = inputRef.current;
    if (!editor) return;
    const field = event.currentTarget;
    if (isPointerOnScrollbarOrInlineEndPadding(field, event.clientX)) return;
    event.preventDefault();
    if (document.activeElement !== editor) {
      richInputRef.current?.focusAtEnd();
      field.scrollTop = field.scrollHeight;
    }
  };

  const getStructuralMinimumInputHeight = useCallback(() => {
    const available = getMaxInputAreaHeight();
    const { minimumNeeded } = measureNaturalComposerHeight();
    return Math.min(available, Math.max(MIN_INPUT_AREA_HEIGHT, minimumNeeded));
  }, [MIN_INPUT_AREA_HEIGHT, getMaxInputAreaHeight, measureNaturalComposerHeight]);

  const getComposeTargetHeight = useCallback(
    (editor = inputRef.current) => {
      const available = getMaxInputAreaHeight();
      const { needed, minimumNeeded } = measureNaturalComposerHeight(editor);
      const base = Math.floor(available * 0.75);
      const ceiling = Math.max(base, available - 80);
      return Math.min(available, ceiling, Math.max(minimumNeeded, base, needed));
    },
    [getMaxInputAreaHeight, measureNaturalComposerHeight],
  );

  const resizeInputAreaTo = useCallback(
    (nextValue: number) => {
      if (isComposeMode) {
        composeRestoreRef.current = null;
        composeAutoEnteredRef.current = false;
        setIsComposeMode(false);
      }
      const inputArea = chatMainRef.current?.querySelector(
        '.chat-input-area',
      ) as HTMLElement | null;
      const messages = chatMainRef.current?.querySelector('.chat-messages') as HTMLElement | null;
      if (nextValue <= 0) {
        if (
          !inputAreaCollapsedLiveRef.current &&
          inputAreaHeightLiveRef.current > MIN_INPUT_AREA_HEIGHT
        ) {
          prevInputAreaHeight.current = inputAreaHeightLiveRef.current;
        }
        inputAreaCollapsedLiveRef.current = true;
        messagesCollapsedLiveRef.current = false;
        manualResizeLiveRef.current = false;
        if (inputArea) inputArea.style.display = 'none';
        if (messages) messages.style.display = '';
        return;
      }

      const maxInputHeight = getMaxInputAreaHeight();
      const minimumInputHeight = getStructuralMinimumInputHeight();
      const next = Math.min(maxInputHeight, Math.max(minimumInputHeight, nextValue));
      inputAreaHeightLiveRef.current = next;
      inputAreaCollapsedLiveRef.current = false;
      messagesCollapsedLiveRef.current = false;
      manualResizeLiveRef.current = true;
      prevInputAreaHeight.current = next;
      if (inputArea) {
        inputArea.style.display = '';
        inputArea.style.flex = '';
        inputArea.style.height = `${next}px`;
        inputArea.style.minHeight = `${next}px`;
      }
      if (messages) messages.style.display = '';
    },
    [MIN_INPUT_AREA_HEIGHT, getMaxInputAreaHeight, getStructuralMinimumInputHeight, isComposeMode],
  );

  const handleResizeInputArea = useCallback(
    (delta: number) => {
      if (isComposeMode) {
        composeRestoreRef.current = null;
        composeAutoEnteredRef.current = false;
        setIsComposeMode(false);
      }
      const inputArea = chatMainRef.current?.querySelector(
        '.chat-input-area',
      ) as HTMLElement | null;
      const messages = chatMainRef.current?.querySelector('.chat-messages') as HTMLElement | null;
      const prev = inputAreaHeightLiveRef.current;
      const proposed = prev - delta;
      const minInputHeight = getStructuralMinimumInputHeight();
      const draggingDown = delta > 0;
      const draggingUp = delta < 0;
      const atMinHeight = prev <= minInputHeight;
      const crossedCollapseThreshold = proposed < INPUT_AREA_COLLAPSE_THRESHOLD;

      if (draggingDown && (atMinHeight || crossedCollapseThreshold)) {
        if (!inputAreaCollapsedLiveRef.current && prev > MIN_INPUT_AREA_HEIGHT) {
          prevInputAreaHeight.current = prev;
        }
        inputAreaCollapsedLiveRef.current = true;
        messagesCollapsedLiveRef.current = false;
        manualResizeLiveRef.current = false;
        if (inputArea) inputArea.style.display = 'none';
        if (messages) messages.style.display = '';
        return;
      }

      const maxInputHeight = getMaxInputAreaHeight();

      if (draggingUp && proposed >= maxInputHeight) {
        if (!messagesCollapsedLiveRef.current) {
          prevInputAreaHeight.current = prev;
        }
        inputAreaHeightLiveRef.current = maxInputHeight;
        inputAreaCollapsedLiveRef.current = false;
        messagesCollapsedLiveRef.current = true;
        manualResizeLiveRef.current = false;
        if (inputArea) {
          inputArea.style.display = '';
          inputArea.style.height = '';
          inputArea.style.minHeight = 'auto';
          inputArea.style.flex = '1';
        }
        if (messages) messages.style.display = 'none';
        return;
      }

      resizeInputAreaTo(proposed);
    },
    [
      INPUT_AREA_COLLAPSE_THRESHOLD,
      MIN_INPUT_AREA_HEIGHT,
      getMaxInputAreaHeight,
      getStructuralMinimumInputHeight,
      isComposeMode,
      resizeInputAreaTo,
    ],
  );

  const commitResizeInputArea = useCallback(() => {
    setInputAreaHeight(inputAreaHeightLiveRef.current);
    setIsInputAreaCollapsed(inputAreaCollapsedLiveRef.current);
    setIsMessagesCollapsed(
      inputAreaCollapsedLiveRef.current ? false : messagesCollapsedLiveRef.current,
    );
    setIsManualResize(manualResizeLiveRef.current);
  }, []);

  const enterComposeMode = useCallback(
    (source: 'manual' | 'paste') => {
      composeAutoEnteredRef.current = source === 'paste';
      composeRestoreRef.current = {
        height: inputAreaHeightLiveRef.current,
        manual: manualResizeLiveRef.current,
        messagesCollapsed: messagesCollapsedLiveRef.current,
      };
      const target = getComposeTargetHeight();
      inputAreaHeightLiveRef.current = target;
      messagesCollapsedLiveRef.current = false;
      setInputAreaHeight(target);
      setIsMessagesCollapsed(false);
      setIsComposeMode(true);
    },
    [getComposeTargetHeight],
  );

  const exitComposeMode = useCallback(() => {
    const restore = composeRestoreRef.current;
    if (restore) {
      inputAreaHeightLiveRef.current = restore.height;
      manualResizeLiveRef.current = restore.manual;
      messagesCollapsedLiveRef.current = restore.messagesCollapsed;
      setInputAreaHeight(restore.height);
      setIsManualResize(restore.manual);
      setIsMessagesCollapsed(restore.messagesCollapsed);
    }
    composeRestoreRef.current = null;
    composeAutoEnteredRef.current = false;
    setIsComposeMode(false);
  }, []);

  const toggleComposeMode = useCallback(() => {
    if (isMessagesCollapsed) {
      composeAutoEnteredRef.current = false;
      resizeInputAreaTo(prevInputAreaHeight.current || MIN_INPUT_AREA_HEIGHT);
      commitResizeInputArea();
      return;
    }
    if (isComposeMode) {
      exitComposeMode();
      return;
    }
    enterComposeMode('manual');
  }, [
    MIN_INPUT_AREA_HEIGHT,
    commitResizeInputArea,
    enterComposeMode,
    exitComposeMode,
    isComposeMode,
    isMessagesCollapsed,
    resizeInputAreaTo,
  ]);

  const clampInChatSearchInlineWidth = useCallback(
    (width: number) => Math.round(Math.max(220, Math.min(720, width))),
    [],
  );

  const clampInChatSearchInlineHeight = useCallback(
    (height: number) => Math.round(Math.max(30, Math.min(260, height))),
    [],
  );

  const getInChatSearchInlineSize = useCallback(() => {
    const autoInlineWidth = Math.min(
      520,
      Math.max(220, 170 + Math.max(8, inChatSearchQuery.trim().length) * 7.5),
    );

    return {
      width: inChatSearchInlineSize?.width ?? autoInlineWidth,
      height: inChatSearchInlineSize?.height ?? 30,
    };
  }, [inChatSearchInlineSize, inChatSearchQuery]);

  const resizeInChatSearchWidthTo = useCallback(
    (nextWidth: number) => {
      const current = getInChatSearchInlineSize();
      setInChatSearchInlineSize({
        width: clampInChatSearchInlineWidth(nextWidth),
        height: current.height,
      });
    },
    [clampInChatSearchInlineWidth, getInChatSearchInlineSize],
  );

  const resizeInChatSearchHeightTo = useCallback(
    (nextHeight: number) => {
      const current = getInChatSearchInlineSize();
      setInChatSearchInlineSize({
        width: current.width,
        height: clampInChatSearchInlineHeight(nextHeight),
      });
    },
    [clampInChatSearchInlineHeight, getInChatSearchInlineSize],
  );

  // Adjust the input area container height to fit the composer content.
  // The composer (a contentEditable div) grows with its inline content,
  // including any inline reference chips; this function manages the container.
  const autoResizeInput = useCallback(
    (el?: HTMLDivElement | null) => {
      const editor = el ?? inputRef.current;
      if (!editor) return;
      // A suspended desktop workbench has no layout. Preserve its last usable
      // height while the draft is restored, even if no resize frame is delivered.
      if (desktopLaunchId && !chatMainRef.current?.clientHeight) return;

      if (isComposeMode) {
        const target = getComposeTargetHeight(editor);
        if (inputAreaHeightLiveRef.current !== target) {
          inputAreaHeightLiveRef.current = target;
          setInputAreaHeight(target);
        }
        return;
      }

      const currentLength = editor.textContent?.length ?? 0;

      if (isManualResize) {
        if (currentLength === 0 && prevInputLengthRef.current > 0) {
          manualResizeLiveRef.current = false;
          inputAreaHeightLiveRef.current = MIN_INPUT_AREA_HEIGHT;
          setIsManualResize(false);
          setInputAreaHeight(MIN_INPUT_AREA_HEIGHT);
        }
        prevInputLengthRef.current = currentLength;
        return;
      }

      prevInputLengthRef.current = currentLength;

      const wrapper = editor.closest('.chat-input-area') as HTMLElement | null;
      const { needed, minimumNeeded } = measureNaturalComposerHeight(editor);

      // Normal drafting gets about half the panel. The structural one-line
      // minimum (footer, previews, gaps, borders, and area chrome) takes
      // precedence when the panel has room, but never exceeds that panel.
      const rawMax = getMaxInputAreaHeight();
      const minimum = Math.min(MIN_INPUT_AREA_HEIGHT, rawMax);
      const maxInputHeight = isManualResize
        ? rawMax
        : Math.min(rawMax, Math.max(minimum, minimumNeeded, Math.floor(rawMax * 0.5)));
      const target = Math.min(maxInputHeight, Math.max(minimum, needed));
      inputAreaHeightLiveRef.current = target;

      setInputAreaHeight((prev) => {
        if (prev === target) return prev;
        // Enable transition classes for content-driven resize only
        const shrinking = target < prev;
        setAutoResizeState(shrinking ? 'shrinking' : 'growing');

        const cleanup = () => {
          setAutoResizeState(null);
          wrapper?.removeEventListener('transitionend', cleanup);
        };
        wrapper?.addEventListener('transitionend', cleanup, { once: true });
        // Fallback removal in case transitionend doesn't fire
        setTimeout(cleanup, shrinking ? 80 : 180);

        return target;
      });
    },
    [
      MIN_INPUT_AREA_HEIGHT,
      desktopLaunchId,
      getComposeTargetHeight,
      getMaxInputAreaHeight,
      isComposeMode,
      isManualResize,
      measureNaturalComposerHeight,
    ],
  );

  useLayoutEffect(() => {
    const panel = chatMainRef.current;
    const editor = inputRef.current;
    if (!panel || !editor || desktopReconnecting) return;

    const syncHeight = () => {
      if (desktopLaunchId && !panel.clientHeight) return;
      const available = getMaxInputAreaHeight();
      if (isComposeMode) {
        const target = getComposeTargetHeight(editor);
        if (inputAreaHeightLiveRef.current !== target) {
          inputAreaHeightLiveRef.current = target;
          setInputAreaHeight(target);
        }
        return;
      }
      if (manualResizeLiveRef.current) {
        const target = Math.min(
          available,
          Math.max(getStructuralMinimumInputHeight(), inputAreaHeightLiveRef.current),
        );
        if (inputAreaHeightLiveRef.current !== target) {
          inputAreaHeightLiveRef.current = target;
          setInputAreaHeight(target);
        }
        return;
      }
      autoResizeInput(editor);
    };

    syncHeight();
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(syncHeight);
    observer.observe(panel);
    const footer = panel.querySelector<HTMLElement>('[data-chat-composer-footer]');
    const previews = panel.querySelector<HTMLElement>('.chat-composer-attachments');
    const area = editor.closest('.chat-input-area');
    const modelNotice = area?.querySelector<HTMLElement>(
      ':scope > #desktop-chat-needs-model, :scope > #desktop-chat-model-unavailable',
    );
    if (footer) observer.observe(footer);
    if (previews) observer.observe(previews);
    if (modelNotice) observer.observe(modelNotice);
    return () => observer.disconnect();
  }, [
    activeConversationId,
    autoResizeInput,
    desktopLaunchId,
    desktopReconnecting,
    getComposeTargetHeight,
    getMaxInputAreaHeight,
    getStructuralMinimumInputHeight,
    isComposeMode,
    isReadOnly,
    measureNaturalComposerHeight,
    needsModel,
    desktopModelUnavailable,
    renderedConversation,
  ]);

  // Cover composer changes (typing, programmatic clears, conversation switch,
  // and inline chip add/remove — all of which change the segment model).
  useLayoutEffect(() => {
    messageSegmentsRef.current = messageSegments;
    autoResizeInput();
    if (pendingPasteCheckRef.current) {
      pendingPasteCheckRef.current = false;
      const editor = inputRef.current;
      const { needed } = measureNaturalComposerHeight(editor);
      if (
        editor &&
        needed > inputAreaHeightLiveRef.current &&
        !isComposeMode &&
        !isMessagesCollapsed &&
        !isReadOnly
      ) {
        enterComposeMode('paste');
        const field = editor.closest('.chat-input-field') as HTMLElement | null;
        if (field) field.scrollTop = field.scrollHeight;
      }
    }
    if (isComposeMode && composeAutoEnteredRef.current && segmentsAreEmpty(messageSegments)) {
      exitComposeMode();
    }
  }, [
    autoResizeInput,
    enterComposeMode,
    exitComposeMode,
    isComposeMode,
    isMessagesCollapsed,
    isReadOnly,
    needsModel,
    desktopReconnecting,
    measureNaturalComposerHeight,
    messageSegments,
  ]);

  useLayoutEffect(() => {
    attachmentsRef.current = attachments;
  }, [attachments]);

  // onChange from the rich composer: update the segment model and resize.
  const handleSegmentsChange = useCallback(
    (next: RichChatSegment[]) => {
      messageSegmentsRef.current = next;
      setMessageSegments(next);
      if (draftKey) writePersonalDraft(draftKey, segmentsToPlainText(next));
      autoResizeInput();
    },
    [autoResizeInput, draftKey],
  );

  const handleRemoveComposerReference = useCallback((referenceId: string) => {
    setMessageSegments((current) =>
      current.filter((segment) => segment.type !== 'ref' || segment.reference.id !== referenceId),
    );
  }, []);

  // Insert a context reference chip into the active composer's caret. Performs
  // dedup so a file reference for a path already present is ignored, and the
  // same active selection gesture updates the existing chip in place. The
  // decision is made against the live segment ref so the insert-vs-update
  // branch is taken synchronously. Routes to whichever composer (main message
  // box or the edit-a-previous-message box) the user last focused.
  const insertComposerReference = useCallback(
    (candidate: ChatContextReference) => {
      const editing = activeComposerRef.current === 'edit' && editingMessageIdx !== null;
      const current = editing ? editMessageSegmentsRef.current : messageSegmentsRef.current;
      const applySegments = (next: RichChatSegment[]) => {
        if (editing) {
          editMessageSegmentsRef.current = next;
          setEditMessageSegments(next);
        } else {
          messageSegmentsRef.current = next;
          setMessageSegments(next);
        }
      };
      const targetInput = editing ? editRichInputRef.current : richInputRef.current;

      const findMatchIndex = (): number => {
        if (candidate.source === 'file') {
          return current.findIndex(
            (segment) =>
              segment.type === 'ref' &&
              segment.reference.source === 'file' &&
              segment.reference.path === candidate.path,
          );
        }
        const candidateStart = candidate.startLine ?? 0;
        const candidateEnd = candidate.endLine ?? candidateStart;
        return current.findIndex((segment) => {
          if (segment.type !== 'ref') return false;
          const ref = segment.reference;
          if (ref.source !== 'selection' || ref.path !== candidate.path) return false;
          const refStart = ref.startLine ?? 0;
          const refEnd = ref.endLine ?? refStart;
          return (
            ref.id === candidate.id || (candidateStart === refStart && candidateEnd === refEnd)
          );
        });
      };

      const matchIndex = findMatchIndex();

      if (matchIndex >= 0) {
        // Update the existing chip in place (file refs keep their existing chip;
        // selection refs keep one chip per exact range or active drag gesture).
        if (candidate.source === 'file') {
          return;
        }
        const next = [...current];
        next[matchIndex] = { type: 'ref', reference: candidate };
        applySegments(next);
        return;
      }

      // Brand-new reference: insert a chip at the active composer's caret. The
      // rich input calls back through onChange to update the segment model + ref.
      targetInput?.insertReferenceAtCaret(candidate);
    },
    [editingMessageIdx],
  );

  useEffect(() => {
    if (!onRegisterContextReferenceInserter) return;
    onRegisterContextReferenceInserter(insertComposerReference);
    return () => onRegisterContextReferenceInserter(null);
  }, [insertComposerReference, onRegisterContextReferenceInserter]);

  // Report the currently-referenced files so the workspace can disable the
  // "add to context" button for files already present.
  useEffect(() => {
    if (!onContextReferencesChange) return;
    const refs = (editingMessageIdx !== null ? editMessageSegments : messageSegments)
      .filter((s): s is { type: 'ref'; reference: ChatContextReference } => s.type === 'ref')
      .map((s) => s.reference);
    onContextReferencesChange(refs);
  }, [messageSegments, editMessageSegments, editingMessageIdx, onContextReferencesChange]);

  useEffect(() => {
    if (!isWorkspaceConversationMenuOpen) return;

    const handleClickOutside = (event: MouseEvent) => {
      if (
        workspaceConversationDropdownRef.current &&
        !workspaceConversationDropdownRef.current.contains(event.target as Node)
      ) {
        setIsWorkspaceConversationMenuOpen(false);
      }
    };

    const handleEscape = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setIsWorkspaceConversationMenuOpen(false);
      }
    };

    document.addEventListener('mousedown', handleClickOutside);
    document.addEventListener('keydown', handleEscape);

    return () => {
      document.removeEventListener('mousedown', handleClickOutside);
      document.removeEventListener('keydown', handleEscape);
    };
  }, [isWorkspaceConversationMenuOpen]);

  useEffect(() => {
    if (!isWorkspaceConversationMenuOpen) {
      setWorkspaceConversationSearchQuery('');
      return;
    }
    const handle = setTimeout(() => {
      workspaceConversationSearchInputRef.current?.focus();
    }, 0);
    return () => clearTimeout(handle);
  }, [isWorkspaceConversationMenuOpen]);

  useEffect(() => {
    setIsWorkspaceConversationMenuOpen(false);
  }, [activeConversation?.id, workspaceId, embedded]);

  const getOwnerKey = useCallback(
    (conv: Conversation | ConversationSummary) => conv.username || conv.user_id || 'unknown',
    [],
  );

  const getOwnerLabel = useCallback(
    (conv: Conversation | ConversationSummary) =>
      conv.display_name || conv.username || 'Unknown user',
    [],
  );

  const defaultContextLimit = useMemo(() => {
    const maxAvailableLimit = availableModels.reduce((max, model) => {
      const limit = Number(model.context_limit || 0);
      return Number.isFinite(limit) ? Math.max(max, limit) : max;
    }, 0);
    return Math.max(DEFAULT_CONTEXT_LIMIT, maxAvailableLimit);
  }, [availableModels]);

  useEffect(() => {
    if (!isAdmin) {
      if (Object.keys(collapsedGroups).length > 0) {
        setCollapsedGroups({});
      }
      return;
    }

    setCollapsedGroups((prev) => {
      const next = { ...prev };
      let changed = false;

      conversations.forEach((conv) => {
        const key = getOwnerKey(conv);
        if (!(key in next)) {
          next[key] = conv.user_id !== currentUser.id; // current user's group expanded by default
          changed = true;
        }
      });

      return changed ? next : prev;
    });
  }, [collapsedGroups, conversations, currentUser.id, getOwnerKey, isAdmin]);

  const toggleGroup = useCallback((key: string) => {
    setCollapsedGroups((prev) => ({ ...prev, [key]: !prev[key] }));
  }, []);

  // Preserve partial assistant output locally when server state lags behind stream completion/cancel.
  const buildFallbackAssistantFromStreaming = useCallback((): ChatMessage | null => {
    const sourceEvents = streamingEventsRef.current;
    const sourceContent = streamingContentRef.current;

    if (sourceEvents.length === 0 && !sourceContent.trim()) return null;

    const events: MessageEvent[] = [];
    let textContent = '';

    for (const ev of sourceEvents) {
      if (ev.type === 'content') {
        textContent += ev.content;
        events.push({ type: 'content', content: ev.content });
      } else if (getReasoningEventContent(ev)) {
        events.push({
          type: 'reasoning',
          channel: 'analysis',
          content: getReasoningEventContent(ev),
          duration_seconds: getReasoningEventDurationSeconds(ev),
        });
      } else if (ev.type === 'tool') {
        events.push({
          type: 'tool',
          tool: ev.toolCall.tool,
          input: ev.toolCall.input,
          output: ev.toolCall.output,
          presentation: ev.toolCall.presentation,
          connection: ev.toolCall.connection,
          mcp: ev.toolCall.mcp,
        });
      }
    }

    const content = textContent || sourceContent;
    if (!content.trim() && events.length === 0) return null;

    return {
      role: 'assistant',
      content,
      timestamp: new Date().toISOString(),
      events: events.length > 0 ? events : undefined,
    };
  }, []);

  const applyFallbackAssistantIfNeeded = useCallback(
    (conversation: Conversation): Conversation => {
      const fallback = buildFallbackAssistantFromStreaming();
      if (!fallback) return conversation;

      const lastMessage = conversation.messages[conversation.messages.length - 1];
      if (lastMessage?.role === 'assistant') return conversation;

      return {
        ...conversation,
        messages: [...conversation.messages, fallback],
      };
    },
    [buildFallbackAssistantFromStreaming],
  );

  // Live notification: as the agent stream lands a completed
  // `create_userspace_snapshot` tool call, tell the parent so the snapshots
  // panel can refresh in real time. Dedup per (taskId, eventIndex) so we
  // only fire once per snapshot, even across re-renders.
  useEffect(() => {
    if (!onSnapshotsMaybeChanged) return;
    if (!streamingEvents.length) return;
    const taskId = processingTaskRef.current ?? activeTask?.id ?? 'idle';
    let fired = false;
    streamingEvents.forEach((ev, idx) => {
      if (ev.type !== 'tool') return;
      if (ev.toolCall.tool !== 'create_userspace_snapshot') return;
      if (ev.toolCall.status !== 'complete') return;
      const key = `${taskId}:${idx}`;
      if (notifiedSnapshotEventKeysRef.current.has(key)) return;
      notifiedSnapshotEventKeysRef.current.add(key);
      fired = true;
    });
    if (fired) {
      try {
        onSnapshotsMaybeChanged();
      } catch (err) {
        console.warn('onSnapshotsMaybeChanged threw:', err);
      }
    }
  }, [streamingEvents, onSnapshotsMaybeChanged, activeTask?.id]);

  // Reset the dedup set whenever the active task changes (or clears) so a
  // new turn starts fresh.
  useEffect(() => {
    notifiedSnapshotEventKeysRef.current.clear();
  }, [activeTask?.id]);

  // Memoized consolidated segments for streaming. Ordinary tool calls can stay
  // inline inside active reasoning; visualization artifacts render standalone.
  const consolidatedSegments = useMemo((): StreamingSegment[] => {
    if (!streamingEvents.length) {
      return streamingContent.trim() ? [{ type: 'content', content: streamingContent }] : [];
    }

    const segments: StreamingSegment[] = [];
    let currentContent = '';
    let currentReasoning = '';
    let currentReasoningParts: ReasoningPart[] = [];
    let currentReasoningDurationSeconds: number | undefined;
    let hasFinalContentEvent = false;

    // Flush accumulated reasoning into a NEW reasoning segment (adjacent reasoning merges, non-adjacent stays separate)
    const flushReasoning = (isComplete: boolean) => {
      if (!currentReasoning) return;
      const seg: StreamingSegment = {
        type: 'reasoning',
        content: currentReasoning,
        isComplete,
        durationSeconds: currentReasoningDurationSeconds,
        reasoningParts:
          currentReasoningParts.length > 0
            ? [...currentReasoningParts]
            : [{ type: 'text', text: currentReasoning }],
      };
      segments.push(seg);
      currentReasoning = '';
      currentReasoningParts = [];
      currentReasoningDurationSeconds = undefined;
    };

    const flushContent = () => {
      if (!currentContent) return;
      segments.push({ type: 'content', content: currentContent });
      currentContent = '';
    };

    for (const ev of streamingEvents) {
      const channel = getChatEventChannel(ev);
      const reasoningContent = getReasoningEventContent(ev);
      if (channel === 'analysis' && reasoningContent) {
        // Flush any pending content first — content breaks reasoning adjacency
        flushContent();
        // Accumulate reasoning (adjacent reasoning events merge)
        currentReasoning += reasoningContent;
        const lastPart = currentReasoningParts[currentReasoningParts.length - 1];
        if (lastPart && lastPart.type === 'text') {
          lastPart.text = (lastPart.text || '') + reasoningContent;
        } else {
          currentReasoningParts.push({ type: 'text', text: reasoningContent });
        }
        const durationSeconds = getReasoningEventDurationSeconds(ev);
        if (typeof durationSeconds === 'number') {
          currentReasoningDurationSeconds = durationSeconds;
        }
      } else if (channel === 'final' && ev.type === 'content') {
        hasFinalContentEvent = true;
        // Flush any pending reasoning — it's now complete since content follows
        flushReasoning(true);
        // Accumulate content
        currentContent += ev.content;
      } else if (channel === 'commentary' && ev.type === 'tool') {
        // The subagent handoff is rendered inside the spawn_subagents subagent
        // card (subagent-handoff-output container); never duplicate it as a
        // standalone card in the parent's own message stream.
        if (ev.toolCall.tool === SUBAGENT_HANDOFF_TOOL_ID) {
          continue;
        }
        if (
          currentReasoning &&
          ev.toolCall.tool !== WORKSPACE_SUBAGENTS_TOOL_ID &&
          !isVisualizationToolCall(ev.toolCall) &&
          !isModelArtifactToolCall(ev.toolCall)
        ) {
          currentReasoningParts.push({ type: 'tool', toolCall: ev.toolCall });
        } else {
          flushReasoning(true);
          flushContent();
          pushSubagentToolSegment(segments, ev.toolCall);
        }
      }
    }

    // Flush remaining reasoning (still streaming, not yet complete)
    flushReasoning(false);
    if (!hasFinalContentEvent && streamingContent.trim()) {
      currentContent += streamingContent;
    }
    // Flush remaining content
    flushContent();

    return segments;
  }, [streamingContent, streamingEvents]);

  // Only render streaming output when it belongs to the conversation currently
  // in view. `streamingConversationId === null` covers legacy/self-initiated
  // streams whose owner has not been recorded yet (always the active chat).
  const isStreamingForActiveConversation =
    isStreaming &&
    (streamingConversationId === null || streamingConversationId === activeConversationId);
  const activeSubagentAnchorIndex =
    activeSubagentRuns.length > 0
      ? consolidatedSegments.findIndex(
          (segment) =>
            segment.type === 'tool' && segment.toolCall?.tool === WORKSPACE_SUBAGENTS_TOOL_ID,
        )
      : -1;

  // Save showToolCalls preference to localStorage
  useEffect(() => {
    localStorage.setItem('chat-show-tool-calls', showToolCalls.toString());
  }, [showToolCalls]);

  // Refresh available models once on mount (stable trigger, independent of model-fetch identity)
  useEffect(() => {
    refreshModels();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Reset state and load conversations when workspace changes (or on initial mount)
  useEffect(() => {
    const sidebarScopeChanged = standaloneSidebarScopeKeyRef.current !== standaloneSidebarScopeKey;
    standaloneSidebarScopeKeyRef.current = standaloneSidebarScopeKey;
    setConversations([]);
    if (sidebarScopeChanged) {
      setConversationSummaries([]);
      standaloneSummaryScopesLoadedRef.current.clear();
      setStandaloneSidebarReady(false);
    }
    setActiveConversation(null);
    setIsConversationSwitchLoading(false);
    setStandaloneBootstrapPending(false);
    setArchivedConversations([]);
    setArchivedConversationCount(null);
    setArchiveCountLoaded(false);
    setArchiveCountLoading(false);
    setArchiveLoaded(false);
    setArchiveFullyLoaded(false);
    setArchiveLoading(false);
    setArchiveCursor(null);
    setWorkspaceArchivedConversations([]);
    setWorkspaceArchiveLoaded(false);
    setWorkspaceArchiveLoading(false);
    setArchiveError(null);
    setShowArchiveModal(false);
    setArchiveSearchQuery('');
    setConversationSearchQuery('');
    standaloneLoadGenerationRef.current += 1;
    standaloneLoadAbortRef.current?.abort();
    standaloneDetailAbortRef.current?.abort();
    standaloneSummaryRetryAbortRef.current?.abort();
    archiveLoadAbortRef.current?.abort();
    summaryCursorRef.current = null;
    standaloneBootstrapCursorRef.current = null;
    selectConversationRequestIdRef.current += 1;
    setInitialConversationLoadError(null);
    setSidebarSummaryError(null);
    setSearchHydrationError(null);
    setSearchHydrationLoading(false);
    setSearchHydrationComplete(true);
    setSidebarBranchSearchReadyQuery('');
    if (!workspaceId) {
      loadConversations();
    } else {
      // Workspace mode: set loading until applyWorkspaceChatState clears it
      setIsConversationListLoading(true);
      setInitialConversationLoadError(null);
      setSidebarSummaryError(null);
      setIsSidebarSummaryLoading(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [workspaceId, archiveAgeDays, standaloneNavigationTick, standaloneSidebarScopeKey]);

  useEffect(() => {
    if (!personalOnly) shouldAutoScrollRef.current = true;
    historyPrependAnchorRef.current = null;
    autoHydratedDeferredEntriesRef.current.clear();
    autoHydratingDeferredRequestRef.current += 1;
    autoHydratingDeferredIndexRef.current = null;
    setAutoHydratingDeferredIndex(null);
  }, [standaloneSelectedId, personalOnly]);

  const hydrateDeferredEntry = useCallback(
    (index: number) => {
      if (!standaloneSelectedId || !standaloneWindowRevision) return;
      // Both automatic hydration and the retry control enter through this
      // boundary. A retry cannot replace the active request's ownership.
      if (autoHydratingDeferredIndexRef.current !== null) return;
      const hydrationKey = `${standaloneSelectedId}:${standaloneWindowRevision}`;
      const attempted =
        autoHydratedDeferredEntriesRef.current.get(hydrationKey) ?? new Set<number>();
      autoHydratedDeferredEntriesRef.current.set(hydrationKey, attempted);
      attempted.add(index);
      const requestId = autoHydratingDeferredRequestRef.current + 1;
      autoHydratingDeferredRequestRef.current = requestId;
      autoHydratingDeferredIndexRef.current = index;
      setAutoHydratingDeferredIndex(index);
      void loadStandaloneWindowMessage(index).finally(() => {
        if (autoHydratingDeferredRequestRef.current === requestId) {
          autoHydratingDeferredIndexRef.current = null;
          setAutoHydratingDeferredIndex(null);
        }
      });
    },
    [loadStandaloneWindowMessage, standaloneSelectedId, standaloneWindowRevision],
  );

  useEffect(() => {
    if (
      workspaceId ||
      !standaloneSelectedId ||
      !standaloneWindow.revision ||
      autoHydratingDeferredIndex !== null
    ) {
      return;
    }
    const hydrationKey = `${standaloneSelectedId}:${standaloneWindow.revision}`;
    const attempted = autoHydratedDeferredEntriesRef.current.get(hydrationKey) ?? new Set<number>();
    autoHydratedDeferredEntriesRef.current.set(hydrationKey, attempted);
    const entry = [...visibleMessageEntries]
      .reverse()
      .find((candidate) => candidate.state === 'deferred' && !attempted.has(candidate.index));
    if (!entry) return;

    hydrateDeferredEntry(entry.index);
  }, [
    autoHydratingDeferredIndex,
    hydrateDeferredEntry,
    standaloneSelectedId,
    standaloneWindow.revision,
    visibleMessageEntries,
    workspaceId,
  ]);

  useEffect(() => {
    return () => {
      if (navigatorScrollFrameRef.current !== null) {
        window.cancelAnimationFrame(navigatorScrollFrameRef.current);
        navigatorScrollFrameRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    const validKeys = new Set(persistedUserMessageEntries.map((entry) => entry.key));
    for (const key of userMessageWrapperElementsRef.current.keys()) {
      if (!validKeys.has(key)) {
        userMessageWrapperElementsRef.current.delete(key);
      }
    }
    for (const key of userMessageWrapperRefCallbacksRef.current.keys()) {
      if (!validKeys.has(key)) {
        userMessageWrapperRefCallbacksRef.current.delete(key);
      }
    }

    if (persistedUserMessageEntries.length === 0) {
      pendingUserMessageNavigationTargetRef.current = null;
      setActiveUserMessageNavigationKey(null);
      return;
    }

    if (
      pendingUserMessageNavigationTargetRef.current &&
      !validKeys.has(pendingUserMessageNavigationTargetRef.current.key)
    ) {
      pendingUserMessageNavigationTargetRef.current = null;
    }

    setActiveUserMessageNavigationKey((current) =>
      current && validKeys.has(current) ? current : persistedUserMessageEntries[0].key,
    );
  }, [persistedUserMessageEntries]);

  useLayoutEffect(() => {
    if (
      isMessagesCollapsed ||
      isConversationSwitchLoading ||
      isCreatingFreshConversation ||
      persistedUserMessageEntries.length === 0
    ) {
      return;
    }
    scheduleUserMessageNavigationActiveKeyUpdate();
  }, [
    activeConversationId,
    isConversationSwitchLoading,
    isCreatingFreshConversation,
    isMessagesCollapsed,
    persistedUserMessageEntries,
    scheduleUserMessageNavigationActiveKeyUpdate,
  ]);

  const scrollKey =
    personalOnly && activeConversationId
      ? desktopScrollKey(currentUser.id, activeConversationId)
      : null;
  const desktopViewportReady =
    !!scrollKey &&
    renderedConversation?.id === activeConversationId &&
    !standaloneWindow.initialLoading &&
    !isConversationSwitchLoading &&
    !isCreatingFreshConversation &&
    (!isMessagesCollapsed || needsModel);
  const rememberDesktopScroll = useDesktopChatScroll({
    storageKey: scrollKey,
    rootRef: chatMessagesRef,
    followBottom: shouldAutoScrollRef,
    entries: visibleMessageEntries,
    ready: desktopViewportReady,
    history:
      desktopReconnecting ||
      !standaloneWindow.firstPageSettled ||
      standaloneWindow.olderLoading ||
      standaloneWindow.olderError
        ? 'waiting'
        : standaloneWindow.olderCursor
          ? 'available'
          : 'complete',
    loadOlder: standaloneWindow.loadOlder,
  });

  // Auto-scroll to bottom when messages change. Pin synchronously before paint
  // so ordinary DOM growth never waits for a queued animation frame.
  useLayoutEffect(() => {
    if (!shouldAutoScrollRef.current || !chatMessagesRef.current) return;
    if (personalOnly && (!desktopViewportReady || chatMessagesRef.current.closest('[hidden]')))
      return;
    if (historyPrependAnchorRef.current) return;
    const messagesRoot = chatMessagesRef.current;
    messagesRoot.scrollTop = messagesRoot.scrollHeight;
    scheduleUserMessageNavigationActiveKeyUpdate();
  }, [
    activeConversation?.messages,
    consolidatedSegments,
    desktopViewportReady,
    personalOnly,
    isStreaming,
    scheduleUserMessageNavigationActiveKeyUpdate,
    standaloneSelectedId,
    streamingContent,
    visibleMessageEntries,
    workspaceId,
  ]);

  const captureHistoryPrependAnchor = useCallback((root = chatMessagesRef.current): boolean => {
    const rootRect = root?.getBoundingClientRect();
    const first = root
      ? Array.from(root.querySelectorAll<HTMLElement>('[data-chat-message-key]')).find(
          (element) => {
            const rect = element.getBoundingClientRect();
            return rect.bottom > (rootRect?.top ?? 0) && rect.top < (rootRect?.bottom ?? 0);
          },
        )
      : undefined;
    if (root && first) {
      const pendingOperation = historyPrependAnchorRef.current?.operation ?? null;
      historyPrependAnchorRef.current = {
        key: first.dataset.chatMessageKey || '',
        offset: first.getBoundingClientRect().top - root.getBoundingClientRect().top,
        operation: pendingOperation,
      };
      return true;
    }
    return false;
  }, []);

  const loadOlderWithAnchor = useCallback(() => {
    const capturedAnchor = captureHistoryPrependAnchor();
    const operation = historyPrependOperationRef.current + 1;
    historyPrependOperationRef.current = operation;
    if (capturedAnchor && historyPrependAnchorRef.current) {
      historyPrependAnchorRef.current.operation = operation;
    } else {
      historyPrependAnchorRef.current = null;
    }
    void standaloneWindow.loadOlder().finally(() => {
      setCompletedHistoryPrependOperation(operation);
    });
  }, [captureHistoryPrependAnchor, standaloneWindow]);

  useLayoutEffect(() => {
    const anchor = historyPrependAnchorRef.current;
    const root = chatMessagesRef.current;
    // The anchor belongs to an older-page operation, not to arbitrary DOM
    // growth (such as deferred-message detail hydration). Only consume it
    // when the specific older-page request that captured it has completed.
    if (!anchor || !root || anchor.operation !== completedHistoryPrependOperation) return;
    if (standaloneWindow.olderError) {
      historyPrependAnchorRef.current = null;
      return;
    }
    const target = Array.from(root.querySelectorAll<HTMLElement>('[data-chat-message-key]')).find(
      (element) => element.dataset.chatMessageKey === anchor.key,
    );
    if (!target) return;
    historyAnchorRestoreInProgressRef.current = true;
    root.scrollTop +=
      target.getBoundingClientRect().top - root.getBoundingClientRect().top - anchor.offset;
    historyPrependAnchorRef.current = null;
    window.requestAnimationFrame(() => {
      historyAnchorRestoreInProgressRef.current = false;
    });
  }, [completedHistoryPrependOperation, standaloneWindow.olderError, visibleMessageEntries]);

  const handleScroll = useCallback(() => {
    if (!chatMessagesRef.current) return;
    if (
      personalOnly &&
      (!desktopViewportReady ||
        !chatMessagesRef.current.clientHeight ||
        chatMessagesRef.current.closest('[hidden]'))
    )
      return;
    if (historyAnchorRestoreInProgressRef.current) {
      scheduleUserMessageNavigationActiveKeyUpdate();
      return;
    }
    const { scrollTop, scrollHeight, clientHeight } = chatMessagesRef.current;
    if (historyPrependAnchorRef.current) {
      captureHistoryPrependAnchor();
    }
    if (
      !workspaceId &&
      !desktopReconnecting &&
      scrollTop <= 1 &&
      standaloneWindow.olderCursor &&
      !standaloneWindow.olderLoading
    ) {
      loadOlderWithAnchor();
    }
    // Use a small threshold to account for fractional pixels
    const isAtBottom = scrollHeight - scrollTop - clientHeight < 50;
    shouldAutoScrollRef.current = isAtBottom;
    rememberDesktopScroll(chatMessagesRef.current, isAtBottom);
    scheduleUserMessageNavigationActiveKeyUpdate();
  }, [
    captureHistoryPrependAnchor,
    desktopReconnecting,
    desktopViewportReady,
    loadOlderWithAnchor,
    personalOnly,
    rememberDesktopScroll,
    scheduleUserMessageNavigationActiveKeyUpdate,
    standaloneWindow.olderCursor,
    standaloneWindow.olderLoading,
    workspaceId,
  ]);

  // Leave setup's autofocus alone until the model connects.
  useEffect(() => {
    if (!needsModel) inputRef.current?.focus();
  }, [activeConversation?.id, needsModel]);

  const applyWorkspaceChatState = useCallback(
    (nextWorkspaceState: WorkspaceChatStateResponse) => {
      const visibleConversations = nextWorkspaceState.conversations.filter((conversation) => {
        if (conversation.id === nextWorkspaceState.selected_conversation_id) {
          return true;
        }
        return !isConversationOlderThanWindow(conversation, archiveAgeDays);
      });

      setConversations((prev) => {
        let changed = prev.length !== visibleConversations.length;

        const prevById = new Map(prev.map((conversation) => [conversation.id, conversation]));
        const next = visibleConversations.map((conversation) => {
          const existing = prevById.get(conversation.id);
          if (!existing) {
            changed = true;
            return conversation;
          }

          const existingChildIds = existing.subagent_conversation_ids || [];
          const nextChildIds = conversation.subagent_conversation_ids || [];
          const mergedChildIds = Array.from(new Set([...existingChildIds, ...nextChildIds]));
          const childIdsChanged =
            mergedChildIds.length !== existingChildIds.length ||
            mergedChildIds.some((id, index) => id !== existingChildIds[index]);

          if (
            existing.active_task_id !== conversation.active_task_id ||
            existing.title !== conversation.title ||
            existing.model !== conversation.model ||
            existing.message_count !== conversation.message_count ||
            existing.updated_at !== conversation.updated_at ||
            childIdsChanged
          ) {
            changed = true;
            return {
              ...existing,
              ...conversation,
              subagent_conversation_ids: mergedChildIds,
            };
          }

          return existing;
        });

        return changed ? next : prev;
      });

      setActiveConversation((current) => {
        const targetConversationId =
          nextWorkspaceState.selected_conversation_id ?? current?.id ?? null;
        if (!targetConversationId) {
          return visibleConversations[0] ?? null;
        }
        const matchingConversation = visibleConversations.find(
          (conversation) => conversation.id === targetConversationId,
        );
        if (current && matchingConversation && current.id === matchingConversation.id) {
          const restore = branchSearchPreviewRestoreRef.current;
          if (
            restore?.conversation.id === current.id &&
            current.active_branch_id === restore.previewBranchId
          ) {
            branchSearchPreviewRestoreRef.current = {
              ...restore,
              conversation: mergeConversationFromWorkspaceSnapshot(
                restore.conversation,
                matchingConversation,
              ),
            };
            const merged = mergeConversationFromWorkspaceSnapshot(current, matchingConversation);
            return {
              ...merged,
              active_branch_id: current.active_branch_id,
              messages: current.messages,
            };
          }
          return mergeConversationFromWorkspaceSnapshot(current, matchingConversation);
        }
        if (current?.parent_conversation_id) return current;
        return matchingConversation ?? visibleConversations[0] ?? null;
      });

      const nextInterruptedIds = new Set<string>(nextWorkspaceState.interrupted_conversation_ids);
      setInterruptedConversationIds((prev) => {
        if (prev.size !== nextInterruptedIds.size) return nextInterruptedIds;
        for (const id of nextInterruptedIds) {
          if (!prev.has(id)) return nextInterruptedIds;
        }
        return prev;
      });

      const selectedConversationId = nextWorkspaceState.selected_conversation_id;
      if (!selectedConversationId) {
        setActiveTask(null);
        setInterruptedTask(null);
        setIsConversationListLoading(false);
        return;
      }

      const activeT = nextWorkspaceState.active_task;
      const interruptedT = nextWorkspaceState.interrupted_task;

      setIsConversationListLoading(false);

      if (activeT && (activeT.status === 'pending' || activeT.status === 'running')) {
        setActiveTask(activeT);
        setInterruptedTask(null);
        if (isCompactionTask(activeT)) {
          setIsCompacting(true);
          setCompactingConversationId(selectedConversationId);
        }
        syncConversationActiveTaskId(selectedConversationId, activeT.id);
        return;
      }

      setActiveTask(null);
      if (compactingConversationId === selectedConversationId) {
        setIsCompacting(false);
        setCompactingConversationId(null);
      }
      setInterruptedTask(interruptedT ?? null);
      syncConversationActiveTaskId(selectedConversationId, null);
    },
    [archiveAgeDays, compactingConversationId, syncConversationActiveTaskId],
  );

  const hydrateSidebarSummaries = useCallback(
    async (controller: AbortController, isCurrent: () => boolean, cutoffIso: string | null) => {
      let cursor = summaryCursorRef.current;
      let more = true;
      setSidebarSummaryError(null);
      setIsSidebarSummaryLoading(true);
      try {
        while (more && isCurrent()) {
          await new Promise<void>((resolve) => window.requestAnimationFrame(() => resolve()));
          if (!isCurrent()) return;
          const page = await api.listConversationSummaries(
            undefined,
            {
              since: cutoffIso,
              limit: ARCHIVE_PAGE_SIZE,
              owner_scope: 'self',
              cursorUpdatedAt: cursor?.cursorUpdatedAt ?? null,
              cursorId: cursor?.cursorId ?? null,
            },
            controller.signal,
          );
          if (!isCurrent()) return;
          const eligible = page.filter((summary) =>
            isEligibleStandaloneConversation(summary, cutoffIso),
          );
          setConversationSummaries((current) =>
            mergeSummaryPages(current, eligible, { deletedIds: deletedConversationIdsRef.current }),
          );
          cursor = cursorFromLastRow(page[page.length - 1]);
          summaryCursorRef.current = cursor;
          more = hasMorePages(page, ARCHIVE_PAGE_SIZE) && cursor !== null;
        }
      } catch (err) {
        if (isCurrent()) {
          setSidebarSummaryError(err instanceof Error ? err.message : 'Failed to load chats');
        }
      } finally {
        if (isCurrent()) setIsSidebarSummaryLoading(false);
      }
    },
    [],
  );

  const loadConversations = async () => {
    if (!workspaceId) {
      const preferredId = orderInitialCandidates({
        initialConversationId: initialConversationIdRef.current ?? standaloneSelectedIdRef.current,
        currentConversationId: activeConversationRef.current?.id ?? null,
      })[0];
      if (preferredId) {
        initialConversationIdRef.current = null;
        setStandaloneSelectedId(preferredId);
        setStandaloneBootstrapPending(false);
        setIsConversationListLoading(false);
        return;
      }
      const bootstrapController = new AbortController();
      standaloneLoadAbortRef.current?.abort();
      standaloneLoadAbortRef.current = bootstrapController;
      setIsConversationListLoading(true);
      setStandaloneBootstrapPending(true);
      setInitialConversationLoadError(null);
      try {
        const cursor = standaloneBootstrapCursorRef.current;
        const page = await api.listConversationSummaries(
          undefined,
          {
            since: archiveCutoffIso(archiveAgeDays),
            limit: 1,
            owner_scope: 'self',
            cursorUpdatedAt: cursor?.cursorUpdatedAt ?? null,
            cursorId: cursor?.cursorId ?? null,
          },
          bootstrapController.signal,
        );
        const summary = page[0];
        if (!bootstrapController.signal.aborted && summary) {
          standaloneBootstrapCursorRef.current = cursorFromLastRow(summary);
          setConversationSummaries((current) =>
            mergeSummaryPages(current, [summary], {
              deletedIds: deletedConversationIdsRef.current,
            }),
          );
          standaloneSelectedIdRef.current = summary.id;
          setStandaloneSelectedId(summary.id);
        } else if (!bootstrapController.signal.aborted) {
          if (needsModel && desktopRouteActive) await createNewConversation();
          setStandaloneBootstrapPending(false);
        }
      } catch (err) {
        if (!bootstrapController.signal.aborted) {
          setStandaloneBootstrapPending(false);
          setInitialConversationLoadError(
            err instanceof Error ? err.message : 'Failed to load chats',
          );
        }
      } finally {
        if (!bootstrapController.signal.aborted) setIsConversationListLoading(false);
      }
      return;
    }
    setIsConversationListLoading(true);
    try {
      const workspaceState = workspaceId
        ? (workspaceChatState ??
          (await api.getWorkspaceChatState(workspaceId, activeConversationRef.current?.id ?? null)))
        : null;
      const sinceIso = archiveCutoffIso(archiveAgeDays);
      const [data] = await Promise.all([
        workspaceState?.conversations
          ? Promise.resolve(workspaceState.conversations)
          : api.listConversations(workspaceId, sinceIso ? { since: sinceIso } : undefined),
      ]);

      const visibleConversations = data.filter((conversation) => {
        const linkedWorkspaceId = getConversationWorkspaceId(conversation);
        if (conversation.parent_conversation_id) return false;
        if (workspaceId) {
          if (linkedWorkspaceId !== workspaceId) return false;
          if (conversation.id === activeConversationRef.current?.id) return true;
          return !isConversationOlderThanWindow(conversation, archiveAgeDays);
        }
        return !linkedWorkspaceId;
      });

      setConversations(visibleConversations);
      setActiveConversation((current) => {
        const preferredConversationId = initialConversationIdRef.current;
        if (preferredConversationId) {
          const preferredConversation = visibleConversations.find(
            (conversation) => conversation.id === preferredConversationId,
          );
          if (preferredConversation) {
            initialConversationIdRef.current = null;
            return preferredConversation;
          }
        }

        if (!current) {
          return visibleConversations[0] ?? null;
        }
        const matchingConversation = visibleConversations.find(
          (conversation) => conversation.id === current.id,
        );
        const restore = branchSearchPreviewRestoreRef.current;
        if (
          matchingConversation &&
          restore?.conversation.id === current.id &&
          current.active_branch_id === restore.previewBranchId
        ) {
          branchSearchPreviewRestoreRef.current = {
            ...restore,
            conversation: mergeConversationFromWorkspaceSnapshot(
              restore.conversation,
              matchingConversation,
            ),
          };
          const merged = mergeConversationFromWorkspaceSnapshot(current, matchingConversation);
          return {
            ...merged,
            active_branch_id: current.active_branch_id,
            messages: current.messages,
          };
        }
        return matchingConversation ?? visibleConversations[0] ?? null;
      });

      if (workspaceState) {
        applyWorkspaceChatState(workspaceState);
      }
    } catch (err) {
      console.error('Failed to load conversations:', err);
    } finally {
      setIsConversationListLoading(false);
      setIsSidebarSummaryLoading(false);
    }
  };

  useEffect(() => {
    if (
      workspaceId ||
      !standaloneWindow.initialError ||
      (standaloneWindow.initialError as { status?: number }).status !== 404
    )
      return;
    // A stale URL/stored selection is not terminal: resume the summary bootstrap
    // path from the cursor after the failed row, without downloading a full transcript.
    standaloneSelectedIdRef.current = null;
    setStandaloneSelectedId(null);
    setActiveConversation(null);
    initialConversationIdRef.current = null;
    void loadConversations();
    // The loader is intentionally read from the render that observed the 404.
    // Including it would retrigger this recovery effect on every render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [standaloneWindow.initialError, workspaceId]);
  const filterStandaloneConversations = useCallback(
    (items: Conversation[]): Conversation[] =>
      items.filter((conversation) => !getConversationWorkspaceId(conversation)),
    [],
  );

  const retrySidebarSummaries = useCallback(async () => {
    if (workspaceId || isSidebarSummaryLoading) return;
    standaloneSummaryRetryAbortRef.current?.abort();
    const controller = new AbortController();
    standaloneSummaryRetryAbortRef.current = controller;
    const generation = standaloneLoadGenerationRef.current;
    const cutoffIso = archiveCutoffIso(archiveAgeDays);
    const isCurrent = () =>
      standaloneLoadGenerationRef.current === generation && !controller.signal.aborted;
    setSidebarSummaryError(null);
    await hydrateSidebarSummaries(controller, isCurrent, cutoffIso);
  }, [archiveAgeDays, hydrateSidebarSummaries, isSidebarSummaryLoading, workspaceId]);
  useEffect(() => {
    if (!personalOnly || isConversationListLoading || standaloneBootstrapPending) return;
    const controller = new AbortController();
    void hydrateSidebarSummaries(
      controller,
      () => !controller.signal.aborted,
      standaloneSummaryCutoff,
    );
    return () => controller.abort();
  }, [
    personalOnly,
    isConversationListLoading,
    standaloneBootstrapPending,
    hydrateSidebarSummaries,
    standaloneSummaryCutoff,
    standaloneNavigationTick,
  ]);
  const summaryLoading = personalOnly ? isSidebarSummaryLoading : standaloneSummaryScopes.loading;
  const summaryError = personalOnly
    ? sidebarSummaryError
    : standaloneSummaryScopes.scopeStates.self.error?.message ||
      standaloneSummaryScopes.scopeStates.others.error?.message;

  // Lazy-load global conversations older than the active cutoff.
  const loadArchivedConversationCount = useCallback(async () => {
    if (workspaceId) return;
    if (archiveCountLoaded || archiveCountLoading) return;
    setArchiveCountLoading(true);
    try {
      const cutoff = archiveCutoffIso(archiveAgeDays);
      const response = cutoff
        ? await api.countConversations(undefined, { until: cutoff })
        : { count: 0 };
      setArchivedConversationCount(response.count);
      setArchiveCountLoaded(true);
    } catch (err) {
      console.warn('Failed to load archived conversation count:', err);
    } finally {
      setArchiveCountLoading(false);
    }
  }, [workspaceId, archiveCountLoaded, archiveCountLoading, archiveAgeDays]);

  const loadArchivedConversations = useCallback(async () => {
    if (workspaceId) return;
    if (archiveLoading) return;
    if (archiveLoaded && archiveFullyLoaded) return;

    const isResetLoad = !archiveLoaded;
    const generation = standaloneLoadGenerationRef.current;
    archiveLoadAbortRef.current?.abort();
    const controller = new AbortController();
    archiveLoadAbortRef.current = controller;
    const isCurrent = () =>
      standaloneLoadGenerationRef.current === generation && !controller.signal.aborted;
    setArchiveLoading(true);
    if (isResetLoad) {
      setArchiveError(null);
    }
    try {
      const cutoff = archiveCutoffIso(archiveAgeDays);
      const data = cutoff
        ? await api.listConversations(
            undefined,
            {
              until: cutoff,
              limit: ARCHIVE_PAGE_SIZE,
              cursorUpdatedAt: isResetLoad ? null : (archiveCursor?.cursorUpdatedAt ?? null),
              cursorId: isResetLoad ? null : (archiveCursor?.cursorId ?? null),
            },
            controller.signal,
          )
        : [];
      if (!isCurrent()) return;
      const filtered = filterStandaloneConversations(data).filter(
        (conversation) => !deletedConversationIdsRef.current.has(conversation.id),
      );
      const nextArchivedConversations = isResetLoad
        ? filtered
        : mergeSummaryPages(archivedConversations, filtered, {
            deletedIds: deletedConversationIdsRef.current,
          });

      setArchivedConversations(nextArchivedConversations);
      setArchiveCursor(cursorFromLastRow(data[data.length - 1]));
      setArchiveLoaded(true);
      setArchiveFullyLoaded(data.length < ARCHIVE_PAGE_SIZE);
      setArchivedConversationCount((current) => {
        if (current === null) {
          return data.length < ARCHIVE_PAGE_SIZE ? nextArchivedConversations.length : null;
        }
        return Math.max(current, nextArchivedConversations.length);
      });
    } catch (err) {
      if (!isCurrent()) return;
      console.error('Failed to load archived conversations:', err);
      setArchiveError(err instanceof Error ? err.message : 'Failed to load older chats');
    } finally {
      if (isCurrent()) setArchiveLoading(false);
    }
  }, [
    workspaceId,
    archiveLoading,
    archiveLoaded,
    archiveFullyLoaded,
    archiveAgeDays,
    archiveCursor,
    archivedConversations,
    filterStandaloneConversations,
  ]);

  // Lazy-load full workspace conversations on search so the picker can still
  // match message bodies without making initial workspace load carry every transcript.
  const loadArchivedWorkspaceConversations = useCallback(async () => {
    if (!workspaceId) return;
    if (workspaceArchiveLoaded || workspaceArchiveLoading) return;
    setWorkspaceArchiveLoading(true);
    const generation = standaloneLoadGenerationRef.current;
    archiveLoadAbortRef.current?.abort();
    const controller = new AbortController();
    archiveLoadAbortRef.current = controller;
    try {
      const data = await api.listConversations(workspaceId, undefined, controller.signal);
      if (standaloneLoadGenerationRef.current !== generation || controller.signal.aborted) return;
      const filtered = data.filter((conversation) => {
        const linkedWorkspaceId =
          conversation.workspace_id ??
          (conversation as Conversation & { workspaceId?: string | null }).workspaceId ??
          null;
        return linkedWorkspaceId === workspaceId;
      });
      setWorkspaceArchivedConversations(
        filtered.filter((conversation) => !deletedConversationIdsRef.current.has(conversation.id)),
      );
      setWorkspaceArchiveLoaded(true);
    } catch (err) {
      if (!controller.signal.aborted) {
        console.error('Failed to load archived workspace conversations:', err);
      }
    } finally {
      if (!controller.signal.aborted) setWorkspaceArchiveLoading(false);
    }
  }, [workspaceId, workspaceArchiveLoaded, workspaceArchiveLoading]);

  // Preload the standalone archive in the background once the main list is
  // ready so the sidebar badge can show the current count without waiting for
  // the archive modal to open.
  useEffect(() => {
    if (workspaceId || embedded) return;
    if (isConversationListLoading) return;
    if (archiveCountLoaded || archiveCountLoading) return;
    void loadArchivedConversationCount();
  }, [
    workspaceId,
    embedded,
    isConversationListLoading,
    archiveCountLoaded,
    archiveCountLoading,
    loadArchivedConversationCount,
  ]);

  // Auto-load archive when the user starts searching so results from older
  // chats appear without an extra click. Debounced through the search input.
  useEffect(() => {
    if (workspaceId) return;
    if (!deferredConversationSearchQuery.trim()) return;
    // Full recent-history hydration owns the first search pass. Defer archive
    // pagination until it settles so branch search never sees a growing union
    // of body and archive IDs.
    if (sidebarBranchSearchReadyQuery !== deferredConversationSearchQuery.trim()) return;
    if (archiveLoading) return;
    if (archiveLoaded && archiveFullyLoaded) return;
    void loadArchivedConversations();
  }, [
    deferredConversationSearchQuery,
    workspaceId,
    archiveLoaded,
    archiveFullyLoaded,
    archiveLoading,
    loadArchivedConversations,
    sidebarBranchSearchReadyQuery,
  ]);

  // A sidebar query progressively hydrates full history in bounded pages. It is
  // deliberately independent of cache updates so each query has one lifecycle.
  useEffect(() => {
    if (workspaceId || !shouldHydrateHistoryForSearch(deferredConversationSearchQuery)) {
      setSearchHydrationLoading(false);
      setSearchHydrationComplete(true);
      setSearchHydrationError(null);
      setSidebarBranchSearchReadyQuery('');
      return;
    }
    const controller = new AbortController();
    const cutoffIso = archiveCutoffIso(archiveAgeDays);
    const query = deferredConversationSearchQuery.trim();
    const hydrate = async () => {
      setSearchHydrationLoading(true);
      setSearchHydrationComplete(false);
      setSearchHydrationError(null);
      let cursor: ConversationCursor | null = null;
      let more = true;
      try {
        while (more && !controller.signal.aborted) {
          await new Promise<void>((resolve) => window.requestAnimationFrame(() => resolve()));
          if (controller.signal.aborted) return;
          const page = await api.listConversations(
            undefined,
            {
              since: cutoffIso,
              limit: ARCHIVE_PAGE_SIZE,
              cursorUpdatedAt: cursor?.cursorUpdatedAt ?? null,
              cursorId: cursor?.cursorId ?? null,
            },
            controller.signal,
          );
          if (controller.signal.aborted) return;
          const eligible = page.filter((conversation) =>
            isEligibleStandaloneConversation(conversation, cutoffIso),
          );
          setConversations((current) =>
            mergeSummaryPages(current, eligible, { deletedIds: deletedConversationIdsRef.current }),
          );
          cursor = cursorFromLastRow(page[page.length - 1]);
          more = hasMorePages(page, ARCHIVE_PAGE_SIZE) && cursor !== null;
        }
        if (!controller.signal.aborted) {
          setSearchHydrationComplete(true);
          setSidebarBranchSearchReadyQuery(query);
        }
      } catch (err) {
        if (!controller.signal.aborted) {
          setSearchHydrationError(
            err instanceof Error ? err.message : 'Failed to search all chats',
          );
          // An error must not suppress branch-search retries indefinitely.
          setSidebarBranchSearchReadyQuery(query);
        }
      } finally {
        if (!controller.signal.aborted) setSearchHydrationLoading(false);
      }
    };
    void hydrate();
    return () => controller.abort();
  }, [archiveAgeDays, deferredConversationSearchQuery, workspaceId]);

  useEffect(() => {
    if (!workspaceId) return;
    if (!deferredWorkspaceConversationSearchQuery.trim()) return;
    if (workspaceArchiveLoaded || workspaceArchiveLoading) return;
    void loadArchivedWorkspaceConversations();
  }, [
    deferredWorkspaceConversationSearchQuery,
    workspaceId,
    workspaceArchiveLoaded,
    workspaceArchiveLoading,
    loadArchivedWorkspaceConversations,
  ]);

  // Persist the archive cutoff per-user.
  useEffect(() => {
    try {
      localStorage.setItem(getArchiveAgeStorageKey(currentUser.id), String(archiveAgeDays));
    } catch {
      // localStorage may be unavailable (private mode) — ignore.
    }
  }, [archiveAgeDays, currentUser.id]);

  // When the user changes the cutoff, mark the existing archive lists as
  // stale so search/modal trigger a fresh fetch. We intentionally keep the
  // current items in state so the UI does not flash empty during refetch.
  useEffect(() => {
    setArchivedConversationCount(null);
    setArchiveCountLoaded(false);
    setArchiveLoaded(false);
    setArchiveFullyLoaded(false);
    setArchiveCursor(null);
    setWorkspaceArchiveLoaded(false);
  }, [archiveAgeDays]);

  // While the archive modal is open, refetch whenever the cached data is
  // stale (e.g. after toggling the archive window).
  useEffect(() => {
    if (!showArchiveModal) return;
    if (workspaceId) return;
    if (archiveLoaded || archiveLoading) return;
    void loadArchivedConversations();
  }, [showArchiveModal, archiveLoaded, archiveLoading, workspaceId, loadArchivedConversations]);

  useEffect(() => {
    if (!showArchiveModal) return;
    if (workspaceId) return;
    if (!deferredArchiveSearchQuery.trim()) return;
    if (archiveLoading) return;
    if (archiveLoaded && archiveFullyLoaded) return;
    void loadArchivedConversations();
  }, [
    showArchiveModal,
    deferredArchiveSearchQuery,
    workspaceId,
    archiveLoaded,
    archiveFullyLoaded,
    archiveLoading,
    loadArchivedConversations,
  ]);

  const handleArchiveModalScroll = useCallback(
    (event: React.UIEvent<HTMLDivElement>) => {
      if (archiveLoading || !archiveLoaded || archiveFullyLoaded) return;
      const target = event.currentTarget;
      const remaining = target.scrollHeight - target.scrollTop - target.clientHeight;
      if (remaining > 160) return;
      void loadArchivedConversations();
    },
    [archiveLoading, archiveLoaded, archiveFullyLoaded, loadArchivedConversations],
  );

  const cycleArchiveAgePreset = useCallback(() => {
    setArchiveAgeDays((current) => getNextArchiveAgePreset(current));
  }, []);

  useEffect(() => {
    if (!workspaceId || !workspaceChatState) return;
    applyWorkspaceChatState(workspaceChatState);
  }, [applyWorkspaceChatState, workspaceChatState, workspaceId]);

  // Poll workspace conversation summaries so live/attention indicators update without refresh
  useEffect(() => {
    if (!workspaceId || workspaceChatState) return;

    let cancelled = false;
    let pollInProgress = false;

    const pollWorkspaceConversationStates = async () => {
      if (pollInProgress) return;
      pollInProgress = true;
      try {
        const workspaceState = await api.getWorkspaceChatState(
          workspaceId,
          activeConversationRef.current?.id ?? null,
          false,
        );
        if (cancelled) return;
        applyWorkspaceChatState(workspaceState);
      } catch (err) {
        console.error('Failed to poll workspace conversation states:', err);
      } finally {
        pollInProgress = false;
      }
    };

    void pollWorkspaceConversationStates();
    const interval = setInterval(() => {
      void pollWorkspaceConversationStates();
    }, 3000);

    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, [applyWorkspaceChatState, workspaceChatState, workspaceId, activeConversation?.id]);

  const fetchConversationMembers = useCallback(async (conversationId: string) => {
    try {
      const members = await api.getConversationMembers(conversationId);
      setConversationMembers(members);
    } catch (err) {
      console.error('Failed to fetch conversation members:', err);
      setConversationMembers([]);
    }
  }, []);

  const fetchConversationTools = useCallback(async (conversationId: string) => {
    try {
      const data = await api.getConversationTools(conversationId);
      setConversationToolSelectionMode(data.tool_selection_mode);
      setConversationToolIds(data.tool_config_ids);
      setConversationToolGroupIds(data.tool_group_ids);
      setConversationDisabledBuiltInToolIds(
        normalizeDisabledBuiltInToolIds(data.disabled_builtin_tool_ids),
      );
      setConversationToolOptions(data.tool_options || {});
    } catch (err) {
      console.error('Failed to fetch conversation tools:', err);
      setConversationToolSelectionMode('default_all');
      setConversationToolIds([]);
      setConversationToolGroupIds([]);
      setConversationDisabledBuiltInToolIds([]);
      setConversationToolOptions({});
    }
  }, []);

  const refreshBranchPoints = useCallback(
    async (
      conversationId: string,
      { invalidate = false }: { invalidate?: boolean } = {},
    ): Promise<ConversationBranchPointInfo[]> => {
      if (invalidate) branchPointGenerationRef.current += 1;
      const generation = branchPointGenerationRef.current;
      const requestKey = `${workspaceId ?? ''}:${conversationId}:${generation}`;
      const existing = branchPointRequestsRef.current.get(requestKey);
      if (existing) return existing;

      const request = api
        .getConversationBranchPoints(conversationId, workspaceId)
        .then((points) => {
          if (
            branchPointGenerationRef.current === generation &&
            activeConversationRef.current?.id === conversationId &&
            workspaceIdRef.current === workspaceId
          ) {
            branchPointsRef.current = points;
            setBranchPoints(points);
          }
          return points;
        })
        .catch(() => {
          // Retain useful navigation while a transient metadata request fails.
          return branchPointsRef.current;
        })
        .finally(() => {
          branchPointRequestsRef.current.delete(requestKey);
        });
      branchPointRequestsRef.current.set(requestKey, request);
      return request;
    },
    [workspaceId],
  );

  const handleLiveVisualizationRefreshSuccess = useCallback(
    (response: RefreshLiveVisualizationResponse | SwitchVisualizationBranchResponse) => {
      if (response.conversation) {
        setActiveConversation(response.conversation);
        setConversations((prev) =>
          prev.map((c) => (c.id === response.conversation!.id ? response.conversation! : c)),
        );
      }
    },
    [],
  );

  useEffect(() => {
    setBranchPoints([]);
    branchPointsRef.current = [];
    setBranchSelections({});
    setCopiedMessageIdx(null);
  }, [activeConversationId]);

  const fetchAvailableTools = useCallback(async () => {
    try {
      const catalog = await fetchUserSpaceToolCatalog('chat');
      if (catalog.toolsError) {
        console.error('Failed to fetch available tools:', catalog.toolsError);
      }
      if (catalog.toolGroupsError) {
        console.error('Failed to fetch tool groups:', catalog.toolGroupsError);
      }
      setAvailableTools(catalog.availableTools);
      setToolGroups(catalog.toolGroups);
    } catch (err) {
      console.error('Failed to fetch available tools:', err);
      setAvailableTools([]);
      setToolGroups([]);
    }
  }, []);

  // Load conversation members, tools, and branches when conversation changes
  useEffect(() => {
    if (activeConversationId) {
      if (!personalOnly) {
        void fetchConversationTools(activeConversationId);
        void fetchConversationMembers(activeConversationId);
      }
      void refreshBranchPoints(activeConversationId);
    } else {
      setConversationMembers([]);
      setConversationDisabledBuiltInToolIds([]);
      setConversationToolOptions({});
      setBranchPoints([]);
    }
  }, [
    activeConversationId,
    fetchConversationMembers,
    fetchConversationTools,
    personalOnly,
    useWorkspaceToolSource,
    refreshBranchPoints,
  ]);

  // Load available tools on mount
  useEffect(() => {
    if (!personalOnly && (!embedded || Boolean(workspaceId)) && !useWorkspaceToolSource) {
      fetchAvailableTools();
    }
  }, [embedded, fetchAvailableTools, personalOnly, useWorkspaceToolSource, workspaceId]);

  const handleOpenMembersModal = useCallback(async () => {
    if (!activeConversation || !canManageConversationMembers) return;
    try {
      const users = await api.listUsersDirectory();
      setMemberPickerUsers(users);
    } catch {
      setMemberPickerUsers([]);
    }
    setShowMembersModal(true);
  }, [activeConversation, canManageConversationMembers]);

  const handleSaveMembers = useCallback(
    async (members: ConversationMember[]) => {
      if (!activeConversation) return;
      setSavingMembers(true);
      try {
        await api.updateConversationMembers(activeConversation.id, { members });
        await fetchConversationMembers(activeConversation.id);
        setShowMembersModal(false);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to update members');
        throw err;
      } finally {
        setSavingMembers(false);
      }
    },
    [activeConversation, fetchConversationMembers],
  );

  const handleToolSelectionChange = useCallback(
    (selection: UserSpaceToolSelection) => {
      if (!conversationForTools || isConversationViewer) return;

      const conversationId = conversationForTools.id;
      setPendingConversationToolSelection({ conversationId, selection });
      setSavingTools(true);

      if (conversationToolSelectionSaveTimerRef.current) {
        clearTimeout(conversationToolSelectionSaveTimerRef.current);
      }
      const seq = ++conversationToolSelectionSaveSeqRef.current;
      conversationToolSelectionSaveTimerRef.current = setTimeout(() => {
        conversationToolSelectionSaveTimerRef.current = null;
        void api
          .updateConversationTools(conversationId, {
            tool_selection_mode: selection.mode,
            tool_config_ids: selection.toolIds,
            tool_group_ids: selection.toolGroupIds,
            disabled_builtin_tool_ids: conversationDisabledBuiltInToolIdsRef.current,
            subagents_enabled: conversationForTools.subagents_enabled !== false,
            tool_options: conversationToolOptionsRef.current,
          })
          .then(() => {
            if (conversationToolSelectionSaveSeqRef.current !== seq) return;
            setConversationToolSelectionMode(selection.mode);
            setConversationToolIds(selection.toolIds);
            setConversationToolGroupIds(selection.toolGroupIds);
            setPendingConversationToolSelection((current) =>
              current?.conversationId === conversationId ? null : current,
            );
          })
          .catch((err) => {
            if (conversationToolSelectionSaveSeqRef.current !== seq) return;
            setPendingConversationToolSelection((current) =>
              current?.conversationId === conversationId ? null : current,
            );
            setError(err instanceof Error ? err.message : 'Failed to update tool selection');
          })
          .finally(() => {
            if (conversationToolSelectionSaveSeqRef.current === seq) {
              setSavingTools(false);
            }
          });
      }, 200);
    },
    [conversationForTools, isConversationViewer],
  );

  useEffect(() => {
    return () => {
      if (conversationToolSelectionSaveTimerRef.current) {
        clearTimeout(conversationToolSelectionSaveTimerRef.current);
      }
    };
  }, []);

  const conversationDisabledBuiltInToolIdsRef = useRef(conversationDisabledBuiltInToolIds);
  useEffect(() => {
    conversationDisabledBuiltInToolIdsRef.current = conversationDisabledBuiltInToolIds;
  }, [conversationDisabledBuiltInToolIds]);

  useEffect(() => {
    conversationToolOptionsRef.current = conversationToolOptions;
  }, [conversationToolOptions]);

  const handleToggleConversationBuiltInTool = useCallback(
    async (toolId: string) => {
      if (!conversationForTools || isConversationViewer) return;
      if (toolId === WORKSPACE_SUBAGENTS_TOOL_ID) {
        if (!hasWorkspaceConversationContext) return;
        const nextEnabled = conversationForTools.subagents_enabled === false;
        setSavingTools(true);
        try {
          await api.updateConversationTools(conversationForTools.id, {
            tool_selection_mode: effectiveConversationToolSelection.mode,
            tool_config_ids: effectiveConversationToolSelection.toolIds,
            tool_group_ids: effectiveConversationToolSelection.toolGroupIds,
            disabled_builtin_tool_ids: conversationDisabledBuiltInToolIds,
            subagents_enabled: nextEnabled,
            tool_options: conversationToolOptionsRef.current,
          });
          if (activeConversation) {
            const updatedConversation: Conversation = {
              ...activeConversation,
              subagents_enabled: nextEnabled,
            };
            setActiveConversation(updatedConversation);
            setConversations((prev) =>
              prev.map((c) => (c.id === updatedConversation.id ? updatedConversation : c)),
            );
          }
        } catch (err) {
          setError(err instanceof Error ? err.message : 'Failed to update subagents setting');
        } finally {
          setSavingTools(false);
        }
        return;
      }
      if (hasWorkspaceConversationContext) return;
      if (!CHAT_BUILT_IN_TOOL_ID_SET.has(toolId)) return;

      const nextDisabled = new Set(conversationDisabledBuiltInToolIds);
      if (nextDisabled.has(toolId)) {
        nextDisabled.delete(toolId);
        if (toolId === WEB_BROWSE_TOOL_ID) {
          nextDisabled.delete(WEB_READ_PDF_TOOL_ID);
        }
      } else {
        nextDisabled.add(toolId);
        if (toolId === WEB_BROWSE_TOOL_ID) {
          nextDisabled.add(WEB_READ_PDF_TOOL_ID);
        }
      }

      const normalized = normalizeDisabledBuiltInToolIds(
        CHAT_BUILT_IN_TOOL_IDS.filter((id) => nextDisabled.has(id)),
      );
      const previous = conversationDisabledBuiltInToolIdsRef.current;
      setConversationDisabledBuiltInToolIds(normalized);
      setSavingTools(true);

      try {
        await api.updateConversationTools(conversationForTools.id, {
          tool_selection_mode: effectiveConversationToolSelection.mode,
          tool_config_ids: effectiveConversationToolSelection.toolIds,
          tool_group_ids: effectiveConversationToolSelection.toolGroupIds,
          disabled_builtin_tool_ids: normalized,
          subagents_enabled: conversationForTools.subagents_enabled !== false,
          tool_options: conversationToolOptionsRef.current,
        });
        if (activeConversation) {
          const updatedConversation: Conversation = {
            ...activeConversation,
            disabled_builtin_tool_ids: normalized,
          };
          setActiveConversation(updatedConversation);
          setConversations((prev) =>
            prev.map((c) => (c.id === updatedConversation.id ? updatedConversation : c)),
          );
        }
      } catch (err) {
        setConversationDisabledBuiltInToolIds(previous);
        setError(err instanceof Error ? err.message : 'Failed to update built-in tool selection');
      } finally {
        setSavingTools(false);
      }
    },
    [
      activeConversation,
      conversationForTools,
      conversationDisabledBuiltInToolIds,
      effectiveConversationToolSelection,
      hasWorkspaceConversationContext,
      isConversationViewer,
    ],
  );

  const handleBulkConversationBuiltInToggle = useCallback(
    async (selected: boolean) => {
      if (!conversationForTools || isConversationViewer) return;
      const nextDisabled = selected ? [] : CHAT_BUILT_IN_TOOL_IDS;
      const normalized = normalizeDisabledBuiltInToolIds(nextDisabled);
      const previous = conversationDisabledBuiltInToolIdsRef.current;
      const nextSubagentsEnabled = hasWorkspaceConversationContext
        ? selected
        : conversationForTools.subagents_enabled !== false;
      setConversationDisabledBuiltInToolIds(normalized);
      setSavingTools(true);

      try {
        await api.updateConversationTools(conversationForTools.id, {
          tool_selection_mode: effectiveConversationToolSelection.mode,
          tool_config_ids: effectiveConversationToolSelection.toolIds,
          tool_group_ids: effectiveConversationToolSelection.toolGroupIds,
          disabled_builtin_tool_ids: normalized,
          subagents_enabled: nextSubagentsEnabled,
          tool_options: conversationToolOptionsRef.current,
        });

        if (activeConversation) {
          const updatedConversation: Conversation = {
            ...activeConversation,
            disabled_builtin_tool_ids: normalized,
            subagents_enabled: nextSubagentsEnabled,
          };
          setActiveConversation(updatedConversation);
          setConversations((prev) =>
            prev.map((c) => (c.id === updatedConversation.id ? updatedConversation : c)),
          );
        }
      } catch (err) {
        setConversationDisabledBuiltInToolIds(previous);
        setError(err instanceof Error ? err.message : 'Failed to update built-in tool selection');
      } finally {
        setSavingTools(false);
      }
    },
    [
      activeConversation,
      conversationForTools,
      effectiveConversationToolSelection,
      hasWorkspaceConversationContext,
      isConversationViewer,
    ],
  );

  const handleBulkWorkspaceBuiltInToggle = useCallback(
    async (selected: boolean) => {
      if (!conversationForTools || isConversationViewer || !hasWorkspaceConversationContext) return;

      setSavingTools(true);
      try {
        await api.updateConversationTools(conversationForTools.id, {
          tool_selection_mode: effectiveConversationToolSelection.mode,
          tool_config_ids: effectiveConversationToolSelection.toolIds,
          tool_group_ids: effectiveConversationToolSelection.toolGroupIds,
          disabled_builtin_tool_ids: conversationDisabledBuiltInToolIds,
          subagents_enabled: selected,
          tool_options: conversationToolOptionsRef.current,
        });
        if (activeConversation) {
          const updatedConversation: Conversation = {
            ...activeConversation,
            subagents_enabled: selected,
          };
          setActiveConversation(updatedConversation);
          setConversations((prev) =>
            prev.map((c) => (c.id === updatedConversation.id ? updatedConversation : c)),
          );
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to update subagents setting');
      } finally {
        setSavingTools(false);
      }
    },
    [
      activeConversation,
      conversationForTools,
      conversationDisabledBuiltInToolIds,
      effectiveConversationToolSelection,
      hasWorkspaceConversationContext,
      isConversationViewer,
    ],
  );

  const handleBulkChatMenuBuiltInToggle = useCallback(
    async (selected: boolean) => {
      if (!hasWorkspaceConversationContext) {
        await handleBulkConversationBuiltInToggle(selected);
        return;
      }
      if (!conversationForTools || isConversationViewer) return;

      const nextDisabled = selected ? [] : CHAT_BUILT_IN_TOOL_IDS;
      const normalized = normalizeDisabledBuiltInToolIds(nextDisabled);
      const previous = conversationDisabledBuiltInToolIdsRef.current;
      setConversationDisabledBuiltInToolIds(normalized);
      setSavingTools(true);

      try {
        await api.updateConversationTools(conversationForTools.id, {
          tool_selection_mode: effectiveConversationToolSelection.mode,
          tool_config_ids: effectiveConversationToolSelection.toolIds,
          tool_group_ids: effectiveConversationToolSelection.toolGroupIds,
          disabled_builtin_tool_ids: normalized,
          subagents_enabled: conversationForTools.subagents_enabled !== false,
          tool_options: conversationToolOptionsRef.current,
        });
        if (activeConversation) {
          const updatedConversation: Conversation = {
            ...activeConversation,
            disabled_builtin_tool_ids: normalized,
          };
          setActiveConversation(updatedConversation);
          setConversations((prev) =>
            prev.map((c) => (c.id === updatedConversation.id ? updatedConversation : c)),
          );
        }
      } catch (err) {
        setConversationDisabledBuiltInToolIds(previous);
        setError(err instanceof Error ? err.message : 'Failed to update built-in tool selection');
      } finally {
        setSavingTools(false);
      }
    },
    [
      activeConversation,
      conversationForTools,
      effectiveConversationToolSelection,
      handleBulkConversationBuiltInToggle,
      hasWorkspaceConversationContext,
      isConversationViewer,
    ],
  );

  useEffect(() => {
    return () => onWorkspaceBuiltInToolsChange?.(null);
  }, [onWorkspaceBuiltInToolsChange]);

  useEffect(() => {
    if (!onWorkspaceBuiltInToolsChange) return;
    if (!embedded || !hasWorkspaceConversationContext || !activeConversation) {
      onWorkspaceBuiltInToolsChange(null);
      return;
    }

    onWorkspaceBuiltInToolsChange({
      builtInTools: [WORKSPACE_SUBAGENTS_TOOL],
      selectedBuiltInToolIds: selectedConversationBuiltInToolIdSet,
      onToggleBuiltInTool: handleToggleConversationBuiltInTool,
      onBulkBuiltInToggle: handleBulkWorkspaceBuiltInToggle,
      saving: savingTools,
      readOnly: !canUseConversationTools,
    });
  }, [
    activeConversation,
    canUseConversationTools,
    embedded,
    handleBulkWorkspaceBuiltInToggle,
    handleToggleConversationBuiltInTool,
    hasWorkspaceConversationContext,
    onWorkspaceBuiltInToolsChange,
    savingTools,
    selectedConversationBuiltInToolIdSet,
  ]);

  const formatUserLabel = useCallback(
    (user?: Pick<User, 'username' | 'display_name'> | null, fallbackId?: string) => {
      const username = user?.username?.trim() || fallbackId?.trim() || 'unknown';
      const displayName = user?.display_name?.trim();
      if (displayName && displayName !== username) {
        return `${displayName} (@${username})`;
      }
      return `@${username}`;
    },
    [],
  );

  // Resolve context limit from stored conversation model value.
  // Handles provider-scoped and legacy model id formats to avoid 8k fallback mismatches.
  const getContextLimit = useCallback(
    (storedModel: string): number | null => {
      const selection = resolveConversationModelSelection(storedModel, availableModels);
      if (!selection.modelId && !personalOnly) {
        return defaultContextLimit;
      }

      const model = personalOnly
        ? resolveDesktopAdmittedModel(storedModel, availableModels, modelsMeta?.default_model)
        : selection.matchedModel;
      if (model) {
        if (
          (personalOnly || model.provider === 'openai_compatible') &&
          (!model.context_limit || model.context_limit <= 0)
        ) {
          return null;
        }
        return model.context_limit || defaultContextLimit;
      }
      if (personalOnly) return null;

      if (selection.explicitProvider === 'openai_compatible') {
        return null;
      }

      return defaultContextLimit;
    },
    [availableModels, defaultContextLimit, modelsMeta?.default_model, personalOnly],
  );

  const applyCreatedConversation = useCallback(
    (conversation: Conversation) => {
      selectConversationRequestIdRef.current += 1;
      standaloneDetailAbortRef.current?.abort();
      setConversations((prev) => [conversation, ...prev]);
      setActiveConversation(conversation);
      if (!workspaceId) {
        setStandaloneSelectedId(conversation.id);
        standaloneWindow.adoptFullConversation(conversation, { pendingSelection: true });
      }
      setConversationToolIds([]);
      setConversationToolGroupIds([]);
      setConversationDisabledBuiltInToolIds(
        normalizeDisabledBuiltInToolIds(conversation.disabled_builtin_tool_ids || []),
      );
    },
    [standaloneWindow, workspaceId],
  );

  const getNewConversationRequest = (): { model: string } | undefined => {
    if (workspaceId) return undefined;
    const activeModel = (activeConversation ?? activeConversationMetadata)?.model;
    if (personalOnly) {
      const matched = resolveDesktopAdmittedModel(
        activeModel,
        availableModels,
        modelsMeta?.default_model,
      );
      return matched
        ? { model: toProviderScopedModelKey(matched.provider, matched.id) }
        : undefined;
    }
    const selection = resolveConversationModelSelection(activeModel, availableModels);
    return activeModel && selection.matchedModel ? { model: activeModel } : undefined;
  };

  const createNewConversation = async () => {
    if (isReadOnly || isCreatingFreshConversation) return;
    if (compactDesktop && drawerOpen) dismissDrawer();
    try {
      setIsCreatingFreshConversation(true);
      shouldAutoScrollRef.current = true;
      const conversation = await api.createConversation(getNewConversationRequest(), workspaceId);
      applyCreatedConversation(conversation);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create conversation');
    } finally {
      setIsCreatingFreshConversation(false);
    }
  };

  const autoCreateFirstDesktopChatRef = useRef(needsModel && !desktopRouteActive);
  useEffect(() => {
    if (needsModel && !desktopRouteActive) autoCreateFirstDesktopChatRef.current = true;
  }, [needsModel, desktopRouteActive]);
  useEffect(() => {
    if (
      autoCreateFirstDesktopChatRef.current &&
      desktopRouteActive &&
      !workspaceId &&
      !standaloneBootstrapPending &&
      !isConversationListLoading &&
      !isCreatingFreshConversation &&
      !activeConversation &&
      !standaloneSelectedId &&
      conversationSummaries.length === 0 &&
      !initialConversationLoadError
    ) {
      autoCreateFirstDesktopChatRef.current = false;
      void createNewConversation();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    desktopRouteActive,
    standaloneBootstrapPending,
    isConversationListLoading,
    isCreatingFreshConversation,
    activeConversation,
    standaloneSelectedId,
    conversationSummaries.length,
    initialConversationLoadError,
    workspaceId,
  ]);

  // Listen for conversation events (auto-generated titles + chat task
  // lifecycle) per active conversation using SSE.
  // IMPORTANT: We only open ONE SSE connection for the active conversation to
  // avoid exhausting the browser's HTTP/1.1 connection limit (6 per origin).
  // Opening SSE streams for every conversation would saturate the
  // connection pool and lock up the UI.
  const stopTitleStreamFor = useCallback((conversationId: string) => {
    const es = titleSourceRef.current.get(conversationId);
    if (es) {
      es.close();
    }
    titleSourceRef.current.delete(conversationId);
  }, []);

  const startTitleStreamFor = useCallback(
    (conversationId: string, _title: string) => {
      if (titleSourceRef.current.has(conversationId)) return;

      try {
        const url = api.getConversationEventsUrl(conversationId, workspaceId);
        const es = isDesktop()
          ? desktopEventSource(url)
          : new EventSource(url, { withCredentials: true });

        es.onmessage = (event) => {
          try {
            const data = JSON.parse(event.data);

            // Auto-generated title arrived
            if (data.type === 'title_update' && data.title) {
              setConversations((prev) =>
                prev.map((c) => {
                  if (c.id === conversationId) {
                    return { ...c, title: data.title };
                  }
                  return c;
                }),
              );
              setActiveConversation((prev) => {
                if (prev && prev.id === conversationId) {
                  return { ...prev, title: data.title };
                }
                return prev;
              });
              return;
            }

            // Background chat task lifecycle events. These let us pick up a
            // newly-running task immediately instead of waiting for the
            // periodic /task-state poll, which makes streaming feel instant.
            if (data.event === 'task_started' && data.task_id) {
              void queueRefetch();
              if (data.task_kind === 'compaction') {
                setIsCompacting(true);
                setCompactingConversationId(conversationId);
                syncConversationActiveTaskId(conversationId, data.task_id);
                return;
              }
              connectTaskStreamRef.current?.(data.task_id, conversationId);
              return;
            }

            if (data.event === 'subagent_spawned' && data.conversation_id && data.task_id) {
              if (activeConversationRef.current?.id !== conversationId) return;
              const childConversationId = String(data.conversation_id);
              const childRun: SubAgentRunInfo = {
                conversationId: childConversationId,
                taskId: data.task_id,
                name: data.name || `Subagent ${data.index || ''}`.trim(),
                role: data.role || 'worker',
                index: Number(data.index || 0),
                status: 'running',
              };
              setActiveSubagentRuns((current) => {
                if (current.some((run) => run.taskId === childRun.taskId)) return current;
                return [...current, childRun].sort((a, b) => a.index - b.index);
              });
              setConversations((prev) =>
                prev.map((conv) => {
                  if (conv.id !== conversationId) return conv;
                  const ids = conv.subagent_conversation_ids || [];
                  if (ids.includes(childConversationId)) return conv;
                  return { ...conv, subagent_conversation_ids: [...ids, childConversationId] };
                }),
              );
              if (expandedSubagentParentsRef.current[conversationId]) {
                const placeholderChild: Conversation = {
                  id: childConversationId,
                  title: childRun.name,
                  model: activeConversationRef.current?.model || '',
                  messages: [],
                  total_tokens: 0,
                  active_task_id: childRun.taskId,
                  tool_output_mode: 'default',
                  created_at: new Date().toISOString(),
                  updated_at: new Date().toISOString(),
                  parent_conversation_id: conversationId,
                  subagent_role: childRun.role,
                  subagent_index: childRun.index,
                  subagent_conversation_ids: [],
                  is_subagent: true,
                  read_only: true,
                };
                setSubagentLoadErrorsByParent((current) => ({
                  ...current,
                  [conversationId]: null,
                }));
                setSubagentConversationsByParent((current) => {
                  const existing = current[conversationId] || [];
                  if (existing.some((child) => child.id === childConversationId)) {
                    return current;
                  }
                  return {
                    ...current,
                    [conversationId]: [...existing, placeholderChild].sort(
                      (left, right) => (left.subagent_index || 0) - (right.subagent_index || 0),
                    ),
                  };
                });
              }
              return;
            }

            if (data.event === 'subagent_completed' && data.task_id) {
              if (activeConversationRef.current?.id !== conversationId) return;
              setActiveSubagentRuns((current) =>
                current.map((run) =>
                  run.taskId === data.task_id
                    ? { ...run, status: data.status || 'completed' }
                    : run,
                ),
              );
              if (data.conversation_id) {
                void api
                  .getConversation(data.conversation_id, workspaceId)
                  .then((child) => {
                    setSubagentLoadErrorsByParent((current) => ({
                      ...current,
                      [conversationId]: null,
                    }));
                    setSubagentConversationsByParent((current) => {
                      const children = current[conversationId] || [];
                      const existingIndex = children.findIndex(
                        (existing) => existing.id === child.id,
                      );
                      if (existingIndex < 0) {
                        return {
                          ...current,
                          [conversationId]: [...children, child].sort(
                            (left, right) =>
                              (left.subagent_index || 0) - (right.subagent_index || 0),
                          ),
                        };
                      }
                      return {
                        ...current,
                        [conversationId]: children.map((existing) =>
                          existing.id === child.id ? child : existing,
                        ),
                      };
                    });
                  })
                  .catch(() => undefined);
              }
              return;
            }

            if (data.event === 'task_completed') {
              void queueRefetch();
              const completedSuccessfully = (data.status || 'unknown') === 'completed';
              const isCompactionCompletion = data.task_kind === 'compaction';
              const completionDetail = getTaskCompletionDenialDetail(data);
              if (completionDetail) {
                trackPendingDenial(
                  conversationId,
                  completionDetail,
                  formatPublicErrorDetail(completionDetail, 'Generation failed'),
                  false,
                );
              }
              // The per-task SSE stream already drives streaming UI cleanup;
              // refresh the conversation here so persisted assistant messages
              // and any post-completion state (e.g. interrupted_task) are
              // reflected even if the task SSE was not active.
              void api
                .getConversation(conversationId, workspaceId)
                .then((fresh) => {
                  if (completedSuccessfully && !isCompactionCompletion) {
                    markAutoCompactionCandidate(fresh);
                  }
                  setActiveConversation((prev) =>
                    prev && prev.id === conversationId ? fresh : prev,
                  );
                  setConversations((prev) =>
                    prev.map((c) => (c.id === conversationId ? { ...c, ...fresh } : c)),
                  );
                  setConversationSummaries((prev) =>
                    prev.map((summary) =>
                      summary.id === conversationId
                        ? mergeConversationDenialSummary(summary, fresh)
                        : summary,
                    ),
                  );
                })
                .catch(() => {});
              return;
            }

            if (data.event === 'queue_changed') {
              void queueRefetch();
              return;
            }

            if (data.event === 'denial_persisted') {
              void api
                .getConversation(conversationId, workspaceId)
                .then((fresh) => {
                  setActiveConversation((prev) =>
                    prev && prev.id === conversationId ? fresh : prev,
                  );
                  setConversations((prev) =>
                    prev.map((conversation) =>
                      conversation.id === conversationId
                        ? { ...conversation, ...fresh }
                        : conversation,
                    ),
                  );
                  setConversationSummaries((prev) =>
                    prev.map((summary) =>
                      summary.id === conversationId
                        ? mergeConversationDenialSummary(summary, fresh)
                        : summary,
                    ),
                  );
                })
                .catch(() => {});
              return;
            }
          } catch (e) {
            console.error('Failed to parse conversation event', e);
          }
        };

        es.onerror = () => {
          es.close();
          titleSourceRef.current.delete(conversationId);
        };

        titleSourceRef.current.set(conversationId, es);
      } catch (e) {
        console.error('Failed to start conversation event stream', e);
      }
    },
    [
      queueRefetch,
      markAutoCompactionCandidate,
      syncConversationActiveTaskId,
      trackPendingDenial,
      workspaceId,
    ],
  );

  // Only subscribe to title events for the ACTIVE conversation to avoid
  // saturating the browser's 6-connection-per-origin limit with idle SSE streams.
  useEffect(() => {
    const activeId = activeConversation?.id;
    // Capture the stable ref Map so the cleanup closure uses the same instance.
    const titleSources = titleSourceRef.current;

    // Close streams for any conversation that is NOT the active one
    titleSources.forEach((_, id) => {
      if (id !== activeId) {
        stopTitleStreamFor(id);
      }
    });

    // Open a stream for the active conversation if it still needs a title
    if (activeId && activeConversation?.title) {
      startTitleStreamFor(activeId, activeConversation.title);
    }

    return () => {
      titleSources.forEach((es) => es.close());
      titleSources.clear();
    };
  }, [activeConversation?.id, activeConversation?.title, startTitleStreamFor, stopTitleStreamFor]);

  // =========================================================================
  // Background Task Streaming (Resume & Reconnect)
  // =========================================================================

  const stopTaskStreaming = useCallback(() => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
    // Also clear processing ref so we can reconnect if needed
    processingTaskRef.current = null;
    setIsPollingTask(false);
    lastSeenVersionRef.current = 0;
  }, []);

  const clearActiveStreamingUi = useCallback(() => {
    stopTaskStreaming();
    setActiveTask(null);
    setIsStreaming(false);
    setStreamingConversationId(null);
    setStreamingContent('');
    setStreamingEvents([]);
    syncConversationActiveTaskId(activeConversationRef.current?.id ?? '', null);
  }, [stopTaskStreaming, syncConversationActiveTaskId]);

  const connectTaskStream = useCallback(
    async (taskId: string, conversationId?: string) => {
      // Prevent duplicate connection for same task
      if (processingTaskRef.current === taskId) return;

      // Determine which conversation owns this task so its streaming output is
      // only rendered while that conversation is active. Fall back to the
      // conversation currently in view when the caller does not specify one.
      const ownerConversationId = conversationId ?? activeConversationRef.current?.id ?? null;

      // Do not start streaming a task that belongs to a conversation other than
      // the one currently in view. Without this guard, a background task started
      // in a previous chat would bleed its output into the chat the user has
      // since switched to.
      if (
        ownerConversationId &&
        activeConversationRef.current &&
        activeConversationRef.current.id !== ownerConversationId
      ) {
        return;
      }

      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
      }

      processingTaskRef.current = taskId;
      setStreamingConversationId(ownerConversationId);
      setIsPollingTask(true);
      setIsStreaming(true);
      setActiveSubagentRuns([]);

      // Create new abort controller for this stream
      const abortController = new AbortController();
      abortControllerRef.current = abortController;
      const sinceVersion = taskStreamVersionRef.current.get(taskId) ?? 0;
      lastSeenVersionRef.current = sinceVersion;
      let terminalStatus: string | null = null;
      let terminalDenial: PendingDenialIdentity | null = null;
      let switchedAway = false;

      try {
        const stream = api.streamChatTask(
          taskId,
          sinceVersion,
          abortController.signal,
          workspaceId,
        );

        for await (const data of stream) {
          // Stop applying updates if the user switched to a different
          // conversation mid-stream. The background task keeps running on the
          // server and will be reconnected when its conversation is reopened.
          if (
            ownerConversationId &&
            activeConversationRef.current &&
            activeConversationRef.current.id !== ownerConversationId
          ) {
            switchedAway = true;
            break;
          }

          // Handle explicit completion event
          if (data.type === 'completion' || data.completed) {
            const status = data.status || (data.completed ? 'completed' : 'unknown');
            terminalStatus = status;
            if (abortController.signal.aborted) break;
            if (status === 'completed') reportDesktopProviderError(null);
            if (status === 'failed' && data.error) {
              const errorMessage = formatPublicErrorDetail(
                { ...data, ...(typeof data.error === 'object' ? data.error : {}) },
                typeof data.error === 'string' ? data.error : 'Generation failed',
              );
              const denialDetail = getTaskCompletionDenialDetail(data);
              terminalDenial = ownerConversationId
                ? trackPendingDenial(ownerConversationId, denialDetail, errorMessage, true)
                : null;
              const explainedByNotice =
                providerCallback.current && !data.refusal && desktopProviderError(data) !== 'other';
              if (!terminalDenial && !explainedByNotice) setError(errorMessage);
            }
            if (status === 'failed' && !terminalDenial && !data.refusal) {
              reportDesktopProviderError(desktopProviderError(data), null, ownerConversationId);
            }
            break; // Exit loop, cleanup below
          }

          // Handle streaming state update
          let state: ChatTaskStreamEvent = data;
          if (data.type === 'state' && data.state) state = data.state;

          // Validation: ensure it looks like a streaming state
          if (state && typeof state === 'object') {
            const { content, events, version, hit_max_iterations } = state;

            if (version !== undefined) {
              lastSeenVersionRef.current = version;
              taskStreamVersionRef.current.set(taskId, version);
            }

            if (content !== undefined) {
              setStreamingContent((prev) => (prev === content ? prev : content));
            }

            if (events && Array.isArray(events)) {
              setStreamingEvents((prev) => {
                // Skip update if events haven't changed (simple length + last event check)
                if (prev.length === events.length) {
                  if (events.length === 0) return prev;
                  const lastP = prev[prev.length - 1];
                  const lastN = events[events.length - 1];
                  // Simple check on last item to avoid unnecessary re-renders
                  if (JSON.stringify(lastP) === JSON.stringify(lastN)) return prev;
                }

                // Convert to StreamingRenderEvent format.
                // Raw SSE event objects are dynamically shaped; helpers below
                // narrow each field defensively.
                // eslint-disable-next-line @typescript-eslint/no-explicit-any
                return events.map((ev: any) => {
                  const channel = getChatEventChannel(ev);
                  if (channel === 'final' && ev.type === 'content')
                    return {
                      type: 'content' as const,
                      channel: 'final' as const,
                      content: ev.content || '',
                    };
                  const reasoningContent = getReasoningEventContent(ev);
                  if (channel === 'analysis' && reasoningContent) {
                    return {
                      type: 'reasoning' as const,
                      channel: 'analysis' as const,
                      content: reasoningContent,
                      durationSeconds: getReasoningEventDurationSeconds(ev),
                    };
                  }
                  return normalizeStreamingToolEvent(ev);
                });
              });
            }

            if (hit_max_iterations) setHitMaxIterations(true);
          }
        }
      } catch (err) {
        if (!(err instanceof Error) || err.name !== 'AbortError') {
          console.error('Task stream error:', err);
          const switchedAwayOnError = Boolean(
            ownerConversationId &&
            activeConversationRef.current &&
            activeConversationRef.current.id !== ownerConversationId,
          );
          if (!abortController.signal.aborted && !switchedAwayOnError)
            reportDesktopProviderError(desktopProviderError(err), null, ownerConversationId);
        }
      } finally {
        if (processingTaskRef.current === taskId) {
          processingTaskRef.current = null;
          setIsPollingTask(false);

          // The user moved to a different conversation while this task was
          // streaming. Tear down this stream's UI without treating it as a
          // completion for the now-active conversation (which would otherwise
          // refresh the wrong conversation and fire onTaskComplete).
          if (switchedAway) {
            setActiveTask((prev) => (prev && prev.id === taskId ? null : prev));
            setIsStreaming(false);
            setStreamingConversationId(null);
            setStreamingContent('');
            setStreamingEvents([]);
          } else {
            setActiveTask(null);

            // Refresh conversation on completion before clearing streaming state.
            // This avoids a UI gap where the in-progress output disappears before
            // the persisted assistant message is rendered.
            const completedConversationId =
              activeConversationRef.current?.id ??
              (workspaceId ? null : standaloneSelectedIdRef.current);
            if (completedConversationId) {
              syncConversationActiveTaskId(completedConversationId, null);
              try {
                if (!activeConversationRef.current && !workspaceId && terminalDenial) {
                  const updated = await api.getConversation(completedConversationId, workspaceId);
                  const stillSelected = standaloneSelectedIdRef.current === completedConversationId;
                  if (stillSelected) {
                    setActiveConversation(updated);
                  }
                  setConversations((previous) =>
                    previous.map((conversation) =>
                      conversation.id === updated.id ? updated : conversation,
                    ),
                  );
                  if (stillSelected) {
                    setPartialOptimisticEntries((previous) =>
                      previous.filter((item) => item.conversationId !== completedConversationId),
                    );
                  }
                } else if (!activeConversationRef.current && !workspaceId) {
                  await standaloneWindow.reload();
                  setPartialOptimisticEntries((previous) =>
                    previous.filter((item) => item.conversationId !== completedConversationId),
                  );
                } else {
                  const updated = await api.getConversation(completedConversationId, workspaceId);
                  const resolved = applyFallbackAssistantIfNeeded(updated);
                  const stillSelected = workspaceId
                    ? activeConversationRef.current?.id === completedConversationId
                    : standaloneSelectedIdRef.current === completedConversationId;
                  if (stillSelected) {
                    if (terminalStatus === 'completed') {
                      markAutoCompactionCandidate(resolved);
                    }
                    setActiveConversation(resolved);
                    setConversations((prev) =>
                      prev.map((c) => (c.id === resolved.id ? resolved : c)),
                    );
                    setPartialOptimisticEntries((previous) =>
                      previous.filter((item) => item.conversationId !== resolved.id),
                    );
                  }
                }
              } catch (e) {
                console.error(e);
              }
            }

            if (!abortControllerRef.current || abortControllerRef.current === abortController) {
              setIsStreaming(false);
              setStreamingConversationId(null);
              setStreamingContent('');
              setStreamingEvents([]);
              taskStreamVersionRef.current.delete(taskId);

              // Notify parent that the task finished (e.g. refresh workspace preview)
              if (onTaskComplete) {
                try {
                  onTaskComplete();
                } catch (e) {
                  console.error(e);
                }
              }
            }
          }
        }
      }
    },
    [
      applyFallbackAssistantIfNeeded,
      markAutoCompactionCandidate,
      onTaskComplete,
      reportDesktopProviderError,
      standaloneWindow,
      syncConversationActiveTaskId,
      trackPendingDenial,
      workspaceId,
    ],
  );

  const watchCompactionTask = useCallback(
    async (taskId: string, conversationId: string) => {
      if (settledCompactionTaskIdsRef.current.has(taskId)) return;
      if (compactionTaskRef.current === taskId) return;

      if (compactionAbortControllerRef.current) {
        compactionAbortControllerRef.current.abort();
      }

      compactionTaskRef.current = taskId;
      setIsCompacting(true);
      setCompactingConversationId(conversationId);

      const abortController = new AbortController();
      compactionAbortControllerRef.current = abortController;
      const sinceVersion = taskStreamVersionRef.current.get(taskId) ?? 0;

      let terminalStatus: string | null = null;
      let terminalError: string | null = null;
      let streamError: string | null = null;

      try {
        const stream = api.streamChatTask(
          taskId,
          sinceVersion,
          abortController.signal,
          workspaceId,
        );
        for await (const data of stream) {
          if (data.type === 'completion' || data.completed) {
            terminalStatus = data.status || (data.completed ? 'completed' : 'unknown');
            terminalError = data.error
              ? formatPublicErrorDetail(
                  { ...data, ...(typeof data.error === 'object' ? data.error : {}) },
                  typeof data.error === 'string' ? data.error : 'Failed to compact conversation',
                )
              : null;
            break;
          }
          const state = data.type === 'state' ? data.state : data;
          const version = state && typeof state === 'object' ? state.version : undefined;
          if (version !== undefined) {
            taskStreamVersionRef.current.set(taskId, version);
          }
        }
      } catch (err) {
        if (!(err instanceof Error) || err.name !== 'AbortError') {
          console.error('Compaction task stream error:', err);
          streamError =
            err instanceof Error ? err.message : 'Lost connection to compaction updates';
        }
      } finally {
        if (compactionTaskRef.current === taskId) {
          compactionTaskRef.current = null;
          compactionAbortControllerRef.current = null;
          taskStreamVersionRef.current.delete(taskId);
          setIsCompacting(false);
          setCompactingConversationId(null);
          setRetryingCompactionMarker((current) =>
            current?.conversationId === conversationId ? null : current,
          );
          setActiveTask((current) => (current?.id === taskId ? null : current));
          syncConversationActiveTaskId(conversationId, null);

          let refreshedConversation: Conversation | null = null;
          try {
            const updated = await api.getConversation(conversationId, workspaceId);
            refreshedConversation = updated;
            setActiveConversation((prev) => (prev && prev.id === conversationId ? updated : prev));
            setConversations((prev) =>
              prev.map((c) => (c.id === conversationId ? { ...c, ...updated } : c)),
            );
            void refreshBranchPoints(conversationId);
          } catch (e) {
            console.error(e);
          }

          if (!terminalStatus && streamError) {
            terminalStatus = 'failed';
            terminalError = streamError;
          }

          if (terminalStatus && terminalStatus !== 'completed') {
            const queued = queuedCompactionMessageRef.current;
            if (queued?.conversationId === conversationId) {
              setQueuedCompactionMessage(null);
              if (activeConversationRef.current?.id === conversationId) {
                setMessageSegments(queued.inputSegments ?? plainTextToSegments(queued.inputText));
                setAttachments(queued.attachments);
              }
            }
          }

          if (terminalStatus && terminalStatus !== 'completed' && terminalStatus !== 'cancelled') {
            const message = terminalError || 'Failed to compact conversation';
            setError(message);
            toastActions.error(message);
          } else if (terminalStatus === 'completed') {
            settledCompactionTaskIdsRef.current.add(taskId);
            if (!notifiedCompactionTaskIdsRef.current.has(taskId)) {
              notifiedCompactionTaskIdsRef.current.add(taskId);
              toastActions.success('Conversation context compacted');
            }
            if (queuedCompactionMessageRef.current?.conversationId === conversationId) {
              setQueuedCompactionMessage((current) =>
                current?.conversationId === conversationId
                  ? { ...current, compactionStatus: 'compacted' }
                  : current,
              );
            }
            if (refreshedConversation) {
              window.setTimeout(
                () => {
                  sendQueuedAfterCompactionRef.current?.(refreshedConversation);
                },
                queuedCompactionMessageRef.current?.conversationId === conversationId ? 250 : 0,
              );
            }
          }

          if (onTaskComplete) {
            try {
              onTaskComplete();
            } catch (e) {
              console.error(e);
            }
          }
        }
      }
    },
    [onTaskComplete, refreshBranchPoints, syncConversationActiveTaskId, toastActions, workspaceId],
  );

  const startTaskAndStream = useCallback(
    async (
      conversationId: string,
      message: string,
      conversationOverride?: Conversation | null,
      onAccepted?: () => void,
      origin?: AbortSignal,
    ) => {
      const baseConversation =
        conversationOverride ??
        (activeConversation?.id === conversationId ? activeConversation : null);
      const previousConversation =
        baseConversation?.id === conversationId ? baseConversation : null;
      const previousPersistedMessageCount =
        previousConversation?.messages.length ??
        (activeConversationMetadata?.id === conversationId
          ? standaloneWindow.totalMessageCount
          : 0);

      // 1. Optimistic update (User message)
      let content: string | ContentPart[] = message;
      try {
        const parsed = JSON.parse(message);
        if (Array.isArray(parsed) && parsed.some((p) => p.type)) {
          content = parsed;
        }
      } catch {
        // Not JSON
      }

      const optimisticMsg: ChatMessage = {
        role: 'user',
        content: content as ChatMessage['content'],
        timestamp: new Date().toISOString(),
      };

      if (baseConversation) {
        const updatedWithUser = {
          ...baseConversation,
          messages: [...baseConversation.messages, optimisticMsg],
        };
        setActiveConversation((prev) => (prev?.id === conversationId ? updatedWithUser : prev));
        setConversations((prev) =>
          prev.map((c) => (c.id === conversationId ? updatedWithUser : c)),
        );
      } else if (!workspaceId && activeConversationMetadata?.id === conversationId) {
        const index =
          standaloneWindow.totalMessageCount +
          partialOptimisticEntries.filter((item) => item.conversationId === conversationId).length;
        setPartialOptimisticEntries((previous) => [
          ...previous,
          {
            conversationId,
            entry: {
              index,
              key: `optimistic:${conversationId}:${Date.now()}`,
              state: 'ready',
              message: optimisticMsg,
              preview: null,
            },
          },
        ]);
      }

      let startedTaskId: string | null = null;
      try {
        // 2. Start background task
        const task = await api.sendMessageBackground(conversationId, message, workspaceId);
        startedTaskId = task.id;
        onAccepted?.();
        if (origin?.aborted) {
          clearActiveStreamingUi();
          return true;
        }
        setActiveTask(task);
        setInterruptedTask(null);
        syncConversationActiveTaskId(conversationId, task.id);

        // 3. Connect to stream
        await connectTaskStream(task.id, conversationId);
        return true;
      } catch (err) {
        console.error(err);
        let messagePersisted = false;
        let denialPersisted = false;
        let failure = err;
        const publicDetail =
          err && typeof err === 'object' && 'publicDetail' in err
            ? getPublicErrorDetail((err as { publicDetail?: unknown }).publicDetail)
            : null;
        const denialRequestId = publicDetail?.request_id || null;
        const denialMessageId = publicDetail?.denial_message_id || null;
        const denied =
          denialMessageId ||
          publicDetail?.code === 'content_denied' ||
          (isRecord(err) && (err.status === 401 || err.status === 403));
        setPartialOptimisticEntries((previous) =>
          previous.filter((entry) => entry.conversationId !== conversationId),
        );
        // A retired launch must not reconcile a send against a different service.
        const retired =
          desktopLaunchId &&
          err instanceof DOMException &&
          'retiredLaunch' in err &&
          err.retiredLaunch === true;
        if (!startedTaskId && !retired && !isDesktopDeliveryUnconfirmed(err)) {
          try {
            // The acknowledgement read belongs to the original send, never to
            // whichever profile happens to be active when the POST rejects.
            origin?.throwIfAborted();
            const refreshed = origin
              ? await api.getConversation(conversationId, workspaceId, origin)
              : await api.getConversation(conversationId, workspaceId);
            origin?.throwIfAborted();
            const branch = previousConversation
              ? previousConversation.active_branch_id
              : activeConversationMetadata?.active_branch_id;
            if (
              origin &&
              (refreshed.id !== conversationId ||
                (refreshed.user_id && refreshed.user_id !== currentUser.id) ||
                (refreshed.active_branch_id ?? null) !== (branch ?? null))
            ) {
              throw new Error('Conversation changed');
            }
            denialPersisted = Boolean(
              (denialRequestId && hasDenialRequestId(refreshed.messages, denialRequestId)) ||
              (denialMessageId &&
                refreshed.messages.some((message) => message.message_id === denialMessageId)),
            );
            const appended = refreshed.messages.slice(previousPersistedMessageCount);
            const next = appended[0];
            messagePersisted =
              !denialPersisted &&
              (origin
                ? !denied &&
                  next?.role === 'user' &&
                  (next.content === message ||
                    (Array.isArray(next.content) && JSON.stringify(next.content) === message))
                : appended.some((item) => item.role === 'user'));
            if (origin && !denied && !denialPersisted && !messagePersisted && appended.length) {
              failure = deliveryUnconfirmed();
            }
            const stillSelected = workspaceId
              ? activeConversationRef.current?.id === conversationId
              : standaloneSelectedIdRef.current === conversationId;
            if (stillSelected) setActiveConversation(refreshed);
            setConversations((prev) => prev.map((c) => (c.id === refreshed.id ? refreshed : c)));
            syncConversationActiveTaskId(conversationId, refreshed.active_task_id ?? null);
            if (denialPersisted) {
              pendingDenialsRef.current.delete(conversationId);
              setPendingDenials(new Map(pendingDenialsRef.current));
            }
          } catch (refreshErr) {
            if (origin && !denied) failure = deliveryUnconfirmed();
            console.error('Failed to refresh conversation after task start error:', refreshErr);
          }
        }
        if (!startedTaskId && !messagePersisted && !denialPersisted && previousConversation) {
          const stillSelected = workspaceId
            ? activeConversationRef.current?.id === conversationId
            : standaloneSelectedIdRef.current === conversationId;
          if (stillSelected) setActiveConversation(previousConversation);
          setConversations((prev) =>
            prev.map((c) => (c.id === conversationId ? previousConversation : c)),
          );
          syncConversationActiveTaskId(conversationId, previousConversation.active_task_id ?? null);
        }
        clearActiveStreamingUi();
        if (messagePersisted) {
          onAccepted?.();
          return true;
        }
        if (denialPersisted) return false;
        throw failure;
      }
    },
    [
      activeConversation,
      activeConversationMetadata?.active_branch_id,
      activeConversationMetadata?.id,
      clearActiveStreamingUi,
      connectTaskStream,
      currentUser.id,
      desktopLaunchId,
      syncConversationActiveTaskId,
      partialOptimisticEntries,
      standaloneWindow.totalMessageCount,
      workspaceId,
    ],
  );

  // Keep task streaming in sync when workspace aggregate state sets activeTask.
  useEffect(() => {
    if (!activeTask) return;
    if (activeTask.status !== 'pending' && activeTask.status !== 'running') return;
    // Only stream a task that belongs to the conversation currently in view.
    // This prevents a task adopted from aggregate/workspace state (which may
    // momentarily reference a previously-active conversation) from streaming
    // into the chat the user has switched to.
    if (
      activeConversationId &&
      activeTask.conversation_id &&
      activeTask.conversation_id !== activeConversationId
    ) {
      return;
    }
    if (isCompactionTask(activeTask)) {
      void watchCompactionTask(activeTask.id, activeTask.conversation_id);
      return;
    }
    void connectTaskStream(activeTask.id, activeTask.conversation_id);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- intentionally depends on granular activeTask fields, not the whole object
  }, [
    activeTask?.id,
    activeTask?.status,
    activeTask?.conversation_id,
    activeTask?.user_message,
    activeConversationId,
    connectTaskStream,
    watchCompactionTask,
  ]);

  // Expose connectTaskStream via ref so the conversation event SSE handler
  // (declared earlier in the component) can trigger task streaming the moment
  // a task_started event is received.
  useEffect(() => {
    connectTaskStreamRef.current = (taskId: string, conversationId?: string) => {
      void connectTaskStream(taskId, conversationId);
    };
    return () => {
      connectTaskStreamRef.current = null;
    };
  }, [connectTaskStream]);

  useEffect(() => {
    const taskId = conversationQueue.state.activeTaskId;
    const conversationId = activeConversationMetadata?.id;
    if (!taskId || !conversationId) return;
    let cancelled = false;
    void api
      .getChatTask(taskId, undefined, workspaceId)
      .then((task) => {
        const selectedConversationId =
          activeConversationRef.current?.id ??
          (workspaceId ? null : standaloneSelectedIdRef.current);
        if (
          cancelled ||
          !task ||
          task.conversation_id !== conversationId ||
          isCompactionTask(task) ||
          selectedConversationId !== conversationId
        ) {
          return;
        }
        connectTaskStreamRef.current?.(taskId, conversationId);
      })
      .catch((queueTaskError) => {
        if (!cancelled) {
          setError(
            queueTaskError instanceof Error
              ? queueTaskError.message
              : 'Could not reconnect to queued message',
          );
        }
      });
    return () => {
      cancelled = true;
    };
  }, [activeConversationMetadata?.id, conversationQueue.state.activeTaskId, workspaceId]);

  useEffect(() => {
    watchCompactionTaskRef.current = (taskId: string, conversationId: string) => {
      void watchCompactionTask(taskId, conversationId);
    };
    return () => {
      watchCompactionTaskRef.current = null;
    };
  }, [watchCompactionTask]);

  // Check for active/interrupted background task when conversation changes
  useEffect(() => {
    if (desktopReconnecting || workspaceChatState || workspaceId) {
      return;
    }

    let cancelled = false;
    let checkInProgress = false;
    const checkTasks = async () => {
      if (checkInProgress) return;
      checkInProgress = true;
      // If we are switching conversations, ensure we stop any previous stream
      if (!activeConversationId) {
        stopTaskStreaming();
        setActiveTask(null);
        setInterruptedTask(null);
        checkInProgress = false;
        return;
      }

      // If we are already streaming a task for this conversation, don't interrupt it.
      // But how do we know if the running task belongs to THIS conversation?
      // processingTaskRef stores taskId. activeTask stores taskId.
      // We should check API to be sure.

      try {
        const taskState = await api.getConversationTaskState(activeConversationId, workspaceId);
        if (cancelled) return;

        const activeT = taskState.active_task;
        const interruptedT = taskState.interrupted_task;

        // Use functional state update to avoid dependency issues if needed, but here simple set is fine
        if (activeT && (activeT.status === 'pending' || activeT.status === 'running')) {
          setActiveTask(activeT);
          setInterruptedTask(null);
          syncConversationActiveTaskId(activeConversationId, activeT.id);

          if (isCompactionTask(activeT)) {
            setIsCompacting(true);
            setCompactingConversationId(activeConversationId);
            watchCompactionTaskRef.current?.(activeT.id, activeConversationId);
            return;
          }

          // Connect to stream if not already processing this task
          connectTaskStreamRef.current?.(activeT.id, activeConversationId);
        } else {
          // No active task for this conversation.
          // If we are streaming something that is NOT this task, we should stop?
          // "stopTaskStreaming" was called in cleanup of previous effect run (when ID changed).
          // So we are clean here usually.

          // If we were processing a task that just finished, connectTaskStream finally block clears it.
          if (!activeT) {
            setActiveTask(null);
            if (compactingConversationIdRef.current === activeConversationId) {
              setIsCompacting(false);
              setCompactingConversationId(null);
            }
            setInterruptedTask(interruptedT ?? null);
            syncConversationActiveTaskId(activeConversationId, null);
          }
        }
      } catch (err) {
        console.error('Failed to check tasks:', err);
      } finally {
        checkInProgress = false;
      }
    };

    void checkTasks();
    // Conversation-scoped SSE (`/conversations/{id}/events`) drives immediate
    // task pickup via `task_started` events; this interval is a long
    // safety-net fallback in case the SSE connection is briefly dropped.
    const interval = setInterval(() => {
      void checkTasks();
    }, 30000);

    return () => {
      cancelled = true;
      clearInterval(interval);
      // Stop streaming when conversation ID changes (unmounting this effect instance)
      stopTaskStreaming();
    };
  }, [
    activeConversationId,
    desktopReconnecting,
    stopTaskStreaming,
    syncConversationActiveTaskId,
    workspaceChatState,
    workspaceId,
  ]);

  // Cleanup on component unmount
  useEffect(() => {
    return () => {
      stopTaskStreaming();
      compactionAbortControllerRef.current?.abort();
      standaloneLoadAbortRef.current?.abort();
    };
  }, [stopTaskStreaming]);

  // eslint-disable-next-line react-hooks/exhaustive-deps -- intentionally a per-render async handler; wrapping in useCallback is out of scope for this change
  const selectConversation = async (
    conversation: Conversation | ConversationSummary,
  ): Promise<Conversation | null> => {
    if (!workspaceId) {
      if (deletedConversationIdsRef.current.has(conversation.id)) return null;
      if (!embedded && window.matchMedia('(max-width: 768px)').matches) {
        if (desktop) {
          if (compactDesktop && drawerOpen) dismissDrawer();
        } else setShowSidebar(false);
      }
      clearActiveStreamingUi();
      shouldAutoScrollRef.current = true;
      setActiveConversation((current) => (current?.id === conversation.id ? current : null));
      standaloneSelectedIdRef.current = conversation.id;
      setStandaloneSelectedId(conversation.id);
      setError(null);
      return null;
    }
    const isSwitchingConversation = activeConversation?.id !== conversation.id;
    const requestId = ++selectConversationRequestIdRef.current;
    standaloneDetailAbortRef.current?.abort();
    const controller = new AbortController();
    standaloneDetailAbortRef.current = controller;
    try {
      if (
        !embedded &&
        typeof window !== 'undefined' &&
        window.matchMedia('(max-width: 768px)').matches
      ) {
        if (desktop) {
          if (compactDesktop && drawerOpen) dismissDrawer();
        } else setShowSidebar(false);
      }
      shouldAutoScrollRef.current = true;
      if (isSwitchingConversation) {
        setIsConversationSwitchLoading(true);
      }
      // Stop any current streaming when switching
      clearActiveStreamingUi();

      // Refresh the conversation to get latest messages
      const fresh = await api.getConversation(conversation.id, workspaceId, controller.signal);
      if (
        controller.signal.aborted ||
        requestId !== selectConversationRequestIdRef.current ||
        deletedConversationIdsRef.current.has(fresh.id)
      ) {
        return null;
      }
      setActiveConversation(fresh);
      setConversations((current) => {
        const existing = current.find((item) => item.id === fresh.id);
        if (!existing) return [fresh, ...current];
        return current.map((item) => (item.id === fresh.id ? fresh : item));
      });
      setError(null);
      return fresh;
    } catch (err) {
      if (controller.signal.aborted || requestId !== selectConversationRequestIdRef.current) {
        return null;
      }
      setError(err instanceof Error ? err.message : 'Failed to load conversation');
      return null;
    } finally {
      if (requestId === selectConversationRequestIdRef.current && isSwitchingConversation) {
        setIsConversationSwitchLoading(false);
      }
    }
  };

  const openSubagentConversation = async (conversationId: string) => {
    if (!conversationId) return;
    try {
      const childConversation = await api.getConversation(conversationId, workspaceId);
      await selectConversation(childConversation);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load subagent conversation');
    }
  };

  const deleteConversation = async (conversationId: string, e: React.MouseEvent) => {
    e.stopPropagation();

    // If already showing confirmation for this conversation, cancel it
    if (deleteConfirmId === conversationId) {
      setDeleteConfirmId(null);
      return;
    }

    // Show inline confirmation
    setDeleteConfirmId(conversationId);
  };

  const confirmDeleteConversation = async (conversationId: string, e: React.MouseEvent) => {
    e.stopPropagation();
    setDeleteConfirmId(null);
    deletedConversationIdsRef.current.add(conversationId);

    try {
      await api.deleteConversation(conversationId, workspaceId);
      if (personalOnly) {
        clearDesktopScroll(desktopScrollKey(currentUser.id, conversationId));
        const key = personalDraftKey(currentUser.id, conversationId);
        writePersonalDraft(key, '');
        clearDeliveryWarning(key);
      }
      setConversations((prev) => prev.filter((c) => c.id !== conversationId));
      setConversationSummaries((prev) => prev.filter((c) => c.id !== conversationId));
      setArchivedConversations((prev) => prev.filter((c) => c.id !== conversationId));
      setWorkspaceArchivedConversations((prev) => prev.filter((c) => c.id !== conversationId));
      if (activeConversation?.id === conversationId) {
        setActiveConversation(null);
      }
      if (!workspaceId && standaloneSelectedIdRef.current === conversationId) {
        standaloneSelectedIdRef.current = null;
        setStandaloneSelectedId(null);
        setPartialOptimisticEntries((current) =>
          current.filter((item) => item.conversationId !== conversationId),
        );
      }
    } catch (err) {
      deletedConversationIdsRef.current.delete(conversationId);
      setError(err instanceof Error ? err.message : 'Failed to delete conversation');
    }
  };

  const startEditingTitle = (
    conversation: Conversation | ConversationSummary,
    e: React.MouseEvent,
  ) => {
    e.stopPropagation();
    setEditingTitle(conversation.id);
    setTitleInput(conversation.title);
  };

  const saveTitle = async (conversationId: string) => {
    if (!titleInput.trim()) {
      setEditingTitle(null);
      setEditingHeaderTitle(null);
      return;
    }

    try {
      const updated = await api.updateConversationTitle(
        conversationId,
        titleInput.trim(),
        workspaceId,
      );
      setConversations((prev) =>
        prev.map((c) =>
          c.id === conversationId
            ? { ...c, title: updated.title, updated_at: updated.updated_at }
            : c,
        ),
      );
      setConversationSummaries((prev) =>
        prev.map((summary) =>
          summary.id === conversationId
            ? { ...summary, title: updated.title, updated_at: updated.updated_at }
            : summary,
        ),
      );
      if (activeConversation?.id === conversationId) {
        setActiveConversation((prev) =>
          prev?.id === conversationId
            ? { ...prev, title: updated.title, updated_at: updated.updated_at }
            : prev,
        );
      }
      setEditingTitle(null);
      setEditingHeaderTitle(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to update title');
    }
  };

  const syncUpdatedConversationModel = useCallback(
    (conversation: ConversationWindowMetadata, updated: Conversation) => {
      updateStandaloneMetadata({
        ...conversation,
        model: updated.model,
        updated_at: updated.updated_at,
      });
      setActiveConversation((prev) =>
        prev?.id === updated.id
          ? { ...prev, model: updated.model, updated_at: updated.updated_at }
          : prev,
      );
      setConversations((prev) =>
        prev.map((c) =>
          c.id === updated.id ? { ...c, model: updated.model, updated_at: updated.updated_at } : c,
        ),
      );
      setConversationSummaries((prev) =>
        prev.map((summary) =>
          summary.id === updated.id
            ? { ...summary, model: updated.model, updated_at: updated.updated_at }
            : summary,
        ),
      );
    },
    [updateStandaloneMetadata],
  );

  const changeModel = async (newModel: string) => {
    const conversation = activeConversationMetadata;
    if (!conversation || isStreaming) return;

    try {
      const selection = resolveConversationModelSelection(newModel, availableModels);
      const requestedModelId = selection.modelId || newModel.trim();
      const requestedProvider = selection.explicitProvider || selection.inferredProvider;
      const requestedProviderForApi =
        requestedProvider && KNOWN_PROVIDER_KEYS.has(requestedProvider)
          ? (requestedProvider as LlmProviderWire)
          : undefined;
      const selected = selection.matchedModel;

      const updated = await api.updateConversationModel(
        conversation.id,
        selected?.id || requestedModelId,
        workspaceId,
        selected?.provider || requestedProviderForApi,
      );
      syncUpdatedConversationModel(conversation, updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to change model');
    }
  };

  const isMountedForReconcileRef = useRef(true);
  useEffect(() => {
    isMountedForReconcileRef.current = true;
    return () => {
      isMountedForReconcileRef.current = false;
    };
  }, []);
  const reconcilingEmptyModelRef = useRef<string | null>(null);
  useEffect(() => {
    const targetConversation = activeConversation ?? activeConversationMetadata;
    const isEmpty = activeConversation
      ? activeConversation.messages.length === 0
      : activeConversationMetadata
        ? !standaloneWindow.initialLoading &&
          (activeConversationMetadata.message_count ?? 0) === 0 &&
          visibleMessageEntries.length === 0
        : false;
    if (
      !personalOnly ||
      needsModel ||
      isStreaming ||
      isReadOnly ||
      !targetConversation ||
      !isEmpty ||
      targetConversation.active_task_id ||
      availableModels.length === 0
    ) {
      return;
    }
    const admitted = resolveDesktopAdmittedModel(
      targetConversation.model,
      availableModels,
      modelsMeta?.default_model,
    );
    if (admitted) {
      reconcilingEmptyModelRef.current = null;
      return;
    }
    const target = pickDesktopDefaultModel(availableModels, modelsMeta);
    if (!target) return;
    const attemptKey = `${targetConversation.id}:${targetConversation.model}->${toProviderScopedModelKey(target.provider, target.id)}`;
    if (reconcilingEmptyModelRef.current === attemptKey) return;
    reconcilingEmptyModelRef.current = attemptKey;
    const targetProvider = KNOWN_PROVIDER_KEYS.has(target.provider)
      ? (target.provider as LlmProviderWire)
      : undefined;
    void api
      .updateConversationModel(targetConversation.id, target.id, undefined, targetProvider, {
        onlyIfEmpty: true,
        expectedModel: targetConversation.model,
      })
      .then((updated) => {
        if (isMountedForReconcileRef.current && reconcilingEmptyModelRef.current === attemptKey) {
          syncUpdatedConversationModel(targetConversation, updated);
        }
      })
      .catch(() => {
        // Keep the attempt key so failures and 409 conflicts do not retry in a tight loop.
      });
  }, [
    activeConversation,
    activeConversationMetadata,
    availableModels,
    isReadOnly,
    isStreaming,
    modelsMeta,
    needsModel,
    personalOnly,
    standaloneWindow.initialLoading,
    syncUpdatedConversationModel,
    visibleMessageEntries.length,
  ]);

  const startFreshConversation = async () => {
    if (isReadOnly || isCreatingFreshConversation) return;
    // Start a fresh conversation and detach from any currently streaming one.
    shouldAutoScrollRef.current = true;
    try {
      setIsCreatingFreshConversation(true);
      setIsConversationSwitchLoading(true);
      clearActiveStreamingUi();
      const conversation = await api.createConversation(getNewConversationRequest(), workspaceId);
      applyCreatedConversation(conversation);
      setInterruptedTask(null);
      setHitMaxIterations(false);
      setIsConnectionError(false);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create conversation');
    } finally {
      setIsCreatingFreshConversation(false);
      setIsConversationSwitchLoading(false);
    }
  };

  const stopStreaming = async () => {
    // Cancel regular streaming
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }

    // Queue reconciliation may reconnect before the task-state safety poll has
    // hydrated `activeTask`, so fall back to the queue snapshot's task id.
    const taskIdToCancel =
      activeTask && (activeTask.status === 'pending' || activeTask.status === 'running')
        ? activeTask.id
        : conversationQueue.state.activeTaskId === compactionTaskRef.current
          ? null
          : conversationQueue.state.activeTaskId;
    if (taskIdToCancel) {
      try {
        await api.cancelChatTask(taskIdToCancel, workspaceId);
      } catch (err) {
        console.error('Failed to cancel task:', err);
      }
    }

    stopTaskStreaming();
    setActiveTask(null);
    setInterruptedTask(null);
    if (activeConversationRef.current) {
      syncConversationActiveTaskId(activeConversationRef.current.id, null);
    }
    // Don't modify isStreaming yet to avoid UI flash/loss of content during refresh

    // Refresh conversation to get current state (including partial messages)
    const currentConversation = activeConversationRef.current;
    if (currentConversation) {
      try {
        const updated = await api.getConversation(currentConversation.id, workspaceId);
        const resolved = applyFallbackAssistantIfNeeded(updated);
        setActiveConversation(resolved);
        setConversations((prev) => prev.map((c) => (c.id === resolved.id ? resolved : c)));
      } catch (err) {
        console.error('Failed to update conversation after stop:', err);

        // If refresh fails, still preserve what the user saw in the stream.
        const localConversation = activeConversationRef.current;
        if (localConversation) {
          const fallbackConversation = applyFallbackAssistantIfNeeded(localConversation);
          setActiveConversation(fallbackConversation);
          setConversations((prev) =>
            prev.map((c) => (c.id === fallbackConversation.id ? fallbackConversation : c)),
          );
        }
      }
    }

    // Always clear streaming state at the end
    await conversationQueue.refetch();
    setStreamingContent('');
    setStreamingEvents([]);
    setIsStreaming(false);
  };

  const resendMessage = () => {
    if (lastSentMessage && !isStreaming && !isReplayPendingRef.current) {
      setError(null);
      setIsConnectionError(false);
      if (
        draftKey &&
        composerPayload(serializeRichChatSegments(messageSegments), attachments).trim() ===
          lastSentMessage
      ) {
        void sendMessage();
        return;
      }
      // Directly send the message without setting inputValue
      sendMessageDirect(lastSentMessage);
    }
  };

  const continueConversation = async () => {
    if (!activeConversationMetadata || isStreaming || isReplayPendingRef.current) return;
    setHitMaxIterations(false);
    setInterruptedTask(null);
    // Directly send the continuation message
    sendMessageDirect('continue');
  };

  const getBranchSendBlockReason = useCallback(
    async (
      branchKind: ConversationBranchKind,
      conversation: Conversation | null,
    ): Promise<string | null> => {
      if (!branchStartsGeneration(branchKind) || !conversation) {
        return null;
      }
      if (sendBlockRef.current) return sendBlockRef.current;

      const modelState = isModelsLoading
        ? await awaitModelsReady()
        : { models: availableModels, meta: modelsMeta };
      if (sendBlockRef.current) return sendBlockRef.current;
      const allowedModels = modelState.meta?.allowed_models ?? [];
      if (!allowedModels.length) {
        return null;
      }

      const selection = resolveConversationModelSelection(
        conversation.model || '',
        modelState.models,
      );
      if (!selection.modelId) {
        return null;
      }

      const scopedIdentifier = resolvedModelSelectionKey(selection);

      if (!modelIdentifierInList(scopedIdentifier, allowedModels)) {
        return MODEL_REMOVED_FROM_CHAT_MODELS_MESSAGE;
      }

      return null;
    },
    [availableModels, awaitModelsReady, isModelsLoading, modelsMeta],
  );

  // Direct message send - bypasses inputValue state for programmatic sending
  const sendMessageDirect = async (
    message: string,
    options?: {
      allowDuringCompaction?: boolean;
      conversationOverride?: Conversation | null;
      submittedSegments?: RichChatSegment[];
    },
  ) => {
    let conversation =
      options?.conversationOverride ?? activeConversation ?? activeConversationMetadata;
    const origin = desktopLaunchId ? desktopLaunchSignal(desktopLaunchId) : undefined;
    if (
      (desktopLaunchId && !origin) ||
      sendBlockRef.current ||
      !message.trim() ||
      !conversation ||
      isStreaming ||
      isReplayPendingRef.current ||
      (!options?.allowDuringCompaction && isActiveConversationCompacting) ||
      isReadOnly
    )
      return;
    shouldAutoScrollRef.current = true;
    let completeConversation =
      options?.conversationOverride ??
      (activeConversation?.id === conversation.id ? activeConversation : null);

    // A non-empty partial window with no persisted total cannot safely estimate
    // context from its slice. Hydrate only for that unknown-total case.
    if (
      !completeConversation &&
      visibleMessageEntries.length > 0 &&
      conversation.total_tokens <= 0
    ) {
      try {
        completeConversation = await ensureFullActiveConversation();
      } catch (error) {
        if (origin?.aborted) return;
        throw error;
      }
      if (origin?.aborted) return;
      conversation = completeConversation;
    }

    const userMessage = message.trim();
    setError(null);
    setHitMaxIterations(false);
    setIsConnectionError(false);
    setLastSentMessage(userMessage);

    if (
      personalOnly &&
      !needsModel &&
      !conversation.active_task_id &&
      (completeConversation?.messages.length ?? visibleMessageEntries.length) === 0 &&
      (conversation.message_count ?? 0) === 0
    ) {
      let settledModels = availableModels;
      let settledMeta = modelsMeta;
      let admitted = resolveDesktopAdmittedModel(
        conversation.model,
        settledModels,
        settledMeta?.default_model,
      );
      if (!admitted && (settledModels.length === 0 || isModelsLoading)) {
        const modelState = await awaitModelsReady();
        if (origin?.aborted) return;
        settledModels = modelState.models;
        settledMeta = modelState.meta;
        admitted = resolveDesktopAdmittedModel(
          conversation.model,
          settledModels,
          settledMeta?.default_model,
        );
      }
      if (!admitted) {
        const target = pickDesktopDefaultModel(settledModels, settledMeta);
        if (target) {
          const targetProvider = KNOWN_PROVIDER_KEYS.has(target.provider)
            ? (target.provider as LlmProviderWire)
            : undefined;
          try {
            const updated = await api.updateConversationModel(
              conversation.id,
              target.id,
              undefined,
              targetProvider,
              { onlyIfEmpty: true, expectedModel: conversation.model },
            );
            if (origin?.aborted) return;
            syncUpdatedConversationModel(conversation, updated);
            conversation = {
              ...conversation,
              model: updated.model,
              updated_at: updated.updated_at,
            };
            if (completeConversation) {
              completeConversation = {
                ...completeConversation,
                model: updated.model,
                updated_at: updated.updated_at,
              };
            }
          } catch (err) {
            if (isRecord(err) && err.status === 409) {
              try {
                const refreshed = await api.getConversation(conversation.id, undefined, origin);
                if (origin?.aborted) return;
                if (standaloneSelectedIdRef.current === conversation.id) {
                  setActiveConversation(refreshed);
                }
                syncUpdatedConversationModel(conversation, refreshed);
                const refreshedAdmitted = resolveDesktopAdmittedModel(
                  refreshed.model,
                  settledModels,
                  settledMeta?.default_model,
                );
                if (
                  refreshed.messages.length === 0 &&
                  !refreshed.active_task_id &&
                  refreshedAdmitted
                ) {
                  conversation = refreshed;
                  completeConversation = refreshed;
                } else {
                  const stillSelected = standaloneSelectedIdRef.current === conversation.id;
                  if (stillSelected) {
                    setError(
                      'Conversation changed before sending. Review the selected model and try again.',
                    );
                  }
                  return false;
                }
              } catch {
                const stillSelected = standaloneSelectedIdRef.current === conversation.id;
                if (stillSelected) {
                  setError('Conversation changed before sending. Reload and try again.');
                }
                return false;
              }
            } else {
              const stillSelected = standaloneSelectedIdRef.current === conversation.id;
              if (stillSelected) {
                reportDesktopProviderError(
                  desktopProviderError(err),
                  conversation.model,
                  conversation.id,
                );
                setError(err instanceof Error ? err.message : 'Failed to change model');
              }
              return false;
            }
          }
        }
      }
    }

    const contextLimit = getContextLimit(conversation.model);
    const desktopSendModel = personalOnly
      ? resolveDesktopAdmittedModel(conversation.model, availableModels, modelsMeta?.default_model)
      : null;
    // Desktop setup can only ask compatible servers for a size; for the others the service reports why.
    const serviceChecksSize =
      personalOnly &&
      (desktopSendModel?.provider ?? parseScopedModelIdentifier(conversation.model).provider) !==
        'openai_compatible';
    if (contextLimit === null && !serviceChecksSize) {
      setError(
        personalOnly
          ? "This model's context size is unknown. Enter it in Settings > AI provider, then send again."
          : 'This OpenAI-compatible model has no known context limit. Ask an administrator to fetch or configure its documented context limit before chatting.',
      );
      return;
    }

    if (contextLimit !== null) {
      const contextUsage = calculateConversationContextUsage({
        messages: completeConversation?.messages ?? [],
        persistedConversationTokens: conversation.total_tokens,
        contextLimit,
        inputText: userMessage,
      });

      if (!contextUsage.hasHeadroom) {
        setError(
          `Context limit nearly reached (${contextUsage.projectedInputPercent}%). Consider starting a new conversation.`,
        );
        return;
      }
    }

    if (onUserMessageSubmitted) {
      try {
        await onUserMessageSubmitted(userMessage);
      } catch (callbackError) {
        console.warn('Failed to run message submit callback:', callbackError);
      }
    }

    if (sendBlockRef.current || origin?.aborted) return;
    setIsStreaming(true);
    setStreamingConversationId(conversation.id);
    setStreamingContent('');
    setStreamingEvents([]);
    setHitMaxIterations(false);

    try {
      // Use background task streaming
      const submittedSegments = options?.submittedSegments;
      const submittedKey =
        personalOnly && submittedSegments
          ? personalDraftKey(currentUser.id, conversation.id)
          : null;
      return await startTaskAndStream(
        conversation.id,
        userMessage,
        completeConversation,
        submittedKey && submittedSegments
          ? () => clearSubmittedDraft(submittedKey, submittedSegments)
          : undefined,
        origin,
      );
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : 'Failed to send message';

      // Check for connection errors
      const isConnError =
        errorMessage.toLowerCase().includes('502') ||
        errorMessage.toLowerCase().includes('503') ||
        errorMessage.toLowerCase().includes('connection') ||
        errorMessage.toLowerCase().includes('network') ||
        errorMessage.toLowerCase().includes('fetch');
      const stillSelected = workspaceId
        ? activeConversationRef.current?.id === conversation.id
        : standaloneSelectedIdRef.current === conversation.id;
      if (personalOnly && isDesktopDeliveryUnconfirmed(err)) {
        markDeliveryUnconfirmed(personalDraftKey(currentUser.id, conversation.id));
      } else if (stillSelected) {
        reportDesktopProviderError(desktopProviderError(err), conversation.model, conversation.id);
        setIsConnectionError(isConnError);
        setError(errorMessage);
      }

      setIsStreaming(false);
      setStreamingContent('');
      setStreamingEvents([]);
      return false;
    }
  };

  useEffect(() => {
    sendQueuedAfterCompactionRef.current = (conversation: Conversation) => {
      const queued = queuedCompactionMessageRef.current;
      if (!queued || queued.conversationId !== conversation.id) return;

      setQueuedCompactionMessage(null);
      void sendMessageDirect(queued.serializedMessage, {
        allowDuringCompaction: true,
        conversationOverride: conversation,
        submittedSegments: queued.inputSegments,
      }).then((sent) => {
        if (
          !sent &&
          (!personalOnly ||
            (standaloneSelectedIdRef.current === conversation.id &&
              segmentsAreEmpty(messageSegmentsRef.current)))
        ) {
          setMessageSegments(queued.inputSegments ?? plainTextToSegments(queued.inputText));
          setAttachments(queued.attachments);
        }
      });
    };
    return () => {
      sendQueuedAfterCompactionRef.current = null;
    };
  });

  const sendMessage = async () => {
    const hasComposerContent = !segmentsAreEmpty(messageSegments);
    if (
      (!hasComposerContent && attachments.length === 0) ||
      !activeConversationMetadata ||
      isStreaming ||
      isReplayPendingRef.current ||
      isReadOnly
    )
      return;
    if (hasQueuedCompactionMessageForActiveConversation) return;

    const serializedUserMessage = serializeRichChatSegments(messageSegments);
    const restoreSegments = messageSegments;
    const messageAttachments = [...attachments];

    if (isActiveConversationCompacting) {
      const serializedMessage = composerPayload(serializedUserMessage, messageAttachments);
      const displayContent =
        messageAttachments.length > 0
          ? attachmentsToContentParts(serializedUserMessage, messageAttachments)
          : serializedUserMessage;

      setMessageSegments(EMPTY_RICH_SEGMENTS);
      setAttachments([]);
      setShowSidebar(false);
      setQueuedCompactionMessage({
        id: `${Date.now()}-${Math.random()}`,
        conversationId: activeConversationMetadata.id,
        compactionStatus: 'compacting',
        serializedMessage,
        displayContent,
        inputText: serializedUserMessage,
        inputSegments: restoreSegments,
        attachments: messageAttachments,
        timestamp: new Date().toISOString(),
      });
      shouldAutoScrollRef.current = true;
      return;
    }

    setMessageSegments(EMPTY_RICH_SEGMENTS);
    setAttachments([]);

    // Auto-collapse sidebar when user starts chatting
    setShowSidebar(false);

    const message = composerPayload(serializedUserMessage, messageAttachments);
    const sent = await sendMessageDirect(message, { submittedSegments: restoreSegments });
    if (
      !sent &&
      (!draftKey ||
        (activeDraftKey.current === draftKey &&
          (messageSegmentsRef.current === restoreSegments ||
            segmentsAreEmpty(messageSegmentsRef.current))))
    ) {
      setMessageSegments(restoreSegments);
      if (messageAttachments.length > 0) setAttachments(messageAttachments);
    }
  };

  const contentPartsToAttachments = useCallback(
    async (parts: ContentPart[]): Promise<AttachmentFile[]> => {
      // Extract mime type from data URL (e.g., "data:image/png;base64,..." -> "image/png")
      const extractMimeFromDataUrl = (url: string): string => {
        const match = url.match(/^data:([^;,]+)/);
        return match?.[1] || 'image/png';
      };

      return Promise.all(
        parts
          .filter((p) => p.type === 'image_url' || p.type === 'file')
          .map(async (p, i) => {
            if (p.type === 'image_url') {
              const url = p.image_url.url;
              const mimeType = extractMimeFromDataUrl(url);
              let resized = url;
              try {
                resized = await resizeAttachmentImageDataUrl(url, mimeType);
              } catch {
                // Keep the original image when the optional resize step fails.
              }
              return {
                id: `edit-attachment-${i}-${Date.now()}`,
                type: 'image' as const,
                name: 'Attached Image',
                size: 0,
                mimeType,
                preview: resized,
                dataUrl: resized,
              } as AttachmentFile;
            }
            // Handle file type
            const filePart = p as {
              filename?: string;
              size_bytes?: number;
              mime_type?: string;
              file_path?: string;
              attachment_id?: string;
              attachment_source?: string;
              expires_at?: string;
            };
            return {
              id: `edit-attachment-${i}-${Date.now()}`,
              type: 'file' as const,
              name: filePart.filename || 'file',
              size: filePart.size_bytes || 0,
              mimeType: filePart.mime_type || 'application/octet-stream',
              filePath: filePart.file_path,
              attachmentId: filePart.attachment_id,
              attachmentSource: filePart.attachment_source,
              expiresAt: filePart.expires_at,
            } as AttachmentFile;
          }),
      );
    },
    [],
  );

  const queueMessage = async () => {
    if (
      sendBlockRef.current ||
      isQueueingRef.current ||
      !activeConversationMetadata ||
      isReadOnly ||
      hasQueuedCompactionMessageForActiveConversation ||
      (segmentsAreEmpty(messageSegments) && attachments.length === 0)
    ) {
      return;
    }
    const queuedSegments = messageSegments;
    const queuedAttachments = attachments;
    const serializedMessage = serializeRichChatSegments(queuedSegments);
    const message = composerPayload(serializedMessage, queuedAttachments);
    isQueueingRef.current = true;
    setIsQueueing(true);
    try {
      const response = await conversationQueue.enqueue({ message, segments: queuedSegments });
      if (draftKey) clearSubmittedDraft(draftKey, queuedSegments);
      if (
        messageSegmentsRef.current === queuedSegments &&
        attachmentsRef.current === queuedAttachments
      ) {
        messageSegmentsRef.current = EMPTY_RICH_SEGMENTS;
        attachmentsRef.current = [];
        setMessageSegments(EMPTY_RICH_SEGMENTS);
        setAttachments([]);
      }
      if (response?.status === 'started') {
        syncConversationActiveTaskId(activeConversationMetadata.id, response.task.id);
        setActiveTask(response.task);
        const refreshed = await api.getConversation(activeConversationMetadata.id, workspaceId);
        if (activeConversationRef.current?.id === refreshed.id) {
          setActiveConversation(refreshed);
          setConversations((current) =>
            current.map((conversation) =>
              conversation.id === refreshed.id ? refreshed : conversation,
            ),
          );
        }
      }
    } catch (queueError) {
      if (draftKey && isDesktopDeliveryUnconfirmed(queueError)) markDeliveryUnconfirmed(draftKey);
      else setError(queueError instanceof Error ? queueError.message : 'Failed to queue message');
    } finally {
      isQueueingRef.current = false;
      setIsQueueing(false);
    }
  };

  const restoreQueuedMessage = async (itemId: string) => {
    if (!segmentsAreEmpty(messageSegmentsRef.current) || attachmentsRef.current.length > 0) return;
    try {
      const item = await conversationQueue.deleteItem(itemId);
      const parsedMessage = parseMessageContent(item.message);
      const restoredSegments = item.segments.length
        ? (item.segments as RichChatSegment[])
        : plainTextToSegments(parsedMessage.text);
      const restoredAttachments = await contentPartsToAttachments(parsedMessage.attachments);
      if (draftKey && activeDraftKey.current !== draftKey) {
        writePersonalDraft(draftKey, segmentsToPlainText(restoredSegments));
        return;
      }
      const currentSegments = messageSegmentsRef.current;
      const currentAttachments = attachmentsRef.current;
      const restoredDraftSeparator: RichChatSegment = { type: 'text', text: '\n' };
      const mergedSegments = segmentsAreEmpty(currentSegments)
        ? restoredSegments
        : [...currentSegments, restoredDraftSeparator, ...restoredSegments];
      const mergedAttachments = [...currentAttachments, ...restoredAttachments];
      messageSegmentsRef.current = mergedSegments;
      attachmentsRef.current = mergedAttachments;
      setMessageSegments(mergedSegments);
      if (draftKey) writePersonalDraft(draftKey, segmentsToPlainText(mergedSegments));
      setAttachments(mergedAttachments);
    } catch (queueError) {
      if (!(queueError instanceof QueueRaceError)) {
        setError(
          queueError instanceof Error ? queueError.message : 'Failed to edit queued message',
        );
      }
    }
  };

  const submitComposerMessage = () => {
    if (sendBlockRef.current) return;
    if (isStreaming || conversationQueue.state.items.length > 0) {
      void queueMessage();
      return;
    }
    void sendMessage();
  };

  const dispatchQueuedMessages = () => {
    if (sendBlockRef.current) return;
    void conversationQueue.dispatch().catch((dispatchError) => {
      setError(dispatchError instanceof Error ? dispatchError.message : 'Failed to resume queue');
    });
  };

  const removeQueuedMessage = async (itemId: string) => {
    try {
      await conversationQueue.deleteItem(itemId);
      setQueueItemErrors((current) => {
        const { [itemId]: _removed, ...remaining } = current;
        return remaining;
      });
    } catch (queueError) {
      if (!(queueError instanceof QueueRaceError)) {
        setQueueItemErrors((current) => ({
          ...current,
          [itemId]:
            queueError instanceof Error ? queueError.message : 'Failed to remove queued message',
        }));
      }
    }
  };

  const startEditMessage = async (
    idx: number,
    _content: string,
    _attachments: ContentPart[] = [],
  ) => {
    let conversation: Conversation;
    try {
      conversation = await ensureFullActiveConversation();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load message for editing');
      return;
    }
    if (conversation.id !== standaloneSelectedIdRef.current && !workspaceId) return;
    const message = conversation.messages[idx];
    if (!message || message.role !== 'user') return;
    const { text: content, attachments } = parseMessageContent(message.content);
    setEditingMessageIdx(idx);
    const segments = plainTextToSegments(content);
    editMessageSegmentsRef.current = segments;
    setEditMessageSegments(segments);
    activeComposerRef.current = 'edit';

    const files = await contentPartsToAttachments(attachments);
    setEditMessageAttachments(files);
  };

  const cancelEditMessage = () => {
    setEditingMessageIdx(null);
    editMessageSegmentsRef.current = EMPTY_RICH_SEGMENTS;
    setEditMessageSegments(EMPTY_RICH_SEGMENTS);
    setEditMessageAttachments([]);
    activeComposerRef.current = 'main';
  };

  const handleEditSegmentsChange = useCallback((next: RichChatSegment[]) => {
    editMessageSegmentsRef.current = next;
    setEditMessageSegments(next);
  }, []);

  // Focus the edit composer when an edit session begins so the caret lands in
  // the box the user is editing (and chip insertion targets it).
  useEffect(() => {
    if (editingMessageIdx === null) return;
    const handle = requestAnimationFrame(() => editRichInputRef.current?.focus());
    return () => cancelAnimationFrame(handle);
  }, [editingMessageIdx]);

  const handleRemoveEditReference = useCallback((referenceId: string) => {
    setEditMessageSegments((current) => {
      const next = current.filter(
        (segment) => segment.type !== 'ref' || segment.reference.id !== referenceId,
      );
      editMessageSegmentsRef.current = next;
      return next;
    });
  }, []);

  const createBranchForMessageMutation = useCallback(
    async (
      conversationId: string,
      branchPointIndex: number,
      messageCount: number,
      branchKind: ConversationBranchKind,
    ) => {
      if (branchPointIndex < 0 || branchPointIndex >= messageCount) {
        return null;
      }

      const blockReason = await getBranchSendBlockReason(branchKind, activeConversation);
      if (blockReason) {
        throw new Error(blockReason);
      }

      const createdBranch = await api.createConversationBranch(
        conversationId,
        {
          from_message_index: branchPointIndex,
          branch_kind: branchKind,
          auto_snapshot: Boolean(workspaceId),
        },
        workspaceId,
      );

      // The backend always clears active_branch_id when a new branch is
      // created (the conversation moves to the live path). Mirror that in
      // local state immediately so the branch nav lineage walk does not
      // still resolve to the prior branch and show e.g. "5/11" when the
      // user is actually on the new "11/11" branch. This applies uniformly
      // to edit, replay, and delete flows.
      setActiveConversation((prev) =>
        prev && prev.id === conversationId && prev.active_branch_id !== null
          ? { ...prev, active_branch_id: null }
          : prev,
      );
      setConversations((prev) =>
        prev.map((c) =>
          c.id === conversationId && c.active_branch_id !== null
            ? { ...c, active_branch_id: null }
            : c,
        ),
      );

      if (createdBranch.parent_branch_id) {
        const anchorIndex = getConversationBranchAnchorIndex(
          branchPointIndex,
          createdBranch.branch_kind ?? branchKind,
          messageCount,
        );
        const selectionKey = getConversationBranchSelectionKey(branchPointIndex, anchorIndex);
        setBranchSelections((prev) => ({
          ...prev,
          [selectionKey]: createdBranch.parent_branch_id!,
        }));
      }

      // Inject the newly created branch into UI state using the actual server
      // response from the POST request. This avoids waiting for a secondary
      // GET request (refreshBranchPoints) to finish before the UI updates,
      // ensuring the X/N nav count bumps instantaneously before the streaming
      // task even starts.
      //
      // Also mirror the backend's sibling-absorption: when a new branch is
      // created at bp=K, the server deletes sibling branches at bp>K that
      // share the same parentBranchId (see repository.create_conversation_branch).
      // Dropping those siblings client-side makes the injected count match the
      // final server state, avoiding a visible flicker when the refresh GET
      // lands.
      setBranchPoints((prev) => {
        const parentBranchId = createdBranch.parent_branch_id ?? null;
        // 1) Remove entries whose branches are fully absorbed siblings.
        const filtered = prev
          .map((p) => {
            if (p.branch_point_index <= branchPointIndex) return p;
            const kept = p.branches.filter(
              (b) => (b.parent_branch_id ?? null) !== parentBranchId || b.id === createdBranch.id,
            );
            if (kept.length === p.branches.length) return p;
            return { ...p, branches: kept };
          })
          .filter((p) => p.branches.length > 0);
        // 2) Insert/merge the newly created branch at its own bp.
        const existingIdx = filtered.findIndex((p) => p.branch_point_index === branchPointIndex);
        if (existingIdx >= 0) {
          const next = [...filtered];
          next[existingIdx] = {
            ...next[existingIdx],
            branches: [...next[existingIdx].branches, createdBranch],
          };
          return next;
        }
        return [
          ...filtered,
          {
            branch_point_index: branchPointIndex,
            branches: [createdBranch],
            active_branch_id: null,
          },
        ];
      });

      // Refresh branch points immediately so the X/N nav reflects the new
      // branch on the very next render. Fire-and-forget: this drives only
      // the visual count and must not block the caller's optimistic UI
      // update (message truncation, snapshot restore, etc.).
      void refreshBranchPoints(conversationId, { invalidate: true });

      // Branch creation with auto_snapshot may have created a new userspace
      // snapshot. Notify parent so the snapshots panel can refresh.
      if (workspaceId) {
        try {
          onSnapshotsMaybeChanged?.();
        } catch (notifyErr) {
          console.warn('onSnapshotsMaybeChanged threw:', notifyErr);
        }
      }

      return createdBranch;
    },
    [
      activeConversation,
      workspaceId,
      onSnapshotsMaybeChanged,
      refreshBranchPoints,
      getBranchSendBlockReason,
    ],
  );

  // Walk back from messageIdx to the nearest user message. Branches are
  // always anchored at user messages so the branch nav appears on a single,
  // predictable row and replay/edit/delete cannot collide by anchoring at
  // assistant indices.
  const findUserMessageIndexAtOrBefore = useCallback(
    (messages: ChatMessage[], messageIdx: number): number => {
      let i = Math.min(messageIdx, messages.length - 1);
      while (i >= 0 && messages[i]?.role !== 'user') {
        i--;
      }
      return i;
    },
    [],
  );

  const getDeleteBranchPointIndex = useCallback((messageIdx: number): number => {
    return Math.max(messageIdx, 0);
  }, []);

  const switchBranch = useCallback(
    async (
      branchId: string,
      conversationOverride?: Pick<Conversation, 'id' | 'active_branch_id' | 'active_task_id'>,
    ) => {
      const targetConversation =
        activeConversation?.id === conversationOverride?.id
          ? activeConversation
          : await ensureFullActiveConversation();
      if (
        !targetConversation ||
        branchSwitchingRef.current ||
        isReadOnly ||
        isStreaming ||
        isReplayPendingRef.current ||
        Boolean(targetConversation.active_task_id)
      )
        return;
      const conversationId = targetConversation.id;
      const isLiveTarget = branchId.startsWith('__current__:');
      if (
        activeConversationRef.current?.id !== conversationId ||
        workspaceIdRef.current !== workspaceId
      )
        return;
      const switchGeneration = ++branchSwitchGenerationRef.current;
      const selectionEpoch = branchSelectionEpochRef.current;
      // A switch mutation supersedes metadata that was requested before it.
      branchPointGenerationRef.current += 1;
      branchSwitchingRef.current = true;
      setBranchSwitching(true);
      try {
        // Remember the old active branch's position before switching
        const oldActiveBranchId = targetConversation.active_branch_id;
        if (oldActiveBranchId) {
          const oldBranch = branchesById.get(oldActiveBranchId);
          if (oldBranch) {
            const anchorIndex = getConversationBranchAnchorIndex(
              oldBranch.branch_point_index,
              oldBranch.branch_kind,
              targetConversation.messages.length,
            );
            const selectionKey = getConversationBranchSelectionKey(
              oldBranch.branch_point_index,
              anchorIndex,
            );
            setBranchSelections((prev) => ({ ...prev, [selectionKey]: oldActiveBranchId }));
          }
        }

        let updated: Conversation;
        if (isLiveTarget) {
          updated = await api.releaseConversationBranch(conversationId, workspaceId);
        } else {
          updated = await api.switchConversationBranch(conversationId, branchId, workspaceId);
        }

        // A late completion must never replace messages from a chat update or
        // another selected conversation.  Commit the server's branch/message
        // pair together only while its selected conversation is still current.
        if (
          branchSwitchGenerationRef.current !== switchGeneration ||
          branchSelectionEpochRef.current !== selectionEpoch ||
          activeConversationRef.current?.id !== conversationId ||
          workspaceIdRef.current !== workspaceId
        )
          return;
        branchSearchPreviewRestoreRef.current = null;
        activeConversationRef.current = updated;
        setActiveConversation((current) => (current?.id === conversationId ? updated : current));
        setConversations((prev) => prev.map((c) => (c.id === updated.id ? updated : c)));
        // Branch counts are secondary metadata: refresh them after rendering
        // the primary response, and invalidate any pre-mutation read.
        void refreshBranchPoints(conversationId, { invalidate: true });

        // Notify parent (UserSpacePanel) about the branch switch with associated snapshot
        if (onBranchSwitch) {
          if (isLiveTarget) {
            onBranchSwitch(null, null);
          } else {
            const allBranches = branchPointsRef.current.flatMap((bp) => bp.branches);
            const targetBranch = allBranches.find((b) => b.id === branchId);
            if (targetBranch && !targetBranch.branch_kind) {
              onBranchSwitch(null, null);
            } else {
              onBranchSwitch(branchId, targetBranch?.associated_snapshot_id ?? null);
            }
          }
        }
      } catch (err) {
        if (
          branchSwitchGenerationRef.current === switchGeneration &&
          branchSelectionEpochRef.current === selectionEpoch &&
          activeConversationRef.current?.id === conversationId &&
          workspaceIdRef.current === workspaceId
        ) {
          setError(err instanceof Error ? err.message : 'Failed to switch branch');
        }
      } finally {
        if (branchSwitchGenerationRef.current === switchGeneration) {
          branchSwitchingRef.current = false;
          setBranchSwitching(false);
        }
      }
    },
    [
      activeConversation,
      ensureFullActiveConversation,
      workspaceId,
      branchesById,
      refreshBranchPoints,
      onBranchSwitch,
      isReadOnly,
      isStreaming,
    ],
  );

  const renderBranchNavStack = useCallback(
    (
      groups: BranchRenderGroup[],
      conversation: Pick<Conversation, 'id' | 'active_branch_id' | 'active_task_id'>,
    ) => {
      if (groups.length === 0) return null;
      const activeBranchId = conversation.active_branch_id;
      const navigationDisabled =
        branchSwitching ||
        isReadOnly ||
        isStreaming ||
        isReplayPending ||
        Boolean(conversation.active_task_id);

      return (
        <span className="chat-branch-nav-stack" data-chat-branch-navigation="true">
          {groups.map((group) => {
            const livePathOptionId = `__current__:${group.sourceBranchPointIndex}`;
            const storedLivePathBranch = group.branches.find((b) => !b.branch_kind) ?? null;
            // Null active_branch_id denotes the live unsaved path. A saved
            // null-kind row is historical metadata, not proof of that path.
            const hasLivePathOption = !activeBranchId || !storedLivePathBranch;
            const allOptions = [
              ...group.branches.map((b) => ({
                id: b.id,
                label: b.branch_kind ? b.created_by_username || 'Branch' : 'Current',
              })),
              ...(hasLivePathOption ? [{ id: livePathOptionId, label: 'Current' }] : []),
            ];
            const newestBranch =
              group.branches.length > 0 ? group.branches[group.branches.length - 1] : null;
            const inferredCurrentBranchId = newestBranch?.parent_branch_id ?? null;
            const branchIdsInGroup = new Set(group.branches.map((b) => b.id));
            let lineageBranchId: string | null = null;
            if (activeBranchId) {
              const visited = new Set<string>();
              let curr: string | null = activeBranchId;
              while (curr && !visited.has(curr)) {
                visited.add(curr);
                if (branchIdsInGroup.has(curr)) {
                  lineageBranchId = curr;
                  break;
                }
                const parent = branchesById.get(curr);
                curr = parent?.parent_branch_id ?? null;
              }
            }

            let matchIdx = lineageBranchId
              ? allOptions.findIndex((o) => o.id === lineageBranchId)
              : -1;
            if (matchIdx < 0 && !activeBranchId) {
              if (hasLivePathOption) {
                matchIdx = allOptions.findIndex((o) => o.id === livePathOptionId);
              } else if (storedLivePathBranch) {
                matchIdx = allOptions.findIndex((o) => o.id === storedLivePathBranch.id);
              }
            }
            if (matchIdx < 0 && branchSelections[group.selectionKey]) {
              matchIdx = allOptions.findIndex((o) => o.id === branchSelections[group.selectionKey]);
            }
            if (matchIdx < 0 && inferredCurrentBranchId) {
              matchIdx = allOptions.findIndex((o) => o.id === inferredCurrentBranchId);
            }
            const currentOptionIdx = matchIdx >= 0 ? matchIdx : allOptions.length - 1;
            const isBranchSearchAnchor =
              branchSearchAnchorHint?.conversationId === conversation.id &&
              branchSearchMatchTargetsGroup(branchSearchAnchorHint, group);

            return (
              <span
                key={group.selectionKey}
                className={`chat-branch-nav${isBranchSearchAnchor ? ' chat-branch-nav-search-highlight' : ''}`}
                data-branch-selection-key={group.selectionKey}
                title={isBranchSearchAnchor ? 'Branch search match is anchored here' : undefined}
              >
                <button
                  className="chat-branch-nav-btn"
                  onClick={() => {
                    if (currentOptionIdx > 0 && !navigationDisabled)
                      switchBranch(allOptions[currentOptionIdx - 1].id, conversation);
                  }}
                  disabled={currentOptionIdx <= 0 || navigationDisabled}
                  aria-label="Previous branch"
                >
                  <ChevronLeft size={12} />
                </button>
                <span className="chat-branch-nav-label">
                  {currentOptionIdx + 1}/{allOptions.length}
                </span>
                <button
                  className="chat-branch-nav-btn"
                  onClick={() => {
                    if (currentOptionIdx < allOptions.length - 1 && !navigationDisabled)
                      switchBranch(allOptions[currentOptionIdx + 1].id, conversation);
                  }}
                  disabled={currentOptionIdx >= allOptions.length - 1 || navigationDisabled}
                  aria-label="Next branch"
                >
                  <ChevronRight size={12} />
                </button>
              </span>
            );
          })}
        </span>
      );
    },
    [
      branchSearchAnchorHint,
      branchSelections,
      branchSwitching,
      branchesById,
      isReadOnly,
      isStreaming,
      isReplayPending,
      switchBranch,
    ],
  );

  const compactActiveConversation = useCallback(
    async (replaceMarker?: CompactionReviewMarker | null) => {
      if (
        sendBlockRef.current ||
        (!activeConversation && !activeConversationMetadata) ||
        isActiveConversationCompacting ||
        isStreaming ||
        isReplayPendingRef.current ||
        isReadOnly
      )
        return;
      let conversation = activeConversation;
      if (!conversation) {
        try {
          conversation = await ensureFullActiveConversation();
        } catch (err) {
          setError(
            err instanceof Error ? err.message : 'Failed to load conversation for compaction',
          );
          return;
        }
      }
      if (sendBlockRef.current) return;
      setIsCompacting(true);
      setCompactingConversationId(conversation.id);
      setError(null);
      toastActions.info(
        replaceMarker
          ? 'Retrying conversation compaction...'
          : 'Compacting conversation context...',
      );
      try {
        const task = await api.compactConversation(
          conversation.id,
          workspaceId,
          AUTO_COMPACTION_KEEP_RECENT_PAIRS,
          replaceMarker
            ? {
                replaceMessageId: replaceMarker.messageId,
                replaceMessageIndex: replaceMarker.messageIndex,
                createRevisionBranch: true,
              }
            : undefined,
        );
        if (replaceMarker) {
          void refreshBranchPoints(conversation.id);
        }
        setActiveTask(task);
        syncConversationActiveTaskId(conversation.id, task.id);
        void watchCompactionTask(task.id, conversation.id);
      } catch (err) {
        const message = err instanceof Error ? err.message : 'Failed to compact conversation';
        setError(message);
        toastActions.error(message);
        setIsCompacting(false);
        setCompactingConversationId(null);
        if (replaceMarker) {
          setRetryingCompactionMarker((current) =>
            current?.conversationId === conversation.id &&
            current.messageIndex === replaceMarker.messageIndex &&
            (replaceMarker.messageId ? current.messageId === replaceMarker.messageId : true)
              ? null
              : current,
          );
        }
      }
    },
    [
      activeConversation,
      activeConversationMetadata,
      ensureFullActiveConversation,
      isActiveConversationCompacting,
      isReadOnly,
      isStreaming,
      refreshBranchPoints,
      syncConversationActiveTaskId,
      toastActions,
      watchCompactionTask,
      workspaceId,
    ],
  );

  const openCompactionReview = useCallback(
    async (marker: CompactionReviewMarker | null) => {
      if (!marker) return;
      let conversation = activeConversation;
      try {
        conversation ??= await ensureFullActiveConversation();
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to load compaction details');
        return;
      }
      if (!canOpenFloatingUi()) return;
      const message = conversation.messages[marker.messageIndex];
      if (
        message?.role !== 'compaction' ||
        (marker.messageId && message.message_id !== marker.messageId)
      ) {
        setError('Compaction result is no longer available');
        return;
      }
      setCompactionReviewMarker(marker);
      setCompactionReviewDraft(marker.summary);
      setCompactionReviewOriginalSummary(marker.summary);
      setCompactionReviewError(null);
      setIsEditingCompactionReview(false);
    },
    [activeConversation, canOpenFloatingUi, ensureFullActiveConversation],
  );

  const closeCompactionReview = useCallback(() => {
    if (isSavingCompactionReview) return;
    setCompactionReviewMarker(null);
    setCompactionReviewDraft('');
    setCompactionReviewOriginalSummary('');
    setCompactionReviewError(null);
    setIsEditingCompactionReview(false);
  }, [isSavingCompactionReview]);

  const retryCompactionReview = useCallback(() => {
    const conversation = activeConversation ?? activeConversationMetadata;
    if (!compactionReviewMarker || !conversation || isReplayPendingRef.current) return;
    const marker = compactionReviewMarker;
    closeCompactionReview();

    setRetryingCompactionMarker({
      conversationId: conversation.id,
      messageId: marker.messageId,
      messageIndex: marker.messageIndex,
    });

    void compactActiveConversation(marker);
  }, [
    activeConversation,
    activeConversationMetadata,
    closeCompactionReview,
    compactActiveConversation,
    compactionReviewMarker,
  ]);

  const saveCompactionReview = useCallback(async () => {
    if (
      (!activeConversation && !activeConversationMetadata) ||
      !compactionReviewMarker ||
      isSavingCompactionReview ||
      isReadOnly
    )
      return;
    let conversation = activeConversation;
    if (!conversation) {
      try {
        conversation = await ensureFullActiveConversation();
      } catch (err) {
        setCompactionReviewError(
          err instanceof Error ? err.message : 'Failed to load conversation for compaction review',
        );
        return;
      }
    }
    const summary = compactionReviewDraft.trim();
    if (!summary) {
      setCompactionReviewError('Compaction summary cannot be empty.');
      return;
    }

    // Only save if there are actual changes
    if (summary === compactionReviewOriginalSummary) {
      setIsEditingCompactionReview(false);
      return;
    }

    setIsSavingCompactionReview(true);
    setCompactionReviewError(null);
    try {
      const updated = await api.updateConversationCompactionMarker(
        conversation.id,
        {
          message_id: compactionReviewMarker.messageId,
          message_index: compactionReviewMarker.messageIndex,
          summary,
          create_revision_branch: true,
        },
        workspaceId,
      );
      setActiveConversation(updated);
      setConversations((prev) => prev.map((c) => (c.id === updated.id ? updated : c)));
      void refreshBranchPoints(updated.id);
      if (!canOpenFloatingUi()) return;
      setCompactionReviewMarker({
        ...compactionReviewMarker,
        summary,
      });
      setCompactionReviewOriginalSummary(summary);
      setIsEditingCompactionReview(false);
      toastActions.success('Compaction summary updated');
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to update compaction summary';
      setCompactionReviewError(message);
      toastActions.error(message);
    } finally {
      setIsSavingCompactionReview(false);
    }
  }, [
    activeConversation,
    activeConversationMetadata,
    canOpenFloatingUi,
    compactionReviewDraft,
    compactionReviewMarker,
    compactionReviewOriginalSummary,
    isReadOnly,
    isSavingCompactionReview,
    ensureFullActiveConversation,
    refreshBranchPoints,
    toastActions,
    workspaceId,
  ]);

  const applyBranchSearchPreview = useCallback(
    (conversation: Conversation, branchSearchMatch: ConversationBranchSearchMatch): boolean => {
      const preservedMessages = branchSearchMatch.preserved_messages ?? [];
      if (preservedMessages.length === 0) {
        return false;
      }

      const existingRestore = branchSearchPreviewRestoreRef.current;
      let originConversation = conversation;
      if (existingRestore) {
        if (existingRestore.conversation.id === conversation.id) {
          originConversation = existingRestore.conversation;
        } else {
          restoreBranchSearchPreview();
        }
      }

      const branchPointIndex = Math.max(
        0,
        Math.min(branchSearchMatch.branch_point_index, originConversation.messages.length),
      );
      const previewConversation: Conversation = {
        ...originConversation,
        active_branch_id: branchSearchMatch.branch_id,
        messages: [...originConversation.messages.slice(0, branchPointIndex), ...preservedMessages],
      };
      branchSearchPreviewRestoreRef.current = {
        conversation: originConversation,
        previewBranchId: branchSearchMatch.branch_id,
      };
      setActiveConversation(previewConversation);
      setConversations((prev) =>
        prev.map((item) => (item.id === previewConversation.id ? previewConversation : item)),
      );
      return true;
    },
    [restoreBranchSearchPreview],
  );

  const selectConversationFromSearchResult = useCallback(
    async (
      conversation: Conversation | ConversationSummary,
      branchSearchMatch?: ConversationBranchSearchMatch,
      keywordQuery?: string,
    ) => {
      let selectedConversation = await selectConversation(conversation);
      if (!selectedConversation && !workspaceId && branchSearchMatch?.branch_id) {
        try {
          const fullConversation = await api.getConversation(conversation.id, undefined);
          if (standaloneSelectedIdRef.current !== conversation.id) return;
          standaloneWindow.adoptFullConversation(fullConversation);
          setActiveConversation(fullConversation);
          setConversations((current) =>
            current.some((item) => item.id === fullConversation.id)
              ? current.map((item) => (item.id === fullConversation.id ? fullConversation : item))
              : [fullConversation, ...current],
          );
          selectedConversation = fullConversation;
        } catch (err) {
          setError(
            err instanceof Error ? err.message : 'Failed to load conversation for branch preview',
          );
          return;
        }
      }
      if (!selectedConversation) {
        return;
      }

      const trimmedKeywordQuery = keywordQuery?.trim() || '';
      if (!branchSearchMatch?.branch_id) {
        setBranchSearchAnchorHint(null);
        setChatKeywordFocusHint(
          trimmedKeywordQuery
            ? {
                conversationId: conversation.id,
                query: trimmedKeywordQuery,
                preferBranchAnchor: false,
                token: Date.now(),
              }
            : null,
        );
        return;
      }

      setBranchSearchAnchorHint({
        conversationId: conversation.id,
        branchId: branchSearchMatch.branch_id,
        branchPointIndex: Math.max(0, branchSearchMatch.branch_point_index),
      });

      const didPreview = applyBranchSearchPreview(selectedConversation, branchSearchMatch);
      if (!didPreview) {
        void refreshBranchPoints(conversation.id);
      }

      setChatKeywordFocusHint(
        trimmedKeywordQuery
          ? {
              conversationId: conversation.id,
              query: trimmedKeywordQuery,
              preferBranchAnchor: true,
              token: Date.now(),
            }
          : null,
      );
    },
    [
      applyBranchSearchPreview,
      refreshBranchPoints,
      selectConversation,
      standaloneWindow,
      workspaceId,
    ],
  );

  const jumpToBranchSearchResult = useCallback(
    async (
      conversation: Conversation | ConversationSummary,
      branchSearchMatch?: ConversationBranchSearchMatch,
      keywordQuery?: string,
    ) => {
      if (!branchSearchMatch) {
        return;
      }
      await selectConversationFromSearchResult(conversation, branchSearchMatch, keywordQuery);
    },
    [selectConversationFromSearchResult],
  );

  const jumpToInChatBranchMatch = useCallback(
    async (matchIndex: number) => {
      if (
        !activeConversation ||
        !inChatSearchIncludeBranches ||
        inChatSearchBranchMatches.length === 0
      )
        return;
      const normalized =
        ((matchIndex % inChatSearchBranchMatches.length) + inChatSearchBranchMatches.length) %
        inChatSearchBranchMatches.length;
      const match = inChatSearchBranchMatches[normalized];
      setInChatSearchBranchIndex(normalized);
      setInChatSearchActiveSource('branch');
      setBranchSearchAnchorHint({
        conversationId: activeConversation.id,
        branchId: match.branch_id,
        branchPointIndex: Math.max(0, match.branch_point_index),
      });
      applyBranchSearchPreview(activeConversation, match);
      setChatKeywordFocusHint({
        conversationId: activeConversation.id,
        query: inChatSearchTrimmedQuery,
        preferBranchAnchor: true,
        token: Date.now(),
      });
    },
    [
      activeConversation,
      applyBranchSearchPreview,
      inChatSearchIncludeBranches,
      inChatSearchBranchMatches,
      inChatSearchTrimmedQuery,
    ],
  );

  const goToNextInChatMatch = useCallback(() => {
    const branchCount = inChatSearchIncludeBranches ? inChatSearchBranchMatches.length : 0;
    if (inChatSearchTotal === 0 && branchCount === 0) return;

    if (inChatSearchActiveSource === 'branch') {
      if (inChatSearchBranchIndex < branchCount - 1) {
        void jumpToInChatBranchMatch(inChatSearchBranchIndex + 1);
        return;
      }
      if (inChatSearchTotal > 0) {
        setInChatSearchActiveSource('visible');
        setInChatSearchActiveIndex(0);
      }
      return;
    }

    if (inChatSearchActiveIndex < inChatSearchTotal - 1) {
      setInChatSearchActiveSource('visible');
      setInChatSearchActiveIndex((current) => current + 1);
      return;
    }

    if (branchCount > 0) {
      void jumpToInChatBranchMatch(0);
      return;
    }

    if (inChatSearchTotal > 0) {
      setInChatSearchActiveSource('visible');
      setInChatSearchActiveIndex(0);
    }
  }, [
    inChatSearchActiveIndex,
    inChatSearchActiveSource,
    inChatSearchBranchIndex,
    inChatSearchBranchMatches.length,
    inChatSearchIncludeBranches,
    inChatSearchTotal,
    jumpToInChatBranchMatch,
  ]);

  const goToPrevInChatMatch = useCallback(() => {
    const branchCount = inChatSearchIncludeBranches ? inChatSearchBranchMatches.length : 0;
    if (inChatSearchTotal === 0 && branchCount === 0) return;

    if (inChatSearchActiveSource === 'branch') {
      if (inChatSearchBranchIndex > 0) {
        void jumpToInChatBranchMatch(inChatSearchBranchIndex - 1);
        return;
      }
      if (inChatSearchTotal > 0) {
        setInChatSearchActiveSource('visible');
        setInChatSearchActiveIndex(inChatSearchTotal - 1);
      } else if (branchCount > 0) {
        void jumpToInChatBranchMatch(branchCount - 1);
      }
      return;
    }

    if (inChatSearchActiveIndex > 0) {
      setInChatSearchActiveSource('visible');
      setInChatSearchActiveIndex((current) => current - 1);
      return;
    }

    if (branchCount > 0) {
      void jumpToInChatBranchMatch(branchCount - 1);
      return;
    }

    if (inChatSearchTotal > 0) {
      setInChatSearchActiveSource('visible');
      setInChatSearchActiveIndex(inChatSearchTotal - 1);
    }
  }, [
    inChatSearchActiveIndex,
    inChatSearchActiveSource,
    inChatSearchBranchIndex,
    inChatSearchBranchMatches.length,
    inChatSearchIncludeBranches,
    inChatSearchTotal,
    jumpToInChatBranchMatch,
  ]);

  const copyMessageText = useCallback(async (idx: number, content: string | ContentPart[]) => {
    const { text } = parseMessageContent(content);
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopiedMessageIdx(idx);
      setTimeout(() => setCopiedMessageIdx((prev) => (prev === idx ? null : prev)), 2000);
    } catch {
      /* ignore */
    }
  }, []);

  const replayFromMessage = useCallback(
    async (messageIdx: number) => {
      if (
        (!activeConversationMetadata && !activeConversation) ||
        isStreaming ||
        isReplayPendingRef.current ||
        branchSwitchingRef.current ||
        isReadOnly
      )
        return;
      isReplayPendingRef.current = true;
      setIsReplayPending(true);
      setReplayingMessageIdx(messageIdx);
      const isStillSelected = (id: string) =>
        workspaceId
          ? activeConversationRef.current?.id === id && workspaceIdRef.current === workspaceId
          : standaloneSelectedIdRef.current === id;
      const initiatingConversationId = workspaceId
        ? (activeConversationRef.current?.id ?? null)
        : standaloneSelectedIdRef.current;
      let conversationId: string | null = null;
      let replayClaimed = false;
      try {
        const conversation = await ensureFullActiveConversation();
        conversationId = conversation.id;
        if (!conversation.messages[messageIdx]) return;
        const userIdx = findUserMessageIndexAtOrBefore(conversation.messages, messageIdx);
        if (userIdx < 0) return;
        const userMsg = conversation.messages[userIdx];
        if (!userMsg) return;
        const blockReason = await getBranchSendBlockReason('replay', conversation);
        if (blockReason) throw new Error(blockReason);
        const rawContent = userMsg.content;
        const messageToSend =
          typeof rawContent === 'string' ? rawContent : JSON.stringify(rawContent);
        const response = await api.editResendConversationMessage(
          conversationId,
          {
            message: messageToSend,
            from_message_index: userIdx,
            branch_kind: 'replay',
            auto_snapshot: Boolean(workspaceId),
          },
          workspaceId,
        );
        replayClaimed = true;
        if (!isStillSelected(conversationId)) {
          // The user switched chats while the request was pending. Record the
          // claimed task without adopting its transcript or stream here.
          syncConversationActiveTaskId(conversationId, response.task.id);
          void refreshBranchPoints(conversationId);
          if (workspaceId) {
            try {
              onSnapshotsMaybeChanged?.();
            } catch (notifyErr) {
              console.warn('onSnapshotsMaybeChanged threw:', notifyErr);
            }
          }
          return;
        }
        setError(null);
        setActiveConversation(response.conversation);
        setConversations((prev) =>
          prev.map((c) => (c.id === response.conversation.id ? response.conversation : c)),
        );
        shouldAutoScrollRef.current = true;
        setStreamingConversationId(conversationId);
        setStreamingContent('');
        setStreamingEvents([]);
        setHitMaxIterations(false);
        setIsConnectionError(false);
        // Mark the UI streaming in the same batch that releases the replay guard
        // so mutation controls never re-enable between claim and stream start.
        setIsStreaming(true);
        setActiveTask(response.task);
        setInterruptedTask(null);
        syncConversationActiveTaskId(conversationId, response.task.id);
        void connectTaskStream(response.task.id, conversationId).catch((streamError) => {
          console.error('Replay task stream failed:', streamError);
        });
        void refreshBranchPoints(conversationId);
        if (workspaceId) {
          try {
            onSnapshotsMaybeChanged?.();
          } catch (notifyErr) {
            console.warn('onSnapshotsMaybeChanged threw:', notifyErr);
          }
        }
      } catch (err) {
        const ownerConversationId = conversationId ?? initiatingConversationId;
        if (ownerConversationId && isStillSelected(ownerConversationId)) {
          setError(err instanceof Error ? err.message : 'Failed to retry message');
        } else {
          console.warn('Replay failed after leaving its conversation:', err);
        }
        if (!replayClaimed && conversationId) {
          try {
            const refreshed = await api.getConversation(conversationId, workspaceId);
            if (isStillSelected(conversationId)) {
              setActiveConversation(refreshed);
              setConversations((prev) => prev.map((c) => (c.id === refreshed.id ? refreshed : c)));
              syncConversationActiveTaskId(conversationId, refreshed.active_task_id ?? null);
            }
          } catch (refreshErr) {
            console.error('Failed to refresh conversation after replay error:', refreshErr);
          }
        }
      } finally {
        isReplayPendingRef.current = false;
        setIsReplayPending(false);
        setReplayingMessageIdx(null);
      }
    },
    [
      activeConversation,
      activeConversationMetadata,
      ensureFullActiveConversation,
      isStreaming,
      isReadOnly,
      findUserMessageIndexAtOrBefore,
      workspaceId,
      refreshBranchPoints,
      connectTaskStream,
      syncConversationActiveTaskId,
      getBranchSendBlockReason,
      onSnapshotsMaybeChanged,
    ],
  );

  const deleteFromMessage = useCallback(
    async (messageIdx: number) => {
      if (
        (!activeConversationMetadata && !activeConversation) ||
        isStreaming ||
        isReplayPendingRef.current ||
        branchSwitchingRef.current ||
        isReadOnly
      )
        return;
      const conversation = await ensureFullActiveConversation();
      const conversationId = conversation.id;
      const selectedMessage = conversation.messages[messageIdx];
      if (!selectedMessage) return;
      const selectedMessageId = selectedMessage.message_id;

      // Anchor the branch at the deleted message itself so the backend
      // preserves the truncated tail and truncates the live path to
      // [:messageIdx]. The UI surfaces the restore nav on that same row.
      const branchPointIndex = getDeleteBranchPointIndex(messageIdx);
      const rolledBackSnapshot = Boolean(
        workspaceId && selectedMessageId && selectedMessage.snapshot_restore,
      );

      try {
        // 1. Preserve the original messages on a new branch (auto-snapshots
        //    the current workspace state when running inside a workspace).
        await createBranchForMessageMutation(
          conversationId,
          branchPointIndex,
          conversation.messages.length,
          'delete',
        );

        // 2. If this message has an explicit snapshot link, restore the
        //    workspace files to that snapshot. The endpoint also truncates
        //    the chat to the link's stored restore_message_count, but since
        //    branch creation already truncated to branchPointIndex, that
        //    second truncate is a no-op (truncate cannot grow the chat).
        let updatedConversation: Conversation | null = null;
        if (rolledBackSnapshot && selectedMessageId) {
          const restored = await api.restoreConversationMessageSnapshot(
            conversationId,
            selectedMessageId,
            workspaceId,
          );
          updatedConversation = restored.conversation;
        }

        // 3. Source-of-truth resync: pull the conversation server-side so the
        //    chat reflects the truncation done by branch creation (and any
        //    further mutations the restore endpoint applied). This is one
        //    extra GET but keeps the optimistic state honest in every code
        //    path (delete-with-snapshot, delete-without-snapshot, both roles).
        if (!updatedConversation) {
          updatedConversation = await api.getConversation(conversationId, workspaceId);
        }

        setActiveConversation(updatedConversation);
        setConversations((prev) =>
          prev.map((c) => (c.id === updatedConversation!.id ? updatedConversation! : c)),
        );

        if (rolledBackSnapshot) {
          onMessageSnapshotRestored?.({
            rolledBackSnapshot: true,
            requiresRuntimeRestart: true,
          });
          // Walkback moved the snapshot cursor; tell the snapshots panel.
          try {
            onSnapshotsMaybeChanged?.();
          } catch (notifyErr) {
            console.warn('onSnapshotsMaybeChanged threw:', notifyErr);
          }
        }
        void refreshBranchPoints(conversationId);
      } catch (err) {
        console.error('Failed to delete from message:', err);
        const message = err instanceof Error ? err.message : 'Failed to delete message';
        if (canOpenFloatingUi()) setDeleteMessageError(message);
      }
    },
    [
      activeConversation,
      activeConversationMetadata,
      ensureFullActiveConversation,
      isStreaming,
      isReadOnly,
      canOpenFloatingUi,
      createBranchForMessageMutation,
      getDeleteBranchPointIndex,
      onMessageSnapshotRestored,
      onSnapshotsMaybeChanged,
      refreshBranchPoints,
      workspaceId,
    ],
  );

  const submitEditMessage = async () => {
    const editHasContent = !segmentsAreEmpty(editMessageSegments);
    if (
      sendBlockRef.current ||
      isReadOnly ||
      (!activeConversation && !activeConversationMetadata) ||
      editingMessageIdx === null ||
      (!editHasContent && editMessageAttachments.length === 0) ||
      isSubmittingEdit ||
      isReplayPendingRef.current ||
      branchSwitchingRef.current
    )
      return;
    setIsSubmittingEdit(true);
    shouldAutoScrollRef.current = true;
    let conversation: Conversation;
    try {
      conversation = await ensureFullActiveConversation();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load conversation');
      setIsSubmittingEdit(false);
      return;
    }
    const conversationId = conversation.id;

    let messageToSend: string = serializeRichChatSegments(editMessageSegments);
    if (editMessageAttachments.length > 0) {
      const normalizedEditAttachments = await Promise.all(
        editMessageAttachments.map(async (attachment) => {
          if (attachment.type !== 'image' || !attachment.dataUrl) {
            return attachment;
          }
          const resized = await resizeAttachmentImageDataUrl(
            attachment.dataUrl,
            attachment.mimeType,
          );
          return {
            ...attachment,
            dataUrl: resized,
            preview: resized,
          };
        }),
      );
      const parts = attachmentsToContentParts(messageToSend, normalizedEditAttachments);
      messageToSend = JSON.stringify(parts);
    }

    const truncateAt = Math.max(0, editingMessageIdx);

    try {
      const blockReason = await getBranchSendBlockReason('edit', conversation);
      if (blockReason) {
        throw new Error(blockReason);
      }

      const response = await api.editResendConversationMessage(
        conversationId,
        {
          message: messageToSend,
          from_message_index: truncateAt,
          branch_kind: 'edit',
          auto_snapshot: Boolean(workspaceId),
        },
        workspaceId,
      );

      // Clear edit state only after the atomic branch-and-resend succeeds.
      setEditingMessageIdx(null);
      editMessageSegmentsRef.current = EMPTY_RICH_SEGMENTS;
      setEditMessageSegments(EMPTY_RICH_SEGMENTS);
      setEditMessageAttachments([]);
      activeComposerRef.current = 'main';
      setError(null);

      setActiveConversation(response.conversation);
      setConversations((prev) =>
        prev.map((c) => (c.id === response.conversation.id ? response.conversation : c)),
      );

      setIsStreaming(true);
      setStreamingConversationId(conversationId);
      setStreamingContent('');
      setStreamingEvents([]);
      setHitMaxIterations(false);
      setIsConnectionError(false);

      setActiveTask(response.task);
      setInterruptedTask(null);
      syncConversationActiveTaskId(conversationId, response.task.id);

      await connectTaskStream(response.task.id, conversationId);

      void refreshBranchPoints(conversationId);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to resend message');
      setIsStreaming(false);
      setStreamingContent('');
      setStreamingEvents([]);
      setStreamingConversationId(null);

      try {
        const refreshed = await api.getConversation(conversationId, workspaceId);
        setActiveConversation(refreshed);
        setConversations((prev) => prev.map((c) => (c.id === refreshed.id ? refreshed : c)));
        syncConversationActiveTaskId(conversationId, refreshed.active_task_id ?? null);
      } catch (refreshErr) {
        console.error('Failed to refresh conversation after edit error:', refreshErr);
      }
    } finally {
      setIsSubmittingEdit(false);
    }
  };

  // Project the fully-serialized message (inline reference tokens + appended
  // context blocks) into the context-usage estimate so chips count toward it.
  const inputValueWithContext = useMemo(
    () => serializeRichChatSegments(messageSegments),
    [messageSegments],
  );

  // Memoize context usage calculation to avoid recalculating on every render
  const contextUsage = useMemo(() => {
    const conversation = activeConversation ?? activeConversationMetadata;
    if (!conversation) {
      return {
        currentTokens: 0,
        totalTokens: 0,
        contextLimit: defaultContextLimit,
        contextUsagePercent: 0,
        projectedInputPercent: 0,
        hasHeadroom: true,
      };
    }

    const contextLimit = getContextLimit(conversation.model);
    if (contextLimit === null) {
      return {
        currentTokens: 0,
        totalTokens: conversation.total_tokens,
        contextLimit: null,
        contextUsagePercent: 0,
        projectedInputPercent: 0,
        hasHeadroom: true,
      };
    }
    return calculateConversationContextUsage({
      messages:
        activeConversation?.id === conversation.id
          ? activeConversation.messages
          : visibleMessageEntries.flatMap((entry) =>
              entry.state === 'ready' ? [entry.message] : [],
            ),
      persistedConversationTokens: conversation.total_tokens,
      contextLimit,
      inputText: inputValueWithContext,
      isStreaming,
      streamingEvents: streamingEvents as StreamingRenderEvent[],
      streamingContent,
    });
  }, [
    activeConversation,
    activeConversationMetadata,
    defaultContextLimit,
    getContextLimit,
    inputValueWithContext,
    visibleMessageEntries,
    isStreaming,
    streamingContent,
    streamingEvents,
  ]);

  useEffect(() => {
    if (!activeConversation) {
      autoCompactionTriggerKeyRef.current = null;
      return;
    }

    if (
      autoCompactThresholdPercent >= 100 ||
      isReadOnly ||
      isStreaming ||
      isReplayPending ||
      isActiveConversationCompacting ||
      hasQueuedCompactionMessageForActiveConversation ||
      contextUsage.contextUsagePercent < autoCompactThresholdPercent
    ) {
      return;
    }

    const lastMessage = activeConversation.messages[activeConversation.messages.length - 1];
    if (lastMessage?.role === 'compaction') {
      return;
    }

    const tailKey = getConversationTailKey(activeConversation);
    const completionCandidate = autoCompactionCompletionRef.current;
    if (
      !tailKey ||
      !completionCandidate ||
      completionCandidate.conversationId !== activeConversation.id ||
      completionCandidate.messageKey !== tailKey ||
      Date.now() - completionCandidate.completedAt > AUTO_COMPACTION_COMPLETION_WINDOW_MS
    ) {
      return;
    }

    const triggerKey = `${activeConversation.id}:${tailKey}`;
    if (autoCompactionTriggerKeyRef.current === triggerKey) {
      return;
    }

    autoCompactionTriggerKeyRef.current = triggerKey;
    void compactActiveConversation();
  }, [
    activeConversation,
    autoCompactThresholdPercent,
    compactActiveConversation,
    contextUsage.contextUsagePercent,
    getConversationTailKey,
    hasQueuedCompactionMessageForActiveConversation,
    isActiveConversationCompacting,
    isReadOnly,
    isReplayPending,
    isStreaming,
  ]);

  const showWorkspaceConversationSelect = embedded && Boolean(workspaceId);
  const workspaceConversationOptions = conversations.filter(
    (conv) => conv.title !== 'Untitled Chat',
  );
  const workspaceArchivedConversationOptions = workspaceArchivedConversations.filter(
    (conv) => conv.title !== 'Untitled Chat',
  );
  const archivedConversationDisplayCount =
    archivedConversationCount ?? (archiveLoaded ? archivedConversations.length : null);
  const shareableConversationUsers = useMemo(() => {
    if (!conversationShareableUserIds || conversationShareableUserIds.length === 0) {
      return memberPickerUsers;
    }
    const allowedIds = new Set(conversationShareableUserIds);
    if (conversationOwnerId) {
      allowedIds.add(conversationOwnerId);
    }
    return memberPickerUsers.filter((user) => allowedIds.has(user.id));
  }, [memberPickerUsers, conversationOwnerId, conversationShareableUserIds]);
  const showInlineToolSelector = canUseConversationTools;

  const loadSubagentConversations = useCallback(
    async (parentConversationId: string, childIds: string[]) => {
      if (childIds.length === 0) {
        setSubagentConversationsByParent((current) => ({ ...current, [parentConversationId]: [] }));
        setSubagentLoadErrorsByParent((current) => ({ ...current, [parentConversationId]: null }));
        return;
      }

      setSubagentLoadErrorsByParent((current) => ({ ...current, [parentConversationId]: null }));
      const results = await Promise.allSettled(
        childIds.map((childId) => api.getConversation(childId, workspaceId)),
      );
      const loadedChildren = results
        .filter(
          (result): result is PromiseFulfilledResult<Conversation> => result.status === 'fulfilled',
        )
        .map((result) => result.value);
      const failureCount = results.length - loadedChildren.length;

      setSubagentConversationsByParent((current) => ({
        ...current,
        [parentConversationId]: loadedChildren,
      }));
      setSubagentLoadErrorsByParent((current) => ({
        ...current,
        [parentConversationId]:
          failureCount > 0
            ? `Failed to load ${failureCount} subagent conversation${failureCount === 1 ? '' : 's'}.`
            : null,
      }));
    },
    [workspaceId],
  );

  const toggleSubagentParent = useCallback(
    async (conv: Conversation | ConversationSummary, event: React.MouseEvent) => {
      event.stopPropagation();
      const childIds = conv.subagent_conversation_ids || [];
      if (childIds.length === 0) return;
      const nextExpanded = !expandedSubagentParents[conv.id];
      setExpandedSubagentParents((current) => ({ ...current, [conv.id]: nextExpanded }));
      if (!nextExpanded) return;
      try {
        await loadSubagentConversations(conv.id, childIds);
      } catch (err) {
        setSubagentLoadErrorsByParent((current) => ({
          ...current,
          [conv.id]: 'Failed to load subagent conversations.',
        }));
        setError(err instanceof Error ? err.message : 'Failed to load subagent conversations');
      }
    },
    [expandedSubagentParents, loadSubagentConversations],
  );

  const renderWorkspaceConversationRow = (
    conversation: Conversation,
    options?: {
      isSubagentChild?: boolean;
      branchSearchMatch?: ConversationBranchSearchMatch;
    },
  ) => {
    const isSubagentChild = options?.isSubagentChild ?? false;
    const isSelected = activeConversation?.id === conversation.id;
    const isEditing = editingTitle === conversation.id;
    const isLive = Boolean(conversation.active_task_id) || (isSelected && Boolean(activeTask));
    const isInterruptedTask =
      !isLive &&
      (isSelected ? Boolean(interruptedTask) : interruptedConversationIds.has(conversation.id));
    const isInterrupted = isInterruptedTask && !interruptDismissed;
    const branchSearchMatch = options?.branchSearchMatch;
    const branchSearchTooltip = branchSearchMatch
      ? getBranchSearchTooltip(branchSearchMatch)
      : null;
    const branchSearchLabel = branchSearchMatch ? getBranchSearchLabel(branchSearchMatch) : null;
    const branchSnippet = branchSearchMatch?.snippet?.trim() || null;
    const childCount = conversation.subagent_conversation_ids?.length || 0;
    const hasSubagentChildren = childCount > 0 && !isSubagentChild;
    const latestDenialMessageId =
      conversation.last_denial_message_id ?? getLatestDenialMessageId(conversation.messages);
    const hasUnseenDenial =
      currentUser.id !== 'anonymous' &&
      Boolean(latestDenialMessageId) &&
      getDenialNoticeSeenId(currentUser.id, conversation.id) !== latestDenialMessageId;
    const isSubagentExpanded =
      hasSubagentChildren &&
      Boolean(expandedSubagentParents[conversation.id]) &&
      !deferredWorkspaceConversationSearchQuery.trim();

    const handleSelect = () => {
      setIsWorkspaceConversationMenuOpen(false);
      void selectConversationFromSearchResult(
        conversation,
        branchSearchMatch,
        workspaceConversationSearchQuery,
      );
    };

    return (
      <div
        key={conversation.id}
        role="option"
        tabIndex={0}
        aria-selected={isSelected}
        className={`model-selector-item chat-workspace-conversation-item ${isSelected ? 'is-selected' : ''}${branchSearchMatch ? ' branch-search-result' : ''}${isSubagentChild ? ' chat-workspace-conversation-item-subagent' : ''}`}
        onClick={() => {
          handleSelect();
        }}
        onKeyDown={(event) => {
          if (isEditing) {
            return;
          }
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            handleSelect();
          }
        }}
      >
        <div className="chat-workspace-conversation-content">
          {isEditing ? (
            <textarea
              ref={(el) => {
                if (el) {
                  el.style.height = 'auto';
                  el.style.height = `${el.scrollHeight}px`;
                }
              }}
              value={titleInput}
              onChange={(e) => {
                setTitleInput(e.target.value);
                e.target.style.height = 'auto';
                e.target.style.height = `${e.target.scrollHeight}px`;
              }}
              onBlur={() => void saveTitle(conversation.id)}
              onKeyDown={(e) => {
                e.stopPropagation();
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  void saveTitle(conversation.id);
                }
                if (e.key === 'Escape') {
                  e.preventDefault();
                  setEditingTitle(null);
                }
              }}
              onClick={(e) => e.stopPropagation()}
              autoFocus
              rows={1}
              className="chat-title-input chat-workspace-conversation-title-input"
            />
          ) : (
            <>
              <span className="model-selector-item-name chat-workspace-conversation-item-name">
                {hasSubagentChildren && !deferredWorkspaceConversationSearchQuery.trim() && (
                  <button
                    type="button"
                    className="chat-subagent-expand-btn chat-workspace-conversation-expand-btn"
                    onClick={(event) => void toggleSubagentParent(conversation, event)}
                    aria-label={isSubagentExpanded ? 'Collapse subagents' : 'Expand subagents'}
                    title={isSubagentExpanded ? 'Collapse subagents' : 'Expand subagents'}
                  >
                    {isSubagentExpanded ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
                  </button>
                )}
                {hasUnseenDenial && (
                  <span
                    className="chat-denial-unseen-badge"
                    aria-label="New blocked request"
                    title="New blocked request"
                  />
                )}
                {deferredWorkspaceConversationSearchQuery.trim() ? (
                  <HighlightedText
                    text={conversation.title || 'Untitled Chat'}
                    query={workspaceConversationSearchQuery}
                  />
                ) : (
                  conversation.title || 'Untitled Chat'
                )}
              </span>
              {isSubagentChild && (
                <span className="chat-workspace-conversation-subagent-label">
                  Read-only subagent session
                </span>
              )}
              {hasSubagentChildren && !deferredWorkspaceConversationSearchQuery.trim() && (
                <span className="chat-workspace-conversation-subagent-label">
                  {childCount} subagent{childCount === 1 ? '' : 's'}
                </span>
              )}
              {branchSearchLabel && (
                <span
                  className="chat-branch-search-chip chat-workspace-branch-search-chip chat-branch-search-jump-target"
                  title={branchSearchTooltip ?? undefined}
                  role="button"
                  tabIndex={0}
                  onClick={(event) => {
                    event.stopPropagation();
                    setIsWorkspaceConversationMenuOpen(false);
                    void jumpToBranchSearchResult(
                      conversation,
                      branchSearchMatch,
                      workspaceConversationSearchQuery,
                    );
                  }}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter' || event.key === ' ') {
                      event.preventDefault();
                      event.stopPropagation();
                      setIsWorkspaceConversationMenuOpen(false);
                      void jumpToBranchSearchResult(
                        conversation,
                        branchSearchMatch,
                        workspaceConversationSearchQuery,
                      );
                    }
                  }}
                >
                  <GitBranch size={11} />
                  {branchSearchLabel}
                </span>
              )}
              {(() => {
                const snippet = deferredWorkspaceConversationSearchQuery.trim()
                  ? buildConversationSnippet(conversation, workspaceConversationSearchQuery)
                  : null;
                if (!snippet && !branchSearchMatch) return null;
                return (
                  <>
                    {snippet && (
                      <div
                        className="chat-conversation-snippet chat-workspace-conversation-snippet"
                        title={snippet}
                      >
                        <HighlightedText text={snippet} query={workspaceConversationSearchQuery} />
                      </div>
                    )}
                    {branchSearchMatch && (
                      <div
                        className="chat-conversation-snippet chat-conversation-branch-snippet chat-workspace-conversation-snippet chat-branch-search-jump-target"
                        title={branchSnippet || branchSearchTooltip || undefined}
                        role="button"
                        tabIndex={0}
                        onClick={(event) => {
                          event.stopPropagation();
                          setIsWorkspaceConversationMenuOpen(false);
                          void jumpToBranchSearchResult(
                            conversation,
                            branchSearchMatch,
                            workspaceConversationSearchQuery,
                          );
                        }}
                        onKeyDown={(event) => {
                          if (event.key === 'Enter' || event.key === ' ') {
                            event.preventDefault();
                            event.stopPropagation();
                            setIsWorkspaceConversationMenuOpen(false);
                            void jumpToBranchSearchResult(
                              conversation,
                              branchSearchMatch,
                              workspaceConversationSearchQuery,
                            );
                          }
                        }}
                      >
                        <span className="chat-branch-search-snippet-label">
                          <GitBranch size={11} />
                          Branch match
                        </span>
                        {branchSnippet ? (
                          <HighlightedText
                            text={branchSnippet}
                            query={workspaceConversationSearchQuery}
                          />
                        ) : (
                          <span>{branchSearchTooltip}</span>
                        )}
                      </div>
                    )}
                  </>
                );
              })()}
            </>
          )}
        </div>

        {!isEditing && !isSubagentChild && (
          <div
            className="chat-workspace-conversation-actions"
            onClick={(event) => event.stopPropagation()}
          >
            {deleteConfirmId === conversation.id ? (
              <>
                <button
                  type="button"
                  className="chat-action-btn confirm-delete"
                  onClick={(e) => void confirmDeleteConversation(conversation.id, e)}
                  title="Confirm delete"
                >
                  <Check size={14} />
                </button>
                <button
                  type="button"
                  className="chat-action-btn cancel-delete"
                  onClick={(e) => {
                    e.stopPropagation();
                    setDeleteConfirmId(null);
                  }}
                  title="Cancel"
                >
                  <X size={14} />
                </button>
              </>
            ) : (
              <>
                <button
                  type="button"
                  className="chat-action-btn"
                  onClick={(e) => startEditingTitle(conversation, e)}
                  title="Rename"
                >
                  <Pencil size={14} />
                </button>
                <button
                  type="button"
                  className="chat-action-btn"
                  onClick={(e) => void deleteConversation(conversation.id, e)}
                  title="Delete"
                >
                  <Trash2 size={14} />
                </button>
              </>
            )}
          </div>
        )}

        {isInterrupted && (
          <button
            type="button"
            className="chat-workspace-interrupt-dismiss is-inline"
            title="Conversation interrupted — click to dismiss"
            onClick={(e) => {
              e.stopPropagation();
              if (workspaceId) dismissInterruptAlert(currentUser.id, workspaceId);
              setInterruptDismissed(true);
            }}
          >
            <AlertCircle size={12} className="alert-icon chat-workspace-conversation-interrupted" />
            <Slash size={12} className="dismiss-icon" aria-hidden />
          </button>
        )}
        {isLive && (
          <MiniLoadingSpinner
            variant="icon"
            size={14}
            title="Processing in background"
            ariaHidden
          />
        )}
      </div>
    );
  };

  const renderSubagentChildState = (
    parentConversationId: string,
    childIds: string[],
    children: Conversation[],
    variant: 'sidebar' | 'workspace',
  ) => {
    const loadError = subagentLoadErrorsByParent[parentConversationId];
    const retryButton = (
      <button
        type="button"
        className="chat-subagent-retry-btn"
        onClick={(event) => {
          event.stopPropagation();
          void loadSubagentConversations(parentConversationId, childIds);
        }}
      >
        Retry
      </button>
    );

    if (children.length > 0) {
      return (
        <>
          {children.map((child) =>
            variant === 'workspace'
              ? renderWorkspaceConversationRow(child, { isSubagentChild: true })
              : renderConversationItem(child, {
                  isSubagentChild: true,
                  onClickOverride: async () => {
                    await selectConversation(child);
                  },
                }),
          )}
          {loadError && (
            <div className="chat-subagent-loading chat-subagent-loading-error">
              <span>{loadError}</span>
              {retryButton}
            </div>
          )}
        </>
      );
    }

    if (loadError) {
      return (
        <div className="chat-subagent-loading chat-subagent-loading-error">
          <span>{loadError}</span>
          {retryButton}
        </div>
      );
    }

    return <div className="chat-subagent-loading">Loading subagents...</div>;
  };

  const renderConversationItem = (
    conv: Conversation | ConversationSummary,
    options?: {
      searchQuery?: string;
      onClickOverride?: () => void | Promise<void>;
      branchSearchMatch?: ConversationBranchSearchMatch;
      isSubagentChild?: boolean;
    },
  ) => {
    const searchQuery = options?.searchQuery ?? '';
    const messageCount = getConversationMessageCount(conv);
    const metaMessageCount = `${messageCount} msg${messageCount === 1 ? '' : 's'}`;
    const metaTimestamp = formatChatTimestamp(conv.updated_at);
    const isActive = activeConversationId === conv.id;
    const branchSearchMatch = searchQuery.trim() ? options?.branchSearchMatch : undefined;
    const branchSnippet = branchSearchMatch?.snippet?.trim() || null;
    const snippet =
      searchQuery.trim() && 'messages' in conv ? buildConversationSnippet(conv, searchQuery) : null;
    const branchSearchTooltip = branchSearchMatch
      ? getBranchSearchTooltip(branchSearchMatch)
      : null;
    const branchSearchLabel = branchSearchMatch ? getBranchSearchLabel(branchSearchMatch) : null;
    const childCount = conv.subagent_conversation_ids?.length || 0;
    const hasSubagentChildren = childCount > 0;
    const isSubagentExpanded = Boolean(expandedSubagentParents[conv.id]);
    const latestDenialMessageId =
      conv.last_denial_message_id ??
      ('messages' in conv ? getLatestDenialMessageId(conv.messages) : null);
    const hasUnseenDenial =
      currentUser.id !== 'anonymous' &&
      Boolean(latestDenialMessageId) &&
      getDenialNoticeSeenId(currentUser.id, conv.id) !== latestDenialMessageId;
    const handleItemClick =
      options?.onClickOverride ??
      (() => selectConversationFromSearchResult(conv, branchSearchMatch, searchQuery));
    const handleBranchResultClick = (event: React.MouseEvent | React.KeyboardEvent) => {
      event.stopPropagation();
      void jumpToBranchSearchResult(conv, branchSearchMatch, searchQuery);
    };

    return (
      <div
        key={conv.id}
        className={`chat-conversation-item ${isActive ? 'active' : ''}${editingTitle === conv.id ? ' is-renaming' : ''}${branchSearchMatch ? ' branch-search-result' : ''}${options?.isSubagentChild ? ' chat-conversation-item-subagent' : ''}`}
        aria-current={isActive ? 'true' : undefined}
        onClick={() => {
          void handleItemClick();
        }}
      >
        {editingTitle === conv.id ? (
          <textarea
            ref={(el) => {
              if (el) {
                el.style.height = 'auto';
                el.style.height = `${el.scrollHeight}px`;
              }
            }}
            value={titleInput}
            onChange={(e) => {
              setTitleInput(e.target.value);
              e.target.style.height = 'auto';
              e.target.style.height = `${e.target.scrollHeight}px`;
            }}
            onBlur={() => saveTitle(conv.id)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                saveTitle(conv.id);
              }
              if (e.key === 'Escape') setEditingTitle(null);
            }}
            onClick={(e) => e.stopPropagation()}
            autoFocus
            rows={1}
            className="chat-title-input"
          />
        ) : (
          <>
            <div className="chat-conversation-title">
              {hasSubagentChildren && !searchQuery.trim() && (
                <button
                  type="button"
                  className="chat-subagent-expand-btn"
                  onClick={(event) => void toggleSubagentParent(conv, event)}
                  aria-label={isSubagentExpanded ? 'Collapse subagents' : 'Expand subagents'}
                  title={isSubagentExpanded ? 'Collapse subagents' : 'Expand subagents'}
                >
                  {isSubagentExpanded ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
                </button>
              )}
              {conv.active_task_id && (
                <span className="chat-task-indicator" title="Processing in background">
                  <MiniLoadingSpinner variant="icon" size={12} />
                </span>
              )}
              {hasUnseenDenial && (
                <span
                  className="chat-denial-unseen-badge"
                  aria-label="New blocked request"
                  title="New blocked request"
                />
              )}
              {searchQuery.trim() ? (
                <HighlightedText text={conv.title || 'Untitled Chat'} query={searchQuery} />
              ) : (
                <ChatTitle title={conv.title} />
              )}
            </div>
            <div className="chat-conversation-meta">
              <span className="chat-meta-count">{metaMessageCount}</span>
              {branchSearchLabel && (
                <span
                  className="chat-branch-search-chip chat-branch-search-jump-target"
                  title={branchSearchTooltip ?? undefined}
                  role="button"
                  tabIndex={0}
                  onClick={handleBranchResultClick}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter' || event.key === ' ') {
                      event.preventDefault();
                      handleBranchResultClick(event);
                    }
                  }}
                >
                  <GitBranch size={11} />
                  {branchSearchLabel}
                </span>
              )}
              <span className="chat-meta-time">{metaTimestamp}</span>
              {options?.isSubagentChild && (
                <span className="chat-meta-time">Read-only subagent</span>
              )}
              {hasSubagentChildren && !options?.isSubagentChild && (
                <span className="chat-meta-time">
                  {childCount} subagent{childCount === 1 ? '' : 's'}
                </span>
              )}
            </div>
            {snippet && (
              <div className="chat-conversation-snippet" title={snippet}>
                <HighlightedText text={snippet} query={searchQuery} />
              </div>
            )}
            {branchSearchMatch && (
              <div
                className="chat-conversation-snippet chat-conversation-branch-snippet chat-branch-search-jump-target"
                title={branchSnippet || branchSearchTooltip || undefined}
                role="button"
                tabIndex={0}
                onClick={handleBranchResultClick}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' || event.key === ' ') {
                    event.preventDefault();
                    handleBranchResultClick(event);
                  }
                }}
              >
                <span className="chat-branch-search-snippet-label">
                  <GitBranch size={11} />
                  Branch match
                </span>
                {branchSnippet ? (
                  <HighlightedText text={branchSnippet} query={searchQuery} />
                ) : (
                  <span>{branchSearchTooltip}</span>
                )}
              </div>
            )}
          </>
        )}
        {editingTitle !== conv.id && !options?.isSubagentChild && (
          <div className="chat-conversation-actions">
            {deleteConfirmId === conv.id ? (
              <>
                <button
                  className="chat-action-btn confirm-delete"
                  onClick={(e) => confirmDeleteConversation(conv.id, e)}
                  title="Confirm delete"
                >
                  <Check size={14} />
                </button>
                <button
                  className="chat-action-btn cancel-delete"
                  onClick={(e) => {
                    e.stopPropagation();
                    setDeleteConfirmId(null);
                  }}
                  title="Cancel"
                >
                  <X size={14} />
                </button>
              </>
            ) : (
              <>
                <button
                  className="chat-action-btn"
                  onClick={(e) => startEditingTitle(conv, e)}
                  title="Rename"
                >
                  <Pencil size={14} />
                </button>
                <button
                  className="chat-action-btn"
                  onClick={(e) => deleteConversation(conv.id, e)}
                  title="Delete"
                >
                  <Trash2 size={14} />
                </button>
              </>
            )}
          </div>
        )}
      </div>
    );
  };

  const renderMessageBubbleSkeletons = () => (
    <div className="chat-message-skeleton-list">
      <div className="chat-message-skeleton-row chat-message-skeleton-row-user">
        <div className="chat-message-skeleton-bubble chat-message-skeleton-bubble-user">
          <div className="chat-skeleton-line chat-message-skeleton-line"></div>
          <div className="chat-skeleton-line chat-message-skeleton-line chat-message-skeleton-line-user-short"></div>
        </div>
      </div>
      <div className="chat-message-skeleton-row chat-message-skeleton-row-assistant">
        <div className="chat-message-skeleton-bubble chat-message-skeleton-bubble-assistant">
          <div className="chat-skeleton-line chat-message-skeleton-line"></div>
          <div className="chat-skeleton-line chat-message-skeleton-line chat-message-skeleton-line-short"></div>
        </div>
      </div>
      <div className="chat-message-skeleton-row chat-message-skeleton-row-assistant">
        <div className="chat-message-skeleton-bubble chat-message-skeleton-bubble-assistant">
          <div className="chat-skeleton-line chat-message-skeleton-line"></div>
          <div className="chat-skeleton-line chat-message-skeleton-line chat-message-skeleton-line-short"></div>
        </div>
      </div>
    </div>
  );

  const renderFullChatSkeleton = () => (
    <>
      {/* Skeleton header */}
      <div
        className={`chat-header ${embedded ? 'chat-header-embedded' : ''} chat-header-skeleton`}
        aria-hidden="true"
      >
        <div className="chat-header-info">
          <div className="chat-skeleton-line chat-header-skeleton-title"></div>
        </div>
        <div className="chat-header-actions">
          <div className="chat-skeleton-line chat-header-skeleton-action"></div>
          <div className="chat-skeleton-line chat-header-skeleton-action"></div>
        </div>
      </div>
      {/* Skeleton messages */}
      <div className="chat-messages chat-messages-skeleton">{renderMessageBubbleSkeletons()}</div>
      {/* Skeleton input area */}
      {!isInputAreaCollapsed && (
        <div
          className={`chat-input-area ${isManualResize ? 'manual-resize' : ''} chat-input-area-skeleton`
            .trim()
            .replace(/\s+/g, ' ')}
          style={
            isMessagesCollapsed
              ? { flex: 1, minHeight: 'auto' }
              : { height: `${inputAreaHeight}px`, minHeight: `${inputAreaHeight}px` }
          }
          aria-hidden="true"
        >
          <div className="chat-input-wrapper"></div>
        </div>
      )}
    </>
  );

  const panelStyle: CSSProperties | undefined = !embedded
    ? ({ ['--chat-sidebar-width' as const]: `${sidebarWidth}px` } as CSSProperties)
    : undefined;
  const sidebarHandleLabel = showSidebar ? 'Resize chat sidebar' : 'Restore chat sidebar';
  const composerHandleCollapsedSide = isInputAreaCollapsed
    ? 'after'
    : isMessagesCollapsed
      ? 'before'
      : undefined;
  const composerHandleLabel = isInputAreaCollapsed
    ? 'Restore chat composer'
    : isMessagesCollapsed
      ? 'Restore chat messages'
      : 'Resize chat messages and composer';
  const composerHandleCollapsibleSide = composerHandleCollapsedSide ?? 'after';

  const renderInChatSearchBar = (variant: 'inline' | 'floating') => {
    const hasQuery = inChatSearchTrimmedQuery.length > 0;
    const branchCount = inChatSearchIncludeBranches ? inChatSearchBranchMatches.length : 0;
    const hasAnyResults = inChatSearchTotal > 0 || branchCount > 0;
    const showCount = hasQuery && (inChatSearchRunning || inChatSearchTotal > 0 || branchCount > 0);
    const branchSuffix = branchCount > 0 ? ` +${branchCount}B` : '';
    const { width: inlineWidthPx, height: inlineHeightPx } = getInChatSearchInlineSize();
    const counterText = inChatSearchRunning
      ? inChatSearchTotal > 0
        ? `${inChatSearchTotal}...`
        : '...'
      : inChatSearchTotal > 0
        ? inChatSearchActiveSource === 'branch' && branchCount > 0
          ? `B${inChatSearchBranchIndex + 1}/${branchCount}`
          : `${inChatSearchActiveIndex + 1}/${inChatSearchTotal}${branchSuffix}`
        : branchCount > 0
          ? `B${inChatSearchBranchIndex + 1}/${branchCount}`
          : '0/0';
    const counterTitle = inChatSearchRunning
      ? 'Searching visible chat text'
      : branchCount > 0
        ? `${inChatSearchTotal} visible match${inChatSearchTotal === 1 ? '' : 'es'}, ${branchCount} branch match${branchCount === 1 ? '' : 'es'}`
        : undefined;
    return (
      <div
        className={`chat-in-chat-search chat-in-chat-search-${variant}`}
        aria-busy={inChatSearchRunning || undefined}
        style={
          {
            ['--chat-in-chat-search-inline-width' as const]: `${inlineWidthPx}px`,
            ['--chat-in-chat-search-inline-height' as const]: `${inlineHeightPx}px`,
          } as CSSProperties
        }
      >
        <div className="chat-in-chat-search-field">
          <textarea
            ref={inChatSearchInputRef}
            className="chat-in-chat-search-input"
            placeholder="Find in chat..."
            rows={1}
            value={inChatSearchQuery}
            onChange={(event) => {
              setInChatSearchQuery(event.target.value);
              setInChatSearchActiveIndex(0);
              setInChatSearchBranchIndex(0);
              setInChatSearchActiveSource('visible');
            }}
            onKeyDown={(event) => {
              if (event.key === 'Enter') {
                event.preventDefault();
                if (event.shiftKey) goToPrevInChatMatch();
                else goToNextInChatMatch();
              } else if (event.key === 'Escape') {
                event.preventDefault();
                if (inChatSearchQuery) {
                  setInChatSearchQuery('');
                  setInChatSearchActiveIndex(0);
                  setInChatSearchBranchIndex(0);
                  setInChatSearchActiveSource('visible');
                } else {
                  closeInChatSearch();
                }
              }
            }}
            aria-label="Find in chat"
          />
          <div className="chat-in-chat-search-controls">
            {showCount && (
              <span className="chat-in-chat-search-count" title={counterTitle} aria-live="polite">
                {counterText}
              </span>
            )}
            {hasAnyResults && (
              <>
                <button
                  type="button"
                  className="chat-in-chat-search-nav"
                  onClick={goToPrevInChatMatch}
                  title="Previous match (Shift+Enter)"
                  aria-label="Previous match"
                >
                  <ChevronUp size={12} />
                </button>
                <button
                  type="button"
                  className="chat-in-chat-search-nav"
                  onClick={goToNextInChatMatch}
                  title="Next match (Enter)"
                  aria-label="Next match"
                >
                  <ChevronDown size={12} />
                </button>
              </>
            )}
            <button
              type="button"
              className={`chat-in-chat-search-toggle${inChatSearchIncludeBranches ? ' active' : ''}`}
              onClick={() => setInChatSearchIncludeBranches((value) => !value)}
              title={
                inChatSearchIncludeBranches
                  ? 'Search includes chat branches'
                  : 'Search chat branches'
              }
              aria-pressed={inChatSearchIncludeBranches}
            >
              <GitBranch size={12} />
            </button>
            <button
              type="button"
              className={`chat-in-chat-search-toggle${inChatSearchMatchCase ? ' active' : ''}`}
              onClick={() => setInChatSearchMatchCase((value) => !value)}
              title="Match case"
              aria-pressed={inChatSearchMatchCase}
            >
              Aa
            </button>
            <button
              type="button"
              className={`chat-in-chat-search-toggle chat-in-chat-search-toggle-word${inChatSearchWholeWord ? ' active' : ''}`}
              onClick={() => setInChatSearchWholeWord((value) => !value)}
              title="Match whole word"
              aria-pressed={inChatSearchWholeWord}
            >
              <span className="chat-in-chat-search-toggle-word-label">ab</span>
            </button>
            <button
              type="button"
              className="chat-in-chat-search-close"
              onClick={closeInChatSearch}
              title="Close (Esc)"
              aria-label="Close find"
            >
              <X size={12} />
            </button>
          </div>
          <ResizeHandle
            direction="horizontal"
            className="resize-handle resize-handle-horizontal chat-in-chat-search-resize-handle chat-in-chat-search-resize-handle-horizontal"
            ariaLabel="Resize find panel width"
            value={inlineWidthPx}
            min={220}
            max={720}
            valueUnit="pixels"
            onResize={(delta) =>
              resizeInChatSearchWidthTo(getInChatSearchInlineSize().width + delta)
            }
            onResizeTo={resizeInChatSearchWidthTo}
          />
          <ResizeHandle
            direction="vertical"
            className="resize-handle resize-handle-vertical chat-in-chat-search-resize-handle chat-in-chat-search-resize-handle-vertical"
            ariaLabel="Resize find panel height"
            value={inlineHeightPx}
            min={30}
            max={260}
            valueUnit="pixels"
            onResize={(delta) =>
              resizeInChatSearchHeightTo(getInChatSearchInlineSize().height + delta)
            }
            onResizeTo={resizeInChatSearchHeightTo}
          />
        </div>
      </div>
    );
  };

  return (
    <div
      id="chat-workbench-panel"
      className={`chat-panel ${embedded ? 'chat-panel-embedded' : ''}${desktop ? ' chat-panel-desktop' : ''}${showWorkspaceConversationSelect ? ' chat-panel-workspace' : ''}${isFullscreen ? ' chat-panel-fullscreen' : ''}`}
      style={panelStyle}
    >
      {!desktopReconnecting && <ModelArtifactModalHost />}
      {/* Conversations Sidebar */}
      {compactDesktop && drawerOpen && (
        <button
          id="chat-mobile-sidebar-scrim"
          type="button"
          aria-label="Close chat sidebar"
          onClick={dismissDrawer}
        />
      )}
      {!embedded && visibleSidebar && (
        <div
          id="chat-workbench-sidebar"
          className="chat-sidebar open"
          ref={drawerRef}
          role={compactDesktop ? 'dialog' : undefined}
          aria-modal={compactDesktop ? 'true' : undefined}
          aria-label={compactDesktop ? 'Chat history' : undefined}
          tabIndex={compactDesktop ? -1 : undefined}
        >
          {!workspaceId && !isStandaloneSidebarLoading && (
            <div className="chat-conversation-search chat-search-with-branches">
              <input
                type="text"
                className="chat-conversation-search-input"
                placeholder="Search chats..."
                value={conversationSearchQuery}
                onChange={(e) => setConversationSearchQuery(e.target.value)}
                aria-label="Search conversations by title or content"
              />
              {conversationSearchQuery && (
                <button
                  type="button"
                  className="chat-conversation-search-clear"
                  onClick={() => setConversationSearchQuery('')}
                  title="Clear search"
                  aria-label="Clear search"
                >
                  <X size={12} />
                </button>
              )}
              <BranchSearchToggle
                enabled={sidebarBranchSearchEnabled}
                onToggle={() => setSidebarBranchSearchEnabled((enabled) => !enabled)}
              />
              {summaryLoading ||
              searchHydrationLoading ||
              (archiveLoading && conversationSearchQuery) ||
              conversations.some((c) => c.active_task_id) ? (
                <span
                  data-chat-sidebar-summary-loading={summaryLoading || undefined}
                  className="chat-conversation-search-spinner"
                  title={
                    searchHydrationLoading
                      ? 'Searching remaining chat history'
                      : summaryLoading
                        ? 'Loading chats'
                        : archiveLoading && conversationSearchQuery
                          ? 'Loading older chats'
                          : 'Processing in background'
                  }
                >
                  <MiniLoadingSpinner variant="icon" size={12} />
                </span>
              ) : null}
              {conversationSearchQuery && (!searchHydrationComplete || searchHydrationError) && (
                <span
                  data-chat-search-hydration-status
                  title={searchHydrationError || 'Searching remaining chat history'}
                >
                  {searchHydrationError ? 'Search incomplete' : 'Searching'}
                </span>
              )}
              {summaryError && (
                <button
                  type="button"
                  data-chat-sidebar-summary-retry
                  className="chat-conversation-search-clear"
                  onClick={
                    personalOnly ? retrySidebarSummaries : standaloneSummaryScopes.retryFailed
                  }
                  title={summaryError}
                >
                  Retry chats
                </button>
              )}
              {initialConversationLoadError && (
                <button
                  type="button"
                  data-chat-initial-load-error
                  className="chat-conversation-search-clear"
                  onClick={() => void loadConversations()}
                  title={initialConversationLoadError}
                >
                  Retry conversation
                </button>
              )}
            </div>
          )}

          <div
            className={`chat-conversation-list ${!isAdmin ? 'chat-conversation-list-non-admin' : ''}`}
            aria-busy={isConversationListLoading}
          >
            {isStandaloneSidebarLoading ? (
              <ChatLoadingState id="chat-workbench-sidebar-loading" kind="sidebar" />
            ) : isConversationListLoading ? (
              <div className="chat-conversation-skeleton-list" aria-hidden="true">
                {Array.from({ length: isAdmin ? 6 : 8 }).map((_, index) => (
                  <div key={index} className="chat-conversation-skeleton">
                    <div className="chat-skeleton-line chat-conversation-skeleton-title"></div>
                    <div className="chat-skeleton-line chat-conversation-skeleton-meta"></div>
                  </div>
                ))}
              </div>
            ) : (
              (() => {
                const trimmedQuery = deferredConversationSearchQuery.trim();
                // While searching, fold archived hits into the visible list so
                // matches across older chats surface inline.
                const baseConversations: Array<Conversation | ConversationSummary> = !workspaceId
                  ? (() => {
                      const hydratedById = new Map(
                        conversations.map((conversation) => [conversation.id, conversation]),
                      );
                      const summaryIds = new Set(
                        conversationSummaries.map((summary) => summary.id),
                      );
                      const rows = conversationSummaries.map(
                        (summary) => hydratedById.get(summary.id) ?? summary,
                      );
                      if (
                        activeConversationMetadata &&
                        !deletedConversationIdsRef.current.has(activeConversationMetadata.id) &&
                        !rows.some((row) => row.id === activeConversationMetadata.id)
                      ) {
                        rows.unshift(activeConversationMetadata as ConversationSummary);
                        summaryIds.add(activeConversationMetadata.id);
                      }
                      for (const conversation of conversations) {
                        if (
                          !summaryIds.has(conversation.id) &&
                          !isConversationOlderThanWindow(conversation, archiveAgeDays)
                        ) {
                          rows.unshift(conversation);
                        }
                      }
                      if (trimmedQuery) {
                        const knownIds = new Set(rows.map((row) => row.id));
                        rows.push(
                          ...archivedConversations.filter(
                            (conversation) => !knownIds.has(conversation.id),
                          ),
                        );
                      }
                      return rows.sort((left, right) => {
                        if (left.updated_at !== right.updated_at) {
                          return left.updated_at > right.updated_at ? -1 : 1;
                        }
                        return left.id > right.id ? -1 : left.id < right.id ? 1 : 0;
                      });
                    })()
                  : conversations;
                const filteredConversations = trimmedQuery
                  ? baseConversations.filter(
                      (c) =>
                        conversationMatchesCachedQuery(c, trimmedQuery) ||
                        Boolean(sidebarBranchSearchMatches[c.id]),
                    )
                  : baseConversations;

                if (filteredConversations.length === 0) {
                  if (trimmedQuery) {
                    return (
                      <div className="chat-empty-state chat-empty-state-search">
                        <p>No chats match "{trimmedQuery}".</p>
                        {!workspaceId && !archiveLoaded && !archiveLoading && (
                          <button
                            className="btn btn-secondary btn-sm"
                            onClick={() => void loadArchivedConversations()}
                          >
                            Search older chats
                          </button>
                        )}
                      </div>
                    );
                  }
                  return (
                    <div className="chat-empty-state">
                      <p>No conversations yet</p>
                      <button className="btn" onClick={createNewConversation}>
                        Start a conversation
                      </button>
                    </div>
                  );
                }

                const renderItem = (conv: Conversation | ConversationSummary) => {
                  const row = renderConversationItem(conv, {
                    searchQuery: trimmedQuery,
                    branchSearchMatch: sidebarBranchSearchMatches[conv.id],
                  });
                  const expanded = expandedSubagentParents[conv.id] && !trimmedQuery;
                  const childIds = conv.subagent_conversation_ids || [];
                  const children = subagentConversationsByParent[conv.id] || [];
                  if (!expanded) return row;
                  return (
                    <div key={`parent-${conv.id}`} className="chat-subagent-parent-group">
                      {row}
                      <div className="chat-subagent-child-list">
                        {renderSubagentChildState(conv.id, childIds, children, 'sidebar')}
                      </div>
                    </div>
                  );
                };

                if (isAdmin) {
                  // Re-group filtered list so admin grouping still works while searching.
                  const groups = new Map<
                    string,
                    {
                      key: string;
                      label: string;
                      conversations: Array<Conversation | ConversationSummary>;
                      isCurrentUserGroup: boolean;
                    }
                  >();
                  for (const conv of filteredConversations) {
                    const key = getOwnerKey(conv);
                    const label = getOwnerLabel(conv);
                    const existing = groups.get(key);
                    if (existing) {
                      existing.conversations.push(conv);
                      existing.isCurrentUserGroup =
                        existing.isCurrentUserGroup || conv.user_id === currentUser.id;
                    } else {
                      groups.set(key, {
                        key,
                        label,
                        conversations: [conv],
                        isCurrentUserGroup: conv.user_id === currentUser.id,
                      });
                    }
                  }
                  const groupList = Array.from(groups.values()).sort((a, b) => {
                    if (a.isCurrentUserGroup !== b.isCurrentUserGroup)
                      return a.isCurrentUserGroup ? -1 : 1;
                    return a.label.localeCompare(b.label);
                  });
                  return groupList.map((group) => {
                    // When searching, expand groups so matches are visible.
                    const isCollapsed = trimmedQuery
                      ? false
                      : (collapsedGroups[group.key] ??
                        (!group.isCurrentUserGroup &&
                          !group.conversations.some(
                            (conversation) => conversation.id === activeConversation?.id,
                          )));
                    return (
                      <div key={group.key} className="chat-conversation-group">
                        <button
                          className="chat-group-header"
                          onClick={() => toggleGroup(group.key)}
                        >
                          <span className="chat-group-name">{group.label}</span>
                          <span className="chat-group-count">{group.conversations.length}</span>
                          <span className="chat-group-toggle">{isCollapsed ? '▶' : '▼'}</span>
                        </button>
                        {!isCollapsed && (
                          <div className="chat-group-list">
                            {group.conversations.map(renderItem)}
                          </div>
                        )}
                      </div>
                    );
                  });
                }
                return filteredConversations.map(renderItem);
              })()
            )}
            {!personalOnly && !embedded && visibleSidebar && !workspaceId ? (
              <ReceivedConversationShares
                currentUserId={currentUser.id}
                searchQuery={deferredConversationSearchQuery}
              />
            ) : null}
          </div>

          {!workspaceId && !isConversationListLoading && !isStandaloneSidebarLoading && (
            <div className="chat-sidebar-footer">
              <button
                type="button"
                className="chat-show-older-btn"
                onClick={() => {
                  archiveRestoreFocusRef.current = compactDesktop
                    ? sidebarToggleRef.current
                    : document.activeElement instanceof HTMLElement
                      ? document.activeElement
                      : null;
                  if (compactDesktop) setDrawerOpen(false);
                  setShowArchiveModal(true);
                  setArchiveSearchQuery('');
                  if (!archiveLoaded && !archiveLoading) void loadArchivedConversations();
                }}
                title={`Show chats older than ${getArchiveAgeLabel(archiveAgeDays)}`}
              >
                <Clock size={13} aria-hidden="true" />
                <span>Show Older</span>
                {archivedConversationDisplayCount !== null &&
                  archivedConversationDisplayCount > 0 && (
                    <span className="chat-show-older-count">
                      {archivedConversationDisplayCount}
                    </span>
                  )}
              </button>
            </div>
          )}
        </div>
      )}

      {!embedded && !compactDesktop && (
        <ResizeHandle
          direction="horizontal"
          className="resize-handle resize-handle-horizontal chat-resize-handle"
          ariaLabel={sidebarHandleLabel}
          value={showSidebar ? sidebarWidth : 0}
          min={180}
          max={480}
          valueUnit="pixels"
          onResize={handleResizeSidebar}
          onResizeTo={handleResizeSidebarTo}
          onResizeEnd={commitResizeSidebar}
          collapsed={!showSidebar ? 'before' : undefined}
          collapsible={{
            side: 'before',
            restoreValue: Math.min(
              480,
              Math.max(180, prevSidebarWidth.current || sidebarWidth || 280),
            ),
          }}
        />
      )}

      {/* Main Chat Area */}
      <div id="chat-main" className="chat-main" ref={chatMainRef}>
        {isConversationListLoading && workspaceId ? (
          renderFullChatSkeleton()
        ) : !workspaceId &&
          (standaloneWindow.initialLoading ||
            standaloneWindow.initialError ||
            (!standaloneSelectedId &&
              (isConversationListLoading || standaloneBootstrapPending) &&
              !initialConversationLoadError)) ? (
          <div id="chat-workbench-main" className="chat-message-region" data-chat-window-main>
            <ChatLoadingState
              id={
                standaloneWindow.initialError
                  ? 'chat-window-main-error'
                  : 'chat-window-main-loading'
              }
              kind="main"
              state={standaloneWindow.initialError ? 'error' : 'loading'}
              label={standaloneWindow.initialError?.message}
              onRetry={
                standaloneWindow.initialError ? () => void standaloneWindow.reload() : undefined
              }
            />
          </div>
        ) : renderedConversation ? (
          <>
            {/* Chat Header */}
            <div
              key={floatingSession.key}
              id="chat-workbench-header"
              className={`chat-header ${embedded ? 'chat-header-embedded' : ''}`}
            >
              <div className="chat-header-info">
                {!embedded && (
                  <button
                    id="chat-mobile-sidebar-toggle"
                    ref={sidebarToggleRef}
                    className="btn btn-secondary btn-sm btn-icon"
                    onClick={() =>
                      compactDesktop
                        ? drawerOpen
                          ? dismissDrawer()
                          : setDrawerOpen(true)
                        : setShowSidebar((prev) => !prev)
                    }
                    aria-expanded={visibleSidebar}
                    aria-controls="chat-workbench-sidebar"
                    title={visibleSidebar ? 'Close chat sidebar' : 'Open chat sidebar'}
                    aria-label={visibleSidebar ? 'Close chat sidebar' : 'Open chat sidebar'}
                    style={{ marginRight: '8px' }}
                  >
                    <ThemeChromeIcon
                      fallback={
                        visibleSidebar ? <ChevronLeft size={14} /> : <ChevronRight size={14} />
                      }
                      codicon={visibleSidebar ? 'layout-sidebar-left-off' : 'layout-sidebar-left'}
                      size={14}
                    />
                  </button>
                )}
                {showWorkspaceConversationSelect ? (
                  <div
                    className="chat-workspace-conversation-picker"
                    ref={workspaceConversationDropdownRef}
                  >
                    <div
                      role="button"
                      tabIndex={0}
                      className="model-selector-trigger chat-workspace-conversation-trigger"
                      onClick={() => setIsWorkspaceConversationMenuOpen((open) => !open)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault();
                          setIsWorkspaceConversationMenuOpen((open) => !open);
                        }
                      }}
                      title="Select a workspace chat"
                      aria-haspopup="listbox"
                      aria-expanded={isWorkspaceConversationMenuOpen}
                    >
                      <MessageSquare
                        size={14}
                        className="chat-workspace-conversation-icon"
                        aria-hidden="true"
                      />
                      <span className="model-selector-text chat-workspace-conversation-trigger-label">
                        {renderedConversation.title || 'Untitled Chat'}
                      </span>
                      {(Boolean(activeTask) || Boolean(renderedConversation.active_task_id)) && (
                        <MiniLoadingSpinner
                          variant="icon"
                          size={14}
                          title="Processing in background"
                          ariaHidden
                        />
                      )}
                      {!(Boolean(activeTask) || Boolean(renderedConversation.active_task_id)) &&
                        (Boolean(interruptedTask) || interruptedConversationIds.size > 0) &&
                        !interruptDismissed && (
                          <button
                            type="button"
                            className="chat-workspace-interrupt-dismiss"
                            title="A conversation was interrupted — click to dismiss"
                            onPointerDown={(e) => {
                              e.stopPropagation();
                            }}
                            onMouseDown={(e) => {
                              e.stopPropagation();
                            }}
                            onClick={(e) => {
                              e.stopPropagation();
                              if (workspaceId) dismissInterruptAlert(currentUser.id, workspaceId);
                              setInterruptDismissed(true);
                            }}
                          >
                            <AlertCircle size={13} className="alert-icon" />
                            <Slash size={13} className="dismiss-icon" aria-hidden />
                          </button>
                        )}
                      <span className="model-selector-arrow chat-workspace-conversation-trigger-arrow">
                        ▾
                      </span>
                    </div>

                    {isWorkspaceConversationMenuOpen && (
                      <div className="model-selector-dropdown chat-workspace-conversation-dropdown">
                        {workspaceConversationOptions.length > 1 && (
                          <div className="model-selector-search chat-search-with-branches">
                            <input
                              ref={workspaceConversationSearchInputRef}
                              type="text"
                              className="model-selector-search-input"
                              placeholder="Search chats..."
                              value={workspaceConversationSearchQuery}
                              onChange={(e) => setWorkspaceConversationSearchQuery(e.target.value)}
                              onKeyDown={(e) => {
                                if (e.key === 'Escape') {
                                  e.preventDefault();
                                  if (workspaceConversationSearchQuery) {
                                    setWorkspaceConversationSearchQuery('');
                                  } else {
                                    setIsWorkspaceConversationMenuOpen(false);
                                  }
                                }
                              }}
                              aria-label="Filter workspace chats"
                            />
                            {workspaceConversationSearchQuery && (
                              <button
                                type="button"
                                className="model-selector-search-clear"
                                onClick={() => {
                                  setWorkspaceConversationSearchQuery('');
                                  workspaceConversationSearchInputRef.current?.focus();
                                }}
                                title="Clear search"
                                aria-label="Clear search"
                              >
                                <X size={12} />
                              </button>
                            )}
                            <BranchSearchToggle
                              enabled={workspaceBranchSearchEnabled}
                              onToggle={() =>
                                setWorkspaceBranchSearchEnabled((enabled) => !enabled)
                              }
                            />
                          </div>
                        )}
                        <div
                          className="model-selector-dropdown-inner"
                          role="listbox"
                          aria-label="Workspace chats"
                        >
                          {(() => {
                            const needle = deferredWorkspaceConversationSearchQuery
                              .trim()
                              .toLowerCase();
                            const hydratedWorkspaceConversationsById = new Map(
                              workspaceArchivedConversationOptions.map((conversation) => [
                                conversation.id,
                                conversation,
                              ]),
                            );
                            const searchableWorkspaceConversationOptions =
                              workspaceConversationOptions.map((conversation) => {
                                const hydrated = hydratedWorkspaceConversationsById.get(
                                  conversation.id,
                                );
                                return hydrated &&
                                  hydrated.messages.length > conversation.messages.length
                                  ? hydrated
                                  : conversation;
                              });
                            const searchBase = needle
                              ? [
                                  ...searchableWorkspaceConversationOptions,
                                  ...workspaceArchivedConversationOptions.filter(
                                    (archived) =>
                                      !workspaceConversationOptions.some(
                                        (c) => c.id === archived.id,
                                      ),
                                  ),
                                ]
                              : workspaceConversationOptions;
                            const filtered = needle
                              ? searchBase.filter(
                                  (c) =>
                                    conversationMatchesCachedQuery(c, needle) ||
                                    Boolean(workspaceBranchSearchMatches[c.id]),
                                )
                              : searchBase;
                            if (filtered.length === 0) {
                              return (
                                <div className="model-selector-empty">
                                  {needle
                                    ? `No chats match "${deferredWorkspaceConversationSearchQuery.trim()}"`
                                    : 'No chats yet'}
                                </div>
                              );
                            }
                            return filtered.map((conversation) => {
                              const branchSearchMatch =
                                deferredWorkspaceConversationSearchQuery.trim()
                                  ? workspaceBranchSearchMatches[conversation.id]
                                  : undefined;
                              const childCount =
                                conversation.subagent_conversation_ids?.length || 0;
                              const expanded =
                                Boolean(expandedSubagentParents[conversation.id]) && !needle;
                              const childIds = conversation.subagent_conversation_ids || [];
                              const children = subagentConversationsByParent[conversation.id] || [];

                              const row = renderWorkspaceConversationRow(conversation, {
                                branchSearchMatch,
                              });

                              if (!childCount || !expanded) {
                                return row;
                              }

                              return (
                                <div
                                  key={`parent-group-${conversation.id}`}
                                  className="chat-workspace-conversation-parent-group"
                                >
                                  {row}
                                  <div className="chat-workspace-conversation-children">
                                    {renderSubagentChildState(
                                      conversation.id,
                                      childIds,
                                      children,
                                      'workspace',
                                    )}
                                  </div>
                                </div>
                              );
                            });
                          })()}
                        </div>
                      </div>
                    )}
                  </div>
                ) : (
                  <div
                    className={`chat-header-title-row${editingHeaderTitle === renderedConversation.id ? ' is-editing' : ''}`}
                  >
                    {editingHeaderTitle === renderedConversation.id ? (
                      <textarea
                        ref={(el) => {
                          if (el) {
                            el.style.height = 'auto';
                            el.style.height = `${el.scrollHeight}px`;
                          }
                        }}
                        value={titleInput}
                        onChange={(e) => {
                          setTitleInput(e.target.value);
                          e.target.style.height = 'auto';
                          e.target.style.height = `${e.target.scrollHeight}px`;
                        }}
                        onBlur={() => saveTitle(renderedConversation.id)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' && !e.shiftKey) {
                            e.preventDefault();
                            void saveTitle(renderedConversation.id);
                          }
                          if (e.key === 'Escape') setEditingHeaderTitle(null);
                        }}
                        autoFocus
                        rows={1}
                        className="chat-title-input chat-header-title-input"
                      />
                    ) : (
                      <>
                        <h2>{renderedConversation.title}</h2>
                        <button
                          className="chat-header-title-edit-btn"
                          onClick={() => {
                            setEditingHeaderTitle(renderedConversation.id);
                            setTitleInput(renderedConversation.title);
                          }}
                          title="Rename"
                          aria-label="Rename conversation"
                        >
                          <Pencil size={14} />
                        </button>
                      </>
                    )}
                  </div>
                )}
              </div>
              <div className="chat-header-actions">
                {inChatSearchOpen && !inChatSearchFloating && renderInChatSearchBar('inline')}
                {contextUsage.contextLimit === null ? (
                  <span
                    className="chat-context-usage-unknown"
                    title="Configure the model context limit before chat"
                  >
                    Context unknown
                  </span>
                ) : (
                  <ContextUsagePie
                    currentTokens={contextUsage.currentTokens}
                    totalTokens={contextUsage.totalTokens}
                    contextLimit={contextUsage.contextLimit}
                    compactThresholdPercent={compactThresholdPercent}
                    loading={isModelsLoading}
                    onCompact={
                      contextUsage.contextUsagePercent >= compactThresholdPercent &&
                      !sendBlocked &&
                      !isStreaming &&
                      !isReplayPending &&
                      !isReadOnly &&
                      !isActiveConversationCompacting
                        ? compactActiveConversation
                        : undefined
                    }
                    isCompacting={isActiveConversationCompacting}
                  />
                )}
                <button
                  className={`btn btn-secondary btn-sm btn-icon chat-in-chat-search-trigger chat-in-chat-search-trigger-mobile${inChatSearchOpen ? ' active' : ''}`}
                  onClick={() => (inChatSearchOpen ? closeInChatSearch() : openInChatSearch())}
                  title="Find in chat"
                  aria-label="Find in chat"
                  aria-pressed={inChatSearchOpen}
                  type="button"
                >
                  <Search size={14} />
                </button>
                {canShareConversation && !embedded && renderedConversation && (
                  <button
                    className="btn btn-secondary btn-sm btn-icon"
                    onClick={onOpenShareModal}
                    title="Share conversation"
                    aria-label="Share conversation"
                    type="button"
                  >
                    <Link size={14} />
                  </button>
                )}
                {!embedded && canManageConversationMembers && (
                  <MemberManagementButton
                    className="btn btn-secondary btn-sm btn-icon"
                    onClick={handleOpenMembersModal}
                    title="Manage conversation members"
                  />
                )}
                {!desktop && canUseConversationTools && (
                  <ToolSelectorDropdown
                    availableTools={effectiveAvailableTools}
                    selectedToolIds={resolvedEffectiveToolIdSet}
                    toolSelectionMode={effectiveToolSelection.mode}
                    onSelectionChange={handleToolSelectionChange}
                    builtInTools={chatMenuBuiltInTools}
                    selectedBuiltInToolIds={selectedConversationBuiltInToolIdSet}
                    onToggleBuiltInTool={handleToggleConversationBuiltInTool}
                    onBulkBuiltInToggle={handleBulkChatMenuBuiltInToggle}
                    selectedToolGroupIds={effectiveToolGroupIdSet}
                    toolGroups={effectiveToolGroups}
                    disabled={false}
                    readOnly={false}
                    saving={savingTools}
                    title="Conversation Tools"
                    showToolCalls={showToolCalls}
                    onToggleToolCalls={setShowToolCalls}
                    getToolMenuItems={getToolMenuItems}
                    getToolGroupMenuItems={getToolGroupMenuItems}
                    getToolStatusBadge={getToolStatusBadge}
                    onRequestEnableWorkspaceTool={
                      useWorkspaceToolSource ? onRequestEnableWorkspaceTool : undefined
                    }
                  />
                )}
                <button
                  className="btn btn-sm btn-secondary chat-new-chat-btn"
                  onClick={startFreshConversation}
                  title={
                    isCreatingFreshConversation
                      ? 'Creating a new conversation...'
                      : 'Start a new conversation'
                  }
                  disabled={isReadOnly || isCreatingFreshConversation}
                >
                  {isCreatingFreshConversation ? (
                    <>
                      <MiniLoadingSpinner
                        variant="icon"
                        size={14}
                        className="chat-new-chat-spinner"
                        ariaHidden
                      />
                      <span className="chat-new-chat-label">Creating...</span>
                    </>
                  ) : (
                    <>
                      <MessageSquarePlus
                        size={14}
                        className="chat-new-chat-icon"
                        aria-hidden="true"
                      />
                      <span className="chat-new-chat-label">New Chat</span>
                    </>
                  )}
                </button>
                {!embedded && (
                  <button
                    className="btn btn-secondary btn-sm btn-icon"
                    onClick={toggleFullscreen}
                    title={isFullscreen ? 'Exit full screen' : 'Full screen'}
                  >
                    <ThemeChromeIcon
                      fallback={isFullscreen ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
                      codicon={isFullscreen ? 'screen-normal' : 'screen-full'}
                      size={14}
                    />
                  </button>
                )}
              </div>
            </div>

            {inChatSearchOpen && inChatSearchFloating && renderInChatSearchBar('floating')}

            {/* Messages */}
            {(!isMessagesCollapsed || needsModel) && (
              <div
                id="chat-workbench-main"
                className="chat-message-region"
                data-message-navigation-gutter={hasMessageNavigationGutter ? 'true' : undefined}
              >
                <div
                  className="chat-messages"
                  tabIndex={0}
                  role="region"
                  aria-label="Conversation messages"
                  ref={chatMessagesRef}
                  onScroll={handleScroll}
                  onWheel={clearPendingUserMessageNavigationTarget}
                  onPointerDown={clearPendingUserMessageNavigationTarget}
                  onTouchStart={clearPendingUserMessageNavigationTarget}
                >
                  {embedded && renderedConversation.parent_conversation_id && (
                    <button
                      type="button"
                      className="btn btn-sm btn-secondary chat-parent-nav-btn"
                      onClick={async () => {
                        const parentId = renderedConversation.parent_conversation_id;
                        if (!parentId) return;
                        const parentConv = conversations.find((c) => c.id === parentId);
                        if (parentConv) {
                          await selectConversation(parentConv);
                        } else {
                          try {
                            const fetched = await api.getConversation(parentId, workspaceId);
                            await selectConversation(fetched);
                          } catch (err) {
                            setError(
                              err instanceof Error
                                ? err.message
                                : 'Failed to load parent conversation',
                            );
                          }
                        }
                      }}
                      title="Return to parent conversation"
                    >
                      <ArrowLeft size={14} aria-hidden="true" />
                      <span>Parent</span>
                    </button>
                  )}
                  {isConversationSwitchLoading || isCreatingFreshConversation ? (
                    renderMessageBubbleSkeletons()
                  ) : !workspaceId && standaloneWindow.initialError ? (
                    <ChatLoadingState
                      id="chat-window-main-error"
                      kind="main"
                      state="error"
                      label={standaloneWindow.initialError.message}
                      onRetry={() => void standaloneWindow.reload()}
                    />
                  ) : !workspaceId && standaloneWindow.initialLoading ? (
                    <ChatLoadingState id="chat-window-main-loading" kind="main" />
                  ) : visibleMessageEntries.length === 0 && !isStreaming ? (
                    !needsModel && (
                      <div className="chat-welcome">
                        <h3>Start a conversation</h3>
                        <p>
                          Ask questions about your indexed code, query databases, or get help with
                          your systems.
                        </p>
                      </div>
                    )
                  ) : (
                    <>
                      {!workspaceId && standaloneWindow.olderCursor && (
                        <button
                          id="chat-window-load-earlier"
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={loadOlderWithAnchor}
                          disabled={standaloneWindow.olderLoading}
                        >
                          Load earlier messages
                        </button>
                      )}
                      {!workspaceId && standaloneWindow.olderError && (
                        <ChatLoadingState
                          id="chat-window-history-error"
                          kind="history"
                          state="error"
                          label={standaloneWindow.olderError.message}
                          onRetry={loadOlderWithAnchor}
                        />
                      )}
                      {visibleMessageEntries.map((entry) => {
                        if (entry.state === 'deferred') {
                          const hydrationKey =
                            standaloneSelectedId && standaloneWindow.revision
                              ? `${standaloneSelectedId}:${standaloneWindow.revision}`
                              : null;
                          const hasBeenAttempted = hydrationKey
                            ? (autoHydratedDeferredEntriesRef.current
                                .get(hydrationKey)
                                ?.has(entry.index) ?? false)
                            : false;
                          const isHydrating =
                            !hasBeenAttempted || autoHydratingDeferredIndex === entry.index;
                          return (
                            <div
                              key={entry.key}
                              className={`chat-branch-wrapper chat-branch-wrapper-${entry.preview.role} chat-message-deferred`}
                              data-chat-message-key={entry.key}
                              data-chat-message-index={entry.index}
                              aria-busy={isHydrating}
                            >
                              <div className={`chat-message chat-message-${entry.preview.role}`}>
                                <div className="chat-message-content">
                                  {entry.preview.role === 'user' ? (
                                    <div className="chat-message-text chat-message-user-text">
                                      <LinkifiedText text={entry.preview.content} />
                                    </div>
                                  ) : (
                                    <div className="chat-message-text markdown-content">
                                      {entry.preview.events?.find(
                                        (event) => event.type === 'content_protection_denial',
                                      ) ? (
                                        (() => {
                                          const denial = entry.preview.events?.find(
                                            (event) => event.type === 'content_protection_denial',
                                          );
                                          return denial?.type === 'content_protection_denial' ? (
                                            <DenialNotice
                                              reason={denial.public_reason}
                                              timestamp={
                                                denial.timestamp || entry.preview.timestamp
                                              }
                                              requestId={denial.request_id}
                                              messageId={entry.preview.message_id ?? undefined}
                                              onVisible={handleDenialNoticeVisible}
                                            />
                                          ) : null;
                                        })()
                                      ) : (
                                        <MemoizedMarkdown content={entry.preview.content} />
                                      )}
                                    </div>
                                  )}
                                </div>
                              </div>
                              {isHydrating ? (
                                <span className="chat-message-deferred-status">
                                  Loading details
                                </span>
                              ) : (
                                <button
                                  type="button"
                                  className="btn btn-secondary btn-sm"
                                  onClick={() => hydrateDeferredEntry(entry.index)}
                                  disabled={autoHydratingDeferredIndex !== null}
                                >
                                  Retry details
                                </button>
                              )}
                            </div>
                          );
                        }
                        const msg = entry.message;
                        const idx = entry.index;
                        if (msg.role === 'compaction') {
                          const summary = extractCompactionSummary(msg.content);
                          const marker: CompactionReviewMarker = {
                            messageIndex: idx,
                            messageId: msg.message_id,
                            summary,
                            timestamp: msg.timestamp,
                          };
                          const isRetryingThisCompaction = Boolean(
                            retryingCompactionMarker &&
                            retryingCompactionMarker.conversationId === renderedConversation.id &&
                            retryingCompactionMarker.messageIndex === idx &&
                            (!retryingCompactionMarker.messageId ||
                              retryingCompactionMarker.messageId === msg.message_id) &&
                            isActiveConversationCompacting,
                          );
                          return (
                            <div
                              key={entry.key}
                              data-chat-message-key={entry.key}
                              data-chat-message-index={idx}
                              className="chat-compaction-divider"
                              title={summary || undefined}
                            >
                              {isRetryingThisCompaction ? (
                                <span className="chat-compaction-divider-label">
                                  Chat compacting
                                </span>
                              ) : (
                                <button
                                  type="button"
                                  className="chat-compaction-divider-label chat-compaction-divider-button"
                                  onClick={() => openCompactionReview(marker)}
                                  aria-label="Review chat compaction"
                                >
                                  Chat compacted
                                </button>
                              )}
                            </div>
                          );
                        }
                        const branchGroups = branchGroupsByIndex.get(idx) ?? [];
                        const hasBranches = branchGroups.length > 0;
                        const navigatorEntryKey =
                          msg.role === 'user' ? getChatMessageNavigatorEntryKey(msg, idx) : null;
                        return (
                          <div
                            key={entry.key}
                            className={`chat-branch-wrapper chat-branch-wrapper-${msg.role}${hasBranches ? ' chat-branch-wrapper-has-branches' : ''}`}
                            data-chat-message-key={entry.key}
                            data-chat-message-index={idx}
                            ref={
                              navigatorEntryKey
                                ? getUserMessageWrapperRef(navigatorEntryKey)
                                : undefined
                            }
                          >
                            <ModelArtifactActionsHost.Provider
                              key={floatingSession.key}
                              value={msg.role === 'assistant'}
                            >
                              <div className={`chat-message chat-message-${msg.role}`}>
                                <div
                                  className="chat-message-content"
                                  key={editingMessageIdx === idx ? 'editing' : 'viewing'}
                                >
                                  {editingMessageIdx === idx ? (
                                    <>
                                      <RichChatInput
                                        ref={editRichInputRef}
                                        segments={editMessageSegments}
                                        onChange={handleEditSegmentsChange}
                                        onSubmit={submitEditMessage}
                                        onCancel={cancelEditMessage}
                                        onFocus={() => {
                                          activeComposerRef.current = 'edit';
                                        }}
                                        onRemoveReference={handleRemoveEditReference}
                                        onOpenReference={onOpenContextReference}
                                        className="chat-message-text chat-message-user-text chat-edit-input"
                                        ariaLabel="Edit message"
                                        sendMode={sendMode}
                                      />
                                      <div className="chat-message-footer">
                                        <span className="chat-message-time">
                                          {formatChatTimestamp(msg.timestamp)}
                                        </span>
                                      </div>
                                    </>
                                  ) : (
                                    <>
                                      {/* Render chronological events if available */}
                                      {msg.role === 'assistant' &&
                                      msg.events &&
                                      msg.events.length > 0 ? (
                                        <>
                                          {(() => {
                                            // Render events chronologically, merging only ADJACENT reasoning events
                                            const result: React.ReactNode[] = [];
                                            let pendingReasoning = '';
                                            let pendingReasoningParts: ReasoningPart[] = [];
                                            let pendingReasoningDurationSeconds: number | undefined;
                                            let reasoningBlockCount = 0;

                                            const flushReasoning = () => {
                                              if (!pendingReasoning) return;
                                              reasoningBlockCount++;
                                              result.push(
                                                <ReasoningDisplay
                                                  key={`reasoning-${reasoningBlockCount}`}
                                                  content={pendingReasoning}
                                                  isComplete={true}
                                                  parts={
                                                    pendingReasoningParts.length > 0
                                                      ? pendingReasoningParts
                                                      : undefined
                                                  }
                                                  durationSeconds={pendingReasoningDurationSeconds}
                                                  showToolCalls={showToolCalls}
                                                  workspaceId={workspaceId}
                                                  conversationId={renderedConversation.id}
                                                  onOpenWorkspaceFile={onOpenWorkspaceFile}
                                                  inChatSearchQuery={
                                                    inChatSearchOpen ? inChatSearchTrimmedQuery : ''
                                                  }
                                                  inChatSearchOptions={activeInChatSearchOptions}
                                                />,
                                              );
                                              pendingReasoning = '';
                                              pendingReasoningParts = [];
                                              pendingReasoningDurationSeconds = undefined;
                                            };

                                            for (
                                              let evIdx = 0;
                                              evIdx < msg.events.length;
                                              evIdx++
                                            ) {
                                              const ev = msg.events[evIdx];
                                              if (
                                                personalOnly &&
                                                ev.type === 'tool' &&
                                                typeof ev.tool === 'string' &&
                                                ev.tool.startsWith('desktop_cad_') &&
                                                isDesktop()
                                              ) {
                                                flushReasoning();
                                                result.push(
                                                  <Suspense key={`cad-${evIdx}`} fallback={null}>
                                                    <DesktopChatArtifact
                                                      event={ev}
                                                      timestamp={msg.timestamp}
                                                    />
                                                  </Suspense>,
                                                );
                                              }
                                              const channel = getChatEventChannel(ev);
                                              const reasoningContent = getReasoningEventContent(ev);
                                              if (channel === 'analysis' && reasoningContent) {
                                                // Accumulate adjacent reasoning
                                                pendingReasoning +=
                                                  (pendingReasoning ? '\n\n' : '') +
                                                  reasoningContent;
                                                const durationSeconds =
                                                  getReasoningEventDurationSeconds(ev);
                                                if (typeof durationSeconds === 'number') {
                                                  pendingReasoningDurationSeconds = durationSeconds;
                                                }
                                                const lastPart =
                                                  pendingReasoningParts[
                                                    pendingReasoningParts.length - 1
                                                  ];
                                                if (lastPart && lastPart.type === 'text') {
                                                  lastPart.text =
                                                    (lastPart.text || '') +
                                                    (lastPart.text ? '\n\n' : '') +
                                                    reasoningContent;
                                                } else {
                                                  pendingReasoningParts.push({
                                                    type: 'text',
                                                    text: reasoningContent,
                                                  });
                                                }
                                              } else if (
                                                channel === 'commentary' &&
                                                ev.type === 'tool' &&
                                                pendingReasoning &&
                                                ev.tool !== SUBAGENT_HANDOFF_TOOL_ID &&
                                                ev.tool !== WORKSPACE_SUBAGENTS_TOOL_ID &&
                                                !isVisualizationToolName(ev.tool) &&
                                                !isModelArtifactToolCall({
                                                  tool: ev.tool,
                                                  output: ev.output,
                                                  connection: ev.connection,
                                                  status: 'complete',
                                                })
                                              ) {
                                                pendingReasoningParts.push({
                                                  type: 'tool',
                                                  toolCall: {
                                                    tool: ev.tool,
                                                    input: ev.input,
                                                    output: ev.output,
                                                    presentation: ev.presentation,
                                                    connection: ev.connection,
                                                    mcp: ev.mcp,
                                                    status: 'complete' as const,
                                                  },
                                                });
                                              } else {
                                                // Final content and visualization artifacts break reasoning adjacency.
                                                flushReasoning();
                                                // The subagent handoff is rendered inside the
                                                // spawn_subagents subagent card (subagent-handoff-output
                                                // container); never duplicate it as a standalone card in
                                                // the parent's own message.
                                                if (
                                                  ev.type === 'tool' &&
                                                  ev.tool === SUBAGENT_HANDOFF_TOOL_ID
                                                ) {
                                                  continue;
                                                }
                                                if (
                                                  channel === 'commentary' &&
                                                  ev.type === 'tool' &&
                                                  showToolCalls
                                                ) {
                                                  const toolCall = {
                                                    tool: ev.tool,
                                                    input: ev.input,
                                                    output: ev.output,
                                                    presentation: ev.presentation,
                                                    connection: ev.connection,
                                                    mcp: ev.mcp,
                                                    status: 'complete' as const,
                                                  };
                                                  if (ev.tool === WORKSPACE_SUBAGENTS_TOOL_ID) {
                                                    result.push(
                                                      <ToolCallDisplay
                                                        key={`event-${evIdx}`}
                                                        toolCall={toolCall}
                                                        defaultExpanded={false}
                                                        conversationId={renderedConversation.id}
                                                        workspaceId={workspaceId}
                                                        siblingEvents={msg.events}
                                                        messageId={msg.message_id}
                                                        messageIndex={idx}
                                                        eventIndex={evIdx}
                                                        onLiveVisualizationRefreshSuccess={
                                                          handleLiveVisualizationRefreshSuccess
                                                        }
                                                        onVisualizationDisplayError={
                                                          toastActions.error
                                                        }
                                                        onOpenWorkspaceFile={onOpenWorkspaceFile}
                                                        onOpenSubagentConversation={
                                                          openSubagentConversation
                                                        }
                                                        inChatSearchQuery={
                                                          inChatSearchOpen
                                                            ? inChatSearchTrimmedQuery
                                                            : ''
                                                        }
                                                        inChatSearchOptions={
                                                          activeInChatSearchOptions
                                                        }
                                                      />,
                                                    );
                                                    continue;
                                                  }
                                                  result.push(
                                                    <div
                                                      key={`event-${evIdx}`}
                                                      className="chat-tool-calls"
                                                    >
                                                      <ToolCallDisplay
                                                        toolCall={toolCall}
                                                        defaultExpanded={false}
                                                        conversationId={renderedConversation.id}
                                                        workspaceId={workspaceId}
                                                        siblingEvents={msg.events}
                                                        messageId={msg.message_id}
                                                        messageIndex={idx}
                                                        eventIndex={evIdx}
                                                        onLiveVisualizationRefreshSuccess={
                                                          handleLiveVisualizationRefreshSuccess
                                                        }
                                                        onVisualizationDisplayError={
                                                          toastActions.error
                                                        }
                                                        onOpenWorkspaceFile={onOpenWorkspaceFile}
                                                        inChatSearchQuery={
                                                          inChatSearchOpen
                                                            ? inChatSearchTrimmedQuery
                                                            : ''
                                                        }
                                                        inChatSearchOptions={
                                                          activeInChatSearchOptions
                                                        }
                                                      />
                                                    </div>,
                                                  );
                                                } else if (
                                                  channel === 'final' &&
                                                  ev.type === 'content'
                                                ) {
                                                  result.push(
                                                    <div
                                                      key={`event-${evIdx}`}
                                                      className="chat-message-text markdown-content"
                                                    >
                                                      <MemoizedMarkdown
                                                        content={ev.content}
                                                        conversationId={renderedConversation.id}
                                                        workspaceId={workspaceId}
                                                        enableTableExports
                                                      />
                                                    </div>,
                                                  );
                                                } else if (
                                                  ev.type === 'content_protection_denial'
                                                ) {
                                                  const denialAlreadyRendered =
                                                    msg.events
                                                      .slice(0, evIdx)
                                                      .some(
                                                        (priorEvent) =>
                                                          priorEvent.type ===
                                                            'content_protection_denial' &&
                                                          priorEvent.request_id === ev.request_id,
                                                      ) ||
                                                    visibleMessageEntries.some(
                                                      (priorEntry) =>
                                                        priorEntry.state === 'ready' &&
                                                        priorEntry.index < idx &&
                                                        priorEntry.message.events?.some(
                                                          (priorEvent) =>
                                                            priorEvent.type ===
                                                              'content_protection_denial' &&
                                                            priorEvent.request_id === ev.request_id,
                                                        ),
                                                    );
                                                  if (!denialAlreadyRendered) {
                                                    result.push(
                                                      <DenialNotice
                                                        key={`denial:${ev.request_id}`}
                                                        reason={ev.public_reason}
                                                        timestamp={ev.timestamp || msg.timestamp}
                                                        requestId={ev.request_id}
                                                        messageId={msg.message_id}
                                                        onVisible={handleDenialNoticeVisible}
                                                      />,
                                                    );
                                                  }
                                                } else if (ev.type === 'error') {
                                                  result.push(
                                                    <div
                                                      key={`event-${evIdx}`}
                                                      className="chat-message-generation-error"
                                                      role="status"
                                                    >
                                                      <AlertCircle size={14} aria-hidden="true" />
                                                      <span>
                                                        Generation failed:{' '}
                                                        {formatPublicErrorDetail(ev, ev.content)}
                                                      </span>
                                                    </div>,
                                                  );
                                                }
                                              }
                                            }
                                            // Flush any trailing reasoning
                                            flushReasoning();

                                            return result;
                                          })()}
                                        </>
                                      ) : (
                                        <>
                                          {msg.role === 'user' ? (
                                            <>
                                              {(() => {
                                                const { text, attachments } = parseMessageContent(
                                                  msg.content,
                                                );
                                                return (
                                                  <>
                                                    {attachments.length > 0 && (
                                                      <MessageAttachments
                                                        attachments={attachments}
                                                        onImageClick={setModalImageUrl}
                                                      />
                                                    )}
                                                    {text && (
                                                      <div className="chat-message-text chat-message-user-text">
                                                        <LinkifiedText text={text} />
                                                      </div>
                                                    )}
                                                  </>
                                                );
                                              })()}
                                            </>
                                          ) : (
                                            <div className="chat-message-text markdown-content">
                                              <MemoizedMarkdown
                                                content={parseMessageContent(msg.content).text}
                                                conversationId={renderedConversation.id}
                                                workspaceId={workspaceId}
                                                enableTableExports
                                              />
                                            </div>
                                          )}
                                        </>
                                      )}
                                      {!isDenialOnlyMessage(msg) && (
                                        <div className="chat-message-footer">
                                          <span className="chat-message-time">
                                            {formatChatTimestamp(msg.timestamp)}
                                          </span>
                                        </div>
                                      )}
                                    </>
                                  )}
                                </div>
                              </div>
                            </ModelArtifactActionsHost.Provider>
                            {/* Action bar — flat on pane background, outside the bubble */}
                            {(() => {
                              const isEditing = editingMessageIdx === idx;
                              const activeBranchId = renderedConversation.active_branch_id;
                              const branchNav = hasBranches
                                ? renderBranchNavStack(branchGroups, renderedConversation)
                                : null;

                              const isCopied = copiedMessageIdx === idx;
                              // Only show the restore banner on the branch-point message for the active branch
                              const showBanner =
                                inputBanner &&
                                activeBranchId &&
                                branchGroups.some((group) =>
                                  group.branches.some((b) => b.id === activeBranchId),
                                );

                              if (msg.role === 'user') {
                                return (
                                  <>
                                    {isEditing && editMessageAttachments.length > 0 && (
                                      <div className="chat-edit-preview-list">
                                        {editMessageAttachments.map((att) => (
                                          <div key={att.id} className="attachment-item">
                                            {att.type === 'image' && att.preview ? (
                                              <div className="attachment-image-preview">
                                                <img src={att.preview} alt={att.name} />
                                              </div>
                                            ) : (
                                              <div className="attachment-file-preview">
                                                {att.filePath ? (
                                                  <Link size={20} />
                                                ) : (
                                                  <FileText size={20} />
                                                )}
                                              </div>
                                            )}
                                            <div className="attachment-info">
                                              <span className="attachment-name" title={att.name}>
                                                {att.name}
                                              </span>
                                              <span className="attachment-size">
                                                {formatAttachmentSize(att.size)}
                                              </span>
                                            </div>
                                            <button
                                              type="button"
                                              className="attachment-remove"
                                              onClick={() =>
                                                setEditMessageAttachments(
                                                  editMessageAttachments.filter(
                                                    (a) => a.id !== att.id,
                                                  ),
                                                )
                                              }
                                            >
                                              <X size={16} />
                                            </button>
                                          </div>
                                        ))}
                                      </div>
                                    )}
                                    <div
                                      className={`chat-message-actions chat-message-actions-right${isEditing ? ' visible' : ''}`}
                                    >
                                      {isEditing ? (
                                        <>
                                          <span className="chat-message-actions-spacer" />
                                          <button
                                            className="chat-action-text-btn primary"
                                            onClick={submitEditMessage}
                                            disabled={
                                              sendBlocked || isSubmittingEdit || isReplayPending
                                            }
                                            aria-describedby={sendDescription}
                                          >
                                            Send
                                          </button>
                                          <button
                                            className="chat-action-text-btn"
                                            onClick={cancelEditMessage}
                                          >
                                            Cancel
                                          </button>
                                          <div className="chat-edit-attachments-wrapper">
                                            <FileAttachment
                                              attachments={editMessageAttachments}
                                              onAttachmentsChange={setEditMessageAttachments}
                                              conversationId={renderedConversation.id}
                                              workspaceId={workspaceId}
                                            />
                                          </div>
                                        </>
                                      ) : (
                                        <span className="chat-message-hover-actions">
                                          <button
                                            className="chat-action-icon-btn"
                                            onClick={() => copyMessageText(idx, msg.content)}
                                            title={isCopied ? 'Copied!' : 'Copy message'}
                                          >
                                            {isCopied ? <Check size={12} /> : <Copy size={12} />}
                                          </button>
                                          {!isStreaming && !isReadOnly && (
                                            <button
                                              className="chat-action-icon-btn"
                                              onClick={() => {
                                                const parsed = parseMessageContent(msg.content);
                                                startEditMessage(
                                                  idx,
                                                  parsed.text,
                                                  parsed.attachments,
                                                );
                                              }}
                                              title="Edit and resend"
                                              disabled={
                                                sendBlocked || isReplayPending || branchSwitching
                                              }
                                              aria-describedby={sendDescription}
                                            >
                                              <Pencil size={12} />
                                            </button>
                                          )}
                                          {!isStreaming && !isReadOnly && (
                                            <button
                                              className="chat-action-icon-btn"
                                              onClick={() => replayFromMessage(idx)}
                                              title={
                                                replayingMessageIdx === idx
                                                  ? 'Replaying…'
                                                  : 'Replay from this message'
                                              }
                                              aria-label={
                                                replayingMessageIdx === idx
                                                  ? 'Replaying message'
                                                  : 'Replay from this message'
                                              }
                                              aria-busy={replayingMessageIdx === idx}
                                              disabled={
                                                sendBlocked || isReplayPending || branchSwitching
                                              }
                                              aria-describedby={sendDescription}
                                            >
                                              {replayingMessageIdx === idx ? (
                                                <MiniLoadingSpinner variant="icon" size={12} />
                                              ) : (
                                                <RefreshCw size={12} />
                                              )}
                                            </button>
                                          )}
                                          {!isStreaming && !isReadOnly && (
                                            <button
                                              className="chat-action-icon-btn"
                                              onClick={() =>
                                                setPendingDeleteIdx(
                                                  pendingDeleteIdx === idx ? null : idx,
                                                )
                                              }
                                              title={
                                                msg.snapshot_restore
                                                  ? 'Delete message and restore workspace snapshot'
                                                  : 'Delete message'
                                              }
                                              disabled={isReplayPending || branchSwitching}
                                            >
                                              <Trash2 size={12} />
                                            </button>
                                          )}
                                          {canShareConversation &&
                                            !embedded &&
                                            onShareConversationAtMessage && (
                                              <button
                                                className="chat-action-icon-btn"
                                                onClick={() => onShareConversationAtMessage(idx)}
                                                title="Share chat from this message"
                                                aria-label="Share chat from this message"
                                              >
                                                <Share2 size={12} />
                                              </button>
                                            )}
                                        </span>
                                      )}
                                      {branchNav}
                                    </div>
                                    {pendingDeleteIdx === idx && (
                                      <div className="chat-message-banner-row chat-message-banner-row-right">
                                        <div className="chat-branch-restore-banner">
                                          <span>
                                            {msg.snapshot_restore
                                              ? 'Delete message and restore workspace snapshot?'
                                              : 'Delete this message and all messages after it?'}
                                          </span>
                                          <button
                                            className="chat-branch-restore-btn confirm"
                                            onClick={() => {
                                              setPendingDeleteIdx(null);
                                              deleteFromMessage(idx);
                                            }}
                                          >
                                            Confirm
                                          </button>
                                          <button
                                            className="chat-branch-restore-btn dismiss"
                                            onClick={() => setPendingDeleteIdx(null)}
                                          >
                                            Cancel
                                          </button>
                                        </div>
                                      </div>
                                    )}
                                    {showBanner && (
                                      <div className="chat-message-banner-row chat-message-banner-row-right">
                                        {inputBanner}
                                      </div>
                                    )}
                                  </>
                                );
                              } else {
                                return (
                                  <>
                                    <div className="chat-message-actions chat-message-actions-left">
                                      <ModelArtifactActions
                                        key={floatingSession.key}
                                        artifacts={
                                          showToolCalls ? messageModelArtifacts(msg.events) : []
                                        }
                                        menuId={`model-artifact-menu-${entry.key}`}
                                      />
                                      {branchNav}
                                      {branchNav && (
                                        <span className="chat-message-actions-spacer" />
                                      )}
                                      <span className="chat-message-hover-actions">
                                        <button
                                          className="chat-action-icon-btn"
                                          onClick={() => copyMessageText(idx, msg.content)}
                                          title={isCopied ? 'Copied!' : 'Copy message'}
                                        >
                                          {isCopied ? <Check size={12} /> : <Copy size={12} />}
                                        </button>
                                        {!isDenialOnlyMessage(msg) &&
                                          !isStreaming &&
                                          !isReadOnly && (
                                            <button
                                              className="chat-action-icon-btn"
                                              onClick={() => replayFromMessage(idx)}
                                              title={
                                                replayingMessageIdx === idx
                                                  ? 'Replaying…'
                                                  : 'Replay from this message'
                                              }
                                              aria-label={
                                                replayingMessageIdx === idx
                                                  ? 'Replaying message'
                                                  : 'Replay from this message'
                                              }
                                              aria-busy={replayingMessageIdx === idx}
                                              disabled={
                                                sendBlocked || isReplayPending || branchSwitching
                                              }
                                              aria-describedby={sendDescription}
                                            >
                                              {replayingMessageIdx === idx ? (
                                                <MiniLoadingSpinner variant="icon" size={12} />
                                              ) : (
                                                <RefreshCw size={12} />
                                              )}
                                            </button>
                                          )}
                                        {!isStreaming && !isReadOnly && (
                                          <button
                                            className="chat-action-icon-btn"
                                            onClick={() =>
                                              setPendingDeleteIdx(
                                                pendingDeleteIdx === idx ? null : idx,
                                              )
                                            }
                                            title={
                                              msg.snapshot_restore
                                                ? 'Delete reply and restore workspace snapshot'
                                                : 'Delete reply'
                                            }
                                            disabled={isReplayPending || branchSwitching}
                                          >
                                            <Trash2 size={12} />
                                          </button>
                                        )}
                                        {showPromptDebugButton && (
                                          <button
                                            className="chat-action-icon-btn"
                                            onClick={() => openPromptDebugForAssistantMessage(idx)}
                                            title="Open prompt debug for this assistant reply"
                                          >
                                            <Bug size={12} />
                                          </button>
                                        )}
                                        {canShareConversation &&
                                          !embedded &&
                                          onShareConversationAtMessage && (
                                            <button
                                              className="chat-action-icon-btn"
                                              onClick={() => onShareConversationAtMessage(idx)}
                                              title="Share chat from this message"
                                              aria-label="Share chat from this message"
                                            >
                                              <Share2 size={12} />
                                            </button>
                                          )}
                                      </span>
                                    </div>
                                    {pendingDeleteIdx === idx && (
                                      <div className="chat-message-banner-row chat-message-banner-row-left">
                                        <div className="chat-branch-restore-banner">
                                          <span>
                                            {msg.snapshot_restore
                                              ? 'Delete reply and restore workspace snapshot?'
                                              : 'Delete this reply and all messages after it?'}
                                          </span>
                                          <button
                                            className="chat-branch-restore-btn confirm"
                                            onClick={() => {
                                              setPendingDeleteIdx(null);
                                              deleteFromMessage(idx);
                                            }}
                                          >
                                            Confirm
                                          </button>
                                          <button
                                            className="chat-branch-restore-btn dismiss"
                                            onClick={() => setPendingDeleteIdx(null)}
                                          >
                                            Cancel
                                          </button>
                                        </div>
                                      </div>
                                    )}
                                    {showBanner && (
                                      <div className="chat-message-banner-row chat-message-banner-row-left">
                                        {inputBanner}
                                      </div>
                                    )}
                                  </>
                                );
                              }
                            })()}
                          </div>
                        );
                      })}

                      {!workspaceId && standaloneWindow.olderLoading && (
                        <ChatLoadingState id="chat-window-history-loading" kind="history" />
                      )}

                      {queuedCompactionMessage?.conversationId === renderedConversation.id && (
                        <>
                          <div className="chat-compaction-divider chat-compaction-divider-pending">
                            {queuedCompactionMessage.compactionStatus === 'compacted' ? (
                              <button
                                type="button"
                                className="chat-compaction-divider-label chat-compaction-divider-button"
                                onClick={() => openCompactionReview(latestCompactionReviewMarker)}
                                disabled={!latestCompactionReviewMarker}
                                aria-label="Review chat compaction"
                              >
                                Chat compacted
                              </button>
                            ) : (
                              <span className="chat-compaction-divider-label">Chat compacting</span>
                            )}
                          </div>
                          {(queuedCompactionMessage.displayContent ||
                            queuedCompactionMessage.attachments.length > 0) && (
                            <div className="chat-branch-wrapper chat-branch-wrapper-user chat-branch-wrapper-queued">
                              <div className="chat-message chat-message-user chat-message-queued">
                                <div className="chat-message-content">
                                  {(() => {
                                    const { text, attachments: queuedAttachments } =
                                      parseMessageContent(queuedCompactionMessage.displayContent);
                                    return (
                                      <>
                                        {queuedAttachments.length > 0 && (
                                          <MessageAttachments
                                            attachments={queuedAttachments}
                                            onImageClick={setModalImageUrl}
                                          />
                                        )}
                                        {text && (
                                          <div className="chat-message-text chat-message-user-text">
                                            <LinkifiedText text={text} />
                                          </div>
                                        )}
                                      </>
                                    );
                                  })()}
                                  <div className="chat-message-footer">
                                    <span className="chat-message-time">
                                      {formatChatTimestamp(queuedCompactionMessage.timestamp)}
                                    </span>
                                  </div>
                                </div>
                              </div>
                            </div>
                          )}
                        </>
                      )}

                      {/* Streaming assistant message - uses consolidated segments for performance */}
                      {isStreamingForActiveConversation && consolidatedSegments.length > 0 && (
                        <div
                          key={floatingSession.key}
                          className="chat-branch-wrapper chat-branch-wrapper-assistant chat-branch-wrapper-streaming"
                        >
                          <div className="chat-message chat-message-assistant chat-message-streaming-active">
                            <div className="chat-message-content">
                              {consolidatedSegments.map((segment, idx) => {
                                if (
                                  idx === activeSubagentAnchorIndex &&
                                  segment.type === 'tool' &&
                                  segment.toolCall?.tool === WORKSPACE_SUBAGENTS_TOOL_ID
                                ) {
                                  return (
                                    <div
                                      key={`segment-${idx}-subagents`}
                                      className="chat-subagent-active-runs"
                                      aria-label="Subagents"
                                    >
                                      {activeSubagentRuns.map((run) => (
                                        <SubAgentStreamCard
                                          key={run.taskId}
                                          run={run}
                                          workspaceId={workspaceId}
                                          showToolCalls={showToolCalls}
                                          onOpenWorkspaceFile={onOpenWorkspaceFile}
                                          onOpenSubagentConversation={openSubagentConversation}
                                        />
                                      ))}
                                    </div>
                                  );
                                }

                                return (
                                  <StreamingSegmentDisplay
                                    key={`segment-${idx}-${segment.type}`}
                                    segment={segment}
                                    showToolCalls={showToolCalls}
                                    workspaceId={workspaceId}
                                    conversationId={renderedConversation.id}
                                    onOpenWorkspaceFile={onOpenWorkspaceFile}
                                    onOpenSubagentConversation={openSubagentConversation}
                                    inChatSearchQuery={
                                      inChatSearchOpen ? inChatSearchTrimmedQuery : ''
                                    }
                                    inChatSearchOptions={activeInChatSearchOptions}
                                  />
                                );
                              })}
                              <div className="chat-message-streaming">
                                {(() => {
                                  const runningTool = consolidatedSegments.find(
                                    (seg) =>
                                      seg.type === 'tool' && seg.toolCall?.status === 'running',
                                  );
                                  if (runningTool && runningTool.type === 'tool') {
                                    const lines = runningTool.toolCall?.generating_lines;
                                    return lines
                                      ? `Running tool... (${lines} lines)`
                                      : 'Running tool...';
                                  }
                                  // Check for a tool that's being generated (has generating_lines but
                                  // not yet running/has output)
                                  const generatingTool = consolidatedSegments.find(
                                    (seg) =>
                                      seg.type === 'tool' &&
                                      seg.toolCall?.status !== 'running' &&
                                      seg.toolCall?.generating_lines,
                                  );
                                  if (generatingTool && generatingTool.type === 'tool') {
                                    return `Generating... (${generatingTool.toolCall?.generating_lines} lines)`;
                                  }
                                  if (
                                    consolidatedSegments.some(
                                      (seg) => seg.type === 'reasoning' && !seg.isComplete,
                                    )
                                  ) {
                                    return 'Reasoning...';
                                  }
                                  return 'Generating...';
                                })()}
                              </div>
                            </div>
                          </div>
                        </div>
                      )}

                      {/* Loading indicator - only when nothing is streaming yet */}
                      {isStreamingForActiveConversation && consolidatedSegments.length === 0 && (
                        <div className="chat-branch-wrapper chat-branch-wrapper-assistant chat-branch-wrapper-streaming">
                          <div className="chat-message chat-message-assistant">
                            <div className="chat-message-content">
                              <div className="chat-typing-indicator">
                                <span></span>
                                <span></span>
                                <span></span>
                              </div>
                            </div>
                          </div>
                        </div>
                      )}
                    </>
                  )}

                  {/* Continue prompt - shows for max iterations, connection error, or interrupted task */}
                  {!isStreaming &&
                    renderedConversation &&
                    // Show continue when:
                    // 1. Last message is assistant AND (hitMaxIterations OR isConnectionError)
                    // 2. OR there's an interrupted task (from server restart)
                    ((visibleMessageEntries.some(
                      (entry, index) =>
                        index === visibleMessageEntries.length - 1 &&
                        entry.state === 'ready' &&
                        entry.message.role === 'assistant',
                    ) &&
                      (hitMaxIterations || isConnectionError)) ||
                      interruptedTask) &&
                    !isReadOnly && (
                      <div className="chat-continue-inline">
                        <span className="chat-continue-text">
                          Conversation interrupted,{' '}
                          <button
                            className="chat-continue-link"
                            onClick={continueConversation}
                            disabled={sendBlocked || isReplayPending || branchSwitching}
                            aria-describedby={sendDescription}
                          >
                            continue?
                          </button>
                        </span>
                      </div>
                    )}

                  <div ref={messagesEndRef} />
                </div>
                {!isConversationSwitchLoading &&
                  !isCreatingFreshConversation &&
                  persistedUserMessageEntries.length >= 2 && (
                    <ChatMessageNavigator
                      key={floatingSession.key}
                      entries={persistedUserMessageEntries}
                      activeKey={activeUserMessageNavigationKey}
                      onNavigate={handleNavigateToUserMessage}
                    />
                  )}
              </div>
            )}

            {draftKey && deliveryWarning && (
              <div id={deliveryWarning} role="alert" className="chat-error">
                <span style={{ color: 'var(--color-text-primary)' }}>
                  Delivery unconfirmed. Check this chat and its queue before sending again.
                </span>
                <button
                  type="button"
                  className="btn btn-sm"
                  aria-label="Dismiss delivery warning"
                  onClick={() => clearDeliveryWarning(draftKey)}
                >
                  Dismiss
                </button>
              </div>
            )}
            {/* Error Display */}
            {error && (
              <div className="chat-error">
                {error}
                <div className="chat-error-actions">
                  {!sendBlocked && isConnectionError && lastSentMessage && (
                    <button className="btn-resend" onClick={resendMessage} title="Re-send">
                      Re-send
                    </button>
                  )}
                  <button
                    onClick={() => {
                      setError(null);
                      setIsConnectionError(false);
                    }}
                  >
                    ×
                  </button>
                </div>
              </div>
            )}

            <ResizeHandle
              direction="vertical"
              className="resize-handle resize-handle-vertical chat-resize-handle"
              ariaLabel={composerHandleLabel}
              value={inputAreaHeight}
              min={getStructuralMinimumInputHeight()}
              max={getMaxInputAreaHeight()}
              valueUnit="pixels"
              onResize={handleResizeInputArea}
              onResizeTo={resizeInputAreaTo}
              onResizeEnd={commitResizeInputArea}
              collapsed={composerHandleCollapsedSide}
              collapsible={{
                side: composerHandleCollapsibleSide,
                restoreValue: Math.max(
                  MIN_INPUT_AREA_HEIGHT,
                  prevInputAreaHeight.current || MIN_INPUT_AREA_HEIGHT,
                ),
              }}
            />

            {/* Input Area */}
            {(!isInputAreaCollapsed || needsModel) && (
              <div
                id="chat-workbench-composer"
                className={`chat-input-area ${isManualResize ? 'manual-resize' : ''} ${autoResizeState ? 'auto-resizing' : ''} ${autoResizeState === 'shrinking' ? 'shrinking' : ''}`
                  .trim()
                  .replace(/\s+/g, ' ')}
                style={
                  isMessagesCollapsed
                    ? { flex: 1, minHeight: 'auto' }
                    : { height: `${inputAreaHeight}px`, minHeight: `${inputAreaHeight}px` }
                }
              >
                {desktopReconnecting && (
                  <span id="desktop-chat-reconnecting" role="status" className="rc-visually-hidden">
                    Reconnecting. You can keep editing your draft. Sending is unavailable until
                    Ragtime reconnects.
                  </span>
                )}
                {needsModel && !desktopReconnecting && (
                  <div
                    id="desktop-chat-needs-model"
                    className="desktop-chat-needs-model"
                    role="status"
                  >
                    <span>Connect a model to send messages.</span>
                    {onOpenModelSetup && (
                      <button
                        type="button"
                        className="btn btn-sm btn-primary"
                        onClick={onOpenModelSetup}
                      >
                        Connect a model
                      </button>
                    )}
                  </div>
                )}
                {desktopModelUnavailable && !desktopReconnecting && !needsModel && (
                  <div
                    id="desktop-chat-model-unavailable"
                    className="desktop-chat-needs-model"
                    role="status"
                  >
                    <span>
                      This chat&apos;s model is no longer available. Choose another model to
                      continue.
                    </span>
                  </div>
                )}
                {!sendBlocked && activeConversationMetadata && (
                  <QueuedMessagesStrip
                    conversationId={activeConversationMetadata.id}
                    state={conversationQueue.state}
                    draftIsEmpty={segmentsAreEmpty(messageSegments) && attachments.length === 0}
                    itemErrors={queueItemErrors}
                    onEdit={restoreQueuedMessage}
                    onDelete={removeQueuedMessage}
                    onDispatch={dispatchQueuedMessages}
                    onRetry={() => void queueRefetch()}
                  />
                )}
                {isReadOnly && (
                  <div className="chat-readonly-note" role="status">
                    {effectiveReadOnlyMessage}
                  </div>
                )}
                <div className="chat-input-wrapper chat-composer-card">
                  <div className="chat-composer-attachments">
                    <AttachmentPreviewList
                      attachments={attachments}
                      onRemove={(id) =>
                        setAttachments((current) => current.filter((item) => item.id !== id))
                      }
                      disabled={
                        isReadOnly || isStreaming || hasQueuedCompactionMessageForActiveConversation
                      }
                    />
                  </div>
                  <div className="chat-input-field" onMouseDown={handleInputFieldMouseDown}>
                    <RichChatInput
                      ref={richInputRef}
                      elementRef={inputRef}
                      segments={messageSegments}
                      onChange={handleSegmentsChange}
                      onSubmit={submitComposerMessage}
                      onPasteText={markPendingPasteCheck}
                      onFocus={() => {
                        activeComposerRef.current = 'main';
                      }}
                      onRemoveReference={handleRemoveComposerReference}
                      onOpenReference={onOpenContextReference}
                      placeholder={
                        isReadOnly
                          ? effectiveReadOnlyMessage
                          : `Ask a question or paste files/images (${pasteShortcut})...`
                      }
                      disabled={isReadOnly}
                      ariaLabel="Message"
                      sendMode={sendMode}
                    />
                  </div>
                  <div className="chat-composer-footer" data-chat-composer-footer>
                    <div key={`left:${floatingSession.key}`} className="chat-composer-footer-left">
                      {isReplayPending && (
                        <span
                          className="chat-replay-pending-status"
                          data-chat-replay-pending-status
                          role="status"
                        >
                          Starting replay…
                        </span>
                      )}
                      <FileAttachment
                        attachments={attachments}
                        onAttachmentsChange={setAttachments}
                        conversationId={renderedConversation.id}
                        workspaceId={workspaceId}
                        showPreviews={false}
                        disabled={isReadOnly || hasQueuedCompactionMessageForActiveConversation}
                      />
                      {!desktop && showInlineToolSelector && (
                        <ToolSelectorDropdown
                          availableTools={effectiveAvailableTools}
                          selectedToolIds={resolvedEffectiveToolIdSet}
                          toolSelectionMode={effectiveToolSelection.mode}
                          onSelectionChange={handleToolSelectionChange}
                          builtInTools={chatMenuBuiltInTools}
                          selectedBuiltInToolIds={selectedConversationBuiltInToolIdSet}
                          onToggleBuiltInTool={handleToggleConversationBuiltInTool}
                          onBulkBuiltInToggle={handleBulkChatMenuBuiltInToggle}
                          selectedToolGroupIds={effectiveToolGroupIdSet}
                          toolGroups={effectiveToolGroups}
                          openDirection="up"
                          disabled={isReadOnly || isStreaming}
                          readOnly={false}
                          saving={effectiveSavingTools}
                          title="Conversation Tools"
                          getToolMenuItems={getToolMenuItems}
                          getToolGroupMenuItems={getToolGroupMenuItems}
                          getToolStatusBadge={getToolStatusBadge}
                          onRequestEnableWorkspaceTool={
                            useWorkspaceToolSource ? onRequestEnableWorkspaceTool : undefined
                          }
                        />
                      )}
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm btn-icon chat-composer-expand-btn"
                        onClick={toggleComposeMode}
                        aria-label={
                          isComposeMode || isMessagesCollapsed
                            ? 'Restore composer'
                            : 'Expand composer'
                        }
                        title={
                          isComposeMode || isMessagesCollapsed
                            ? 'Restore composer'
                            : 'Expand composer'
                        }
                        aria-pressed={isComposeMode || isMessagesCollapsed}
                      >
                        {isComposeMode || isMessagesCollapsed ? (
                          <Minimize2 size={16} />
                        ) : (
                          <Maximize2 size={16} />
                        )}
                      </button>
                      {desktop && (
                        <ToolSelectorDropdown
                          triggerId="chat-composer-tools-trigger"
                          routeActive={desktopRouteActive}
                          triggerIcon="wrench"
                          openDirection="up"
                          hideBulkToggle
                          title={
                            !conversationForTools
                              ? 'Tools for this chat — send a message to start a chat first'
                              : isStreaming
                                ? 'Tools for this chat — wait for reply to finish'
                                : desktopReconnecting
                                  ? 'Tools for this chat — reconnecting'
                                  : desktopChatTools.error
                                    ? 'Tools for this chat — could not load tools'
                                    : 'Tools for this chat'
                          }
                          availableTools={desktopChatTools.availableTools}
                          selectedToolIds={desktopChatTools.selectedToolIds}
                          toolSelectionMode="custom"
                          onSelectionChange={desktopChatTools.handleSelectionChange}
                          toolGroups={desktopChatTools.toolGroups}
                          disabled={
                            !conversationForTools ||
                            isReadOnly ||
                            isStreaming ||
                            desktopReconnecting
                          }
                          saving={desktopChatTools.saving}
                          showToolCalls={showToolCalls}
                          onToggleToolCalls={setShowToolCalls}
                          getToolMenuItems={desktopChatTools.getToolMenuItems}
                          getToolStatusBadge={desktopChatTools.getToolStatusBadge}
                          emptyMessage="No tools available yet. Add a tool connection or index a local folder."
                          subtitle={
                            <>
                              <span>
                                Inputs &amp; results go to{' '}
                                <strong>{effectiveDesktopRecipient || 'the chosen model'}</strong>.
                                Reset on quit.
                              </span>
                              {desktopChatTools.error && (
                                <div role="alert" className="userspace-tool-dropdown-error">
                                  <span>{desktopChatTools.error}</span>
                                  <button
                                    type="button"
                                    className="btn btn-secondary btn-sm"
                                    onClick={desktopChatTools.retry}
                                  >
                                    Retry
                                  </button>
                                </div>
                              )}
                              {desktopChatTools.pairedServers.length > 0 && (
                                <span>
                                  Server tools also send inputs to{' '}
                                  <strong className="paired-server-host">
                                    {desktopChatTools.pairedServers.map((s) => s.host).join(', ')}
                                  </strong>
                                  .
                                </span>
                              )}
                              {desktopChatTools.pairedServers
                                .filter(
                                  (srv) => srv.state === 'auth_expired' || srv.state === 'offline',
                                )
                                .map((srv) => {
                                  const refreshing =
                                    desktopRefreshingServerIds?.has(srv.id) ?? false;
                                  const refreshError = desktopServerRefreshErrors?.[srv.id];
                                  return (
                                    <div
                                      key={srv.id}
                                      className="userspace-tool-dropdown-recovery"
                                      data-paired-server-recovery={srv.id}
                                    >
                                      {srv.state === 'auth_expired' ? (
                                        <>
                                          <span>
                                            <strong className="paired-server-host">
                                              {srv.host}
                                            </strong>
                                            : Sign-in expired.
                                          </span>
                                          <button
                                            type="button"
                                            className="btn btn-primary btn-sm"
                                            onClick={() => onOpenDesktopPairedServers?.(srv.id)}
                                          >
                                            Sign in again
                                          </button>
                                        </>
                                      ) : (
                                        <>
                                          <span>
                                            <strong className="paired-server-host">
                                              {srv.host}
                                            </strong>
                                            : Offline.
                                          </span>
                                          <button
                                            type="button"
                                            className="btn btn-secondary btn-sm"
                                            disabled={refreshing}
                                            onClick={() => onRefreshDesktopPairedServer?.(srv.id)}
                                          >
                                            {refreshing ? 'Checking…' : 'Retry'}
                                          </button>
                                        </>
                                      )}
                                      {refreshError && <span role="alert">{refreshError}</span>}
                                    </div>
                                  );
                                })}
                            </>
                          }
                          footer={
                            onOpenDesktopTools || onOpenDesktopIndexer ? (
                              <>
                                {onOpenDesktopTools && (
                                  <button
                                    type="button"
                                    className="btn btn-secondary btn-sm"
                                    onClick={onOpenDesktopTools}
                                  >
                                    Manage tools
                                  </button>
                                )}
                                {onOpenDesktopIndexer && (
                                  <button
                                    type="button"
                                    className="btn btn-secondary btn-sm"
                                    onClick={onOpenDesktopIndexer}
                                  >
                                    Manage folders
                                  </button>
                                )}
                              </>
                            ) : undefined
                          }
                        />
                      )}
                    </div>
                    <div
                      key={`right:${floatingSession.key}`}
                      className="chat-composer-footer-right"
                    >
                      <ChatSendModeControl
                        mode={sendMode}
                        onChange={setSendMode}
                        disabled={isReadOnly || hasQueuedCompactionMessageForActiveConversation}
                      />
                      <div data-chat-composer-model>
                        <ModelSelector
                          models={personalOnly && needsModel ? [] : availableModels}
                          selectedModelId={(() => {
                            if (personalOnly) {
                              if (needsModel) return '';
                              if (availableModels.length === 0) {
                                return activeProviderModel !== undefined
                                  ? activeProviderModel || ''
                                  : renderedConversation.model || '';
                              }
                              return activeDesktopAdmittedModel
                                ? toProviderScopedModelKey(
                                    activeDesktopAdmittedModel.provider,
                                    activeDesktopAdmittedModel.id,
                                  )
                                : renderedConversation.model || '';
                            }
                            const selection = resolveConversationModelSelection(
                              renderedConversation.model || '',
                              availableModels,
                            );
                            return selection.matchedModel
                              ? toProviderScopedModelKey(
                                  selection.matchedModel.provider,
                                  selection.matchedModel.id,
                                )
                              : selection.modelId;
                          })()}
                          onModelChange={changeModel}
                          getModelSelectionKey={(model) =>
                            toProviderScopedModelKey(model.provider, model.id)
                          }
                          disabled={(personalOnly && needsModel) || isStreaming || isModelsLoading}
                          loading={personalOnly && needsModel ? false : isModelsLoading}
                          placeholder={personalOnly ? 'No model' : undefined}
                          placement="top-end"
                          compactDisplay={personalOnly ? 'model' : 'provider'}
                          routeActive={desktopRouteActive}
                          unmatchedLabel={
                            desktopModelUnavailable
                              ? `Unavailable: ${unavailableDesktopModelShortId}`
                              : undefined
                          }
                          triggerIcon={
                            desktopModelUnavailable ? <AlertTriangle size={12} /> : undefined
                          }
                          triggerClassName={`chat-composer-model-trigger${
                            desktopModelUnavailable ? ' is-unavailable' : ''
                          }`}
                        />
                      </div>
                      {isStreaming ? (
                        <>
                          <button
                            type="button"
                            className="btn chat-stop-btn-inline"
                            onClick={stopStreaming}
                            title="Stop generating"
                            aria-label="Stop generating"
                          >
                            <svg
                              width="20"
                              height="20"
                              viewBox="0 0 24 24"
                              fill="currentColor"
                              aria-hidden="true"
                            >
                              <rect x="6" y="6" width="12" height="12" rx="2"></rect>
                            </svg>
                          </button>
                          {!isReadOnly &&
                            !hasQueuedCompactionMessageForActiveConversation &&
                            (!segmentsAreEmpty(messageSegments) || attachments.length > 0) && (
                              <button
                                type="button"
                                className="btn btn-primary chat-queue-btn-inline"
                                onClick={queueMessage}
                                disabled={sendBlocked || isQueueing}
                                aria-describedby={sendDescription ?? deliveryWarning}
                                aria-label="Queue message"
                                title="Queue message"
                              >
                                Queue
                              </button>
                            )}
                        </>
                      ) : !isReadOnly &&
                        (sendBlocked ||
                          !segmentsAreEmpty(messageSegments) ||
                          attachments.length > 0) ? (
                        <button
                          type="button"
                          className="btn chat-send-btn-inline"
                          onClick={submitComposerMessage}
                          disabled={
                            sendBlocked ||
                            !renderedConversation ||
                            !contextUsage.hasHeadroom ||
                            hasQueuedCompactionMessageForActiveConversation ||
                            isReplayPending ||
                            isQueueing
                          }
                          title={
                            sendBlockReason ??
                            (isReplayPending
                              ? 'Starting replay…'
                              : contextUsage.hasHeadroom
                                ? 'Send message'
                                : `Context headroom too low (${contextUsage.projectedInputPercent}%)`)
                          }
                          aria-label={sendBlockReason ?? 'Send message'}
                          aria-disabled={sendBlocked || undefined}
                          aria-describedby={sendDescription ?? deliveryWarning}
                        >
                          <svg
                            width="20"
                            height="20"
                            viewBox="0 0 24 24"
                            fill="none"
                            stroke="currentColor"
                            strokeWidth="2"
                            strokeLinecap="round"
                            strokeLinejoin="round"
                            aria-hidden="true"
                          >
                            <line x1="12" y1="19" x2="12" y2="5"></line>
                            <polyline points="5 12 12 5 19 12"></polyline>
                          </svg>
                        </button>
                      ) : null}
                    </div>
                  </div>
                </div>
              </div>
            )}
          </>
        ) : isCreatingFreshConversation ? (
          renderFullChatSkeleton()
        ) : (
          <div className="chat-no-conversation">
            <h2>Welcome to Chat</h2>
            <p>Select a conversation or start a new one to begin.</p>
            <button
              className="btn"
              onClick={createNewConversation}
              disabled={isCreatingFreshConversation}
            >
              {isCreatingFreshConversation ? (
                <>
                  <MiniLoadingSpinner variant="icon" size={14} ariaHidden />
                  Creating...
                </>
              ) : (
                'New Conversation'
              )}
            </button>
          </div>
        )}
      </div>

      {!personalOnly && showMembersModal && activeConversation && conversationOwnerId && (
        <MemberManagementModal
          isOpen={showMembersModal}
          onClose={() => setShowMembersModal(false)}
          members={conversationMembers}
          onSave={handleSaveMembers}
          allUsers={shareableConversationUsers}
          ownerId={conversationOwnerId}
          entityType="conversation"
          formatUserLabel={formatUserLabel}
          saving={savingMembers}
        />
      )}

      {deleteMessageError && (
        <NoticeDialog
          title="Could not delete message"
          message={deleteMessageError}
          dialogKey="delete-message-error"
          onClose={() => setDeleteMessageError(null)}
        />
      )}

      {showPromptDebugModal && (
        <div className="modal-overlay" onClick={closePromptDebugModal} role="presentation">
          <div
            id="chat-prompt-debug-modal"
            className="modal modal-large"
            onClick={(e) => e.stopPropagation()}
            role="dialog"
            aria-modal="true"
            aria-labelledby="prompt-debug-modal-title"
          >
            <div className="modal-header">
              <h3 id="prompt-debug-modal-title">Provider Prompt Debug</h3>
              <button
                className="modal-close"
                onClick={closePromptDebugModal}
                aria-label="Close prompt debug modal"
              >
                <ThemeChromeIcon fallback={<X size={18} />} codicon="close" size={18} />
              </button>
            </div>
            <div className="modal-body" style={{ maxHeight: '70vh', overflowY: 'auto' }}>
              <div style={{ marginBottom: 12 }}>
                <div style={{ fontSize: '0.9rem', opacity: 0.8 }}>
                  Captured provider input calls for this conversation.
                </div>
              </div>

              {promptDebugError && (
                <div className="chat-error" style={{ marginBottom: 12 }}>
                  {promptDebugError}
                </div>
              )}

              {promptDebugCompactionMarker && (
                <div
                  style={{
                    marginBottom: 16,
                    border: '1px solid var(--color-warning-border)',
                    borderRadius: 8,
                    overflow: 'hidden',
                  }}
                >
                  <div
                    style={{
                      display: 'flex',
                      flexWrap: 'wrap',
                      alignItems: 'center',
                      gap: 8,
                      padding: '6px 10px',
                      background: 'var(--color-warning-light)',
                    }}
                  >
                    <span
                      style={{
                        fontSize: 12,
                        fontWeight: 700,
                        letterSpacing: '0.04em',
                        color: 'var(--color-warning)',
                      }}
                    >
                      COMPACTION MARKER
                    </span>
                    <span style={{ fontSize: 12, color: 'var(--color-text-muted)' }}>
                      Message {promptDebugCompactionMarker.messageIndex + 1}
                    </span>
                    {promptDebugCompactionMarker.timestamp && (
                      <span
                        style={{
                          fontSize: 12,
                          color: 'var(--color-text-muted)',
                          marginLeft: 'auto',
                        }}
                      >
                        {new Date(promptDebugCompactionMarker.timestamp).toLocaleString()}
                      </span>
                    )}
                  </div>
                  <pre style={{ whiteSpace: 'pre-wrap', margin: 0, padding: 12, fontSize: 13 }}>
                    {promptDebugCompactionMarker.summary || '(empty compaction summary)'}
                  </pre>
                </div>
              )}

              {!promptDebugLoading &&
                chronologicalPromptDebugRecords.length === 0 &&
                !promptDebugError && (
                  <div style={{ fontSize: '0.95rem', opacity: 0.8 }}>
                    No prompt-debug records yet for this message.
                  </div>
                )}

              {chronologicalPromptDebugRecords.map((record, recordIdx) => {
                const createdAt = new Date(record.created_at).toLocaleString();
                const renderedMessages = Array.isArray(record.rendered_provider_messages)
                  ? record.rendered_provider_messages
                  : [];
                return (
                  <div key={record.id} style={{ marginBottom: 24 }}>
                    {recordIdx > 0 && (
                      <hr
                        style={{
                          border: 'none',
                          borderTop: '2px solid var(--color-border)',
                          margin: '20px 0',
                        }}
                      />
                    )}

                    {/* Record metadata */}
                    <div
                      style={{
                        display: 'flex',
                        flexWrap: 'wrap',
                        gap: 8,
                        marginBottom: 14,
                        alignItems: 'center',
                      }}
                    >
                      <span
                        style={{
                          fontSize: 12,
                          fontWeight: 700,
                          letterSpacing: '0.03em',
                          color: 'var(--color-info)',
                          background: 'var(--color-info-light)',
                          padding: '4px 10px',
                          borderRadius: 6,
                        }}
                      >
                        {record.provider}
                      </span>
                      <span
                        style={{
                          fontSize: 13,
                          fontWeight: 600,
                          color: 'var(--color-text-primary)',
                        }}
                      >
                        {record.model}
                      </span>
                      <span
                        style={{
                          fontSize: 12,
                          color: 'var(--color-info)',
                          background: 'var(--color-info-light)',
                          padding: '3px 8px',
                          borderRadius: 4,
                        }}
                      >
                        {record.prompt_token_count ?? 0} tokens
                      </span>
                      <span
                        style={{
                          fontSize: 12,
                          color: 'var(--color-text-muted)',
                          background: 'var(--color-surface-hover)',
                          padding: '3px 8px',
                          borderRadius: 4,
                        }}
                      >
                        {record.mode}
                      </span>
                      <span
                        style={{
                          fontSize: 12,
                          color: 'var(--color-text-muted)',
                          background: 'var(--color-surface-hover)',
                          padding: '3px 8px',
                          borderRadius: 4,
                        }}
                      >
                        {record.request_kind}
                      </span>
                      {Boolean(record.debug_metadata?.has_compaction_context) && (
                        <span
                          style={{
                            fontSize: 12,
                            fontWeight: 700,
                            letterSpacing: '0.03em',
                            color: 'var(--color-warning)',
                            background: 'var(--color-warning-light)',
                            padding: '3px 8px',
                            borderRadius: 4,
                          }}
                        >
                          Compacted history
                        </span>
                      )}
                      <span
                        style={{
                          fontSize: 12,
                          color: 'var(--color-text-muted)',
                          marginLeft: 'auto',
                        }}
                      >
                        {createdAt}
                      </span>
                    </div>

                    {/* Provider messages — exact payload sent to LLM, in order */}
                    <div
                      style={{
                        fontSize: 13,
                        fontWeight: 600,
                        marginBottom: 8,
                        color: 'var(--color-text-muted)',
                      }}
                    >
                      Messages sent to provider ({renderedMessages.length})
                    </div>
                    {renderedMessages.map((message, messageIdx) => {
                      const messageRole = String(
                        (message as Record<string, unknown>)?.role ?? 'unknown',
                      ).toLowerCase();
                      const messageContent = formatPromptMessageContent(
                        (message as Record<string, unknown>)?.content,
                      );
                      const _COMPACTION_PREFIX = 'Earlier conversation history has been compacted.';
                      const isCompactionSystemMessage =
                        messageRole === 'system' &&
                        messageIdx === 0 &&
                        typeof messageContent === 'string' &&
                        messageContent.startsWith(_COMPACTION_PREFIX);
                      const messageLabel = isCompactionSystemMessage
                        ? 'COMPACTION CONTEXT'
                        : messageRole.toUpperCase();
                      const lineCount = messageContent ? messageContent.split('\n').length : 0;
                      const messageKey = `${record.id}-${messageIdx}`;
                      const copied = copiedPromptMessageKey === messageKey;

                      const badgeColor = isCompactionSystemMessage
                        ? '#92400e'
                        : messageRole === 'system'
                          ? '#6b3fa0'
                          : messageRole === 'user'
                            ? '#2451a6'
                            : messageRole === 'assistant'
                              ? '#1d6a41'
                              : 'var(--color-text-muted)';
                      const borderColor = isCompactionSystemMessage
                        ? '#fcd34d'
                        : messageRole === 'system'
                          ? '#dccff0'
                          : messageRole === 'user'
                            ? '#c8d6ec'
                            : messageRole === 'assistant'
                              ? '#c4ddd0'
                              : 'var(--color-border)';
                      const headerBg = isCompactionSystemMessage
                        ? '#fffbeb'
                        : messageRole === 'system'
                          ? '#f5f0fa'
                          : messageRole === 'user'
                            ? '#eef2f8'
                            : messageRole === 'assistant'
                              ? '#edf7f1'
                              : 'var(--color-surface-hover)';

                      /* System and tool messages are collapsible to reduce noise. */
                      if (messageRole === 'system' || messageRole === 'tool') {
                        return (
                          <details
                            key={messageKey}
                            open={messageRole === 'system'}
                            style={{
                              marginBottom: 10,
                              border: `1px solid ${borderColor}`,
                              borderRadius: 8,
                              overflow: 'hidden',
                            }}
                          >
                            <summary
                              style={{
                                listStyle: 'none',
                                cursor: 'pointer',
                                display: 'flex',
                                alignItems: 'center',
                                justifyContent: 'space-between',
                                padding: '4px 8px',
                                background: headerBg,
                              }}
                            >
                              <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                                <span
                                  style={{
                                    fontSize: 12,
                                    fontWeight: 700,
                                    letterSpacing: '0.04em',
                                    color: badgeColor,
                                  }}
                                >
                                  {messageLabel}
                                </span>
                                <span style={{ fontWeight: 600, fontSize: 12 }}>
                                  Message {messageIdx + 1}
                                </span>
                                <span style={{ opacity: 0.7, fontSize: 12 }}>
                                  ({lineCount} lines)
                                </span>
                              </div>
                              <button
                                style={{
                                  border: '1px solid var(--color-border)',
                                  background: 'transparent',
                                  borderRadius: 6,
                                  padding: '2px 6px',
                                  display: 'inline-flex',
                                  alignItems: 'center',
                                  gap: 4,
                                  fontSize: 12,
                                  lineHeight: 1.1,
                                  cursor: 'pointer',
                                }}
                                onClick={(event) => {
                                  event.preventDefault();
                                  event.stopPropagation();
                                  void copyPromptText(messageKey, messageContent);
                                }}
                                title="Copy message"
                                aria-label="Copy message"
                              >
                                {copied ? <Check size={12} /> : <Copy size={12} />}
                                <span>{copied ? 'Copied' : 'Copy'}</span>
                              </button>
                            </summary>
                            <pre
                              style={{
                                whiteSpace: 'pre-wrap',
                                margin: 0,
                                padding: 12,
                                fontSize: 13,
                              }}
                            >
                              {messageContent}
                            </pre>
                          </details>
                        );
                      }

                      /* User/assistant/other messages shown inline */
                      return (
                        <div
                          key={messageKey}
                          style={{
                            marginBottom: 10,
                            border: `1px solid ${borderColor}`,
                            borderRadius: 8,
                            overflow: 'hidden',
                          }}
                        >
                          <div
                            style={{
                              display: 'flex',
                              alignItems: 'center',
                              justifyContent: 'space-between',
                              gap: 6,
                              padding: '4px 8px',
                              background: headerBg,
                            }}
                          >
                            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                              <span
                                style={{
                                  fontSize: 12,
                                  fontWeight: 700,
                                  letterSpacing: '0.04em',
                                  color: badgeColor,
                                }}
                              >
                                {messageLabel}
                              </span>
                              <span style={{ fontWeight: 600, fontSize: 12 }}>
                                Message {messageIdx + 1}
                              </span>
                            </div>
                            <button
                              style={{
                                border: '1px solid var(--color-border)',
                                background: 'transparent',
                                borderRadius: 6,
                                padding: '2px 6px',
                                display: 'inline-flex',
                                alignItems: 'center',
                                gap: 4,
                                fontSize: 12,
                                lineHeight: 1.1,
                                cursor: 'pointer',
                              }}
                              onClick={() => void copyPromptText(messageKey, messageContent)}
                              title="Copy message"
                              aria-label="Copy message"
                            >
                              {copied ? <Check size={12} /> : <Copy size={12} />}
                              <span>{copied ? 'Copied' : 'Copy'}</span>
                            </button>
                          </div>
                          <pre
                            style={{ whiteSpace: 'pre-wrap', margin: 0, padding: 12, fontSize: 13 }}
                          >
                            {messageContent || '(empty)'}
                          </pre>
                        </div>
                      );
                    })}
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}

      {compactionReviewMarker && (
        <div
          className="modal-overlay"
          onClick={closeCompactionReview}
          onKeyDown={(e) => e.key === 'Escape' && closeCompactionReview()}
          role="presentation"
        >
          <div
            id="chat-compaction-review-modal"
            className="modal modal-large chat-compaction-review-modal"
            onClick={(e) => e.stopPropagation()}
            role="dialog"
            aria-modal="true"
            aria-labelledby="chat-compaction-review-title"
          >
            <div className="modal-header">
              <h3 id="chat-compaction-review-title">Compaction Result</h3>
              <button
                className="modal-close"
                onClick={closeCompactionReview}
                aria-label="Close compaction review modal"
              >
                <ThemeChromeIcon fallback={<X size={18} />} codicon="close" size={18} />
              </button>
            </div>
            <div className="modal-body chat-compaction-review-body">
              <div className="chat-compaction-review-meta">
                <span>Message {compactionReviewMarker.messageIndex + 1}</span>
                {compactionReviewMarker.timestamp && (
                  <span>{new Date(compactionReviewMarker.timestamp).toLocaleString()}</span>
                )}
                {!isEditingCompactionReview && (
                  <span className="chat-compaction-review-meta-actions">
                    {activeConversation &&
                      renderBranchNavStack(
                        branchGroupsByIndex.get(compactionReviewMarker.messageIndex) ?? [],
                        activeConversation,
                      )}
                    <span className="chat-message-hover-actions">
                      <button
                        type="button"
                        className="chat-action-icon-btn"
                        onClick={(e) => {
                          e.stopPropagation();
                          setIsEditingCompactionReview(true);
                        }}
                        disabled={
                          isReadOnly ||
                          isActiveConversationCompacting ||
                          isStreaming ||
                          isReplayPending
                        }
                        aria-label="Edit compaction summary"
                        title="Edit"
                      >
                        <Pencil size={12} />
                      </button>
                      <button
                        type="button"
                        className="chat-action-icon-btn"
                        onClick={(e) => {
                          e.stopPropagation();
                          retryCompactionReview();
                        }}
                        disabled={
                          isReadOnly ||
                          isActiveConversationCompacting ||
                          isStreaming ||
                          isReplayPending
                        }
                        aria-label="Regenerate compaction"
                        title="Try Again"
                      >
                        <ThemeChromeIcon
                          fallback={<RefreshCw size={12} />}
                          codicon="refresh"
                          size={12}
                        />
                      </button>
                    </span>
                  </span>
                )}
              </div>
              {compactionReviewError && (
                <div className="chat-error chat-compaction-review-error">
                  {compactionReviewError}
                </div>
              )}
              {isEditingCompactionReview ? (
                <textarea
                  className="chat-compaction-review-editor"
                  value={compactionReviewDraft}
                  onChange={(e) => {
                    setCompactionReviewDraft(e.target.value);
                  }}
                  onBlur={() => void saveCompactionReview()}
                  autoFocus
                  aria-label="Edit compaction summary"
                />
              ) : (
                <div
                  className="chat-compaction-review-summary-container"
                  onClick={() =>
                    !isReadOnly &&
                    !isActiveConversationCompacting &&
                    !isStreaming &&
                    setIsEditingCompactionReview(true)
                  }
                  style={{
                    cursor:
                      !isReadOnly && !isActiveConversationCompacting && !isStreaming
                        ? 'text'
                        : 'default',
                  }}
                >
                  <pre className="chat-compaction-review-summary">
                    {compactionReviewMarker.summary || '(empty compaction summary)'}
                  </pre>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Image Modal */}
      {!desktopReconnecting && modalImageUrl && (
        <ChatImageModal
          imageUrl={modalImageUrl}
          alt="Enlarged view"
          onClose={() => setModalImageUrl(null)}
        />
      )}

      {/* Archived Chats Modal */}
      {showArchiveModal && !embedded && !workspaceId && (
        <div
          className="modal-overlay chat-archive-modal-overlay"
          role="dialog"
          aria-modal="true"
          aria-label="Older conversations"
          onClick={closeArchiveModal}
          onKeyDown={(e) => e.key === 'Escape' && closeArchiveModal()}
        >
          <div className="modal chat-archive-modal" onClick={(e) => e.stopPropagation()}>
            <div className="chat-archive-modal-toolbar">
              <div className="chat-conversation-search chat-conversation-search-modal chat-search-with-branches">
                <input
                  type="text"
                  className="chat-conversation-search-input"
                  placeholder="Search older chats..."
                  value={archiveSearchQuery}
                  onChange={(e) => setArchiveSearchQuery(e.target.value)}
                  autoFocus
                  aria-label="Search older conversations"
                />
                {archiveSearchQuery && (
                  <button
                    type="button"
                    className="chat-conversation-search-clear"
                    onClick={() => setArchiveSearchQuery('')}
                    title="Clear search"
                    aria-label="Clear search"
                  >
                    <X size={12} />
                  </button>
                )}
                <BranchSearchToggle
                  enabled={archiveBranchSearchEnabled}
                  onToggle={() => setArchiveBranchSearchEnabled((enabled) => !enabled)}
                />
              </div>
              <div className="chat-archive-settings">
                <div className="chat-archive-settings-form">
                  <button
                    type="button"
                    className="btn btn-secondary btn-md"
                    onClick={cycleArchiveAgePreset}
                    title="Sidebar keeps recent chats visible and auto-hides older ones. Click to cycle archive window: 1d, 1wk, 1mo, 1yr."
                  >
                    {getArchiveAgeLabel(archiveAgeDays)}
                  </button>
                  <button
                    className="modal-close"
                    onClick={closeArchiveModal}
                    title="Close"
                    aria-label="Close"
                  >
                    &times;
                  </button>
                </div>
              </div>
            </div>
            <div className="modal-body chat-archive-modal-body" onScroll={handleArchiveModalScroll}>
              {archiveLoading && !archiveLoaded && archivedConversations.length === 0 ? (
                <div className="chat-empty-state" aria-live="polite">
                  <p>Loading older chats...</p>
                </div>
              ) : archiveError ? (
                <div className="chat-empty-state">
                  <p>{archiveError}</p>
                  <button
                    className="btn btn-secondary btn-sm"
                    onClick={() => void loadArchivedConversations()}
                  >
                    Retry
                  </button>
                </div>
              ) : (
                (() => {
                  const trimmed = deferredArchiveSearchQuery.trim();
                  const list = trimmed
                    ? archivedConversations.filter(
                        (c) =>
                          conversationMatchesCachedQuery(c, trimmed) ||
                          Boolean(archiveBranchSearchMatches[c.id]),
                      )
                    : archivedConversations;
                  if (list.length === 0) {
                    return (
                      <div className="chat-empty-state">
                        <p>
                          {trimmed
                            ? `No older chats match "${trimmed}".`
                            : archiveAgeDays > 0
                              ? `No chats older than ${archiveAgeDays} day${archiveAgeDays === 1 ? '' : 's'}.`
                              : 'Auto-hide is off — all chats are already shown in the sidebar.'}
                        </p>
                      </div>
                    );
                  }
                  return (
                    <div className="chat-conversation-list chat-conversation-list-non-admin chat-archive-conversation-list">
                      {list.map((conv) =>
                        renderConversationItem(conv, {
                          searchQuery: trimmed,
                          branchSearchMatch: archiveBranchSearchMatches[conv.id],
                          onClickOverride: async () => {
                            closeArchiveModal();
                            // Pull the older chat into the visible list so the
                            // chat panel can render it immediately without a
                            // refetch loop.
                            setConversations((prev) =>
                              prev.some((c) => c.id === conv.id) ? prev : [conv, ...prev],
                            );
                            await selectConversationFromSearchResult(
                              conv,
                              archiveBranchSearchMatches[conv.id],
                              trimmed,
                            );
                          },
                        }),
                      )}
                      {archiveLoading && archivedConversations.length > 0 && (
                        <div className="chat-empty-state" aria-live="polite">
                          <p>
                            {trimmed ? 'Searching older chats...' : 'Loading more older chats...'}
                          </p>
                        </div>
                      )}
                    </div>
                  );
                })()
              )}
            </div>
          </div>
        </div>
      )}
      <ToastContainer toasts={toasts} onDismiss={toastActions.dismiss} />
    </div>
  );
}
