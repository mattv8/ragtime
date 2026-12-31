import {
  act,
  cleanup,
  fireEvent,
  render,
  renderHook,
  screen,
  waitFor,
} from '@testing-library/react';
import { useState, type ReactElement, type ReactNode } from 'react';
import userEvent from '@testing-library/user-event';
// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { readFileSync } from 'node:fs';
// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { join } from 'node:path';
// @ts-expect-error Vitest runs in Node, but the frontend tsconfig omits Node types.
import { cwd } from 'node:process';
import { afterEach, describe, expect, it, vi } from 'vitest';

import type {
  ChatMessage,
  Conversation,
  ConversationMessageWindow,
  ConversationSummary,
  ConversationWindowEntry,
  ContentPart,
  User,
  WorkspaceChatStateResponse,
} from '@/types';
import { api as client, ApiError } from '@/api/client';
import * as clientModule from '@/api/client';
import { useDesktopChatTools } from '@/hooks/useDesktopChatTools';
import { invoke } from '@tauri-apps/api/core';
import { desktopEventSource, desktopFetch, isDesktop } from '@/api/desktopTransport';
import { AvailableModelsProvider, useAvailableModels } from '@/contexts/AvailableModelsContext';
import {
  ChatPanel,
  ReasoningDisplay,
  ToolCallDisplay,
  applyConversationToolGroupWriteToggle,
  getConversationToolGroupWriteMenuItem,
  isToolEffectivelyWritableForConversation,
  mergeConversationFromWorkspaceSnapshot,
  type ActiveToolCall,
} from './ChatPanel';
import type { ChatMessageNavigationEntry } from './ChatMessageNavigator';
import {
  closeModelArtifactModal,
  openModelArtifactModal,
  useModelArtifactModal,
} from './modelArtifactModalStore';
import { clearArtifactAccessCache } from '@/hooks/useArtifactAccess';
import { invalidateDenialNoticeSeen } from '@/utils/denialNotices';
import * as FileAttachmentModule from './FileAttachment';

const receivedConversationSharesMock = vi.hoisted(() => vi.fn());

vi.mock('@tauri-apps/api/core', () => ({
  invoke: vi.fn(),
  isTauri: () => true,
  Channel: class {
    onmessage?: (event: unknown) => void;
  },
}));

vi.mock('@/api/desktopTransport', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/api/desktopTransport')>()),
  isDesktop: vi.fn(() => false),
  desktopEventSource: vi.fn(),
  desktopFetch: vi.fn(),
}));

vi.mock('@/hooks/useReceivedConversationShares', () => ({
  useReceivedConversationShares: receivedConversationSharesMock,
}));

const { apiMock, applyMutableApiMockDefaults } = vi.hoisted(() => {
  const mock = {
    getConversation: vi.fn(),
    getConversationLatestExchange: vi.fn(),
    getConversationMessageWindow: vi.fn(),
    getConversationWindowMessage: vi.fn(),
    searchConversationBranches: vi.fn().mockResolvedValue({ matches: [] }),
    listConversationSummaries: vi.fn().mockResolvedValue([]),
    listConversations: vi.fn().mockResolvedValue([]),
    countConversations: vi.fn().mockResolvedValue({ count: 0 }),
    listUserSpaceWorkspaces: vi.fn().mockResolvedValue([]),
    createConversation: vi.fn(),
    deleteConversation: vi.fn().mockResolvedValue(undefined),
    updateConversationTitle: vi.fn(),
    updateConversationModel: vi.fn(),
    getConversationBranchPoints: vi.fn().mockResolvedValue([]),
    switchConversationBranch: vi.fn(),
    releaseConversationBranch: vi.fn(),
    getConversationMembers: vi.fn().mockResolvedValue([]),
    getConversationTaskState: vi
      .fn()
      .mockResolvedValue({ active_task: null, interrupted_task: null }),
    getChatTask: vi.fn(),
    getConversationTools: vi.fn().mockResolvedValue({
      tool_selection_mode: 'default_all',
      tool_config_ids: [],
      tool_group_ids: [],
      disabled_builtin_tool_ids: [],
      tool_options: {},
    }),
    getSubagentConversationSummaries: vi.fn().mockResolvedValue([] as ConversationSummary[]),
    getConversationEventsUrl: vi.fn().mockReturnValue('/events'),
    listUserSpaceAvailableTools: vi.fn().mockResolvedValue([]),
    listUserSpaceToolGroups: vi.fn().mockResolvedValue([]),
    subscribeToolHealthEvents: vi.fn().mockReturnValue({
      addEventListener: vi.fn(),
      close: vi.fn(),
      onmessage: null,
    }),
    streamChatTask: vi.fn(),
    getConversationMessageQueue: vi.fn().mockResolvedValue({
      items: [],
      active_task_id: null,
      held: false,
    }),
    enqueueConversationMessage: vi.fn(),
    deleteConversationMessageQueueItem: vi.fn(),
    dispatchConversationMessageQueue: vi.fn(),
    sendMessageBackground: vi.fn().mockResolvedValue({
      id: 'task-window-send',
      status: 'running',
    }),
    createConversationBranch: vi.fn(),
    compactConversation: vi.fn().mockResolvedValue({
      id: 'task-window-compaction',
      status: 'running',
    }),
    editResendConversationMessage: vi.fn(),
  };
  const applyMutableApiMockDefaults = () => {
    mock.getConversationMessageQueue.mockResolvedValue({
      items: [],
      active_task_id: null,
      held: false,
    });
    mock.getChatTask.mockResolvedValue(null);
    mock.getConversation.mockResolvedValue(null);
    mock.getConversationLatestExchange.mockResolvedValue({
      conversation: null,
      revision: 'test-revision',
      total_message_count: 0,
      entries: [],
      next_cursor: null,
      has_more: false,
      legacy_conversation: null,
    });
    mock.streamChatTask.mockImplementation(() =>
      (async function* () {
        yield* [];
      })(),
    );
    mock.getConversationMessageWindow.mockImplementation(async (conversationId: string) => {
      const latestResult = [...mock.getConversationLatestExchange.mock.results]
        .reverse()
        .find(
          (_result, index) =>
            mock.getConversationLatestExchange.mock.calls[
              mock.getConversationLatestExchange.mock.calls.length - 1 - index
            ]?.[0] === conversationId,
        );
      const latest = await latestResult?.value;
      if (!latest?.conversation)
        throw new Error(`Missing latest window fixture for ${conversationId}`);
      return {
        ...latest,
        entries: [],
        next_cursor: null,
        has_more: false,
        legacy_conversation: null,
      };
    });
    mock.getConversationWindowMessage.mockImplementation(
      async (conversationId: string, index: number) => {
        const latestResult = [...mock.getConversationLatestExchange.mock.results]
          .reverse()
          .find(
            (_result, resultIndex) =>
              mock.getConversationLatestExchange.mock.calls[
                mock.getConversationLatestExchange.mock.calls.length - 1 - resultIndex
              ]?.[0] === conversationId,
          );
        const latest = await latestResult?.value;
        const entry = latest?.entries.find(
          (candidate: ConversationWindowEntry) => candidate.index === index,
        );
        if (!entry)
          throw new Error(`Missing deferred entry fixture for ${conversationId}:${index}`);
        if (entry.state === 'ready') return entry;
        return {
          ...entry,
          state: 'ready' as const,
          message: {
            role: entry.preview.role,
            content: entry.preview.content,
            timestamp: entry.preview.timestamp,
            message_id: entry.preview.message_id ?? undefined,
          },
          preview: null,
        };
      },
    );
  };
  applyMutableApiMockDefaults();
  return { apiMock: mock, applyMutableApiMockDefaults };
});

function resetMutableChatApiMocks() {
  for (const mock of [
    apiMock.getConversation,
    apiMock.getConversationLatestExchange,
    apiMock.getConversationMessageWindow,
    apiMock.getConversationMessageQueue,
    apiMock.getConversationWindowMessage,
    apiMock.streamChatTask,
    apiMock.getChatTask,
    apiMock.editResendConversationMessage,
  ]) {
    mock.mockReset();
  }
  applyMutableApiMockDefaults();
}

const chatMessageNavigatorMock = vi.hoisted(() => ({
  renderSpy: vi.fn(),
}));

receivedConversationSharesMock.mockReturnValue({
  shares: [],
  loading: false,
  error: null,
  refresh: vi.fn().mockResolvedValue(undefined),
});

vi.mock('@/api', () => ({ api: apiMock }));

// Stub the sandboxed iframe component so ToolCallDisplay tests never exercise srcdoc/postMessage.
vi.mock('./HtmlComponentDisplay', () => ({
  HtmlComponentDisplay: ({
    component,
    descriptionNode,
    anchor,
  }: {
    component: { title: string };
    descriptionNode?: ReactNode;
    anchor?: ReactNode;
  }) => (
    <div data-testid="html-component-stub">
      <span>{component.title}</span>
      {descriptionNode}
      {anchor}
    </div>
  ),
}));

vi.mock('./ChatMessageNavigator', () => ({
  ChatMessageNavigator: ({
    entries,
    activeKey,
    onNavigate,
  }: {
    entries: ChatMessageNavigationEntry[];
    activeKey: string | null;
    onNavigate: (entry: ChatMessageNavigationEntry) => void;
  }) => {
    chatMessageNavigatorMock.renderSpy({ entries, activeKey, onNavigate });
    if (entries.length < 2) return null;
    return (
      <nav aria-label="User message navigation" data-active-key={activeKey ?? ''}>
        {entries.map((entry) => (
          <button
            key={entry.key}
            type="button"
            data-entry-key={entry.key}
            data-message-index={entry.messageIndex}
            data-active={entry.key === activeKey ? 'true' : 'false'}
            onClick={() => onNavigate(entry)}
            aria-label={`Jump to user message: ${entry.preview}`}
          >
            {entry.preview}
          </button>
        ))}
      </nav>
    );
  },
}));

class MockEventSource {
  static instances: MockEventSource[] = [];

  url: string;
  withCredentials: boolean;
  onmessage: ((event: MessageEvent<string>) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;
  close = vi.fn();

  constructor(url: string, init?: { withCredentials?: boolean }) {
    this.url = url;
    this.withCredentials = Boolean(init?.withCredentials);
    MockEventSource.instances.push(this);
  }

  emitMessage(data: unknown) {
    this.onmessage?.({ data: JSON.stringify(data) } as MessageEvent<string>);
  }

  static reset() {
    MockEventSource.instances = [];
  }
}

vi.stubGlobal('EventSource', MockEventSource as unknown as typeof EventSource);
class ResizeObserverMock {
  static instances: ResizeObserverMock[] = [];

  private readonly callback: ResizeObserverCallback;
  private readonly observed = new Set<Element>();

  constructor(callback: ResizeObserverCallback) {
    this.callback = callback;
    ResizeObserverMock.instances.push(this);
  }

  observe(target: Element) {
    this.observed.add(target);
  }

  disconnect() {
    this.observed.clear();
  }

  unobserve(target: Element) {
    this.observed.delete(target);
  }

  static notify(target?: Element) {
    for (const observer of ResizeObserverMock.instances) {
      const targets = target
        ? observer.observed.has(target)
          ? [target]
          : []
        : Array.from(observer.observed);
      if (targets.length === 0) continue;
      observer.callback(
        targets.map((element) => ({ target: element }) as ResizeObserverEntry),
        observer as unknown as ResizeObserver,
      );
    }
  }

  static reset() {
    ResizeObserverMock.instances = [];
  }
}

class IntersectionObserverMock {
  static instances: IntersectionObserverMock[] = [];
  readonly observed = new Set<Element>();

  constructor(readonly callback: IntersectionObserverCallback) {
    IntersectionObserverMock.instances.push(this);
  }

  observe(target: Element) {
    this.observed.add(target);
  }

  unobserve(target: Element) {
    this.observed.delete(target);
  }

  disconnect() {
    this.observed.clear();
  }

  static trigger(target: Element, isIntersecting: boolean) {
    for (const observer of IntersectionObserverMock.instances) {
      if (!observer.observed.has(target)) continue;
      observer.callback(
        [{ target, isIntersecting } as IntersectionObserverEntry],
        observer as unknown as IntersectionObserver,
      );
    }
  }

  static reset() {
    IntersectionObserverMock.instances = [];
  }
}

vi.stubGlobal('ResizeObserver', ResizeObserverMock);
vi.stubGlobal('IntersectionObserver', IntersectionObserverMock);
const localStorageValues = new Map<string, string>();
vi.stubGlobal('localStorage', {
  getItem: vi.fn((key: string) => localStorageValues.get(key) ?? null),
  setItem: vi.fn((key: string, value: string) => localStorageValues.set(key, value)),
  removeItem: vi.fn((key: string) => localStorageValues.delete(key)),
});
vi.stubGlobal('sessionStorage', {
  getItem: vi.fn().mockReturnValue(null),
  setItem: vi.fn(),
  removeItem: vi.fn(),
});
vi.stubGlobal(
  'fetch',
  vi.fn().mockResolvedValue({
    ok: true,
    json: async () => ({
      models: [],
      models_loading: false,
      copilot_refresh_in_progress: false,
      provider_states: [],
      default_model: null,
      current_model: null,
      discovered_model_identifiers: [],
      allowed_models: null,
    }),
  }),
);

const defaultPrototypeScrollIntoView = vi.fn();
const defaultPrototypeScrollTo = vi.fn();
window.HTMLElement.prototype.scrollIntoView = defaultPrototypeScrollIntoView;
window.HTMLElement.prototype.scrollTo = defaultPrototypeScrollTo;
window.matchMedia = vi.fn().mockImplementation(() => ({
  matches: false,
  media: '',
  onchange: null,
  addListener: vi.fn(),
  removeListener: vi.fn(),
  addEventListener: vi.fn(),
  removeEventListener: vi.fn(),
  dispatchEvent: vi.fn(),
}));

const originalRequestAnimationFrame = window.requestAnimationFrame;
const originalCancelAnimationFrame = window.cancelAnimationFrame;

const currentUser: User = {
  id: 'user-1',
  username: 'ada',
  display_name: 'Ada Lovelace',
  email: 'ada@example.com',
  role: 'admin',
  auth_provider: 'local',
};

function makeConversation(
  id: string,
  content: string,
  overrides: Partial<Conversation> = {},
): Conversation {
  return {
    id,
    title: 'Recovered subagent conversation',
    model: 'gpt-4o',
    messages: [
      {
        role: 'user',
        content: 'Do the work.',
        timestamp: new Date().toISOString(),
        message_id: 'msg-user-1',
      },
      {
        role: 'assistant',
        content,
        timestamp: new Date().toISOString(),
        message_id: 'msg-assistant-1',
      },
    ],
    total_tokens: 12,
    active_task_id: null,
    user_id: currentUser.id,
    tool_output_mode: 'show',
    created_at: new Date().toISOString(),
    updated_at: new Date().toISOString(),
    ...overrides,
  };
}

/**
 * Converts a complete fixture only at the test boundary.  The API mock still
 * returns the bounded window envelope ChatPanel consumes in production.
 */
function makeWindow(
  conversation: Conversation,
  options: {
    entries?: ConversationWindowEntry[];
    nextCursor?: string | null;
    hasMore?: boolean;
  } = {},
): ConversationMessageWindow {
  const { messages: _messages, ...metadata } = conversation;
  return {
    conversation: metadata,
    revision: `${conversation.id}-revision`,
    total_message_count: conversation.messages.length,
    entries:
      options.entries ??
      conversation.messages.map((message, index) => ({
        index,
        key: message.message_id ?? `${conversation.id}-${index}`,
        state: 'ready' as const,
        message,
        preview: null,
      })),
    next_cursor: options.nextCursor ?? null,
    has_more: options.hasMore ?? false,
    legacy_conversation: null,
  };
}

function makeLatestExchange(conversation: Conversation): ConversationMessageWindow {
  const lastIndex = conversation.messages.length - 1;
  const entries = conversation.messages.slice(Math.max(0, lastIndex - 1)).map((message, offset) => {
    const index = Math.max(0, lastIndex - 1) + offset;
    return {
      index,
      key: message.message_id ?? `${conversation.id}-${index}`,
      state: 'deferred' as const,
      message: null,
      preview: {
        role: message.role,
        content:
          typeof message.content === 'string' ? message.content : JSON.stringify(message.content),
        timestamp: message.timestamp,
        message_id: message.message_id ?? null,
        content_truncated: false,
        has_details: true,
      },
    };
  });
  return makeWindow(conversation, {
    entries,
    nextCursor: `${conversation.id}-before`,
    hasMore: true,
  });
}

function makeSummary(
  id: string,
  title: string,
  overrides: Partial<ConversationSummary> = {},
): ConversationSummary {
  return {
    id,
    title,
    model: 'gpt-4o',
    message_count: 2,
    total_tokens: 12,
    active_task_id: null,
    user_id: currentUser.id,
    created_at: '2026-09-11T12:00:00.000Z',
    updated_at: '2026-09-11T12:00:00.000Z',
    ...overrides,
  };
}

function makeWorkspaceChatState(conversation: Conversation): WorkspaceChatStateResponse {
  return {
    conversations: [conversation],
    interrupted_conversation_ids: [],
    selected_conversation_id: conversation.id,
    active_task: {
      id: 'task-parent-1',
      conversation_id: conversation.id,
      status: 'running',
      user_message: 'Coordinate the subagents.',
      streaming_state: null,
      response_content: null,
      error_message: null,
      created_at: new Date().toISOString(),
      started_at: new Date().toISOString(),
      completed_at: null,
      last_update_at: new Date().toISOString(),
    },
    interrupted_task: null,
  };
}

describe('mergeConversationFromWorkspaceSnapshot', () => {
  it('keeps a stale incoming branch and its messages from splitting the active pair', () => {
    const current = makeConversation('conversation-1', 'Current branch reply', {
      active_branch_id: 'branch-current',
      updated_at: '2026-09-11T12:00:02.000Z',
    });
    const staleIncoming = makeConversation('conversation-1', 'Older, longer branch reply', {
      active_branch_id: 'branch-stale',
      updated_at: '2026-09-11T12:00:01.000Z',
      messages: [
        ...current.messages,
        {
          role: 'assistant',
          content: 'Older extra reply',
          timestamp: '2026-09-11T12:00:01.000Z',
        },
      ],
    });

    const merged = mergeConversationFromWorkspaceSnapshot(current, staleIncoming);

    expect(merged.active_branch_id).toBe('branch-current');
    expect(merged.messages).toBe(current.messages);
  });

  it('accepts an authoritative empty branch when its identity changes', () => {
    const current = makeConversation('conversation-1', 'Current branch reply', {
      active_branch_id: 'branch-current',
      updated_at: '2026-09-11T12:00:01.000Z',
    });
    const incoming = makeConversation('conversation-1', '', {
      active_branch_id: 'branch-empty',
      messages: [],
      updated_at: '2026-09-11T12:00:02.000Z',
    });

    const merged = mergeConversationFromWorkspaceSnapshot(current, incoming);

    expect(merged.active_branch_id).toBe('branch-empty');
    expect(merged.messages).toEqual([]);
  });
});

describe('ChatPanel persisted denial notices', () => {
  it('renders a persisted denial event as one inline note without using assistant fallback content', async () => {
    const conversation = makeConversation('denial-conversation', 'Request blocked.', {
      messages: [
        {
          role: 'assistant',
          content: 'Request blocked.',
          timestamp: '2026-10-10T12:00:00.000Z',
          message_id: 'denial-message-1',
          events: [
            {
              type: 'content_protection_denial',
              channel: 'final',
              code: 'content_denied',
              public_reason: 'This request cannot be completed.',
              request_id: 'denial-request-1',
              timestamp: '2026-10-10T12:00:00.000Z',
            },
          ],
        },
      ],
      last_denial_message_id: 'denial-message-1',
    });
    apiMock.getConversation.mockResolvedValue(conversation);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow.mockResolvedValue(makeWindow(conversation));

    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );

    const notice = await screen.findByRole('note', { name: 'Request blocked' });
    expect(notice.getAttribute('data-denial-request-id')).toBe('denial-request-1');
    expect(screen.getAllByRole('note', { name: 'Request blocked' })).toHaveLength(1);
    expect(screen.getByText('This request cannot be completed.')).toBeDefined();
  });
});

describe('ChatPanel message navigation region', () => {
  function renderConversation(conversation: Conversation) {
    apiMock.getConversation.mockResolvedValue(conversation);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow.mockResolvedValue(makeWindow(conversation));
    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );
  }

  it('exposes the transcript as a labelled, keyboard-focusable region', async () => {
    renderConversation(makeConversation('region-conversation', 'Region answer.'));

    // ChatLoadingState also labels a loading region; wait for the transcript itself.
    await waitFor(() => {
      const region = screen.getByRole('region', { name: 'Conversation messages' });
      expect(region.classList.contains('chat-messages')).toBe(true);
      expect(region.tabIndex).toBe(0);
    });
  });

  it('omits the navigation gutter hook when the conversation has no user messages', async () => {
    renderConversation(
      makeConversation('gutter-assistant-only', 'Assistant only answer.', {
        messages: [
          {
            role: 'assistant',
            content: 'Assistant only answer.',
            timestamp: new Date().toISOString(),
            message_id: 'msg-assistant-only',
          },
        ],
      }),
    );

    await screen.findByText('Assistant only answer.');
    const main = document.getElementById('chat-workbench-main');
    expect(main?.hasAttribute('data-message-navigation-gutter')).toBe(false);
  });

  it('sets the navigation gutter hook for a single ready user message before the navigator renders', async () => {
    renderConversation(makeConversation('gutter-single-user', 'Single user answer.'));

    await screen.findByText('Single user answer.');
    await waitFor(() => {
      const main = document.getElementById('chat-workbench-main');
      expect(main?.getAttribute('data-message-navigation-gutter')).toBe('true');
    });
    expect(screen.queryByLabelText('User message navigation')).toBeNull();
  });

  it('keeps the navigation gutter hook while the navigator renders for two user messages', async () => {
    renderConversation(
      makeConversation('gutter-two-users', 'Second answer.', {
        messages: [
          {
            role: 'user',
            content: 'First question',
            timestamp: '2026-07-29T12:20:00.000Z',
            message_id: 'msg-user-first',
          },
          {
            role: 'assistant',
            content: 'First answer.',
            timestamp: '2026-07-29T12:20:01.000Z',
            message_id: 'msg-assistant-first',
          },
          {
            role: 'user',
            content: 'Second question',
            timestamp: '2026-07-29T12:20:02.000Z',
            message_id: 'msg-user-second',
          },
          {
            role: 'assistant',
            content: 'Second answer.',
            timestamp: '2026-07-29T12:20:03.000Z',
            message_id: 'msg-assistant-second',
          },
        ],
      }),
    );

    await screen.findByLabelText('User message navigation');
    const main = document.getElementById('chat-workbench-main');
    expect(main?.getAttribute('data-message-navigation-gutter')).toBe('true');
  });
});

describe('ChatPanel denial send recovery', () => {
  const denialReason =
    'This request was blocked by content protection. Rephrase the request and try again.';

  const makeDenialDetail = (requestId: string, denialMessageId?: string) => ({
    code: 'content_denied',
    message: denialReason,
    reason: 'This request was blocked by content protection.',
    next_step: 'Rephrase the request and try again.',
    request_id: requestId,
    ...(denialMessageId ? { denial_message_id: denialMessageId } : {}),
  });

  const makeDenialMessage = (messageId: string, requestId: string): ChatMessage => ({
    role: 'assistant',
    content: 'Request blocked.',
    timestamp: '2026-10-10T12:05:00.000Z',
    message_id: messageId,
    events: [
      {
        type: 'content_protection_denial',
        channel: 'final',
        code: 'content_denied',
        public_reason: denialReason,
        request_id: requestId,
        timestamp: '2026-10-10T12:05:00.000Z',
      },
    ],
  });

  it('restores the draft, drops the optimistic prompt, and shows one persisted notice after admission denial', async () => {
    const conversation = makeConversation('denial-send-admission', 'Prior assistant reply');
    const notice = makeDenialMessage('denial-message-send-1', 'req-denied-1');
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow.mockResolvedValue(makeWindow(conversation));
    apiMock.sendMessageBackground.mockRejectedValueOnce(
      new ApiError(
        makeDenialDetail('req-denied-1', 'denial-message-send-1'),
        403,
        makeDenialDetail('req-denied-1', 'denial-message-send-1'),
      ),
    );
    apiMock.getConversation.mockResolvedValueOnce({
      ...conversation,
      messages: [...conversation.messages, notice],
      last_denial_message_id: 'denial-message-send-1',
    });
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => undefined);

    try {
      renderChatPanel(
        <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
      );

      await userEvent.setup().type(await screen.findByLabelText('Message'), 'Rejected prompt text');
      await userEvent.setup().click(await screen.findByTitle('Send message'));

      const notices = await screen.findAllByRole('note', { name: 'Request blocked' });
      expect(notices).toHaveLength(1);
      expect(notices[0].getAttribute('data-denial-request-id')).toBe('req-denied-1');
      expect(screen.getByText(denialReason)).toBeDefined();
      const transcriptPromptNodes = screen
        .queryAllByText('Rejected prompt text')
        .filter((node) => !node.closest('.chat-rich-input'));
      expect(transcriptPromptNodes).toHaveLength(0);
      expect(document.querySelector('.chat-error')).toBeNull();
      expect(screen.getByLabelText('Message').textContent).toContain('Rejected prompt text');
      expect(apiMock.sendMessageBackground).toHaveBeenCalledTimes(1);
    } finally {
      consoleError.mockRestore();
    }
  });

  it('shows an unrelated new request error even when an older persisted notice is present', async () => {
    const historicalNotice = makeDenialMessage('denial-message-old', 'req-old-1');
    const conversation = makeConversation('denial-historical', 'Prior assistant reply', {
      messages: [
        {
          role: 'user',
          content: 'Earlier question',
          timestamp: '2026-10-10T12:00:00.000Z',
          message_id: 'msg-earlier',
        },
        historicalNotice,
      ],
      last_denial_message_id: 'denial-message-old',
    });
    const serviceDetail = {
      code: 'service_unavailable',
      message: 'The model service is unavailable. Try again shortly.',
      reason: '',
      next_step: '',
      request_id: 'req-new-503',
    };
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow.mockResolvedValue(makeWindow(conversation));
    apiMock.sendMessageBackground.mockRejectedValueOnce(
      new ApiError(serviceDetail, 503, serviceDetail),
    );
    apiMock.getConversation.mockResolvedValueOnce(conversation);
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => undefined);

    try {
      renderChatPanel(
        <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
      );

      await userEvent.setup().type(await screen.findByLabelText('Message'), 'Unrelated prompt');
      await userEvent.setup().click(await screen.findByTitle('Send message'));

      await waitFor(() =>
        expect(apiMock.getConversation).toHaveBeenCalledWith(conversation.id, undefined),
      );
      expect(apiMock.sendMessageBackground).toHaveBeenCalledWith(
        conversation.id,
        'Unrelated prompt',
        undefined,
      );
      const error = await screen.findByText(serviceDetail.message);
      expect(error.closest('.chat-error')).not.toBeNull();
      expect(screen.getAllByRole('note', { name: 'Request blocked' })).toHaveLength(1);
      expect(screen.getByLabelText('Message').textContent).toContain('Unrelated prompt');
    } finally {
      consoleError.mockRestore();
    }
  });

  it('restores a rejected draft when the visible window omits older persisted user messages', async () => {
    const messages: ChatMessage[] = Array.from({ length: 50 }, (_, index) => ({
      role: index % 2 === 0 ? 'user' : 'assistant',
      content: `Historical message ${index}`,
      timestamp: `2026-10-10T11:${String(index).padStart(2, '0')}:00.000Z`,
      message_id: `historical-message-${index}`,
    }));
    const conversation = makeConversation('denial-long-window', '', { messages });
    const serviceDetail = {
      code: 'service_unavailable',
      message: 'The model service is unavailable. Try again shortly.',
      reason: '',
      next_step: '',
      request_id: 'req-long-window-503',
    };
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow.mockResolvedValue(
      makeWindow(conversation, {
        entries: [],
        nextCursor: 'older-history-remains',
        hasMore: true,
      }),
    );
    apiMock.sendMessageBackground.mockRejectedValueOnce(
      new ApiError(serviceDetail, 503, serviceDetail),
    );
    apiMock.getConversation.mockResolvedValueOnce(conversation);
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => undefined);

    try {
      renderChatPanel(
        <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
      );

      const composer = await screen.findByLabelText('Message');
      await userEvent.setup().type(composer, 'Rejected prompt in long history');
      await userEvent.setup().click(await screen.findByTitle('Send message'));

      const error = await screen.findByText(serviceDetail.message);
      expect(error.closest('.chat-error')).not.toBeNull();
      expect(composer.textContent).toContain('Rejected prompt in long history');
      expect(
        screen
          .queryAllByText('Rejected prompt in long history')
          .filter((node) => !node.closest('.chat-rich-input')),
      ).toHaveLength(0);
    } finally {
      consoleError.mockRestore();
    }
  });

  it('reconciles a real-shaped failed background completion to one persisted notice', async () => {
    const conversation = makeConversation('denial-background-reconnect', 'Prior assistant reply');
    const persistedUser: ChatMessage = {
      role: 'user',
      content: 'Accepted background prompt',
      timestamp: '2026-10-10T12:04:00.000Z',
      message_id: 'accepted-background-user',
    };
    const notice = makeDenialMessage('denial-message-background-1', 'req-background-1');
    const refreshed = {
      ...conversation,
      messages: [...conversation.messages, persistedUser, notice],
      last_denial_message_id: notice.message_id,
    };
    const refusal = makeDenialDetail('req-background-1', notice.message_id);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow.mockResolvedValue(makeWindow(conversation));
    apiMock.getConversation.mockResolvedValueOnce(refreshed);
    apiMock.streamChatTask.mockImplementationOnce(() =>
      (async function* () {
        yield {
          type: 'completion',
          completed: true,
          status: 'failed',
          error: denialReason,
          ...refusal,
          refusal,
        };
      })(),
    );

    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );

    await userEvent
      .setup()
      .type(await screen.findByLabelText('Message'), 'Accepted background prompt');
    await userEvent.setup().click(await screen.findByTitle('Send message'));

    await waitFor(() =>
      expect(screen.getAllByRole('note', { name: 'Request blocked' })).toHaveLength(1),
    );
    expect(document.querySelector('.chat-error')).toBeNull();
  });

  it('retains the transient denial banner when the standalone completion refresh fails', async () => {
    const conversation = makeConversation('denial-background-refresh-failure', 'Prior reply');
    const refusal = makeDenialDetail('req-background-refresh-failure', 'denial-message-missing');
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow.mockResolvedValue(makeWindow(conversation));
    apiMock.getConversation.mockRejectedValueOnce(new Error('Window refresh unavailable'));
    apiMock.streamChatTask.mockImplementationOnce(() =>
      (async function* () {
        yield {
          type: 'completion',
          completed: true,
          status: 'failed',
          error: denialReason,
          ...refusal,
          refusal,
        };
      })(),
    );
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => undefined);

    try {
      renderChatPanel(
        <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
      );

      await userEvent.setup().type(await screen.findByLabelText('Message'), 'Accepted prompt');
      await userEvent.setup().click(await screen.findByTitle('Send message'));

      const error = await screen.findByText(denialReason);
      expect(error.closest('.chat-error')).not.toBeNull();
      expect(screen.queryByRole('note', { name: 'Request blocked' })).toBeNull();
    } finally {
      consoleError.mockRestore();
    }
  });

  it('lets a standalone conversation selected during a pending denial refresh start its own task stream', async () => {
    const original = makeConversation('denial-standalone-race-original', 'Original reply');
    const selected = makeConversation('denial-standalone-race-selected', 'Selected reply');
    const originalAfterDenial: Conversation = {
      ...original,
      messages: [
        ...original.messages,
        makeDenialMessage('denial-message-standalone-race', 'req-standalone-race'),
      ],
      last_denial_message_id: 'denial-message-standalone-race',
    };
    const refusal = makeDenialDetail('req-standalone-race', 'denial-message-standalone-race');
    let releaseDenialStream: (() => void) | undefined;
    let resolveOriginalRefresh: ((conversation: Conversation) => void) | undefined;
    apiMock.getConversationLatestExchange.mockImplementation((id: string) =>
      Promise.resolve(makeLatestExchange(id === original.id ? original : selected)),
    );
    apiMock.getConversation.mockImplementation((id: string) =>
      id === original.id
        ? new Promise<Conversation>((resolve) => (resolveOriginalRefresh = resolve))
        : Promise.resolve(selected),
    );
    apiMock.sendMessageBackground
      .mockResolvedValueOnce({ id: 'task-denied-original', status: 'running' })
      .mockResolvedValueOnce({ id: 'task-selected-after-denial', status: 'running' });
    apiMock.streamChatTask.mockImplementationOnce(() =>
      (async function* () {
        await new Promise<void>((resolve) => (releaseDenialStream = resolve));
        yield {
          type: 'completion',
          completed: true,
          status: 'failed',
          error: denialReason,
          ...refusal,
          refusal,
        };
      })(),
    );
    apiMock.streamChatTask.mockImplementationOnce(() =>
      (async function* () {
        yield {
          type: 'state',
          state: { content: 'Selected streaming text', events: [], version: 1 },
        };
        await new Promise(() => undefined);
      })(),
    );
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => undefined);

    try {
      const { rerender } = renderChatPanel(
        <ChatPanel currentUser={currentUser} initialConversationId={original.id} />,
      );
      expect(await screen.findByText('Original reply')).toBeDefined();
      const user = userEvent.setup();
      await user.type(await screen.findByLabelText('Message'), 'Prompt for original');
      await user.click(await screen.findByTitle('Send message'));
      await waitFor(() => expect(releaseDenialStream).toBeDefined());

      await act(async () => releaseDenialStream?.());
      await waitFor(() =>
        expect(apiMock.getConversation).toHaveBeenCalledWith(original.id, undefined),
      );

      rerender(
        <AvailableModelsProvider>
          <ChatPanel currentUser={currentUser} initialConversationId={selected.id} />
        </AvailableModelsProvider>,
      );
      expect(await screen.findByText('Selected reply')).toBeDefined();

      await act(async () => {
        resolveOriginalRefresh?.(originalAfterDenial);
        await new Promise((resolve) => setTimeout(resolve, 0));
      });
      expect(screen.getByText('Selected reply')).toBeDefined();
      expect(screen.queryByText('Original reply')).toBeNull();

      await user.type(screen.getByLabelText('Message'), 'Prompt for selected');
      await user.click(screen.getByTitle('Send message'));
      await waitFor(() =>
        expect(apiMock.streamChatTask).toHaveBeenCalledWith(
          'task-selected-after-denial',
          expect.anything(),
          expect.anything(),
          undefined,
        ),
      );
      expect(await screen.findByText('Selected streaming text')).toBeDefined();
    } finally {
      consoleError.mockRestore();
    }
  });

  it('keeps the newly selected conversation and its draft when a denied send for another conversation settles', async () => {
    const original = makeConversation('denial-race-original', 'Original reply', {
      workspace_id: 'ws-denial',
    });
    const other = makeConversation('denial-race-other', 'Other conversation reply', {
      workspace_id: 'ws-denial',
    });
    const originalAfterDenial: Conversation = {
      ...original,
      messages: [...original.messages, makeDenialMessage('denial-message-race-1', 'req-race-1')],
      last_denial_message_id: 'denial-message-race-1',
    };
    let rejectSend: ((reason: unknown) => void) | undefined;
    let resolveOriginalRefresh: ((conversation: Conversation) => void) | undefined;
    apiMock.sendMessageBackground.mockImplementationOnce(
      () => new Promise((_resolve, reject) => (rejectSend = reject)),
    );
    apiMock.getConversation.mockImplementation((id: string) =>
      id === original.id
        ? new Promise<Conversation>((resolve) => (resolveOriginalRefresh = resolve))
        : Promise.resolve(other),
    );
    const stateFor = (selectedId: string): WorkspaceChatStateResponse => ({
      ...makeWorkspaceChatState(selectedId === original.id ? original : other),
      conversations: [original, other],
      selected_conversation_id: selectedId,
      active_task: null,
    });
    const renderFor = (selectedId: string) => (
      <AvailableModelsProvider>
        <ChatPanel
          currentUser={currentUser}
          workspaceId="ws-denial"
          workspaceChatState={stateFor(selectedId)}
          workspaceAvailableTools={[]}
          workspaceSelectedToolIds={[]}
          embedded
        />
      </AvailableModelsProvider>
    );
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => undefined);

    try {
      const { rerender } = renderChatPanel(renderFor(original.id));
      const user = userEvent.setup();
      await user.type(await screen.findByLabelText('Message'), 'Prompt for original');
      await user.click(await screen.findByTitle('Send message'));
      await waitFor(() => expect(rejectSend).toBeDefined());

      rerender(renderFor(other.id));
      expect(await screen.findByText('Other conversation reply')).toBeDefined();
      await user.type(screen.getByLabelText('Message'), 'Draft for other');

      await act(async () =>
        rejectSend?.(
          new ApiError(
            makeDenialDetail('req-race-1', 'denial-message-race-1'),
            403,
            makeDenialDetail('req-race-1', 'denial-message-race-1'),
          ),
        ),
      );

      await waitFor(() =>
        expect(apiMock.getConversation).toHaveBeenCalledWith(original.id, 'ws-denial'),
      );
      await act(async () => {
        resolveOriginalRefresh?.(originalAfterDenial);
        await new Promise((resolve) => setTimeout(resolve, 0));
      });

      expect(screen.getByText('Other conversation reply')).toBeDefined();
      expect(screen.queryByText('Original reply')).toBeNull();
      expect(screen.queryByRole('note', { name: 'Request blocked' })).toBeNull();
      expect(screen.getByLabelText('Message').textContent).toContain('Draft for other');
      expect(screen.getByLabelText('Message').textContent).not.toContain('Prompt for original');

      apiMock.sendMessageBackground.mockResolvedValueOnce({
        id: 'task-other-after-denial',
        status: 'running',
      });
      await user.click(screen.getByTitle('Send message'));
      await waitFor(() =>
        expect(apiMock.sendMessageBackground).toHaveBeenLastCalledWith(
          other.id,
          'Draft for other',
          'ws-denial',
        ),
      );
    } finally {
      consoleError.mockRestore();
    }
  });

  it('acknowledges the latest standalone denial only after its rendered notice enters a visible viewport', async () => {
    const notice = makeDenialMessage('denial-message-unread-1', 'req-unread-1');
    const conversation = makeConversation('denial-unread-hidden', 'Prior reply', {
      messages: [
        {
          role: 'user',
          content: 'Blocked question',
          timestamp: '2026-10-10T12:00:00.000Z',
          message_id: 'msg-unread-user',
        },
        notice,
      ],
      last_denial_message_id: 'denial-message-unread-1',
    });
    const summary = makeSummary(conversation.id, 'Blocked request chat', {
      last_denial_message_id: 'denial-message-unread-1',
    });
    apiMock.listConversationSummaries.mockResolvedValue([summary]);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow.mockResolvedValue(makeWindow(conversation));
    const setItem = vi.mocked(localStorage.setItem);
    setItem.mockClear();

    Object.defineProperty(document, 'visibilityState', { configurable: true, value: 'hidden' });
    try {
      renderChatPanel(
        <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
      );

      expect(await screen.findByRole('note', { name: 'Request blocked' })).toBeDefined();
      await waitFor(() =>
        expect(
          document.querySelector('.chat-conversation-item .chat-denial-unseen-badge'),
        ).not.toBeNull(),
      );
      expect(setItem).not.toHaveBeenCalledWith(
        expect.stringContaining('ragtime:denial-notices:v1:'),
        expect.anything(),
      );

      const renderedNotice = screen.getByRole('note', { name: 'Request blocked' });
      await waitFor(() =>
        expect(
          IntersectionObserverMock.instances.some((observer) =>
            observer.observed.has(renderedNotice),
          ),
        ).toBe(true),
      );
      await act(async () => IntersectionObserverMock.trigger(renderedNotice, false));
      expect(setItem).not.toHaveBeenCalledWith(
        expect.stringContaining('ragtime:denial-notices:v1:'),
        expect.anything(),
      );

      Object.defineProperty(document, 'visibilityState', { configurable: true, value: 'visible' });
      document.dispatchEvent(new Event('visibilitychange'));
      expect(setItem).not.toHaveBeenCalledWith(
        expect.stringContaining('ragtime:denial-notices:v1:'),
        expect.anything(),
      );

      await act(async () => IntersectionObserverMock.trigger(renderedNotice, true));

      await waitFor(() =>
        expect(setItem).toHaveBeenCalledWith(
          expect.stringContaining('ragtime:denial-notices:v1:'),
          expect.stringContaining('denial-message-unread-1'),
        ),
      );
      await waitFor(() =>
        expect(
          document.querySelector('.chat-conversation-item .chat-denial-unseen-badge'),
        ).toBeNull(),
      );
    } finally {
      delete (document as unknown as { visibilityState?: string }).visibilityState;
    }
  });

  it('ignores a queued denial visibility callback after selecting another conversation', async () => {
    const notice = makeDenialMessage('denial-message-stale-1', 'req-stale-1');
    const original = makeConversation('denial-visibility-original', 'Original reply', {
      workspace_id: 'ws-denial-visibility',
      messages: [notice],
      last_denial_message_id: 'denial-message-stale-1',
    });
    const other = makeConversation('denial-visibility-other', 'Other reply', {
      workspace_id: 'ws-denial-visibility',
    });
    const stateFor = (conversation: Conversation): WorkspaceChatStateResponse => ({
      ...makeWorkspaceChatState(conversation),
      conversations: [original, other],
      selected_conversation_id: conversation.id,
      active_task: null,
    });
    const renderFor = (conversation: Conversation) => (
      <AvailableModelsProvider>
        <ChatPanel
          currentUser={currentUser}
          workspaceId="ws-denial-visibility"
          workspaceChatState={stateFor(conversation)}
          workspaceAvailableTools={[]}
          workspaceSelectedToolIds={[]}
          embedded
        />
      </AvailableModelsProvider>
    );

    const { rerender } = renderChatPanel(renderFor(original));
    const renderedNotice = await screen.findByRole('note', { name: 'Request blocked' });
    let staleObserver: IntersectionObserverMock | undefined;
    await waitFor(() => {
      staleObserver = IntersectionObserverMock.instances.find((observer) =>
        observer.observed.has(renderedNotice),
      );
      expect(staleObserver).toBeDefined();
    });

    rerender(renderFor(other));
    expect(await screen.findByText('Other reply')).toBeDefined();
    const setItem = vi.mocked(localStorage.setItem);
    setItem.mockClear();

    await act(async () => {
      staleObserver?.callback(
        [{ target: renderedNotice, isIntersecting: true } as unknown as IntersectionObserverEntry],
        staleObserver as unknown as IntersectionObserver,
      );
    });

    expect(setItem).not.toHaveBeenCalledWith(
      expect.stringContaining('ragtime:denial-notices:v1:'),
      expect.anything(),
    );
  });
});

describe('ChatPanel branch navigation', () => {
  const branchPoint = {
    branch_point_index: 0,
    branches: [
      {
        id: 'branch-a',
        conversation_id: 'conversation-branches',
        branch_point_index: 0,
        branch_kind: 'edit' as const,
        message_count: 2,
        created_at: '2026-09-11T12:00:00.000Z',
      },
      {
        id: 'branch-current',
        conversation_id: 'conversation-branches',
        branch_point_index: 0,
        branch_kind: null,
        message_count: 2,
        created_at: '2026-09-11T12:00:01.000Z',
      },
      {
        id: 'branch-b',
        conversation_id: 'conversation-branches',
        branch_point_index: 0,
        branch_kind: 'replay' as const,
        message_count: 2,
        created_at: '2026-09-11T12:00:02.000Z',
      },
    ],
  };

  it('renders an explicit live Current option and blocks switching during generation', async () => {
    apiMock.getConversationBranchPoints.mockResolvedValue([branchPoint]);
    const conversation = makeConversation('conversation-branches', 'Reply', {
      workspace_id: 'ws-1',
      active_task_id: 'running-task',
      active_branch_id: null,
    });
    apiMock.getConversation.mockResolvedValue(conversation);

    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-1"
        workspaceChatState={makeWorkspaceChatState(conversation)}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
        embedded
      />,
    );

    await waitFor(() => expect(screen.getByText('4/4')).toBeDefined());
    expect(screen.getByRole('button', { name: 'Previous branch' }).hasAttribute('disabled')).toBe(
      true,
    );
    expect(screen.getByRole('button', { name: 'Next branch' }).hasAttribute('disabled')).toBe(true);
  });

  it('keeps the release option reachable for a legacy branch without saved Current', async () => {
    apiMock.getConversationBranchPoints.mockResolvedValue([
      { ...branchPoint, branches: [branchPoint.branches[0]] },
    ]);
    const conversation = makeConversation('conversation-branches', 'Legacy reply', {
      workspace_id: 'ws-1',
      active_branch_id: 'branch-a',
    });
    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-1"
        workspaceChatState={{ ...makeWorkspaceChatState(conversation), active_task: null }}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
        embedded
      />,
    );
    await waitFor(() => expect(screen.getByText('1/2')).toBeDefined());
    expect(screen.getByRole('button', { name: 'Next branch' }).hasAttribute('disabled')).toBe(
      false,
    );
  });

  it('commits a delayed switch after an intervening same-conversation refresh', async () => {
    apiMock.getConversationBranchPoints.mockResolvedValue([branchPoint]);
    let resolveSwitch: ((conversation: Conversation) => void) | undefined;
    apiMock.switchConversationBranch.mockImplementation(
      () => new Promise<Conversation>((resolve) => (resolveSwitch = resolve)),
    );
    const conversation = makeConversation('conversation-branches', 'Current reply', {
      workspace_id: 'ws-1',
      active_branch_id: 'branch-current',
      updated_at: '2026-09-11T12:00:01.000Z',
    });
    const { rerender } = renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-1"
        workspaceChatState={{ ...makeWorkspaceChatState(conversation), active_task: null }}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
        embedded
      />,
    );

    await waitFor(() => expect(screen.getByText('2/3')).toBeDefined());
    fireEvent.click(screen.getByRole('button', { name: 'Previous branch' }));
    expect(apiMock.switchConversationBranch).toHaveBeenCalledTimes(1);

    rerender(
      <AvailableModelsProvider>
        <ChatPanel
          currentUser={currentUser}
          workspaceId="ws-1"
          workspaceChatState={{
            ...makeWorkspaceChatState({ ...conversation, title: 'Refreshed title' }),
            active_task: null,
          }}
          workspaceAvailableTools={[]}
          workspaceSelectedToolIds={[]}
          embedded
        />
      </AvailableModelsProvider>,
    );
    resolveSwitch?.(
      makeConversation('conversation-branches', 'Switched branch reply', {
        workspace_id: 'ws-1',
        active_branch_id: 'branch-a',
        updated_at: '2026-09-11T12:00:02.000Z',
      }),
    );

    await waitFor(() => expect(screen.getByText('Switched branch reply')).toBeDefined());
  });

  it('sends only one request for rapid repeated branch clicks', async () => {
    apiMock.getConversationBranchPoints.mockResolvedValue([branchPoint]);
    apiMock.switchConversationBranch.mockReturnValue(new Promise(() => undefined));
    const conversation = makeConversation('conversation-branches', 'Current reply', {
      workspace_id: 'ws-1',
      active_branch_id: 'branch-current',
    });
    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-1"
        workspaceChatState={{ ...makeWorkspaceChatState(conversation), active_task: null }}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
        embedded
      />,
    );

    await waitFor(() => expect(screen.getByText('2/3')).toBeDefined());
    const previous = screen.getByRole('button', { name: 'Previous branch' });
    fireEvent.click(previous);
    fireEvent.click(previous);
    expect(apiMock.switchConversationBranch).toHaveBeenCalledTimes(1);
  });

  it('keeps the displayed branch unchanged when a switch fails', async () => {
    apiMock.getConversationBranchPoints.mockResolvedValue([branchPoint]);
    apiMock.switchConversationBranch.mockRejectedValue(new Error('Branch switch failed'));
    const conversation = makeConversation('conversation-branches', 'Current reply', {
      workspace_id: 'ws-1',
      active_branch_id: 'branch-current',
    });
    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-1"
        workspaceChatState={{ ...makeWorkspaceChatState(conversation), active_task: null }}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
        embedded
      />,
    );

    await waitFor(() => expect(screen.getByText('2/3')).toBeDefined());
    fireEvent.click(screen.getByRole('button', { name: 'Previous branch' }));
    await waitFor(() => expect(screen.getByText('Branch switch failed')).toBeDefined());
    expect(screen.getByText('Current reply')).toBeDefined();
    expect(screen.getByText('2/3')).toBeDefined();
  });

  it('drops a delayed switch after leaving and returning to the conversation', async () => {
    apiMock.getConversationBranchPoints.mockResolvedValue([branchPoint]);
    let resolveSwitch: ((conversation: Conversation) => void) | undefined;
    apiMock.switchConversationBranch.mockImplementation(
      () => new Promise<Conversation>((resolve) => (resolveSwitch = resolve)),
    );
    const conversation = makeConversation('conversation-branches', 'Current reply', {
      workspace_id: 'ws-1',
      active_branch_id: 'branch-current',
    });
    const otherConversation = makeConversation('conversation-other', 'Other reply', {
      workspace_id: 'ws-1',
    });
    const stateFor = (selectedConversationId: string): WorkspaceChatStateResponse => ({
      ...makeWorkspaceChatState(conversation),
      conversations: [conversation, otherConversation],
      selected_conversation_id: selectedConversationId,
      active_task: null,
    });
    const { rerender } = renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-1"
        workspaceChatState={stateFor(conversation.id)}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
        embedded
      />,
    );

    await waitFor(() => expect(screen.getByText('2/3')).toBeDefined());
    fireEvent.click(screen.getByRole('button', { name: 'Previous branch' }));
    rerender(
      <AvailableModelsProvider>
        <ChatPanel
          currentUser={currentUser}
          workspaceId="ws-1"
          workspaceChatState={stateFor(otherConversation.id)}
          workspaceAvailableTools={[]}
          workspaceSelectedToolIds={[]}
          embedded
        />
      </AvailableModelsProvider>,
    );
    await waitFor(() => expect(screen.getByText('Other reply')).toBeDefined());
    rerender(
      <AvailableModelsProvider>
        <ChatPanel
          currentUser={currentUser}
          workspaceId="ws-1"
          workspaceChatState={stateFor(conversation.id)}
          workspaceAvailableTools={[]}
          workspaceSelectedToolIds={[]}
          embedded
        />
      </AvailableModelsProvider>,
    );
    await waitFor(() => expect(screen.getByText('Current reply')).toBeDefined());
    resolveSwitch?.(
      makeConversation('conversation-branches', 'Late switched reply', {
        workspace_id: 'ws-1',
        active_branch_id: 'branch-a',
      }),
    );

    await waitFor(() => expect(screen.queryByText('Late switched reply')).toBeNull());
    expect(screen.getByText('Current reply')).toBeDefined();
  });
});

function renderChatPanel(ui: ReactElement) {
  return render(<AvailableModelsProvider>{ui}</AvailableModelsProvider>);
}

it('places desktop tools beside the expand button and opens management actions', async () => {
  const conversation = makeConversation('desktop-tools', 'Reply');
  apiMock.listConversationSummaries.mockResolvedValue([]);
  apiMock.getConversationLatestExchange.mockResolvedValue(makeWindow(conversation));
  apiMock.getConversationMessageWindow.mockResolvedValue(makeWindow(conversation));
  const fetchTools = vi.spyOn(clientModule, 'apiFetch').mockResolvedValue(
    Response.json({
      options: { 'folder:one': 'Local folder' },
      selected: [],
    }),
  );
  const openTools = vi.fn();
  const openFolders = vi.fn();
  const { container } = renderChatPanel(
    <ChatPanel
      currentUser={currentUser}
      desktop
      personalOnly
      initialConversationId={conversation.id}
      onOpenDesktopTools={openTools}
      onOpenDesktopIndexer={openFolders}
    />,
  );
  try {
    await waitFor(() =>
      expect(fetchTools).toHaveBeenCalledWith('/desktop/tools/desktop-tools', expect.anything()),
    );
    const expand = container.querySelector('.chat-composer-expand-btn');
    const picker = expand?.nextElementSibling?.querySelector('button');
    expect(picker?.querySelector('.lucide-wrench')).toBeTruthy();
    expect(container.querySelector('#chat-composer-tools-trigger')).toBe(picker);
    expect(container.querySelector('#chat-header-tools-trigger')).toBeNull();
    expect(picker?.textContent).toBe('');
    expect(container.querySelector('.chat-header-actions .lucide-wrench')).toBeNull();
    fireEvent.click(picker!);
    await screen.findByText('Local folder');
    const dialog = screen.getByRole('dialog', { name: 'Tools for this chat' });
    expect(dialog.querySelector('.userspace-tool-dropdown-title')).toBeNull();
    expect(dialog.querySelector('[data-tool-selector-subtitle]')).toBeNull();
    expect(dialog.textContent).not.toContain('Tools for this chat');
    expect(dialog.textContent).not.toContain('Inputs & results');
    expect(dialog.textContent).not.toContain('Show tool calls');
    expect(screen.getByText('Local folder')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Manage tools' }));
    fireEvent.click(picker!);
    fireEvent.click(await screen.findByRole('button', { name: 'Manage folders' }));
    expect(openTools).toHaveBeenCalledOnce();
    expect(openFolders).toHaveBeenCalledOnce();
  } finally {
    fetchTools.mockRestore();
  }
});

it.each(['online', 'offline', 'auth_expired'] as const)(
  'shows the desktop server notice for %s servers',
  async (state) => {
    const conversation = makeConversation(`desktop-server-${state}`, 'Reply');
    apiMock.listConversationSummaries.mockResolvedValue([]);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeWindow(conversation));
    apiMock.getConversationMessageWindow.mockResolvedValue(makeWindow(conversation));
    const fetchTools = vi.spyOn(clientModule, 'apiFetch').mockResolvedValue(
      Response.json({
        selected: [],
        paired_servers: [
          { id: 'server', host: 'example.test', origin: 'https://example.test', state },
        ],
      }),
    );
    try {
      renderChatPanel(
        <ChatPanel
          currentUser={currentUser}
          desktop
          personalOnly
          initialConversationId={conversation.id}
        />,
      );
      await waitFor(() => expect(fetchTools).toHaveBeenCalled());
      await waitFor(() =>
        expect(
          document.getElementById('chat-composer-tools-trigger')?.hasAttribute('disabled'),
        ).toBe(false),
      );
      fireEvent.click(document.getElementById('chat-composer-tools-trigger')!);
      await waitFor(() =>
        expect(document.querySelector('[data-tool-selector-subtitle]')?.textContent).toContain(
          'Server tools send inputs to example.test.',
        ),
      );
      const notice = document.querySelector('[data-tool-selector-subtitle]')!;
      expect(notice.textContent).not.toContain('also');
      expect(notice.querySelector('[role="alert"]')).toBeNull();
      expect(notice.children).toHaveLength(state === 'online' ? 1 : 2);
      expect(Boolean(notice.querySelector('[data-paired-server-recovery]'))).toBe(
        state !== 'online',
      );
    } finally {
      fetchTools.mockRestore();
    }
  },
);

it('shows only the desktop tool loading error and retry action', async () => {
  const conversation = makeConversation('desktop-tools-error', 'Reply');
  apiMock.listConversationSummaries.mockResolvedValue([]);
  apiMock.getConversationLatestExchange.mockResolvedValue(makeWindow(conversation));
  apiMock.getConversationMessageWindow.mockResolvedValue(makeWindow(conversation));
  const fetchTools = vi.spyOn(clientModule, 'apiFetch').mockRejectedValue(new Error('offline'));
  try {
    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        desktop
        personalOnly
        initialConversationId={conversation.id}
      />,
    );
    await waitFor(() =>
      expect(
        document.getElementById('chat-composer-tools-trigger')?.getAttribute('title'),
      ).toContain('could not load tools'),
    );
    fireEvent.click(document.getElementById('chat-composer-tools-trigger')!);
    const notice = document.querySelector('[data-tool-selector-subtitle]')!;
    expect(notice.children).toHaveLength(1);
    expect(notice.querySelector('[role="alert"]')?.textContent).toContain('Could not load tools');
    expect(notice.querySelector('button')?.textContent).toBe('Retry');
    expect(notice.querySelector('.paired-server-host')).toBeNull();
    expect(notice.querySelector('[data-paired-server-recovery]')).toBeNull();
  } finally {
    fetchTools.mockRestore();
  }
});

it('renders tool calls despite a legacy hidden-tool-calls preference', async () => {
  localStorage.setItem('chat-show-tool-calls', 'false');
  const conversation = makeConversation('legacy-tool-preference', 'Reply');
  conversation.messages[1].events = [
    { type: 'tool', channel: 'commentary', tool: 'legacy_test_tool', input: {}, output: 'done' },
  ];
  apiMock.listConversationSummaries.mockResolvedValue([]);
  apiMock.getConversationLatestExchange.mockResolvedValue(makeWindow(conversation));
  apiMock.getConversationMessageWindow.mockResolvedValue(makeWindow(conversation));
  try {
    renderChatPanel(
      <ChatPanel currentUser={currentUser} personalOnly initialConversationId={conversation.id} />,
    );
    expect(await screen.findByText('legacy_test_tool')).toBeTruthy();
  } finally {
    localStorage.removeItem('chat-show-tool-calls');
  }
});

it('saves desktop selections and write grants and refreshes an MCP conflict', async () => {
  const catalog = [
    { id: 'toolconfig:one', name: 'Database', tool_type: 'postgres', allow_write: true },
    { id: 'mcp:server:tool', name: 'Remote', tool_type: 'mcp', group_id: 'remote' },
  ];
  const initial = {
    catalog,
    groups: [{ id: 'remote', name: 'Remote' }],
    selected: [],
    write_ids: [],
    mcp_revision: 1,
  };
  const fetchTools = vi
    .spyOn(clientModule, 'apiFetch')
    .mockResolvedValueOnce(Response.json(initial))
    .mockResolvedValueOnce(Response.json({ ...initial, selected: ['toolconfig:one'] }))
    .mockResolvedValueOnce(
      Response.json({ ...initial, selected: ['toolconfig:one'], write_ids: ['toolconfig:one'] }),
    )
    .mockResolvedValueOnce(
      Response.json(
        { detail: { ...initial, selected: ['toolconfig:one'], mcp_revision: 2 } },
        { status: 409 },
      ),
    );
  try {
    const { result } = renderHook(() => useDesktopChatTools('chat/id'));
    await waitFor(() => expect(result.current.availableTools).toHaveLength(2));
    act(() =>
      result.current.handleSelectionChange({
        mode: 'custom',
        toolIds: ['toolconfig:one'],
        toolGroupIds: [],
      }),
    );
    await waitFor(() => expect(result.current.selectedToolIds.has('toolconfig:one')).toBe(true));
    act(() => result.current.getToolMenuItems(catalog[0])[0].onChange());
    await waitFor(() => expect(result.current.writableToolIds.has('toolconfig:one')).toBe(true));
    act(() =>
      result.current.handleSelectionChange({
        mode: 'custom',
        toolIds: ['toolconfig:one'],
        toolGroupIds: ['remote'],
      }),
    );
    await waitFor(() =>
      expect(result.current.error).toBe('Available MCP tools changed. Review and choose again.'),
    );
    const [, options] = fetchTools.mock.calls[3];
    expect(JSON.parse(String(options?.body))).toEqual({
      ids: ['toolconfig:one', 'mcp:server:tool'],
      write_ids: ['toolconfig:one'],
      mcp_revision: 1,
    });
    expect(result.current.writableToolIds.size).toBe(0);
    expect(fetchTools.mock.calls[0][0]).toBe('/desktop/tools/chat%2Fid');
  } finally {
    fetchTools.mockRestore();
  }
});

function StandaloneShareHarness({
  embedded = false,
  onOpenShareModal,
  sharingEnabled = true,
}: {
  embedded?: boolean;
  onOpenShareModal: () => void;
  sharingEnabled?: boolean;
}) {
  const [activeConversationId, setActiveConversationId] = useState<string | null>(null);

  return (
    <ChatPanel
      currentUser={currentUser}
      embedded={embedded}
      canShareConversation={sharingEnabled && Boolean(activeConversationId)}
      onActiveConversationChange={setActiveConversationId}
      onOpenShareModal={onOpenShareModal}
    />
  );
}

function setChatLayoutCookie(userId: string, layout: Record<string, unknown>) {
  document.cookie = `${encodeURIComponent(`chat_layout_${userId}`)}=${encodeURIComponent(JSON.stringify(layout))}; path=/`;
}

function getChatLayoutCookie(userId: string): Record<string, unknown> | null {
  const name = `${encodeURIComponent(`chat_layout_${userId}`)}=`;
  const entry = document.cookie
    .split(';')
    .map((part) => part.trim())
    .find((part) => part.startsWith(name));
  return entry
    ? (JSON.parse(decodeURIComponent(entry.slice(name.length))) as Record<string, unknown>)
    : null;
}

describe('ChatPanel replay', () => {
  const makeReplayTask = (conversationId: string, id: string) => ({
    id,
    conversation_id: conversationId,
    status: 'running',
    user_message: 'Replay message',
    streaming_state: null,
    response_content: null,
    error_message: null,
    created_at: new Date().toISOString(),
    started_at: new Date().toISOString(),
    completed_at: null,
    last_update_at: new Date().toISOString(),
  });

  it('atomically replays a user row once with serialized attachments and its user anchor', async () => {
    const content: ContentPart[] = [
      { type: 'text', text: 'Replay this attachment' },
      { type: 'file', filename: 'notes.txt', file_path: '/tmp/notes.txt' },
    ];
    const conversation = makeConversation('atomic-replay', 'Prior response', {
      messages: [
        {
          role: 'user',
          content,
          timestamp: '2026-09-30T12:00:00.000Z',
          message_id: 'replay-user',
        },
        {
          role: 'assistant',
          content: 'Prior response',
          timestamp: '2026-09-30T12:00:01.000Z',
          message_id: 'replay-assistant',
        },
      ],
    });
    let resolveReplay:
      | ((value: { conversation: Conversation; task: ReturnType<typeof makeReplayTask> }) => void)
      | undefined;
    apiMock.editResendConversationMessage.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          resolveReplay = resolve;
        }),
    );
    apiMock.getConversation.mockResolvedValueOnce(conversation).mockResolvedValueOnce(conversation);
    apiMock.getConversationLatestExchange.mockResolvedValueOnce(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow.mockResolvedValueOnce(makeWindow(conversation));

    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );

    const user = userEvent.setup();
    await user.type(await screen.findByLabelText('Message'), 'Do not send while replay is pending');
    const replay = (await screen.findAllByTitle('Replay from this message'))[0];
    // Both clicks land before React commits the disabled state, so only the
    // synchronous pending ref can reject the second request.
    act(() => {
      replay.click();
      replay.click();
    });

    await waitFor(() => expect(apiMock.editResendConversationMessage).toHaveBeenCalledTimes(1));
    expect(replay.getAttribute('title')).toBe('Replaying…');
    const send = screen.getByRole('button', { name: 'Send message' }) as HTMLButtonElement;
    expect(send.title).toBe('Starting replay…');
    fireEvent.click(send);
    expect(apiMock.sendMessageBackground).not.toHaveBeenCalled();
    expect(send.disabled).toBe(true);
    expect(
      screen
        .getAllByRole('button', { name: /Replay/ })
        .every((button) => (button as HTMLButtonElement).hasAttribute('disabled')),
    ).toBe(true);
    expect(
      screen
        .getAllByTitle('Edit and resend')
        .every((button) => (button as HTMLButtonElement).hasAttribute('disabled')),
    ).toBe(true);
    expect(
      screen
        .getAllByTitle(/Delete (message|reply)/)
        .every((button) => (button as HTMLButtonElement).hasAttribute('disabled')),
    ).toBe(true);
    expect(apiMock.editResendConversationMessage).toHaveBeenCalledWith(
      conversation.id,
      {
        message: JSON.stringify(content),
        from_message_index: 0,
        branch_kind: 'replay',
        auto_snapshot: false,
      },
      undefined,
    );
    expect(apiMock.createConversationBranch).not.toHaveBeenCalled();
    expect(apiMock.sendMessageBackground).not.toHaveBeenCalled();

    resolveReplay?.({
      conversation,
      task: makeReplayTask(conversation.id, 'task-atomic-replay'),
    });
    await waitFor(() =>
      expect(apiMock.streamChatTask).toHaveBeenCalledWith(
        'task-atomic-replay',
        0,
        expect.any(AbortSignal),
        undefined,
      ),
    );
    await waitFor(() => expect(apiMock.getConversation).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(screen.getAllByTitle('Replay from this message')).toHaveLength(2));
  });

  it('anchors an assistant-row replay to its preceding user message', async () => {
    const conversation = makeConversation('assistant-replay', 'Replay assistant response', {
      workspace_id: 'ws-replay',
    });
    apiMock.editResendConversationMessage.mockResolvedValueOnce({
      conversation,
      task: makeReplayTask(conversation.id, 'task-assistant-replay'),
    });
    apiMock.getConversation.mockResolvedValueOnce(conversation);

    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-replay"
        workspaceChatState={{ ...makeWorkspaceChatState(conversation), active_task: null }}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
        embedded
      />,
    );

    const replayButtons = await screen.findAllByTitle('Replay from this message');
    fireEvent.click(replayButtons[1]);

    await waitFor(() =>
      expect(apiMock.editResendConversationMessage).toHaveBeenCalledWith(
        conversation.id,
        {
          message: 'Do the work.',
          from_message_index: 0,
          branch_kind: 'replay',
          auto_snapshot: true,
        },
        'ws-replay',
      ),
    );
    expect(apiMock.createConversationBranch).not.toHaveBeenCalled();
    expect(apiMock.sendMessageBackground).not.toHaveBeenCalled();
    await waitFor(() =>
      expect(apiMock.streamChatTask).toHaveBeenCalledWith(
        'task-assistant-replay',
        0,
        expect.any(AbortSignal),
        'ws-replay',
      ),
    );
    await waitFor(() =>
      expect(apiMock.getConversation).toHaveBeenCalledWith(conversation.id, 'ws-replay'),
    );
    await waitFor(() => expect(screen.getAllByTitle('Replay from this message')).toHaveLength(2));
  });

  it('keeps a successful replay stream claimed when snapshot notification throws', async () => {
    const conversation = makeConversation('snapshot-callback-replay', 'Prior response', {
      workspace_id: 'ws-replay',
    });
    let releaseStream: (() => void) | undefined;
    const streamCompletion = new Promise<void>((resolve) => (releaseStream = resolve));
    let streamSignal: AbortSignal | undefined;
    apiMock.editResendConversationMessage.mockResolvedValueOnce({
      conversation: { ...conversation, active_task_id: 'task-snapshot-replay' },
      task: makeReplayTask(conversation.id, 'task-snapshot-replay'),
    });
    apiMock.streamChatTask.mockImplementationOnce(
      (_taskId: string, _version: number, signal: AbortSignal) => {
        streamSignal = signal;
        return (async function* () {
          await streamCompletion;
          yield { type: 'completion', completed: true, status: 'completed' };
        })();
      },
    );
    apiMock.getConversation.mockResolvedValueOnce(conversation);
    const onSnapshotsMaybeChanged = vi.fn(() => {
      throw new Error('Snapshot listener failed');
    });
    const consoleWarn = vi.spyOn(console, 'warn').mockImplementation(() => undefined);

    try {
      renderChatPanel(
        <ChatPanel
          currentUser={currentUser}
          workspaceId="ws-replay"
          workspaceChatState={{ ...makeWorkspaceChatState(conversation), active_task: null }}
          workspaceAvailableTools={[]}
          workspaceSelectedToolIds={[]}
          onSnapshotsMaybeChanged={onSnapshotsMaybeChanged}
          embedded
        />,
      );

      fireEvent.click((await screen.findAllByTitle('Replay from this message'))[0]);

      expect(await screen.findByTitle('Stop generating')).toBeDefined();
      expect(apiMock.streamChatTask).toHaveBeenCalledWith(
        'task-snapshot-replay',
        0,
        expect.any(AbortSignal),
        'ws-replay',
      );
      expect(onSnapshotsMaybeChanged).toHaveBeenCalled();
      expect(streamSignal?.aborted).toBe(false);
      expect(apiMock.getConversation).not.toHaveBeenCalled();
    } finally {
      await act(async () => releaseStream?.());
      await waitFor(() =>
        expect(apiMock.getConversation).toHaveBeenCalledWith(conversation.id, 'ws-replay'),
      );
      consoleWarn.mockRestore();
    }
  });

  it('does not adopt or stream an old replay claim after selecting another conversation', async () => {
    const original = makeConversation('pending-replay-old', 'Old conversation response', {
      workspace_id: 'ws-replay',
    });
    const selected = makeConversation('pending-replay-new', 'New selection remains visible', {
      workspace_id: 'ws-replay',
    });
    let resolveReplay:
      | ((value: { conversation: Conversation; task: ReturnType<typeof makeReplayTask> }) => void)
      | undefined;
    apiMock.editResendConversationMessage.mockImplementationOnce(
      () => new Promise((resolve) => (resolveReplay = resolve)),
    );
    const stateFor = (selectedId: string): WorkspaceChatStateResponse => ({
      ...makeWorkspaceChatState(selectedId === original.id ? original : selected),
      conversations: [original, selected],
      selected_conversation_id: selectedId,
      active_task: null,
    });

    const { rerender } = renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-replay"
        workspaceChatState={stateFor(original.id)}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
        embedded
      />,
    );
    fireEvent.click((await screen.findAllByTitle('Replay from this message'))[0]);
    await waitFor(() => expect(resolveReplay).toBeDefined());

    rerender(
      <AvailableModelsProvider>
        <ChatPanel
          currentUser={currentUser}
          workspaceId="ws-replay"
          workspaceChatState={stateFor(selected.id)}
          workspaceAvailableTools={[]}
          workspaceSelectedToolIds={[]}
          embedded
        />
      </AvailableModelsProvider>,
    );
    expect(await screen.findByText('New selection remains visible')).toBeDefined();

    resolveReplay?.({
      conversation: { ...original, active_task_id: 'task-old-replay' },
      task: makeReplayTask(original.id, 'task-old-replay'),
    });

    await waitFor(() => expect(apiMock.editResendConversationMessage).toHaveBeenCalledTimes(1));
    expect(screen.getByText('New selection remains visible')).toBeDefined();
    expect(screen.queryByText('Old conversation response')).toBeNull();
    expect(apiMock.streamChatTask).not.toHaveBeenCalledWith(
      'task-old-replay',
      expect.anything(),
      expect.anything(),
      expect.anything(),
    );
  });

  it('refreshes only the replay owner after rejection without clearing another selected stream', async () => {
    const original = makeConversation('rejected-replay-old', 'Old conversation response', {
      workspace_id: 'ws-replay',
    });
    const selected = makeConversation('rejected-replay-new', 'Current streamed conversation', {
      workspace_id: 'ws-replay',
      active_task_id: 'task-parent-1',
    });
    let rejectReplay: ((reason?: unknown) => void) | undefined;
    let releaseCurrentStream: (() => void) | undefined;
    let currentStreamSignal: AbortSignal | undefined;
    const currentStreamCompletion = new Promise<void>(
      (resolve) => (releaseCurrentStream = resolve),
    );
    apiMock.editResendConversationMessage.mockImplementationOnce(
      () => new Promise((_resolve, reject) => (rejectReplay = reject)),
    );
    apiMock.streamChatTask.mockImplementationOnce(
      (_taskId: string, _version: number, signal: AbortSignal) => {
        currentStreamSignal = signal;
        return (async function* () {
          await currentStreamCompletion;
          yield { type: 'completion', completed: true, status: 'completed' };
        })();
      },
    );
    apiMock.getConversation.mockImplementation((id: string) =>
      Promise.resolve(id === original.id ? original : selected),
    );
    const stateFor = (
      selectedId: string,
      activeTask: WorkspaceChatStateResponse['active_task'],
    ): WorkspaceChatStateResponse => ({
      ...makeWorkspaceChatState(selectedId === original.id ? original : selected),
      conversations: [original, selected],
      selected_conversation_id: selectedId,
      active_task: activeTask,
    });

    const { rerender } = renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-replay"
        workspaceChatState={stateFor(original.id, null)}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
        embedded
      />,
    );
    fireEvent.click((await screen.findAllByTitle('Replay from this message'))[0]);
    await waitFor(() => expect(rejectReplay).toBeDefined());

    const selectedState = makeWorkspaceChatState(selected);
    rerender(
      <AvailableModelsProvider>
        <ChatPanel
          currentUser={currentUser}
          workspaceId="ws-replay"
          workspaceChatState={stateFor(selected.id, selectedState.active_task)}
          workspaceAvailableTools={[]}
          workspaceSelectedToolIds={[]}
          embedded
        />
      </AvailableModelsProvider>,
    );
    await waitFor(() =>
      expect(apiMock.streamChatTask).toHaveBeenCalledWith(
        'task-parent-1',
        0,
        expect.any(AbortSignal),
        'ws-replay',
      ),
    );

    rejectReplay?.(new Error('Replay request rejected'));

    await waitFor(() =>
      expect(apiMock.getConversation).toHaveBeenCalledWith(original.id, 'ws-replay'),
    );
    expect(screen.getByText('Current streamed conversation')).toBeDefined();
    expect(screen.queryByText('Replay request rejected')).toBeNull();
    expect(screen.getByTitle('Stop generating')).toBeDefined();
    expect(currentStreamSignal?.aborted).toBe(false);
    expect(apiMock.getConversation).not.toHaveBeenCalledWith(selected.id, 'ws-replay');

    await act(async () => releaseCurrentStream?.());
    await waitFor(() =>
      expect(apiMock.getConversation).toHaveBeenCalledWith(selected.id, 'ws-replay'),
    );
  });

  it('clears replay pending state when full transcript hydration rejects', async () => {
    const conversation = makeConversation('replay-full-rejection', 'Partial response');
    apiMock.getConversationLatestExchange.mockResolvedValueOnce(makeWindow(conversation));
    apiMock.getConversationMessageWindow.mockResolvedValueOnce(makeWindow(conversation));
    apiMock.getConversation.mockRejectedValueOnce(new Error('Full transcript unavailable'));

    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );

    fireEvent.click((await screen.findAllByTitle('Replay from this message'))[0]);

    expect(await screen.findByText('Full transcript unavailable')).toBeDefined();
    expect(apiMock.editResendConversationMessage).not.toHaveBeenCalled();
    await waitFor(() =>
      expect(screen.getAllByTitle('Replay from this message')[0].hasAttribute('disabled')).toBe(
        false,
      ),
    );
  });

  it('keeps the committed replay and refreshes after its task stream rejects', async () => {
    const original = makeConversation('committed-replay', 'Prior response', {
      workspace_id: 'ws-replay',
    });
    const committed = makeConversation('committed-replay', 'Committed replay response', {
      workspace_id: 'ws-replay',
      active_task_id: null,
    });
    apiMock.editResendConversationMessage.mockResolvedValueOnce({
      conversation: { ...original, active_task_id: 'task-committed-replay' },
      task: makeReplayTask(original.id, 'task-committed-replay'),
    });
    apiMock.streamChatTask.mockImplementationOnce(() =>
      (async function* () {
        yield await Promise.reject(new Error('Replay stream disconnected'));
      })(),
    );
    apiMock.getConversation.mockResolvedValueOnce(committed);
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => undefined);

    try {
      renderChatPanel(
        <ChatPanel
          currentUser={currentUser}
          workspaceId="ws-replay"
          workspaceChatState={{ ...makeWorkspaceChatState(original), active_task: null }}
          workspaceAvailableTools={[]}
          workspaceSelectedToolIds={[]}
          embedded
        />,
      );

      fireEvent.click((await screen.findAllByTitle('Replay from this message'))[0]);

      expect(await screen.findByText('Committed replay response')).toBeDefined();
      expect(apiMock.editResendConversationMessage).toHaveBeenCalledTimes(1);
      expect(apiMock.getConversation).toHaveBeenCalledWith(original.id, 'ws-replay');
      expect(apiMock.createConversationBranch).not.toHaveBeenCalled();
      expect(apiMock.sendMessageBackground).not.toHaveBeenCalled();
    } finally {
      consoleError.mockRestore();
    }
  });
});

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
  resetMutableChatApiMocks();
  receivedConversationSharesMock.mockReturnValue({
    shares: [],
    loading: false,
    error: null,
    refresh: vi.fn().mockResolvedValue(undefined),
  });
  document.cookie
    .split(';')
    .map((entry) => entry.trim())
    .filter(Boolean)
    .forEach((entry) => {
      const separatorIndex = entry.indexOf('=');
      const key = separatorIndex >= 0 ? entry.slice(0, separatorIndex) : entry;
      document.cookie = `${key}=; expires=Thu, 01 Jan 1970 00:00:00 GMT; path=/`;
    });
  window.HTMLElement.prototype.scrollIntoView = defaultPrototypeScrollIntoView;
  window.HTMLElement.prototype.scrollTo = defaultPrototypeScrollTo;
  window.requestAnimationFrame = originalRequestAnimationFrame;
  window.cancelAnimationFrame = originalCancelAnimationFrame;
  MockEventSource.reset();
  ResizeObserverMock.reset();
  IntersectionObserverMock.reset();
  localStorageValues.clear();
  invalidateDenialNoticeSeen();
});

describe('ChatPanel standalone first-paint loading', () => {
  it('names the paste shortcut of the host, and Ctrl+V when none is given', async () => {
    const chat = makeConversation('paste', 'Prior answer');
    apiMock.listConversationSummaries.mockResolvedValue([]);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeWindow(chat));
    const panel = (shortcut?: string) => (
      <AvailableModelsProvider>
        <ChatPanel
          currentUser={currentUser}
          initialConversationId={chat.id}
          pasteShortcut={shortcut}
        />
      </AvailableModelsProvider>
    );
    const view = render(panel('⌘V'));
    await screen.findByLabelText('Message');
    expect(view.container.innerHTML).toContain('paste files/images (⌘V)...');
    view.rerender(panel());
    expect(view.container.innerHTML).toContain('paste files/images (Ctrl+V)...');
  });

  it('dismisses desktop floating artifact state when the profile unmounts', async () => {
    const chat = makeConversation('artifact', 'Prior answer');
    apiMock.listConversationSummaries.mockResolvedValue([]);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeWindow(chat));
    const view = render(
      <AvailableModelsProvider>
        <ChatPanel
          currentUser={currentUser}
          personalOnly
          initialConversationId={chat.id}
          desktopLaunchId="first"
        />
      </AvailableModelsProvider>,
    );
    await screen.findByLabelText('Message');
    try {
      act(() =>
        openModelArtifactModal({
          id: 'a'.repeat(32),
          kind: 'preview',
          format: 'png',
          file_name: 'part.png',
          size_bytes: 1,
          expires_at: '2099-01-01T00:00:00Z',
          content_url: '/image',
          page_url: '/page',
        }),
      );
      expect(screen.getByRole('dialog')).toBeDefined();
      view.unmount();
      render(<ModelArtifactModalProbe />);
      expect(screen.getByTestId('model-artifact-modal-probe').textContent).toBe('');
    } finally {
      act(() => closeModelArtifactModal());
    }
  });

  it.each(['attachment', 'screenshot'])(
    'dismisses desktop floating %s on suspension and missed-close launch replacement',
    async (preview) => {
      const chat = makeConversation('preview', 'Prior answer');
      chat.messages[0].content = JSON.stringify([
        { type: 'image_url', image_url: { url: 'data:image/png;base64,AA==' } },
      ]);
      chat.messages[1].events = [
        {
          type: 'tool',
          channel: 'commentary',
          tool: 'capture_userspace_screenshot',
          mcp: {
            ok: true,
            server_id: 'runtime-playwright',
            server_name: 'Runtime Playwright',
            tool_name: 'playwright_capture_screenshot',
            response: { ok: true, preview_image_url: '/indexes/userspace/screenshots/test.png' },
          },
        },
      ];
      apiMock.listConversationSummaries.mockResolvedValue([]);
      apiMock.getConversationLatestExchange.mockResolvedValue(makeWindow(chat));
      const panel = (launch: string, reconnecting = false) => (
        <AvailableModelsProvider>
          <ChatPanel
            currentUser={currentUser}
            personalOnly
            initialConversationId={chat.id}
            desktopLaunchId={launch}
            desktopReconnecting={reconnecting}
          />
        </AvailableModelsProvider>
      );
      const view = render(panel('first'));
      const input = await screen.findByLabelText('Message');
      await userEvent.setup().type(input, 'Keep editing');
      const openPreview = () => {
        if (preview === 'screenshot' && !screen.queryByAltText('Captured User Space screenshot')) {
          fireEvent.click(view.container.querySelector('.tool-call-header')!);
        }
        fireEvent.click(
          screen.getByAltText(
            preview === 'attachment' ? 'Attached image' : 'Captured User Space screenshot',
          ),
        );
        expect(screen.getByRole('dialog').parentElement).toBe(document.body);
      };
      openPreview();
      view.rerender(panel('first', true));
      expect(screen.queryByRole('dialog')).toBeNull();
      view.rerender(panel('first'));
      expect(screen.queryByRole('dialog')).toBeNull();
      openPreview();
      view.rerender(panel('second'));
      expect(screen.queryByRole('dialog')).toBeNull();
      expect(screen.getByLabelText('Message')).toBe(input);
      expect(input.textContent).toBe('Keep editing');
    },
  );

  it('keeps the desktop composer editable but blocks keyboard, replay and queue sends until reconnect', async () => {
    const chat = makeConversation('offline', 'Prior answer');
    apiMock.listConversationSummaries.mockResolvedValue([]);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeWindow(chat));
    apiMock.getConversationMessageQueue.mockResolvedValue({
      items: [{ id: 'waiting', message: 'Queued', segments: [], status: 'pending' }],
      held: true,
      active_task_id: null,
    });
    const panel = (reconnecting: boolean) => (
      <AvailableModelsProvider>
        <ChatPanel
          currentUser={currentUser}
          personalOnly
          initialConversationId={chat.id}
          desktopReconnecting={reconnecting}
        />
      </AvailableModelsProvider>
    );
    const view = render(panel(true));
    const input = await screen.findByLabelText('Message');
    await userEvent.setup().type(input, 'Keep editing');
    fireEvent.keyDown(input, { key: 'Enter', ctrlKey: true });
    fireEvent.keyDown(input, { key: 'Enter', metaKey: true });
    expect(apiMock.enqueueConversationMessage).not.toHaveBeenCalled();
    expect(apiMock.sendMessageBackground).not.toHaveBeenCalled();
    const send = screen.getByRole('button', { name: /reconnecting/i });
    expect(send.hasAttribute('disabled')).toBe(true);
    expect(document.getElementById(send.getAttribute('aria-describedby')!)?.textContent).toMatch(
      /reconnecting/i,
    );
    expect(
      screen
        .getAllByTitle('Replay from this message')
        .every((button) => button.hasAttribute('disabled')),
    ).toBe(true);
    expect(input.textContent).toBe('Keep editing');
    view.rerender(panel(false));
    expect(screen.getByLabelText('Message').textContent).toBe('Keep editing');
    expect(apiMock.enqueueConversationMessage).not.toHaveBeenCalled();
    expect(apiMock.dispatchConversationMessageQueue).not.toHaveBeenCalled();
  });

  it('uses a typed desktop termination reason rather than the completion prose', async () => {
    const chat = makeConversation('desktop-task-code', 'Prior answer');
    apiMock.listConversationSummaries.mockResolvedValue([]);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeWindow(chat));
    apiMock.streamChatTask.mockImplementationOnce(async function* () {
      yield {
        completed: true,
        status: 'failed',
        termination_reason: 'payment_required',
        error: 'Request failed',
      };
    });
    const status = vi.fn();
    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        personalOnly
        initialConversationId={chat.id}
        onDesktopProviderError={status}
      />,
    );
    await userEvent.setup().type(await screen.findByLabelText('Message'), 'Test request');
    fireEvent.click(screen.getByTitle('Send message'));
    await waitFor(() => expect(status).toHaveBeenCalledWith('quota'));
    expect(status).toHaveBeenCalledOnce();
  });

  it.each([
    ['payment_required', 'quota'],
    ['rate_limited', 'rate_limited'],
    ['rate_limit_exceeded', 'rate_limited'],
    [429, 'rate_limited'],
    ['quota', 'quota'],
    ['credentials', 'credentials'],
    ['offline', 'offline'],
    ['authentication', 'credentials'],
    ['invalid_api_key', 'credentials'],
    ['network_error', 'offline'],
    ['unknown', 'other'],
    [null, null],
  ])(
    'reports desktop generation completion %s without inferring status from prose',
    async (code, expected) => {
      const chat = makeConversation('desktop-status', 'Prior answer');
      apiMock.listConversationSummaries.mockResolvedValue([]);
      apiMock.getConversationLatestExchange.mockResolvedValue(makeWindow(chat));
      apiMock.getConversation.mockResolvedValue(chat);
      apiMock.streamChatTask.mockImplementationOnce(async function* () {
        yield code
          ? { type: 'completion', status: 'failed', error: { code, message: 'Failure' } }
          : { type: 'completion', status: 'completed' };
      });
      const status = vi.fn();
      renderChatPanel(
        <ChatPanel
          currentUser={currentUser}
          personalOnly
          initialConversationId={chat.id}
          onDesktopProviderError={status}
        />,
      );
      const input = await screen.findByLabelText('Message');
      expect(status).not.toHaveBeenCalled();
      await userEvent.setup().type(input, 'Try a request');
      fireEvent.keyDown(input, { key: 'Enter', ctrlKey: true });
      await waitFor(() => expect(status).toHaveBeenCalledWith(expected));
      expect(status).toHaveBeenCalledOnce();
      // The desktop notice explains known causes; the error bar only adds detail for others.
      expect(Boolean(document.querySelector('.chat-error'))).toBe(expected === 'other');
    },
  );

  it('restores the desktop reading anchor on remount and resize, honors scrolling to bottom and deletion', async () => {
    const chat = makeConversation('scroll:chat', 'Read here');
    apiMock.listConversationSummaries.mockResolvedValue([]);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeWindow(chat));
    const key = `desktop-chat-scroll:${currentUser.id}:scroll%3Achat`;
    const panel = (reconnecting = false) => (
      <AvailableModelsProvider>
        <ChatPanel
          currentUser={currentUser}
          personalOnly
          initialConversationId={chat.id}
          desktopReconnecting={reconnecting}
        />
      </AvailableModelsProvider>
    );
    let position = 260;
    const viewport = async () => {
      await screen.findByText('Read here');
      const root = document.querySelector('.chat-messages') as HTMLElement;
      Object.defineProperties(root, {
        clientHeight: { configurable: true, value: 200 },
        scrollHeight: { configurable: true, value: 1000 },
      });
      root.getBoundingClientRect = () => ({ top: 0, bottom: 200 }) as DOMRect;
      const row = root.querySelector<HTMLElement>('[data-chat-message-index="1"]')!;
      row.getBoundingClientRect = () =>
        ({ top: position - root.scrollTop, bottom: position + 300 - root.scrollTop }) as DOMRect;
      act(() => ResizeObserverMock.notify(root));
      return root;
    };
    const first = render(panel());
    const root = await viewport();
    expect(document.querySelector('#chat-workbench-composer [role="textbox"]')).toBe(
      screen.getByLabelText('Message'),
    );
    root.scrollTop = 280;
    fireEvent.scroll(root);
    expect(localStorageValues.has(key)).toBe(true);
    first.unmount();
    position = 310;
    const restored = render(panel());
    const next = await viewport();
    expect(next.scrollTop).toBe(330);
    restored.rerender(panel(true));
    next.scrollTop = 390;
    fireEvent.scroll(next);
    position += 40;
    restored.rerender(panel());
    act(() => ResizeObserverMock.notify(next));
    expect(next.scrollTop).toBe(430);
    next.hidden = true;
    next.scrollTop = 800;
    fireEvent.scroll(next);
    act(() => ResizeObserverMock.notify(next));
    expect(localStorageValues.has(key)).toBe(true);
    next.hidden = false;
    act(() => ResizeObserverMock.notify(next));
    expect(next.scrollTop).toBe(430);
    next.scrollTop = 800;
    fireEvent.scroll(next);
    expect(localStorageValues.has(key)).toBe(false);
    act(() => ResizeObserverMock.notify(next));
    expect(next.scrollTop).toBe(800);
    next.scrollTop = 380;
    fireEvent.scroll(next);
    expect(localStorageValues.has(key)).toBe(true);
    fireEvent.click(await screen.findByTitle('Delete'));
    fireEvent.click(screen.getByTitle('Confirm delete'));
    await waitFor(() => expect(localStorageValues.has(key)).toBe(false));
    restored.unmount();
    localStorageValues.set(key, JSON.stringify({ key: 'removed-message', index: 1, offset: -20 }));
    render(panel());
    const changed = await viewport();
    await waitFor(() => expect(localStorageValues.has(key)).toBe(false));
    expect(changed.scrollTop).toBeGreaterThanOrEqual(800);
  });

  it.each([
    { personalOnly: true, desktop: true, enabled: true },
    { personalOnly: false, desktop: true, enabled: false },
    { personalOnly: true, desktop: false, enabled: false },
  ])(
    'limits CAD actions to assistant tool events (personalOnly=$personalOnly, desktop=$desktop)',
    async ({ personalOnly, desktop, enabled }) => {
      const event = {
        type: 'tool' as const,
        channel: 'commentary' as const,
        tool: 'desktop_cad_47813253bde96d34',
        input: { operation: 'model.export', arguments: { format: 'step' } },
        output: JSON.stringify({
          ok: true,
          result: {
            format: 'step',
            file_name: 'model.step',
            artifact_id: 'a'.repeat(32),
            size_bytes: 42,
            sha256: 'b'.repeat(64),
          },
        }),
      };
      const timestamp = new Date().toISOString();
      const chat = makeConversation('desktop-cad', '', {
        messages: [
          { role: 'user', timestamp, content: event.output, events: [event] },
          { role: 'assistant', timestamp, content: `\`\`\`json\n${JSON.stringify(event)}\n\`\`\`` },
          {
            role: 'assistant',
            timestamp,
            content: '',
            events: [event, { type: 'content', content: 'Export ready' }],
          },
        ],
      });
      apiMock.listConversationSummaries.mockResolvedValue([]);
      apiMock.getConversationLatestExchange.mockResolvedValue(makeWindow(chat));
      vi.mocked(isDesktop).mockReturnValue(desktop);
      vi.mocked(desktopFetch).mockResolvedValue(Response.json({ models: [] }));
      try {
        renderChatPanel(
          <ChatPanel
            currentUser={currentUser}
            personalOnly={personalOnly}
            initialConversationId={chat.id}
          />,
        );
        await screen.findByText('Export ready');
        const action = { name: 'Save model.step' };
        if (enabled) expect(await screen.findAllByRole('button', action)).toHaveLength(1);
        else expect(screen.queryByRole('button', action)).toBeNull();
      } finally {
        vi.mocked(isDesktop).mockReturnValue(false);
      }
    },
  );

  it('does not create an empty conversation while onboarding hides chat', async () => {
    const onChange = vi.fn();
    const created = makeConversation('first-chat', '', { messages: [] });
    apiMock.listConversationSummaries.mockResolvedValue([]);
    apiMock.createConversation.mockResolvedValueOnce(created);
    apiMock.getConversation.mockResolvedValue(created);
    const panel = (active: boolean) => (
      <AvailableModelsProvider>
        <ChatPanel
          currentUser={currentUser}
          personalOnly
          needsModel={!active}
          desktopRouteActive={active}
          onActiveConversationChange={onChange}
        />
      </AvailableModelsProvider>
    );
    const { rerender } = render(panel(false));
    await waitFor(() => expect(apiMock.listConversationSummaries).toHaveBeenCalled());
    await waitFor(() => expect(screen.queryByText('Loading chats…')).toBeNull());
    expect(apiMock.createConversation).not.toHaveBeenCalled();
    expect(onChange).not.toHaveBeenCalled();
    rerender(panel(true));
    await waitFor(() => expect(apiMock.createConversation).toHaveBeenCalledOnce());
    const input = await screen.findByLabelText('Message');
    await waitFor(() => expect(document.activeElement).toBe(input));
  });

  it('reports persisted history but not an empty draft', async () => {
    const onChange = vi.fn();
    const created = makeConversation('empty', '', { messages: [] });
    apiMock.listConversationSummaries.mockResolvedValue([]);
    apiMock.createConversation.mockResolvedValueOnce(created);
    apiMock.getConversation.mockResolvedValue(created);
    const { unmount } = renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        desktop
        personalOnly
        needsModel
        onHasPersistedChatsChange={onChange}
      />,
    );
    await screen.findByLabelText('Message');
    expect(onChange).toHaveBeenLastCalledWith(false);
    unmount();
    onChange.mockClear();
    apiMock.listConversationSummaries.mockResolvedValue([makeSummary('restored', 'Restored')]);
    apiMock.getConversationLatestExchange.mockResolvedValue(
      makeWindow(makeConversation('restored', 'Restored')),
    );
    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        desktop
        personalOnly
        desktopRouteActive={false}
        onHasPersistedChatsChange={onChange}
      />,
    );
    await waitFor(() => expect(onChange).toHaveBeenLastCalledWith(true));
  });

  it('reports archived persisted history outside the sidebar window', async () => {
    const onHasPersistedChatsChange = vi.fn();
    const archivedAt = new Date(Date.now() - 45 * 24 * 60 * 60 * 1000).toISOString();
    apiMock.listConversationSummaries.mockImplementation(async (_workspaceId, options) =>
      options?.since
        ? []
        : [makeSummary('archived', 'Archived', { message_count: 2, updated_at: archivedAt })],
    );
    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        personalOnly
        needsModel
        desktopRouteActive={false}
        onHasPersistedChatsChange={onHasPersistedChatsChange}
      />,
    );
    await waitFor(() => expect(onHasPersistedChatsChange).toHaveBeenCalledWith(true));
  });

  it('re-probes persisted history after an imported chat without remounting', async () => {
    const onHasPersistedChatsChange = vi.fn();
    const archivedAt = new Date(Date.now() - 45 * 24 * 60 * 60 * 1000).toISOString();
    let imported = false;
    apiMock.listConversationSummaries.mockImplementation(async (_workspaceId, options) =>
      imported && !options?.since
        ? [makeSummary('imported', 'Imported', { message_count: 2, updated_at: archivedAt })]
        : [],
    );
    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        personalOnly
        needsModel
        desktopRouteActive={false}
        onHasPersistedChatsChange={onHasPersistedChatsChange}
      />,
    );
    await waitFor(() => expect(apiMock.listConversationSummaries).toHaveBeenCalled());
    await waitFor(() => expect(onHasPersistedChatsChange).toHaveBeenLastCalledWith(false));
    expect(onHasPersistedChatsChange).not.toHaveBeenCalledWith(true);
    imported = true;
    await act(async () => {
      window.dispatchEvent(new Event('ragtime-desktop-chats-imported'));
    });
    await waitFor(() => expect(onHasPersistedChatsChange).toHaveBeenCalledWith(true));
  });

  it('rehydrates the sidebar after an imported chat while keeping the selected chat active', async () => {
    const existing = makeConversation('existing-selected', 'Existing reply', {
      title: 'Existing chat',
    });
    const importedChat = makeConversation('imported-recent', 'Imported reply', {
      title: 'Imported recent chat',
    });
    const updatedAt = new Date().toISOString();
    let imported = false;
    apiMock.listConversationSummaries.mockImplementation(async () => [
      makeSummary(existing.id, existing.title, { updated_at: updatedAt }),
      ...(imported
        ? [makeSummary(importedChat.id, importedChat.title, { updated_at: updatedAt })]
        : []),
    ]);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(existing));
    apiMock.getConversationMessageWindow.mockResolvedValue(makeWindow(existing));
    apiMock.getConversation.mockResolvedValue(existing);
    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        personalOnly
        needsModel
        desktopRouteActive={false}
        initialConversationId={existing.id}
      />,
    );
    expect(await screen.findByText('Existing reply')).toBeDefined();
    await waitFor(() => expect(apiMock.listConversationSummaries).toHaveBeenCalled());
    expect(screen.queryByText('Imported recent chat')).toBeNull();

    imported = true;
    apiMock.listConversationSummaries.mockClear();
    await act(async () => {
      window.dispatchEvent(new Event('ragtime-desktop-chats-imported'));
    });

    expect(await screen.findByText('Imported recent chat')).toBeDefined();
    expect(apiMock.listConversationSummaries).toHaveBeenCalled();
    expect(screen.getByText('Existing reply')).toBeDefined();
    expect(apiMock.getConversation).not.toHaveBeenCalledWith(importedChat.id, expect.anything());
  });

  it('marks only the open standalone chat as active in the sidebar', async () => {
    const opened = makeConversation('sidebar-opened', 'Opened reply', { title: 'Opened chat' });
    const other = makeConversation('sidebar-other', 'Other reply', { title: 'Other chat' });
    const conversations = new Map([
      [opened.id, opened],
      [other.id, other],
    ]);
    const updatedAt = new Date().toISOString();
    apiMock.listConversationSummaries.mockResolvedValue([
      makeSummary(opened.id, opened.title, { updated_at: updatedAt }),
      makeSummary(other.id, other.title, { updated_at: updatedAt }),
    ]);
    apiMock.getConversationLatestExchange.mockImplementation(async (id: string) =>
      makeLatestExchange(conversations.get(id) ?? opened),
    );
    apiMock.getConversationMessageWindow.mockImplementation(async (id: string) =>
      makeWindow(conversations.get(id) ?? opened),
    );
    apiMock.getConversation.mockImplementation(
      async (id: string) => conversations.get(id) ?? opened,
    );
    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        personalOnly
        needsModel
        desktopRouteActive={false}
        initialConversationId={opened.id}
      />,
    );
    const rowFor = (title: string) =>
      Array.from(document.querySelectorAll<HTMLElement>('.chat-conversation-item')).find((row) =>
        row.textContent?.includes(title),
      );

    await waitFor(() => expect(rowFor('Opened chat')?.classList.contains('active')).toBe(true));
    expect(rowFor('Opened chat')?.getAttribute('aria-current')).toBe('true');
    expect(rowFor('Other chat')?.classList.contains('active')).toBe(false);
    expect(rowFor('Other chat')?.hasAttribute('aria-current')).toBe(false);

    fireEvent.click(rowFor('Other chat')!);

    await waitFor(() => expect(rowFor('Other chat')?.classList.contains('active')).toBe(true));
    expect(rowFor('Other chat')?.getAttribute('aria-current')).toBe('true');
    expect(rowFor('Opened chat')?.classList.contains('active')).toBe(false);
    expect(rowFor('Opened chat')?.hasAttribute('aria-current')).toBe(false);
  });

  it('does not report empty archived conversations as persisted history', async () => {
    const onHasPersistedChatsChange = vi.fn();
    const emptyConversation = makeConversation('empty', '', { messages: [] });
    apiMock.listConversationSummaries.mockImplementation(async () => [
      makeSummary('empty', 'Empty', { message_count: 0, active_task_id: null }),
    ]);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeWindow(emptyConversation));
    apiMock.getConversationMessageWindow.mockResolvedValue(makeWindow(emptyConversation));
    apiMock.getConversation.mockResolvedValue(emptyConversation);
    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        personalOnly
        needsModel
        desktopRouteActive={false}
        onHasPersistedChatsChange={onHasPersistedChatsChange}
      />,
    );
    await waitFor(() => expect(onHasPersistedChatsChange).toHaveBeenCalledWith(false));
    await waitFor(() =>
      expect(
        apiMock.listConversationSummaries.mock.calls.some(
          ([, options]) => !options || !('since' in options),
        ),
      ).toBe(true),
    );
    expect(onHasPersistedChatsChange).not.toHaveBeenCalledWith(true);
  });

  it('honors focusComposerRequest after asynchronous conversation creation', async () => {
    const created = makeConversation('delayed', '', { messages: [] });
    let resolve!: (conversation: Conversation) => void;
    apiMock.listConversationSummaries.mockResolvedValue([]);
    apiMock.createConversation.mockReturnValueOnce(
      new Promise((done) => {
        resolve = done;
      }),
    );
    apiMock.getConversation.mockResolvedValue(created);
    const panel = (request: number) => (
      <AvailableModelsProvider>
        <ChatPanel
          currentUser={currentUser}
          desktop
          personalOnly
          desktopRouteActive
          needsModel
          focusComposerRequest={request}
        />
      </AvailableModelsProvider>
    );
    const { rerender } = render(panel(0));
    await waitFor(() => expect(apiMock.createConversation).toHaveBeenCalled());
    rerender(panel(1));
    await act(async () => resolve(created));
    const input = await screen.findByLabelText('Message');
    await waitFor(() => expect(document.activeElement).toBe(input));
  });

  it('keeps the first draft editable until the model connects, then waits for Ctrl+Enter', async () => {
    const openSetup = vi.fn();
    const created = makeConversation('first-chat', '', { messages: [] });
    apiMock.listConversationSummaries.mockResolvedValue([]);
    apiMock.createConversation.mockResolvedValueOnce(created);
    apiMock.getConversation.mockResolvedValue(created);
    const panel = (setup: boolean) => (
      <AvailableModelsProvider>
        <ChatPanel
          currentUser={currentUser}
          personalOnly
          activeProviderModel={setup ? null : 'fixture-fastener'}
          needsModel={setup}
          onOpenModelSetup={openSetup}
        />
      </AvailableModelsProvider>
    );
    const { rerender } = render(panel(true));
    const input = await screen.findByLabelText('Message');
    const user = userEvent.setup();
    await user.type(input, 'First draft');
    fireEvent.keyDown(input, { key: 'Enter', ctrlKey: true });
    const send = screen.getByRole('button', { name: 'Connect a model first' });
    expect(document.querySelector('[data-chat-composer-model]')?.textContent).toContain('No model');
    expect(
      document.querySelector('[data-chat-composer-model] button.model-selector-trigger[disabled]'),
    ).not.toBeNull();
    expect(send.hasAttribute('disabled')).toBe(true);
    expect(send.getAttribute('aria-describedby')).toBe('desktop-chat-needs-model');
    await user.click(screen.getByRole('button', { name: 'Connect a model' }));
    expect(openSetup).toHaveBeenCalledOnce();
    expect(input.textContent).toBe('First draft');
    expect(apiMock.sendMessageBackground).not.toHaveBeenCalled();
    input.blur();
    rerender(panel(false));
    expect(document.querySelector('[data-chat-composer-model]')?.textContent).toContain(
      'fixture-fastener',
    );
    expect(
      document.querySelector('[data-chat-composer-model] button.model-selector-trigger[disabled]'),
    ).not.toBeNull();
    expect(document.activeElement).toBe(input);
    expect(input.textContent).toBe('First draft');
    expect(apiMock.sendMessageBackground).not.toHaveBeenCalled();
    fireEvent.keyDown(input, { key: 'Enter', ctrlKey: true });
    await waitFor(() => expect(apiMock.sendMessageBackground).toHaveBeenCalledOnce());
  });

  it('restores personal drafts after switching and remounting and forgets a submitted draft', async () => {
    const first = makeConversation('desktop-a', 'First reply', { title: 'Chat A' });
    const second = makeConversation('desktop-b', 'Second reply', { title: 'Chat B' });
    const chats = [first, second];
    apiMock.listConversationSummaries.mockResolvedValue(
      chats.map((chat) => makeSummary(chat.id, chat.title, { updated_at: chat.updated_at })),
    );
    apiMock.getConversationLatestExchange.mockImplementation(async (id: string) =>
      makeWindow(id === first.id ? first : second),
    );
    apiMock.getConversation.mockResolvedValue(first);
    const mount = (id: string, owner = currentUser) =>
      renderChatPanel(<ChatPanel currentUser={owner} personalOnly initialConversationId={id} />);
    const user = userEvent.setup();
    const view = mount(first.id);
    await user.type(await screen.findByLabelText('Message'), 'Draft A');
    await user.click(await screen.findByText(second.title));
    await screen.findByText('Second reply');
    expect(screen.getByLabelText('Message').textContent).toBe('');
    await user.type(screen.getByLabelText('Message'), 'Draft B');
    await user.click(await screen.findByText(first.title));
    await screen.findByText('First reply');
    expect(screen.getByLabelText('Message').textContent).toBe('Draft A');
    view.unmount();

    const other = mount(first.id, { ...currentUser, id: 'other-owner' });
    expect((await screen.findByLabelText('Message')).textContent).toBe('');
    other.unmount();
    const restored = mount(first.id);
    expect((await screen.findByLabelText('Message')).textContent).toBe('Draft A');
    expect(apiMock.sendMessageBackground).not.toHaveBeenCalled();
    await user.click(screen.getByTitle('Send message'));
    await waitFor(() => expect(apiMock.sendMessageBackground).toHaveBeenCalledOnce());
    restored.unmount();
    const sent = mount(first.id);
    expect((await screen.findByLabelText('Message')).textContent).toBe('');
    sent.unmount();
    mount(second.id);
    expect((await screen.findByLabelText('Message')).textContent).toBe('Draft B');
  });

  it.each([true, false])(
    'reconciles ambiguous sends but not retired launch refusals (retired: %s)',
    async (retired) => {
      const transport =
        await vi.importActual<typeof import('@/api/desktopTransport')>('@/api/desktopTransport');
      transport.bindDesktopLaunch('old');
      const chat = makeConversation('held-send', 'Prior reply');
      apiMock.listConversationSummaries.mockResolvedValue([]);
      apiMock.getConversationLatestExchange.mockResolvedValue(makeWindow(chat));
      apiMock.getConversation.mockResolvedValue(chat);
      let rejectSend!: (error: Error) => void;
      apiMock.sendMessageBackground.mockImplementationOnce(
        () =>
          new Promise((_resolve, reject) => {
            rejectSend = reject;
          }),
      );
      renderChatPanel(
        <ChatPanel
          currentUser={currentUser}
          desktopLaunchId="old"
          personalOnly
          initialConversationId={chat.id}
        />,
      );
      const user = userEvent.setup();
      await user.type(await screen.findByLabelText('Message'), 'Keep this held draft');
      const log = vi.spyOn(console, 'error').mockImplementation(() => undefined);
      try {
        await user.click(screen.getByTitle('Send message'));
        await waitFor(() => expect(rejectSend).toBeTypeOf('function'));
        const before = apiMock.getConversation.mock.calls.length;
        await act(async () => {
          rejectSend(
            retired
              ? Object.assign(new DOMException('Session changed', 'AbortError'), {
                  retiredLaunch: true,
                })
              : new Error('Lost acknowledgement'),
          );
        });
        expect(apiMock.getConversation).toHaveBeenCalledTimes(before + (retired ? 0 : 1));
        expect(apiMock.sendMessageBackground).toHaveBeenCalledOnce();
        expect(screen.getByLabelText('Message').textContent).toBe('Keep this held draft');
        expect(screen.queryByText(/delivery unconfirmed/i)).toBeNull();
      } finally {
        transport.bindDesktopLaunch(undefined);
        log.mockRestore();
      }
    },
  );

  it.each([false, true])(
    'keeps a scoped unconfirmed draft on a real transport rebind (headers: %s)',
    async (headed) => {
      const transport =
        await vi.importActual<typeof import('@/api/desktopTransport')>('@/api/desktopTransport');
      transport.bindDesktopLaunch('original');
      const chat = makeConversation('uncertain-send', 'Earlier answer');
      apiMock.listConversationSummaries.mockResolvedValue([]);
      apiMock.getConversationLatestExchange.mockResolvedValue(makeWindow(chat));
      const user = userEvent.setup();
      const renderFor = (owner: User, launchId: string) =>
        renderChatPanel(
          <ChatPanel
            currentUser={owner}
            desktopLaunchId={launchId}
            personalOnly
            initialConversationId={chat.id}
          />,
        );
      const view = renderFor(currentUser, 'original');
      await user.type(await screen.findByLabelText('Message'), 'Did this arrive?');
      const log = vi.spyOn(console, 'error').mockImplementation(() => undefined);
      const before = apiMock.getConversation.mock.calls.length;
      let events!: { onmessage: (event: unknown) => void };
      vi.mocked(invoke).mockImplementation(async (name, args) => {
        if (name === 'desktop_request') {
          events = (args as { events: typeof events }).events;
          return new Promise(() => {});
        }
      });
      apiMock.sendMessageBackground.mockImplementationOnce(client.sendMessageBackground);
      vi.mocked(isDesktop).mockReturnValue(true);
      vi.mocked(desktopFetch).mockImplementationOnce(transport.desktopFetch);
      try {
        await user.click(screen.getByTitle('Send message'));
        await waitFor(() => expect(events).toBeDefined());
        await act(async () => {
          if (headed) {
            events.onmessage({ kind: 'head', status: 200 });
            await Promise.resolve();
          }
          transport.bindDesktopLaunch('replacement');
        });
        vi.mocked(isDesktop).mockReturnValue(false);
        const warning = await screen.findByRole('alert');
        expect(warning.textContent).toMatch(/delivery unconfirmed/i);
        expect(screen.getByLabelText('Message').textContent).toBe('Did this arrive?');
        expect(screen.queryByTitle('Re-send')).toBeNull();
        expect(apiMock.getConversation).toHaveBeenCalledTimes(before);
        expect(apiMock.sendMessageBackground).toHaveBeenCalledOnce();
        expect(apiMock.enqueueConversationMessage).not.toHaveBeenCalled();
        expect(vi.mocked(invoke).mock.calls.map(([name]) => name)).toEqual([
          'desktop_request',
          'desktop_cancel',
        ]);
        view.unmount();
        const other = renderFor({ ...currentUser, id: 'other-owner' }, 'replacement');
        expect((await screen.findByLabelText('Message')).textContent).toBe('');
        expect(screen.queryByRole('alert')).toBeNull();
        other.unmount();
        renderFor(currentUser, 'reopened');
        expect((await screen.findByRole('alert')).textContent).toMatch(/delivery unconfirmed/i);
        await user.click(screen.getByRole('button', { name: 'Dismiss delivery warning' }));
        expect(screen.getByLabelText('Message').textContent).toBe('Did this arrive?');
        expect(apiMock.sendMessageBackground).toHaveBeenCalledOnce();
      } finally {
        vi.mocked(isDesktop).mockReturnValue(false);
        vi.mocked(invoke).mockReset();
        transport.bindDesktopLaunch(undefined);
        log.mockRestore();
      }
    },
  );

  it.each(['before read', 'held read', 'partial read', 'same ID rebound', 'confirmed', 'denied'])(
    'keeps a lost acknowledgement tied to the sending launch: %s',
    async (phase) => {
      const transport =
        await vi.importActual<typeof import('@/api/desktopTransport')>('@/api/desktopTransport');
      transport.bindDesktopLaunch('first');
      const chat = makeConversation('held-ack', 'Earlier answer');
      const persisted = [...chat.messages];
      apiMock.listConversationSummaries.mockResolvedValue([]);
      apiMock.getConversationLatestExchange.mockResolvedValue(makeWindow(chat));
      const mount = (owner: User) =>
        renderChatPanel(
          <ChatPanel
            currentUser={owner}
            desktopLaunchId="first"
            personalOnly
            initialConversationId={chat.id}
          />,
        );
      const view = mount(currentUser);
      const user = userEvent.setup();
      const text = 'One explicit delivery';
      await user.type(await screen.findByLabelText('Message'), text);
      const log = vi.spyOn(console, 'error').mockImplementation(() => undefined);
      const sent: string[] = [];
      let read!: { onmessage: (event: unknown) => void };
      vi.mocked(invoke).mockImplementation(async (cmd, args) => {
        if (cmd !== 'desktop_request') return;
        const { request, events } = args as {
          request: { method: string; launchId: string; body: string };
          events: typeof read;
        };
        sent.push(`${request.method}:${request.launchId}`);
        if (request.method === 'POST') {
          if (phase === 'denied') {
            events.onmessage({ kind: 'head', status: 403 });
            events.onmessage({ kind: 'chunk', data: btoa('{"detail":"Permission denied"}') });
            events.onmessage({ kind: 'end' });
            return;
          }
          persisted.push({
            role: 'user',
            content: JSON.parse(atob(request.body)).message,
            timestamp: new Date().toISOString(),
          });
          throw new Error('Network failure after commit');
        }
        read = events;
        return new Promise(() => {});
      });
      apiMock.sendMessageBackground.mockImplementationOnce(async (id: string, message: string) => {
        try {
          return await client.sendMessageBackground(id, message);
        } catch (error) {
          if (phase === 'before read') transport.bindDesktopLaunch('second');
          throw error;
        }
      });
      apiMock.getConversation.mockImplementationOnce(client.getConversation);
      vi.mocked(isDesktop).mockReturnValue(true);
      vi.mocked(desktopFetch)
        .mockImplementationOnce(transport.desktopFetch)
        .mockImplementationOnce(transport.desktopFetch);
      try {
        await user.click(screen.getByTitle('Send message'));
        await waitFor(() => expect(sent.length).toBeGreaterThan(0));
        if (phase !== 'before read') await waitFor(() => expect(read).toBeDefined());
        await act(async () => {
          if (phase === 'confirmed' || phase === 'partial read') {
            read.onmessage({ kind: 'head', status: 200 });
            read.onmessage({
              kind: 'chunk',
              data: btoa(
                phase === 'confirmed'
                  ? JSON.stringify({ ...chat, messages: persisted })
                  : '{"messages":',
              ),
            });
            if (phase === 'confirmed') read.onmessage({ kind: 'end' });
            await Promise.resolve();
          }
          if (phase !== 'confirmed' && phase !== 'before read')
            transport.bindDesktopLaunch(phase === 'same ID rebound' ? 'first' : 'second');
        });
        vi.mocked(isDesktop).mockReturnValue(false);
        expect(sent).toEqual(
          phase === 'before read' ? ['POST:first'] : ['POST:first', 'GET:first'],
        );
        expect(persisted.filter((m) => m.content === text)).toHaveLength(
          phase === 'denied' ? 0 : 1,
        );
        expect(apiMock.sendMessageBackground).toHaveBeenCalledOnce();
        expect(apiMock.enqueueConversationMessage).not.toHaveBeenCalled();
        expect(screen.getByLabelText('Message').textContent).toBe(
          phase === 'confirmed' ? '' : text,
        );
        if (phase === 'confirmed' || phase === 'denied') {
          expect(screen.queryByText(/delivery unconfirmed/i)).toBeNull();
          return;
        }
        expect(screen.getByRole('alert').textContent).toMatch(/delivery unconfirmed/i);
        expect(screen.queryByTitle('Re-send')).toBeNull();
        view.unmount();
        const other = mount({ ...currentUser, id: 'another-owner' });
        expect((await screen.findByLabelText('Message')).textContent).toBe('');
        expect(screen.queryByRole('alert')).toBeNull();
        other.unmount();
        transport.bindDesktopLaunch('first');
        mount(currentUser);
        await user.click(await screen.findByRole('button', { name: 'Dismiss delivery warning' }));
        expect(screen.getByLabelText('Message').textContent).toBe(text);
        expect(apiMock.sendMessageBackground).toHaveBeenCalledOnce();
      } finally {
        vi.mocked(isDesktop).mockReturnValue(false);
        vi.mocked(desktopFetch).mockReset();
        vi.mocked(invoke).mockReset();
        transport.bindDesktopLaunch(undefined);
        log.mockRestore();
      }
    },
  );

  it.each([
    'exact',
    'root to named',
    'named to root',
    'same root',
    'empty root',
    'older',
    'unrelated',
    'different chat',
    'different owner',
    'different branch',
    'denied',
    'retired',
  ])(
    'uses matching new history rather than a native rejection value to settle a send: %s',
    async (phase) => {
      const transport =
        await vi.importActual<typeof import('@/api/desktopTransport')>('@/api/desktopTransport');
      transport.bindDesktopLaunch('original');
      const text = 'Only this prompt';
      const chat = makeConversation('raw-ack', 'Earlier answer', { active_branch_id: 'current' });
      chat.messages[0].content = text;
      if (phase === 'root to named' || phase === 'same root') chat.active_branch_id = null;
      if (phase === 'empty root') {
        delete chat.active_branch_id;
        chat.messages = [];
      }
      const recovered = { ...chat, messages: [...chat.messages] };
      if (phase === 'root to named') recovered.active_branch_id = 'new-branch';
      if (phase === 'named to root' || phase === 'empty root') recovered.active_branch_id = null;
      if (phase === 'same root') delete recovered.active_branch_id;
      const accepted = ['exact', 'same root', 'empty root'].includes(phase);
      if (phase === 'different chat') recovered.id = 'other';
      if (phase === 'different owner') recovered.user_id = 'other-owner';
      if (phase === 'different branch') recovered.active_branch_id = 'other-branch';
      if (phase !== 'older')
        recovered.messages.push({
          role: 'user',
          content: phase === 'unrelated' ? 'Another prompt' : text,
          message_id: 'new-turn',
          timestamp: new Date().toISOString(),
        });
      apiMock.listConversationSummaries.mockResolvedValue([]);
      apiMock.getConversationLatestExchange.mockResolvedValue(makeWindow(chat));
      const mount = () =>
        renderChatPanel(
          <ChatPanel
            currentUser={currentUser}
            desktopLaunchId="original"
            personalOnly
            initialConversationId={chat.id}
          />,
        );
      const view = mount();
      const user = userEvent.setup();
      await user.type(await screen.findByLabelText('Message'), text);
      const log = vi.spyOn(console, 'error').mockImplementation(() => undefined);
      const requests: string[] = [];
      vi.mocked(invoke).mockImplementation(async (cmd, args) => {
        if (cmd !== 'desktop_request') return;
        const { request, events } = args as {
          request: { method: string; launchId: string };
          events: { onmessage: (event: unknown) => void };
        };
        requests.push(`${request.method}:${request.launchId}`);
        if (request.method === 'POST' && phase !== 'denied') {
          if (phase === 'retired') return Promise.reject('DESKTOP_LAUNCH_RETIRED');
          if (accepted) return Promise.reject('The local service is unavailable');
          throw new Error('Network acknowledgement lost');
        }
        const denial = request.method === 'POST';
        events.onmessage({ kind: 'head', status: denial ? 403 : 200 });
        events.onmessage({
          kind: 'chunk',
          data: btoa(JSON.stringify(denial ? { detail: 'Permission denied' } : recovered)),
        });
        events.onmessage({ kind: 'end' });
      });
      apiMock.sendMessageBackground.mockImplementationOnce(client.sendMessageBackground);
      apiMock.getConversation.mockImplementationOnce(client.getConversation);
      vi.mocked(isDesktop).mockReturnValue(true);
      vi.mocked(desktopFetch)
        .mockImplementationOnce(transport.desktopFetch)
        .mockImplementationOnce(transport.desktopFetch);
      try {
        await user.click(screen.getByTitle('Send message'));
        await waitFor(() =>
          expect(requests).toEqual(
            phase === 'retired' ? ['POST:original'] : ['POST:original', 'GET:original'],
          ),
        );
        vi.mocked(isDesktop).mockReturnValue(false);
        expect(screen.getByLabelText('Message').textContent).toBe(accepted ? '' : text);
        if (accepted || ['retired', 'denied'].includes(phase))
          expect(screen.queryByText(/delivery unconfirmed/i)).toBeNull();
        if (['different branch', 'root to named', 'named to root'].includes(phase))
          expect(screen.getByRole('alert').textContent).toMatch(/delivery unconfirmed/i);
        if (accepted) {
          expect(screen.queryByText(/failed to send message/i)).toBeNull();
          expect(
            vi
              .mocked(localStorage.removeItem)
              .mock.calls.filter(([key]) => key === 'desktop-chat-draft:user-1:raw-ack'),
          ).toHaveLength(1);
        }
        view.unmount();
        mount();
        expect((await screen.findByLabelText('Message')).textContent).toBe(accepted ? '' : text);
        expect(apiMock.sendMessageBackground).toHaveBeenCalledOnce();
        expect(apiMock.enqueueConversationMessage).not.toHaveBeenCalled();
      } finally {
        vi.mocked(isDesktop).mockReturnValue(false);
        vi.mocked(desktopFetch).mockReset();
        vi.mocked(invoke).mockReset();
        transport.bindDesktopLaunch(undefined);
        log.mockRestore();
      }
    },
  );

  it('retains a rejected personal draft until its chat is deleted', async () => {
    const chat = makeConversation('draft-error', 'Prior reply');
    apiMock.listConversationSummaries.mockResolvedValue([]);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeWindow(chat));
    apiMock.getConversation.mockResolvedValue(chat);
    apiMock.sendMessageBackground.mockRejectedValueOnce(new Error('Offline'));
    const mount = () =>
      renderChatPanel(
        <ChatPanel currentUser={currentUser} personalOnly initialConversationId={chat.id} />,
      );
    const user = userEvent.setup();
    const view = mount();
    await user.type(await screen.findByLabelText('Message'), 'Keep this draft');
    const log = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    try {
      await user.click(screen.getByTitle('Send message'));
      await screen.findByText('Offline');
      expect(screen.getByLabelText('Message').textContent).toBe('Keep this draft');
    } finally {
      log.mockRestore();
    }
    view.unmount();
    const restored = mount();
    expect((await screen.findByLabelText('Message')).textContent).toBe('Keep this draft');
    await user.click(screen.getByTitle('Open chat sidebar'));
    await user.click(await screen.findByTitle('Delete'));
    await user.click(screen.getByTitle('Confirm delete'));
    await waitFor(() => expect(apiMock.deleteConversation).toHaveBeenCalled());
    restored.unmount();
    mount();
    expect((await screen.findByLabelText('Message')).textContent).toBe('');
  });

  it('clears a failed personal draft when its explicit retry succeeds', async () => {
    const chat = makeConversation('retry-draft', 'Prior reply');
    apiMock.listConversationSummaries.mockResolvedValue([]);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeWindow(chat));
    apiMock.getConversation.mockResolvedValue(chat);
    apiMock.sendMessageBackground.mockRejectedValueOnce(new Error('Network error'));
    const mount = () =>
      renderChatPanel(
        <ChatPanel currentUser={currentUser} personalOnly initialConversationId={chat.id} />,
      );
    const user = userEvent.setup();
    const view = mount();
    await user.type(await screen.findByLabelText('Message'), 'Retry this');
    const log = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    try {
      await user.click(screen.getByTitle('Send message'));
      await user.click(await screen.findByTitle('Re-send'));
    } finally {
      log.mockRestore();
    }
    await waitFor(() => expect(apiMock.sendMessageBackground).toHaveBeenCalledTimes(2));
    view.unmount();
    mount();
    expect((await screen.findByLabelText('Message')).textContent).toBe('');
  });

  it('does not write a server chat draft to local storage', async () => {
    const chat = makeConversation('server-only', 'Server reply');
    apiMock.listConversationSummaries.mockResolvedValue([]);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeWindow(chat));
    renderChatPanel(<ChatPanel currentUser={currentUser} initialConversationId={chat.id} />);
    const input = await screen.findByLabelText('Message');
    vi.mocked(localStorage.setItem).mockClear();
    await userEvent.setup().type(input, 'Browser draft');
    const transcript = document.querySelector('.chat-messages') as HTMLElement;
    Object.defineProperties(transcript, {
      clientHeight: { configurable: true, value: 200 },
      scrollHeight: { configurable: true, value: 1000 },
    });
    transcript.scrollTop = 250;
    fireEvent.scroll(transcript);
    expect(localStorage.setItem).not.toHaveBeenCalled();
  });

  it('uses private model and event transports without loading collaborative or server tools', async () => {
    const chat = makeConversation('private-chat', 'Private reply');
    apiMock.listConversationSummaries.mockResolvedValue([]);
    apiMock.createConversation.mockResolvedValueOnce(chat);
    vi.mocked(isDesktop).mockReturnValue(true);
    vi.mocked(desktopFetch).mockResolvedValue(Response.json({ models: [] }));
    const close = vi.fn();
    vi.mocked(desktopEventSource).mockReturnValue({ close } as unknown as EventSource);
    try {
      const { unmount } = renderChatPanel(
        <ChatPanel currentUser={currentUser} personalOnly canShareConversation debugMode />,
      );
      await userEvent
        .setup()
        .click(await screen.findByRole('button', { name: 'New Conversation' }));
      await screen.findByText('Private reply');
      await waitFor(() => expect(desktopEventSource).toHaveBeenCalledWith('/events'));
      expect(desktopFetch).toHaveBeenCalledWith(
        '/indexes/chat/available-models',
        expect.objectContaining({ signal: expect.any(AbortSignal) }),
      );
      expect(globalThis.fetch).not.toHaveBeenCalled();
      expect(receivedConversationSharesMock).not.toHaveBeenCalled();
      expect(
        apiMock.listConversationSummaries.mock.calls.some(
          ([, options]) => options.owner_scope === 'others',
        ),
      ).toBe(false);
      expect(apiMock.getConversationMembers).not.toHaveBeenCalled();
      expect(apiMock.getConversationTools).not.toHaveBeenCalled();
      expect(apiMock.listUserSpaceAvailableTools).not.toHaveBeenCalled();
      expect(apiMock.subscribeToolHealthEvents).not.toHaveBeenCalled();
      expect(
        screen.queryAllByTitle(
          /Conversation Tools|Manage conversation members|Share conversation/i,
        ),
      ).toHaveLength(0);
      unmount();
      expect(close).toHaveBeenCalled();
    } finally {
      vi.mocked(isDesktop).mockReturnValue(false);
    }
  });

  it('opens share conversation for a metadata-backed chat without loading its full transcript', async () => {
    const selected = makeConversation('metadata-share', 'Deferred share preview');
    const onOpenShareModal = vi.fn();
    apiMock.listConversationSummaries.mockResolvedValueOnce([
      makeSummary(selected.id, selected.title),
    ]);
    apiMock.getConversationLatestExchange.mockResolvedValueOnce(makeLatestExchange(selected));
    apiMock.getConversationMessageWindow.mockImplementationOnce(
      () => new Promise<ConversationMessageWindow>(() => {}),
    );

    renderChatPanel(<StandaloneShareHarness onOpenShareModal={onOpenShareModal} />);

    const shareButton = await screen.findByRole('button', { name: 'Share conversation' });
    await userEvent.setup().click(shareButton);

    expect(onOpenShareModal).toHaveBeenCalledOnce();
    expect(apiMock.getConversation).not.toHaveBeenCalled();
  });

  it.each([
    { embedded: false, sharingEnabled: false, description: 'sharing capability is absent' },
    { embedded: true, sharingEnabled: true, description: 'panel is embedded' },
  ])(
    'does not expose share conversation when $description',
    async ({ embedded, sharingEnabled }) => {
      const selected = makeConversation('metadata-share-restricted', 'Deferred share preview');
      apiMock.listConversationSummaries.mockResolvedValueOnce([
        makeSummary(selected.id, selected.title),
      ]);
      apiMock.getConversationLatestExchange.mockResolvedValueOnce(makeLatestExchange(selected));
      apiMock.getConversationMessageWindow.mockImplementationOnce(
        () => new Promise<ConversationMessageWindow>(() => {}),
      );

      renderChatPanel(
        <StandaloneShareHarness
          embedded={embedded}
          sharingEnabled={sharingEnabled}
          onOpenShareModal={vi.fn()}
        />,
      );

      await screen.findByText('Deferred share preview');
      expect(screen.queryByRole('button', { name: 'Share conversation' })).toBeNull();
    },
  );

  it('keeps received shares visible for a recipient with no personal chats during bootstrap', async () => {
    let releaseBootstrap: ((rows: ConversationSummary[]) => void) | undefined;
    apiMock.listConversationSummaries.mockImplementation(
      (_workspaceId: unknown, options: { limit?: number; owner_scope?: string }) => {
        if (options.owner_scope === 'self' && options.limit === 1) {
          return new Promise<ConversationSummary[]>((resolve) => (releaseBootstrap = resolve));
        }
        return Promise.resolve([]);
      },
    );
    receivedConversationSharesMock.mockReturnValue({
      shares: [
        {
          id: 'received-share-1',
          conversation_id: 'owner-conversation',
          title: 'Shared planning',
          owner_username: 'owner',
          owner_display_name: 'Owner Example',
          share_token: 'share-token',
          label: null,
          granted_role: 'viewer',
          scope_anchor_message_idx: null,
          scope_direction: null,
          created_at: '2026-09-27T12:00:00Z',
        },
      ],
      loading: false,
      error: null,
      refresh: vi.fn().mockResolvedValue(undefined),
    });

    renderChatPanel(
      <ChatPanel currentUser={{ ...currentUser, id: 'recipient-1', role: 'user' }} />,
    );

    const sidebar = document.querySelector('#chat-workbench-sidebar');
    expect(sidebar).not.toBeNull();
    expect(await screen.findByRole('heading', { name: 'Shared with you' })).toBeDefined();
    const shareLink = screen.getByRole('link', { name: /shared planning.*opens in a new tab/i });
    expect(shareLink.getAttribute('href')).toBe('/shared/share-token');
    expect(shareLink.closest('#chat-workbench-sidebar')).toBe(sidebar);
    expect(screen.queryByText('Start a conversation')).toBeNull();

    releaseBootstrap?.([]);
    expect(await screen.findByText('Start a conversation')).toBeDefined();
    expect(
      screen.getByRole('link', { name: /shared planning.*opens in a new tab/i }),
    ).toBeDefined();
  });

  it('shows the main loading state instead of the welcome screen while bootstrap selection is pending', async () => {
    let releaseBootstrap: ((rows: ConversationSummary[]) => void) | undefined;
    apiMock.listConversationSummaries.mockImplementation(
      (_workspaceId: unknown, options: { limit?: number; owner_scope?: string }) => {
        if (options.owner_scope === 'self' && options.limit === 1) {
          return new Promise<ConversationSummary[]>((resolve) => (releaseBootstrap = resolve));
        }
        return Promise.resolve([]);
      },
    );

    renderChatPanel(<ChatPanel currentUser={currentUser} />);

    expect(await screen.findByText('Loading conversation')).toBeDefined();
    expect(screen.queryByText('Start a conversation')).toBeNull();
    releaseBootstrap?.([]);
    expect(await screen.findByText('Start a conversation')).toBeDefined();
  });

  it('shows latest-exchange previews while the bootstrap message page is still loading', async () => {
    let releasePage: ((page: ConversationMessageWindow) => void) | undefined;
    const selected = makeConversation('bootstrap-preview', 'Deferred bootstrap preview', {
      title: 'Bootstrap preview',
    });
    apiMock.listConversationSummaries.mockImplementationOnce(
      (_workspaceId: unknown, options: { limit?: number; owner_scope?: string }) => {
        if (options.owner_scope === 'self' && options.limit === 1) {
          return Promise.resolve([makeSummary(selected.id, selected.title)]);
        }
        return Promise.resolve([]);
      },
    );
    apiMock.getConversationLatestExchange.mockResolvedValueOnce(makeLatestExchange(selected));
    apiMock.getConversationMessageWindow.mockImplementationOnce(
      () => new Promise<ConversationMessageWindow>((resolve) => (releasePage = resolve)),
    );

    renderChatPanel(<ChatPanel currentUser={currentUser} />);

    expect(await screen.findByText('Deferred bootstrap preview')).toBeDefined();
    expect(document.querySelector('#chat-window-main-loading')).toBeNull();
    expect(screen.queryByText('Start a conversation')).toBeNull();
    await waitFor(() => expect(releasePage).toBeDefined());

    releasePage?.({
      ...makeLatestExchange(selected),
      entries: [],
      next_cursor: null,
      has_more: false,
    });
  });

  it('renders the selected detail and usable composer before the deferred sidebar page completes', async () => {
    let releaseSidebarPage: ((rows: ConversationSummary[]) => void) | undefined;
    const selected = makeConversation('recent-1', 'First paint response', {
      title: 'Recent detail',
      updated_at: '2026-09-11T12:00:00.000Z',
    });
    apiMock.listConversationSummaries.mockImplementation(
      (_workspaceId: unknown, options: { limit?: number; owner_scope?: string }) => {
        if (options.owner_scope === 'self' && options.limit === 1) {
          return Promise.resolve([makeSummary(selected.id, selected.title)]);
        }
        if (options.owner_scope === 'self') {
          return new Promise<ConversationSummary[]>((resolve) => (releaseSidebarPage = resolve));
        }
        return Promise.resolve([]);
      },
    );
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(selected));

    renderChatPanel(<ChatPanel currentUser={currentUser} />);

    expect(await screen.findByText('First paint response')).toBeDefined();
    expect(screen.getByLabelText('Message').hasAttribute('disabled')).toBe(false);
    expect(apiMock.listConversationSummaries).toHaveBeenNthCalledWith(
      1,
      undefined,
      expect.objectContaining({ limit: 1, owner_scope: 'self' }),
      expect.any(AbortSignal),
    );
    expect(apiMock.listConversations).not.toHaveBeenCalled();
    expect(apiMock.listUserSpaceWorkspaces).not.toHaveBeenCalled();

    releaseSidebarPage?.([]);
  });

  it('lands a standalone conversation at the newest message after deferred details hydrate', async () => {
    const conversation = makeConversation('initial-bottom', 'Newest response');
    let resolveDetails: ((entry: ConversationWindowEntry) => void) | undefined;
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationWindowMessage.mockImplementation(
      (_id: string, index: number) =>
        new Promise<ConversationWindowEntry>((resolve) => {
          if (index === 1) resolveDetails = resolve;
        }),
    );
    window.requestAnimationFrame = vi.fn((callback: FrameRequestCallback) => {
      callback(0);
      return 1;
    });

    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );
    await waitFor(() => expect(resolveDetails).toBeDefined());
    const messagesRoot = document.querySelector('.chat-messages') as HTMLElement;
    let scrollTop = 0;
    Object.defineProperties(messagesRoot, {
      clientHeight: { configurable: true, value: 200 },
      scrollHeight: { configurable: true, value: 800 },
      scrollTop: {
        configurable: true,
        get: () => scrollTop,
        set: (value: number) => {
          scrollTop = value;
        },
      },
    });
    const scrollTo = vi.fn((options?: ScrollToOptions | number, y?: number) => {
      scrollTop = typeof options === 'number' ? Number(y) : Number(options?.top);
    });
    messagesRoot.scrollTo = scrollTo;

    resolveDetails?.({ ...makeWindow(conversation).entries[1], index: 1 });
    await waitFor(() => expect(scrollTop).toBe(800));
    expect(scrollTo).not.toHaveBeenCalled();
    expect(scrollTop).toBe(800);
  });

  it('pins queued deferred growth before the next frame and preserves an intentional scroll-up', async () => {
    const frameCallbacks: FrameRequestCallback[] = [];
    window.requestAnimationFrame = vi.fn((callback: FrameRequestCallback) => {
      frameCallbacks.push(callback);
      return frameCallbacks.length;
    });
    const conversation = makeConversation('queued-auto-pin', 'Newest response', {
      messages: [
        {
          role: 'user',
          content: 'Old question',
          timestamp: '2026-09-30T12:00:00.000Z',
          message_id: 'queued-0',
        },
        {
          role: 'assistant',
          content: 'Middle response',
          timestamp: '2026-09-30T12:00:01.000Z',
          message_id: 'queued-1',
        },
        {
          role: 'assistant',
          content: 'Newest response',
          timestamp: '2026-09-30T12:00:02.000Z',
          message_id: 'queued-2',
        },
      ],
    });
    const deferredEntries: ConversationWindowEntry[] = conversation.messages.map(
      (message, index) => ({
        index,
        key: message.message_id ?? `queued-${index}`,
        state: 'deferred',
        message: null,
        preview: {
          role: message.role,
          content: String(message.content),
          timestamp: message.timestamp,
          message_id: message.message_id ?? null,
          content_truncated: false,
          has_details: true,
        },
      }),
    );
    let resolveNewest: ((entry: ConversationWindowEntry) => void) | undefined;
    let resolveMiddle: ((entry: ConversationWindowEntry) => void) | undefined;
    let resolveOldest: ((entry: ConversationWindowEntry) => void) | undefined;
    apiMock.getConversationLatestExchange.mockResolvedValueOnce(
      makeWindow(conversation, { entries: deferredEntries }),
    );
    apiMock.getConversationMessageWindow.mockResolvedValueOnce(
      makeWindow(conversation, { entries: deferredEntries }),
    );
    apiMock.getConversationWindowMessage.mockImplementationOnce(
      () => new Promise<ConversationWindowEntry>((resolve) => (resolveNewest = resolve)),
    );
    apiMock.getConversationWindowMessage.mockImplementationOnce(
      () => new Promise<ConversationWindowEntry>((resolve) => (resolveMiddle = resolve)),
    );
    apiMock.getConversationWindowMessage.mockImplementationOnce(
      () => new Promise<ConversationWindowEntry>((resolve) => (resolveOldest = resolve)),
    );

    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );
    await waitFor(() => expect(resolveNewest).toBeDefined());
    const root = document.querySelector('.chat-messages') as HTMLElement;
    let scrollTop = 0;
    Object.defineProperties(root, {
      clientHeight: { configurable: true, value: 200 },
      scrollHeight: { configurable: true, value: 800 },
      scrollTop: {
        configurable: true,
        get: () => scrollTop,
        set: (value: number) => {
          scrollTop = value;
        },
      },
    });
    const deferredWrapper = document.querySelector<HTMLElement>(
      '[data-chat-message-key="queued-2"]',
    );
    expect(deferredWrapper?.classList.contains('chat-branch-wrapper-assistant')).toBe(true);
    expect(deferredWrapper?.getAttribute('aria-busy')).toBe('true');
    expect(deferredWrapper?.querySelector('.chat-message-assistant')).not.toBeNull();

    await act(async () => {
      resolveNewest?.({
        ...deferredEntries[2],
        state: 'ready',
        message: conversation.messages[2],
        preview: null,
      });
    });

    expect(scrollTop).toBe(800);
    expect(frameCallbacks.length).toBeGreaterThan(0);
    const readyWrapper = document.querySelector<HTMLElement>('[data-chat-message-key="queued-2"]');
    expect(readyWrapper?.classList.contains('chat-branch-wrapper-assistant')).toBe(true);
    expect(readyWrapper?.classList.contains('chat-message-deferred')).toBe(false);

    await act(async () => {
      while (frameCallbacks.length > 0) frameCallbacks.shift()?.(0);
    });
    scrollTop = 100;
    fireEvent.scroll(root);
    await waitFor(() => expect(resolveMiddle).toBeDefined());
    await act(async () => {
      resolveMiddle?.({
        ...deferredEntries[1],
        state: 'ready',
        message: conversation.messages[1],
        preview: null,
      });
    });

    expect(scrollTop).toBe(100);
    await waitFor(() => expect(resolveOldest).toBeDefined());
    await act(async () => {
      resolveOldest?.({
        ...deferredEntries[0],
        state: 'ready',
        message: conversation.messages[0],
        preview: null,
      });
    });
    await waitFor(() => expect(apiMock.getConversationWindowMessage).toHaveBeenCalledTimes(3));
    await act(async () => {
      while (frameCallbacks.length > 0) frameCallbacks.shift()?.(0);
    });
    expect(scrollTop).toBe(100);
  });

  it('renders deferred user previews with the same plain-text markup as ready rows', async () => {
    const userText = '# Literal heading\n\n- literal item';
    const conversation = makeConversation('deferred-user-markup', 'Answer', {
      messages: [
        {
          role: 'user',
          content: userText,
          timestamp: '2026-09-30T12:00:00.000Z',
          message_id: 'deferred-user',
        },
        {
          role: 'assistant',
          content: 'Answer',
          timestamp: '2026-09-30T12:00:01.000Z',
          message_id: 'deferred-assistant',
        },
      ],
    });
    apiMock.getConversationLatestExchange.mockResolvedValueOnce(makeLatestExchange(conversation));
    apiMock.getConversationWindowMessage.mockImplementation(() => new Promise(() => undefined));

    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );

    const row = await waitFor(() => {
      const element = document.querySelector<HTMLElement>(
        '[data-chat-message-key="deferred-user"]',
      );
      expect(element).not.toBeNull();
      return element as HTMLElement;
    });
    const text = row.querySelector('.chat-message-user .chat-message-content > .chat-message-text');
    expect(row.classList.contains('chat-branch-wrapper-user')).toBe(true);
    expect(row.classList.contains('chat-message-deferred')).toBe(true);
    expect(text?.classList.contains('chat-message-user-text')).toBe(true);
    expect(row.querySelector('.markdown-content')).toBeNull();
    expect(text?.textContent).toBe(userText);
  });

  it('prioritizes an authorized shared preferred id and skips an older preferred detail', async () => {
    const older = makeConversation('older-preferred', 'Old response', {
      updated_at: '2000-01-01T00:00:00.000Z',
      user_id: 'another-user',
    });
    const shared = makeConversation('shared-preferred', 'Shared response', {
      updated_at: '2026-09-11T12:00:00.000Z',
      user_id: 'another-user',
    });
    apiMock.getConversationLatestExchange.mockImplementation((id: string) => {
      if (id === older.id) return Promise.resolve(makeLatestExchange(older));
      if (id === shared.id) return Promise.resolve(makeLatestExchange(shared));
      return Promise.resolve(makeLatestExchange(older));
    });
    apiMock.listConversationSummaries.mockResolvedValue([]);

    const { rerender } = renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={older.id} />,
    );
    await waitFor(() => expect(apiMock.listConversationSummaries).toHaveBeenCalled());

    rerender(
      <AvailableModelsProvider>
        <ChatPanel currentUser={currentUser} initialConversationId={shared.id} />
      </AvailableModelsProvider>,
    );

    expect(await screen.findByText('Shared response')).toBeDefined();
    expect(apiMock.getConversationLatestExchange.mock.calls.map(([id]) => id)).toContain(shared.id);
  });

  it('does not let a late initial detail replace explicit later navigation', async () => {
    let resolveInitial: ((window: ConversationMessageWindow) => void) | undefined;
    const initial = makeConversation('initial-race', 'Initial late response', {
      updated_at: '2026-09-11T12:00:00.000Z',
    });
    const explicit = makeConversation('explicit-race', 'Explicit response wins', {
      updated_at: '2026-09-11T12:00:01.000Z',
    });
    apiMock.getConversationLatestExchange.mockImplementation((id: string) => {
      if (id === initial.id) {
        return new Promise<ConversationMessageWindow>((resolve) => (resolveInitial = resolve));
      }
      return Promise.resolve(makeLatestExchange(explicit));
    });
    apiMock.listConversationSummaries.mockResolvedValue([]);

    const { rerender } = renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={initial.id} />,
    );
    await waitFor(() =>
      expect(apiMock.getConversationLatestExchange).toHaveBeenCalledWith(
        initial.id,
        undefined,
        expect.anything(),
      ),
    );

    rerender(
      <AvailableModelsProvider>
        <ChatPanel currentUser={currentUser} initialConversationId={explicit.id} />
      </AvailableModelsProvider>,
    );
    expect(await screen.findByText('Explicit response wins')).toBeDefined();

    resolveInitial?.(makeLatestExchange(initial));
    await waitFor(() => expect(screen.queryByText('Initial late response')).toBeNull());
  });

  it('hydrates a selected summary while preserving its sidebar row and recency', async () => {
    const selected = makeConversation('summary-select', 'Hydrated selected response', {
      title: 'Summary-only chat',
      updated_at: '2026-09-11T12:00:02.000Z',
    });
    const initial = makeConversation('bootstrap', 'Bootstrap response', {
      title: 'Bootstrap chat',
      updated_at: '2026-09-11T12:00:03.000Z',
    });
    apiMock.listConversationSummaries.mockImplementation(
      (_workspaceId: unknown, options: { limit?: number; owner_scope?: string }) => {
        if (options.owner_scope === 'self' && options.limit === 1) {
          return Promise.resolve([makeSummary(initial.id, initial.title)]);
        }
        if (options.owner_scope === 'self')
          return Promise.resolve([makeSummary(selected.id, selected.title)]);
        return Promise.resolve([]);
      },
    );
    apiMock.getConversationLatestExchange.mockImplementation((id: string) =>
      Promise.resolve(makeLatestExchange(id === selected.id ? selected : initial)),
    );

    renderChatPanel(<ChatPanel currentUser={currentUser} />);
    expect(await screen.findByText('Bootstrap response')).toBeDefined();
    const row = await waitFor(() => {
      const matching = Array.from(document.querySelectorAll('.chat-conversation-item')).find(
        (item) => item.textContent?.includes(selected.title),
      );
      expect(matching).toBeTruthy();
      return matching as HTMLElement;
    });

    fireEvent.click(row);
    expect(await screen.findByText('Hydrated selected response')).toBeDefined();
    expect(
      Array.from(document.querySelectorAll('.chat-conversation-item')).filter((item) =>
        item.textContent?.includes(selected.title),
      ),
    ).toHaveLength(1);
  });

  it('keeps a deleted direct-detail row tombstoned when the pending sidebar page returns it', async () => {
    let releaseSidebarPage: ((rows: ConversationSummary[]) => void) | undefined;
    const detail = makeConversation('delete-tombstone', 'Delete me', {
      title: 'Delete pending sidebar row',
      updated_at: '2026-09-11T12:00:00.000Z',
    });
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(detail));
    apiMock.listConversationSummaries.mockImplementation(
      (_workspaceId: unknown, options: { limit?: number }) => {
        if (options.limit === 1) return Promise.resolve([]);
        return new Promise<ConversationSummary[]>((resolve) => (releaseSidebarPage = resolve));
      },
    );

    renderChatPanel(<ChatPanel currentUser={currentUser} initialConversationId={detail.id} />);
    expect(await screen.findByText('Delete me')).toBeDefined();
    await waitFor(() => expect(releaseSidebarPage).toBeDefined());
    await userEvent.setup().click(screen.getByTitle('Delete'));
    await userEvent.setup().click(screen.getByTitle('Confirm delete'));
    await waitFor(() =>
      expect(apiMock.deleteConversation).toHaveBeenCalledWith(detail.id, undefined),
    );

    releaseSidebarPage?.([makeSummary(detail.id, detail.title)]);
    await waitFor(() =>
      expect(
        Array.from(document.querySelectorAll('.chat-conversation-item')).filter((item) =>
          item.textContent?.includes(detail.title),
        ),
      ).toHaveLength(0),
    );
  });

  it('continues cursor hydration after a user creates a chat while the first sidebar page is pending', async () => {
    let releaseFirstPage: ((rows: ConversationSummary[]) => void) | undefined;
    const bootstrap = makeConversation('cursor-bootstrap', 'Bootstrap stays visible', {
      title: 'Bootstrap chat',
      updated_at: '2026-09-11T12:00:02.000Z',
    });
    const created = makeConversation('cursor-created', 'Created chat stays active', {
      title: 'Created while loading',
      updated_at: '2026-09-11T12:00:03.000Z',
    });
    const later = makeSummary('cursor-later', 'Later cursor row', {
      updated_at: '2026-09-10T12:00:00.000Z',
    });
    const firstPage = Array.from({ length: 50 }, (_, index) =>
      makeSummary(`cursor-page-${index}`, `Cursor page ${index}`, {
        updated_at: `2026-09-11T11:${String(index).padStart(2, '0')}:00.000Z`,
      }),
    );
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(bootstrap));
    apiMock.createConversation.mockResolvedValue(created);
    apiMock.listConversationSummaries
      .mockImplementationOnce(
        () => new Promise<ConversationSummary[]>((resolve) => (releaseFirstPage = resolve)),
      )
      .mockResolvedValueOnce([later]);

    renderChatPanel(<ChatPanel currentUser={currentUser} initialConversationId={bootstrap.id} />);
    expect(await screen.findByText('Bootstrap stays visible')).toBeDefined();
    await waitFor(() => expect(releaseFirstPage).toBeDefined());
    await userEvent.setup().click(screen.getByTitle('Start a new conversation'));
    expect(await screen.findByText('Created chat stays active')).toBeDefined();
    expect(apiMock.listConversationSummaries).toHaveBeenCalledTimes(1);

    releaseFirstPage?.(firstPage);
    await waitFor(() =>
      expect(apiMock.listConversationSummaries).toHaveBeenNthCalledWith(
        2,
        undefined,
        expect.objectContaining({
          limit: 50,
          cursorId: firstPage[firstPage.length - 1].id,
          cursorUpdatedAt: firstPage[firstPage.length - 1].updated_at,
        }),
        expect.any(AbortSignal),
      ),
    );
    expect(await screen.findByText(later.title)).toBeDefined();
    expect(screen.getByText('Created chat stays active')).toBeDefined();
  });

  it('keeps fresh-chat bubble skeletons until an adopted conversation is ready', async () => {
    const current = makeConversation('fresh-current', 'Current reply', {
      model: 'openai::gpt-test',
    });
    const created = makeConversation('fresh-created', 'Fresh reply', { model: 'openai::gpt-test' });
    let resolveCreate: ((conversation: Conversation) => void) | undefined;
    vi.mocked(globalThis.fetch).mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        models: [
          { id: 'gpt-test', name: 'Test model', provider: 'openai', context_limit: 128_000 },
        ],
        default_model: 'gpt-test',
        current_model: 'gpt-test',
        allowed_models: ['gpt-test'],
        allowed_openapi_models: [],
      }),
    } as Response);
    apiMock.getConversationLatestExchange.mockImplementation((id: string) => {
      if (id === current.id) return Promise.resolve(makeLatestExchange(current));
      throw new Error(`Unexpected latest-exchange request for ${id}`);
    });
    apiMock.createConversation.mockImplementation(
      () => new Promise<Conversation>((resolve) => (resolveCreate = resolve)),
    );

    renderChatPanel(<ChatPanel currentUser={currentUser} initialConversationId={current.id} />);
    expect(await screen.findByText('Current reply')).toBeDefined();

    await userEvent.setup().click(screen.getByTitle('Start a new conversation'));
    expect(document.querySelector('.chat-message-skeleton-list')).not.toBeNull();
    expect(document.querySelector('#chat-window-main-loading')).toBeNull();
    expect(apiMock.createConversation).toHaveBeenCalledWith(
      { model: 'openai::gpt-test' },
      undefined,
    );

    resolveCreate?.(created);
    expect(await screen.findByText('Fresh reply')).toBeDefined();
    expect(document.querySelector('#chat-window-main-loading')).toBeNull();
    expect(apiMock.getConversationLatestExchange).not.toHaveBeenCalledWith(
      created.id,
      undefined,
      expect.anything(),
    );
    expect(screen.getByLabelText('Message').hasAttribute('disabled')).toBe(false);
  });

  it('uses the server fallback when the active standalone model is unavailable', async () => {
    const current = makeConversation('missing-model', 'Current reply', {
      model: 'personal-default',
    });
    const created = makeConversation('server-default', 'Fresh reply');
    vi.mocked(globalThis.fetch).mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        models: [
          { id: 'gpt-test', name: 'Test model', provider: 'openai', context_limit: 128_000 },
        ],
        default_model: 'gpt-test',
        current_model: 'gpt-test',
        allowed_models: ['gpt-test'],
        allowed_openapi_models: [],
      }),
    } as Response);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(current));
    apiMock.createConversation.mockResolvedValue(created);

    renderChatPanel(<ChatPanel currentUser={currentUser} initialConversationId={current.id} />);
    expect(await screen.findByText('Current reply')).toBeDefined();

    await userEvent.setup().click(screen.getByTitle('Start a new conversation'));

    expect(apiMock.createConversation).toHaveBeenCalledWith(undefined, undefined);
  });

  it.each([true, false])(
    'blocks unknown context rather than guessing 8192 and directs only desktop to local settings (%s)',
    async (personalOnly) => {
      const current = makeConversation('generic-unknown-context', 'Compatible reply', {
        model: 'openai_compatible::CaseSensitive/Model',
        total_tokens: 4_000,
      });
      vi.mocked(globalThis.fetch).mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          models: [
            {
              id: 'CaseSensitive/Model',
              name: 'CaseSensitive/Model',
              provider: 'openai_compatible',
              context_limit: null,
            },
          ],
          default_model: 'CaseSensitive/Model',
          current_model: 'CaseSensitive/Model',
          allowed_models: ['CaseSensitive/Model'],
          allowed_openapi_models: [],
        }),
      } as Response);
      apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(current));

      renderChatPanel(
        <ChatPanel
          personalOnly={personalOnly}
          currentUser={currentUser}
          initialConversationId={current.id}
        />,
      );

      expect(await screen.findByText('Compatible reply')).toBeDefined();
      expect(await screen.findByText('Context unknown')).toBeDefined();
      expect(screen.queryByText(/4,000 \/ 8,192 tokens/)).toBeNull();
      await userEvent.setup().type(await screen.findByLabelText('Message'), 'Try');
      fireEvent.click(screen.getByTitle('Send message'));
      expect(
        await screen.findByText(personalOnly ? /Settings > AI provider/ : /Ask an administrator/),
      ).toBeDefined();
      expect(apiMock.enqueueConversationMessage).not.toHaveBeenCalled();
    },
  );

  it('shows unknown context when an explicit compatible-provider model is absent from discovery', async () => {
    const current = makeConversation('generic-absent-context', 'Compatible reply', {
      model: 'openai_compatible::shared-id',
      total_tokens: 4_000,
    });
    vi.mocked(globalThis.fetch).mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        models: [
          { id: 'shared-id', name: 'OpenAI model', provider: 'openai', context_limit: 128_000 },
        ],
        default_model: 'shared-id',
        current_model: 'shared-id',
        allowed_models: ['shared-id'],
        allowed_openapi_models: [],
      }),
    } as Response);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(current));

    renderChatPanel(<ChatPanel currentUser={currentUser} initialConversationId={current.id} />);

    expect(await screen.findByText('Compatible reply')).toBeDefined();
    expect(await screen.findByText('Context unknown')).toBeDefined();
    expect(screen.queryByText(/4,000 \/ 128,000 tokens/)).toBeNull();
  });

  it('never guesses a desktop context size when the model list fails to load', async () => {
    const current = makeConversation('unlisted', 'Earlier reply', {
      model: 'openai::saved',
      total_tokens: 9_000,
    });
    vi.mocked(globalThis.fetch).mockRejectedValue(new TypeError('offline'));
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(current));

    renderChatPanel(
      <ChatPanel personalOnly currentUser={currentUser} initialConversationId={current.id} />,
    );

    expect(await screen.findByText('Earlier reply')).toBeDefined();
    expect(await screen.findByText('Context unknown')).toBeDefined();
  });

  it.each(['openai', 'anthropic', 'ollama'])(
    'never guesses an unknown desktop context size and lets the service explain it (%s)',
    async (provider) => {
      const current = makeConversation('unsized', 'Earlier reply', {
        model: `${provider}::saved`,
        total_tokens: 9_000,
      });
      vi.mocked(globalThis.fetch).mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          models: [{ id: 'saved', name: 'Saved model', provider, context_limit: null }],
          default_model: 'saved',
          current_model: 'saved',
          allowed_models: [`${provider}::saved`],
          allowed_openapi_models: [],
        }),
      } as Response);
      apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(current));

      renderChatPanel(
        <ChatPanel personalOnly currentUser={currentUser} initialConversationId={current.id} />,
      );

      expect(await screen.findByText('Earlier reply')).toBeDefined();
      expect(await screen.findByText('Context unknown')).toBeDefined();
      await userEvent.setup().type(await screen.findByLabelText('Message'), 'Go on');
      fireEvent.click(screen.getByTitle('Send message'));
      await waitFor(() => expect(apiMock.sendMessageBackground).toHaveBeenCalled());
    },
  );

  it('continues an older desktop chat with the saved model and its context size', async () => {
    const current = makeConversation('older-provider', 'Earlier reply', {
      model: 'saved',
      total_tokens: 4_000,
    });
    vi.mocked(globalThis.fetch).mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        models: [
          { id: 'saved', name: 'Saved model', provider: 'anthropic', context_limit: 128_000 },
        ],
        default_model: 'saved',
        current_model: 'saved',
        allowed_models: ['anthropic::saved'],
        allowed_openapi_models: [],
      }),
    } as Response);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(current));

    renderChatPanel(
      <ChatPanel personalOnly currentUser={currentUser} initialConversationId={current.id} />,
    );

    expect(await screen.findByText('Earlier reply')).toBeDefined();
    await waitFor(() => expect(screen.queryByText('Context unknown')).toBeNull());
    await userEvent.setup().type(await screen.findByLabelText('Message'), 'Go on');
    fireEvent.click(screen.getByTitle('Send message'));
    await waitFor(() => expect(apiMock.sendMessageBackground).toHaveBeenCalled());
  });

  it('updates the standalone window selector after a successful model change without full hydration', async () => {
    const current = makeConversation('window-only-model', 'Window-only reply', {
      model: 'old-model',
    });
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(current));
    apiMock.updateConversationModel.mockResolvedValue({
      ...current,
      model: 'sol-model',
      updated_at: '2026-09-11T12:01:00.000Z',
    });
    vi.mocked(globalThis.fetch).mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        models: [
          { id: 'old-model', name: 'Old', selector_label: 'Old', provider: 'openai' },
          { id: 'sol-model', name: 'Sol', selector_label: 'Sol', provider: 'openai' },
        ],
        default_model: 'old-model',
        current_model: 'old-model',
        allowed_models: ['old-model', 'sol-model'],
        allowed_openapi_models: [],
      }),
    } as Response);

    renderChatPanel(<ChatPanel currentUser={currentUser} initialConversationId={current.id} />);

    expect(await screen.findByTitle('Old')).toBeDefined();
    await userEvent.setup().click(screen.getByTitle('Old'));
    await userEvent.setup().type(screen.getByLabelText('Filter models'), 'Sol');
    await userEvent.setup().click(screen.getByTitle('sol-model'));

    await waitFor(() => expect(apiMock.updateConversationModel).toHaveBeenCalledTimes(1));
    expect(await screen.findByTitle('Sol')).toBeDefined();
    expect(apiMock.getConversation).not.toHaveBeenCalled();
  });

  it('renders ModelSelector with friendly label on Desktop when verified models exist', async () => {
    const emptyChat = makeConversation('desktop-codex-chat', '', {
      model: 'openai_codex::gpt-6.2-sol',
      messages: [],
    });
    apiMock.getConversation.mockResolvedValue(emptyChat);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(emptyChat));
    apiMock.listConversationSummaries.mockResolvedValue([
      makeSummary(emptyChat.id, 'Untitled Chat'),
    ]);
    vi.mocked(globalThis.fetch).mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        models: [
          {
            id: 'gpt-6.2-sol',
            name: 'GPT 6.2 Sol',
            display_name: '6.2 Sol',
            selector_label: 'OpenAI Codex GPT 6.2 Sol',
            model_provider_label: 'OpenAI Codex',
            host_provider_label: 'OpenAI Codex',
            provider: 'openai_codex',
            context_limit: 272_000,
          },
        ],
        default_model: 'gpt-6.2-sol',
        automatic_default_model: 'openai_codex::gpt-6.2-sol',
        current_model: 'gpt-6.2-sol',
        allowed_models: ['openai_codex::gpt-6.2-sol'],
        allowed_openapi_models: [],
      }),
    } as Response);

    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        personalOnly
        activeProviderModel="GPT 6.2 Sol"
        initialConversationId={emptyChat.id}
      />,
    );

    expect(await screen.findByTitle('OpenAI Codex GPT 6.2 Sol')).toBeDefined();
  });

  it('shows unavailable status, blocks sending, and keeps draft editable for unadmitted non-empty Desktop chats', async () => {
    const historyChat = makeConversation('desktop-unavailable-history', 'Old reply', {
      model: 'ollama::old',
    });
    apiMock.getConversation.mockResolvedValue(historyChat);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(historyChat));
    apiMock.listConversationSummaries.mockResolvedValue([makeSummary(historyChat.id, 'Old chat')]);
    apiMock.updateConversationModel.mockResolvedValue({
      ...historyChat,
      model: 'openai_codex::gpt-6.2-sol',
      updated_at: '2026-12-30T22:05:00.000Z',
    });
    vi.mocked(globalThis.fetch).mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        models: [
          {
            id: 'gpt-6.2-sol',
            name: 'GPT 6.2 Sol',
            selector_label: 'OpenAI Codex GPT 6.2 Sol',
            provider: 'openai_codex',
            context_limit: 272_000,
          },
        ],
        default_model: 'gpt-6.2-sol',
        automatic_default_model: 'openai_codex::gpt-6.2-sol',
        current_model: 'gpt-6.2-sol',
        allowed_models: ['openai_codex::gpt-6.2-sol'],
        allowed_openapi_models: [],
      }),
    } as Response);

    const onDesktopActiveModelChange = vi.fn();
    renderChatPanel(
      <ChatPanel
        desktop
        currentUser={currentUser}
        personalOnly
        activeProviderModel="GPT 6.2 Sol"
        initialConversationId={historyChat.id}
        onDesktopActiveModelChange={onDesktopActiveModelChange}
      />,
    );

    const notice = await screen.findByText(
      "This chat's model is no longer available. Choose another model to continue.",
    );
    expect(notice.closest('#desktop-chat-model-unavailable')?.getAttribute('role')).toBe('status');
    expect(screen.getByText('Context unknown')).toBeDefined();
    expect(screen.getByRole('button', { name: 'Model: Unavailable: old' })).toBeTruthy();

    const input = screen.getByLabelText('Message');
    await userEvent.setup().type(input, 'Keep this draft');
    const sendButton = screen.getByRole('button', { name: 'Choose another model to continue' });
    expect(sendButton.hasAttribute('disabled')).toBe(true);
    expect(sendButton.getAttribute('aria-describedby')).toBe('desktop-chat-model-unavailable');
    expect(onDesktopActiveModelChange).toHaveBeenCalledWith({
      status: 'unavailable',
      modelId: 'old',
      provider: 'ollama',
    });

    await userEvent.setup().click(screen.getByRole('button', { name: 'Model: Unavailable: old' }));
    const menuItem = document.querySelector<HTMLButtonElement>(
      '.model-selector-dropdown-inner button.model-selector-item',
    );
    expect(menuItem).toBeTruthy();
    await userEvent.setup().click(menuItem as HTMLButtonElement);
    await waitFor(() =>
      expect(apiMock.updateConversationModel).toHaveBeenCalledWith(
        historyChat.id,
        'gpt-6.2-sol',
        undefined,
        'openai_codex',
      ),
    );
    await waitFor(() =>
      expect(document.getElementById('desktop-chat-model-unavailable')).toBeNull(),
    );
    expect(input.textContent).toBe('Keep this draft');
    expect(screen.getByRole('button', { name: 'Send message' }).hasAttribute('disabled')).toBe(
      false,
    );
  });

  it('uses the active chat provider for provider errors', async () => {
    const claudeChat = makeConversation('desktop-claude-chat', 'Earlier answer', {
      model: 'claude_code::claude-opus-4-6',
    });
    apiMock.getConversation.mockResolvedValue(claudeChat);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(claudeChat));
    apiMock.listConversationSummaries.mockResolvedValue([
      makeSummary(claudeChat.id, 'Claude chat'),
    ]);
    apiMock.streamChatTask.mockImplementationOnce(async function* () {
      yield {
        type: 'completion',
        status: 'failed',
        error: { code: 'model_unavailable', message: 'Model removed' },
      };
    });
    vi.mocked(globalThis.fetch).mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        models: [
          {
            id: 'gpt-6.2-sol',
            name: 'GPT 6.2 Sol',
            selector_label: 'OpenAI Codex GPT 6.2 Sol',
            provider: 'openai_codex',
            context_limit: 272_000,
          },
          {
            id: 'claude-opus-4-6',
            name: 'Claude Opus 4.6',
            selector_label: 'Claude Code Claude Opus 4.6',
            provider: 'claude_code',
            context_limit: 200_000,
          },
        ],
        default_model: 'gpt-6.2-sol',
        automatic_default_model: 'openai_codex::gpt-6.2-sol',
        current_model: 'gpt-6.2-sol',
        allowed_models: ['openai_codex::gpt-6.2-sol', 'claude_code::claude-opus-4-6'],
        allowed_openapi_models: [],
      }),
    } as Response);

    const onDesktopProviderError = vi.fn();
    const onDesktopActiveModelChange = vi.fn();
    renderChatPanel(
      <ChatPanel
        desktop
        currentUser={currentUser}
        personalOnly
        activeProviderModel="GPT 6.2 Sol"
        initialConversationId={claudeChat.id}
        onDesktopProviderError={onDesktopProviderError}
        onDesktopActiveModelChange={onDesktopActiveModelChange}
      />,
    );

    expect(await screen.findByTitle('Claude Code Claude Opus 4.6')).toBeDefined();
    expect(onDesktopActiveModelChange).toHaveBeenCalledWith({
      status: 'ready',
      modelId: 'claude-opus-4-6',
      modelName: 'Claude Opus 4.6',
      provider: 'claude_code',
    });

    const input = screen.getByLabelText('Message');
    await userEvent.setup().type(input, 'Check error provider');
    fireEvent.keyDown(input, { key: 'Enter', ctrlKey: true });
    await waitFor(() =>
      expect(onDesktopProviderError).toHaveBeenCalledWith('model_unavailable', 'claude_code'),
    );
    expect(document.querySelector('.chat-error')).toBeNull();
  });

  it('shows Loading models while Desktop models are loading instead of flashing the default', async () => {
    const historyChat = makeConversation('desktop-loading-chat', 'Earlier answer', {
      model: 'claude_code::claude-opus-4-6',
    });
    apiMock.getConversation.mockResolvedValue(historyChat);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(historyChat));
    let resolveModels!: (response: Response) => void;
    vi.mocked(globalThis.fetch).mockReturnValueOnce(
      new Promise<Response>((resolve) => {
        resolveModels = resolve;
      }),
    );

    const onDesktopActiveModelChange = vi.fn();
    renderChatPanel(
      <ChatPanel
        desktop
        currentUser={currentUser}
        personalOnly
        activeProviderModel="GPT 6.2 Sol"
        initialConversationId={historyChat.id}
        onDesktopActiveModelChange={onDesktopActiveModelChange}
      />,
    );

    await screen.findByText('Earlier answer');
    const modelTrigger = document.querySelector(
      '[data-chat-composer-model] button.model-selector-trigger[disabled]',
    );
    expect(modelTrigger).not.toBeNull();
    expect(modelTrigger?.getAttribute('title')).toBe('Loading models...');
    expect(modelTrigger?.textContent).toContain('Loading...');
    expect(modelTrigger?.textContent).not.toContain('GPT 6.2 Sol');
    expect(onDesktopActiveModelChange).toHaveBeenCalledWith({
      status: 'checking',
      modelId: 'claude-opus-4-6',
      provider: 'claude_code',
    });
    const input = screen.getByLabelText('Message');
    await userEvent.setup().type(input, 'Hello');
    expect(
      screen.getByRole('button', { name: 'Checking available models…' }).hasAttribute('disabled'),
    ).toBe(true);
    fireEvent.keyDown(input, { key: 'Enter', ctrlKey: true });
    expect(apiMock.sendMessageBackground).not.toHaveBeenCalled();

    await act(async () => {
      resolveModels({
        ok: true,
        json: async () => ({
          models: [
            {
              id: 'claude-opus-4-6',
              name: 'Claude Opus 4.6',
              selector_label: 'Claude Code Claude Opus 4.6',
              provider: 'claude_code',
              context_limit: 200_000,
            },
          ],
          default_model: 'claude-opus-4-6',
          allowed_models: ['claude_code::claude-opus-4-6'],
          allowed_openapi_models: [],
        }),
      } as Response);
    });
    expect(await screen.findByTitle('Claude Code Claude Opus 4.6')).toBeDefined();
    expect(onDesktopActiveModelChange).toHaveBeenCalledWith({
      status: 'ready',
      modelId: 'claude-opus-4-6',
      modelName: 'Claude Opus 4.6',
      provider: 'claude_code',
    });
    expect(screen.getByRole('button', { name: 'Send message' }).hasAttribute('disabled')).toBe(
      false,
    );
  });

  it('reports checking before restored history and catalog settle, then ready', async () => {
    const chat = makeConversation('desktop-pending-restore', 'Earlier answer', {
      model: 'claude_code::claude-opus-4-6',
    });
    let resolveHistory!: (value: ReturnType<typeof makeLatestExchange>) => void;
    let resolveModels!: (value: Response) => void;
    apiMock.getConversationLatestExchange.mockReturnValue(
      new Promise((resolve) => {
        resolveHistory = resolve;
      }),
    );
    vi.mocked(globalThis.fetch).mockReturnValueOnce(
      new Promise((resolve) => {
        resolveModels = resolve;
      }),
    );
    const onDesktopActiveModelChange = vi.fn();
    renderChatPanel(
      <ChatPanel
        desktop
        currentUser={currentUser}
        personalOnly
        initialConversationId={chat.id}
        onDesktopActiveModelChange={onDesktopActiveModelChange}
      />,
    );
    await waitFor(() => expect(apiMock.getConversationLatestExchange).toHaveBeenCalled());
    expect(onDesktopActiveModelChange).toHaveBeenLastCalledWith({ status: 'checking' });
    await act(async () => {
      resolveHistory(makeLatestExchange(chat));
      resolveModels(
        Response.json({
          models: [{ id: 'claude-opus-4-6', name: 'Claude Opus 4.6', provider: 'claude_code' }],
          default_model: 'claude-opus-4-6',
          allowed_models: ['claude_code::claude-opus-4-6'],
          allowed_openapi_models: [],
        }),
      );
    });
    await waitFor(() =>
      expect(onDesktopActiveModelChange).toHaveBeenLastCalledWith({
        status: 'ready',
        modelId: 'claude-opus-4-6',
        modelName: 'Claude Opus 4.6',
        provider: 'claude_code',
      }),
    );
  });

  it('reports a restored chat as unverified when the catalog fails', async () => {
    const chat = makeConversation('desktop-offline-restore', 'Earlier answer', {
      model: 'claude_code::claude-opus-4-6',
    });
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(chat));
    vi.mocked(globalThis.fetch).mockRejectedValueOnce(new TypeError('offline'));
    const onDesktopActiveModelChange = vi.fn();
    renderChatPanel(
      <ChatPanel
        desktop
        currentUser={currentUser}
        personalOnly
        initialConversationId={chat.id}
        onDesktopActiveModelChange={onDesktopActiveModelChange}
      />,
    );
    await waitFor(() =>
      expect(onDesktopActiveModelChange).toHaveBeenLastCalledWith({
        status: 'unverified',
        modelId: 'claude-opus-4-6',
        provider: 'claude_code',
      }),
    );
    expect(onDesktopActiveModelChange).not.toHaveBeenCalledWith(null);
  });

  it('keeps an unavailable chat blocked until a refresh admits its model', async () => {
    const chat = makeConversation('desktop-refresh-unavailable', 'Old reply', {
      model: 'ollama::old',
    });
    apiMock.getConversation.mockResolvedValue(chat);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(chat));
    let resolveRefresh!: (response: Response) => void;
    const response = (models: Array<{ id: string; name: string; provider: string }>) =>
      ({
        ok: true,
        json: async () => ({
          models,
          default_model: 'gpt-6.2-sol',
          allowed_models: models.map((model) => `${model.provider}::${model.id}`),
          allowed_openapi_models: [],
        }),
      }) as Response;
    let modelRequests = 0;
    const previousFetch = vi.mocked(globalThis.fetch).getMockImplementation();
    vi.mocked(globalThis.fetch).mockImplementation((input) => {
      if (!String(input).includes('/indexes/chat/available-models')) {
        return Promise.resolve(Response.json({ options: {}, selected: [] }));
      }
      modelRequests += 1;
      return modelRequests === 1
        ? Promise.resolve(response([{ id: 'gpt-6.2-sol', name: 'Sol', provider: 'openai_codex' }]))
        : new Promise<Response>((resolve) => {
            resolveRefresh = resolve;
          });
    });
    function RefreshButton() {
      const { refresh } = useAvailableModels();
      return <button onClick={() => refresh(true)}>Refresh catalog</button>;
    }
    const onDesktopActiveModelChange = vi.fn();
    renderChatPanel(
      <>
        <RefreshButton />
        <ChatPanel
          desktop
          currentUser={currentUser}
          personalOnly
          initialConversationId={chat.id}
          onDesktopActiveModelChange={onDesktopActiveModelChange}
        />
      </>,
    );
    await screen.findByRole('button', { name: 'Choose another model to continue' });
    fireEvent.click(screen.getByRole('button', { name: 'Refresh catalog' }));
    await waitFor(() => expect(modelRequests).toBe(2));
    expect(document.getElementById('desktop-chat-model-unavailable')).not.toBeNull();
    expect(
      screen
        .getByRole('button', { name: 'Choose another model to continue' })
        .hasAttribute('disabled'),
    ).toBe(true);
    expect(onDesktopActiveModelChange).toHaveBeenLastCalledWith({
      status: 'unavailable',
      modelId: 'old',
      provider: 'ollama',
    });
    await act(async () =>
      resolveRefresh(response([{ id: 'old', name: 'Old', provider: 'ollama' }])),
    );
    await waitFor(() =>
      expect(document.getElementById('desktop-chat-model-unavailable')).toBeNull(),
    );
    expect(onDesktopActiveModelChange).toHaveBeenLastCalledWith({
      status: 'ready',
      modelId: 'old',
      modelName: 'Old',
      provider: 'ollama',
    });
    if (previousFetch) vi.mocked(globalThis.fetch).mockImplementation(previousFetch);
  });

  it('reconciles an empty Desktop chat with a stale model reactively without touching non-empty chats', async () => {
    const emptyStale = makeConversation('desktop-stale-empty', '', {
      model: 'gpt-4-turbo',
      messages: [],
    });
    const nonEmptyStale = makeConversation('desktop-stale-history', 'Old reply', {
      model: 'ollama::old',
    });
    const modelsPayload = {
      models: [
        {
          id: 'gpt-6.2-sol',
          name: 'GPT 6.2 Sol',
          selector_label: 'OpenAI Codex GPT 6.2 Sol',
          provider: 'openai_codex',
          context_limit: 272_000,
        },
      ],
      default_model: 'gpt-6.2-sol',
      automatic_default_model: 'openai_codex::gpt-6.2-sol',
      current_model: 'gpt-6.2-sol',
      allowed_models: ['openai_codex::gpt-6.2-sol'],
      allowed_openapi_models: [],
    };
    apiMock.getConversation.mockImplementation(async (id: string) =>
      id === emptyStale.id ? emptyStale : nonEmptyStale,
    );
    apiMock.getConversationLatestExchange.mockImplementation(async (id: string) =>
      makeLatestExchange(id === emptyStale.id ? emptyStale : nonEmptyStale),
    );
    apiMock.updateConversationModel.mockResolvedValue({
      ...emptyStale,
      model: 'openai_codex::gpt-6.2-sol',
      updated_at: '2026-12-30T22:01:00.000Z',
    });
    vi.mocked(globalThis.fetch).mockResolvedValueOnce({
      ok: true,
      json: async () => modelsPayload,
    } as Response);

    const view = renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        personalOnly
        activeProviderModel="GPT 6.2 Sol"
        initialConversationId={emptyStale.id}
      />,
    );

    await waitFor(() =>
      expect(apiMock.updateConversationModel).toHaveBeenCalledWith(
        emptyStale.id,
        'gpt-6.2-sol',
        undefined,
        'openai_codex',
        { onlyIfEmpty: true, expectedModel: 'gpt-4-turbo' },
      ),
    );

    view.unmount();
    apiMock.updateConversationModel.mockClear();
    vi.mocked(globalThis.fetch).mockResolvedValueOnce({
      ok: true,
      json: async () => modelsPayload,
    } as Response);

    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        personalOnly
        activeProviderModel="GPT 6.2 Sol"
        initialConversationId={nonEmptyStale.id}
      />,
    );

    await screen.findByText('Old reply');
    await waitFor(() => expect(globalThis.fetch).toHaveBeenCalledTimes(2));
    expect(apiMock.updateConversationModel).not.toHaveBeenCalled();
  });

  it('reconciles an empty Desktop chat before sending when models finish loading on send', async () => {
    const emptyStale = makeConversation('desktop-race-empty', '', {
      model: 'gpt-4-turbo',
      messages: [],
    });
    let resolveModels!: (response: Response) => void;
    const modelsPromise = new Promise<Response>((resolve) => {
      resolveModels = resolve;
    });
    apiMock.getConversation.mockResolvedValue(emptyStale);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(emptyStale));
    apiMock.updateConversationModel.mockResolvedValue({
      ...emptyStale,
      model: 'openai_codex::gpt-6.2-sol',
      updated_at: '2026-12-30T22:02:00.000Z',
    });
    vi.mocked(globalThis.fetch).mockReturnValueOnce(modelsPromise);

    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        personalOnly
        activeProviderModel="GPT 6.2 Sol"
        initialConversationId={emptyStale.id}
      />,
    );

    const input = await screen.findByLabelText('Message');
    await userEvent.setup().type(input, 'Hello!');
    fireEvent.keyDown(input, { key: 'Enter', ctrlKey: true });

    await act(async () => {
      resolveModels({
        ok: true,
        json: async () => ({
          models: [
            {
              id: 'gpt-6.2-sol',
              name: 'GPT 6.2 Sol',
              selector_label: 'OpenAI Codex GPT 6.2 Sol',
              provider: 'openai_codex',
              context_limit: 272_000,
            },
          ],
          default_model: 'gpt-6.2-sol',
          automatic_default_model: 'openai_codex::gpt-6.2-sol',
          current_model: 'gpt-6.2-sol',
          allowed_models: ['openai_codex::gpt-6.2-sol'],
          allowed_openapi_models: [],
        }),
      } as Response);
    });

    await waitFor(() =>
      expect(apiMock.updateConversationModel).toHaveBeenCalledWith(
        emptyStale.id,
        'gpt-6.2-sol',
        undefined,
        'openai_codex',
        { onlyIfEmpty: true, expectedModel: 'gpt-4-turbo' },
      ),
    );
    await waitFor(() =>
      expect(apiMock.sendMessageBackground).toHaveBeenCalledWith(
        emptyStale.id,
        'Hello!',
        undefined,
      ),
    );
  });

  it('applies an in-flight empty-chat reconciliation response even after a rerender', async () => {
    const emptyStale = makeConversation('desktop-rerender-empty', '', {
      model: 'gpt-4-turbo',
      messages: [],
    });
    let resolvePatch!: (conversation: Conversation) => void;
    apiMock.getConversation.mockResolvedValue(emptyStale);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(emptyStale));
    apiMock.updateConversationModel.mockReturnValueOnce(
      new Promise<Conversation>((resolve) => {
        resolvePatch = resolve;
      }),
    );
    vi.mocked(globalThis.fetch).mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        models: [
          {
            id: 'gpt-6.2-sol',
            name: 'GPT 6.2 Sol',
            selector_label: 'OpenAI Codex GPT 6.2 Sol',
            provider: 'openai_codex',
            context_limit: 272_000,
          },
        ],
        default_model: 'gpt-6.2-sol',
        automatic_default_model: 'openai_codex::gpt-6.2-sol',
        current_model: 'gpt-6.2-sol',
        allowed_models: ['openai_codex::gpt-6.2-sol'],
        allowed_openapi_models: [],
      }),
    } as Response);

    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        personalOnly
        activeProviderModel="GPT 6.2 Sol"
        initialConversationId={emptyStale.id}
      />,
    );

    await waitFor(() => expect(apiMock.updateConversationModel).toHaveBeenCalledTimes(1));
    const input = await screen.findByLabelText('Message');
    await userEvent.setup().type(input, 'Draft');

    await act(async () => {
      resolvePatch({
        ...emptyStale,
        model: 'openai_codex::gpt-6.2-sol',
        updated_at: '2026-12-30T22:03:00.000Z',
      });
    });

    expect(await screen.findByTitle('OpenAI Codex GPT 6.2 Sol')).toBeDefined();
  });

  it('defers workspace new-chat model selection to the server', async () => {
    const current = makeConversation('workspace-current', 'Workspace reply', {
      model: 'openai::gpt-test',
      workspace_id: 'ws-model-policy',
    });
    const created = makeConversation('workspace-created', 'Fresh workspace reply', {
      workspace_id: 'ws-model-policy',
    });
    vi.mocked(globalThis.fetch).mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        models: [
          { id: 'gpt-test', name: 'Test model', provider: 'openai', context_limit: 128_000 },
        ],
        default_model: 'gpt-test',
        current_model: 'gpt-test',
        allowed_models: ['gpt-test'],
        allowed_openapi_models: [],
      }),
    } as Response);
    apiMock.createConversation.mockResolvedValue(created);
    apiMock.getConversation.mockResolvedValue(current);

    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-model-policy"
        workspaceChatState={makeWorkspaceChatState(current)}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
        embedded
      />,
    );
    expect(await screen.findByText('Workspace reply')).toBeDefined();

    await userEvent.setup().click(screen.getByTitle('Start a new conversation'));

    expect(apiMock.createConversation).toHaveBeenCalledWith(undefined, 'ws-model-policy');
  });

  it('preserves the first visible ready message position when programmatic anchor restoration emits a scroll event', async () => {
    window.requestAnimationFrame = vi.fn((callback: FrameRequestCallback) => {
      callback(0);
      return 1;
    });
    const conversation = makeConversation('history-anchor', 'Newest ready response', {
      messages: [
        {
          role: 'user',
          content: 'Oldest question',
          timestamp: '2026-09-11T12:00:00.000Z',
          message_id: 'anchor-oldest-user',
        },
        {
          role: 'assistant',
          content: 'Oldest response',
          timestamp: '2026-09-11T12:00:01.000Z',
          message_id: 'anchor-oldest-assistant',
        },
        {
          role: 'user',
          content: 'Visible question',
          timestamp: '2026-09-11T12:00:02.000Z',
          message_id: 'anchor-visible-user',
        },
        {
          role: 'assistant',
          content: 'Newest ready response',
          timestamp: '2026-09-11T12:00:03.000Z',
          message_id: 'anchor-visible-assistant',
        },
      ],
    });
    const firstPage = makeWindow(conversation, {
      entries: conversation.messages.slice(2).map((message, index) => ({
        index: index + 2,
        key: message.message_id ?? `anchor-${index + 2}`,
        state: 'ready' as const,
        message,
        preview: null,
      })),
      nextCursor: 'anchor-earlier',
      hasMore: true,
    });
    const earlierPage = makeWindow(conversation, {
      entries: conversation.messages.slice(0, 2).map((message, index) => ({
        index,
        key: message.message_id ?? `anchor-${index}`,
        state: 'ready' as const,
        message,
        preview: null,
      })),
      nextCursor: null,
      hasMore: false,
    });
    let releaseEarlierPage: ((page: ConversationMessageWindow) => void) | undefined;
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow
      .mockResolvedValueOnce(firstPage)
      .mockImplementationOnce(
        () => new Promise<ConversationMessageWindow>((resolve) => (releaseEarlierPage = resolve)),
      );

    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );

    const loadEarlier = (await screen.findByRole('button', {
      name: 'Load earlier messages',
    })) as HTMLButtonElement;
    await waitFor(() => {
      expect(apiMock.getConversationMessageWindow).toHaveBeenCalledTimes(1);
      expect(loadEarlier.disabled).toBe(false);
      expect(document.querySelector('.chat-message-deferred')).toBeNull();
    });
    const messagesRoot = document.querySelector('.chat-messages') as HTMLElement;
    let scrollTop = 200;
    let emitProgrammaticScroll = false;
    Object.defineProperty(messagesRoot, 'scrollTop', {
      configurable: true,
      get: () => scrollTop,
      set: (value: number) => {
        scrollTop = value;
        if (emitProgrammaticScroll) fireEvent.scroll(messagesRoot);
      },
    });
    Object.defineProperties(messagesRoot, {
      clientHeight: { configurable: true, value: 400 },
      scrollHeight: { configurable: true, value: 1_000 },
    });
    messagesRoot.getBoundingClientRect = () =>
      ({
        top: 100,
        bottom: 500,
        left: 0,
        right: 300,
        width: 300,
        height: 400,
        x: 0,
        y: 100,
        toJSON: () => ({}),
      }) as DOMRect;
    let prepended = false;
    let userScrolled = false;
    const messageWrappers = Array.from(
      document.querySelectorAll<HTMLElement>('[data-chat-message-key]'),
    );
    expect(messageWrappers.map((element) => element.dataset.chatMessageKey)).toEqual([
      'anchor-visible-user',
      'anchor-visible-assistant',
    ]);
    messageWrappers.forEach((wrapper) => {
      const key = wrapper.dataset.chatMessageKey;
      wrapper.getBoundingClientRect = () => {
        const top = key === 'anchor-visible-user' ? 20 : prepended ? 260 : userScrolled ? 220 : 160;
        return {
          top,
          bottom: top + 60,
          left: 0,
          right: 300,
          width: 300,
          height: 60,
          x: 0,
          y: top,
          toJSON: () => ({}),
        } as DOMRect;
      };
    });

    fireEvent.click(loadEarlier);
    userScrolled = true;
    scrollTop = 180;
    fireEvent.scroll(messagesRoot);
    emitProgrammaticScroll = true;
    prepended = true;
    releaseEarlierPage?.(earlierPage);

    await waitFor(() => expect(apiMock.getConversationMessageWindow).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(scrollTop).toBe(220));
    expect(apiMock.getConversationMessageWindow).toHaveBeenLastCalledWith(
      conversation.id,
      { cursor: 'anchor-earlier', limit: 20 },
      undefined,
      expect.objectContaining({ signal: expect.any(AbortSignal) }),
    );
  });

  it('keeps the active detail selected when summary backfill fails and retries only the backfill', async () => {
    const detail = makeConversation('backfill-active', 'Active detail remains visible', {
      title: 'Active while backfill fails',
      updated_at: '2026-09-11T12:00:00.000Z',
    });
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(detail));
    let selfAttempts = 0;
    apiMock.listConversationSummaries.mockImplementation(
      (_workspaceId: unknown, options: { owner_scope?: string }) => {
        if (options.owner_scope === 'self') {
          selfAttempts += 1;
          if (selfAttempts === 1) return Promise.reject(new Error('Sidebar request failed'));
        }
        return Promise.resolve([]);
      },
    );

    renderChatPanel(<ChatPanel currentUser={currentUser} initialConversationId={detail.id} />);

    expect(await screen.findByText('Active detail remains visible')).toBeDefined();
    const retry = await screen.findByRole('button', { name: /retry/i });
    await userEvent.setup().click(retry);

    await waitFor(() => expect(selfAttempts).toBeGreaterThanOrEqual(2));
    expect(screen.getByText('Active detail remains visible')).toBeDefined();
    expect(apiMock.getConversationLatestExchange).toHaveBeenCalledTimes(1);
  });

  it('resumes a failed second summary page from its cursor when retrying', async () => {
    const detail = makeConversation('retry-cursor-active', 'Active detail remains selected', {
      title: 'Retry cursor active',
      updated_at: '2026-09-11T12:00:02.000Z',
    });
    const firstPage = Array.from({ length: 50 }, (_, index) =>
      makeSummary(`retry-cursor-${index}`, `Retry cursor ${index}`, {
        updated_at: `2026-09-11T11:${String(index).padStart(2, '0')}:00.000Z`,
      }),
    );
    const remaining = makeSummary('retry-cursor-remaining', 'Retry loaded remaining row', {
      updated_at: '2026-09-10T12:00:00.000Z',
    });
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(detail));
    let retriedCursor = false;
    apiMock.listConversationSummaries.mockImplementation(
      (_workspaceId: unknown, options: { owner_scope?: string; cursorId?: string | null }) => {
        if (options.owner_scope !== 'self') return Promise.resolve([]);
        if (!options.cursorId) return Promise.resolve(firstPage);
        if (!retriedCursor) {
          retriedCursor = true;
          return Promise.reject(new Error('Second page failed'));
        }
        return Promise.resolve([remaining]);
      },
    );

    renderChatPanel(<ChatPanel currentUser={currentUser} initialConversationId={detail.id} />);
    expect(await screen.findByText('Active detail remains selected')).toBeDefined();
    const retry = await screen.findByRole('button', { name: /retry chats/i });
    await userEvent.setup().click(retry);

    await waitFor(() =>
      expect(
        apiMock.listConversationSummaries.mock.calls.some(
          ([, options]) =>
            options.owner_scope === 'self' &&
            options.cursorId === firstPage[firstPage.length - 1].id &&
            options.cursorUpdatedAt === firstPage[firstPage.length - 1].updated_at,
        ),
      ).toBe(true),
    );
    expect(await screen.findByText(remaining.title)).toBeDefined();
    expect(screen.getByText('Active detail remains selected')).toBeDefined();
  });

  it('renames a summary-only sidebar row without fetching its detail', async () => {
    const bootstrap = makeConversation('rename-bootstrap', 'Bootstrap response', {
      title: 'Bootstrap chat',
      updated_at: '2026-09-11T12:00:02.000Z',
    });
    const summary = makeSummary('rename-summary', 'Before summary rename', {
      updated_at: '2026-09-11T12:00:01.000Z',
    });
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(bootstrap));
    apiMock.listConversationSummaries.mockResolvedValue([summary]);
    apiMock.updateConversationTitle.mockResolvedValue({
      id: summary.id,
      title: 'After summary rename',
      updated_at: '2026-09-11T12:00:03.000Z',
    });

    renderChatPanel(<ChatPanel currentUser={currentUser} initialConversationId={bootstrap.id} />);
    expect(await screen.findByText('Bootstrap response')).toBeDefined();
    const row = await waitFor(() => {
      const matching = Array.from(document.querySelectorAll('.chat-conversation-item')).find(
        (item) => item.textContent?.includes(summary.title),
      );
      expect(matching).toBeTruthy();
      return matching as HTMLElement;
    });
    const rename = row.querySelector('[title="Rename"]') as HTMLButtonElement | null;
    expect(rename).toBeTruthy();
    await userEvent.setup().click(rename as HTMLButtonElement);
    await userEvent.setup().clear(row.querySelector('textarea') as HTMLTextAreaElement);
    await userEvent
      .setup()
      .type(row.querySelector('textarea') as HTMLTextAreaElement, 'After summary rename');
    fireEvent.keyDown(row.querySelector('textarea') as HTMLTextAreaElement, { key: 'Enter' });

    await waitFor(() =>
      expect(apiMock.updateConversationTitle).toHaveBeenCalledWith(
        summary.id,
        'After summary rename',
        undefined,
      ),
    );
    expect(await screen.findByText('After summary rename')).toBeDefined();
    expect(apiMock.getConversationLatestExchange).toHaveBeenCalledTimes(1);
  });

  it('retries an initial summaries failure and selects the recovered recent detail', async () => {
    const recovered = makeConversation('initial-retry-recovered', 'Recovered after initial retry', {
      title: 'Recovered recent chat',
      updated_at: '2026-09-11T12:00:00.000Z',
    });
    let bootstrapAttempts = 0;
    apiMock.listConversationSummaries.mockImplementation(
      (_workspaceId: unknown, options: { limit?: number; owner_scope?: string }) => {
        if (options.owner_scope === 'self' && options.limit === 1) {
          bootstrapAttempts += 1;
          if (bootstrapAttempts === 1) {
            return Promise.reject(
              Object.assign(new Error('Temporary service failure'), { status: 503 }),
            );
          }
          return Promise.resolve([makeSummary(recovered.id, recovered.title)]);
        }
        return Promise.resolve([]);
      },
    );
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(recovered));

    renderChatPanel(<ChatPanel currentUser={currentUser} />);

    const retry = await screen.findByRole('button', { name: /retry/i });
    await userEvent.setup().click(retry);

    expect(await screen.findByText('Recovered after initial retry')).toBeDefined();
    expect(
      apiMock.listConversationSummaries.mock.calls.filter(
        ([, options]) => options.limit === 1 && options.owner_scope === 'self',
      ),
    ).toHaveLength(2);
    expect(apiMock.getConversationLatestExchange).toHaveBeenCalledWith(
      recovered.id,
      undefined,
      expect.objectContaining({ signal: expect.any(AbortSignal) }),
    );
  });

  it('advances past a missing top summary to select the next recent detail', async () => {
    const missing = makeSummary('missing-top-summary', 'Missing top summary', {
      updated_at: '2026-09-11T12:00:01.000Z',
    });
    const fallback = makeSummary('fallback-summary', 'Fallback summary', {
      updated_at: '2026-09-11T12:00:00.000Z',
    });
    const fallbackDetail = makeConversation(fallback.id, 'Fallback detail selected', {
      title: fallback.title,
      updated_at: fallback.updated_at,
    });
    apiMock.listConversationSummaries.mockImplementation(
      (
        _workspaceId: unknown,
        options: { limit?: number; owner_scope?: string; cursorId?: string | null },
      ) => {
        if (options.owner_scope !== 'self' || options.limit !== 1) return Promise.resolve([]);
        return Promise.resolve(options.cursorId === missing.id ? [fallback] : [missing]);
      },
    );
    apiMock.getConversationLatestExchange.mockImplementation((id: string) => {
      if (id === missing.id) {
        return Promise.reject(Object.assign(new Error('Not found'), { status: 404 }));
      }
      return Promise.resolve(makeLatestExchange(fallbackDetail));
    });

    renderChatPanel(<ChatPanel currentUser={currentUser} />);

    expect(await screen.findByText('Fallback detail selected')).toBeDefined();
    expect(apiMock.getConversationLatestExchange.mock.calls.map(([id]) => id)).toEqual([
      missing.id,
      fallback.id,
    ]);
    expect(apiMock.listConversationSummaries).toHaveBeenNthCalledWith(
      2,
      undefined,
      expect.objectContaining({ limit: 1, cursorId: missing.id }),
      expect.any(AbortSignal),
    );
  });

  it('hydrates body-only search matches and aborts a later page when cleared', async () => {
    const now = Date.now();
    const isoMinutesBefore = (minutes: number) => new Date(now - minutes * 60_000).toISOString();
    let resolveFirstSearchPage: ((conversations: Conversation[]) => void) | undefined;
    let resolveLateSearchPage: ((conversations: Conversation[]) => void) | undefined;
    let lateSearchSignal: AbortSignal | undefined;
    const initial = makeConversation('search-bootstrap', 'Bootstrap response', {
      title: 'Bootstrap chat',
      updated_at: isoMinutesBefore(1),
    });
    const bodyMatch = makeConversation('body-match', 'Needle only exists in this message body', {
      title: 'Unrelated title',
      updated_at: isoMinutesBefore(2),
    });
    const lateMatch = makeConversation(
      'late-body-match',
      'Late needle only exists in this message body',
      {
        title: 'Late unrelated title',
        updated_at: isoMinutesBefore(3),
      },
    );
    apiMock.listConversationSummaries
      .mockResolvedValueOnce([makeSummary(initial.id, initial.title)])
      .mockResolvedValueOnce([]);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(initial));
    apiMock.listConversations.mockImplementation(
      (
        _workspaceId: unknown,
        options: { until?: string | null } | undefined,
        signal?: AbortSignal,
      ) => {
        if (options?.until) return Promise.resolve([]);
        if (!resolveFirstSearchPage) {
          return new Promise<Conversation[]>((resolve) => (resolveFirstSearchPage = resolve));
        }
        lateSearchSignal = signal;
        return new Promise<Conversation[]>((resolve) => (resolveLateSearchPage = resolve));
      },
    );

    renderChatPanel(<ChatPanel currentUser={currentUser} />);
    expect(await screen.findByText('Bootstrap response')).toBeDefined();
    const search = await screen.findByLabelText('Search conversations by title or content');
    fireEvent.change(search, { target: { value: 'needle' } });
    await waitFor(() => expect(resolveFirstSearchPage).toBeDefined());
    resolveFirstSearchPage?.([bodyMatch]);
    expect(await screen.findByText(bodyMatch.title)).toBeDefined();

    fireEvent.change(search, { target: { value: '' } });
    fireEvent.change(search, { target: { value: 'late needle' } });
    await waitFor(() => expect(lateSearchSignal).toBeDefined());
    fireEvent.change(search, { target: { value: '' } });
    await waitFor(() => expect(lateSearchSignal?.aborted).toBe(true));

    resolveLateSearchPage?.([lateMatch]);
    await waitFor(() => expect(screen.queryByText(lateMatch.title)).toBeNull());
  });

  it('does not repeat a full-prefix branch search while body pages hydrate', async () => {
    const now = Date.now();
    const isoMinutesBefore = (minutes: number) => new Date(now - minutes * 60_000).toISOString();
    const initial = makeConversation('branch-bootstrap', 'Bootstrap response', {
      title: 'Bootstrap chat',
      updated_at: isoMinutesBefore(60),
    });
    const firstPage = makeConversation('branch-page-1', 'branch needle one', {
      title: 'First branch page',
      updated_at: isoMinutesBefore(120),
    });
    const secondPage = makeConversation('branch-page-2', 'branch needle two', {
      title: 'Second branch page',
      updated_at: isoMinutesBefore(24 * 60),
    });
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(initial));
    apiMock.listConversationSummaries.mockResolvedValue([]);
    const firstHistoryPage = [
      firstPage,
      ...Array.from({ length: 49 }, (_, index) =>
        makeConversation(`branch-page-1-${index}`, `branch filler ${index}`, {
          title: `Branch filler ${index}`,
          updated_at: isoMinutesBefore(180 + index),
        }),
      ),
    ];
    let releaseSecondHistoryPage: ((conversations: Conversation[]) => void) | undefined;
    apiMock.listConversations.mockResolvedValueOnce(firstHistoryPage).mockImplementationOnce(
      () =>
        new Promise<Conversation[]>((resolve) => {
          releaseSecondHistoryPage = resolve;
        }),
    );
    apiMock.searchConversationBranches.mockResolvedValue({ matches: [] });

    renderChatPanel(<ChatPanel currentUser={currentUser} initialConversationId={initial.id} />);
    expect(await screen.findByText('Bootstrap response')).toBeDefined();
    await userEvent
      .setup()
      .click(await screen.findByRole('button', { name: 'Search chat branches' }));
    apiMock.searchConversationBranches.mockClear();
    fireEvent.change(await screen.findByLabelText('Search conversations by title or content'), {
      target: { value: 'branch needle' },
    });

    await waitFor(() => expect(releaseSecondHistoryPage).toBeDefined());
    expect(
      apiMock.searchConversationBranches.mock.calls.filter(
        ([, query]) => query === 'branch needle',
      ),
    ).toHaveLength(0);

    releaseSecondHistoryPage?.([secondPage]);
    expect(await screen.findByText(secondPage.title)).toBeDefined();
    await waitFor(() =>
      expect(
        apiMock.searchConversationBranches.mock.calls.filter(
          ([, query]) => query === 'branch needle',
        ),
      ).toHaveLength(1),
    );
    const [finalIds] = apiMock.searchConversationBranches.mock.calls.find(
      ([, query]) => query === 'branch needle',
    ) as [string[], string];
    expect(finalIds).toEqual(
      expect.arrayContaining([
        ...firstHistoryPage.map((conversation) => conversation.id),
        secondPage.id,
      ]),
    );
  });

  it('shows deferred latest previews before the first page and starts no sidebar request until it settles', async () => {
    let releaseFirstPage: ((window: ConversationMessageWindow) => void) | undefined;
    const conversation = makeConversation(
      'window-first-paint',
      'Deferred latest assistant response',
      {
        title: 'Window first paint',
      },
    );
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow.mockImplementation(
      () => new Promise<ConversationMessageWindow>((resolve) => (releaseFirstPage = resolve)),
    );

    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );

    expect(await screen.findByText('Deferred latest assistant response')).toBeDefined();
    expect(screen.getByLabelText('Message').hasAttribute('disabled')).toBe(false);
    expect(apiMock.listConversationSummaries).not.toHaveBeenCalled();
    expect(document.getElementById('chat-workbench-sidebar-loading')).toBeTruthy();
    expect(screen.queryByLabelText('Search conversations by title or content')).toBeNull();
    expect(document.querySelector('.chat-conversation-item')).toBeNull();

    await waitFor(() => expect(releaseFirstPage).toBeDefined());
    releaseFirstPage?.(makeWindow(conversation, { entries: [], nextCursor: null, hasMore: false }));
    await waitFor(() =>
      expect(apiMock.listConversationSummaries).toHaveBeenCalledWith(
        undefined,
        expect.objectContaining({ owner_scope: 'self', limit: 50 }),
        expect.any(AbortSignal),
      ),
    );
    expect(screen.getByLabelText('Search conversations by title or content')).toBeDefined();
    expect(document.querySelector('.chat-conversation-item')).toBeTruthy();
  });

  it('hydrates sidebar owner scopes independently, completing self before others', async () => {
    const conversation = makeConversation('owner-scopes', 'Owner scope preview');
    const selfPage = Array.from({ length: 50 }, (_, index) =>
      makeSummary(`self-${index}`, `Self ${index}`),
    );
    const otherPage = Array.from({ length: 50 }, (_, index) =>
      makeSummary(`other-${index}`, `Other ${index}`, { user_id: `other-${index}` }),
    );
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow.mockResolvedValue(
      makeWindow(conversation, { entries: [], nextCursor: null, hasMore: false }),
    );
    apiMock.listConversationSummaries
      .mockResolvedValueOnce(selfPage)
      .mockResolvedValueOnce([])
      .mockResolvedValueOnce(otherPage)
      .mockResolvedValueOnce([]);

    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );

    await waitFor(() => expect(apiMock.listConversationSummaries).toHaveBeenCalledTimes(4));
    expect(
      apiMock.listConversationSummaries.mock.calls.map(([, options]) => options.owner_scope),
    ).toEqual(['self', 'self', 'others', 'others']);
  });

  it('keeps the deferred transcript and composer usable when the first older page fails', async () => {
    const conversation = makeConversation('older-page-error', 'Still usable after history error');
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow.mockRejectedValue(new Error('Older page unavailable'));

    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );

    expect(await screen.findByText('Still usable after history error')).toBeDefined();
    expect(screen.getByLabelText('Message').hasAttribute('disabled')).toBe(false);
    expect(await screen.findByText('Older page unavailable')).toBeDefined();
    await waitFor(() => expect(apiMock.listConversationSummaries).toHaveBeenCalled());
  });

  it('automatically uses absolute message indexes for deferred details after an older page prepends', async () => {
    const conversation = makeConversation('absolute-index', 'Latest preview');
    const latest = makeLatestExchange(conversation);
    const deferredAtNineteen: ConversationWindowEntry = {
      ...latest.entries[1],
      index: 19,
      key: 'absolute-19',
    };
    apiMock.getConversationLatestExchange.mockResolvedValue({
      ...latest,
      total_message_count: 20,
      entries: [deferredAtNineteen],
    });
    apiMock.getConversationMessageWindow.mockResolvedValue({
      ...makeWindow(conversation),
      total_message_count: 20,
      entries: [{ ...makeWindow(conversation).entries[0], index: 0, key: 'absolute-0' }],
      next_cursor: 'older',
      has_more: true,
    });
    apiMock.getConversationWindowMessage.mockResolvedValue({
      index: 19,
      key: 'absolute-19',
      state: 'ready',
      message: conversation.messages[1],
      preview: null,
    });

    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );

    await waitFor(() =>
      expect(apiMock.getConversationWindowMessage).toHaveBeenCalledWith(
        conversation.id,
        19,
        `${conversation.id}-revision`,
        undefined,
        expect.objectContaining({ signal: expect.any(AbortSignal) }),
      ),
    );
  });

  it('shows queued deferred details as loading until each newest-first hydration settles', async () => {
    const conversation = makeConversation('sequential-details', 'Newest assistant response', {
      messages: [
        {
          role: 'user',
          content: 'Oldest question',
          timestamp: '2026-09-11T12:00:00.000Z',
          message_id: 'sequential-0',
        },
        {
          role: 'assistant',
          content: 'Middle response',
          timestamp: '2026-09-11T12:00:01.000Z',
          message_id: 'sequential-1',
        },
        {
          role: 'user',
          content: 'Newest question',
          timestamp: '2026-09-11T12:00:02.000Z',
          message_id: 'sequential-2',
        },
      ],
    });
    const deferredEntries = conversation.messages.map((message, index) => ({
      index,
      key: message.message_id ?? `sequential-${index}`,
      state: 'deferred' as const,
      message: null,
      preview: {
        role: message.role,
        content: String(message.content),
        timestamp: message.timestamp,
        message_id: message.message_id ?? null,
        content_truncated: false,
        has_details: true,
      },
    }));
    let resolveNewest: ((entry: ConversationWindowEntry) => void) | undefined;
    let resolveMiddle: ((entry: ConversationWindowEntry) => void) | undefined;
    apiMock.getConversationLatestExchange.mockResolvedValue(
      makeWindow(conversation, { entries: deferredEntries }),
    );
    apiMock.getConversationWindowMessage.mockImplementation((_: string, index: number) => {
      if (index === 2) {
        return new Promise<ConversationWindowEntry>((resolve) => (resolveNewest = resolve));
      }
      if (index === 1) {
        return new Promise<ConversationWindowEntry>((resolve) => (resolveMiddle = resolve));
      }
      return Promise.resolve({ ...makeWindow(conversation).entries[index], index });
    });

    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );

    await waitFor(() => expect(apiMock.getConversationWindowMessage).toHaveBeenCalledTimes(1));
    expect(apiMock.getConversationWindowMessage.mock.calls[0]?.[1]).toBe(2);
    await waitFor(() => expect(screen.getAllByText('Loading details')).toHaveLength(3));
    expect(screen.queryByRole('button', { name: /details/i })).toBeNull();
    await waitFor(() =>
      expect(document.querySelectorAll('.chat-message-deferred[aria-busy="true"]')).toHaveLength(3),
    );
    await act(async () => {
      resolveNewest?.({ ...makeWindow(conversation).entries[2], index: 2 });
    });
    await waitFor(() => expect(apiMock.getConversationWindowMessage).toHaveBeenCalledTimes(2));
    expect(apiMock.getConversationWindowMessage.mock.calls.map(([, index]) => index)).toEqual([
      2, 1,
    ]);
    await waitFor(() => expect(screen.getAllByText('Loading details')).toHaveLength(2));
    await act(async () => {
      resolveMiddle?.({ ...makeWindow(conversation).entries[1], index: 1 });
    });
    await waitFor(() => expect(apiMock.getConversationWindowMessage).toHaveBeenCalledTimes(3));
    expect(apiMock.getConversationWindowMessage.mock.calls.map(([, index]) => index)).toEqual([
      2, 1, 0,
    ]);
  });

  it('offers failed deferred hydration as a manual retry without automatically retrying it', async () => {
    const conversation = makeConversation('failed-details', 'Deferred retry preview');
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationWindowMessage.mockRejectedValue(new Error('Detail unavailable'));

    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );

    await waitFor(() => expect(apiMock.getConversationWindowMessage).toHaveBeenCalledTimes(2));
    // Both deferred entries in the latest exchange fail, so each offers its own retry.
    await waitFor(() =>
      expect(screen.getAllByRole('button', { name: 'Retry details' })).toHaveLength(2),
    );
    await new Promise((resolve) => window.setTimeout(resolve, 0));
    expect(apiMock.getConversationWindowMessage).toHaveBeenCalledTimes(2);
  });

  it('hydrates the complete transcript only when editing a ready window message', async () => {
    const conversation = makeConversation('intent-hydration', 'Partial window reply');
    const readyUser: ConversationWindowEntry = {
      index: 0,
      key: 'intent-user',
      state: 'ready',
      message: conversation.messages[0],
      preview: null,
    };
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow.mockResolvedValue(
      makeWindow(conversation, { entries: [readyUser], nextCursor: null, hasMore: false }),
    );
    apiMock.getConversation.mockResolvedValue(conversation);

    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );

    expect(await screen.findByText('Do the work.')).toBeDefined();
    expect(apiMock.getConversation).not.toHaveBeenCalled();
    await userEvent.setup().click(await screen.findByTitle('Edit and resend'));
    await waitFor(() =>
      expect(apiMock.getConversation).toHaveBeenCalledWith(
        conversation.id,
        undefined,
        expect.any(AbortSignal),
      ),
    );
  });

  it('uses Ctrl+Enter, but not bare or Shift+Enter, to resend an edited message', async () => {
    const conversation = makeConversation('edit-send-mode', 'Existing assistant reply');
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow.mockResolvedValue(makeWindow(conversation));
    apiMock.getConversation.mockResolvedValue(conversation);
    apiMock.editResendConversationMessage.mockResolvedValue({
      conversation,
      task: {
        id: 'task-edit-resend',
        conversation_id: conversation.id,
        status: 'running',
        user_message: 'Do the work.',
        streaming_state: null,
        response_content: null,
        error_message: null,
        created_at: new Date().toISOString(),
        started_at: new Date().toISOString(),
        completed_at: null,
        last_update_at: new Date().toISOString(),
      },
    });

    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );

    const user = userEvent.setup();
    await user.selectOptions(await screen.findByLabelText('Send behavior'), 'ctrl-enter');
    await user.click(await screen.findByTitle('Edit and resend'));
    const editInput = await screen.findByLabelText('Edit message');

    fireEvent.keyDown(editInput, { key: 'Enter' });
    fireEvent.keyDown(editInput, { key: 'Enter', shiftKey: true });
    expect(apiMock.editResendConversationMessage).not.toHaveBeenCalled();

    fireEvent.keyDown(editInput, { key: 'Enter', ctrlKey: true });
    await waitFor(() =>
      expect(apiMock.editResendConversationMessage).toHaveBeenCalledWith(
        conversation.id,
        expect.objectContaining({
          message: 'Do the work.',
          from_message_index: 0,
          branch_kind: 'edit',
        }),
        undefined,
      ),
    );
  });

  it('sends from a partial window with known totals without a full detail request', async () => {
    const conversation = makeConversation('partial-send', 'Prior assistant reply', {
      total_tokens: 100,
    });
    let releaseStream: (() => void) | undefined;
    const streamCompletion = new Promise<void>((resolve) => {
      releaseStream = resolve;
    });
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow.mockResolvedValue(
      makeWindow(conversation, { entries: [], nextCursor: null, hasMore: false }),
    );
    apiMock.streamChatTask.mockReturnValue(
      (async function* () {
        yield {
          type: 'state',
          content: 'Streaming partial-window reply',
          version: 1,
          tool_calls: [],
          events: [],
        };
        await streamCompletion;
      })(),
    );

    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );

    try {
      const composer = await screen.findByLabelText('Message');
      await userEvent.setup().type(composer, 'A new message from partial state');
      await userEvent.setup().click(await screen.findByTitle('Send message'));
      await waitFor(() =>
        expect(apiMock.sendMessageBackground).toHaveBeenCalledWith(
          conversation.id,
          'A new message from partial state',
          undefined,
        ),
      );
      expect(apiMock.getConversation).not.toHaveBeenCalled();
      expect(await screen.findByText('Streaming partial-window reply')).toBeDefined();
    } finally {
      await act(async () => {
        releaseStream?.();
      });
    }
  });

  it('queues a streaming draft from standalone partial-window metadata without clearing it first', async () => {
    const conversation = makeConversation('partial-queue', 'Prior assistant reply', {
      total_tokens: 100,
    });
    let releaseStream: (() => void) | undefined;
    const streamCompletion = new Promise<void>((resolve) => {
      releaseStream = resolve;
    });
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow.mockResolvedValue(
      makeWindow(conversation, { entries: [], nextCursor: null, hasMore: false }),
    );
    apiMock.streamChatTask.mockReturnValue(
      (async function* () {
        yield {
          type: 'state',
          content: '',
          version: 1,
          tool_calls: [],
          events: [],
        };
        await streamCompletion;
      })(),
    );
    apiMock.enqueueConversationMessage.mockResolvedValue({ status: 'queued' });

    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );

    try {
      await waitFor(() =>
        expect(apiMock.getConversationMessageQueue).toHaveBeenCalledWith(
          conversation.id,
          undefined,
        ),
      );
      const user = userEvent.setup();
      const composer = await screen.findByLabelText('Message');
      await user.type(composer, 'Start the stream');
      await user.click(await screen.findByTitle('Send message'));
      await user.type(composer, 'Keep this queued draft');
      await user.click(await screen.findByRole('button', { name: 'Queue message' }));

      await waitFor(() =>
        expect(apiMock.enqueueConversationMessage).toHaveBeenCalledWith(
          conversation.id,
          expect.objectContaining({ message: 'Keep this queued draft' }),
          undefined,
        ),
      );
    } finally {
      await act(async () => {
        releaseStream?.();
      });
    }
  });

  it('keeps a rejected queued draft and active stream out of the transcript', async () => {
    const conversation = makeConversation('streaming-queue-denial', 'Prior assistant reply');
    const denialReason =
      'This request was blocked by content protection. Rephrase the request and try again.';
    let continueStream: (() => void) | undefined;
    let completeStream: (() => void) | undefined;
    const nextStreamState = new Promise<void>((resolve) => (continueStream = resolve));
    const streamCompletion = new Promise<void>((resolve) => (completeStream = resolve));
    const denialDetail = {
      code: 'content_denied',
      message: denialReason,
      reason: 'This request was blocked by content protection.',
      next_step: 'Rephrase the request and try again.',
      request_id: 'streaming-queue-denial-request',
    };
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow.mockResolvedValue(
      makeWindow(conversation, { entries: [], nextCursor: null, hasMore: false }),
    );
    apiMock.streamChatTask.mockReturnValue(
      (async function* () {
        yield { type: 'state', content: 'Initial streamed reply', version: 1, events: [] };
        await nextStreamState;
        yield { type: 'state', content: 'Continued streamed reply', version: 2, events: [] };
        await streamCompletion;
      })(),
    );
    apiMock.enqueueConversationMessage.mockRejectedValueOnce(
      new ApiError(denialDetail, 403, denialDetail),
    );

    try {
      renderChatPanel(
        <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
      );
      const user = userEvent.setup();
      const composer = await screen.findByLabelText('Message');
      await user.type(composer, 'Start streaming');
      await user.click(await screen.findByTitle('Send message'));
      expect(await screen.findByText('Initial streamed reply')).toBeDefined();

      await user.type(composer, 'Rejected queued draft');
      await user.click(await screen.findByRole('button', { name: 'Queue message' }));

      await waitFor(() =>
        expect(apiMock.enqueueConversationMessage).toHaveBeenCalledWith(
          conversation.id,
          expect.objectContaining({ message: 'Rejected queued draft' }),
          undefined,
        ),
      );
      expect(await screen.findByText(denialReason)).toBeDefined();
      expect(composer.textContent).toContain('Rejected queued draft');
      expect(screen.queryByRole('note', { name: 'Request blocked' })).toBeNull();
      expect(document.querySelector('.chat-messages')?.textContent).not.toContain(
        'Request blocked.',
      );

      await act(async () => continueStream?.());
      expect(await screen.findByText('Continued streamed reply')).toBeDefined();
    } finally {
      await act(async () => {
        continueStream?.();
        completeStream?.();
      });
    }
  });

  it('keeps queued messages in the composer boundary below the transcript', async () => {
    const conversation = makeConversation('queued-composer-boundary', 'Prior assistant reply');
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow.mockResolvedValue(makeWindow(conversation));
    apiMock.getConversationMessageQueue.mockResolvedValue({
      items: [
        {
          id: 'queued-composer-boundary-item',
          conversation_id: conversation.id,
          message: 'Queued composer follow-up',
          segments: [{ type: 'text', text: 'Queued composer follow-up' }],
          request_context: {},
          seq: '1',
          dispatch_error: null,
          created_at: new Date().toISOString(),
        },
      ],
      active_task_id: 'streaming-task',
      held: false,
    });

    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );

    const strip = await screen.findByRole('group', { name: 'Queued messages' });
    const transcript = document.querySelector('.chat-messages');
    expect(strip.closest('#chat-workbench-composer')).not.toBeNull();
    expect(transcript?.contains(strip)).toBe(false);
  });

  it('does not open a chat stream for a compaction task reported by the queue', async () => {
    const conversation = makeConversation('queue-compaction', 'Prior assistant reply');
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow.mockResolvedValue(
      makeWindow(conversation, { entries: [], nextCursor: null, hasMore: false }),
    );
    apiMock.getConversationMessageQueue.mockResolvedValue({
      items: [],
      active_task_id: 'compaction-task',
      held: false,
    });
    apiMock.getChatTask.mockResolvedValue({
      id: 'compaction-task',
      conversation_id: conversation.id,
      status: 'running',
      user_message: '__ragtime_compaction__',
      streaming_state: null,
      response_content: null,
      error_message: null,
      created_at: new Date().toISOString(),
      started_at: new Date().toISOString(),
      completed_at: null,
      last_update_at: new Date().toISOString(),
    });

    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );

    await waitFor(() =>
      expect(apiMock.getChatTask).toHaveBeenCalledWith('compaction-task', undefined, undefined),
    );
    expect(apiMock.streamChatTask).not.toHaveBeenCalled();
  });

  it('keeps the next queued task streaming when the previous task finishes refreshing', async () => {
    const conversation = makeConversation('queue-stream-handoff', 'Prior assistant reply', {
      active_task_id: 'task-parent-1',
    });
    const nextTask = {
      id: 'task-queued-next',
      conversation_id: conversation.id,
      status: 'running',
      user_message: 'Queued follow-up',
      streaming_state: null,
      response_content: null,
      error_message: null,
      created_at: new Date().toISOString(),
      started_at: new Date().toISOString(),
      completed_at: null,
      last_update_at: new Date().toISOString(),
    };
    let releaseFirstTask: (() => void) | undefined;
    let releaseConversationRefresh: ((conversation: Conversation) => void) | undefined;
    let releaseNextTask: (() => void) | undefined;
    const firstTaskCompletion = new Promise<void>((resolve) => (releaseFirstTask = resolve));
    const conversationRefresh = new Promise<Conversation>(
      (resolve) => (releaseConversationRefresh = resolve),
    );
    const nextTaskCompletion = new Promise<void>((resolve) => (releaseNextTask = resolve));

    apiMock.getConversationMessageQueue
      .mockResolvedValueOnce({ items: [], active_task_id: 'task-parent-1', held: false })
      .mockResolvedValue({ items: [], active_task_id: nextTask.id, held: false });
    apiMock.getChatTask.mockImplementation((taskId: string) =>
      Promise.resolve(taskId === nextTask.id ? nextTask : null),
    );
    apiMock.getConversation.mockReturnValue(conversationRefresh);
    apiMock.streamChatTask.mockImplementation((taskId: string) => {
      if (taskId === 'task-parent-1') {
        return (async function* () {
          await firstTaskCompletion;
          yield { type: 'completion', completed: true, status: 'completed' };
        })();
      }
      return (async function* () {
        yield { type: 'state', content: 'Next queued reply', version: 1, events: [] };
        await nextTaskCompletion;
      })();
    });

    try {
      renderChatPanel(
        <ChatPanel
          currentUser={currentUser}
          workspaceId="queue-workspace"
          workspaceChatState={makeWorkspaceChatState(conversation)}
          workspaceAvailableTools={[]}
          workspaceSelectedToolIds={[]}
          embedded
        />,
      );

      expect(await screen.findByRole('button', { name: 'Stop generating' })).toBeDefined();
      await act(async () => releaseFirstTask?.());
      await waitFor(() =>
        expect(apiMock.getConversation).toHaveBeenCalledWith(conversation.id, 'queue-workspace'),
      );

      const conversationEvents = MockEventSource.instances.find(
        (source) => source.url === '/events',
      );
      expect(conversationEvents).toBeDefined();
      await act(async () => conversationEvents?.emitMessage({ event: 'queue_changed' }));
      expect(await screen.findByText('Next queued reply')).toBeDefined();

      await act(async () =>
        releaseConversationRefresh?.({ ...conversation, active_task_id: nextTask.id }),
      );

      await waitFor(() =>
        expect(screen.getByRole('button', { name: 'Stop generating' })).toBeDefined(),
      );
      expect(screen.getByText('Next queued reply')).toBeDefined();
    } finally {
      releaseFirstTask?.();
      releaseConversationRefresh?.(conversation);
      releaseNextTask?.();
    }
  });

  it('restores canonical content and every attachment after an async queued edit race', async () => {
    const conversation = makeConversation('queue-edit-race', 'Prior assistant reply');
    let resolveDelete: ((item: unknown) => void) | undefined;
    const deleted = new Promise<unknown>((resolve) => (resolveDelete = resolve));
    const imageUrl = 'data:image/png;base64,AA==';
    const queuedItem = {
      id: 'queued-edit-race-item',
      conversation_id: conversation.id,
      message: JSON.stringify([
        { type: 'text', text: 'Canonical queued text' },
        { type: 'image_url', image_url: { url: imageUrl } },
        {
          type: 'file',
          filename: 'notes.txt',
          size_bytes: 4,
          mime_type: 'text/plain',
          attachment_id: 'file-1',
          attachment_source: 'chat_upload',
        },
      ]),
      segments: [],
      request_context: {},
      seq: '1',
      dispatch_error: null,
      created_at: new Date().toISOString(),
    };
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow.mockResolvedValue(
      makeWindow(conversation, { entries: [], nextCursor: null, hasMore: false }),
    );
    apiMock.getConversationMessageQueue.mockResolvedValue({
      items: [queuedItem],
      active_task_id: null,
      held: true,
    });
    apiMock.deleteConversationMessageQueueItem.mockReturnValue(deleted);
    apiMock.enqueueConversationMessage.mockResolvedValue({ status: 'queued' });
    const resize = vi
      .spyOn(FileAttachmentModule, 'resizeAttachmentImageDataUrl')
      .mockRejectedValue(new Error('resize failed'));

    try {
      renderChatPanel(
        <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
      );
      await userEvent
        .setup()
        .click(await screen.findByRole('button', { name: 'Edit queued message' }));
      const composer = await screen.findByLabelText('Message');
      await userEvent.setup().type(composer, 'Draft typed during restore');
      await act(async () => resolveDelete?.(queuedItem));

      await waitFor(() =>
        expect(composer.textContent).toBe('Draft typed during restore\nCanonical queued text'),
      );
      expect((await screen.findByAltText('Attached Image')).getAttribute('src')).toBe(imageUrl);
      expect(await screen.findByText('notes.txt')).toBeDefined();
    } finally {
      resize.mockRestore();
    }
  });

  it('keeps a standalone partial-window stream connected when the task safety interval runs', async () => {
    const conversation = makeConversation('partial-stream-interval', 'Prior assistant reply');
    let streamSignal: AbortSignal | undefined;
    let releaseSecondState: (() => void) | undefined;
    let releaseCompletion: (() => void) | undefined;
    const secondState = new Promise<void>((resolve) => (releaseSecondState = resolve));
    const completion = new Promise<void>((resolve) => (releaseCompletion = resolve));
    const setIntervalSpy = vi.spyOn(window, 'setInterval');
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow.mockResolvedValue(
      makeWindow(conversation, { entries: [], nextCursor: null, hasMore: false }),
    );
    apiMock.streamChatTask.mockImplementation(
      (_taskId: string, _version: number, signal: AbortSignal) => {
        streamSignal = signal;
        return (async function* () {
          yield { type: 'state', content: 'First streamed state', version: 1, events: [] };
          await secondState;
          yield { type: 'state', content: 'Second streamed state', version: 2, events: [] };
          await completion;
          yield { type: 'completion', completed: true, status: 'completed' };
        })();
      },
    );

    try {
      renderChatPanel(
        <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
      );
      const composer = await screen.findByLabelText('Message');
      await userEvent.setup().type(composer, 'Keep streaming');
      await userEvent.setup().click(await screen.findByTitle('Send message'));
      expect(await screen.findByText('First streamed state')).toBeDefined();
      const taskCheck = setIntervalSpy.mock.calls.find(([, delay]) => delay === 30000)?.[0] as
        | (() => void)
        | undefined;
      expect(taskCheck).toBeDefined();

      await act(async () => {
        taskCheck?.();
        await Promise.resolve();
      });
      expect(streamSignal?.aborted).toBe(false);

      await act(async () => releaseSecondState?.());
      expect(await screen.findByText('Second streamed state')).toBeDefined();
      await act(async () => releaseCompletion?.());
      await waitFor(() => expect(apiMock.getConversationLatestExchange).toHaveBeenCalledTimes(2));
      expect(apiMock.getConversation).not.toHaveBeenCalled();
    } finally {
      releaseSecondState?.();
      releaseCompletion?.();
      setIntervalSpy.mockRestore();
    }
  });

  it('ignores a stale full hydration result after explicit navigation selects another conversation', async () => {
    let resolveFull: ((conversation: Conversation) => void) | undefined;
    const first = makeConversation('stale-full-first', 'First ready reply');
    const second = makeConversation('stale-full-second', 'Second selected reply');
    apiMock.getConversationLatestExchange.mockImplementation((id: string) =>
      Promise.resolve(makeLatestExchange(id === first.id ? first : second)),
    );
    apiMock.getConversationMessageWindow.mockImplementation((id: string) => {
      const conversation = id === first.id ? first : second;
      return Promise.resolve(
        makeWindow(conversation, {
          entries: [
            {
              index: 0,
              key: `${conversation.id}-user`,
              state: 'ready',
              message: conversation.messages[0],
              preview: null,
            },
          ],
          nextCursor: null,
          hasMore: false,
        }),
      );
    });
    apiMock.getConversation.mockImplementation(
      () => new Promise<Conversation>((resolve) => (resolveFull = resolve)),
    );

    const { rerender } = renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={first.id} />,
    );
    await screen.findByText('First ready reply');
    await userEvent.setup().click(await screen.findByTitle('Edit and resend'));
    await waitFor(() =>
      expect(apiMock.getConversation).toHaveBeenCalledWith(
        first.id,
        undefined,
        expect.any(AbortSignal),
      ),
    );
    rerender(
      <AvailableModelsProvider>
        <ChatPanel currentUser={currentUser} initialConversationId={second.id} />
      </AvailableModelsProvider>,
    );
    expect(await screen.findByText('Second selected reply')).toBeDefined();
    resolveFull?.(first);
    await waitFor(() => expect(screen.queryByText('First ready reply')).toBeNull());
  });

  it('hydrates a partial ready compaction marker before opening and retrying it at its absolute index', async () => {
    let resolveFull: ((conversation: Conversation) => void) | undefined;
    const conversation = makeConversation('compaction-window', 'After compaction', {
      messages: [
        {
          role: 'user',
          content: 'Before compaction',
          timestamp: '2026-09-11T12:00:00.000Z',
          message_id: 'before-compaction',
        },
        {
          role: 'compaction',
          content: 'Compacted summary text',
          timestamp: '2026-09-11T12:01:00.000Z',
          message_id: 'compaction-marker',
        },
        {
          role: 'assistant',
          content: 'After compaction',
          timestamp: '2026-09-11T12:02:00.000Z',
          message_id: 'after-compaction',
        },
      ],
    });
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow.mockResolvedValue(
      makeWindow(conversation, {
        entries: [
          {
            index: 1,
            key: 'compaction-marker',
            state: 'ready',
            message: conversation.messages[1],
            preview: null,
          },
        ],
        nextCursor: null,
        hasMore: false,
      }),
    );
    apiMock.getConversation.mockImplementation(
      () => new Promise<Conversation>((resolve) => (resolveFull = resolve)),
    );

    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );

    await userEvent
      .setup()
      .click(await screen.findByRole('button', { name: 'Review chat compaction' }));
    expect(screen.queryByRole('dialog', { name: 'Compaction Result' })).toBeNull();
    await waitFor(() =>
      expect(apiMock.getConversation).toHaveBeenCalledWith(
        conversation.id,
        undefined,
        expect.any(AbortSignal),
      ),
    );
    resolveFull?.(conversation);
    const modal = await screen.findByRole('dialog', { name: 'Compaction Result' });
    expect(modal).toBeDefined();
    await userEvent.setup().click(screen.getByRole('button', { name: 'Regenerate compaction' }));
    await waitFor(() =>
      expect(apiMock.compactConversation).toHaveBeenCalledWith(conversation.id, undefined, 4, {
        replaceMessageId: 'compaction-marker',
        replaceMessageIndex: 1,
        createRevisionBranch: true,
      }),
    );
  });

  it('hydrates a partial transcript only after Find in chat and searches older loaded content', async () => {
    const conversation = makeConversation('find-window', 'Latest answer', {
      messages: [
        {
          role: 'user',
          content: 'Older needle text',
          timestamp: '2026-09-11T12:00:00.000Z',
          message_id: 'older-needle',
        },
        {
          role: 'assistant',
          content: 'Latest answer',
          timestamp: '2026-09-11T12:01:00.000Z',
          message_id: 'latest-answer',
        },
      ],
    });
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow.mockResolvedValue(
      makeWindow(conversation, { entries: [], nextCursor: null, hasMore: false }),
    );
    apiMock.getConversation.mockResolvedValue(conversation);

    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );

    await screen.findByText('Latest answer');
    expect(apiMock.getConversation).not.toHaveBeenCalled();
    await userEvent.setup().click(await screen.findByRole('button', { name: 'Find in chat' }));
    await waitFor(() =>
      expect(apiMock.getConversation).toHaveBeenCalledWith(
        conversation.id,
        undefined,
        expect.any(AbortSignal),
      ),
    );
    const find = await screen.findByRole('textbox', { name: 'Find in chat' });
    await userEvent.setup().type(find, 'needle');
    expect(await screen.findByText('1/1')).toBeDefined();
    expect(screen.getByRole('button', { name: 'Next match' })).toBeDefined();
  });

  it('does not open a stale compaction marker after navigation during its hydration', async () => {
    let resolveFull: ((conversation: Conversation) => void) | undefined;
    const first = makeConversation('stale-compaction', 'First reply', {
      messages: [
        {
          role: 'compaction',
          content: 'Stale summary',
          timestamp: '2026-09-11T12:00:00.000Z',
          message_id: 'stale-marker',
        },
        {
          role: 'assistant',
          content: 'First reply',
          timestamp: '2026-09-11T12:01:00.000Z',
          message_id: 'first-reply',
        },
      ],
    });
    const second = makeConversation('stale-compaction-next', 'Second reply');
    apiMock.getConversationLatestExchange.mockImplementation((id: string) =>
      Promise.resolve(makeLatestExchange(id === first.id ? first : second)),
    );
    apiMock.getConversationMessageWindow.mockImplementation((id: string) => {
      const conversation = id === first.id ? first : second;
      return Promise.resolve(
        makeWindow(conversation, {
          entries:
            id === first.id
              ? [
                  {
                    index: 0,
                    key: 'stale-marker',
                    state: 'ready',
                    message: first.messages[0],
                    preview: null,
                  },
                ]
              : [],
          nextCursor: null,
          hasMore: false,
        }),
      );
    });
    apiMock.getConversation.mockImplementation(
      () => new Promise<Conversation>((resolve) => (resolveFull = resolve)),
    );

    const { rerender } = renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={first.id} />,
    );
    await userEvent
      .setup()
      .click(await screen.findByRole('button', { name: 'Review chat compaction' }));
    rerender(
      <AvailableModelsProvider>
        <ChatPanel currentUser={currentUser} initialConversationId={second.id} />
      </AvailableModelsProvider>,
    );
    expect(await screen.findByText('Second reply')).toBeDefined();
    resolveFull?.(first);
    await waitFor(() =>
      expect(screen.queryByRole('dialog', { name: 'Compaction Result' })).toBeNull(),
    );
  });
});

describe('ToolCallDisplay SolidWorks results', () => {
  it('renders a stored list result with its config name and no raw JSON', () => {
    const output = JSON.stringify({
      ok: true,
      operation: 'documents.list',
      result: { items: [{ title: 'Bracket' }] },
    });
    const { container } = render(
      <ToolCallDisplay
        messageId="message-1"
        eventIndex={2}
        toolCall={{
          tool: 'solidworks_host',
          status: 'complete',
          input: { operation: 'documents.list' },
          output,
          connection: {
            tool_config_id: 'config-1',
            tool_config_name: 'Design workstation',
            tool_type: 'solidworks',
          },
        }}
      />,
    );
    expect(container.querySelector('.tool-call-name')?.textContent).toBe('List documents');
    expect(container.querySelector('.tool-call-tool-pill')?.textContent).toBe('Design workstation');
    expect(container.querySelector('.tool-call-tool-pill-wide')).not.toBeNull();
    fireEvent.click(container.querySelector('.tool-call-header')!);
    expect(
      container.querySelector('#solidworks-result-message-1-2[data-solidworks-result]'),
    ).not.toBeNull();
    expect(container.querySelector('pre')).toBeNull();
    expect(container.textContent).not.toContain(output);
    expect(container.textContent).not.toContain('Query:');
  });

  it('keeps terminal tool pills at the standard width', () => {
    const { container } = render(
      <ToolCallDisplay toolCall={{ tool: 'run_terminal_command', status: 'complete' }} />,
    );
    const pill = container.querySelector('.tool-call-tool-pill');
    expect(pill?.textContent).toBe('Workspace terminal');
    expect(pill?.querySelector('.tool-call-tool-pill-label')?.textContent).toBe(
      'Workspace terminal',
    );
    expect(pill?.classList.contains('tool-call-tool-pill-wide')).toBe(false);
    expect(container.querySelector('.tool-call-tool-pill-wide')).toBeNull();
  });

  it('shows failed status and the error block for ok:false', () => {
    const { container } = render(
      <ToolCallDisplay
        defaultExpanded
        toolCall={{
          tool: 'solidworks_host',
          status: 'complete',
          input: { operation: 'documents.list' },
          output: JSON.stringify({
            ok: false,
            operation: 'documents.list',
            error: { code: 'invalid_arguments', message: 'Invalid request' },
          }),
        }}
      />,
    );
    expect(container.querySelector('.tool-call-failed')).not.toBeNull();
    expect(container.querySelector('[data-solidworks-result][data-state="error"]')).not.toBeNull();
    expect(screen.getByRole('group', { name: 'Error' }).textContent).toContain('Invalid request');
    expect(container.querySelector('pre')).toBeNull();
  });
});

function ModelArtifactModalProbe() {
  const modal = useModelArtifactModal();
  return <div data-testid="model-artifact-modal-probe">{modal?.artifact.id ?? ''}</div>;
}

describe('ToolCallDisplay model artifact rendering', () => {
  it.each([false, true])(
    'shows a card outside the collapsed row (truncated: %s)',
    async (truncated) => {
      const id = 'a'.repeat(32);
      clearArtifactAccessCache();
      Object.assign(apiMock, {
        getModelArtifact: vi.fn().mockResolvedValue({ id, expired: false }),
      });
      const output = JSON.stringify({
        ok: true,
        operation: 'model.export',
        result: {
          artifact: {
            id,
            kind: 'model',
            format: 'step',
            file_name: 'bracket.step',
            size_bytes: 123,
            expires_at: '2099-01-01T00:00:00Z',
            content_url: `/indexes/solidworks/artifacts/${id}/content`,
            preview_image_url: `/indexes/solidworks/artifacts/${id}/content`,
            page_url: `/?artifact=${id}`,
          },
          extra: 'more',
        },
      });
      const { container } = render(
        <>
          <ToolCallDisplay
            toolCall={{
              tool: 'solidworks_host',
              status: 'complete',
              output: truncated ? output.slice(0, -5) : output,
            }}
          />
          <ModelArtifactModalProbe />
        </>,
      );
      expect(container.querySelector('[data-model-artifact-card]')).not.toBeNull();
      expect(container.querySelector('[data-model-artifact-actions-fallback]')).not.toBeNull();
      expect(await screen.findByRole('link', { name: 'Download bracket.step' })).toBeDefined();
      expect(container.querySelector('.tool-call-section')).toBeNull();
      fireEvent.click(screen.getByRole('button', { name: 'View larger: bracket.step' }));
      expect(screen.getByTestId('model-artifact-modal-probe').textContent).toBe(id);
      act(() => closeModelArtifactModal());
    },
  );

  it('shows an artifact outside collapsed shared-chat reasoning', () => {
    const id = 'b'.repeat(32);
    const output = JSON.stringify({
      ok: true,
      operation: 'model.preview',
      result: {
        artifact: {
          id,
          kind: 'preview',
          format: 'png',
          file_name: 'preview.png',
          size_bytes: 10,
          expires_at: '2099-01-01T00:00:00Z',
          content_url: `/indexes/solidworks/artifacts/${id}/content`,
          page_url: `/?artifact=${id}`,
        },
      },
    });
    const { container } = render(
      <ReasoningDisplay
        content="Thinking"
        isComplete
        parts={[
          { type: 'text', text: 'Thinking' },
          { type: 'tool', toolCall: { tool: 'solidworks_host', status: 'complete', output } },
        ]}
      />,
    );
    const card = container.querySelector('[data-model-artifact-card]');
    expect(card).not.toBeNull();
    expect(card?.closest('.reasoning-content')).toBeNull();
  });
});

describe('ToolCallDisplay screenshot rendering', () => {
  it('renders screenshot image from MCP metadata when streamed output JSON is truncated', () => {
    const previewImageUrl = '/indexes/userspace/runtime/workspaces/ws/screenshots/capture.png';
    const toolCall: ActiveToolCall = {
      tool: 'capture_userspace_screenshot',
      status: 'complete',
      input: {
        path: 'admin/users',
        reason: 'Verify admin users page renders correctly',
      },
      output: '{"ok":true,"preview_image_url":"/stale"... (truncated)',
      mcp: {
        ok: true,
        server_id: 'runtime-playwright',
        server_name: 'Runtime Playwright',
        tool_name: 'playwright_capture_screenshot',
        request: { path: 'admin/users' },
        response: {
          ok: true,
          preview_image_url: previewImageUrl,
          effective_width: 1440,
          effective_height: 900,
          effective_wait_after_load_ms: 1800,
        },
      },
    };

    render(<ToolCallDisplay toolCall={toolCall} defaultExpanded />);

    const image = screen.getByAltText('Captured User Space screenshot') as HTMLImageElement;
    expect(image.getAttribute('src')).toBe(previewImageUrl);
    expect(screen.queryByText('Query:')).toBeNull();
    expect(screen.queryByText('MCP:')).toBeNull();
  });

  it('renders screenshot image from MCP metadata when output is empty', () => {
    const previewImageUrl = '/indexes/userspace/runtime/workspaces/ws/screenshots/capture.png';
    const toolCall: ActiveToolCall = {
      tool: 'capture_userspace_screenshot',
      status: 'complete',
      output: '',
      mcp: {
        ok: true,
        server_id: 'runtime-playwright',
        server_name: 'Runtime Playwright',
        tool_name: 'playwright_capture_screenshot',
        request: { path: 'admin/users' },
        response: {
          ok: true,
          preview_image_url: previewImageUrl,
        },
      },
    };

    render(<ToolCallDisplay toolCall={toolCall} defaultExpanded />);

    const image = screen.getByAltText('Captured User Space screenshot') as HTMLImageElement;
    expect(image.getAttribute('src')).toBe(previewImageUrl);
  });

  it('portals the enlarged screenshot outside the embedded chat container', async () => {
    const previewImageUrl = '/indexes/userspace/runtime/workspaces/ws/screenshots/capture.png';
    const toolCall: ActiveToolCall = {
      tool: 'capture_userspace_screenshot',
      status: 'complete',
      output: '',
      mcp: {
        ok: true,
        server_id: 'runtime-playwright',
        server_name: 'Runtime Playwright',
        tool_name: 'playwright_capture_screenshot',
        request: { path: 'admin/users' },
        response: {
          ok: true,
          preview_image_url: previewImageUrl,
        },
      },
    };

    const { container } = render(
      <div data-testid="embedded-chat-wrapper">
        <ToolCallDisplay toolCall={toolCall} defaultExpanded />
      </div>,
    );

    fireEvent.click(screen.getByAltText('Captured User Space screenshot'));

    const modal = await screen.findByRole('dialog');
    expect(modal).toBeInstanceOf(HTMLElement);
    expect(container.contains(modal)).toBe(false);
    expect(modal.parentElement).toBe(document.body);
    expect(document.body.contains(modal)).toBe(true);
    expect(document.body.querySelector('[data-chat-image-modal]')).toBe(modal);
  });
});

describe('ToolCallDisplay load_tool_skills rendering', () => {
  it('renders a flat singular loaded-tool row with a wrench icon and no expandable controls', () => {
    const { container } = render(
      <ToolCallDisplay
        toolCall={{
          tool: 'load_tool_skills',
          status: 'complete',
          output: JSON.stringify({
            status: 'ok',
            transition_kind: 'load',
            bindings_changed: true,
            loaded_tool_names: ['search_git_history'],
          }),
        }}
        defaultExpanded
      />,
    );

    expect(screen.getByText('Loaded tool Search Git History')).toBeDefined();
    expect(container.querySelector('.tool-call-load-tools-flat')).not.toBeNull();
    expect(container.querySelector('.tool-call-load-tools-flat .lucide-wrench')).not.toBeNull();
    expect(
      container.querySelector('.tool-call-load-tools-flat-icon')?.getAttribute('aria-hidden'),
    ).toBe('true');
    expect(container.querySelector('.tool-call-header')).toBeNull();
    expect(container.querySelector('.tool-call-toggle')).toBeNull();
    expect(container.querySelector('.tool-call-details')).toBeNull();
    expect(container.querySelector('button')).toBeNull();
  });

  it('renders plural loaded-tool names in a single flat row', () => {
    render(
      <ToolCallDisplay
        toolCall={{
          tool: 'load_tool_skills',
          status: 'complete',
          output: JSON.stringify({
            status: 'ok',
            transition_kind: 'load',
            bindings_changed: true,
            loaded_tool_names: ['query_demo_sql', 'search_demo_sql_schema'],
          }),
        }}
      />,
    );

    expect(screen.getByText('Loaded tools Query Demo SQL, Search Demo SQL Schema')).toBeDefined();
  });

  it.each([
    {
      name: 'malformed empty-name payload',
      toolCall: {
        tool: 'load_tool_skills',
        status: 'complete' as const,
        output: JSON.stringify({
          status: 'ok',
          transition_kind: 'load',
          bindings_changed: true,
          loaded_tool_names: [''],
        }),
      },
    },
    {
      name: 'no-op bindings_changed false payload',
      toolCall: {
        tool: 'load_tool_skills',
        status: 'complete' as const,
        output: JSON.stringify({
          status: 'ok',
          transition_kind: 'load',
          bindings_changed: false,
          loaded_tool_names: ['search_git_history'],
        }),
      },
    },
    {
      name: 'json status error payload',
      toolCall: {
        tool: 'load_tool_skills',
        status: 'complete' as const,
        output: JSON.stringify({
          status: 'error',
          transition_kind: 'load',
          bindings_changed: true,
          loaded_tool_names: ['search_git_history'],
        }),
      },
    },
    {
      name: 'unload_tool_skills payload',
      toolCall: {
        tool: 'unload_tool_skills',
        status: 'complete' as const,
        output: JSON.stringify({
          status: 'ok',
          transition_kind: 'load',
          bindings_changed: true,
          loaded_tool_names: ['search_git_history'],
        }),
      },
    },
  ])('keeps $name on the generic expandable card', ({ toolCall }) => {
    const { container } = render(<ToolCallDisplay toolCall={toolCall} />);

    expect(container.querySelector('.tool-call-header')).not.toBeNull();
    expect(container.querySelector('.tool-call-load-tools-flat')).toBeNull();
  });
});

describe('ToolCallDisplay userspace validation rendering', () => {
  it('renders validate_userspace_code failure output from production-shaped validation payloads', () => {
    const payload = {
      message: 'Validation failed. Fix the reported diagnostics before finalizing.',
      action_required:
        'Fix the diagnostics in this response, then run validate_userspace_code again.',
      diagnostics: {
        live_data: [
          'dashboard/main.ts must include live_data_connections metadata.',
          'dashboard/main.ts must include live_data_checks metadata.',
          'dashboard/main.ts must call context.components.sales.execute().',
          'dashboard/main.ts must call context.components.inventory.execute().',
          'dashboard/main.ts must record execution proof for sales.',
        ],
        runtime: [
          'Runtime validation failed: preview is returning a directory listing instead of rendering the app.',
          'Runtime validation failed: browser console reported a JavaScript exception during preview.',
          'Runtime validation failed: preview renders a blank page with no visible content.',
          'Runtime validation failed: preview is rendering an error page.',
          'Runtime strict validation failed: devserver is not running.',
        ],
      },
      validation: {
        ok: false,
        validated_files: [
          'dashboard/main.ts',
          'dashboard/widgets/chart.ts',
          'dashboard/widgets/table.ts',
          'dashboard/lib/runtime.ts',
          'dashboard/lib/probe.ts',
        ],
        error_count: 10,
        errors: ['Validation failed.'],
        runtime_error_count: 1,
        runtime_errors: ['Runtime strict validation failed: devserver is not running.'],
        runtime_warning_count: 1,
        runtime_warnings: ['Screenshot capture skipped because preview was unavailable.'],
        contract_error_count: 2,
        contract_errors: [
          'dashboard/main.ts must include live_data_connections metadata.',
          'dashboard/main.ts must include live_data_checks metadata.',
        ],
        runtime_probe: {
          attempted: true,
          devserver_running: false,
          preview_status_code: 200,
          directory_listing_detected: true,
          blank_screen_detected: true,
          error_page_detected: true,
          console_error_count: 3,
          upstream_url: 'http://runtime.internal/workspace/ws-1',
          console_errors: ['ReferenceError: window is not defined'],
          content_probe: { body_text_preview: 'Internal error' },
        },
      },
    };

    render(
      <ToolCallDisplay
        toolCall={{
          tool: 'validate_userspace_code',
          status: 'complete',
          output: JSON.stringify(payload),
        }}
        defaultExpanded
      />,
    );

    expect(screen.getByText('Code validation:')).toBeDefined();
    expect(screen.getByText('Validation failed.')).toBeDefined();
    expect(screen.getByText('Live data')).toBeDefined();
    expect(screen.getByText('Runtime')).toBeDefined();
    expect(screen.getByText('dashboard/main.ts')).toBeDefined();
    expect(screen.getByText('dashboard/widgets/chart.ts')).toBeDefined();
    expect(screen.getAllByText('2 more omitted.')).toHaveLength(3);
    expect(screen.queryByText('dashboard/lib/runtime.ts')).toBeNull();
    expect(screen.getByText('Attempted')).toBeDefined();
    expect(screen.getByText('Not running')).toBeDefined();
    expect(screen.getByText('200')).toBeDefined();
    expect(screen.getByText('Directory listing')).toBeDefined();
    expect(screen.getByText('Blank screen')).toBeDefined();
    expect(screen.getByText('Error page')).toBeDefined();
    expect(screen.getByText('Console errors')).toBeDefined();
    expect(screen.queryByText('http://runtime.internal/workspace/ws-1')).toBeNull();
    expect(screen.queryByText('ReferenceError: window is not defined')).toBeNull();
    expect(screen.queryByText('Internal error')).toBeNull();
    expect(screen.queryByText('Result:')).toBeNull();
  });

  it('renders validate_userspace_code success status from validation.ok without top-level ok', () => {
    const payload = {
      message: 'Validation passed.',
      action_required: 'Create a snapshot for this completed change loop.',
      diagnostics: {},
      validation: {
        ok: true,
        validated_files: ['dashboard/main.ts', 'dashboard/lib/runtime.ts'],
        error_count: 0,
        errors: [],
        runtime_error_count: 0,
        runtime_errors: [],
        runtime_warning_count: 0,
        runtime_warnings: [],
        contract_error_count: 0,
        contract_errors: [],
        runtime_probe: {
          attempted: true,
          devserver_running: true,
          preview_status_code: 200,
          directory_listing_detected: false,
          blank_screen_detected: false,
          error_page_detected: false,
          console_error_count: 0,
        },
      },
    };

    const { container } = render(
      <ToolCallDisplay
        toolCall={{
          tool: 'validate_userspace_code',
          status: 'complete',
          output: JSON.stringify(payload),
        }}
        defaultExpanded
      />,
    );

    const status = screen.getByText('Validation passed.');
    expect(status).toBeDefined();
    expect(status.className).toContain('tool-call-userspace-json-status-pass');
    expect(container.querySelector('.tool-call-userspace-json-status-fail')).toBeNull();
    expect(screen.getByText('Create a snapshot for this completed change loop.')).toBeDefined();
  });
});

describe('ToolCallDisplay subagent rendering', () => {
  it('expands completed subagent transcripts before opening the child conversation', async () => {
    const user = userEvent.setup();
    const onOpenSubagentConversation = vi.fn();
    const toolCall: ActiveToolCall = {
      tool: 'spawn_subagents',
      status: 'complete',
      input: {
        subagents: [
          {
            name: 'Types update',
            role: 'worker',
            instructions: 'Update the type definitions and report the exact files changed.',
          },
        ],
      },
      output: JSON.stringify({
        subagents: [
          {
            name: 'Types update',
            role: 'worker',
            status: 'completed',
            conversation_id: 'child-conversation-1',
            task_id: 'task-1',
            final_output: 'Changed api.ts and ChatPanel.tsx, then ran the frontend typecheck.',
          },
        ],
      }),
    };

    render(
      <ToolCallDisplay
        toolCall={toolCall}
        defaultExpanded
        onOpenSubagentConversation={onOpenSubagentConversation}
      />,
    );

    expect(
      screen.getByText('Changed api.ts and ChatPanel.tsx, then ran the frontend typecheck.'),
    ).toBeDefined();
    expect(screen.queryByText('Prompt')).toBeNull();

    await user.click(screen.getByLabelText('Expand Types update subagent transcript'));

    expect(screen.getByText('Prompt')).toBeDefined();
    expect(
      screen.getByText('Update the type definitions and report the exact files changed.'),
    ).toBeDefined();
    expect(onOpenSubagentConversation).not.toHaveBeenCalled();

    await user.click(screen.getByLabelText('Open Types update chat session'));

    expect(onOpenSubagentConversation).toHaveBeenCalledWith('child-conversation-1');
  });

  it('collapses a running subagent card when it completes', () => {
    const baseToolCall: ActiveToolCall = {
      tool: 'spawn_subagents',
      status: 'running',
      input: {
        subagents: [
          {
            name: 'Toolbar search',
            role: 'worker',
            instructions: 'Inspect the toolbar search input behavior.',
          },
        ],
      },
      output: JSON.stringify({
        subagents: [
          {
            name: 'Toolbar search',
            role: 'worker',
            status: 'running',
            conversation_id: 'child-conversation-2',
            task_id: 'task-2',
          },
        ],
      }),
    };

    const { rerender } = render(<ToolCallDisplay toolCall={baseToolCall} defaultExpanded />);

    expect(screen.getByText('Prompt')).toBeDefined();

    rerender(
      <ToolCallDisplay
        toolCall={{
          ...baseToolCall,
          status: 'complete',
          output: JSON.stringify({
            subagents: [
              {
                name: 'Toolbar search',
                role: 'worker',
                status: 'completed',
                conversation_id: 'child-conversation-2',
                task_id: 'task-2',
                final_output: 'Confirmed the toolbar search input now filters results correctly.',
              },
            ],
          }),
        }}
        defaultExpanded
      />,
    );

    expect(screen.queryByText('Prompt')).toBeNull();
    expect(
      screen.getByText('Confirmed the toolbar search input now filters results correctly.'),
    ).toBeDefined();
  });

  it('dedupes repeated handoff tool segments inside the subagent transcript', async () => {
    const user = userEvent.setup();
    const toolCall: ActiveToolCall = {
      tool: 'spawn_subagents',
      status: 'complete',
      input: {
        subagents: [
          {
            name: 'Types update',
            role: 'worker',
            instructions: 'Update the type definitions and hand the result back once.',
          },
        ],
      },
      output: JSON.stringify({
        subagents: [
          {
            name: 'Types update',
            role: 'worker',
            status: 'completed',
            conversation_id: 'child-conversation-3',
            task_id: 'task-3',
            final_output: 'Final handoff from the child.',
          },
        ],
      }),
    };

    apiMock.getConversation.mockResolvedValue(
      makeConversation('child-conversation-3', 'Recovered child response', {
        messages: [
          {
            role: 'assistant',
            content: '',
            timestamp: new Date().toISOString(),
            message_id: 'msg-assistant-2',
            events: [
              {
                type: 'tool',
                channel: 'commentary',
                tool: 'submit_subagent_handoff',
                input: { final_output: 'First draft handoff.' },
                output: 'First draft handoff.',
              },
              {
                type: 'tool',
                channel: 'commentary',
                tool: 'submit_subagent_handoff',
                input: { final_output: 'Final handoff from the child.' },
                output: 'Final handoff from the child.',
              },
            ],
          },
        ],
      }),
    );

    const { container } = render(
      <ToolCallDisplay toolCall={toolCall} defaultExpanded onOpenSubagentConversation={vi.fn()} />,
    );

    await user.click(screen.getByLabelText('Expand Types update subagent transcript'));

    await screen.findByText('Final handoff from the child.');
    expect(screen.queryByText('First draft handoff.')).toBeNull();
    expect(container.querySelectorAll('.subagent-handoff-output')).toHaveLength(1);
  });
});

describe('ToolCallDisplay truncated subagent recovery', () => {
  it('recovers a child conversation id from parent summaries when spawn_subagents output is truncated', async () => {
    const user = userEvent.setup();
    const onOpenSubagentConversation = vi.fn();
    const toolCall: ActiveToolCall = {
      tool: 'spawn_subagents',
      status: 'complete',
      input: {
        subagents: [
          {
            name: 'Types update',
            role: 'worker',
            instructions: 'Update the type definitions.',
          },
        ],
      },
      output:
        '{"subagents": [{"name": "Types update", "role": "worker", "status": "completed", "final_output": "cut off before ids"... (truncated)',
    };
    const summary: ConversationSummary = {
      id: 'child-recovered-1',
      title: 'Types update (worker)',
      model: 'gpt-4o',
      message_count: 2,
      total_tokens: 12,
      active_task_id: null,
      parent_conversation_id: 'parent-1',
      subagent_role: 'worker',
      subagent_index: 0,
      created_at: '',
      updated_at: '',
    };
    const child = makeConversation('child-recovered-1', 'Recovered child response');

    apiMock.getSubagentConversationSummaries.mockResolvedValue([summary]);
    apiMock.getConversation.mockResolvedValue(child);

    render(
      <ToolCallDisplay
        toolCall={toolCall}
        defaultExpanded
        conversationId="parent-1"
        workspaceId="ws-1"
        onOpenSubagentConversation={onOpenSubagentConversation}
      />,
    );

    await waitFor(() => {
      expect(apiMock.getSubagentConversationSummaries).toHaveBeenCalledWith('parent-1', 'ws-1');
    });

    await user.click(screen.getByLabelText('Expand Types update subagent transcript'));
    expect(await screen.findByText('Recovered child response')).toBeDefined();

    await user.click(screen.getByLabelText('Open Types update chat session'));
    expect(onOpenSubagentConversation).toHaveBeenCalledWith('child-recovered-1');
  });

  it('prefers conversation ids recovered from malformed output over duplicate title summary matches', async () => {
    const user = userEvent.setup();
    const onOpenSubagentConversation = vi.fn();
    const toolCall: ActiveToolCall = {
      tool: 'spawn_subagents',
      status: 'complete',
      input: {
        subagents: [
          {
            name: 'Types update',
            role: 'worker',
            instructions: 'Update the type definitions in the second spawn call.',
          },
        ],
      },
      output:
        '{"subagents": [{"name": "Types update", "role": "worker", "status": "completed", "conversation_id": "second-child", "task_id": "second-task", "final_output": "cut off"... (truncated)',
    };
    const duplicateSummaries: ConversationSummary[] = [
      {
        id: 'first-child',
        title: 'Types update (worker)',
        model: 'gpt-4o',
        message_count: 2,
        total_tokens: 12,
        active_task_id: null,
        parent_conversation_id: 'parent-1',
        subagent_role: 'worker',
        subagent_index: 1,
        created_at: '',
        updated_at: '',
      },
      {
        id: 'second-child',
        title: 'Types update (worker)',
        model: 'gpt-4o',
        message_count: 2,
        total_tokens: 12,
        active_task_id: null,
        parent_conversation_id: 'parent-1',
        subagent_role: 'worker',
        subagent_index: 1,
        created_at: '',
        updated_at: '',
      },
    ];
    const firstChild = makeConversation('first-child', 'Recovered first child response');
    const secondChild = makeConversation('second-child', 'Recovered second child response');

    apiMock.getSubagentConversationSummaries.mockResolvedValue(duplicateSummaries);
    apiMock.getConversation.mockImplementation((conversationId: string) =>
      Promise.resolve(conversationId === 'second-child' ? secondChild : firstChild),
    );

    render(
      <ToolCallDisplay
        toolCall={toolCall}
        defaultExpanded
        conversationId="parent-1"
        workspaceId="ws-1"
        onOpenSubagentConversation={onOpenSubagentConversation}
      />,
    );

    await user.click(screen.getByLabelText('Expand Types update subagent transcript'));
    expect(await screen.findByText('Recovered second child response')).toBeDefined();
    expect(screen.queryByText('Recovered first child response')).toBeNull();
    expect(apiMock.getConversation).toHaveBeenCalledWith('second-child', 'ws-1');
  });

  it('shows a terminal unavailable message for truncated output without parent recovery', async () => {
    const user = userEvent.setup();
    const toolCall: ActiveToolCall = {
      tool: 'spawn_subagents',
      status: 'complete',
      input: {
        subagents: [
          {
            name: 'Types update',
            role: 'worker',
            instructions: 'Update the type definitions.',
          },
        ],
      },
      output:
        '{"subagents": [{"name": "Types update", "role": "worker", "status": "completed"... (truncated)',
    };

    apiMock.getSubagentConversationSummaries.mockResolvedValue([]);
    apiMock.getConversation.mockResolvedValue(null);

    render(<ToolCallDisplay toolCall={toolCall} defaultExpanded workspaceId="ws-1" />);

    await user.click(screen.getByLabelText('Expand Types update subagent transcript'));

    expect(
      screen.getByText('Subagent transcript is unavailable for this archived tool result.'),
    ).toBeDefined();
    expect(screen.queryByText('Loading subagent transcript...')).toBeNull();
    expect(apiMock.getSubagentConversationSummaries).not.toHaveBeenCalled();
  });
});

describe('ChatPanel streaming subagent placement', () => {
  it('renders one wrapped typing indicator before streaming content arrives', async () => {
    const conversation = makeConversation('pending-1', '', {
      title: 'Pending conversation',
      workspace_id: 'ws-1',
      messages: [],
      active_task_id: 'task-parent-1',
    });
    let releaseStream: (() => void) | null = null;
    apiMock.streamChatTask.mockImplementation(() =>
      (async function* () {
        await new Promise<void>((resolve) => {
          releaseStream = resolve;
        });
        yield { type: 'done' };
      })(),
    );

    const { container, unmount } = renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-1"
        workspaceChatState={makeWorkspaceChatState(conversation)}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
        embedded
      />,
    );

    await waitFor(() => {
      expect(container.querySelectorAll('.chat-typing-indicator')).toHaveLength(1);
    });

    expect(
      container.querySelector('.chat-branch-wrapper-assistant .chat-typing-indicator'),
    ).not.toBeNull();

    const release = releaseStream as unknown as (() => void) | null;
    unmount();
    if (typeof release === 'function') {
      release();
    }
  });

  it('keeps the active subagent run at the spawn position, skips parent handoff cards, and renders parent final content after it', async () => {
    const parentConversation = makeConversation('parent-1', '', {
      title: 'Parent conversation',
      workspace_id: 'ws-1',
      messages: [],
      active_task_id: 'task-parent-1',
    });

    let releaseStream: (() => void) | null = null;
    apiMock.streamChatTask.mockImplementation((taskId: string) => {
      if (taskId === 'child-task-1') {
        return (async function* () {
          yield {
            type: 'state',
            state: {
              content: '',
              version: 1,
              content_length: 0,
              tool_calls: [],
              events: [
                {
                  type: 'tool',
                  channel: 'commentary',
                  tool: 'submit_subagent_handoff',
                  input: {
                    final_output: 'Child handoff that should stay out of the parent tool list.',
                  },
                  output: 'Child handoff that should stay out of the parent tool list.',
                },
              ],
            },
          };
        })();
      }

      return (async function* () {
        yield {
          type: 'state',
          state: {
            content: '',
            version: 1,
            content_length: 0,
            tool_calls: [],
            events: [
              {
                type: 'tool',
                channel: 'commentary',
                tool: 'spawn_subagents',
                input: {
                  subagents: [
                    {
                      name: 'Analyzer',
                      role: 'worker',
                      instructions: 'Inspect the toolbar search input behavior.',
                    },
                  ],
                },
                output: JSON.stringify({
                  subagents: [
                    {
                      name: 'Analyzer',
                      role: 'worker',
                      status: 'running',
                      conversation_id: 'child-live-1',
                      task_id: 'child-task-1',
                    },
                  ],
                }),
              },
              {
                type: 'content',
                channel: 'final',
                content: 'Parent final summary after the active handoff anchor.',
              },
              {
                type: 'tool',
                channel: 'commentary',
                tool: 'submit_subagent_handoff',
                input: {
                  final_output: 'Child handoff that should stay out of the parent tool list.',
                },
                output: 'Child handoff that should stay out of the parent tool list.',
              },
            ],
          },
        };
        await new Promise<void>((resolve) => {
          releaseStream = resolve;
        });
      })();
    });

    const { container, unmount } = renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-1"
        workspaceChatState={makeWorkspaceChatState(parentConversation)}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
        embedded
      />,
    );

    await waitFor(() => {
      expect(apiMock.streamChatTask).toHaveBeenCalledWith(
        'task-parent-1',
        0,
        expect.anything(),
        'ws-1',
      );
    });

    await waitFor(() => {
      expect(MockEventSource.instances).toHaveLength(1);
    });

    MockEventSource.instances[0].emitMessage({
      event: 'subagent_spawned',
      conversation_id: 'child-live-1',
      task_id: 'child-task-1',
      name: 'Analyzer',
      role: 'worker',
      index: 0,
    });

    const activeRuns = await screen.findByLabelText('Subagents');
    const finalContent = await screen.findByText(
      'Parent final summary after the active handoff anchor.',
    );

    const chatMessageContent = container.querySelector(
      '.chat-message-streaming-active .chat-message-content',
    );

    expect(chatMessageContent?.firstElementChild).toBe(activeRuns);
    expect(chatMessageContent?.contains(finalContent)).toBe(true);
    expect(
      activeRuns.compareDocumentPosition(finalContent) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();

    const parentStandaloneHandoff = Array.from(chatMessageContent?.children ?? []).find(
      (child) => child !== activeRuns && child.querySelector('.subagent-handoff-output'),
    );

    expect(parentStandaloneHandoff).toBeUndefined();

    await waitFor(() => {
      expect(activeRuns.querySelector('.subagent-handoff-output')?.textContent).toContain(
        'Child handoff that should stay out of the parent tool list.',
      );
    });

    const release = releaseStream as unknown as (() => void) | null;
    unmount();
    if (typeof release === 'function') {
      release();
    }
  });
});

describe('ChatPanel ACL-aware conversation write helpers', () => {
  it('fails closed when chat tool ACL context is missing', () => {
    expect(
      isToolEffectivelyWritableForConversation(
        {
          id: 'tool-1',
          name: 'CRM',
          tool_type: 'http_api',
          allow_write: true,
        },
        {},
      ),
    ).toBe(false);
  });

  it('requires read_write ACL before a globally writable tool is writable in conversation', () => {
    expect(
      isToolEffectivelyWritableForConversation(
        {
          id: 'tool-1',
          name: 'CRM',
          tool_type: 'http_api',
          allow_write: true,
          access_level: 'read',
        },
        {},
      ),
    ).toBe(false);
  });

  it('allows per-conversation write enablement for globally read-only tools when ACL grants read_write', () => {
    expect(
      isToolEffectivelyWritableForConversation(
        {
          id: 'tool-1',
          name: 'ERP',
          tool_type: 'odoo',
          allow_write: false,
          access_level: 'read_write',
        },
        { write_access_enabled: true },
      ),
    ).toBe(true);
  });

  it('only persists group write options for ACL read_write tools and labels partial eligibility', () => {
    const tools = [
      {
        id: 'tool-rw-global',
        name: 'RW Global',
        tool_type: 'postgres',
        allow_write: true,
        access_level: 'read_write' as const,
      },
      {
        id: 'tool-rw-acl',
        name: 'RW ACL',
        tool_type: 'postgres',
        allow_write: false,
        access_level: 'read_write' as const,
      },
      {
        id: 'tool-read',
        name: 'Read Only ACL',
        tool_type: 'postgres',
        allow_write: true,
        access_level: 'read' as const,
      },
    ];

    expect(getConversationToolGroupWriteMenuItem(tools, {}, false)?.label).toBe(
      'Enable write access for 2 eligible tools in this group',
    );

    expect(applyConversationToolGroupWriteToggle(tools, {}, false)).toEqual({
      'tool-rw-acl': { write_access_enabled: true },
    });
  });
});

describe('ChatPanel tool group menu refresh', () => {
  it('tracks conversationToolOptions in the group menu callback dependencies', () => {
    const source = readFileSync(join(cwd(), 'src/components/ChatPanel.tsx'), 'utf8');

    expect(source).toMatch(
      /const getToolGroupMenuItems = useCallback\([\s\S]*?\[\s*conversationForTools,\s*conversationToolOptions,\s*isConversationViewer,\s*saveConversationToolOptions,\s*savingTools,\s*\]/,
    );
  });
});

describe('ChatPanel bounded-window operation boundaries', () => {
  it('keeps manual deferred-detail retry behind the automatic hydration flight', async () => {
    const conversation = makeConversation('hydrate-retry-race', 'Newest reply', {
      messages: [
        {
          role: 'user',
          content: 'old',
          timestamp: '2026-09-11T12:00:00.000Z',
          message_id: 'race-0',
        },
        {
          role: 'assistant',
          content: 'middle',
          timestamp: '2026-09-11T12:00:01.000Z',
          message_id: 'race-1',
        },
        {
          role: 'user',
          content: 'new',
          timestamp: '2026-09-11T12:00:02.000Z',
          message_id: 'race-2',
        },
      ],
    });
    const entries: ConversationWindowEntry[] = conversation.messages.map((message, index) => {
      if (index === 0) {
        return {
          index,
          key: message.message_id || String(index),
          state: 'ready' as const,
          message,
          preview: null,
        };
      }
      return {
        index,
        key: message.message_id || String(index),
        state: 'deferred' as const,
        message: null,
        preview: {
          role: message.role,
          content: String(message.content),
          timestamp: message.timestamp,
          message_id: message.message_id || null,
          content_truncated: false,
          has_details: true,
        },
      };
    });
    let rejectNewest: ((reason?: unknown) => void) | undefined;
    let resolveMiddle: ((entry: ConversationWindowEntry) => void) | undefined;
    apiMock.getConversationLatestExchange.mockResolvedValue(makeWindow(conversation, { entries }));
    apiMock.getConversationWindowMessage.mockImplementation((_id: string, index: number) => {
      if (
        index === 2 &&
        apiMock.getConversationWindowMessage.mock.calls.filter(([, i]) => i === 2).length === 1
      ) {
        return new Promise<ConversationWindowEntry>((_resolve, reject) => {
          rejectNewest = reject;
        });
      }
      if (index === 1) {
        return new Promise<ConversationWindowEntry>((resolve) => {
          resolveMiddle = resolve;
        });
      }
      return new Promise<ConversationWindowEntry>(() => undefined);
    });

    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );
    await waitFor(() =>
      expect(apiMock.getConversationWindowMessage.mock.calls.map(([, index]) => index)).toEqual([
        2,
      ]),
    );
    await act(async () => {
      rejectNewest?.(new Error('newest failed'));
    });
    await waitFor(() =>
      expect(apiMock.getConversationWindowMessage.mock.calls.map(([, index]) => index)).toEqual([
        2, 1,
      ]),
    );
    const retryDetails = await screen.findByRole('button', { name: 'Retry details' });
    expect(retryDetails.hasAttribute('disabled')).toBe(true);
    await userEvent.setup().click(retryDetails);
    expect(apiMock.getConversationWindowMessage).toHaveBeenCalledTimes(2);
    await act(async () => {
      resolveMiddle?.({
        ...entries[1],
        state: 'ready',
        message: conversation.messages[1],
        preview: null,
      });
    });
    await waitFor(() => expect(retryDetails.hasAttribute('disabled')).toBe(false));
    await userEvent.setup().click(retryDetails);
    await waitFor(() => expect(apiMock.getConversationWindowMessage).toHaveBeenCalledTimes(3));
  });

  it('restores a pending older-page anchor before queued animation frames run', async () => {
    const frameCallbacks: FrameRequestCallback[] = [];
    window.requestAnimationFrame = vi.fn((callback: FrameRequestCallback) => {
      callback(0);
      return 1;
    });
    const conversation = makeConversation('anchor-detail-race', 'latest', {
      messages: [
        {
          role: 'user',
          content: 'old question',
          timestamp: '2026-09-11T12:00:00.000Z',
          message_id: 'anchor-0',
        },
        {
          role: 'assistant',
          content: 'old response',
          timestamp: '2026-09-11T12:00:01.000Z',
          message_id: 'anchor-1',
        },
        {
          role: 'user',
          content: 'visible question',
          timestamp: '2026-09-11T12:00:02.000Z',
          message_id: 'anchor-2',
        },
        {
          role: 'assistant',
          content: 'deferred latest',
          timestamp: '2026-09-11T12:00:03.000Z',
          message_id: 'anchor-3',
        },
      ],
    });
    const deferred: ConversationWindowEntry = {
      index: 3,
      key: 'anchor-3',
      state: 'deferred',
      message: null,
      preview: {
        role: 'assistant',
        content: 'deferred latest',
        timestamp: conversation.messages[3].timestamp,
        message_id: 'anchor-3',
        content_truncated: false,
        has_details: true,
      },
    };
    const firstPage = makeWindow(conversation, {
      entries: [
        {
          index: 2,
          key: 'anchor-2',
          state: 'ready',
          message: conversation.messages[2],
          preview: null,
        },
      ],
      nextCursor: 'older',
      hasMore: true,
    });
    const olderPage = makeWindow(conversation, {
      entries: [
        {
          index: 0,
          key: 'anchor-0',
          state: 'ready',
          message: conversation.messages[0],
          preview: null,
        },
        {
          index: 1,
          key: 'anchor-1',
          state: 'ready',
          message: conversation.messages[1],
          preview: null,
        },
      ],
      nextCursor: null,
      hasMore: false,
    });
    let resolveDetail: ((entry: ConversationWindowEntry) => void) | undefined;
    let resolveOlder: ((page: ConversationMessageWindow) => void) | undefined;
    apiMock.getConversationLatestExchange.mockResolvedValue(
      makeWindow(conversation, { entries: [deferred], nextCursor: 'older', hasMore: true }),
    );
    apiMock.getConversationMessageWindow.mockResolvedValueOnce(firstPage).mockImplementationOnce(
      () =>
        new Promise<ConversationMessageWindow>((resolve) => {
          resolveOlder = resolve;
        }),
    );
    apiMock.getConversationWindowMessage.mockImplementation(
      () =>
        new Promise<ConversationWindowEntry>((resolve) => {
          resolveDetail = resolve;
        }),
    );
    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );
    const loadEarlier = await screen.findByRole('button', { name: 'Load earlier messages' });
    await waitFor(() => expect(resolveDetail).toBeDefined());
    const root = document.querySelector('.chat-messages') as HTMLElement;
    let scrollTop = 200;
    Object.defineProperty(root, 'scrollTop', {
      configurable: true,
      get: () => scrollTop,
      set: (value: number) => {
        scrollTop = value;
      },
    });
    Object.defineProperties(root, {
      clientHeight: { configurable: true, value: 400 },
      scrollHeight: { configurable: true, value: 1000 },
    });
    root.getBoundingClientRect = () =>
      ({
        top: 100,
        bottom: 500,
        left: 0,
        right: 300,
        width: 300,
        height: 400,
        x: 0,
        y: 100,
        toJSON: () => ({}),
      }) as DOMRect;
    let prepended = false;
    for (const element of Array.from(
      document.querySelectorAll<HTMLElement>('[data-chat-message-key]'),
    )) {
      const key = element.dataset.chatMessageKey;
      element.getBoundingClientRect = () => {
        const top = key === 'anchor-2' ? (prepended ? 360 : 120) : key === 'anchor-3' ? 220 : 160;
        return {
          top,
          bottom: top + 60,
          left: 0,
          right: 300,
          width: 300,
          height: 60,
          x: 0,
          y: top,
          toJSON: () => ({}),
        } as DOMRect;
      };
    }
    window.requestAnimationFrame = vi.fn((callback: FrameRequestCallback) => {
      frameCallbacks.push(callback);
      return frameCallbacks.length;
    });
    fireEvent.scroll(root);
    fireEvent.click(loadEarlier);
    await waitFor(() => expect(resolveOlder).toBeDefined());
    resolveDetail?.({
      index: 3,
      key: 'anchor-3',
      state: 'ready',
      message: conversation.messages[3],
      preview: null,
    });
    await waitFor(() => expect(document.querySelector('.chat-message-deferred')).toBeNull());
    prepended = true;
    resolveOlder?.(olderPage);
    await waitFor(() => expect(scrollTop).toBe(440));
    expect(frameCallbacks.length).toBeGreaterThan(0);
    await act(async () => {
      while (frameCallbacks.length > 0) frameCallbacks.shift()?.(0);
    });
    expect(scrollTop).toBe(440);
  });

  it('loads earlier messages when no message intersects the viewport for anchoring', async () => {
    const conversation = makeConversation('unanchored-older-page', 'latest');
    const latestEntry = makeWindow(conversation).entries[1];
    const firstPage = makeWindow(conversation, {
      entries: [latestEntry],
      nextCursor: 'older',
      hasMore: true,
    });
    const olderPage = makeWindow(conversation, {
      entries: [makeWindow(conversation).entries[0]],
      nextCursor: null,
      hasMore: false,
    });
    apiMock.getConversationLatestExchange.mockResolvedValue(firstPage);
    apiMock.getConversationMessageWindow
      .mockResolvedValueOnce(firstPage)
      .mockResolvedValueOnce(olderPage);

    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );
    const loadEarlier = await screen.findByRole('button', { name: 'Load earlier messages' });
    const root = document.querySelector('.chat-messages') as HTMLElement;
    root.getBoundingClientRect = () =>
      ({
        top: 100,
        bottom: 200,
        left: 0,
        right: 300,
        width: 300,
        height: 100,
        x: 0,
        y: 100,
        toJSON: () => ({}),
      }) as DOMRect;
    for (const element of Array.from(
      document.querySelectorAll<HTMLElement>('[data-chat-message-key]'),
    )) {
      element.getBoundingClientRect = () =>
        ({
          top: 300,
          bottom: 360,
          left: 0,
          right: 300,
          width: 300,
          height: 60,
          x: 0,
          y: 300,
          toJSON: () => ({}),
        }) as DOMRect;
    }

    await userEvent.setup().click(loadEarlier);
    await waitFor(() => expect(apiMock.getConversationMessageWindow).toHaveBeenCalledTimes(2));
    expect(document.querySelector('#chat-window-history-error')).toBeNull();
  });

  it('shows usable conversation tools for a standalone partial window without fetching its full transcript', async () => {
    const conversation = makeConversation('partial-tools', 'partial reply');
    apiMock.getConversationLatestExchange.mockResolvedValue(makeLatestExchange(conversation));
    apiMock.getConversationMessageWindow.mockResolvedValue(
      makeWindow(conversation, { entries: [], nextCursor: null, hasMore: false }),
    );
    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={conversation.id} />,
    );
    await screen.findByText('partial reply');
    const triggers = await screen.findAllByTitle(/Conversation Tools/);
    expect(triggers).toHaveLength(2);
    const headerMatches = document.querySelectorAll('#chat-header-tools-trigger');
    const composerMatches = document.querySelectorAll('#chat-composer-tools-trigger');
    expect(headerMatches).toHaveLength(1);
    expect(composerMatches).toHaveLength(1);
    expect(headerMatches[0].closest('.chat-header-actions')).not.toBeNull();
    expect(composerMatches[0].closest('.chat-composer-footer')).not.toBeNull();
    expect(triggers).toContain(headerMatches[0]);
    expect(triggers).toContain(composerMatches[0]);
    fireEvent.click(headerMatches[0]);
    const dialog = screen.getByRole('dialog', { name: 'Conversation Tools' });
    expect(dialog.querySelector('h4')?.textContent).toBe('Conversation Tools');
    expect(dialog.querySelector('.userspace-tool-bulk-toggle')?.textContent).toMatch(
      /Select all|Deselect all/,
    );
    expect(dialog.textContent).not.toContain('Show tool calls');
    expect(apiMock.getConversation).not.toHaveBeenCalled();
  });
});

describe('ChatPanel user message navigator integration', () => {
  it('derives chronological user-only entries with normalized previews and attachment fallback', async () => {
    const conversation = makeConversation('navigator-1', 'Assistant reply', {
      workspace_id: 'ws-1',
      active_task_id: null,
      messages: [
        {
          role: 'user',
          content: '  First\n\n   message  ',
          timestamp: '2026-07-29T12:00:00.000Z',
          message_id: 'msg-user-1',
        },
        {
          role: 'assistant',
          content: 'First response',
          timestamp: '2026-07-29T12:00:01.000Z',
          message_id: 'msg-assistant-1',
        },
        {
          role: 'user',
          content: JSON.stringify([
            { type: 'text', text: 'Second\nline   with   spaces' },
            { type: 'image_url', image_url: { url: 'https://example.com/two.png' } },
          ]),
          timestamp: '2026-07-29T12:00:02.000Z',
          message_id: 'msg-user-2',
        },
        {
          role: 'assistant',
          content: 'Second response',
          timestamp: '2026-07-29T12:00:03.000Z',
          message_id: 'msg-assistant-2',
        },
        {
          role: 'user',
          content: [
            {
              type: 'image_url',
              image_url: { url: 'https://example.com/only-attachment.png' },
            },
          ],
          timestamp: '2026-07-29T12:00:04.000Z',
        },
      ],
    });

    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-1"
        workspaceChatState={{ ...makeWorkspaceChatState(conversation), active_task: null }}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
        embedded
      />,
    );

    await waitFor(() => {
      expect(chatMessageNavigatorMock.renderSpy).toHaveBeenCalled();
    });

    const latestCalls = chatMessageNavigatorMock.renderSpy.mock.calls;
    const latestCall = latestCalls[latestCalls.length - 1]?.[0];
    expect(latestCall?.entries).toEqual([
      {
        key: 'msg-user-1',
        messageIndex: 0,
        preview: 'First message',
      },
      {
        key: 'msg-user-2',
        messageIndex: 2,
        preview: 'Second line with spaces',
      },
      {
        key: expect.any(String),
        messageIndex: 4,
        preview: '1 attachment',
      },
    ]);
  });

  it('keeps the latest navigator destination selected through intermediate smooth-scroll frames, then resumes geometry tracking after completion and cancellation', async () => {
    const user = userEvent.setup();
    const conversation = makeConversation('navigator-2', 'Assistant reply', {
      workspace_id: 'ws-1',
      active_task_id: null,
      messages: [
        {
          role: 'user',
          content: 'First question',
          timestamp: '2026-07-29T12:10:00.000Z',
          message_id: 'msg-user-a',
        },
        {
          role: 'assistant',
          content: 'First answer',
          timestamp: '2026-07-29T12:10:01.000Z',
          message_id: 'msg-assistant-a',
        },
        {
          role: 'user',
          content: 'Second question',
          timestamp: '2026-07-29T12:10:02.000Z',
          message_id: 'msg-user-b',
        },
        {
          role: 'assistant',
          content: 'Second answer',
          timestamp: '2026-07-29T12:10:03.000Z',
          message_id: 'msg-assistant-b',
        },
        {
          role: 'user',
          content: 'Third question',
          timestamp: '2026-07-29T12:10:04.000Z',
          message_id: 'msg-user-c',
        },
      ],
    });

    const frameCallbacks: FrameRequestCallback[] = [];
    const flushAnimationFrames = () => {
      const pending = frameCallbacks.splice(0, frameCallbacks.length);
      pending.forEach((callback) => callback(0));
    };
    const requestAnimationFrameSpy = vi
      .spyOn(window, 'requestAnimationFrame')
      .mockImplementation((callback: FrameRequestCallback) => {
        frameCallbacks.push(callback);
        return frameCallbacks.length;
      });

    try {
      renderChatPanel(
        <ChatPanel
          currentUser={currentUser}
          workspaceId="ws-1"
          workspaceChatState={{ ...makeWorkspaceChatState(conversation), active_task: null }}
          workspaceAvailableTools={[]}
          workspaceSelectedToolIds={[]}
          embedded
        />,
      );

      const messagesRoot = await waitFor(() => {
        const element = document.querySelector('.chat-messages') as HTMLElement | null;
        expect(element).toBeTruthy();
        return element as HTMLElement;
      });
      let scrollTop = 120;
      Object.defineProperty(messagesRoot, 'scrollTop', {
        configurable: true,
        get: () => scrollTop,
        set: (value: number) => {
          scrollTop = value;
        },
      });
      Object.defineProperty(messagesRoot, 'clientHeight', {
        configurable: true,
        value: 400,
      });
      Object.defineProperty(messagesRoot, 'scrollHeight', {
        configurable: true,
        get: () => 1500,
      });
      messagesRoot.getBoundingClientRect = () =>
        ({
          top: 100,
          bottom: 500,
          left: 0,
          right: 300,
          width: 300,
          height: 400,
          x: 0,
          y: 100,
          toJSON: () => ({}),
        }) as DOMRect;

      const scrollToMock = vi.fn();
      messagesRoot.scrollTo = scrollToMock;

      const wrappers = await waitFor(() => {
        const elements = document.querySelectorAll('.chat-branch-wrapper-user');
        expect(elements).toHaveLength(3);
        return elements;
      });
      const wrapperTops = [120, 220, 430];
      wrappers.forEach((wrapper, index) => {
        wrapper.getBoundingClientRect = () =>
          ({
            top: wrapperTops[index],
            bottom: wrapperTops[index] + 60,
            left: 0,
            right: 300,
            width: 300,
            height: 60,
            x: 0,
            y: wrapperTops[index],
            toJSON: () => ({}),
          }) as DOMRect;
      });
      flushAnimationFrames();

      await waitFor(() => {
        expect(
          screen.getByRole('button', { name: 'Jump to user message: Second question' }),
        ).toBeDefined();
      });

      await user.click(
        screen.getByRole('button', { name: 'Jump to user message: First question' }),
      );
      await user.click(
        screen.getByRole('button', { name: 'Jump to user message: Second question' }),
      );

      expect(screen.getByLabelText('User message navigation').getAttribute('data-active-key')).toBe(
        'msg-user-b',
      );
      expect(scrollToMock).toHaveBeenLastCalledWith({
        top: scrollTop + wrapperTops[1] - 100 - 400 * 0.25,
        behavior: 'smooth',
      });

      const renderCountBeforeFirstIntermediateScroll =
        chatMessageNavigatorMock.renderSpy.mock.calls.length;
      wrapperTops[0] = 120;
      wrapperTops[1] = 260;
      wrapperTops[2] = 420;
      fireEvent.scroll(messagesRoot);
      flushAnimationFrames();

      await waitFor(() => {
        expect(
          screen.getByLabelText('User message navigation').getAttribute('data-active-key'),
        ).toBe('msg-user-b');
      });
      const firstIntermediateKeys = chatMessageNavigatorMock.renderSpy.mock.calls
        .slice(renderCountBeforeFirstIntermediateScroll)
        .map((call) => call[0].activeKey);
      expect(firstIntermediateKeys).not.toContain('msg-user-a');

      await user.click(
        screen.getByRole('button', { name: 'Jump to user message: Third question' }),
      );

      expect(screen.getByLabelText('User message navigation').getAttribute('data-active-key')).toBe(
        'msg-user-c',
      );
      expect(scrollToMock).toHaveBeenLastCalledWith({
        top: scrollTop + wrapperTops[2] - 100 - 400 * 0.25,
        behavior: 'smooth',
      });

      const renderCountBeforeSecondIntermediateScroll =
        chatMessageNavigatorMock.renderSpy.mock.calls.length;
      wrapperTops[0] = -40;
      wrapperTops[1] = 120;
      wrapperTops[2] = 260;
      fireEvent.scroll(messagesRoot);
      flushAnimationFrames();

      await waitFor(() => {
        expect(
          screen.getByLabelText('User message navigation').getAttribute('data-active-key'),
        ).toBe('msg-user-c');
      });
      const secondIntermediateKeys = chatMessageNavigatorMock.renderSpy.mock.calls
        .slice(renderCountBeforeSecondIntermediateScroll)
        .map((call) => call[0].activeKey);
      expect(secondIntermediateKeys).not.toContain('msg-user-b');

      scrollTop = 340;
      wrapperTops[0] = -260;
      wrapperTops[1] = -20;
      wrapperTops[2] = 150;
      fireEvent.scroll(messagesRoot);
      flushAnimationFrames();

      await waitFor(() => {
        expect(
          screen.getByLabelText('User message navigation').getAttribute('data-active-key'),
        ).toBe('msg-user-c');
      });

      await user.click(
        screen.getByRole('button', { name: 'Jump to user message: Third question' }),
      );
      fireEvent.wheel(messagesRoot);
      wrapperTops[0] = -160;
      wrapperTops[1] = 150;
      wrapperTops[2] = 340;
      fireEvent.scroll(messagesRoot);
      flushAnimationFrames();

      await waitFor(() => {
        expect(
          screen.getByLabelText('User message navigation').getAttribute('data-active-key'),
        ).toBe('msg-user-b');
      });
    } finally {
      requestAnimationFrameSpy.mockRestore();
    }
  });

  it('disables auto-follow after a navigator jump until normal scrolling re-enables it', async () => {
    const user = userEvent.setup();
    const baseConversation = makeConversation('navigator-2b', 'Assistant reply', {
      workspace_id: 'ws-1',
      active_task_id: null,
      messages: [
        {
          role: 'user',
          content: 'First question',
          timestamp: '2026-07-29T12:10:00.000Z',
          message_id: 'msg-user-a',
        },
        {
          role: 'assistant',
          content: 'First answer',
          timestamp: '2026-07-29T12:10:01.000Z',
          message_id: 'msg-assistant-a',
        },
        {
          role: 'user',
          content: 'Second question',
          timestamp: '2026-07-29T12:10:02.000Z',
          message_id: 'msg-user-b',
        },
      ],
    });

    const { rerender } = renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-1"
        workspaceChatState={{ ...makeWorkspaceChatState(baseConversation), active_task: null }}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
        embedded
      />,
    );

    const messagesRoot = await waitFor(() => {
      const element = document.querySelector('.chat-messages') as HTMLElement | null;
      expect(element).toBeTruthy();
      return element as HTMLElement;
    });

    let scrollTop = 300;
    Object.defineProperty(messagesRoot, 'scrollTop', {
      configurable: true,
      get: () => scrollTop,
      set: (value: number) => {
        scrollTop = value;
      },
    });
    Object.defineProperty(messagesRoot, 'clientHeight', {
      configurable: true,
      value: 400,
    });
    Object.defineProperty(messagesRoot, 'scrollHeight', {
      configurable: true,
      get: () => 1200,
    });

    await user.click(screen.getByRole('button', { name: 'Jump to user message: Second question' }));
    defaultPrototypeScrollTo.mockClear();

    const updatedConversation = {
      ...baseConversation,
      messages: [
        ...baseConversation.messages,
        {
          role: 'assistant' as const,
          content: 'Follow-up answer',
          timestamp: '2026-07-29T12:10:03.000Z',
          message_id: 'msg-assistant-b',
        },
      ],
    };

    rerender(
      <AvailableModelsProvider>
        <ChatPanel
          currentUser={currentUser}
          workspaceId="ws-1"
          workspaceChatState={{ ...makeWorkspaceChatState(updatedConversation), active_task: null }}
          workspaceAvailableTools={[]}
          workspaceSelectedToolIds={[]}
          embedded
        />
      </AvailableModelsProvider>,
    );

    await waitFor(() => {
      expect(screen.getByText('Follow-up answer')).toBeDefined();
    });
    expect(defaultPrototypeScrollTo).not.toHaveBeenCalled();

    scrollTop = 760;
    fireEvent.scroll(messagesRoot);

    const afterBottomConversation = {
      ...updatedConversation,
      messages: [
        ...updatedConversation.messages,
        {
          role: 'assistant' as const,
          content: 'Newest answer',
          timestamp: '2026-07-29T12:10:04.000Z',
          message_id: 'msg-assistant-c',
        },
      ],
    };

    defaultPrototypeScrollTo.mockClear();
    rerender(
      <AvailableModelsProvider>
        <ChatPanel
          currentUser={currentUser}
          workspaceId="ws-1"
          workspaceChatState={{
            ...makeWorkspaceChatState(afterBottomConversation),
            active_task: null,
          }}
          workspaceAvailableTools={[]}
          workspaceSelectedToolIds={[]}
          embedded
        />
      </AvailableModelsProvider>,
    );

    await waitFor(() => {
      expect(screen.getByText('Newest answer')).toBeDefined();
    });
    expect(scrollTop).toBe(1200);
    expect(defaultPrototypeScrollTo).not.toHaveBeenCalled();
  });

  it('tracks the latest user message at or above the focus line on chat scroll', async () => {
    const conversation = makeConversation('navigator-3', 'Assistant reply', {
      workspace_id: 'ws-1',
      active_task_id: null,
      messages: [
        {
          role: 'user',
          content: 'First question',
          timestamp: '2026-07-29T12:20:00.000Z',
          message_id: 'msg-user-1',
        },
        {
          role: 'assistant',
          content: 'First answer',
          timestamp: '2026-07-29T12:20:01.000Z',
          message_id: 'msg-assistant-1',
        },
        {
          role: 'user',
          content: 'Second question',
          timestamp: '2026-07-29T12:20:02.000Z',
          message_id: 'msg-user-2',
        },
        {
          role: 'assistant',
          content: 'Second answer',
          timestamp: '2026-07-29T12:20:03.000Z',
          message_id: 'msg-assistant-2',
        },
        {
          role: 'user',
          content: 'Third question',
          timestamp: '2026-07-29T12:20:04.000Z',
          message_id: 'msg-user-3',
        },
      ],
    });

    const requestAnimationFrameSpy = vi
      .spyOn(window, 'requestAnimationFrame')
      .mockImplementation((callback: FrameRequestCallback) => {
        callback(0);
        return 1;
      });
    const cancelAnimationFrameSpy = vi
      .spyOn(window, 'cancelAnimationFrame')
      .mockImplementation(() => undefined);

    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-1"
        workspaceChatState={{ ...makeWorkspaceChatState(conversation), active_task: null }}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
        embedded
      />,
    );

    const messagesRoot = await waitFor(() => {
      const element = document.querySelector('.chat-messages') as HTMLElement | null;
      expect(element).toBeTruthy();
      return element as HTMLElement;
    });

    let scrollTop = 0;
    Object.defineProperty(messagesRoot, 'scrollTop', {
      configurable: true,
      get: () => scrollTop,
      set: (value: number) => {
        scrollTop = value;
      },
    });
    Object.defineProperty(messagesRoot, 'clientHeight', {
      configurable: true,
      value: 400,
    });
    Object.defineProperty(messagesRoot, 'scrollHeight', {
      configurable: true,
      value: 1200,
    });
    messagesRoot.getBoundingClientRect = () =>
      ({
        top: 0,
        bottom: 400,
        left: 0,
        right: 300,
        width: 300,
        height: 400,
        x: 0,
        y: 0,
        toJSON: () => ({}),
      }) as DOMRect;

    const userWrappers = Array.from(
      document.querySelectorAll('.chat-branch-wrapper-user'),
    ) as HTMLElement[];
    const wrapperTops = [20, 180, 340];
    userWrappers.forEach((wrapper, index) => {
      wrapper.getBoundingClientRect = () =>
        ({
          top: wrapperTops[index],
          bottom: wrapperTops[index] + 60,
          left: 0,
          right: 300,
          width: 300,
          height: 60,
          x: 0,
          y: wrapperTops[index],
          toJSON: () => ({}),
        }) as DOMRect;
    });

    fireEvent.scroll(messagesRoot);

    await waitFor(() => {
      expect(screen.getByLabelText('User message navigation').getAttribute('data-active-key')).toBe(
        'msg-user-1',
      );
    });

    expect(requestAnimationFrameSpy).toHaveBeenCalled();
    expect(cancelAnimationFrameSpy).not.toHaveBeenCalled();
  });

  it('does not render the navigator before there are two persisted user entries', async () => {
    const conversation = makeConversation('navigator-4', 'Assistant reply', {
      workspace_id: 'ws-1',
      active_task_id: null,
      messages: [
        {
          role: 'user',
          content: 'Only user question',
          timestamp: '2026-07-29T12:30:00.000Z',
          message_id: 'msg-user-only',
        },
        {
          role: 'assistant',
          content: 'Assistant answer',
          timestamp: '2026-07-29T12:30:01.000Z',
          message_id: 'msg-assistant-only',
        },
      ],
    });

    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-1"
        workspaceChatState={{ ...makeWorkspaceChatState(conversation), active_task: null }}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
        embedded
      />,
    );

    await waitFor(() => {
      expect(screen.getByText('Only user question')).toBeDefined();
    });

    expect(screen.queryByLabelText('User message navigation')).toBeNull();
    expect(chatMessageNavigatorMock.renderSpy).not.toHaveBeenCalled();
  });
});

type ComposerGeometry = {
  editorHeight: number;
  footerHeight: number;
  previewHeight: number;
};

function configureComposerGeometry(availableHeight = 800) {
  const main = document.getElementById('chat-main') as HTMLElement;
  const area = document.getElementById('chat-workbench-composer') as HTMLElement;
  const card = area.querySelector('.chat-composer-card') as HTMLElement;
  const field = area.querySelector('.chat-input-field') as HTMLElement;
  const editor = screen.getByLabelText('Message') as HTMLElement;
  const footer = area.querySelector('[data-chat-composer-footer]') as HTMLElement;
  const previews = area.querySelector('.chat-composer-attachments') as HTMLElement;
  const geometry: ComposerGeometry = { editorHeight: 24, footerHeight: 41, previewHeight: 0 };

  Object.defineProperty(main, 'clientHeight', { configurable: true, value: availableHeight });
  area.style.padding = '8px 0';
  area.style.borderWidth = '0';
  area.style.rowGap = '4px';
  card.style.padding = '0';
  card.style.borderTopWidth = '1px';
  card.style.borderBottomWidth = '1px';
  card.style.rowGap = '8px';
  field.style.padding = '12px 0';
  field.style.borderWidth = '0';
  editor.style.minHeight = '24px';
  Object.defineProperty(editor, 'scrollHeight', {
    configurable: true,
    get: () => geometry.editorHeight,
  });
  footer.getBoundingClientRect = () => ({ width: 300, height: geometry.footerHeight }) as DOMRect;
  previews.getBoundingClientRect = () =>
    ({ width: 300, height: geometry.previewHeight }) as DOMRect;

  return { area, editor, footer, geometry };
}

function notifyComposerResize(target?: Element) {
  act(() => ResizeObserverMock.notify(target));
}

function pastePlainText(editor: HTMLElement, text: string) {
  editor.focus();
  const range = document.createRange();
  range.selectNodeContents(editor);
  range.collapse(false);
  window.getSelection()?.removeAllRanges();
  window.getSelection()?.addRange(range);
  fireEvent.paste(editor, { clipboardData: { getData: () => text } });
}

describe('ChatPanel resize and mobile sidebar integration', () => {
  it('includes needs-model notice height and observes wrapping', async () => {
    const created = makeConversation('notice-height', '', { messages: [] });
    apiMock.listConversationSummaries.mockResolvedValue([]);
    apiMock.createConversation.mockResolvedValueOnce(created);
    apiMock.getConversation.mockResolvedValue(created);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeWindow(created));
    renderChatPanel(<ChatPanel currentUser={currentUser} desktop personalOnly needsModel />);
    await screen.findByLabelText('Message');
    const { area } = configureComposerGeometry();
    const notice = document.getElementById('desktop-chat-needs-model') as HTMLElement;
    let height = 60;
    notice.getBoundingClientRect = () => ({ height }) as DOMRect;
    notifyComposerResize(notice);
    await waitFor(() => expect(parseFloat(area.style.height)).toBeGreaterThanOrEqual(155));
    const initialHeight = parseFloat(area.style.height);
    height = 100;
    notifyComposerResize(notice);
    await waitFor(() => expect(parseFloat(area.style.height)).toBe(initialHeight + 40));
  });

  it('dismisses the compact drawer after selecting a conversation and preserves the wide sidebar', async () => {
    let compact = true;
    let mediaChange: (event: { matches: boolean }) => void = () => {};
    window.matchMedia = vi.fn().mockImplementation(() => ({
      matches: compact,
      addEventListener: (_name: string, listener: typeof mediaChange) => {
        mediaChange = listener;
      },
      removeEventListener: vi.fn(),
    }));
    const current = makeConversation('drawer-current', 'Current reply', {
      title: 'Current conversation',
      workspace_id: 'ws-1',
      active_task_id: null,
    });
    const other = makeConversation('drawer-other', 'Other reply', {
      title: 'Other conversation',
      workspace_id: 'ws-1',
      active_task_id: null,
    });
    apiMock.getConversation.mockResolvedValue(other);
    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-1"
        workspaceChatState={{
          ...makeWorkspaceChatState(current),
          conversations: [current, other],
          active_task: null,
        }}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
        desktop
      />,
    );
    const toggle = await screen.findByRole('button', { name: 'Open chat sidebar' });
    fireEvent.click(toggle);
    fireEvent.click(await screen.findByText('Other conversation'));
    expect(toggle.getAttribute('aria-expanded')).toBe('false');
    expect(document.getElementById('chat-workbench-sidebar')).toBeNull();
    expect(document.activeElement).toBe(toggle);
    compact = false;
    act(() => mediaChange({ matches: false }));
    expect(document.getElementById('chat-workbench-sidebar')).toBeTruthy();
  });

  it('dismisses the empty compact drawer when starting a conversation', async () => {
    window.matchMedia = vi.fn().mockImplementation(() => ({
      matches: true,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }));
    const current = makeConversation('empty-drawer-current', 'Existing reply', {
      workspace_id: 'ws-1',
      active_task_id: null,
    });
    apiMock.createConversation.mockResolvedValue(makeConversation('drawer-created', ''));
    const panel = (empty: boolean) => (
      <AvailableModelsProvider>
        <ChatPanel
          currentUser={currentUser}
          workspaceId="ws-1"
          workspaceChatState={{
            ...makeWorkspaceChatState(current),
            conversations: empty ? [] : [current],
            active_task: null,
          }}
          workspaceAvailableTools={[]}
          workspaceSelectedToolIds={[]}
          desktop
        />
      </AvailableModelsProvider>
    );
    const view = render(panel(false));
    const toggle = await screen.findByRole('button', { name: 'Open chat sidebar' });
    fireEvent.click(toggle);
    view.rerender(panel(true));
    fireEvent.click(await screen.findByRole('button', { name: 'Start a conversation' }));
    expect(document.getElementById('chat-workbench-sidebar')).toBeNull();
  });

  it('releases the desktop drawer focus trap when chat becomes inactive', async () => {
    window.matchMedia = vi.fn().mockImplementation(() => ({
      matches: true,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }));
    const conversation = makeConversation('inactive-drawer', 'Assistant reply', {
      workspace_id: 'ws-1',
      active_task_id: null,
    });
    const app = (active: boolean) => (
      <AvailableModelsProvider>
        <div hidden={!active}>
          <ChatPanel
            currentUser={currentUser}
            workspaceId="ws-1"
            workspaceChatState={{ ...makeWorkspaceChatState(conversation), active_task: null }}
            workspaceAvailableTools={[]}
            workspaceSelectedToolIds={[]}
            desktop
            desktopRouteActive={active}
          />
        </div>
        <div hidden={active}>
          <button>Settings first</button>
          <button>Settings second</button>
        </div>
      </AvailableModelsProvider>
    );
    const view = render(app(true));
    const toggle = await screen.findByRole('button', { name: 'Open chat sidebar' });
    fireEvent.click(toggle);
    expect(document.activeElement?.closest('#chat-workbench-sidebar')).toBeTruthy();
    view.rerender(app(false));
    expect(document.activeElement).not.toBe(toggle);
    const first = screen.getByRole('button', { name: 'Settings first' });
    first.focus();
    await userEvent.setup().tab();
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Settings second' }));
    view.rerender(app(true));
    expect(screen.getByRole('button', { name: 'Open chat sidebar' })).toBeTruthy();
  });
  it('restores focus when dismissing the compact desktop history drawer', async () => {
    window.matchMedia = vi.fn().mockImplementation(() => ({
      matches: true,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }));
    const conversation = makeConversation('desktop-drawer', 'Assistant reply', {
      workspace_id: 'ws-1',
      active_task_id: null,
    });
    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-1"
        workspaceChatState={{ ...makeWorkspaceChatState(conversation), active_task: null }}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
        desktop
      />,
    );
    const toggle = await screen.findByRole('button', { name: 'Open chat sidebar' });
    fireEvent.click(toggle);
    expect(toggle.getAttribute('aria-expanded')).toBe('true');
    expect(screen.getByRole('dialog', { name: 'Chat history' }).getAttribute('aria-modal')).toBe(
      'true',
    );
    expect(document.activeElement?.closest('#chat-workbench-sidebar')).toBeTruthy();
    await userEvent.setup().tab({ shift: true });
    expect(document.activeElement?.closest('#chat-workbench-sidebar')).toBeTruthy();
    await userEvent.setup().tab();
    expect(document.activeElement?.closest('#chat-workbench-sidebar')).toBeTruthy();
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(toggle.getAttribute('aria-expanded')).toBe('false');
    fireEvent.click(toggle);
    fireEvent.keyDown(document.activeElement!, { key: 'Escape' });
    expect(toggle.getAttribute('aria-expanded')).toBe('false');
    expect(document.activeElement).toBe(toggle);
    fireEvent.click(toggle);
    fireEvent.click(document.getElementById('chat-mobile-sidebar-scrim')!);
    expect(toggle.getAttribute('aria-expanded')).toBe('false');
    expect(document.activeElement).toBe(toggle);
  });
  it('closes the desktop drawer before opening the archive and restores focus on close', async () => {
    window.matchMedia = vi.fn().mockImplementation(() => ({
      matches: true,
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    }));
    const chat = makeConversation('desktop-archive', 'Prior answer');
    apiMock.listConversationSummaries.mockResolvedValue([]);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeWindow(chat));
    renderChatPanel(
      <ChatPanel currentUser={currentUser} initialConversationId={chat.id} desktop />,
    );
    const toggle = await screen.findByRole('button', { name: 'Open chat sidebar' });
    fireEvent.click(toggle);
    fireEvent.click(await screen.findByRole('button', { name: 'Show Older' }));
    const search = await screen.findByLabelText('Search older conversations');
    expect(document.getElementById('chat-mobile-sidebar-scrim')).toBeNull();
    expect(document.activeElement).toBe(search);
    fireEvent.keyDown(search, { key: 'Escape' });
    expect(document.activeElement).toBe(toggle);
  });
  it('preserves the wide sidebar preference across a compact drawer round trip', async () => {
    let mediaChange: (event: { matches: boolean }) => void = () => {};
    window.matchMedia = vi.fn().mockImplementation(() => ({
      matches: false,
      addEventListener: (_name: string, listener: typeof mediaChange) => {
        mediaChange = listener;
      },
      removeEventListener: vi.fn(),
    }));
    const conversation = makeConversation('drawer-roundtrip', 'Assistant reply', {
      workspace_id: 'ws-1',
      active_task_id: null,
    });
    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-1"
        workspaceChatState={{ ...makeWorkspaceChatState(conversation), active_task: null }}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
        desktop
      />,
    );
    await screen.findByLabelText('Message');
    expect(document.getElementById('chat-workbench-sidebar')).toBeTruthy();
    act(() => mediaChange({ matches: true }));
    expect(document.getElementById('chat-workbench-sidebar')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Open chat sidebar' }));
    expect(screen.getByRole('dialog', { name: 'Chat history' })).toBeTruthy();
    fireEvent.click(document.getElementById('chat-mobile-sidebar-scrim')!);
    act(() => mediaChange({ matches: false }));
    expect(document.getElementById('chat-workbench-sidebar')).toBeTruthy();
    expect(document.getElementById('chat-workbench-sidebar')?.getAttribute('role')).toBeNull();
  });
  it('retains a measurable desktop composer when a suspended draft changes between observer frames', async () => {
    const chat = makeConversation('measurement-rebind', 'Prior answer');
    apiMock.listConversationSummaries.mockResolvedValue([]);
    apiMock.getConversationLatestExchange.mockResolvedValue(makeWindow(chat));
    const app = (hidden: boolean) => (
      <AvailableModelsProvider>
        <div style={hidden ? { display: 'none' } : undefined}>
          <ChatPanel
            currentUser={currentUser}
            initialConversationId={chat.id}
            personalOnly
            desktopLaunchId={hidden ? 'first' : 'second'}
            desktopReconnecting={hidden}
          />
        </div>
      </AvailableModelsProvider>
    );
    const view = render(app(false));
    await screen.findByLabelText('Message');
    const { area, geometry, editor } = configureComposerGeometry();
    const main = document.getElementById('chat-main')!;
    notifyComposerResize();
    expect(area.style.height).toBe('115px');
    Object.defineProperty(main, 'clientHeight', { configurable: true, value: 0 });
    view.rerender(app(true));
    notifyComposerResize();
    expect(area.style.height).toBe('115px');
    geometry.editorHeight = 48;
    Object.defineProperty(main, 'clientHeight', { configurable: true, value: 800 });
    view.rerender(app(false));
    expect(screen.getByLabelText('Message')).toBe(editor);
    expect(area.style.height).toBe('139px');
  });

  function renderEmbeddedComposer(id: string) {
    const conversation = makeConversation(id, 'Transcript remains', {
      workspace_id: 'ws-compose',
      active_task_id: null,
    });
    apiMock.getConversation.mockResolvedValue(conversation);
    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-compose"
        workspaceChatState={{ ...makeWorkspaceChatState(conversation), active_task: null }}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
        embedded
      />,
    );
  }

  it('focuses padding at the end, but preserves an existing selection and shift-click', async () => {
    renderEmbeddedComposer('padding-focus');
    const editor = await screen.findByLabelText('Message');
    const field = editor.parentElement!;
    Object.defineProperties(field, {
      scrollHeight: { configurable: true, value: 200 },
      clientHeight: { configurable: true, value: 100 },
      clientWidth: { configurable: true, value: 200 },
      clientLeft: { configurable: true, value: 0 },
    });
    field.style.paddingLeft = '10px';
    field.style.paddingRight = '10px';
    field.getBoundingClientRect = () => ({ left: 0 }) as DOMRect;
    editor.blur();
    editor.textContent = 'draft';
    fireEvent.input(editor);
    const press = (clientX = 50) =>
      new MouseEvent('mousedown', { bubbles: true, cancelable: true, clientX });
    const first = press(5);
    fireEvent(field, first);
    const selection = window.getSelection();
    expect(first.defaultPrevented).toBe(true);
    expect(document.activeElement).toBe(editor);
    expect(selection?.anchorNode).toBe(editor);
    expect(selection?.isCollapsed).toBe(true);
    expect(selection?.anchorOffset).toBe(1);
    expect(field.scrollTop).toBe(200);
    const range = document.createRange();
    range.setStart(editor.firstChild!, 2);
    range.collapse(true);
    window.getSelection()?.removeAllRanges();
    window.getSelection()?.addRange(range);
    field.scrollTop = 40;
    const focused = press();
    fireEvent(field, focused);
    expect(focused.defaultPrevented).toBe(true);
    expect(window.getSelection()?.anchorOffset).toBe(2);
    expect(field.scrollTop).toBe(40);
    editor.blur();
    const shiftedRange = document.createRange();
    shiftedRange.setStart(editor.firstChild!, 2);
    shiftedRange.collapse(true);
    window.getSelection()?.removeAllRanges();
    window.getSelection()?.addRange(shiftedRange);
    const shifted = new MouseEvent('mousedown', {
      bubbles: true,
      cancelable: true,
      shiftKey: true,
      clientX: 50,
    });
    fireEvent(field, shifted);
    expect(shifted.defaultPrevented).toBe(false);
    expect(document.activeElement).not.toBe(editor);
    expect(window.getSelection()?.anchorOffset).toBe(2);
    const child = press();
    fireEvent(editor, child);
    expect(child.defaultPrevented).toBe(false);
  });

  it.each([
    ['ltr', 200, 180, 0, '0px', 180],
    ['rtl', 200, 180, 20, '0px', 19],
    ['ltr', 200, 200, 0, '10px', 195],
    ['rtl', 200, 200, 0, '10px', 5],
  ])(
    'ignores overflowing %s scrollbar or overlay padding (%s)',
    async (direction, offsetWidth, clientWidth, clientLeft, padding, clientX) => {
      renderEmbeddedComposer(`scrollbar-${direction}-${padding}-${clientX}`);
      const editor = await screen.findByLabelText('Message');
      const field = editor.parentElement!;
      editor.blur();
      Object.defineProperties(field, {
        scrollHeight: { configurable: true, value: 200 },
        clientHeight: { configurable: true, value: 100 },
        offsetWidth: { configurable: true, value: offsetWidth },
        clientWidth: { configurable: true, value: clientWidth },
        clientLeft: { configurable: true, value: clientLeft },
      });
      field.style.direction = direction;
      field.style.paddingLeft = padding;
      field.style.paddingRight = padding;
      field.getBoundingClientRect = () => ({ left: 0 }) as DOMRect;
      const event = new MouseEvent('mousedown', { bubbles: true, cancelable: true, clientX });
      fireEvent(field, event);
      expect(event.defaultPrevented).toBe(false);
      expect(document.activeElement).not.toBe(editor);
    },
  );

  it('temporarily unstretches the editor when measuring and restores scroll', async () => {
    renderEmbeddedComposer('natural-measurement');
    await screen.findByLabelText('Message');
    const { editor } = configureComposerGeometry();
    const field = editor.parentElement!;
    editor.style.flex = '1 0 auto';
    editor.style.height = '80px';
    field.scrollTop = 25;
    const observed: string[] = [];
    Object.defineProperty(editor, 'scrollHeight', {
      configurable: true,
      get: () => {
        observed.push(`${editor.style.flex}|${editor.style.height}`);
        field.scrollTop = 0;
        return 24;
      },
    });
    notifyComposerResize();
    expect(observed).toContain('0 0 auto|auto');
    expect(editor.style.flex).toBe('1 0 auto');
    expect(editor.style.height).toBe('80px');
    expect(field.scrollTop).toBe(25);
  });

  it('collapses at the 72px keyboard sash floor and restores that height', async () => {
    setChatLayoutCookie(currentUser.id, {
      showSidebar: false,
      sidebarWidth: 280,
      inputAreaHeight: 80,
      isInputAreaCollapsed: false,
      isMessagesCollapsed: false,
      isManualResize: true,
    });
    const clientHeightSpy = vi
      .spyOn(window.HTMLElement.prototype, 'clientHeight', 'get')
      .mockImplementation(function (this: HTMLElement) {
        return this.id === 'chat-main' ? 800 : 0;
      });
    renderEmbeddedComposer('compact-keyboard-floor');
    await screen.findByLabelText('Message');
    const { area, geometry } = configureComposerGeometry();
    const card = area.querySelector<HTMLElement>('.chat-composer-card')!;
    const field = area.querySelector<HTMLElement>('.chat-input-field')!;
    area.style.padding = '0';
    area.style.rowGap = '0';
    card.style.rowGap = '0';
    field.style.padding = '0';
    geometry.footerHeight = 30;
    notifyComposerResize();
    expect(area.style.height).toBe('80px');
    fireEvent.keyDown(
      screen.getByRole('separator', { name: 'Resize chat messages and composer' }),
      {
        key: 'ArrowDown',
      },
    );
    expect(area.style.height).toBe('72px');
    fireEvent.keyDown(
      screen.getByRole('separator', { name: 'Resize chat messages and composer' }),
      {
        key: 'ArrowDown',
      },
    );
    const restore = screen.getByRole('separator', { name: 'Restore chat composer' });
    expect(area.style.display).toBe('none');
    fireEvent.keyDown(restore, { key: 'Enter' });
    const restoredArea = document.getElementById('chat-workbench-composer')!;
    expect(restoredArea.style.height).toBe('72px');
    expect(restoredArea.style.display).not.toBe('none');
    clientHeightSpy.mockRestore();
  });

  it.each([
    [undefined, '72px'],
    [96, '72px'],
    [97, '97px'],
  ])('uses the compact floor with legacy saved height %s', async (savedHeight, expected) => {
    const clientHeightSpy = vi
      .spyOn(window.HTMLElement.prototype, 'clientHeight', 'get')
      .mockImplementation(function (this: HTMLElement) {
        return this.id === 'chat-main' ? 800 : 0;
      });
    if (savedHeight !== undefined) {
      setChatLayoutCookie(currentUser.id, {
        showSidebar: false,
        sidebarWidth: 280,
        inputAreaHeight: savedHeight,
        isInputAreaCollapsed: false,
        isMessagesCollapsed: false,
      });
    }
    renderEmbeddedComposer(`compact-floor-${savedHeight}`);
    await screen.findByLabelText('Message');
    const { area, geometry } = configureComposerGeometry();
    const card = area.querySelector<HTMLElement>('.chat-composer-card')!;
    const field = area.querySelector<HTMLElement>('.chat-input-field')!;
    area.style.padding = '0';
    area.style.rowGap = '0';
    card.style.rowGap = '0';
    field.style.padding = '0';
    geometry.footerHeight = 30;
    notifyComposerResize();
    await waitFor(() => expect(area.style.height).toBe(expected));
    clientHeightSpy.mockRestore();
  });

  it('sizes the post-load composer to its natural editor, footer, gaps, and borders', async () => {
    renderEmbeddedComposer('natural-initial-height');
    await screen.findByLabelText('Message');
    const { area } = configureComposerGeometry();

    notifyComposerResize();

    await waitFor(() => expect(area.style.height).toBe('115px'));
  });

  it('shrinks back to the one-line natural height after the draft is cleared', async () => {
    renderEmbeddedComposer('natural-shrink-height');
    await screen.findByLabelText('Message');
    const { area, editor, geometry } = configureComposerGeometry();
    const user = userEvent.setup();

    geometry.editorHeight = 120;
    await user.type(editor, 'A draft that wraps onto several measured lines');
    notifyComposerResize();
    await waitFor(() => expect(area.style.height).toBe('211px'));

    geometry.editorHeight = 24;
    await user.clear(editor);
    notifyComposerResize();
    await waitFor(() => expect(area.style.height).toBe('115px'));
  });

  it('remeasures when the composer footer wraps', async () => {
    renderEmbeddedComposer('natural-footer-wrap');
    await screen.findByLabelText('Message');
    const { area, footer, geometry } = configureComposerGeometry();
    notifyComposerResize();
    await waitFor(() => expect(area.style.height).toBe('115px'));

    geometry.footerHeight = 80;
    notifyComposerResize(footer);

    await waitFor(() => expect(area.style.height).toBe('154px'));
  });

  it('persists an autosized structural baseline as automatic and keeps growing after reload', async () => {
    const clientHeightSpy = vi
      .spyOn(window.HTMLElement.prototype, 'clientHeight', 'get')
      .mockImplementation(function (this: HTMLElement) {
        return this.id === 'chat-main' ? 800 : 0;
      });
    renderEmbeddedComposer('automatic-baseline-persistence');
    await screen.findByLabelText('Message');
    let geometry = configureComposerGeometry();
    geometry.geometry.footerHeight = 45;
    notifyComposerResize();
    await waitFor(() => expect(geometry.area.style.height).toBe('119px'));
    await waitFor(() =>
      expect(getChatLayoutCookie(currentUser.id)).toEqual(
        expect.objectContaining({ inputAreaHeight: 119, isManualResize: false }),
      ),
    );

    cleanup();
    renderEmbeddedComposer('automatic-baseline-persistence');
    await screen.findByLabelText('Message');
    geometry = configureComposerGeometry();
    geometry.geometry.footerHeight = 45;
    geometry.geometry.editorHeight = 120;
    notifyComposerResize();

    await waitFor(() => expect(geometry.area.style.height).toBe('215px'));
    clientHeightSpy.mockRestore();
  });

  it('raises a saved manual height to the wrapped footer structural minimum', async () => {
    setChatLayoutCookie(currentUser.id, {
      showSidebar: false,
      sidebarWidth: 280,
      inputAreaHeight: 103,
      isInputAreaCollapsed: false,
      isMessagesCollapsed: false,
    });
    const clientHeightSpy = vi
      .spyOn(window.HTMLElement.prototype, 'clientHeight', 'get')
      .mockImplementation(function (this: HTMLElement) {
        return this.id === 'chat-main' ? 800 : 0;
      });
    renderEmbeddedComposer('saved-manual-structural-minimum');
    await screen.findByLabelText('Message');
    const { area, geometry } = configureComposerGeometry();
    geometry.footerHeight = 45;

    notifyComposerResize();

    await waitFor(() => expect(area.style.height).toBe('119px'));
    clientHeightSpy.mockRestore();
  });

  it('keeps manual sash sizing above the structural minimum', async () => {
    setChatLayoutCookie(currentUser.id, {
      showSidebar: false,
      sidebarWidth: 280,
      inputAreaHeight: 200,
      isInputAreaCollapsed: false,
      isMessagesCollapsed: false,
      isManualResize: true,
    });
    const clientHeightSpy = vi
      .spyOn(window.HTMLElement.prototype, 'clientHeight', 'get')
      .mockImplementation(function (this: HTMLElement) {
        return this.id === 'chat-main' ? 800 : 0;
      });
    renderEmbeddedComposer('manual-sash-structural-minimum');
    await screen.findByLabelText('Message');
    const { area, geometry } = configureComposerGeometry();
    geometry.footerHeight = 45;
    notifyComposerResize();
    await waitFor(() => expect(area.style.height).toBe('200px'));

    geometry.editorHeight = 300;
    notifyComposerResize();
    expect(area.style.height).toBe('200px');

    fireEvent.keyDown(
      screen.getByRole('separator', { name: 'Resize chat messages and composer' }),
      { key: 'Home' },
    );

    await waitFor(() => expect(area.style.height).toBe('119px'));
    clientHeightSpy.mockRestore();
  });

  it('resets manual resize state when clearing and reloading layout for different user', async () => {
    // Setup: user with manual resize stored
    setChatLayoutCookie(currentUser.id, {
      showSidebar: false,
      sidebarWidth: 280,
      inputAreaHeight: 200,
      isInputAreaCollapsed: false,
      isMessagesCollapsed: false,
      isManualResize: true,
    });
    const clientHeightSpy = vi
      .spyOn(window.HTMLElement.prototype, 'clientHeight', 'get')
      .mockImplementation(function (this: HTMLElement) {
        return this.id === 'chat-main' ? 800 : 0;
      });
    renderEmbeddedComposer('manual-resize-state-reset-test');
    await screen.findByLabelText('Message');
    const { area } = configureComposerGeometry();

    // Verify manual resize is active (height locked at 200px)
    notifyComposerResize();
    await waitFor(() => expect(area.style.height).toBe('200px'));

    // Clear the cookie (simulating a different user with no layout)
    document.cookie = `${encodeURIComponent(`chat_layout_${currentUser.id}`)}=; expires=Thu, 01 Jan 1970 00:00:00 GMT; path=/`;

    // Verify the cookie is cleared
    expect(getChatLayoutCookie(currentUser.id)).toBeNull();

    // Re-render same user but now with no stored layout
    // This should trigger the no-stored-layout branch and reset isManualResize to false
    cleanup();
    receivedConversationSharesMock.mockReturnValue({
      shares: [],
      loading: false,
      error: null,
      refresh: vi.fn().mockResolvedValue(undefined),
    });

    renderEmbeddedComposer('manual-resize-state-reset-test-2');
    await screen.findByLabelText('Message');
    const { area: newArea } = configureComposerGeometry();

    // After reload with no stored layout, height should be the default natural height (115px)
    // not the previously stored manual 200px
    notifyComposerResize();
    await waitFor(() => expect(newArea.style.height).toBe('115px'));

    clientHeightSpy.mockRestore();
  });

  it('uses about three quarters of the panel for compose mode and retains it while typing', async () => {
    renderEmbeddedComposer('compose-target-retention');
    await screen.findByLabelText('Message');
    const { area, editor, geometry } = configureComposerGeometry();
    notifyComposerResize();

    fireEvent.click(screen.getByRole('button', { name: 'Expand composer' }));
    await waitFor(() => expect(area.style.height).toBe('600px'));
    await waitFor(() =>
      expect(getChatLayoutCookie(currentUser.id)).toEqual(
        expect.objectContaining({ inputAreaHeight: 115, isManualResize: false }),
      ),
    );

    geometry.editorHeight = 180;
    await userEvent.setup().type(editor, 'Retained compose draft');
    notifyComposerResize();

    expect(area.style.height).toBe('600px');
    expect(editor.textContent).toContain('Retained compose draft');
    expect(screen.getByText('Transcript remains')).toBeDefined();
  });

  it('auto-expands the embedded composer when a pasted draft would overflow', async () => {
    renderEmbeddedComposer('paste-auto-expand');
    await screen.findByLabelText('Message');
    const { area, editor, geometry } = configureComposerGeometry();
    notifyComposerResize();
    geometry.editorHeight = 600;

    pastePlainText(editor, 'A large pasted draft');

    await waitFor(() => expect(area.style.height).toBe('691px'));
    expect(
      screen.getByRole('button', { name: 'Restore composer' }).getAttribute('aria-pressed'),
    ).toBe('true');
    expect(editor.textContent).toContain('A large pasted draft');
  });

  it('caps a huge pasted draft at the compose transcript ceiling', async () => {
    renderEmbeddedComposer('paste-compose-ceiling');
    await screen.findByLabelText('Message');
    const { area, editor, geometry } = configureComposerGeometry();
    notifyComposerResize();
    geometry.editorHeight = 700;

    pastePlainText(editor, 'A huge pasted draft');

    await waitFor(() => expect(area.style.height).toBe('720px'));
  });

  it('keeps the embedded composer at its normal size when a pasted draft fits', async () => {
    renderEmbeddedComposer('paste-stays-normal');
    await screen.findByLabelText('Message');
    const { area, editor } = configureComposerGeometry();
    notifyComposerResize();

    pastePlainText(editor, 'A short pasted draft');

    await waitFor(() => expect(area.style.height).toBe('115px'));
    expect(
      screen.getByRole('button', { name: 'Expand composer' }).getAttribute('aria-pressed'),
    ).toBe('false');
  });

  it('restores the normal composer size after sending an auto-expanded draft', async () => {
    renderEmbeddedComposer('paste-auto-restore');
    await screen.findByLabelText('Message');
    const { area, editor, geometry } = configureComposerGeometry();
    notifyComposerResize();
    geometry.editorHeight = 700;
    pastePlainText(editor, 'A large pasted draft');
    await screen.findByRole('button', { name: 'Restore composer' });

    geometry.editorHeight = 24;
    fireEvent.click(screen.getByRole('button', { name: 'Send message' }));

    await waitFor(() => expect(area.style.height).toBe('115px'));
    expect(screen.getByRole('button', { name: 'Expand composer' })).toBeDefined();
  });

  it('keeps manually expanded composer mode when its draft is cleared', async () => {
    renderEmbeddedComposer('manual-compose-stays-expanded');
    await screen.findByLabelText('Message');
    const { area, editor } = configureComposerGeometry();
    notifyComposerResize();
    fireEvent.click(screen.getByRole('button', { name: 'Expand composer' }));
    await waitFor(() => expect(area.style.height).toBe('600px'));

    await userEvent.setup().type(editor, 'Manual compose draft');
    await userEvent.setup().clear(editor);

    expect(area.style.height).toBe('600px');
    expect(screen.getByRole('button', { name: 'Restore composer' })).toBeDefined();
  });

  it('grows a manually expanded composer to fit typing without shrinking below its base', async () => {
    renderEmbeddedComposer('manual-compose-grow');
    await screen.findByLabelText('Message');
    const { area, editor, geometry } = configureComposerGeometry();
    notifyComposerResize();
    fireEvent.click(screen.getByRole('button', { name: 'Expand composer' }));
    await waitFor(() => expect(area.style.height).toBe('600px'));

    geometry.editorHeight = 650;
    await userEvent.setup().type(editor, 'Long manual compose draft');
    await waitFor(() => expect(area.style.height).toBe('720px'));

    geometry.editorHeight = 24;
    await userEvent.setup().clear(editor);
    await waitFor(() => expect(area.style.height).toBe('600px'));
  });

  it('does not auto-expand the main composer when pasting into an edited message', async () => {
    const conversation = makeConversation('edit-paste-no-expand', 'Assistant reply', {
      workspace_id: 'ws-compose',
      active_task_id: null,
      messages: [
        {
          role: 'user',
          content: 'Editable user message',
          timestamp: '2026-09-01T12:00:00.000Z',
          message_id: 'editable-user-message',
        },
        {
          role: 'assistant',
          content: 'Assistant reply',
          timestamp: '2026-09-01T12:00:01.000Z',
          message_id: 'assistant-reply',
        },
      ],
    });
    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-compose"
        workspaceChatState={{ ...makeWorkspaceChatState(conversation), active_task: null }}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
        embedded
      />,
    );
    await userEvent.setup().click(await screen.findByTitle('Edit and resend'));
    const editInput = await screen.findByLabelText('Edit message');

    pastePlainText(editInput, ' edited text');

    expect(screen.getByRole('button', { name: 'Expand composer' })).toBeDefined();
  });

  it('keeps the embedded transcript and draft mounted while composer mode toggles', async () => {
    const conversation = makeConversation('compose-retention', 'Transcript remains', {
      workspace_id: 'ws-compose',
      active_task_id: null,
    });

    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-compose"
        workspaceChatState={{ ...makeWorkspaceChatState(conversation), active_task: null }}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
        embedded
      />,
    );

    const input = await screen.findByLabelText('Message');
    await userEvent.setup().type(input, 'Retained draft');
    const expand = screen.getByRole('button', { name: 'Expand composer' });
    fireEvent.click(expand);

    expect(screen.getByText('Transcript remains')).toBeDefined();
    expect(screen.getByLabelText('Message').textContent).toContain('Retained draft');
    expect(screen.getByRole('button', { name: 'Restore composer' })).toBeDefined();

    fireEvent.click(screen.getByRole('button', { name: 'Restore composer' }));
    expect(screen.getByLabelText('Message').textContent).toContain('Retained draft');
  });

  it('puts composer controls in the footer and disables preference changes while read-only', async () => {
    const conversation = makeConversation('compose-footer', 'Footer transcript', {
      workspace_id: 'ws-compose',
      active_task_id: null,
    });

    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-compose"
        workspaceChatState={{ ...makeWorkspaceChatState(conversation), active_task: null }}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
        embedded
        readOnly
      />,
    );

    await screen.findByLabelText('Send behavior');
    const footer = document.querySelector<HTMLElement>('[data-chat-composer-footer]');
    expect(footer).not.toBeNull();
    expect(footer?.querySelector('[data-chat-composer-model]')).not.toBeNull();
    expect(footer?.querySelector('.chat-composer-expand-btn')).not.toBeNull();
    expect(screen.getByLabelText('Send behavior').hasAttribute('disabled')).toBe(true);
    const editor = screen.getByLabelText('Message');
    editor.blur();
    const event = new MouseEvent('mousedown', { bubbles: true, cancelable: true });
    fireEvent(editor.parentElement!, event);
    expect(event.defaultPrevented).toBe(false);
    expect(document.activeElement).not.toBe(editor);
  });

  it('uses the composer button to restore a legacy sash-maximized transcript', async () => {
    setChatLayoutCookie(currentUser.id, {
      showSidebar: true,
      sidebarWidth: 280,
      inputAreaHeight: 160,
      isInputAreaCollapsed: false,
      isMessagesCollapsed: true,
    });
    const conversation = makeConversation('legacy-compose-button-restore', 'Legacy transcript', {
      workspace_id: 'ws-1',
      active_task_id: null,
    });
    const clientHeightSpy = vi
      .spyOn(window.HTMLElement.prototype, 'clientHeight', 'get')
      .mockImplementation(function (this: HTMLElement) {
        return this.id === 'chat-main' ? 800 : 0;
      });
    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-1"
        workspaceChatState={{ ...makeWorkspaceChatState(conversation), active_task: null }}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
      />,
    );

    const restore = await screen.findByRole('button', { name: 'Restore composer' });
    expect(document.getElementById('chat-workbench-main')).toBeNull();
    fireEvent.click(restore);

    await waitFor(() => {
      expect(screen.getByText('Legacy transcript')).toBeDefined();
      expect(screen.getByRole('button', { name: 'Expand composer' })).toBeDefined();
      expect(
        screen.getByRole('separator', { name: 'Resize chat messages and composer' }),
      ).toBeDefined();
    });
    expect(document.getElementById('chat-workbench-composer')?.style.height).toBe('160px');
    clientHeightSpy.mockRestore();
  });

  it('restores the messages region from the keyboard when the composer is maximized', async () => {
    setChatLayoutCookie(currentUser.id, {
      showSidebar: true,
      sidebarWidth: 280,
      inputAreaHeight: 160,
      isInputAreaCollapsed: false,
      isMessagesCollapsed: true,
    });

    const conversation = makeConversation('layout-restore-1', 'Assistant reply', {
      workspace_id: 'ws-1',
      active_task_id: null,
    });

    renderChatPanel(
      <ChatPanel
        currentUser={currentUser}
        workspaceId="ws-1"
        workspaceChatState={{ ...makeWorkspaceChatState(conversation), active_task: null }}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
      />,
    );

    const separator = await screen.findByRole('separator', { name: 'Restore chat messages' });
    expect(document.getElementById('chat-workbench-main')).toBeNull();

    fireEvent.keyDown(separator, { key: 'Enter' });

    await waitFor(() => {
      expect(
        screen.getByRole('separator', { name: 'Resize chat messages and composer' }),
      ).toBeDefined();
      expect(document.getElementById('chat-workbench-main')).toBeTruthy();
    });
  });

  it('exposes a stable mobile sidebar restore control and reopens the overlay sidebar', async () => {
    const matchMediaSpy = vi.fn().mockImplementation(() => ({
      matches: true,
      media: '(max-width: 768px)',
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn(),
    }));
    window.matchMedia = matchMediaSpy;

    const conversation = makeConversation('mobile-sidebar-1', 'Assistant reply', {
      workspace_id: 'ws-1',
      active_task_id: null,
    });

    renderChatPanel(
      <ChatPanel
        currentUser={{ ...currentUser, role: 'admin' }}
        workspaceId="ws-1"
        workspaceChatState={{ ...makeWorkspaceChatState(conversation), active_task: null }}
        workspaceAvailableTools={[]}
        workspaceSelectedToolIds={[]}
      />,
    );

    const toggle = await screen.findByRole('button', { name: 'Open chat sidebar' });
    expect(toggle.id).toBe('chat-mobile-sidebar-toggle');
    expect(document.getElementById('chat-workbench-sidebar')).toBeNull();

    fireEvent.click(toggle);

    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Close chat sidebar' })).toBeDefined();
      expect(document.getElementById('chat-workbench-sidebar')).toBeTruthy();
      expect(
        document.getElementById('chat-mobile-sidebar-toggle')?.closest('.chat-sidebar'),
      ).toBeNull();
    });
  });
});

describe('ToolCallDisplay create_html_component rendering', () => {
  afterEach(() => {
    cleanup();
  });

  const validEnvelope = JSON.stringify({
    __html_component__: true,
    title: 'Shipments by origin',
    html: '<!doctype html><html><head></head><body><div id="map"></div></body></html>',
    data: {
      columns: ['lat', 'lng', 'shipments'],
      rows: [{ lat: 31.9, lng: -99.9, shipments: 412 }],
      row_count: 1,
    },
    description: 'Shipments by origin state, last 30 days',
    height: 480,
    data_connection: null,
  });

  it('renders a valid envelope inline through HtmlComponentDisplay with export controls', () => {
    const toolCall: ActiveToolCall = {
      tool: 'create_html_component',
      status: 'complete',
      input: { title: 'Shipments by origin' },
      output: validEnvelope,
    };

    const { container } = render(<ToolCallDisplay toolCall={toolCall} defaultExpanded />);

    const wrapper = container.querySelector('.tool-call.tool-call-html-component');
    expect(wrapper).not.toBeNull();
    expect(wrapper?.classList.contains('tool-call-complete')).toBe(true);
    const stub = screen.getByTestId('html-component-stub');
    expect(stub.textContent).toContain('Shipments by origin');
    expect(stub.textContent).toContain('Shipments by origin state, last 30 days');
    expect(stub.querySelector('.chart-description')).toBeNull();
    // Tabular `data` exposes the export menu inside the injected anchor.
    expect(stub.querySelector('.viz-version-anchor')).not.toBeNull();
    expect(container.querySelector('.tool-call-failed')).toBeNull();
    expect(container.querySelector('.tool-call-retry-btn')).toBeNull();
  });

  it('hides the export menu when component data is not tabular', () => {
    const toolCall: ActiveToolCall = {
      tool: 'create_html_component',
      status: 'complete',
      output: JSON.stringify({
        __html_component__: true,
        title: 'Gauge',
        html: '<html><body>gauge</body></html>',
        data: { threshold: 42 },
      }),
    };

    const { container } = render(<ToolCallDisplay toolCall={toolCall} defaultExpanded />);

    expect(container.querySelector('.tool-call-html-component')).not.toBeNull();
    expect(
      screen.getByTestId('html-component-stub').querySelector('.viz-version-anchor'),
    ).toBeNull();
  });

  it('marks malformed output as failed without offering the visualization retry button', () => {
    const toolCall: ActiveToolCall = {
      tool: 'create_html_component',
      status: 'complete',
      input: { title: 'Broken' },
      output: JSON.stringify({ __html_component__: true, title: 'Broken', html: 42 }),
    };

    const { container } = render(
      <ToolCallDisplay toolCall={toolCall} conversationId="conv-1" allowRerun defaultExpanded />,
    );

    expect(container.querySelector('.tool-call-html-component')).toBeNull();
    expect(screen.queryByTestId('html-component-stub')).toBeNull();
    expect(container.querySelector('.tool-call.tool-call-failed')).not.toBeNull();
    expect(container.querySelector('.tool-call-error-icon')).not.toBeNull();
    expect(container.querySelector('.tool-call-retry-btn')).toBeNull();
  });

  it('still offers the retry button for malformed chart output', () => {
    const toolCall: ActiveToolCall = {
      tool: 'create_chart',
      status: 'complete',
      output: JSON.stringify({ __chart__: true }),
    };

    const { container } = render(
      <ToolCallDisplay toolCall={toolCall} conversationId="conv-1" allowRerun defaultExpanded />,
    );

    expect(container.querySelector('.tool-call.tool-call-failed')).not.toBeNull();
    expect(container.querySelector('.tool-call-retry-btn')).not.toBeNull();
  });
});
