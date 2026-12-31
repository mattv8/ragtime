import { useCallback, useLayoutEffect, useRef, type MutableRefObject, type RefObject } from 'react';
import type { ConversationWindowEntry } from '@/types';

interface Anchor {
  key: string;
  index: number;
  offset: number;
}

interface Options {
  storageKey: string | null;
  rootRef: RefObject<HTMLElement>;
  followBottom: MutableRefObject<boolean>;
  entries: ConversationWindowEntry[];
  ready: boolean;
  history: 'waiting' | 'available' | 'complete';
  loadOlder: () => Promise<void>;
}

export function desktopScrollKey(owner: string, chat: string) {
  return `desktop-chat-scroll:${encodeURIComponent(owner)}:${encodeURIComponent(chat)}`;
}

export function clearDesktopScroll(key: string) {
  try {
    localStorage.removeItem(key);
  } catch {
    // Reading position is optional when storage is unavailable.
  }
}

function readAnchor(key: string): Anchor | null {
  try {
    const saved = JSON.parse(localStorage.getItem(key) ?? 'null');
    return typeof saved?.key === 'string' &&
      Number.isSafeInteger(saved.index) &&
      saved.index >= 0 &&
      Number.isFinite(saved.offset)
      ? saved
      : null;
  } catch {
    return null;
  }
}

function visible(root: HTMLElement) {
  return root.clientHeight > 0 && !root.closest('[hidden]');
}

export function useDesktopChatScroll({
  storageKey,
  rootRef,
  followBottom,
  entries,
  ready,
  history,
  loadOlder,
}: Options) {
  const anchor = useRef<Anchor | null>(null);
  const restoring = useRef(false);
  const lastTop = useRef<number | null>(null);

  useLayoutEffect(() => {
    anchor.current = storageKey ? readAnchor(storageKey) : null;
    restoring.current = !!anchor.current;
    lastTop.current = null;
    if (storageKey) followBottom.current = !anchor.current;
  }, [storageKey, followBottom]);

  useLayoutEffect(() => {
    const root = rootRef.current;
    if (!storageKey) return;
    if (!root || !ready) {
      restoring.current = !!anchor.current;
      return;
    }
    const rows = Array.from(root.querySelectorAll<HTMLElement>('[data-chat-message-key]'));
    const restore = () => {
      if (rootRef.current !== root) return;
      if (!visible(root)) {
        restoring.current = !!anchor.current;
        return;
      }
      const saved = anchor.current;
      if (!saved) {
        if (followBottom.current && root.scrollHeight - root.clientHeight > root.scrollTop) {
          root.scrollTop = root.scrollHeight;
        }
        return;
      }
      if (!restoring.current && (followBottom.current || root.scrollTop !== lastTop.current))
        return;
      const target = rows.find((row) => row.dataset.chatMessageKey === saved.key);
      if (!target) {
        if (!restoring.current || history === 'waiting') return;
        if (history === 'available' && entries.length && saved.index < entries[0].index) {
          void loadOlder();
          return;
        }
        // The saved message no longer exists in this branch.
        clearDesktopScroll(storageKey);
        anchor.current = null;
        restoring.current = false;
        followBottom.current = true;
        root.scrollTop = root.scrollHeight;
        return;
      }
      root.scrollTop +=
        target.getBoundingClientRect().top - root.getBoundingClientRect().top - saved.offset;
      lastTop.current = root.scrollTop;
      followBottom.current = false;
      restoring.current = false;
    };
    restore();
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(restore);
    observer.observe(root);
    rows.forEach((row) => observer.observe(row));
    return () => observer.disconnect();
  }, [storageKey, ready, rootRef, followBottom, entries, history, loadOlder]);

  return useCallback(
    (root: HTMLElement, atBottom: boolean) => {
      if (!storageKey || !ready || !visible(root)) return;
      if (root.scrollTop === lastTop.current && !atBottom) return;
      restoring.current = false;
      lastTop.current = root.scrollTop;
      if (atBottom) {
        anchor.current = null;
        clearDesktopScroll(storageKey);
        return;
      }
      const viewport = root.getBoundingClientRect();
      const row = Array.from(root.querySelectorAll<HTMLElement>('[data-chat-message-key]')).find(
        (item) => {
          const rect = item.getBoundingClientRect();
          return rect.bottom > viewport.top && rect.top < viewport.bottom;
        },
      );
      if (!row?.dataset.chatMessageKey) return;
      anchor.current = {
        key: row.dataset.chatMessageKey,
        index: Number(row.dataset.chatMessageIndex),
        offset: row.getBoundingClientRect().top - viewport.top,
      };
      try {
        localStorage.setItem(storageKey, JSON.stringify(anchor.current));
      } catch {
        // Keep the in-memory anchor even if the webview storage is full.
      }
    },
    [storageKey, ready],
  );
}
