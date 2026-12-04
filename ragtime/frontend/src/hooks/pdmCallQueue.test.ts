import { describe, expect, it } from 'vitest';
import { enqueuePdmCall } from './pdmCallQueue';

describe('enqueuePdmCall', () => {
  it('prioritizes waiting calls and removes aborted waiters', async () => {
    const order: string[] = [];
    const first = new AbortController();
    const cancelled = new AbortController();
    const other = new AbortController();
    let finish!: () => void;
    const running = enqueuePdmCall('queue-test', {
      priority: false,
      signal: first.signal,
      run: () =>
        new Promise<void>((resolve) => {
          order.push('first');
          finish = resolve;
        }),
    });
    const background = enqueuePdmCall('queue-test', {
      priority: false,
      signal: other.signal,
      run: async () => {
        order.push('background');
      },
    });
    const aborted = enqueuePdmCall('queue-test', {
      priority: true,
      signal: cancelled.signal,
      run: async () => {
        order.push('cancelled');
      },
    });
    const priority = enqueuePdmCall('queue-test', {
      priority: true,
      signal: other.signal,
      run: async () => {
        order.push('priority');
      },
    });
    const rejection = expect(aborted).rejects.toMatchObject({ name: 'AbortError' });
    cancelled.abort();
    finish();
    await Promise.all([running, background, priority, rejection]);
    expect(order).toEqual(['first', 'priority', 'background']);
  });
});
