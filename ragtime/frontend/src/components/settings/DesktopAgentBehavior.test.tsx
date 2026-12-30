import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { apiFetch } from '@/api/client';
import { DesktopAgentBehavior } from './DesktopAgentBehavior';

vi.mock('@/api/client', () => ({ apiFetch: vi.fn() }));
afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

it('loads settings and saves changed values through the private route', async () => {
  const data = {
    max_iterations: 30,
    max_tool_output_chars: 5000,
    scratchpad_window_size: 6,
    tool_skills_enabled: false,
  };
  vi.mocked(apiFetch).mockResolvedValue({ ok: true, json: async () => data } as Response);
  render(<DesktopAgentBehavior />);
  const input = await screen.findByLabelText('Max Tool Iterations');
  expect((screen.getByLabelText('Context Window (steps)') as HTMLInputElement).disabled).toBe(true);
  expect(screen.queryByLabelText('Load tools on demand')).toBeNull();
  fireEvent.change(input, { target: { value: '42' } });
  fireEvent.click(screen.getByRole('button', { name: 'Save agent behavior' }));
  await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(2));
  const [path, options] = vi.mocked(apiFetch).mock.calls[1];
  expect(path).toBe('/desktop/agent-settings');
  expect(JSON.parse(String(options?.body))).toEqual({ ...data, max_iterations: 42 });
});
