import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { apiFetch } from '@/api/client';
import { DesktopAiModels } from './DesktopAiModels';
import { createPreferenceSaveQueue } from './desktopModelPreferences';

vi.mock('@/api/client', () => ({ apiFetch: vi.fn() }));
vi.mock('@/contexts/AvailableModelsContext', () => ({
  useAvailableModels: () => ({ refresh: vi.fn() }),
}));
vi.mock('./DesktopProviderSignIn', () => ({
  DesktopProviderSignIn: ({ provider }: { provider: string }) => (
    <div id={`desktop-provider-sign-in-${provider}`}>
      <button>Sign in</button>
    </div>
  ),
}));

beforeEach(() => vi.resetAllMocks());
afterEach(cleanup);

it('retains refreshed allowlist across settings remount with a queued default', async () => {
  const refreshed = {
    ...catalog,
    models: [...catalog.models, { id: 'c', name: 'Gamma', provider: 'openai' }],
    allowed_models: [...catalog.allowed_models, 'openai::c'],
  };
  const queue = createPreferenceSaveQueue();
  let finish!: (value: Response) => void;
  vi.mocked(apiFetch).mockImplementation(async (url, options) => {
    if (String(url).endsWith('/refresh'))
      return new Promise<Response>((resolve) => {
        finish = resolve;
      });
    if (options?.method === 'PATCH')
      return response({ ...refreshed, default_model: 'anthropic::b' });
    return response(catalog);
  });
  const view = render(<DesktopAiModels onConnected={vi.fn()} preferencesQueue={queue} />);
  await screen.findAllByText('API key saved');
  fireEvent.click(within(record('openai')).getByRole('button', { name: 'Refresh models' }));
  view.unmount();
  render(<DesktopAiModels onConnected={vi.fn()} preferencesQueue={queue} />);
  await screen.findAllByText('API key saved');
  fireEvent.click(screen.getByRole('button', { name: /Default chat model/ }));
  fireEvent.change(screen.getByLabelText('Filter models'), { target: { value: 'Beta' } });
  fireEvent.click(screen.getByRole('button', { name: /Anthropic Beta/i }));
  await act(async () => finish(response({ catalog: refreshed })));
  await waitFor(() =>
    expect(vi.mocked(apiFetch).mock.calls.some(([, options]) => options?.method === 'PATCH')).toBe(
      true,
    ),
  );
  const patch = vi.mocked(apiFetch).mock.calls.find(([, options]) => options?.method === 'PATCH')!;
  expect(JSON.parse(String(patch[1]?.body))).toEqual({ default_model: 'anthropic::b' });
  expect(await screen.findByText('3 of 3 shown in chat')).toBeTruthy();
});

it('times out refresh, releases the queue, and reconciles', async () => {
  const queue = createPreferenceSaveQueue();
  vi.mocked(apiFetch).mockImplementation(async (url) =>
    String(url).endsWith('/refresh') ? new Promise<Response>(() => {}) : response(catalog),
  );
  render(<DesktopAiModels onConnected={vi.fn()} preferencesQueue={queue} />);
  await screen.findAllByText('API key saved');
  vi.useFakeTimers();
  try {
    fireEvent.click(within(record('openai')).getByRole('button', { name: 'Refresh models' }));
    await act(async () => {
      await vi.advanceTimersByTimeAsync(20_000);
    });
    expect(queue.mutating).toBe(false);
    expect(screen.getByText('Refreshing models timed out. Reloading saved models.')).toBeTruthy();
    expect(
      vi.mocked(apiFetch).mock.calls.filter(([url]) => url === '/desktop/provider/catalog'),
    ).toHaveLength(2);
  } finally {
    vi.useRealTimers();
  }
});

it('keeps chat filter configuration disabled across a remount during refresh', async () => {
  const queue = createPreferenceSaveQueue();
  let finish!: (value: Response) => void;
  vi.mocked(apiFetch).mockImplementation(async (url) =>
    String(url).endsWith('/refresh')
      ? new Promise<Response>((resolve) => {
          finish = resolve;
        })
      : response(catalog),
  );
  const first = render(<DesktopAiModels onConnected={vi.fn()} preferencesQueue={queue} />);
  await screen.findAllByText('API key saved');
  fireEvent.click(within(record('openai')).getByRole('button', { name: 'Refresh models' }));
  first.unmount();
  render(<DesktopAiModels onConnected={vi.fn()} preferencesQueue={queue} />);
  await screen.findByRole('button', { name: 'Configure chat models' });
  const configure = () =>
    document.querySelector<HTMLButtonElement>('#desktop-chat-models-configure')!;
  expect(configure().disabled).toBe(true);
  await act(async () => finish(response({ catalog })));
  await waitFor(() => expect(configure().disabled).toBe(false));
});

it('discards a default change queued behind a timed out refresh', async () => {
  const queue = createPreferenceSaveQueue();
  vi.mocked(apiFetch).mockImplementation(async (url) =>
    String(url).endsWith('/refresh') ? new Promise<Response>(() => {}) : response(catalog),
  );
  render(<DesktopAiModels onConnected={vi.fn()} preferencesQueue={queue} />);
  await screen.findAllByText('API key saved');
  vi.useFakeTimers();
  try {
    fireEvent.click(within(record('openai')).getByRole('button', { name: 'Refresh models' }));
    fireEvent.click(screen.getByRole('button', { name: /Default chat model/ }));
    fireEvent.change(screen.getByLabelText('Filter models'), { target: { value: 'Beta' } });
    fireEvent.click(screen.getByRole('button', { name: /Anthropic Beta/i }));
    expect(queue.queued).not.toBeNull();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(20_000);
    });
    expect(
      vi.mocked(apiFetch).mock.calls.filter(([, options]) => options?.method === 'PATCH'),
    ).toHaveLength(0);
    expect(queue.mutating).toBe(false);
    expect(queue.queued).toBeNull();
    expect(screen.getByText('Refreshing models timed out. Reloading saved models.')).toBeTruthy();
    expect(screen.getByText('Models are reloading. Try again.')).toBeTruthy();
    expect(
      vi.mocked(apiFetch).mock.calls.filter(([url]) => url === '/desktop/provider/catalog'),
    ).toHaveLength(2);
  } finally {
    vi.useRealTimers();
  }
});

it('preserves late refresh additions when reload returns old catalog before default PATCH', async () => {
  const initial = {
    models: [
      { id: 'a', name: 'Alpha', provider: 'openai' },
      { id: 'b', name: 'Beta', provider: 'anthropic' },
      { id: 'c', name: 'Gamma', provider: 'openai' },
    ],
    default_model: 'openai::c',
    allowed_models: ['openai::c', 'openai::a'],
    provider_states: [
      { provider: 'openai', configured: true, has_key: true },
      { provider: 'anthropic', configured: true, has_key: true },
    ],
  };
  const lateServerCatalog = {
    ...initial,
    models: [...initial.models, { id: 'new', name: 'New', provider: 'openai' }],
    allowed_models: ['openai::c', 'openai::a', 'openai::new'],
  };
  let catalogReads = 0;
  let finishReload!: (value: Response) => void;
  vi.mocked(apiFetch).mockImplementation(async (url, options) => {
    if (String(url).endsWith('/refresh')) return new Promise<Response>(() => {});
    if (options?.method === 'PATCH') {
      const body = JSON.parse(String(options.body));
      expect(body).toEqual({ default_model: 'openai::a' });
      return response({ ...lateServerCatalog, default_model: body.default_model });
    }
    if (url === '/desktop/provider/catalog' && ++catalogReads === 2)
      return new Promise<Response>((resolve) => {
        finishReload = resolve;
      });
    return response(initial);
  });
  render(<DesktopAiModels onConnected={vi.fn()} />);
  await screen.findAllByText('API key saved');
  const configure = () =>
    document.querySelector<HTMLButtonElement>('#desktop-chat-models-configure')!;
  const patches = () =>
    vi.mocked(apiFetch).mock.calls.filter(([, options]) => options?.method === 'PATCH');
  vi.useFakeTimers();
  try {
    fireEvent.click(within(record('openai')).getByRole('button', { name: 'Refresh models' }));
    await act(async () => {
      await vi.advanceTimersByTimeAsync(20_000);
    });
    expect(screen.getByText('Refreshing models timed out. Reloading saved models.')).toBeTruthy();
    expect(configure().disabled).toBe(true);
    fireEvent.click(screen.getByRole('button', { name: /Default chat model/ }));
    fireEvent.change(screen.getByLabelText('Filter models'), { target: { value: 'Alpha' } });
    fireEvent.click(screen.getByRole('button', { name: /Alpha/i }));
    expect(patches()).toHaveLength(0);
    expect(configure().disabled).toBe(true);
    // Order under test: old GET -> late Refresh commit -> queued default PATCH.
    await act(async () => {
      finishReload(response(initial));
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(patches()).toHaveLength(1);
    expect(JSON.parse(String(patches()[0][1]?.body))).toEqual({ default_model: 'openai::a' });
    expect(configure().disabled).toBe(false);
    expect(document.querySelector('#desktop-available-models-summary')?.textContent).toBe(
      '3 of 4 shown in chat',
    );
  } finally {
    vi.useRealTimers();
  }
});

it('sends known_models when saving filter after reload returns old catalog before late refresh', async () => {
  const initial = {
    models: [
      { id: 'a', name: 'Alpha', provider: 'openai' },
      { id: 'b', name: 'Beta', provider: 'anthropic' },
    ],
    default_model: 'openai::a',
    allowed_models: ['openai::a', 'anthropic::b'],
    provider_states: [
      { provider: 'openai', configured: true, has_key: true },
      { provider: 'anthropic', configured: true, has_key: true },
    ],
  };
  let lateRefreshCommitted = false;
  let catalogReads = 0;
  let finishReload!: (value: Response) => void;
  vi.mocked(apiFetch).mockImplementation(async (url, options) => {
    if (String(url).endsWith('/refresh')) return new Promise<Response>(() => {});
    if (options?.method === 'PATCH') {
      const body = JSON.parse(String(options.body));
      const allowed = lateRefreshCommitted
        ? [...body.allowed_models, 'openai::new']
        : body.allowed_models;
      return response({
        ...initial,
        models: lateRefreshCommitted
          ? [...initial.models, { id: 'new', name: 'New', provider: 'openai' }]
          : initial.models,
        default_model: body.default_model,
        allowed_models: allowed,
      });
    }
    if (url === '/desktop/provider/catalog' && ++catalogReads === 2)
      return new Promise<Response>((resolve) => {
        finishReload = resolve;
      });
    return response(initial);
  });
  render(<DesktopAiModels onConnected={vi.fn()} />);
  await screen.findAllByText('API key saved');
  const patches = () =>
    vi.mocked(apiFetch).mock.calls.filter(([, options]) => options?.method === 'PATCH');
  vi.useFakeTimers();
  try {
    fireEvent.click(within(record('openai')).getByRole('button', { name: 'Refresh models' }));
    await act(async () => {
      await vi.advanceTimersByTimeAsync(20_000);
    });
    await act(async () => {
      finishReload(response(initial));
      await vi.advanceTimersByTimeAsync(0);
    });
    fireEvent.click(screen.getByRole('button', { name: 'Configure chat models' }));
    fireEvent.click(
      document.querySelector<HTMLInputElement>(
        '[data-model-id="anthropic::b"] input[type="checkbox"]',
      )!,
    );
    lateRefreshCommitted = true;
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Save Filter' }));
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(patches()).toHaveLength(1);
    expect(JSON.parse(String(patches()[0][1]?.body))).toEqual({
      default_model: 'openai::a',
      allowed_models: ['openai::a'],
      known_models: ['openai::a', 'anthropic::b'],
    });
    expect(document.querySelector('#desktop-available-models-summary')?.textContent).toBe(
      '2 of 3 shown in chat',
    );
  } finally {
    vi.useRealTimers();
  }
});

it('shows a saved provider and its failure status', async () => {
  vi.mocked(apiFetch).mockResolvedValue(
    new Response(
      JSON.stringify({
        models: [],
        allowed_models: [],
        provider_states: [{ provider: 'openai', configured: true, has_key: true }],
      }),
    ),
  );
  render(
    <DesktopAiModels
      onConnected={vi.fn()}
      providerFailure={{ provider: 'openai', kind: 'credentials' }}
    />,
  );
  expect(await screen.findByText('Key rejected')).toBeTruthy();
});

it('confirms disconnection inline and restores focus on cancellation', async () => {
  const data = {
    models: [{ id: 'a', name: 'Alpha', provider: 'openai' }],
    default_model: 'openai::a',
    allowed_models: ['openai::a'],
    provider_states: [{ provider: 'openai', configured: true, has_key: true }],
  };
  vi.mocked(apiFetch).mockResolvedValue(new Response(JSON.stringify(data)));
  render(<DesktopAiModels onConnected={vi.fn()} />);
  const record = (await screen.findByText('API key saved')).closest('article')!;
  const opener = within(record).getByRole('button', { name: 'Disconnect' });
  expect(opener.hasAttribute('aria-describedby')).toBe(false);
  fireEvent.click(opener);
  const cancel = within(record).getByRole('button', { name: 'Cancel' });
  expect(document.activeElement).toBe(cancel);
  const prompt = within(record)
    .getByText(/You will need to connect another model/)
    .closest('p')!;
  const confirm = within(record).getByRole('button', { name: 'Disconnect OpenAI' });
  expect(prompt.id).not.toBe('');
  expect(confirm.getAttribute('aria-describedby')).toBe(prompt.id);
  fireEvent.click(cancel);
  await waitFor(() =>
    expect(document.activeElement).toBe(within(record).getByRole('button', { name: 'Disconnect' })),
  );
  expect(vi.mocked(apiFetch).mock.calls.some(([, options]) => options?.method === 'DELETE')).toBe(
    false,
  );
});

it('keeps the setup pointer and hides an empty catalog during onboarding', async () => {
  vi.mocked(apiFetch).mockResolvedValue(
    new Response(JSON.stringify({ models: [], allowed_models: [], provider_states: [] })),
  );
  const onContinueSetup = vi.fn();
  const { container } = render(
    <DesktopAiModels onboardingActive onContinueSetup={onContinueSetup} onConnected={vi.fn()} />,
  );
  fireEvent.click(screen.getByRole('button', { name: 'Continue setup' }));
  expect(onContinueSetup).toHaveBeenCalledOnce();
  await waitFor(() => expect(screen.queryByText(/Loading providers/)).toBeNull());
  expect(container.querySelector('#desktop-chat-models')).toBeNull();
});

it('retries a failed catalog load', async () => {
  vi.mocked(apiFetch)
    .mockResolvedValueOnce(new Response('', { status: 500 }))
    .mockResolvedValueOnce(
      new Response(JSON.stringify({ models: [], allowed_models: [], provider_states: [] })),
    );
  render(<DesktopAiModels onConnected={vi.fn()} />);
  const retry = await screen.findByRole('button', { name: 'Try again' });
  expect(screen.queryByText('No providers yet.')).toBeNull();
  expect(screen.queryByRole('button', { name: 'Add provider' })).toBeNull();
  fireEvent.click(retry);
  expect(await screen.findByRole('button', { name: 'Add provider' })).toBeTruthy();
});

const catalog = {
  models: [
    { id: 'a', name: 'Alpha', provider: 'openai' },
    { id: 'b', name: 'Beta', provider: 'anthropic' },
  ],
  default_model: 'openai::a',
  allowed_models: ['openai::a', 'anthropic::b'],
  provider_states: [
    { provider: 'openai', configured: true, has_key: true },
    { provider: 'anthropic', configured: true, has_key: true },
    { provider: 'github_copilot', configured: true },
    { provider: 'ollama', configured: true, base_url: 'http://localhost:11434' },
    {
      provider: 'openai_compatible',
      configured: true,
      base_url: 'https://example.com',
      has_key: true,
    },
  ],
};

function response(data: unknown, status = 200) {
  return new Response(JSON.stringify(data), { status });
}

function record(provider: string) {
  return document.querySelector<HTMLElement>(`[data-desktop-provider="${provider}"]`)!;
}

it('shows chat models before providers and counts scoped raw model IDs', async () => {
  vi.mocked(apiFetch).mockResolvedValue(response(catalog));
  const { container } = render(<DesktopAiModels onConnected={vi.fn()} />);
  await screen.findAllByText('API key saved');
  const chat = container.querySelector('#desktop-chat-models')!;
  const providers = container.querySelector('#desktop-providers')!;
  expect(chat.compareDocumentPosition(providers) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(record('openai').querySelector('[data-provider-model-count]')?.textContent).toBe(
    '1 model',
  );
  expect(record('openai').querySelector('[data-provider-chat-count]')?.textContent).toBe(
    '1 in chat',
  );
  expect(record('anthropic').querySelector('#desktop-provider-add-model-anthropic')).toBeNull();
  fireEvent.click(within(record('openai')).getByRole('button', { name: 'Disconnect' }));
  expect(within(record('openai')).getByText(/Beta will become the default/)).toBeTruthy();
});

it('refreshes models and exposes missing context actions', async () => {
  let resolveRefresh!: (value: Response) => void;
  vi.mocked(apiFetch).mockImplementation(async (url) =>
    String(url).endsWith('/refresh')
      ? new Promise<Response>((resolve) => {
          resolveRefresh = resolve;
        })
      : response(catalog),
  );
  render(<DesktopAiModels onConnected={vi.fn()} />);
  await screen.findAllByText('API key saved');
  fireEvent.click(within(record('anthropic')).getByRole('button', { name: 'Refresh models' }));
  expect(within(record('anthropic')).getByRole('button', { name: 'Refreshing…' })).toHaveProperty(
    'disabled',
    true,
  );
  await act(async () =>
    resolveRefresh(
      response({ catalog, added_count: 2, removed_count: 1, missing_context_count: 1 }),
    ),
  );
  expect(
    await screen.findByText('2 models added. 1 no longer available. 1 needs a context size.'),
  ).toBeTruthy();
  expect(
    within(record('anthropic')).getByRole('button', { name: 'Set context size' }),
  ).toBeTruthy();
});

it.each(['refresh-first', 'save-first'])(
  'serializes refresh and default change (%s)',
  async (order) => {
    const refreshed = {
      ...catalog,
      models: [...catalog.models, { id: 'c', name: 'Gamma', provider: 'openai' }],
      allowed_models: [...catalog.allowed_models, 'openai::c'],
    };
    let finishRefresh!: (value: Response) => void;
    let finishSave!: (value: Response) => void;
    vi.mocked(apiFetch).mockImplementation(async (url, options) => {
      if (String(url).endsWith('/refresh'))
        return new Promise<Response>((resolve) => {
          finishRefresh = resolve;
        });
      if (options?.method === 'PATCH')
        return new Promise<Response>((resolve) => {
          finishSave = resolve;
        });
      return response(catalog);
    });
    render(<DesktopAiModels onConnected={vi.fn()} />);
    await screen.findAllByText('API key saved');
    const refresh = () =>
      fireEvent.click(within(record('openai')).getByRole('button', { name: 'Refresh models' }));
    const choose = () => {
      fireEvent.click(screen.getByRole('button', { name: /Default chat model/ }));
      fireEvent.change(screen.getByLabelText('Filter models'), { target: { value: 'Beta' } });
      fireEvent.click(screen.getByRole('button', { name: /Anthropic Beta/i }));
    };
    if (order === 'refresh-first') {
      refresh();
      choose();
      expect(
        vi.mocked(apiFetch).mock.calls.filter(([, options]) => options?.method === 'PATCH'),
      ).toHaveLength(0);
      await act(async () => finishRefresh(response({ catalog: refreshed })));
      await waitFor(() => expect(finishSave).toBeDefined());
      const patch = vi
        .mocked(apiFetch)
        .mock.calls.find(([, options]) => options?.method === 'PATCH')!;
      expect(JSON.parse(String(patch[1]?.body))).toEqual({ default_model: 'anthropic::b' });
      await act(async () => finishSave(response({ ...refreshed, default_model: 'anthropic::b' })));
    } else {
      choose();
      refresh();
      expect(finishRefresh).toBeUndefined();
      await act(async () => finishSave(response({ ...catalog, default_model: 'anthropic::b' })));
      await waitFor(() => expect(finishRefresh).toBeDefined());
      await act(async () =>
        finishRefresh(response({ catalog: { ...refreshed, default_model: 'anthropic::b' } })),
      );
    }
    expect(screen.getByText('3 of 3 shown in chat')).toBeTruthy();
  },
);

it('notifies both listeners when refresh finishes after unmount', async () => {
  let finish!: (value: Response) => void;
  vi.mocked(apiFetch).mockImplementation(async (url) =>
    String(url).endsWith('/refresh')
      ? new Promise<Response>((resolve) => {
          finish = resolve;
        })
      : response(catalog),
  );
  const onSelectionChanged = vi.fn();
  const onCatalogMutated = vi.fn();
  const view = render(
    <DesktopAiModels
      onConnected={vi.fn()}
      onSelectionChanged={onSelectionChanged}
      onCatalogMutated={onCatalogMutated}
    />,
  );
  await screen.findAllByText('API key saved');
  fireEvent.click(within(record('openai')).getByRole('button', { name: 'Refresh models' }));
  view.unmount();
  await act(async () => finish(response({ catalog })));
  expect(onSelectionChanged).toHaveBeenCalledOnce();
  expect(onCatalogMutated).toHaveBeenCalledOnce();
});

it('restores refresh button focus after it is disabled', async () => {
  let finish!: (value: Response) => void;
  vi.mocked(apiFetch).mockImplementation(async (url) =>
    String(url).endsWith('/refresh')
      ? new Promise<Response>((resolve) => {
          finish = resolve;
        })
      : response(catalog),
  );
  render(<DesktopAiModels onConnected={vi.fn()} />);
  await screen.findAllByText('API key saved');
  const button = within(record('openai')).getByRole('button', { name: 'Refresh models' });
  button.focus();
  fireEvent.click(button);
  (document.activeElement as HTMLElement).blur();
  await act(async () => finish(response({ catalog })));
  await waitFor(() => expect(document.activeElement?.id).toBe('desktop-provider-refresh-openai'));
});

it('reports refresh failures safely and up-to-date results', async () => {
  vi.mocked(apiFetch).mockImplementation(async (url) =>
    String(url).endsWith('/refresh')
      ? response({ detail: { message: 'secret' } }, 500)
      : response(catalog),
  );
  render(<DesktopAiModels onConnected={vi.fn()} />);
  await screen.findAllByText('API key saved');
  fireEvent.click(within(record('openai')).getByRole('button', { name: 'Refresh models' }));
  expect((await screen.findByRole('alert')).textContent).toContain('Models could not be refreshed');
  expect(screen.queryByText('secret')).toBeNull();
  vi.mocked(apiFetch).mockImplementation(async (url) =>
    String(url).endsWith('/refresh') ? response({ catalog }) : response(catalog),
  );
  fireEvent.click(within(record('openai')).getByRole('button', { name: 'Refresh models' }));
  expect(await screen.findByText('Models are up to date.')).toBeTruthy();
});

it('reloads the catalog when its revision changes', async () => {
  vi.mocked(apiFetch).mockImplementation(async () => response(catalog));
  const onConnected = vi.fn();
  const view = render(<DesktopAiModels onConnected={onConnected} catalogRevision={0} />);
  await screen.findByRole('button', { name: /Default chat model/ });
  view.rerender(<DesktopAiModels onConnected={onConnected} catalogRevision={1} />);
  await waitFor(() =>
    expect(
      vi.mocked(apiFetch).mock.calls.filter(([url]) => url === '/desktop/provider/catalog'),
    ).toHaveLength(2),
  );
});

it.each([
  ['openai', 'credentials', 'Key rejected'],
  ['github_copilot', 'credentials', 'Sign-in rejected'],
  ['ollama', 'offline', 'Not reachable'],
  ['openai', 'quota', 'Out of credit'],
  ['openai', 'rate_limited', 'Rate limited'],
  ['openai', 'other', 'Provider error'],
] as const)(
  'shows truthful provider badges when %s has %s failure',
  async (provider, kind, badge) => {
    vi.mocked(apiFetch).mockResolvedValue(response(catalog));
    render(<DesktopAiModels onConnected={vi.fn()} providerFailure={{ provider, kind }} />);
    expect(await screen.findByText(badge)).toBeTruthy();
    expect(screen.queryByText('Connected')).toBeNull();
    if (provider !== 'github_copilot')
      expect(within(record('github_copilot')).getByText('Sign-in saved')).toBeTruthy();
    if (provider !== 'ollama')
      expect(within(record('ollama')).getByText('Address saved')).toBeTruthy();
    expect(within(record('anthropic')).getByText('API key saved')).toBeTruthy();
  },
);

it('promotes another allowed model and reloads after disconnect', async () => {
  vi.mocked(apiFetch).mockResolvedValue(response(catalog));
  const onSelectionChanged = vi.fn();
  render(<DesktopAiModels onConnected={vi.fn()} onSelectionChanged={onSelectionChanged} />);
  await screen.findByRole('button', { name: /Default chat model/ });
  fireEvent.click(within(record('openai')).getByRole('button', { name: 'Disconnect' }));
  expect(screen.getByText(/Beta will become the default/)).toBeTruthy();
  expect(document.querySelector('#desktop-providers-add')).toBeNull();
  fireEvent.click(within(record('openai')).getByRole('button', { name: 'Disconnect OpenAI' }));
  await waitFor(() => expect(onSelectionChanged).toHaveBeenCalledOnce());
  await waitFor(() => expect(document.activeElement?.id).toBe('desktop-providers-title'));
  expect(
    vi.mocked(apiFetch).mock.calls.filter(([url]) => url === '/desktop/provider/catalog'),
  ).toHaveLength(2);
  expect(apiFetch).toHaveBeenCalledWith('/desktop/provider/openai', { method: 'DELETE' });
});

it('uses allowed order for promotion and exposes provider action hooks', async () => {
  vi.mocked(apiFetch).mockResolvedValue(
    response({
      ...catalog,
      models: [...catalog.models, { id: 'c', name: 'Gamma', provider: 'ollama' }],
      allowed_models: ['openai::a', 'ollama::c', 'anthropic::b'],
    }),
  );
  const { container } = render(<DesktopAiModels onConnected={vi.fn()} />);
  await screen.findByRole('button', { name: /Default chat model/ });
  const provider = record('openai');
  expect(provider.getAttribute('aria-labelledby')).toBe('desktop-provider-name-openai');
  expect(provider.querySelector('[data-desktop-provider-actions="openai"]')).toBeTruthy();
  for (const button of container.querySelector('#desktop-providers')!.querySelectorAll('button')) {
    expect(button.classList.contains('btn') && button.classList.contains('btn-sm')).toBe(true);
  }
  fireEvent.click(within(provider).getByRole('button', { name: 'Disconnect' }));
  expect(provider.querySelector('[data-desktop-provider-confirm="openai"]')).toBeTruthy();
  expect(within(provider).getByText(/Gamma will become the default/)).toBeTruthy();
});

it('asks for a new default when remaining models are hidden', async () => {
  vi.mocked(apiFetch).mockResolvedValue(response({ ...catalog, allowed_models: ['openai::a'] }));
  render(<DesktopAiModels onConnected={vi.fn()} />);
  await screen.findByRole('button', { name: /Default chat model/ });
  fireEvent.click(within(record('openai')).getByRole('button', { name: 'Disconnect' }));
  expect(screen.getByText(/You will need to choose a new default/)).toBeTruthy();
});

it('returns focus to the editor opener on cancel', async () => {
  vi.mocked(apiFetch).mockResolvedValue(response(catalog));
  render(<DesktopAiModels onConnected={vi.fn()} />);
  await screen.findByRole('button', { name: /Default chat model/ });
  const opener = within(record('openai')).getByRole('button', { name: 'Edit connection' });
  fireEvent.click(opener);
  fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
  await waitFor(() => expect(document.activeElement).toBe(opener));
});

it('switches from model discovery to connection editing after a key error', async () => {
  vi.mocked(apiFetch).mockImplementation(async (url) =>
    url === '/desktop/provider/catalog'
      ? response(catalog)
      : response({ detail: { code: 'credentials' } }, 400),
  );
  render(<DesktopAiModels onConnected={vi.fn()} />);
  await screen.findByRole('button', { name: /Default chat model/ });
  fireEvent.click(within(record('openai')).getByRole('button', { name: 'Set context size' }));
  const editor = document.querySelector<HTMLElement>('#desktop-provider-editor')!;
  fireEvent.click(await within(editor).findByRole('button', { name: 'Edit connection' }));
  await waitFor(() => expect(document.activeElement?.id).toBe('desktop-settings-provider-key'));
});

it('acknowledges focus requests after handling them', async () => {
  vi.mocked(apiFetch).mockResolvedValue(response(catalog));
  const handled = vi.fn();
  render(
    <DesktopAiModels
      onConnected={vi.fn()}
      onFocusRequestHandled={handled}
      focusRequest={{ provider: 'openai', kind: 'credentials', request: 1 }}
    />,
  );
  await waitFor(() => expect(handled).toHaveBeenCalledOnce());
  await waitFor(() => expect(document.activeElement?.id).toBe('desktop-settings-provider-key'));
});

it('handles the same focus request again after it clears', async () => {
  vi.mocked(apiFetch).mockImplementation(async () => response(catalog));
  const handled = vi.fn();
  const props = { onConnected: vi.fn(), onFocusRequestHandled: handled };
  const focusRequest = { provider: 'openai', kind: 'credentials', request: 1 } as const;
  const view = render(<DesktopAiModels {...props} focusRequest={focusRequest} />);
  await waitFor(() => expect(handled).toHaveBeenCalledOnce());
  view.rerender(<DesktopAiModels {...props} />);
  fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
  view.rerender(<DesktopAiModels {...props} focusRequest={focusRequest} />);
  await waitFor(() => expect(handled).toHaveBeenCalledTimes(2));
  await waitFor(() => expect(document.activeElement?.id).toBe('desktop-settings-provider-key'));
});

it('preserves a partial disconnect warning across catalog reload', async () => {
  vi.mocked(apiFetch).mockImplementation(async (url) =>
    url === '/desktop/provider/openai'
      ? response(
          { detail: { code: 'disconnect_partial', message: 'Some credentials remain.' } },
          500,
        )
      : response(catalog),
  );
  const onSelectionChanged = vi.fn();
  render(<DesktopAiModels onConnected={vi.fn()} onSelectionChanged={onSelectionChanged} />);
  await screen.findByRole('button', { name: /Default chat model/ });
  fireEvent.click(within(record('openai')).getByRole('button', { name: 'Disconnect' }));
  fireEvent.click(within(record('openai')).getByRole('button', { name: 'Disconnect OpenAI' }));
  await waitFor(() => expect(onSelectionChanged).toHaveBeenCalledOnce());
  expect(
    within(document.querySelector<HTMLElement>('#desktop-providers')!).getByRole('alert')
      .textContent,
  ).toBe('Some credentials remain.');
  await waitFor(() =>
    expect(
      vi.mocked(apiFetch).mock.calls.filter(([url]) => url === '/desktop/provider/catalog'),
    ).toHaveLength(2),
  );
  await waitFor(() => expect(document.activeElement?.id).toBe('desktop-providers-title'));
});

it.each([200, 500])('notifies after unmount on disconnect status %s', async (status) => {
  let resolveDelete!: (response: Response) => void;
  vi.mocked(apiFetch).mockImplementation((url) =>
    url === '/desktop/provider/openai'
      ? new Promise((resolve) => {
          resolveDelete = resolve;
        })
      : Promise.resolve(response(catalog)),
  );
  const onSelectionChanged = vi.fn();
  const onCatalogMutated = vi.fn();
  const consoleError = vi.spyOn(console, 'error').mockImplementation(() => {});
  const view = render(
    <DesktopAiModels
      onConnected={vi.fn()}
      onSelectionChanged={onSelectionChanged}
      onCatalogMutated={onCatalogMutated}
    />,
  );
  await screen.findByRole('button', { name: /Default chat model/ });
  fireEvent.click(within(record('openai')).getByRole('button', { name: 'Disconnect' }));
  fireEvent.click(within(record('openai')).getByRole('button', { name: 'Disconnect OpenAI' }));
  view.unmount();
  await act(async () =>
    resolveDelete(response({ detail: { code: 'disconnect_partial' } }, status)),
  );
  expect(onSelectionChanged).toHaveBeenCalledOnce();
  expect(onCatalogMutated).toHaveBeenCalledOnce();
  expect(consoleError).not.toHaveBeenCalled();
  consoleError.mockRestore();
});

it.each([false, true])(
  'saves a non-default provider model (make default: %s)',
  async (makeDefault) => {
    vi.mocked(apiFetch).mockImplementation(async (url, options) => {
      if (url === '/desktop/provider/catalog') return response(catalog);
      if (url === '/desktop/provider/test')
        return response({
          models: [{ id: 'one', name: 'One', context_limit: 8192 }],
          needs_context_size: false,
        });
      if (url === '/desktop/provider' && options?.method === 'PUT')
        return response({ configured: true, provider: 'anthropic', model: 'one', base_url: null });
      throw new Error(`Unexpected request: ${url}`);
    });
    const onConnected = vi.fn();
    const onSelectionChanged = vi.fn();
    render(
      <DesktopAiModels
        onConnected={onConnected}
        onSelectionChanged={onSelectionChanged}
        focusRequest={{ provider: 'anthropic', kind: 'model_unavailable', request: 1 }}
      />,
    );
    await screen.findByRole('button', { name: /Default chat model/ });
    expect(document.querySelector('#desktop-providers-add')).toBeNull();
    const save = await screen.findByRole('button', { name: 'Save model' });
    expect(screen.queryByLabelText('API key')).toBeNull();
    if (makeDefault) fireEvent.click(screen.getByRole('checkbox', { name: /make default/i }));
    fireEvent.click(save);
    await waitFor(() => expect(onSelectionChanged).toHaveBeenCalledOnce());
    const put = vi
      .mocked(apiFetch)
      .mock.calls.find(
        ([url, options]) => url === '/desktop/provider' && options?.method === 'PUT',
      )!;
    expect(JSON.parse(String(put[1]?.body))).toMatchObject(
      makeDefault ? { model: 'one' } : { model: 'one', set_default: false },
    );
    if (makeDefault)
      expect(onConnected).toHaveBeenCalledWith(
        'One',
        expect.objectContaining({ provider: 'anthropic', model: 'one' }),
      );
    else expect(onConnected).not.toHaveBeenCalled();
    await waitFor(() =>
      expect(
        vi.mocked(apiFetch).mock.calls.filter(([url]) => url === '/desktop/provider/catalog'),
      ).toHaveLength(2),
    );
  },
);

it('notifies of a save that completes after unmount', async () => {
  let resolvePut!: (response: Response) => void;
  vi.mocked(apiFetch).mockImplementation((url, options) => {
    if (url === '/desktop/provider/catalog') return Promise.resolve(response(catalog));
    if (url === '/desktop/provider/test')
      return Promise.resolve(
        response({ models: [{ id: 'one', name: 'One', context_limit: 8192 }] }),
      );
    if (url === '/desktop/provider' && options?.method === 'PUT')
      return new Promise((resolve) => {
        resolvePut = resolve;
      });
    throw new Error(`Unexpected request: ${url}`);
  });
  const onCatalogMutated = vi.fn();
  const view = render(
    <DesktopAiModels
      onConnected={vi.fn()}
      onCatalogMutated={onCatalogMutated}
      focusRequest={{ provider: 'anthropic', kind: 'model_unavailable', request: 1 }}
    />,
  );
  fireEvent.click(await screen.findByRole('button', { name: 'Save model' }));
  await waitFor(() => expect(resolvePut).toBeDefined());
  view.unmount();
  await act(async () =>
    resolvePut(response({ configured: true, provider: 'anthropic', model: 'one', base_url: null })),
  );
  await waitFor(() => expect(onCatalogMutated).toHaveBeenCalledOnce());
});

it('shows verified models and the setup pointer when onboarding has no default', async () => {
  vi.mocked(apiFetch).mockResolvedValue(response({ ...catalog, default_model: null }));
  const { container } = render(<DesktopAiModels onboardingActive onConnected={vi.fn()} />);
  expect(container.querySelector('#desktop-setup-pointer')).toBeTruthy();
  expect(await screen.findByText('Choose a default model to start chatting.')).toBeTruthy();
  expect(screen.getByText(/Choose a default model above/)).toBeTruthy();
  expect(container.querySelector('#desktop-chat-models')).toBeTruthy();
});

it.each([
  ['anthropic', 'credentials', '#desktop-settings-provider-key'],
  ['github_copilot', 'credentials', '#desktop-provider-sign-in-github_copilot button'],
  ['ollama', 'offline', '#desktop-settings-provider-url'],
  ['openai_compatible', 'offline', '#desktop-settings-provider-url'],
  ['openai_compatible', 'credentials', '#desktop-settings-provider-key'],
  ['anthropic', 'offline', '[data-desktop-provider="anthropic"]'],
  ['github_copilot', 'offline', '[data-desktop-provider="github_copilot"]'],
  ['anthropic', 'quota', '[data-desktop-provider="anthropic"]'],
  ['anthropic', 'rate_limited', '[data-desktop-provider="anthropic"]'],
  ['anthropic', 'other', '[data-desktop-provider="anthropic"]'],
] as const)('deep links %s %s to %s', async (provider, kind, selector) => {
  vi.mocked(apiFetch).mockResolvedValue(response(catalog));
  render(<DesktopAiModels onConnected={vi.fn()} focusRequest={{ provider, kind, request: 1 }} />);
  await waitFor(() => expect(document.activeElement).toBe(document.querySelector(selector)));
});

it('deep links model unavailable to automatic discovery', async () => {
  vi.mocked(apiFetch).mockImplementation(async (url) =>
    url === '/desktop/provider/catalog'
      ? response(catalog)
      : response({
          models: [{ id: 'one', name: 'One', context_limit: 8192 }],
          needs_context_size: false,
        }),
  );
  render(
    <DesktopAiModels
      onConnected={vi.fn()}
      focusRequest={{ provider: 'anthropic', kind: 'model_unavailable', request: 1 }}
    />,
  );
  await screen.findByRole('button', { name: 'Save model' });
  expect(apiFetch).toHaveBeenCalledWith('/desktop/provider/test', expect.anything());
});

it('preselects an unsaved provider for recovery', async () => {
  vi.mocked(apiFetch).mockResolvedValue(response(catalog));
  render(
    <DesktopAiModels
      onConnected={vi.fn()}
      focusRequest={{ provider: 'openrouter', kind: 'credentials', request: 1 }}
    />,
  );
  await waitFor(() =>
    expect(
      document.querySelector<HTMLSelectElement>('#desktop-settings-provider-select')?.value,
    ).toBe('openrouter'),
  );
  await waitFor(() => expect(document.activeElement?.id).toBe('desktop-settings-provider-key'));
});

it('opens OpenAI recovery for a missing key', async () => {
  vi.mocked(apiFetch).mockResolvedValue(response(catalog));
  render(
    <DesktopAiModels
      onConnected={vi.fn()}
      initial={{ provider: 'openai', base_url: null, needs: 'openai_key' }}
    />,
  );
  await waitFor(() => expect(document.activeElement?.id).toBe('desktop-settings-provider-key'));
  expect(screen.getByText('Enter your OpenAI API key to restore this connection.')).toBeTruthy();
  fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
  await waitFor(() => expect(document.activeElement?.id).toBe('desktop-providers-title'));
});

it('retains the prior catalog if a reload fails and retries successfully', async () => {
  let loads = 0;
  vi.mocked(apiFetch).mockImplementation(async (url) => {
    if (url !== '/desktop/provider/catalog') return response({});
    loads += 1;
    return loads === 2 ? response({}, 500) : response(catalog);
  });
  render(<DesktopAiModels onConnected={vi.fn()} />);
  await screen.findByRole('button', { name: /Default chat model/ });
  fireEvent.click(within(record('openai')).getByRole('button', { name: 'Disconnect' }));
  fireEvent.click(within(record('openai')).getByRole('button', { name: 'Disconnect OpenAI' }));
  const retry = await screen.findByRole('button', { name: 'Try again' });
  expect(screen.getByText('OpenAI Alpha')).toBeTruthy();
  fireEvent.click(retry);
  await waitFor(() => expect(loads).toBe(3));
  await waitFor(() => expect(screen.queryByRole('alert')).toBeNull());
});
