import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { apiFetch } from '@/api/client';
import { DesktopModelSetup } from './DesktopModelSetup';
import { DesktopOnboardingPage } from './DesktopOnboardingPage';

vi.mock('@/api/client', () => ({ apiFetch: vi.fn() }));

// Sign-in readiness comes only from the child; the mock reports it on mount and when connected.
const signIn = vi.hoisted(() => ({
  ready: false,
  reporters: new Map<string, (report: { provider: string; ready: boolean }) => void>(),
}));
vi.mock('./settings/DesktopProviderSignIn', async () => {
  const { useEffect } = await import('react');
  return {
    DesktopProviderSignIn: ({
      provider,
      onConnected,
      onReadinessChange,
      onAuthPromptChange,
    }: {
      provider: string;
      onConnected?: () => void;
      onReadinessChange?: (report: { provider: string; ready: boolean }) => void;
      onAuthPromptChange?: (open: boolean) => void;
    }) => {
      useEffect(() => {
        if (!onReadinessChange) return;
        signIn.reporters.set(provider, onReadinessChange);
        onReadinessChange({ provider, ready: signIn.ready });
      }, [provider, onReadinessChange]);
      return (
        <>
          <button
            type="button"
            onClick={() => {
              onReadinessChange?.({ provider, ready: true });
              onConnected?.();
            }}
          >
            Connect {provider}
          </button>
          <button type="button" onClick={() => onAuthPromptChange?.(true)}>
            Open sign-in prompt {provider}
          </button>
          <button type="button" onClick={() => onAuthPromptChange?.(false)}>
            Close sign-in prompt {provider}
          </button>
        </>
      );
    },
  };
});

const request = vi.mocked(apiFetch);
const models = [
  { id: 'one', name: 'Model One', context_limit: null },
  { id: 'two', name: 'Model Two', context_limit: 8192 },
];
const button = (name: string) =>
  screen.getByRole('button', {
    name: name === 'Save' ? 'Connect' : name,
  });
const choose = (name: RegExp) => {
  const select = document.getElementById('desktop-provider-select') as HTMLSelectElement;
  if (select.closest('[hidden]'))
    fireEvent.click(document.getElementById('desktop-setup-step-provider-trigger')!);
  const option = Array.from(select.options).find((item) => name.test(item.text));
  if (!option) throw new Error(`Provider not found: ${name}`);
  fireEvent.change(select, { target: { value: option.value } });
};
const check = () => {
  const trigger = document.getElementById('desktop-setup-step-connect-trigger');
  if (trigger?.getAttribute('aria-expanded') === 'false') fireEvent.click(trigger);
  fireEvent.click(button('Show models'));
};
const selectModel = (name: string) => {
  fireEvent.click(document.getElementById('desktop-model')!);
  fireEvent.change(screen.getByPlaceholderText('Search models...'), { target: { value: name } });
  fireEvent.click(screen.getByRole('button', { name: new RegExp(name) }));
};
const body = (index: number) => JSON.parse(String(request.mock.calls[index][1]?.body));
const failure = (code: string) =>
  Response.json({ detail: { code, message: 'test-secret' } }, { status: 502 });
const edit = (label: RegExp, value: string) => {
  if (!document.getElementById('desktop-provider-key') && label.test('API key')) choose(/^OpenAI$/);
  const connect = document.getElementById('desktop-setup-step-connect-trigger');
  if (
    (label.test('API key') || label.test('Server address') || label.test('Ollama address')) &&
    connect?.getAttribute('aria-expanded') === 'false'
  )
    fireEvent.click(connect);
  fireEvent.change(screen.getByLabelText(label), { target: { value } });
};

it('starts with a blank provider and unavailable later steps', () => {
  render(<DesktopModelSetup onConnected={vi.fn()} />);
  expect((screen.getByLabelText('Model provider') as HTMLSelectElement).value).toBe('');
  expect(
    (document.getElementById('desktop-setup-step-connect-trigger') as HTMLButtonElement).disabled,
  ).toBe(true);
  expect(
    (document.getElementById('desktop-setup-step-model-trigger') as HTMLButtonElement).disabled,
  ).toBe(true);
});

afterEach(() => {
  cleanup();
  request.mockReset();
  signIn.ready = false;
  signIn.reporters.clear();
});

describe('DesktopModelSetup', () => {
  it.each(['failed', 'throwing'])('opens connection when discovery retry is %s', async (retry) => {
    request
      .mockResolvedValueOnce(Response.json({ models: [models[1]] }))
      .mockResolvedValueOnce(failure('model_unavailable'));
    if (retry === 'failed') request.mockResolvedValueOnce(failure('settings_changed'));
    else request.mockRejectedValueOnce(new Error('network'));
    render(
      <DesktopModelSetup
        initial={{ provider: 'ollama', base_url: 'http://127.0.0.1:11434' }}
        onConnected={vi.fn()}
      />,
    );
    check();
    await screen.findByLabelText('Default model');
    fireEvent.click(button('Save'));
    const alert = await screen.findByRole('alert');
    expect(alert.closest('[hidden]')).toBeNull();
    expect(
      document.getElementById('desktop-setup-step-connect-trigger')?.getAttribute('aria-expanded'),
    ).toBe('true');
  });

  it('focuses discovery when settings change during checking', async () => {
    request.mockResolvedValueOnce(failure('settings_changed'));
    render(
      <DesktopModelSetup
        initial={{ provider: 'ollama', base_url: 'http://127.0.0.1:11434' }}
        onConnected={vi.fn()}
      />,
    );
    check();
    expect((await screen.findByRole('alert')).textContent).toContain('Not checked.');
    expect(document.activeElement?.id).toBe('desktop-provider-check');
  });

  it('summarizes only the origin of a compatible server', async () => {
    request.mockResolvedValueOnce(Response.json({ models: [models[1]] }));
    render(
      <DesktopModelSetup
        initial={{
          provider: 'openai_compatible',
          base_url: 'https://gateway.example/secret-token/v1',
        }}
        onConnected={vi.fn()}
      />,
    );
    check();
    await screen.findByLabelText('Default model');
    const summary = document.getElementById('desktop-setup-step-connect-trigger')!;
    expect(summary.textContent).toContain('https://gateway.example');
    expect(summary.textContent).not.toContain('secret-token');
  });

  it('focuses newly opened triggers and never marks an unsaved model complete', async () => {
    request.mockResolvedValueOnce(Response.json({ models: [models[1]] }));
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/Ollama/);
    expect(document.activeElement?.id).toBe('desktop-setup-step-connect-trigger');
    check();
    await screen.findByLabelText('Default model');
    fireEvent.click(document.getElementById('desktop-setup-step-provider-trigger')!);
    expect(
      document.getElementById('desktop-setup-step-model')?.getAttribute('data-step-state'),
    ).toBe('upcoming');
    expect(document.getElementById('desktop-setup-step-model-trigger')?.textContent).not.toContain(
      'Completed:',
    );
    fireEvent.click(button('Continue with Ollama'));
    expect(document.activeElement?.id).toBe('desktop-setup-step-connect-trigger');
    fireEvent.click(button('Back to models'));
    expect(document.activeElement?.id).toBe('desktop-setup-step-model-trigger');
  });

  it('advances to model choice when reauthorizing an already ready subscription', async () => {
    signIn.ready = true;
    request.mockResolvedValueOnce(Response.json({ models }));
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/^GitHub Copilot$/);
    fireEvent.click(button('Connect github_copilot'));
    await screen.findByLabelText('Default model');
    expect(
      document.getElementById('desktop-setup-step-model-trigger')?.getAttribute('aria-expanded'),
    ).toBe('true');
    await waitFor(() => expect(document.activeElement?.id).toBe('desktop-model'));
  });

  it('summarizes provider and connection without exposing the key', async () => {
    request.mockResolvedValueOnce(Response.json({ models: [models[1]] }));
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/^OpenAI$/);
    expect(document.getElementById('desktop-setup-step-provider-trigger')?.textContent).toContain(
      'OpenAI',
    );
    expect(
      document.getElementById('desktop-setup-step-connect-trigger')?.getAttribute('aria-expanded'),
    ).toBe('true');
    edit(/^API key/, 'unique-secret');
    check();
    await screen.findByLabelText('Default model');
    const connection = document.getElementById('desktop-setup-step-connect-trigger');
    expect(connection?.textContent).toContain('API key entered');
    expect(connection?.textContent).not.toContain('unique-secret');
    expect(
      document.getElementById('desktop-setup-step-model-trigger')?.getAttribute('aria-expanded'),
    ).toBe('true');
  });

  it('keeps subscription sign-in mounted while reopening connection', async () => {
    signIn.ready = true;
    request.mockResolvedValueOnce(Response.json({ models }));
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/^GitHub Copilot$/);
    const signInButton = button('Connect github_copilot');
    check();
    await screen.findByLabelText('Default model');
    fireEvent.click(document.getElementById('desktop-setup-step-connect-trigger')!);
    expect(button('Connect github_copilot')).toBe(signInButton);
    fireEvent.click(button('Back to models'));
    expect(screen.getByLabelText('Default model')).toBeDefined();
  });

  it('waits for Enter or Continue after keyboard browsing providers', () => {
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    const select = screen.getByLabelText('Model provider');
    fireEvent.keyDown(select, { key: 'ArrowDown' });
    fireEvent.change(select, { target: { value: 'openai' } });
    expect(
      document.getElementById('desktop-setup-step-provider-trigger')?.getAttribute('aria-expanded'),
    ).toBe('true');
    fireEvent.keyDown(select, { key: 'Enter' });
    expect(
      document.getElementById('desktop-setup-step-connect-trigger')?.getAttribute('aria-expanded'),
    ).toBe('true');
    expect(document.activeElement?.id).toBe('desktop-setup-step-connect-trigger');
    fireEvent.click(document.getElementById('desktop-setup-step-provider-trigger')!);
    fireEvent.click(button('Continue with OpenAI'));
    expect(
      document.getElementById('desktop-setup-step-connect-trigger')?.getAttribute('aria-expanded'),
    ).toBe('true');
  });

  it('opens connection and focuses the key when saving credentials fails', async () => {
    request
      .mockResolvedValueOnce(Response.json({ models: [models[1]] }))
      .mockResolvedValueOnce(failure('credentials'));
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/^OpenAI$/);
    edit(/^API key/, 'secret');
    check();
    await screen.findByLabelText('Default model');
    fireEvent.click(button('Save'));
    await screen.findByRole('alert');
    expect(document.activeElement?.id).toBe('desktop-provider-key');
    expect(
      document.getElementById('desktop-setup-step-connect-trigger')?.getAttribute('aria-expanded'),
    ).toBe('true');
  });

  it('discovers models, collapses sign-in, and opens model choice when subscription sign-in completes', async () => {
    request.mockResolvedValueOnce(Response.json({ models }));
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/^GitHub Copilot$/);
    fireEvent.click(button('Connect github_copilot'));
    await screen.findByLabelText('Default model');
    expect(request).toHaveBeenCalledOnce();
    expect(request.mock.calls[0][0]).toBe('/desktop/provider/test');
    expect(body(0)).toEqual({ provider: 'github_copilot' });
    expect(
      document.getElementById('desktop-setup-step-connect')?.getAttribute('data-step-state'),
    ).toBe('done');
    const connect = document.getElementById('desktop-setup-step-connect-trigger');
    expect(connect?.getAttribute('aria-expanded')).toBe('false');
    expect(connect?.textContent).toContain('Signed in');
    expect(
      document.getElementById('desktop-setup-step-model-trigger')?.getAttribute('aria-expanded'),
    ).toBe('true');
    await waitFor(() => expect(document.activeElement?.id).toBe('desktop-model'));
  });

  it('keeps sign-in open with an alert and focuses Show models when automatic discovery fails', async () => {
    request.mockResolvedValueOnce(failure('credentials'));
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/^GitHub Copilot$/);
    fireEvent.click(button('Connect github_copilot'));
    expect((await screen.findByRole('alert')).closest('[hidden]')).toBeNull();
    expect(
      document.getElementById('desktop-setup-step-connect-trigger')?.getAttribute('aria-expanded'),
    ).toBe('true');
    await waitFor(() => expect(document.activeElement?.id).toBe('desktop-provider-check'));
  });

  it('keeps focus and announces automatic discovery outside busy regions', () => {
    request.mockImplementationOnce(() => new Promise(() => {}));
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/^GitHub Copilot$/);
    fireEvent.click(button('Connect github_copilot'));
    expect(document.activeElement?.id).toBe('desktop-provider-check');
    expect(button('Finding models…')).toBeDefined();
    expect(
      document.getElementById('desktop-provider-status')?.closest('[aria-busy="true"]'),
    ).toBeNull();
    expect(
      document.getElementById('desktop-setup-step-connect-body')?.getAttribute('aria-busy'),
    ).toBe('true');
  });

  it('shows one subscription privacy note before and after sign-in', () => {
    request.mockImplementationOnce(() => new Promise(() => {}));
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/^GitHub Copilot$/);
    const note = document.getElementById('desktop-provider-note')!;
    expect(note.closest('[hidden]')).toBeNull();
    expect(note.textContent).toContain('GitHub Copilot');
    fireEvent.click(button('Connect github_copilot'));
    expect(document.querySelectorAll('#desktop-provider-note')).toHaveLength(1);
  });

  it('focuses discovery and keeps sign-in open on a provider error', async () => {
    request.mockResolvedValueOnce(failure('provider_error'));
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/^GitHub Copilot$/);
    fireEvent.click(button('Connect github_copilot'));
    expect((await screen.findByRole('alert')).textContent).toContain('returned an error');
    expect(
      document.getElementById('desktop-setup-step-connect-trigger')?.getAttribute('aria-expanded'),
    ).toBe('true');
    expect(document.activeElement?.id).toBe('desktop-provider-check');
  });

  it('aborts discovery when a sign-in prompt opens and ignores its late response', async () => {
    let resolve!: (response: Response) => void;
    request.mockImplementationOnce(
      () =>
        new Promise((done) => {
          resolve = done;
        }),
    );
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/^GitHub Copilot$/);
    fireEvent.click(button('Connect github_copilot'));
    const signal = request.mock.calls[0][1]?.signal as AbortSignal;
    fireEvent.click(button('Open sign-in prompt github_copilot'));
    expect(signal.aborted).toBe(true);
    await act(async () => {
      resolve(Response.json({ models }));
    });
    expect(
      document.getElementById('desktop-setup-step-connect-trigger')?.getAttribute('aria-expanded'),
    ).toBe('true');
    expect(screen.queryByLabelText('Default model')).toBeNull();
  });

  it('offers the appropriate onboarding alternative for each profile', () => {
    const restore = vi.fn();
    const chats = vi.fn();
    const props = {
      onConnected: vi.fn(),
      onOpenBackupRestore: restore,
      onViewExistingChats: chats,
    };
    const view = render(<DesktopOnboardingPage {...props} hasExistingProfile={false} />);
    expect(screen.getByRole('heading', { name: 'Connect a model' })).toBeDefined();
    fireEvent.click(button('Open Data & backups'));
    expect(restore).toHaveBeenCalledOnce();
    view.rerender(
      <DesktopOnboardingPage
        {...props}
        hasExistingProfile
        initial={{ provider: 'openai', base_url: null, needs: 'openai_key' }}
      />,
    );
    fireEvent.click(button('View existing chats'));
    expect(chats).toHaveBeenCalledOnce();
  });
  it.each([
    ['OpenRouter', 'openrouter', undefined, true],
    ['llama.cpp', 'llama_cpp', 'http://127.0.0.1:8080', false],
    ['LM Studio', 'lmstudio', 'http://127.0.0.1:1234', true],
    ['oMLX', 'omlx', 'http://127.0.0.1:8000', true],
  ])(
    'verifies and saves %s with the correct connection fields',
    async (label, provider, url, keyAllowed) => {
      const connected = vi.fn();
      request
        .mockResolvedValueOnce(Response.json({ models: [models[1]], needs_context_size: false }))
        .mockResolvedValueOnce(
          Response.json({ provider, base_url: url ?? null, configured: true, model: 'two' }),
        );
      render(<DesktopModelSetup onConnected={connected} />);
      choose(new RegExp(`^${label.replace('.', '\\.')}$`));
      if (keyAllowed) edit(/^API key/, 'secret');
      else expect(screen.queryByLabelText(/^API key/)).toBeNull();
      check();
      await screen.findByLabelText('Default model');
      expect(body(0)).toEqual({
        provider,
        ...(url ? { base_url: url } : {}),
        ...(keyAllowed ? { api_key: 'secret' } : {}),
      });
      fireEvent.click(button('Save'));
      await waitFor(() => expect(connected).toHaveBeenCalled());
      expect(body(1)).toMatchObject({ ...body(0), model: 'two' });
    },
  );

  it('offers LM Studio an optional API key and omits it when left blank', async () => {
    request.mockResolvedValueOnce(
      Response.json({ models: [models[1]], needs_context_size: false }),
    );
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/^LM Studio$/);
    expect(screen.getByLabelText('API key (only if the server needs one)')).toBeDefined();
    check();
    await screen.findByLabelText('Default model');
    expect(body(0)).toEqual({ provider: 'lmstudio', base_url: 'http://127.0.0.1:1234' });
    expect(body(0)).not.toHaveProperty('api_key');
  });

  it('explains how to verify a subscription that the server reports as unavailable', async () => {
    signIn.ready = true;
    request.mockResolvedValueOnce(failure('subscription_unavailable'));
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/^GitHub Copilot$/);
    check();
    const alert = await screen.findByRole('alert');
    expect(alert.textContent).toMatch(/sign-in needs to be verified before saving/);
    expect(alert.textContent).toMatch(/Sign in and try again/);
    expect(alert.textContent).not.toMatch(/API key|Server address/);
    expect(document.activeElement?.id).toBe('desktop-provider-check');
  });

  it('hides discovery until subscription sign-in succeeds', async () => {
    request.mockResolvedValueOnce(Response.json({ models }));
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/^GitHub Copilot$/);
    expect(screen.queryByRole('button', { name: 'Show models' })).toBeNull();
    expect(request).not.toHaveBeenCalled();
    fireEvent.click(button('Connect github_copilot'));
    await screen.findByLabelText('Default model');
  });

  it('makes Show models secondary while a sign-in prompt is open on a ready subscription', () => {
    signIn.ready = true;
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/^GitHub Copilot$/);
    expect(button('Show models').className).toContain('btn-primary');

    fireEvent.click(button('Open sign-in prompt github_copilot'));
    expect(button('Show models').className).toContain('btn-secondary');
    expect(button('Show models').className).not.toMatch(/(^|\s)btn-primary(\s|$)/);

    fireEvent.click(button('Close sign-in prompt github_copilot'));
    expect(button('Show models').className).toContain('btn-primary');
  });

  it('makes Back to models secondary while a sign-in prompt is open on reopened models', async () => {
    signIn.ready = true;
    request.mockResolvedValueOnce(Response.json({ models }));
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/^GitHub Copilot$/);
    check();
    await screen.findByLabelText('Default model');
    fireEvent.click(document.getElementById('desktop-setup-step-connect-trigger')!);
    expect(button('Back to models').className).toContain('btn-primary');

    fireEvent.click(button('Open sign-in prompt github_copilot'));
    expect(button('Back to models').className).toContain('btn-secondary');
    expect(button('Back to models').className).not.toMatch(/(^|\s)btn-primary(\s|$)/);

    fireEvent.click(button('Close sign-in prompt github_copilot'));
    expect(button('Back to models').className).toContain('btn-primary');
  });

  it('clears an open sign-in prompt when the provider changes', () => {
    signIn.ready = true;
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/^GitHub Copilot$/);
    fireEvent.click(button('Open sign-in prompt github_copilot'));
    expect(button('Show models').className).toContain('btn-secondary');

    choose(/^OpenAI Codex$/);
    expect(button('Show models').className).toContain('btn-primary');
  });

  it('issues no status request of its own; readiness comes from the sign-in child', () => {
    signIn.ready = true;
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/^GitHub Copilot$/);
    expect(button('Show models')).toBeDefined();
    expect(request).not.toHaveBeenCalled();
  });

  it('ignores a readiness report from a previous provider after switching', () => {
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/^GitHub Copilot$/);
    const copilotReport = signIn.reporters.get('github_copilot');
    choose(/^OpenAI Codex$/);
    act(() => copilotReport?.({ provider: 'github_copilot', ready: true }));
    expect(screen.queryByRole('button', { name: 'Show models' })).toBeNull();
    act(() => signIn.reporters.get('openai_codex')?.({ provider: 'openai_codex', ready: true }));
    expect(button('Show models')).toBeDefined();
  });

  it('clears discovered models when the sign-in readiness changes', async () => {
    signIn.ready = true;
    request.mockResolvedValueOnce(Response.json({ models, needs_context_size: false }));
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/^GitHub Copilot$/);
    fireEvent.click(await screen.findByRole('button', { name: 'Show models' }));
    await screen.findByLabelText('Default model');
    act(() =>
      signIn.reporters.get('github_copilot')?.({ provider: 'github_copilot', ready: false }),
    );
    expect(screen.queryByLabelText('Default model')).toBeNull();
    expect(screen.queryByRole('button', { name: 'Show models' })).toBeNull();
  });

  it('retains the previously selected subscription model after discovery', async () => {
    signIn.ready = true;
    request.mockResolvedValueOnce(Response.json({ models, needs_context_size: false }));
    render(
      <DesktopModelSetup
        initial={{ provider: 'github_copilot', base_url: null, model: 'two' }}
        onConnected={vi.fn()}
      />,
    );
    fireEvent.click(await screen.findByRole('button', { name: 'Show models' }));
    expect((await screen.findByLabelText('Default model')).getAttribute('title')).toContain(
      'Model Two',
    );
  });

  it.each([
    ['GitHub Copilot', 'github_copilot'],
    ['OpenAI Codex', 'openai_codex'],
    ['Claude Code', 'claude_code'],
  ])(
    'discovers and saves for already connected %s without credentials in requests',
    async (label, provider) => {
      signIn.ready = true;
      const connected = vi.fn();
      request
        .mockResolvedValueOnce(Response.json({ models: [models[0]], needs_context_size: true }))
        .mockResolvedValueOnce(
          Response.json({ configured: true, provider, model: 'one', base_url: null }),
        );
      render(<DesktopModelSetup onConnected={connected} />);
      choose(new RegExp(`^${label}$`));
      fireEvent.click(await screen.findByRole('button', { name: 'Show models' }));
      await screen.findByLabelText(/Context size/);
      edit(/Context size/, '8192');
      expect(body(0)).toEqual({ provider });
      fireEvent.click(button('Save'));
      await waitFor(() => expect(connected).toHaveBeenCalled());
      expect(body(1)).toEqual({ provider, model: 'one', context_limit: 8192 });
    },
  );
  it('shows the saved provider destination in settings without retrieving its key', () => {
    render(
      <DesktopModelSetup
        onConnected={vi.fn()}
        initial={{
          provider: 'openai_compatible',
          base_url: 'https://model.example/v1',
          has_key: true,
        }}
      />,
    );
    expect((document.getElementById('desktop-provider-select') as HTMLSelectElement).value).toBe(
      'openai_compatible',
    );
    expect((screen.getByLabelText('Server address') as HTMLInputElement).value).toBe(
      'https://model.example/v1',
    );
    expect((screen.getByLabelText(/^API key/) as HTMLInputElement).value).toBe('');
    expect(screen.getByText(/A key is saved for this server/)).toBeDefined();
    edit(/Server address/, 'https://model.example/v2');
    expect(screen.queryByText(/A key is saved/)).toBeNull();
    expect(request).not.toHaveBeenCalled();
  });
  it.each([
    [
      { provider: 'ollama', base_url: 'http://127.0.0.1:11434' },
      'Ragtime sends messages only to Ollama at this address. They stay on this computer unless you choose an Ollama cloud model.',
    ],
    [
      { provider: 'openai_compatible', base_url: 'http://127.0.0.1:8080/v1' },
      'Ragtime sends messages only to the server at this address. They stay on this computer unless that server passes them on.',
    ],
  ] as const)('says when messages to a local model can leave the computer', (initial, note) => {
    render(<DesktopModelSetup onConnected={vi.fn()} initial={initial} />);
    expect(screen.getByText(note)).toBeDefined();
    expect(screen.queryByText(/^Messages stay on this computer/)).toBeNull();
  });
  it('does not advise resending a rejected saved key by leaving the field empty', async () => {
    request.mockResolvedValueOnce(failure('credentials'));
    render(
      <DesktopModelSetup
        initial={{
          provider: 'openai_compatible',
          base_url: 'https://example.org/v1',
          has_key: true,
        }}
        onConnected={vi.fn()}
      />,
    );
    check();
    const alert = await screen.findByRole('alert');
    expect(alert.textContent).toMatch(/Paste the correct key/);
    expect(alert.textContent).not.toMatch(/leave.*empty/i);
    expect(document.activeElement).toBe(screen.getByLabelText(/^API key/));
  });
  it('announces Save only for the single preselected model, not a list requiring a choice', async () => {
    request
      .mockResolvedValueOnce(Response.json({ models: [models[0]] }))
      .mockResolvedValueOnce(Response.json({ models }));
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/Ollama/);
    check();
    expect((await screen.findByLabelText('Default model')).getAttribute('title')).toContain(
      'Model One',
    );
    expect(screen.getByRole('status').textContent).toMatch(/1 model found.*Connect/);
    check();
    expect((await screen.findByLabelText('Default model')).textContent).toContain('Choose a model');
    expect(screen.getByRole('status').textContent).toMatch(/2 models found.*Choose/);
  });
  it('explains bulk import and supports searching the default model picker', async () => {
    request.mockResolvedValueOnce(Response.json({ models }));
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    edit(/^API key/, 'synthetic');
    check();
    const picker = await screen.findByLabelText('Default model');
    expect(document.activeElement).toBe(picker);
    expect(
      screen.getByText(
        'Ragtime adds every model this provider offers. Choose the one new chats start with.',
      ),
    ).toBeDefined();
    expect(
      screen.getByText('1 model is ready. 1 needs a context size before you can use it.'),
    ).toBeDefined();
    selectModel('Model Two');
    expect(picker.getAttribute('title')).toContain('Model Two');
  });
  it('keeps keyboard navigation in order from initial provider through model selection', async () => {
    const user = userEvent.setup();
    request.mockResolvedValueOnce(Response.json({ models }));
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    const provider = screen.getByLabelText('Model provider');
    expect(document.activeElement).toBe(provider);
    await user.selectOptions(provider, 'openai');
    const key = screen.getByLabelText('API key');
    key.focus();
    await user.keyboard('synthetic{Enter}');
    const select = await screen.findByLabelText('Default model');
    expect(document.activeElement).toBe(select);
    selectModel('Model Two');
    await user.tab();
    expect(document.activeElement).toBe(button('Save'));
  });

  it('only checks on request and saves the chosen model once', async () => {
    const connected = vi.fn();
    const local = { provider: 'ollama', base_url: 'http://127.0.0.1:11434' };
    request
      .mockResolvedValueOnce(Response.json({ models }))
      .mockResolvedValueOnce(Response.json({ ...local, configured: true, model: 'two' }));
    render(<DesktopModelSetup onConnected={connected} />);
    choose(/Ollama/);
    expect(request).not.toHaveBeenCalled();
    check();
    await screen.findByLabelText('Default model');
    expect(request).toHaveBeenCalledWith(
      '/desktop/provider/test',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify(local),
      }),
    );
    fireEvent.click(button('Save'));
    expect(request).toHaveBeenCalledTimes(1);
    selectModel('Model Two');
    const save = button('Save');
    fireEvent.click(save);
    fireEvent.click(save);
    await waitFor(() =>
      expect(connected).toHaveBeenCalledWith(
        'Model Two',
        expect.objectContaining({ ...local, model: 'two' }),
      ),
    );
    expect(request).toHaveBeenCalledTimes(2);
    expect(request).toHaveBeenLastCalledWith(
      '/desktop/provider',
      expect.objectContaining({
        method: 'PUT',
        body: JSON.stringify({ ...local, model: 'two' }),
      }),
    );
  });

  it('rejects non-loopback Ollama endpoints before checking', async () => {
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/Ollama/);
    edit(/Ollama address/, 'https://example.org');
    check();
    await screen.findByRole('alert');
    expect(request).not.toHaveBeenCalled();
  });

  it('clears keys on URL and provider changes and discards late results', async () => {
    let finish!: (response: Response) => void;
    request.mockReturnValueOnce(
      new Promise((resolve) => {
        finish = resolve;
      }),
    );
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/Other/);
    expect(screen.getByLabelText<HTMLInputElement>('Server address').value).toBe('');
    expect(document.body.innerHTML).not.toContain('api.openai.com');
    edit(/Server address/, 'https://example.org/v1');
    edit(/^API key/, 'test-secret');
    expect(request).not.toHaveBeenCalled();
    check();
    expect(JSON.parse(String(request.mock.calls[0][1]?.body))).toEqual({
      provider: 'openai_compatible',
      base_url: 'https://example.org/v1',
      api_key: 'test-secret',
    });
    edit(/Server address/, 'https://other.example.org/v1');
    expect((screen.getByLabelText(/^API key/) as HTMLInputElement).value).toBe('');
    await act(async () => finish(Response.json({ models })));
    expect(screen.queryByLabelText('Default model')).toBeNull();
    edit(/^API key/, 'another-secret');
    choose(/Ollama/);
    choose(/Other/);
    expect((screen.getByLabelText(/^API key/) as HTMLInputElement).value).toBe('');
  });

  it('requires a fresh check after key edits and keeps failures private', async () => {
    request
      .mockResolvedValueOnce(Response.json({ models }))
      .mockRejectedValueOnce(new Error('test-secret'));
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/Other/);
    edit(/Server address/, 'https://example.org/v1');
    check();
    await screen.findByLabelText('Default model');
    expect(JSON.parse(String(request.mock.calls[0][1]?.body))).not.toHaveProperty('api_key');
    edit(/^API key/, 'test-secret');
    expect(screen.queryByLabelText('Default model')).toBeNull();
    check();
    expect((await screen.findByRole('alert')).textContent).not.toContain('test-secret');
  });

  it.each(['openai', 'anthropic'] as const)(
    'never sends an address or overwrites a saved %s key when changing models',
    async (provider) => {
      const initial = { provider, base_url: null, has_key: true, model: 'two' };
      request
        .mockResolvedValueOnce(Response.json({ models }))
        .mockResolvedValueOnce(Response.json({ ...initial, configured: true }));
      render(<DesktopModelSetup initial={initial} onConnected={vi.fn()} />);
      expect(screen.queryByLabelText(/address/)).toBeNull();
      check();
      expect((await screen.findByLabelText('Default model')).getAttribute('title')).toContain(
        'Model Two',
      );
      expect(body(0)).toEqual({ provider });
      fireEvent.click(button('Save'));
      await waitFor(() => expect(request).toHaveBeenCalledTimes(2));
      expect(body(1)).toEqual({ provider, model: 'two' });
    },
  );

  it('requires a replacement key and restores the previous OpenAI model instead of choosing the first', async () => {
    request.mockResolvedValueOnce(Response.json({ models, needs_context_size: false }));
    render(
      <DesktopModelSetup
        initial={{ provider: 'openai', base_url: null, needs: 'openai_key', model: 'one' }}
        onConnected={vi.fn()}
      />,
    );
    expect(document.activeElement).toBe(screen.getByLabelText('API key'));
    check();
    expect(request).not.toHaveBeenCalled();
    edit(/^API key/, 'synthetic');
    check();
    expect((await screen.findByLabelText('Default model')).getAttribute('title')).toContain(
      'Model One',
    );
    expect(body(0)).toEqual({ provider: 'openai', api_key: 'synthetic' });
    expect(screen.queryByLabelText(/Context size/)).toBeNull();
  });

  it('moves a typed key only on explicit switch from the OpenAI address', async () => {
    request
      .mockResolvedValueOnce(failure('choose_openai'))
      .mockResolvedValueOnce(Response.json({ models }));
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/Other/);
    edit(/Server address/, 'https://api.openai.com/v1');
    edit(/^API key/, 'test-secret');
    check();
    const move = await screen.findByRole('button', { name: 'Switch to OpenAI' });
    expect(button('Show models').className).toContain('btn-secondary');
    expect(move.className).toContain('btn-primary');
    expect(document.activeElement).toBe(move);
    fireEvent.click(move);
    expect(document.activeElement).toBe(screen.getByLabelText('API key'));
    check();
    await screen.findByLabelText('Default model');
    expect(body(1)).toEqual({ provider: 'openai', api_key: 'test-secret' });
  });

  it('cannot save a guessed size or carry a stale override across model changes', async () => {
    request
      .mockResolvedValueOnce(Response.json({ models, needs_context_size: true }))
      .mockResolvedValueOnce(failure('key_store'));
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    choose(/Other/);
    edit(/Server address/, 'http://localhost:1234/v1');
    check();
    await screen.findByLabelText('Default model');
    expect(screen.queryByLabelText(/Context size/)).toBeNull();
    selectModel('Model One');
    for (const value of ['', '1023', '10000001', '32k', '1,2,34']) {
      edit(/Context size/, value);
      fireEvent.click(button('Save'));
      expect(document.activeElement).toBe(screen.getByLabelText(/Context size/));
      expect(document.activeElement?.getAttribute('aria-invalid')).toBe('true');
      expect(request).toHaveBeenCalledTimes(1);
    }
    edit(/Context size/, '8,192');
    selectModel('Model Two');
    expect(screen.queryByLabelText(/Context size/)).toBeNull();
    selectModel('Model One');
    expect(screen.getByLabelText<HTMLInputElement>(/Context size/).value).toBe('');
    edit(/Context size/, '1_024 000');
    fireEvent.click(button('Save'));
    expect((await screen.findByRole('alert')).textContent).toMatch(/key store/);
    expect(document.activeElement).toBe(button('Save'));
    expect(body(1).context_limit).toBe(1024000);
  });

  it.each([
    ['invalid_settings', /platform.claude.com/, 'key'],
    ['credentials', /platform.claude.com\/settings\/keys/, 'key'],
    ['quota', /platform.claude.com\/settings\/billing/, null],
    ['rate_limited', /minute/, null],
    ['key_required', /Paste your Anthropic/, 'key'],
    ['unreachable', /internet connection/, 'check'],
    ['provider_error', /Anthropic returned/, null],
    ['unknown', /local service/, null],
  ] as const)(
    'maps %s to a safe recovery action without echoing provider input',
    async (code, action, focus) => {
      request.mockResolvedValueOnce(failure(code));
      render(<DesktopModelSetup onConnected={vi.fn()} />);
      choose(/Anthropic/);
      edit(/^API key/, 'test-secret');
      check();
      const alert = await screen.findByRole('alert');
      expect(alert.textContent).toMatch(action);
      expect(alert.textContent).not.toContain('test-secret');
      if (focus) expect(document.activeElement?.id).toBe(`desktop-provider-${focus}`);
    },
  );

  it.each(['model_unavailable', 'context_size_required', 'settings_changed'])(
    'recovers from %s when discovery changes before save',
    async (code) => {
      request
        .mockResolvedValueOnce(Response.json({ models: [models[1]] }))
        .mockResolvedValueOnce(failure(code))
        .mockResolvedValueOnce(Response.json({ models: [models[0]] }));
      render(<DesktopModelSetup onConnected={vi.fn()} />);
      edit(/^API key/, 'synthetic');
      check();
      await screen.findByRole('button', { name: 'Connect' });
      fireEvent.click(button('Save'));
      const alert = await screen.findByRole('alert');
      expect(alert.textContent).not.toContain('test-secret');
      if (code === 'model_unavailable') {
        expect(alert.textContent).toContain('Model Two');
        const picker = screen.getByLabelText('Default model');
        expect(picker.getAttribute('title')).toContain('Model One');
        expect(picker.getAttribute('aria-invalid')).toBe('true');
        expect(picker.getAttribute('aria-describedby')).toBe('desktop-provider-error');
        expect(document.activeElement).toBe(picker);
      } else if (code === 'settings_changed') {
        expect(alert.textContent).toMatch(/Not saved.*Select Connect/);
      } else {
        expect(document.activeElement).toBe(screen.getByLabelText(/Context size/));
      }
    },
  );
});
