import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { apiFetch } from '@/api/client';
import { DesktopAiModels } from './DesktopAiModels';
import { DesktopModelCatalog } from './DesktopModelCatalog';

vi.mock('@/api/client', () => ({ apiFetch: vi.fn() }));
const refresh = vi.hoisted(() => vi.fn());
vi.mock('@/contexts/AvailableModelsContext', () => ({ useAvailableModels: () => ({ refresh }) }));

vi.mock('../DesktopModelSetup', () => ({
  DesktopModelSetup: ({
    initial,
    context,
    onConnected,
    onDisconnected,
  }: {
    initial: { model: string };
    context: string;
    onConnected: (name: string, destination: unknown) => void;
    onDisconnected?: () => void;
  }) => (
    <>
      <button onClick={() => onConnected(initial.model, initial)}>{context}</button>
      <button onClick={() => onDisconnected?.()}>Sign-in disconnected</button>
    </>
  ),
}));

describe('DesktopAiModels', () => {
  afterEach(() => {
    cleanup();
    vi.mocked(apiFetch).mockReset();
    refresh.mockReset();
  });
  it('passes the current destination and connection callback to settings setup', () => {
    vi.mocked(apiFetch).mockImplementation(async () =>
      Response.json({ models: [], allowed_models: [], default_model: null }),
    );
    const initial = { provider: 'openai' as const, base_url: null, model: 'test-model' };
    const onConnected = vi.fn();
    render(<DesktopAiModels initial={initial} onConnected={onConnected} />);
    screen.getByRole('button', { name: 'settings' }).click();
    expect(onConnected).toHaveBeenCalledWith('test-model', initial);
  });
  it('saves distinct scoped preferences for colliding model IDs', async () => {
    const catalog = {
      models: [
        { id: 'shared', name: 'Shared', provider: 'openai' },
        { id: 'anthropic::shared', name: 'Shared', provider: 'anthropic' },
      ],
      allowed_models: ['openai::shared', 'anthropic::shared'],
      default_model: 'openai::shared',
    };
    vi.mocked(apiFetch).mockImplementation(async () => Response.json(catalog));
    const onSelectionChanged = vi.fn();
    render(<DesktopAiModels onConnected={vi.fn()} onSelectionChanged={onSelectionChanged} />);
    const anthropic = await screen.findByRole('group', { name: /Anthropic.*Shared/i });
    fireEvent.click(within(anthropic).getByRole('radio'));
    fireEvent.click(
      within(screen.getByRole('group', { name: /OpenAI.*Shared/i })).getByRole('checkbox'),
    );
    fireEvent.click(screen.getByRole('button', { name: /save model preferences/i }));
    await waitFor(() =>
      expect(apiFetch).toHaveBeenCalledWith(
        '/desktop/provider/preferences',
        expect.objectContaining({
          method: 'PATCH',
          body: JSON.stringify({
            default_model: 'anthropic::shared',
            allowed_models: ['anthropic::shared'],
          }),
        }),
      ),
    );
    await waitFor(() => expect(refresh).toHaveBeenCalledTimes(1));
    expect(refresh).toHaveBeenCalledWith(true);
    expect(onSelectionChanged).toHaveBeenCalledTimes(1);
  });

  it('filters models without changing the draft and disconnects only after confirmation', async () => {
    const catalog = {
      models: [
        { id: 'a', name: 'Alpha', provider: 'openai' },
        { id: 'b', name: 'Beta', provider: 'anthropic' },
      ],
      allowed_models: ['openai::a', 'anthropic::b'],
      default_model: 'openai::a',
    };
    const empty = { models: [], allowed_models: [], default_model: null };
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(Response.json(catalog))
      .mockResolvedValueOnce(Response.json({ success: true }))
      .mockResolvedValueOnce(Response.json(empty));
    const onSelectionChanged = vi.fn();
    render(<DesktopAiModels onConnected={vi.fn()} onSelectionChanged={onSelectionChanged} />);
    await screen.findByRole('group', { name: /OpenAI.*Alpha/ });
    fireEvent.change(screen.getByRole('searchbox', { name: /search models/i }), {
      target: { value: 'beta' },
    });
    expect(screen.queryByRole('group', { name: /OpenAI.*Alpha/ })).toBeNull();
    expect(screen.getByRole('group', { name: /Anthropic.*Beta/ })).toBeDefined();
    fireEvent.click(screen.getByRole('button', { name: 'Disconnect OpenAI' }));
    expect(apiFetch).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole('button', { name: 'Confirm disconnect' }));
    await waitFor(() =>
      expect(apiFetch).toHaveBeenCalledWith('/desktop/provider/openai', { method: 'DELETE' }),
    );
    await waitFor(() => expect(refresh).toHaveBeenCalledTimes(1));
    expect(refresh).toHaveBeenCalledWith(true);
    expect(onSelectionChanged).toHaveBeenCalledTimes(1);
    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(3));
  });

  it('refreshes the shared selection and reloads the catalog when a sign-in is disconnected', async () => {
    vi.mocked(apiFetch).mockImplementation(async () =>
      Response.json({ models: [], allowed_models: [], default_model: null }),
    );
    const onSelectionChanged = vi.fn();
    render(<DesktopAiModels onConnected={vi.fn()} onSelectionChanged={onSelectionChanged} />);
    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(1));
    fireEvent.click(screen.getByRole('button', { name: 'Sign-in disconnected' }));
    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(2));
    expect(apiFetch).toHaveBeenLastCalledWith('/desktop/provider/catalog');
    expect(refresh).toHaveBeenCalledTimes(1);
    expect(refresh).toHaveBeenCalledWith(true);
    expect(onSelectionChanged).toHaveBeenCalledTimes(1);
  });

  it('reports catalog failures and retries on request', async () => {
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(new Response(null, { status: 503 }))
      .mockResolvedValueOnce(
        Response.json({ models: [], allowed_models: [], default_model: null }),
      );
    render(<DesktopAiModels onConnected={vi.fn()} />);
    expect(await screen.findByRole('alert')).toBeDefined();
    fireEvent.click(screen.getByRole('button', { name: /reload models/i }));
    expect(await screen.findByText(/No verified models/)).toBeDefined();
  });

  it('shows the onboarding pointer instead of setup while onboarding is active', async () => {
    vi.mocked(apiFetch).mockImplementation(async () =>
      Response.json({ models: [], allowed_models: [], default_model: null }),
    );
    const onContinueSetup = vi.fn();
    render(
      <DesktopAiModels onboardingActive onContinueSetup={onContinueSetup} onConnected={vi.fn()} />,
    );
    expect(screen.queryByRole('button', { name: 'settings' })).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Continue setup' }));
    expect(onContinueSetup).toHaveBeenCalledTimes(1);
    await waitFor(() => expect(apiFetch).toHaveBeenCalledWith('/desktop/provider/catalog'));
    expect(document.getElementById('desktop-setup-pointer')).not.toBeNull();
    expect(document.getElementById('desktop-setup-continue')).not.toBeNull();
  });

  it('reloads the catalog when a connection is saved', async () => {
    vi.mocked(apiFetch).mockImplementation(async () =>
      Response.json({ models: [], allowed_models: [], default_model: null }),
    );
    const initial = { provider: 'openai' as const, base_url: null, model: 'test-model' };
    render(<DesktopAiModels initial={initial} onConnected={vi.fn()} />);
    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(1));
    fireEvent.click(screen.getByRole('button', { name: 'settings' }));
    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(2));
  });
});

describe('DesktopModelCatalog unmount and confirmation', () => {
  const catalog = {
    models: [{ id: 'a', name: 'Alpha', provider: 'openai' }],
    allowed_models: ['openai::a'],
    default_model: 'openai::a',
  };

  function deferred() {
    let resolve!: (response: Response) => void;
    const promise = new Promise<Response>((done) => {
      resolve = done;
    });
    return { promise, resolve };
  }

  let consoleError: ReturnType<typeof vi.spyOn>;
  beforeEach(() => {
    consoleError = vi.spyOn(console, 'error').mockImplementation(() => {});
  });
  afterEach(() => {
    cleanup();
    consoleError.mockRestore();
    vi.mocked(apiFetch).mockReset();
  });

  it('still reports a committed save after unmount, without state warnings', async () => {
    const save = deferred();
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(Response.json(catalog))
      .mockReturnValueOnce(save.promise);
    const onChanged = vi.fn();
    const view = render(<DesktopModelCatalog revision={0} onChanged={onChanged} />);
    await screen.findByRole('group', { name: /OpenAI.*Alpha/ });
    fireEvent.click(screen.getByRole('button', { name: /save model preferences/i }));

    view.unmount();
    await act(async () => {
      save.resolve(Response.json(catalog));
    });

    await waitFor(() => expect(onChanged).toHaveBeenCalledTimes(1));
    expect(apiFetch).toHaveBeenCalledTimes(2);
    expect(consoleError).not.toHaveBeenCalled();
  });

  it('still reports a committed disconnect after unmount and does not reload', async () => {
    const remove = deferred();
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(Response.json(catalog))
      .mockReturnValueOnce(remove.promise);
    const onChanged = vi.fn();
    const view = render(<DesktopModelCatalog revision={0} onChanged={onChanged} />);
    await screen.findByRole('group', { name: /OpenAI.*Alpha/ });
    fireEvent.click(screen.getByRole('button', { name: 'Disconnect OpenAI' }));
    fireEvent.click(screen.getByRole('button', { name: 'Confirm disconnect' }));

    view.unmount();
    await act(async () => {
      remove.resolve(Response.json({ success: true }));
    });

    await waitFor(() => expect(onChanged).toHaveBeenCalledTimes(1));
    expect(apiFetch).toHaveBeenCalledTimes(2);
    expect(apiFetch).toHaveBeenLastCalledWith('/desktop/provider/openai', { method: 'DELETE' });
    expect(consoleError).not.toHaveBeenCalled();
  });

  it('still reports a partial disconnect after unmount, without reloading', async () => {
    const remove = deferred();
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(Response.json(catalog))
      .mockReturnValueOnce(remove.promise);
    const onChanged = vi.fn();
    const view = render(<DesktopModelCatalog revision={0} onChanged={onChanged} />);
    await screen.findByRole('group', { name: /OpenAI.*Alpha/ });
    fireEvent.click(screen.getByRole('button', { name: 'Disconnect OpenAI' }));
    fireEvent.click(screen.getByRole('button', { name: 'Confirm disconnect' }));

    view.unmount();
    await act(async () => {
      remove.resolve(
        Response.json(
          { detail: { code: 'disconnect_partial', message: 'Credential file remains.' } },
          { status: 500 },
        ),
      );
    });

    await waitFor(() => expect(onChanged).toHaveBeenCalledTimes(1));
    expect(apiFetch).toHaveBeenCalledTimes(2);
    expect(consoleError).not.toHaveBeenCalled();
  });

  it('reconciles a mounted partial disconnect and keeps its message after the reload', async () => {
    const empty = { models: [], allowed_models: [], default_model: null };
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(Response.json(catalog))
      .mockResolvedValueOnce(
        Response.json(
          { detail: { code: 'disconnect_partial', message: 'Credential file remains.' } },
          { status: 500 },
        ),
      )
      .mockResolvedValueOnce(Response.json(empty));
    const onSelectionChanged = vi.fn();
    render(<DesktopAiModels onConnected={vi.fn()} onSelectionChanged={onSelectionChanged} />);
    await screen.findByRole('group', { name: /OpenAI.*Alpha/ });
    fireEvent.click(screen.getByRole('button', { name: 'Disconnect OpenAI' }));
    fireEvent.click(screen.getByRole('button', { name: 'Confirm disconnect' }));

    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(3));
    expect(apiFetch).toHaveBeenLastCalledWith('/desktop/provider/catalog');
    expect(refresh).toHaveBeenCalledWith(true);
    expect(onSelectionChanged).toHaveBeenCalledTimes(1);
    expect((await screen.findByRole('alert')).textContent).toContain('Credential file remains.');
    expect(screen.queryByRole('button', { name: 'Confirm disconnect' })).toBeNull();
  });

  it('reports a committed save whose catalog response cannot be read', async () => {
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(Response.json(catalog))
      .mockResolvedValueOnce(new Response('not json', { status: 200 }));
    const onChanged = vi.fn();
    render(<DesktopModelCatalog revision={0} onChanged={onChanged} />);
    await screen.findByRole('group', { name: /OpenAI.*Alpha/ });
    fireEvent.click(screen.getByRole('button', { name: /save model preferences/i }));

    expect((await screen.findByRole('alert')).textContent).toContain(
      'Preferences were saved, but the updated model list could not be read. Reload models.',
    );
    expect(onChanged).toHaveBeenCalledTimes(1);
    expect(consoleError).not.toHaveBeenCalled();
  });

  it('confirms disconnect with a danger button, focuses Cancel, and returns focus on cancel', async () => {
    vi.mocked(apiFetch).mockResolvedValueOnce(Response.json(catalog));
    render(<DesktopModelCatalog revision={0} onChanged={vi.fn()} />);
    await screen.findByRole('group', { name: /OpenAI.*Alpha/ });

    fireEvent.click(screen.getByRole('button', { name: 'Disconnect OpenAI' }));
    const confirm = screen.getByRole('button', { name: 'Confirm disconnect' });
    expect(confirm.className).toContain('btn-danger');
    expect(confirm.getAttribute('aria-describedby')).toBe(
      screen.getByText('Disconnect OpenAI?').id,
    );
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Cancel' }));

    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Disconnect OpenAI' }));
    expect(apiFetch).toHaveBeenCalledTimes(1);
  });

  it('moves focus to the section heading after a confirmed disconnect', async () => {
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(Response.json(catalog))
      .mockResolvedValueOnce(Response.json({ success: true }))
      .mockResolvedValueOnce(
        Response.json({ models: [], allowed_models: [], default_model: null }),
      );
    render(<DesktopModelCatalog revision={0} onChanged={vi.fn()} />);
    await screen.findByRole('group', { name: /OpenAI.*Alpha/ });
    fireEvent.click(screen.getByRole('button', { name: 'Disconnect OpenAI' }));
    fireEvent.click(screen.getByRole('button', { name: 'Confirm disconnect' }));

    await waitFor(() =>
      expect(document.activeElement).toBe(document.getElementById('desktop-model-catalog-title')),
    );
  });
});
