import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { DesktopProviderEditor } from './DesktopProviderEditor';

vi.mock('@/api/client', () => ({ apiFetch: vi.fn() }));
vi.mock('./DesktopProviderSignIn', () => ({
  DesktopProviderSignIn: ({
    provider,
    hideDisconnect,
    onReadinessChange,
    onConnected,
    onAuthPromptChange,
  }: {
    provider: 'github_copilot';
    hideDisconnect: boolean;
    onReadinessChange: (value: { provider: 'github_copilot'; ready: boolean }) => void;
    onConnected: () => void;
    onAuthPromptChange: (open: boolean) => void;
  }) => (
    <>
      <button
        type="button"
        data-hide-disconnect={hideDisconnect}
        onClick={() => {
          onReadinessChange({ provider, ready: true });
          onConnected();
        }}
      >
        Complete sign in
      </button>
      <button
        type="button"
        onClick={() => {
          onReadinessChange({ provider, ready: true });
          onAuthPromptChange(true);
        }}
      >
        Open sign-in prompt
      </button>
    </>
  ),
}));

afterEach(() => {
  cleanup();
  vi.resetAllMocks();
});

const savedModel = {
  id: 'github_copilot::one',
  name: 'One',
  provider: 'github_copilot' as const,
  context_limit: 8192,
};

function response(value: unknown, ok = true): Response {
  return { ok, json: async () => value } as Response;
}

const discovery = (models = [{ id: 'one', name: 'One', context_limit: 8192 }]) => ({
  models,
  needs_context_size: false,
});

describe('DesktopProviderEditor', () => {
  it('locks the default choice when no default exists', async () => {
    const { apiFetch } = await import('@/api/client');
    vi.mocked(apiFetch).mockResolvedValue(response(discovery()));
    render(
      <DesktopProviderEditor
        mode="add-model"
        provider="openai"
        initialDestination={{ provider: 'openai', base_url: null, has_key: true }}
        existingModels={[]}
        hasDefaultModel={false}
        currentDefaultModel={null}
        onSaved={vi.fn()}
        onCancel={vi.fn()}
      />,
    );
    const checkbox = await screen.findByRole('checkbox', { name: /make default/i });
    expect(checkbox).toHaveProperty('checked', true);
    expect(checkbox).toHaveProperty('disabled', true);
    expect(apiFetch).toHaveBeenCalled();
  });

  it('discovers and saves a provider without changing an existing default', async () => {
    const { apiFetch } = await import('@/api/client');
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(response(discovery()))
      .mockResolvedValueOnce(
        response({ configured: true, provider: 'openai', model: 'one', base_url: null }),
      );
    const onSaved = vi.fn();
    render(
      <DesktopProviderEditor
        mode="add-provider"
        existingModels={[]}
        hasDefaultModel
        currentDefaultModel="anthropic::old"
        onSaved={onSaved}
        onCancel={vi.fn()}
      />,
    );
    fireEvent.change(screen.getByLabelText('Model provider'), { target: { value: 'openai' } });
    fireEvent.change(screen.getByLabelText('API key'), { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Show models' }));
    const add = await screen.findByRole('button', { name: 'Add provider' });
    expect(add).toHaveProperty('disabled', false);
    expect(screen.queryByLabelText('Default model')).toBeNull();
    fireEvent.click(add);
    await waitFor(() => expect(onSaved).toHaveBeenCalled());
    expect(JSON.parse(String(vi.mocked(apiFetch).mock.calls[1][1]?.body))).toMatchObject({
      set_default: false,
    });
    expect(JSON.parse(String(vi.mocked(apiFetch).mock.calls[1][1]?.body))).not.toHaveProperty(
      'model',
    );
    expect(onSaved.mock.calls[0][0].becameDefault).toBe(false);
  });

  it('bulk-adds a second provider without a model even when the server returns an anchor', async () => {
    const { apiFetch } = await import('@/api/client');
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(response(discovery()))
      .mockResolvedValueOnce(
        response({ configured: true, provider: 'openai', model: 'one', base_url: null }),
      );
    const onSaved = vi.fn();
    render(
      <DesktopProviderEditor
        mode="add-provider"
        provider="openai"
        existingModels={[]}
        hasDefaultModel
        currentDefaultModel="openai::one"
        onSaved={onSaved}
        onCancel={vi.fn()}
      />,
    );
    fireEvent.change(screen.getByLabelText('API key'), { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Show models' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Add provider' }));
    await waitFor(() => expect(onSaved).toHaveBeenCalled());
    const body = JSON.parse(String(vi.mocked(apiFetch).mock.calls[1][1]?.body));
    expect(body).toMatchObject({ set_default: false });
    expect(body).not.toHaveProperty('model');
    expect(body.set_default).not.toBe(true);
    expect(onSaved.mock.calls[0][0].becameDefault).toBe(false);
  });

  it('keeps an explicit model when editing the connection of the current default provider', async () => {
    const { apiFetch } = await import('@/api/client');
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(response(discovery()))
      .mockResolvedValueOnce(
        response({ configured: true, provider: 'openai', model: 'one', base_url: null }),
      );
    const onSaved = vi.fn();
    render(
      <DesktopProviderEditor
        mode="edit-connection"
        provider="openai"
        providerState={{
          provider: 'openai',
          baseUrl: null,
          configured: true,
          connected: true,
          available: true,
          hasKey: true,
        }}
        existingModels={[{ ...savedModel, id: 'openai::one', provider: 'openai' }]}
        hasDefaultModel
        currentDefaultModel="openai::one"
        onSaved={onSaved}
        onCancel={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Show models' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Save model' }));
    await waitFor(() => expect(onSaved).toHaveBeenCalled());
    const body = JSON.parse(String(vi.mocked(apiFetch).mock.calls[1][1]?.body));
    expect(body).toMatchObject({ model: 'one', set_default: false });
  });

  it('allows choosing a new default when adding a provider', async () => {
    const { apiFetch } = await import('@/api/client');
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(
        response(
          discovery([
            { id: 'one', name: 'One', context_limit: 8192 },
            { id: 'two', name: 'Two', context_limit: 8192 },
          ]),
        ),
      )
      .mockResolvedValueOnce(
        response({ configured: true, provider: 'openai', model: 'two', base_url: null }),
      );
    const onSaved = vi.fn();
    render(
      <DesktopProviderEditor
        mode="add-provider"
        provider="openai"
        existingModels={[]}
        hasDefaultModel
        currentDefaultModel="anthropic::old"
        onSaved={onSaved}
        onCancel={vi.fn()}
      />,
    );
    fireEvent.change(screen.getByLabelText('API key'), { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Show models' }));
    fireEvent.click(await screen.findByLabelText('Change the default model'));
    fireEvent.click(screen.getByLabelText('Default model'));
    fireEvent.change(screen.getByPlaceholderText('Search models...'), { target: { value: 'Two' } });
    fireEvent.click(screen.getByTitle('two'));
    fireEvent.click(screen.getByRole('button', { name: 'Add provider' }));
    await waitFor(() => expect(onSaved).toHaveBeenCalled());
    const body = JSON.parse(String(vi.mocked(apiFetch).mock.calls[1][1]?.body));
    expect(body.model).toBe('two');
    expect(body.set_default).not.toBe(false);
  });

  it('reports models missing context and forwards the count', async () => {
    const { apiFetch } = await import('@/api/client');
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(
        response({
          models: [
            { id: 'one', name: 'One', context_limit: 8192 },
            { id: 'two', name: 'Two', context_limit: null },
          ],
          needs_context_size: true,
        }),
      )
      .mockResolvedValueOnce(
        response({ configured: true, provider: 'openai', model: 'one', base_url: null }),
      );
    const onSaved = vi.fn();
    render(
      <DesktopProviderEditor
        mode="add-provider"
        provider="openai"
        existingModels={[
          { id: 'anthropic::old', name: 'Old model', provider: 'anthropic', context_limit: 8192 },
        ]}
        hasDefaultModel
        currentDefaultModel="anthropic::old"
        onSaved={onSaved}
        onCancel={vi.fn()}
      />,
    );
    fireEvent.change(screen.getByLabelText('API key'), { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Show models' }));
    expect(
      await screen.findByText(
        '1 model is ready and will be added to chat. 1 needs a context size before you can use it. Your default stays Old model.',
      ),
    ).toBeTruthy();
    expect(screen.queryByText(/Choose one\./)).toBeNull();
    fireEvent.click(screen.getByLabelText('Change the default model'));
    expect(screen.queryByText(/Your default stays/)).toBeNull();
    fireEvent.click(screen.getByLabelText('Change the default model'));
    fireEvent.click(screen.getByRole('button', { name: 'Add provider' }));
    await waitFor(() =>
      expect(onSaved).toHaveBeenCalledWith(expect.objectContaining({ missingContextCount: 1 })),
    );
  });

  it('requires a model and context when no discovered model is ready', async () => {
    const { apiFetch } = await import('@/api/client');
    vi.mocked(apiFetch).mockResolvedValueOnce(
      response({
        models: [{ id: 'custom', name: 'Custom', context_limit: null }],
        needs_context_size: true,
      }),
    );
    render(
      <DesktopProviderEditor
        mode="add-provider"
        provider="openai"
        existingModels={[]}
        hasDefaultModel
        currentDefaultModel="anthropic::old"
        onSaved={vi.fn()}
        onCancel={vi.fn()}
      />,
    );
    fireEvent.change(screen.getByLabelText('API key'), { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Show models' }));
    expect(await screen.findByLabelText('Default model')).toBeTruthy();
    expect(screen.getByRole('status').textContent).toContain('Select Save model');
    expect(screen.getByLabelText('Context size')).toBeTruthy();
    expect(screen.getByLabelText('Make default for new chats')).toHaveProperty('checked', false);
    expect(screen.getByRole('button', { name: 'Save model' })).toBeTruthy();
  });

  it('uses the Add provider label in discovery status when a model is ready', async () => {
    const { apiFetch } = await import('@/api/client');
    vi.mocked(apiFetch).mockResolvedValueOnce(response(discovery()));
    render(
      <DesktopProviderEditor
        mode="add-provider"
        provider="openai"
        existingModels={[]}
        hasDefaultModel={false}
        currentDefaultModel={null}
        onSaved={vi.fn()}
        onCancel={vi.fn()}
      />,
    );
    fireEvent.change(screen.getByLabelText('API key'), { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Show models' }));
    expect(await screen.findByRole('button', { name: 'Add provider' })).toBeTruthy();
    expect(screen.getByRole('status').textContent).toContain('Select Add provider');
  });

  it('automatically discovers a saved non-default hosted provider without a key', async () => {
    const { apiFetch } = await import('@/api/client');
    vi.mocked(apiFetch).mockResolvedValue(response(discovery()));
    render(
      <DesktopProviderEditor
        mode="add-model"
        provider="anthropic"
        providerState={{
          provider: 'anthropic',
          baseUrl: null,
          configured: true,
          connected: true,
          available: true,
          hasKey: true,
        }}
        existingModels={[]}
        hasDefaultModel
        currentDefaultModel="openai::old"
        onSaved={vi.fn()}
        onCancel={vi.fn()}
      />,
    );
    await screen.findByRole('button', { name: 'Save model' });
    expect(screen.queryByLabelText('API key')).toBeNull();
    expect(JSON.parse(String(vi.mocked(apiFetch).mock.calls[0][1]?.body))).not.toHaveProperty(
      'api_key',
    );
  });

  it('saves as default when the user opts in', async () => {
    const { apiFetch } = await import('@/api/client');
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(response(discovery()))
      .mockResolvedValueOnce(
        response({ configured: true, provider: 'anthropic', model: 'one', base_url: null }),
      );
    const onSaved = vi.fn();
    render(
      <DesktopProviderEditor
        mode="add-model"
        provider="anthropic"
        providerState={{
          provider: 'anthropic',
          baseUrl: null,
          configured: true,
          connected: true,
          available: true,
          hasKey: true,
        }}
        existingModels={[]}
        hasDefaultModel
        currentDefaultModel="openai::old"
        onSaved={onSaved}
        onCancel={vi.fn()}
      />,
    );
    fireEvent.click(await screen.findByRole('checkbox', { name: /make default/i }));
    fireEvent.click(screen.getByRole('button', { name: 'Save model' }));
    await waitFor(() => expect(onSaved).toHaveBeenCalled());
    expect(JSON.parse(String(vi.mocked(apiFetch).mock.calls[1][1]?.body))).not.toHaveProperty(
      'set_default',
    );
    expect(onSaved.mock.calls[0][0].becameDefault).toBe(true);
  });

  it('warns about existing models and shows OpenAI recovery guidance', () => {
    const { container } = render(
      <DesktopProviderEditor
        mode="edit-connection"
        provider="openai"
        initialDestination={{ provider: 'openai', base_url: null, needs: 'openai_key' }}
        existingModels={[{ ...savedModel, provider: 'openai', id: 'openai::one' }]}
        hasDefaultModel
        currentDefaultModel="openai::one"
        onSaved={vi.fn()}
        onCancel={vi.fn()}
      />,
    );
    expect(container.querySelector('.desktop-provider-warning')).not.toBeNull();
    expect(screen.getByText(/restore this connection/i)).toBeTruthy();
  });

  it('reauthorizes and reverifies a surviving saved model', async () => {
    const { apiFetch } = await import('@/api/client');
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(response(discovery()))
      .mockResolvedValueOnce(
        response({ configured: true, provider: 'github_copilot', model: 'one', base_url: null }),
      );
    const onSaved = vi.fn();
    const { container } = render(
      <DesktopProviderEditor
        mode="reauthorize"
        provider="github_copilot"
        existingModels={[savedModel]}
        hasDefaultModel
        currentDefaultModel="openai::old"
        onSaved={onSaved}
        onCancel={vi.fn()}
      />,
    );
    expect(container.querySelector('.desktop-provider-warning')).not.toBeNull();
    const signIn = screen.getByRole('button', { name: 'Complete sign in' });
    expect(signIn.getAttribute('data-hide-disconnect')).toBe('true');
    fireEvent.click(signIn);
    await waitFor(() => expect(onSaved).toHaveBeenCalled());
    expect(JSON.parse(String(vi.mocked(apiFetch).mock.calls[1][1]?.body))).toMatchObject({
      set_default: false,
      model: 'one',
    });
    expect(onSaved.mock.calls[0][0].message).toMatch(/Reauthorized/);
    expect(onSaved.mock.calls[0][0].becameDefault).toBe(false);
  });

  it('keeps the editor open when the old default vanishes', async () => {
    const { apiFetch } = await import('@/api/client');
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(response(discovery()))
      .mockResolvedValueOnce(
        response({ configured: true, provider: 'github_copilot', model: 'one', base_url: null }),
      );
    const onSaved = vi.fn();
    render(
      <DesktopProviderEditor
        mode="reauthorize"
        provider="github_copilot"
        existingModels={[savedModel]}
        hasDefaultModel
        currentDefaultModel="github_copilot::gone"
        onSaved={onSaved}
        onCancel={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Complete sign in' }));
    await screen.findByRole('button', { name: 'Save model' });
    expect(onSaved).not.toHaveBeenCalled();
    expect(apiFetch).toHaveBeenCalledTimes(1);
  });

  it('keeps the editor open when no saved model survives reauthorization', async () => {
    const { apiFetch } = await import('@/api/client');
    vi.mocked(apiFetch).mockResolvedValue(
      response(discovery([{ id: 'new', name: 'New', context_limit: 8192 }])),
    );
    const onSaved = vi.fn();
    render(
      <DesktopProviderEditor
        mode="reauthorize"
        provider="github_copilot"
        existingModels={[savedModel]}
        hasDefaultModel
        currentDefaultModel="openai::old"
        onSaved={onSaved}
        onCancel={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Complete sign in' }));
    await screen.findByRole('button', { name: 'Save model' });
    expect(onSaved).not.toHaveBeenCalled();
    expect(apiFetch).toHaveBeenCalledTimes(1);
  });

  it('searches long lists in the model selector', async () => {
    const { apiFetch } = await import('@/api/client');
    const models = Array.from({ length: 13 }, (_, i) => ({
      id: `model-${i}`,
      name: `Model ${i}`,
      context_limit: 8192,
    }));
    vi.mocked(apiFetch).mockResolvedValue(response(discovery(models)));
    render(
      <DesktopProviderEditor
        mode="add-model"
        provider="openai"
        providerState={{
          provider: 'openai',
          baseUrl: null,
          configured: true,
          connected: true,
          available: true,
          hasKey: true,
        }}
        existingModels={[{ ...savedModel, id: 'openai::model-2', provider: 'openai' }]}
        hasDefaultModel
        currentDefaultModel="openai::old"
        onSaved={vi.fn()}
        onCancel={vi.fn()}
      />,
    );
    fireEvent.click(await screen.findByLabelText('Model'));
    const filter = screen.getByPlaceholderText('Search models...');
    fireEvent.change(filter, { target: { value: 'Model 2' } });
    expect(screen.getByTitle('model-2')).toBeTruthy();
    expect(screen.queryByTitle('model-1')).toBeNull();
  });

  it.each([
    ['key', 'openai', 'desktop-settings-provider-key'],
    ['url', 'ollama', 'desktop-settings-provider-url'],
    ['select', undefined, 'desktop-settings-provider-select'],
  ] as const)('focuses the requested %s field', (focusField, provider, id) => {
    render(
      <DesktopProviderEditor
        mode="add-provider"
        provider={provider}
        existingModels={[]}
        hasDefaultModel
        currentDefaultModel="openai::old"
        focusField={focusField}
        onSaved={vi.fn()}
        onCancel={vi.fn()}
      />,
    );
    expect(document.activeElement?.id).toBe(id);
  });

  it('keeps the typed key when recovery switches to OpenAI', async () => {
    const { apiFetch } = await import('@/api/client');
    vi.mocked(apiFetch).mockResolvedValue(response({ detail: { code: 'choose_openai' } }, false));
    render(
      <DesktopProviderEditor
        mode="add-provider"
        provider="openai_compatible"
        existingModels={[]}
        hasDefaultModel
        currentDefaultModel="anthropic::old"
        onSaved={vi.fn()}
        onCancel={vi.fn()}
      />,
    );
    fireEvent.change(screen.getByLabelText('Server address'), {
      target: { value: 'https://example.com' },
    });
    fireEvent.change(screen.getByLabelText('API key'), { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Show models' }));
    const switchButton = await screen.findByRole('button', { name: 'Switch to OpenAI' });
    expect(document.activeElement).toBe(switchButton);
    fireEvent.click(switchButton);
    expect(screen.getByLabelText('API key')).toHaveProperty('value', 'secret');
    expect(screen.getByLabelText('Model provider')).toHaveProperty('value', 'openai');
  });

  it('submits discovery through the form and associates validation with the key', async () => {
    const { apiFetch } = await import('@/api/client');
    render(
      <DesktopProviderEditor
        mode="add-provider"
        provider="openai"
        existingModels={[]}
        hasDefaultModel
        currentDefaultModel="anthropic::old"
        onSaved={vi.fn()}
        onCancel={vi.fn()}
      />,
    );
    const key = screen.getByLabelText('API key');
    fireEvent.submit(key.closest('form')!);
    const error = await screen.findByRole('alert');
    expect(key.getAttribute('aria-invalid')).toBe('true');
    expect(key.getAttribute('aria-describedby')).toContain(error.id);
    expect(document.activeElement).toBe(key);
    fireEvent.change(key, { target: { value: 'secret' } });
    vi.mocked(apiFetch).mockResolvedValue(response(discovery()));
    fireEvent.submit(key.closest('form')!);
    const save = await screen.findByRole('button', { name: 'Add provider' });
    await waitFor(() => expect(document.activeElement).toBe(save));
  });

  it('offers retry and connection editing after add-model discovery fails', async () => {
    const edit = vi.fn();
    render(
      <DesktopProviderEditor
        mode="add-model"
        provider="openai"
        existingModels={[]}
        hasDefaultModel
        currentDefaultModel="anthropic::old"
        onSaved={vi.fn()}
        onCancel={vi.fn()}
        onSwitchToEdit={edit}
      />,
    );
    expect(await screen.findByRole('button', { name: 'Show models' })).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Edit connection' }));
    expect(edit).toHaveBeenCalledOnce();
  });

  it('passes the failed field to Edit connection', async () => {
    const { apiFetch } = await import('@/api/client');
    const edit = vi.fn();
    vi.mocked(apiFetch).mockResolvedValueOnce(response({ detail: { code: 'unreachable' } }, false));
    const { unmount } = render(
      <DesktopProviderEditor
        mode="add-model"
        provider="openai_compatible"
        providerState={{
          provider: 'openai_compatible',
          baseUrl: 'https://example.com',
          configured: true,
          connected: true,
          available: true,
          hasKey: true,
        }}
        existingModels={[]}
        hasDefaultModel
        currentDefaultModel="openai::old"
        onSaved={vi.fn()}
        onCancel={vi.fn()}
        onSwitchToEdit={edit}
      />,
    );
    const urlEdit = await screen.findByRole('button', { name: 'Edit connection' });
    expect(document.activeElement).toBe(urlEdit);
    fireEvent.click(urlEdit);
    expect(edit).toHaveBeenLastCalledWith('url');
    unmount();

    vi.mocked(apiFetch).mockResolvedValueOnce(response({ detail: { code: 'credentials' } }, false));
    render(
      <DesktopProviderEditor
        mode="add-model"
        provider="openai"
        providerState={{
          provider: 'openai',
          baseUrl: null,
          configured: true,
          connected: true,
          available: true,
          hasKey: true,
        }}
        existingModels={[]}
        hasDefaultModel
        currentDefaultModel="openai::old"
        onSaved={vi.fn()}
        onCancel={vi.fn()}
        onSwitchToEdit={edit}
      />,
    );
    const keyEdit = await screen.findByRole('button', { name: 'Edit connection' });
    expect(document.activeElement).toBe(keyEdit);
    fireEvent.click(keyEdit);
    expect(edit).toHaveBeenLastCalledWith('key');
  });

  it('offers model search after rediscovery', async () => {
    const { apiFetch } = await import('@/api/client');
    const models = Array.from({ length: 13 }, (_, i) => ({
      id: `model-${i}`,
      name: `Model ${i}`,
      context_limit: 8192,
    }));
    vi.mocked(apiFetch).mockResolvedValue(response(discovery(models)));
    render(
      <DesktopProviderEditor
        mode="reauthorize"
        provider="github_copilot"
        existingModels={[]}
        hasDefaultModel
        currentDefaultModel="openai::old"
        onSaved={vi.fn()}
        onCancel={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Complete sign in' }));
    fireEvent.click(await screen.findByLabelText('Default model'));
    const filter = screen.getByPlaceholderText('Search models...');
    fireEvent.change(filter, { target: { value: 'Model 2' } });
    expect(filter).toHaveProperty('value', 'Model 2');
    fireEvent.click(screen.getByRole('button', { name: 'Complete sign in' }));
    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(2));
  });

  it('gives every editor button the shared button classes', () => {
    const { container } = render(
      <DesktopProviderEditor
        mode="add-provider"
        provider="openai"
        existingModels={[]}
        hasDefaultModel
        currentDefaultModel="anthropic::old"
        onSaved={vi.fn()}
        onCancel={vi.fn()}
      />,
    );
    const buttons = container.querySelectorAll<HTMLElement>('#desktop-provider-editor button');
    expect(buttons.length).toBeGreaterThan(0);
    for (const button of buttons) {
      expect(button.classList.contains('btn')).toBe(true);
      expect(button.classList.contains('btn-sm')).toBe(true);
    }
  });

  it('does not show discovery before subscription sign-in', () => {
    render(
      <DesktopProviderEditor
        mode="reauthorize"
        provider="github_copilot"
        existingModels={[]}
        hasDefaultModel
        currentDefaultModel="anthropic::old"
        onSaved={vi.fn()}
        onCancel={vi.fn()}
      />,
    );
    expect(screen.queryByRole('button', { name: 'Show models' })).toBeNull();
  });

  it('disables controls while saving', async () => {
    const { apiFetch } = await import('@/api/client');
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(response(discovery()))
      .mockImplementationOnce(() => new Promise(() => {}));
    render(
      <DesktopProviderEditor
        mode="add-provider"
        provider="openai"
        existingModels={[]}
        hasDefaultModel
        currentDefaultModel="anthropic::old"
        onSaved={vi.fn()}
        onCancel={vi.fn()}
      />,
    );
    fireEvent.change(screen.getByLabelText('API key'), { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Show models' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Add provider' }));
    for (const control of [
      screen.getByLabelText('Model provider'),
      screen.getByLabelText('API key'),
      screen.getByRole('checkbox'),
      screen.getByRole('button', { name: 'Cancel' }),
    ]) {
      expect(control).toHaveProperty('disabled', true);
    }
  });

  it('shows adding feedback while a bulk-add save is in flight', async () => {
    const { apiFetch } = await import('@/api/client');
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(response(discovery()))
      .mockImplementationOnce(() => new Promise(() => {}));
    render(
      <DesktopProviderEditor
        mode="add-provider"
        provider="openai"
        existingModels={[]}
        hasDefaultModel
        currentDefaultModel="anthropic::old"
        onSaved={vi.fn()}
        onCancel={vi.fn()}
      />,
    );
    fireEvent.change(screen.getByLabelText('API key'), { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Show models' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Add provider' }));
    expect(screen.getByRole('status').textContent).toBe('Adding…');
    expect(screen.getByRole('button', { name: 'Adding…' })).toHaveProperty('disabled', true);
  });

  it.each([false, true])(
    'preserves the default during reauthorization (manual size: %s)',
    async (manual) => {
      const { apiFetch } = await import('@/api/client');
      vi.mocked(apiFetch)
        .mockResolvedValueOnce(
          response({
            models: [{ id: 'one', name: 'One', context_limit: manual ? null : 8192 }],
            needs_context_size: manual,
          }),
        )
        .mockResolvedValueOnce(
          response({ configured: true, provider: 'github_copilot', model: 'one', base_url: null }),
        );
      const onSaved = vi.fn();
      render(
        <DesktopProviderEditor
          mode="reauthorize"
          provider="github_copilot"
          existingModels={[savedModel]}
          hasDefaultModel
          currentDefaultModel="github_copilot::one"
          onSaved={onSaved}
          onCancel={vi.fn()}
        />,
      );
      fireEvent.click(screen.getByRole('button', { name: 'Complete sign in' }));
      if (manual) {
        await screen.findByLabelText('Context size');
        expect(onSaved).not.toHaveBeenCalled();
        expect(apiFetch).toHaveBeenCalledTimes(1);
      } else {
        await waitFor(() => expect(onSaved).toHaveBeenCalled());
        expect(JSON.parse(String(vi.mocked(apiFetch).mock.calls[1][1]?.body))).toMatchObject({
          set_default: false,
          model: 'one',
        });
        expect(onSaved.mock.calls[0][0].becameDefault).toBe(true);
      }
    },
  );

  it('hides the saved key hint when the server address changes', () => {
    render(
      <DesktopProviderEditor
        mode="edit-connection"
        provider="openai_compatible"
        providerState={{
          provider: 'openai_compatible',
          baseUrl: 'https://example.com',
          configured: true,
          connected: true,
          available: true,
          hasKey: true,
        }}
        existingModels={[]}
        hasDefaultModel
        currentDefaultModel="openai::old"
        onSaved={vi.fn()}
        onCancel={vi.fn()}
      />,
    );
    expect(screen.getByText('Leave empty to keep the saved API key.')).toBeTruthy();
    fireEvent.change(screen.getByLabelText('Server address'), {
      target: { value: 'https://other.example.com' },
    });
    expect(screen.queryByText('Leave empty to keep the saved API key.')).toBeNull();
  });

  it('clears a draft key before discovering models at a different address', async () => {
    const { apiFetch } = await import('@/api/client');
    vi.mocked(apiFetch).mockResolvedValue(response(discovery()));
    render(
      <DesktopProviderEditor
        mode="add-provider"
        provider="openai_compatible"
        existingModels={[]}
        hasDefaultModel
        currentDefaultModel="openai::old"
        onSaved={vi.fn()}
        onCancel={vi.fn()}
      />,
    );
    fireEvent.change(screen.getByLabelText('Server address'), {
      target: { value: 'https://server-a.example' },
    });
    fireEvent.change(screen.getByLabelText('API key'), { target: { value: 'secret' } });
    fireEvent.change(screen.getByLabelText('Server address'), {
      target: { value: 'https://server-b.example' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Show models' }));
    await waitFor(() => expect(apiFetch).toHaveBeenCalled());
    const [path, options] = vi.mocked(apiFetch).mock.calls[0];
    expect(path).toBe('/desktop/provider/test');
    expect(JSON.parse(String(options?.body))).not.toHaveProperty('api_key');
  });

  it.each(['add-model', 'reauthorize'] as const)(
    'keeps sign-in outside the connection form and demotes discovery in %s mode',
    async (mode) => {
      const { apiFetch } = await import('@/api/client');
      vi.mocked(apiFetch).mockResolvedValue(response({ detail: { code: 'unreachable' } }, false));
      const { container } = render(
        <DesktopProviderEditor
          mode={mode}
          provider="github_copilot"
          existingModels={[]}
          hasDefaultModel
          currentDefaultModel="openai::old"
          onSaved={vi.fn()}
          onCancel={vi.fn()}
        />,
      );
      const signIn = screen.getByRole('button', { name: 'Open sign-in prompt' });
      expect(
        container.querySelector('#desktop-settings-provider-connection')?.contains(signIn),
      ).toBe(false);
      fireEvent.click(signIn);
      expect((await screen.findByRole('button', { name: 'Show models' })).className).toBe(
        'btn btn-sm btn-secondary',
      );
    },
  );

  it('shows actionable credentials errors for servers without a key field', async () => {
    const { apiFetch } = await import('@/api/client');
    vi.mocked(apiFetch).mockResolvedValue(response({ detail: { code: 'credentials' } }, false));
    const { container } = render(
      <DesktopProviderEditor
        mode="add-provider"
        provider="ollama"
        existingModels={[]}
        hasDefaultModel
        currentDefaultModel="openai::old"
        onSaved={vi.fn()}
        onCancel={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Show models' }));
    const alert = await screen.findByRole('alert');
    expect(alert.id).toBe('desktop-settings-provider-error');
    expect(alert.textContent).toContain('Other compatible server');
    expect(container.querySelector('#desktop-settings-provider-key')).toBeNull();
  });

  it('clears the context size when a different model is selected', async () => {
    const { apiFetch } = await import('@/api/client');
    vi.mocked(apiFetch).mockResolvedValue(
      response({
        models: [
          { id: 'one', name: 'One', context_limit: null },
          { id: 'two', name: 'Two', context_limit: null },
        ],
        needs_context_size: true,
      }),
    );
    render(
      <DesktopProviderEditor
        mode="add-model"
        provider="openai"
        initialDestination={{ provider: 'openai', base_url: null, has_key: true }}
        existingModels={[]}
        hasDefaultModel
        currentDefaultModel="anthropic::old"
        onSaved={vi.fn()}
        onCancel={vi.fn()}
      />,
    );
    const select = await screen.findByLabelText('Model');
    fireEvent.click(select);
    fireEvent.change(screen.getByPlaceholderText('Search models...'), { target: { value: 'One' } });
    fireEvent.click(screen.getByTitle('one'));
    fireEvent.change(screen.getByLabelText('Context size'), { target: { value: '8192' } });
    fireEvent.click(select);
    fireEvent.change(screen.getByPlaceholderText('Search models...'), { target: { value: 'Two' } });
    fireEvent.click(screen.getByTitle('two'));
    expect(screen.getByLabelText('Context size')).toHaveProperty('value', '');
  });

  it('saves a selected model with a manual context size', async () => {
    const { apiFetch } = await import('@/api/client');
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(
        response({
          models: [{ id: 'custom', name: 'Custom', context_limit: null }],
          needs_context_size: true,
        }),
      )
      .mockResolvedValueOnce(
        response({ configured: true, provider: 'openai', model: 'custom', base_url: null }),
      );
    const onSaved = vi.fn();
    render(
      <DesktopProviderEditor
        mode="add-model"
        provider="openai"
        initialDestination={{ provider: 'openai', base_url: null, has_key: true }}
        existingModels={[]}
        hasDefaultModel
        currentDefaultModel="anthropic::old"
        onSaved={onSaved}
        onCancel={vi.fn()}
      />,
    );
    expect(
      await screen.findByRole('heading', { name: 'Set context size for OpenAI' }),
    ).toBeTruthy();
    fireEvent.change(await screen.findByLabelText('Context size'), { target: { value: '8192' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save model' }));
    await waitFor(() => expect(onSaved).toHaveBeenCalled());
    expect(JSON.parse(String(vi.mocked(apiFetch).mock.calls[1][1]?.body))).toMatchObject({
      model: 'custom',
      context_limit: 8192,
      set_default: false,
    });
  });
});
