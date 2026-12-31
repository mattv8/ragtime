import { act, renderHook } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { apiFetch } from '@/api/client';
import {
  parseContextSize,
  useDesktopProviderConnection,
  validateEndpoint,
} from './desktopProviderConnection';

vi.mock('@/api/client', () => ({ apiFetch: vi.fn() }));

describe('desktop provider connection', () => {
  beforeEach(() => {
    vi.mocked(apiFetch).mockReset();
  });

  it('validates endpoints and context sizes', () => {
    expect(validateEndpoint('ollama', 'https://remote.example')).toBeNull();
    expect(validateEndpoint('openai_compatible', 'http://localhost:1234')).toBe('local');
    expect(validateEndpoint('openai_compatible', 'https://user:secret@example.com')).toBeNull();
    expect(parseContextSize('8,192')).toBe(8192);
    expect(parseContextSize('100')).toBeNull();
  });

  it('reports the updated missing-context count after saving a model', async () => {
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(
        Response.json({
          models: [{ id: 'custom', name: 'Custom', context_limit: null }],
          needs_context_size: true,
        }),
      )
      .mockResolvedValueOnce(
        Response.json({ configured: true, provider: 'openai', model: 'custom' }),
      );
    const onSaved = vi.fn();
    const { result } = renderHook(() =>
      useDesktopProviderConnection({
        initialProvider: 'openai',
        hasSavedKey: true,
        actionLabel: 'Save model',
        onSaved,
      }),
    );
    await act(async () => {
      await result.current.discoverModels();
    });
    act(() => {
      result.current.setSize('8192');
    });
    await act(async () => {
      await result.current.saveModel();
    });
    expect(onSaved).toHaveBeenCalledWith(expect.objectContaining({ missingContextCount: 0 }));
  });

  it('uses a saved key and omits set_default for default saves', async () => {
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(
        Response.json({
          models: [{ id: 'one', name: 'One', context_limit: 8192 }],
          needs_context_size: false,
        }),
      )
      .mockResolvedValueOnce(Response.json({ configured: true, provider: 'openai', model: 'one' }));
    const onSaved = vi.fn();
    const { result } = renderHook(() =>
      useDesktopProviderConnection({
        initial: { provider: 'openai', base_url: null, has_key: true },
        actionLabel: 'Connect',
        onSaved,
      }),
    );
    await act(async () => {
      await result.current.discoverModels();
    });
    await act(async () => {
      await result.current.saveModel();
    });
    const body = JSON.parse(String(vi.mocked(apiFetch).mock.calls[1][1]?.body));
    expect(body).not.toHaveProperty('set_default');
    expect(body).not.toHaveProperty('api_key');
    expect(onSaved).toHaveBeenCalledWith(expect.objectContaining({ setDefault: true }));
  });

  it('sends set_default false and a model override', async () => {
    vi.mocked(apiFetch).mockResolvedValue(
      Response.json({ configured: true, provider: 'openai', model: 'other' }),
    );
    const { result } = renderHook(() =>
      useDesktopProviderConnection({
        initialProvider: 'openai',
        hasSavedKey: true,
        actionLabel: 'Save',
      }),
    );
    await act(async () => {
      await result.current.saveModel({
        setDefault: false,
        modelOverride: 'other',
      });
    });
    expect(JSON.parse(String(vi.mocked(apiFetch).mock.calls[0][1]?.body))).toMatchObject({
      model: 'other',
      set_default: false,
    });
  });

  it('bulk saves without a model or context and reports the server anchor and missing count', async () => {
    const models = [
      { id: 'missing', name: 'Missing', context_limit: null },
      { id: 'ready', name: 'Ready', context_limit: 8192 },
      { id: 'zero', name: 'Zero', context_limit: 0 },
    ];
    const destination = { configured: true, provider: 'openai', model: 'ready' };
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(Response.json({ models, needs_context_size: true }))
      .mockResolvedValueOnce(Response.json(destination));
    const onSaved = vi.fn();
    const { result } = renderHook(() =>
      useDesktopProviderConnection({
        initialProvider: 'openai',
        hasSavedKey: true,
        actionLabel: 'Save',
        onSaved,
      }),
    );
    expect(result.current.readyModelCount).toBe(0);
    expect(result.current.missingContextCount).toBe(0);
    await act(async () => {
      await result.current.discoverModels();
    });
    expect(result.current.readyModelCount).toBe(1);
    expect(result.current.missingContextCount).toBe(2);
    act(() => result.current.setModel('missing'));
    await act(async () => {
      await result.current.saveModel({ omitModel: true, setDefault: false });
    });
    const body = JSON.parse(String(vi.mocked(apiFetch).mock.calls[1][1]?.body));
    expect(body).toMatchObject({ provider: 'openai', set_default: false });
    expect(body).not.toHaveProperty('model');
    expect(body).not.toHaveProperty('context_limit');
    expect(onSaved).toHaveBeenCalledWith({
      displayName: 'Ready',
      destination,
      setDefault: false,
      missingContextCount: 2,
    });
    expect(result.current.error).toBeUndefined();
  });

  it('rejects bulk save responses without an anchor model', async () => {
    vi.mocked(apiFetch).mockResolvedValue(Response.json({ configured: true, provider: 'openai' }));
    const onSaved = vi.fn();
    const { result } = renderHook(() =>
      useDesktopProviderConnection({
        initialProvider: 'openai',
        hasSavedKey: true,
        actionLabel: 'Save',
        onSaved,
      }),
    );
    await act(async () => {
      await result.current.saveModel({ omitModel: true, setDefault: false });
    });
    expect(onSaved).not.toHaveBeenCalled();
    expect(result.current.error).toBeDefined();
  });

  it('counts every Ollama model as ready and preserves presentation metadata', async () => {
    const model = {
      id: 'one',
      name: 'One',
      context_limit: null,
      provider: 'ollama',
      group: 'family',
      model_provider: 'maker',
      model_provider_label: 'Maker',
      model_family: 'Family',
      display_name: 'Display',
      selector_label: 'Selector',
      host_provider_label: 'Host',
      model_variant: 'Variant',
      freshness_rank: 1,
      is_latest: true,
    };
    vi.mocked(apiFetch).mockResolvedValue(
      Response.json({
        models: [model, { id: 'two', name: 'Two', context_limit: 0 }],
        needs_context_size: true,
      }),
    );
    const { result } = renderHook(() =>
      useDesktopProviderConnection({
        initialProvider: 'ollama',
        initialUrl: 'http://127.0.0.1:11434',
        actionLabel: 'Save',
      }),
    );
    await act(async () => {
      await result.current.discoverModels();
    });
    expect(result.current.readyModelCount).toBe(2);
    expect(result.current.missingContextCount).toBe(0);
    expect(result.current.list?.models[0]).toEqual(model);
  });

  it('reports a committed save after reset and unmount without aborting it', async () => {
    let resolve!: (response: Response) => void;
    vi.mocked(apiFetch).mockImplementation(
      () => new Promise<Response>((resolveResponse) => (resolve = resolveResponse)),
    );
    const onSaved = vi.fn();
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => {});
    const { result, unmount } = renderHook(() =>
      useDesktopProviderConnection({
        initialProvider: 'openai',
        hasSavedKey: true,
        actionLabel: 'Save',
        onSaved,
      }),
    );
    let pending!: Promise<void>;
    act(() => {
      pending = result.current.saveModel({ modelOverride: 'one' });
    });
    expect(vi.mocked(apiFetch).mock.calls[0][1]?.signal).toBeUndefined();
    act(() => result.current.resetResults());
    expect(result.current.pending).toBe('save');
    unmount();
    const destination = { configured: true, provider: 'openai', model: 'one' };
    await act(async () => {
      resolve(Response.json(destination));
      await pending;
    });
    expect(onSaved).toHaveBeenCalledWith({
      displayName: 'one',
      destination,
      setDefault: true,
      missingContextCount: 0,
    });
    expect(consoleError).not.toHaveBeenCalled();
    consoleError.mockRestore();
  });

  it('clears draft keys and scopes saved keys to the saved endpoint', () => {
    const { result } = renderHook(() =>
      useDesktopProviderConnection({
        initialProvider: 'openai_compatible',
        initialUrl: 'https://server-a.example/',
        savedBaseUrl: ' https://server-a.example ',
        hasSavedKey: true,
        actionLabel: 'Save',
      }),
    );
    expect(result.current.hasKey).toBe(true);
    act(() => result.current.setKey('draft-secret'));
    act(() => result.current.changeEndpoint('openai_compatible', 'https://server-b.example'));
    expect(result.current.key).toBe('');
    expect(result.current.hasKey).toBe(false);
  });

  it('preserves the draft key when switching to OpenAI', () => {
    const { result } = renderHook(() =>
      useDesktopProviderConnection({ initialProvider: 'openai_compatible', actionLabel: 'Save' }),
    );
    act(() => result.current.setKey('draft-secret'));
    act(() => result.current.switchToOpenAi());
    expect(result.current.provider).toBe('openai');
    expect(result.current.key).toBe('draft-secret');
  });

  it('refreshes the list after an unavailable model', async () => {
    const discovery = {
      models: [{ id: 'one', name: 'One', context_limit: 8192 }],
      needs_context_size: false,
    };
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(Response.json(discovery))
      .mockResolvedValueOnce(
        Response.json({ detail: { code: 'model_unavailable' } }, { status: 400 }),
      )
      .mockResolvedValueOnce(Response.json(discovery));
    const { result } = renderHook(() =>
      useDesktopProviderConnection({
        initialProvider: 'openai',
        hasSavedKey: true,
        actionLabel: 'Save',
      }),
    );
    await act(async () => {
      await result.current.discoverModels();
    });
    await act(async () => {
      await result.current.saveModel();
    });
    expect(vi.mocked(apiFetch)).toHaveBeenCalledTimes(3);
    expect(result.current.list).toEqual(discovery);
    expect(result.current.error?.target).toBe('model');
  });

  it('aborts a pending check when a sign-in prompt opens', async () => {
    let signal: AbortSignal | undefined;
    vi.mocked(apiFetch).mockImplementation((_url, init) => {
      signal = init?.signal as AbortSignal;
      return new Promise((_resolve, reject) =>
        signal?.addEventListener('abort', () => reject(new Error('cancelled'))),
      );
    });
    const { result } = renderHook(() =>
      useDesktopProviderConnection({
        initialProvider: 'github_copilot',
        actionLabel: 'Save',
      }),
    );
    act(() => result.current.handleSignInReadiness({ provider: 'github_copilot', ready: true }));
    let pending!: Promise<void>;
    act(() => {
      pending = result.current.discoverModels();
    });
    act(() => result.current.handleAuthPromptChange(true));
    await act(async () => {
      await pending;
    });
    expect(signal?.aborted).toBe(true);
    expect(result.current.error).toBeUndefined();
    expect(result.current.pending).toBeNull();
  });

  it('ignores readiness from a different provider', () => {
    const onSignInNotReady = vi.fn();
    const { result } = renderHook(() =>
      useDesktopProviderConnection({
        initialProvider: 'github_copilot',
        actionLabel: 'Save',
        onSignInNotReady,
      }),
    );
    act(() => result.current.handleSignInReadiness({ provider: 'github_copilot', ready: true }));
    act(() => result.current.handleSignInReadiness({ provider: 'claude_code', ready: false }));
    expect(result.current.subscriptionReady).toBe(true);
    expect(onSignInNotReady).not.toHaveBeenCalled();
  });
});
