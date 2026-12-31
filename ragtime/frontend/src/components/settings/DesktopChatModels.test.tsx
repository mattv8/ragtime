import { useState } from 'react';
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { AvailableModelsResponse } from '@/types';
import { DesktopChatModels } from './DesktopChatModels';
import {
  createPreferenceSaveQueue,
  parseDesktopCatalog,
  savePreferencesNow,
  enqueuePreferenceSave,
  publishCatalogToQueue,
  runSerializedCatalogMutation,
  type CatalogData,
} from './desktopModelPreferences';

vi.mock('@/api/client', () => ({ apiFetch: vi.fn() }));
vi.mock('@/components/ModelSelector', () => ({
  ModelSelector: ({
    models,
    selectedModelId,
    onModelChange,
    getModelSelectionKey,
    triggerId,
    ariaLabelledBy,
  }: {
    models: { id: string; provider: string; name: string }[];
    selectedModelId: string;
    onModelChange: (id: string) => void;
    getModelSelectionKey: (model: { id: string; provider: string; name: string }) => string;
    triggerId: string;
    ariaLabelledBy: string;
  }) => (
    <select
      id={triggerId}
      aria-labelledby={ariaLabelledBy}
      value={selectedModelId}
      onChange={(event) => onModelChange(event.target.value)}
    >
      <option value="">Select</option>
      {models.map((model) => (
        <option key={getModelSelectionKey(model)} value={getModelSelectionKey(model)}>
          {model.name}
        </option>
      ))}
    </select>
  ),
}));

import { apiFetch } from '@/api/client';
const fetchMock = vi.mocked(apiFetch);
const payload = {
  models: [
    {
      provider: 'openai',
      id: 'same',
      name: 'Alpha',
      group: 'Group',
      model_provider_label: 'OpenAI',
      display_name: 'Alpha display',
      selector_label: 'Alpha selector',
      is_latest: true,
      context_limit: 8192,
    },
    {
      provider: 'anthropic',
      id: 'same',
      name: 'Beta',
      selector_label: 'Beta selector',
      context_limit: 272000,
    },
  ],
  default_model: 'openai::same',
  allowed_models: ['openai::same', 'anthropic::same'],
  current_model: null,
  allowed_openapi_models: [],
  provider_states: [],
} as AvailableModelsResponse;
const catalog = () => parseDesktopCatalog(payload);
const response = (data = payload) => ({ ok: true, json: async () => data }) as Response;
function Harness({ initial = catalog() }: { initial?: CatalogData }) {
  const [value, setValue] = useState(initial);
  return <DesktopChatModels catalog={value} onCatalogUpdated={setValue} onChanged={() => {}} />;
}
function checkbox(id: string): HTMLInputElement {
  return within(document.querySelector(`[data-model-id="${id}"]`) as HTMLElement).getByRole(
    'checkbox',
  ) as HTMLInputElement;
}
afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.resetAllMocks();
});

describe('desktop preferences', () => {
  it('preserves presentation and raw ids and rejects invalid catalogs', () => {
    const parsed = catalog();
    expect(parsed.models[0]).toMatchObject(payload.models[0]);
    const prefixed = {
      ...payload,
      models: [{ ...payload.models[0], id: 'openai::same' }],
      default_model: 'openai::openai::same',
      allowed_models: ['openai::openai::same'],
    };
    expect(parseDesktopCatalog(prefixed).models[0].id).toBe('openai::same');
    expect(() => parseDesktopCatalog({ ...payload, allowed_models: [] })).toThrow();
    expect(() =>
      parseDesktopCatalog({ ...payload, models: [payload.models[0], payload.models[0]] }),
    ).toThrow();
    expect(() => parseDesktopCatalog({ ...payload, allowed_models: ['unknown::model'] })).toThrow();
    expect(() =>
      parseDesktopCatalog({
        ...payload,
        models: [
          { ...payload.models[0], provider: 'invalid' as (typeof payload.models)[0]['provider'] },
        ],
      }),
    ).toThrow();
  });

  it('serializes and coalesces queued changes and settles superseded awaiters', async () => {
    let finish!: (response: Response) => void;
    fetchMock
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            finish = resolve;
          }),
      )
      .mockResolvedValue(response());
    const queue = createPreferenceSaveQueue();
    enqueuePreferenceSave(
      queue,
      { defaultModel: 'openai::same', allowed: payload.allowed_models },
      vi.fn(),
    );
    const superseded = savePreferencesNow(
      queue,
      { defaultModel: 'openai::same', allowed: payload.allowed_models },
      vi.fn(),
    );
    const rejected = expect(superseded).rejects.toThrow('superseded');
    enqueuePreferenceSave(
      queue,
      { defaultModel: 'anthropic::same', allowed: payload.allowed_models },
      vi.fn(),
    );
    finish(response());
    await rejected;
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));
    expect(JSON.parse(String(fetchMock.mock.calls[1][1]?.body)).default_model).toBe(
      'anthropic::same',
    );
  });
});

describe('DesktopChatModels', () => {
  it('disables configuration during refresh', () => {
    render(
      <DesktopChatModels
        catalog={catalog()}
        onCatalogUpdated={vi.fn()}
        onChanged={vi.fn()}
        refreshBusy
      />,
    );
    expect((screen.getByText('Configure chat models') as HTMLButtonElement).disabled).toBe(true);
  });

  it('preserves newly auto-shown models in an open draft', () => {
    const initial = catalog();
    const props = { onCatalogUpdated: vi.fn(), onChanged: vi.fn() };
    const view = render(<DesktopChatModels {...props} catalog={initial} />);
    fireEvent.click(screen.getByText('Configure chat models'));
    fireEvent.click(checkbox('anthropic::same'));
    const added = { ...initial.models[0], id: 'new', name: 'New' };
    view.rerender(
      <DesktopChatModels
        {...props}
        catalog={{
          ...initial,
          models: [...initial.models, added],
          allowed: [...initial.allowed, 'openai::new'],
        }}
      />,
    );
    expect(checkbox('openai::new').checked).toBe(true);
    expect(checkbox('anthropic::same').checked).toBe(false);
  });
  it('initializes the draft from exact scoped ids', () => {
    const initial = catalog();
    initial.models = [
      { ...initial.models[0], provider: 'openai_compatible', id: 'vendor/foo', name: 'Vendor' },
      { ...initial.models[0], provider: 'openai_compatible', id: 'other/foo', name: 'Other' },
    ];
    initial.allowed = ['openai_compatible::vendor/foo'];
    initial.defaultModel = initial.allowed[0];
    render(<Harness initial={initial} />);
    fireEvent.click(screen.getByText('Configure chat models'));
    expect(checkbox('openai_compatible::vendor/foo').checked).toBe(true);
    expect(checkbox('openai_compatible::other/foo').checked).toBe(false);
  });

  it('reconciles an open draft when catalog models disappear without losing toggles', () => {
    const initial = catalog();
    const view = render(
      <DesktopChatModels catalog={initial} onCatalogUpdated={vi.fn()} onChanged={vi.fn()} />,
    );
    fireEvent.click(screen.getByText('Configure chat models'));
    fireEvent.click(checkbox('openai::same'));
    view.rerender(
      <DesktopChatModels
        catalog={{ ...initial, models: initial.models.slice(0, 1) }}
        onCatalogUpdated={vi.fn()}
        onChanged={vi.fn()}
      />,
    );
    expect(checkbox('openai::same').checked).toBe(false);
    expect(screen.getByText('0 of 1 selected')).toBeTruthy();
  });

  it('dismisses an in-flight save and reflects its later commit', async () => {
    let finish!: (response: Response) => void;
    fetchMock.mockImplementation(
      () =>
        new Promise((resolve) => {
          finish = resolve;
        }),
    );
    const onChanged = vi.fn();
    function Stateful() {
      const [value, setValue] = useState(catalog());
      return (
        <DesktopChatModels catalog={value} onCatalogUpdated={setValue} onChanged={onChanged} />
      );
    }
    render(<Stateful />);
    fireEvent.click(screen.getByText('Configure chat models'));
    fireEvent.click(screen.getByText('Save Filter'));
    expect(screen.getByText('Saving...')).toBeTruthy();
    fireEvent.click(screen.getByText('Cancel'));
    expect(fetchMock.mock.calls[0][1]?.signal?.aborted).toBe(false);
    expect(screen.queryByRole('dialog')).toBeNull();
    finish(
      response({
        ...payload,
        default_model: 'anthropic::same',
        allowed_models: ['anthropic::same'],
      }),
    );
    await waitFor(() => expect(onChanged).toHaveBeenCalledTimes(1));
    await waitFor(() =>
      expect((screen.getByLabelText('Default chat model') as HTMLSelectElement).value).toBe(
        'anthropic::same',
      ),
    );
    fireEvent.click(screen.getByText('Configure chat models'));
    expect(screen.getByText('Save Filter')).toBeTruthy();
    await waitFor(() => expect(screen.queryByRole('alert')).toBeNull());
  });

  it('reconciles after a dismissed save times out', async () => {
    vi.useFakeTimers();
    fetchMock.mockReturnValue(new Promise(() => {}));
    const reconcile = vi.fn();
    render(
      <DesktopChatModels
        catalog={catalog()}
        onCatalogUpdated={vi.fn()}
        onChanged={vi.fn()}
        onReconcileCatalog={reconcile}
      />,
    );
    fireEvent.click(screen.getByText('Configure chat models'));
    fireEvent.click(screen.getByText('Save Filter'));
    fireEvent.click(screen.getByText('Cancel'));
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(reconcile).not.toHaveBeenCalled();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(20_000);
    });
    expect(reconcile).toHaveBeenCalledOnce();
  });

  it('shows fresh rows and an error when a queued default vanished during refresh', async () => {
    const queue = createPreferenceSaveQueue();
    const initial = catalog();
    const refreshed = { ...initial, models: initial.models.slice(0, 1), allowed: ['openai::same'] };
    let release!: () => void;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    function Stateful() {
      const [value, setValue] = useState(initial);
      return (
        <DesktopChatModels
          catalog={value}
          onCatalogUpdated={setValue}
          onChanged={vi.fn()}
          preferencesQueue={queue}
        />
      );
    }
    render(<Stateful />);
    const refresh = runSerializedCatalogMutation(queue, async () => {
      await gate;
      publishCatalogToQueue(queue, refreshed, { notifySubscriber: true });
    });
    fireEvent.change(screen.getByLabelText('Default chat model'), {
      target: { value: 'anthropic::same' },
    });
    await act(async () => {
      release();
      await refresh;
    });
    expect((await screen.findByRole('alert')).textContent).toContain('no longer available');
    expect(screen.queryByRole('option', { name: 'Beta' })).toBeNull();
    expect((screen.getByLabelText('Default chat model') as HTMLSelectElement).value).toBe(
      'openai::same',
    );
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('recovers from no default and saves the chosen model', async () => {
    const initial = { ...catalog(), defaultModel: null, allowed: [] };
    fetchMock.mockResolvedValue(
      response({
        ...payload,
        default_model: 'anthropic::same',
        allowed_models: ['anthropic::same'],
      }),
    );
    render(<Harness initial={initial} />);
    const select = screen.getByLabelText('Default chat model') as HTMLSelectElement;
    expect(select.options.length).toBe(3);
    expect((screen.getByText('Configure chat models') as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getByText('Choose a default model first.')).toBeTruthy();
    fireEvent.change(select, { target: { value: 'anthropic::same' } });
    expect((screen.getByText('Configure chat models') as HTMLButtonElement).disabled).toBe(false);
    expect(JSON.parse(String(fetchMock.mock.calls[0][1]?.body))).toEqual({
      default_model: 'anthropic::same',
    });
    await waitFor(() =>
      expect(screen.getByRole('status').textContent).toBe('Default model saved.'),
    );
  });

  it('rolls back a failed optimistic default change', async () => {
    fetchMock.mockResolvedValue({ ok: false } as Response);
    render(<Harness />);
    fireEvent.change(screen.getByLabelText('Default chat model'), {
      target: { value: 'anthropic::same' },
    });
    await screen.findByRole('alert');
    expect((screen.getByLabelText('Default chat model') as HTMLSelectElement).value).toBe(
      'openai::same',
    );
  });

  it('filters scoped models, prevents empty saves, and promotes the remaining default', async () => {
    fetchMock.mockResolvedValue(
      response({
        ...payload,
        default_model: 'anthropic::same',
        allowed_models: ['anthropic::same'],
      }),
    );
    const view = render(<Harness />);
    fireEvent.click(screen.getByText('Configure chat models'));
    const dialog = screen.getByRole('dialog');
    expect(view.container.contains(dialog)).toBe(false);
    expect(screen.getByText('8K context')).toBeTruthy();
    expect(screen.getByText('272K context')).toBeTruthy();
    expect(checkbox('openai::same').checked && checkbox('anthropic::same').checked).toBe(true);
    fireEvent.change(screen.getByLabelText('Filter models'), { target: { value: 'alpha' } });
    fireEvent.click(screen.getByText('Deselect 1 shown'));
    expect(
      screen.getByText('Beta selector will become the default model when you save.'),
    ).toBeTruthy();
    fireEvent.click(screen.getByText('Select 1 shown'));
    fireEvent.change(screen.getByLabelText('Filter models'), { target: { value: '' } });
    fireEvent.click(screen.getByText('Deselect all'));
    expect((screen.getByText('Save Filter') as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(checkbox('anthropic::same'));
    fireEvent.click(screen.getByText('Save Filter'));
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull());
    expect(JSON.parse(String(fetchMock.mock.calls[0][1]?.body))).toEqual({
      default_model: 'anthropic::same',
      allowed_models: ['anthropic::same'],
      known_models: ['openai::same', 'anthropic::same'],
    });
  });

  it('keeps the modal draft on failed save', async () => {
    fetchMock.mockResolvedValue({ ok: false } as Response);
    render(<Harness />);
    fireEvent.click(screen.getByText('Configure chat models'));
    fireEvent.click(checkbox('openai::same'));
    fireEvent.click(screen.getByText('Save Filter'));
    expect((await screen.findByRole('alert')).textContent).toContain(
      'Preferences could not be saved',
    );
    expect(screen.getByRole('dialog')).toBeTruthy();
    expect(checkbox('openai::same').checked).toBe(false);
    expect(checkbox('anthropic::same').checked).toBe(true);
  });
});
