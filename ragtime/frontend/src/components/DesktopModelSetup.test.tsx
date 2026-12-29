import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { apiFetch } from '@/api/client';
import { DesktopModelSetup } from './DesktopModelSetup';

vi.mock('@/api/client', () => ({ apiFetch: vi.fn() }));

const request = vi.mocked(apiFetch);
const models = [
  { id: 'one', name: 'Model One', context_limit: null },
  { id: 'two', name: 'Model Two', context_limit: 8192 },
];
const button = (name: string) => screen.getByRole('button', { name });
const choose = (name: RegExp) => fireEvent.click(screen.getByRole('radio', { name }));
const check = () => fireEvent.click(button('Show models'));
const body = (index: number) => JSON.parse(String(request.mock.calls[index][1]?.body));
const failure = (code: string) =>
  Response.json({ detail: { code, message: 'test-secret' } }, { status: 502 });
const edit = (label: RegExp, value: string) =>
  fireEvent.change(screen.getByLabelText(label), { target: { value } });

afterEach(() => {
  cleanup();
  request.mockReset();
});

describe('DesktopModelSetup', () => {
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
    expect((screen.getByRole('radio', { name: /Other/ }) as HTMLInputElement).checked).toBe(true);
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
    expect((await screen.findByRole<HTMLSelectElement>('combobox')).value).toBe('one');
    expect(screen.getByRole('status').textContent).toMatch(/1 model found.*Save/);
    check();
    expect((await screen.findByRole<HTMLSelectElement>('combobox')).value).toBe('');
    expect(screen.getByRole('status').textContent).toMatch(/2 models found.*Choose/);
  });
  it('keeps keyboard navigation in order from initial provider through model selection', async () => {
    const user = userEvent.setup();
    request.mockResolvedValueOnce(Response.json({ models }));
    render(<DesktopModelSetup onConnected={vi.fn()} />);
    const radios = screen.getAllByRole<HTMLInputElement>('radio');
    expect(radios.map((r) => r.value)).toEqual([
      'openai',
      'anthropic',
      'ollama',
      'openai_compatible',
    ]);
    expect(
      radios.every(
        (r) => document.getElementById(r.getAttribute('aria-describedby')!)?.textContent,
      ),
    ).toBe(true);
    expect(document.activeElement).toBe(radios[0]);
    expect(radios[0].checked).toBe(true);
    await user.tab();
    expect(document.activeElement).toBe(screen.getByLabelText('API key'));
    await user.keyboard('synthetic{Enter}');
    const select = await screen.findByRole('combobox');
    expect(document.activeElement).toBe(select);
    edit(/^Model$/, 'two');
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
    await screen.findByRole('option', { name: 'Model Two' });
    expect(request).toHaveBeenCalledWith(
      '/desktop/provider/test',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify(local),
      }),
    );
    fireEvent.click(button('Save'));
    expect(request).toHaveBeenCalledTimes(1);
    edit(/^Model$/, 'two');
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
    expect(screen.queryByRole('combobox')).toBeNull();
    edit(/^API key/, 'another-secret');
    fireEvent.click(screen.getByRole('radio', { name: /Ollama/ }));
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
    await screen.findByRole('combobox');
    expect(JSON.parse(String(request.mock.calls[0][1]?.body))).not.toHaveProperty('api_key');
    edit(/^API key/, 'test-secret');
    expect(screen.queryByRole('combobox')).toBeNull();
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
      render(<DesktopModelSetup context="settings" initial={initial} onConnected={vi.fn()} />);
      expect(screen.queryByLabelText(/address/)).toBeNull();
      check();
      expect((await screen.findByRole<HTMLSelectElement>('combobox')).value).toBe('two');
      expect(body(0)).toEqual({ provider });
      fireEvent.click(button('Save'));
      await waitFor(() => expect(document.activeElement?.id).toBe('desktop-provider-saved'));
      expect(document.activeElement?.textContent).toContain('Model Two');
      expect(document.activeElement?.closest('[role=status]')).toBeNull();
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
    expect((await screen.findByRole<HTMLSelectElement>('combobox')).value).toBe('one');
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
    expect(document.activeElement).toBe(move);
    fireEvent.click(move);
    expect(document.activeElement).toBe(screen.getByLabelText('API key'));
    check();
    await screen.findByRole('combobox');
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
    await screen.findByRole('combobox');
    expect(screen.queryByLabelText(/Context size/)).toBeNull();
    edit(/^Model$/, 'one');
    for (const value of ['', '1023', '10000001', '32k', '1,2,34']) {
      edit(/Context size/, value);
      fireEvent.click(button('Save'));
      expect(document.activeElement).toBe(screen.getByLabelText(/Context size/));
      expect(document.activeElement?.getAttribute('aria-invalid')).toBe('true');
      expect(request).toHaveBeenCalledTimes(1);
    }
    edit(/Context size/, '8,192');
    edit(/^Model$/, 'two');
    expect(screen.queryByLabelText(/Context size/)).toBeNull();
    edit(/^Model$/, 'one');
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
      fireEvent.click(await screen.findByRole('button', { name: 'Save' }));
      const alert = await screen.findByRole('alert');
      expect(alert.textContent).not.toContain('test-secret');
      if (code === 'model_unavailable') {
        expect(alert.textContent).toContain('Model Two');
        expect(screen.getByRole<HTMLSelectElement>('combobox').value).toBe('one');
      } else if (code === 'settings_changed') {
        expect(alert.textContent).toMatch(/Not saved.*Select Save/);
      } else {
        expect(document.activeElement).toBe(screen.getByLabelText(/Context size/));
      }
    },
  );
});
