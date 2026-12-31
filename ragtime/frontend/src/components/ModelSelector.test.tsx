import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { ModelSelector } from './ModelSelector';

const models = [
  { id: 'openai::gpt-5', name: 'GPT-5', provider: 'openai' },
  { id: 'anthropic::claude-sonnet-4', name: 'Claude Sonnet 4', provider: 'anthropic' },
];

function rect({
  left,
  top,
  width,
  height,
}: {
  left: number;
  top: number;
  width: number;
  height: number;
}) {
  return {
    x: left,
    y: top,
    left,
    top,
    width,
    height,
    right: left + width,
    bottom: top + height,
    toJSON: () => ({}),
  } as DOMRect;
}

function setViewport(width: number, height: number) {
  Object.defineProperty(window, 'innerWidth', { configurable: true, value: width });
  Object.defineProperty(window, 'innerHeight', { configurable: true, value: height });
}

const rectSpy = vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect');

function renderSelector(placement?: 'bottom-start' | 'top-end') {
  return render(
    <ModelSelector
      models={models}
      selectedModelId="openai::gpt-5"
      onModelChange={vi.fn()}
      placement={placement}
    />,
  );
}

describe('ModelSelector placement', () => {
  afterEach(() => {
    cleanup();
    rectSpy.mockReset();
  });

  it('opens below and start-aligned by default', () => {
    setViewport(500, 500);
    rectSpy.mockImplementation(function (this: HTMLElement) {
      return this.classList.contains('model-selector-dropdown')
        ? rect({ left: 0, top: 0, width: 180, height: 160 })
        : rect({ left: 20, top: 20, width: 120, height: 28 });
    });
    renderSelector();

    fireEvent.click(screen.getByRole('button', { name: /openai gpt-5/i }));

    const dropdown = document.querySelector('.model-selector-dropdown') as HTMLElement;
    expect(dropdown.style.left).toBe('20px');
    expect(dropdown.style.top).toBe('48px');
  });

  it('opens above and end-aligned in top-end mode', () => {
    setViewport(500, 500);
    rectSpy.mockImplementation(function (this: HTMLElement) {
      return this.classList.contains('model-selector-dropdown')
        ? rect({ left: 0, top: 0, width: 180, height: 160 })
        : rect({ left: 360, top: 400, width: 120, height: 28 });
    });
    renderSelector('top-end');

    fireEvent.click(screen.getByRole('button', { name: /openai gpt-5/i }));

    const dropdown = document.querySelector('.model-selector-dropdown') as HTMLElement;
    expect(dropdown.style.left).toBe('300px');
    expect(dropdown.style.top).toBe('240px');
  });

  it('flips top-end to below and clamps it inside a narrow viewport', () => {
    setViewport(200, 250);
    rectSpy.mockImplementation(function (this: HTMLElement) {
      return this.classList.contains('model-selector-dropdown')
        ? rect({ left: 0, top: 0, width: 180, height: 160 })
        : rect({ left: 150, top: 10, width: 42, height: 28 });
    });
    renderSelector('top-end');

    fireEvent.click(screen.getByRole('button', { name: /openai gpt-5/i }));

    const dropdown = document.querySelector('.model-selector-dropdown') as HTMLElement;
    expect(dropdown.style.left).toBe('12px');
    expect(dropdown.style.top).toBe('38px');
    expect(dropdown.style.maxHeight).toBe('204px');
  });

  it('repositions after search changes the root menu size and focuses search', async () => {
    setViewport(500, 300);
    rectSpy.mockImplementation(function (this: HTMLElement) {
      if (this.classList.contains('model-selector-dropdown')) {
        const hasSearch = !!document.querySelector<HTMLInputElement>('.model-selector-search-input')
          ?.value;
        return rect({ left: 0, top: 0, width: 180, height: hasSearch ? 80 : 220 });
      }
      return rect({ left: 100, top: 100, width: 120, height: 28 });
    });
    renderSelector('top-end');

    fireEvent.click(screen.getByRole('button', { name: /openai gpt-5/i }));
    const search = screen.getByLabelText('Filter models');
    await waitFor(() => expect(document.activeElement).toBe(search));
    expect((document.querySelector('.model-selector-dropdown') as HTMLElement).style.top).toBe(
      '128px',
    );

    fireEvent.change(search, { target: { value: 'gpt' } });
    expect((document.querySelector('.model-selector-dropdown') as HTMLElement).style.top).toBe(
      '20px',
    );
  });

  it('retains Escape and outside-click dismissal', () => {
    setViewport(500, 500);
    rectSpy.mockImplementation(function (this: HTMLElement) {
      return this.classList.contains('model-selector-dropdown')
        ? rect({ left: 0, top: 0, width: 180, height: 160 })
        : rect({ left: 20, top: 20, width: 120, height: 28 });
    });
    renderSelector();

    fireEvent.click(screen.getByRole('button', { name: /openai gpt-5/i }));
    fireEvent.keyDown(screen.getByLabelText('Filter models'), { key: 'Escape' });
    expect(document.querySelector('.model-selector-dropdown')).toBeNull();

    fireEvent.click(screen.getByRole('button', { name: /openai gpt-5/i }));
    fireEvent.mouseDown(document.body);
    expect(document.querySelector('.model-selector-dropdown')).toBeNull();
  });
  it('displays the selected model, placeholder, and loading state when models are empty', () => {
    const onModelChange = vi.fn();
    const { rerender } = render(
      <ModelSelector
        models={[]}
        selectedModelId="fixture-model"
        onModelChange={onModelChange}
        placeholder="No model"
      />,
    );
    let wrapper = document.querySelector('.model-selector.is-disabled');
    let trigger = document.querySelector('button.model-selector-trigger[disabled]');
    expect(wrapper?.getAttribute('title')).toBe('fixture-model');
    expect(trigger?.textContent).toContain('fixture-model');
    expect(trigger?.getAttribute('title')).toBe('fixture-model');
    expect(trigger?.getAttribute('aria-label')).toBe('Model: fixture-model');

    rerender(
      <ModelSelector models={[]} selectedModelId="" onModelChange={onModelChange} placeholder="No model" />,
    );
    wrapper = document.querySelector('.model-selector.is-disabled');
    trigger = document.querySelector('button.model-selector-trigger[disabled]');
    expect(wrapper?.getAttribute('title')).toBe('No model');
    expect(trigger?.textContent).toContain('No model');
    expect(trigger?.getAttribute('title')).toBe('No model');
    expect(trigger?.getAttribute('aria-label')).toBe('Model: No model');

    rerender(
      <ModelSelector models={[]} selectedModelId="fixture-model" onModelChange={onModelChange} loading />,
    );
    wrapper = document.querySelector('.model-selector.is-disabled');
    trigger = document.querySelector('button.model-selector-trigger[disabled]');
    expect(wrapper?.getAttribute('title')).toBe('Loading models...');
    expect(trigger?.textContent).toContain('Loading...');
    expect(trigger?.getAttribute('title')).toBe('Loading models...');
  });

  it('closes an open dropdown and blocks selection when disabled becomes true', () => {
    const onModelChange = vi.fn();
    const models = [
      {
        id: 'gpt-6.2-sol',
        name: 'GPT 6.2 Sol',
        selector_label: 'OpenAI Codex GPT 6.2 Sol',
        provider: 'openai_codex',
        model_provider_label: 'OpenAI Codex',
      },
      {
        id: 'gpt-5.2',
        name: 'GPT 5.2',
        selector_label: 'OpenAI Codex GPT 5.2',
        provider: 'openai_codex',
        model_provider_label: 'OpenAI Codex',
      },
    ];
    const { rerender } = render(
      <ModelSelector
        models={models}
        selectedModelId="openai_codex::gpt-6.2-sol"
        onModelChange={onModelChange}
        getModelSelectionKey={(model) => `${model.provider}::${model.id}`}
      />,
    );

    fireEvent.click(screen.getByRole('button', { name: 'Model: OpenAI Codex GPT 6.2 Sol' }));
    expect(document.querySelector('.model-selector-dropdown')).not.toBeNull();

    rerender(
      <ModelSelector
        models={models}
        selectedModelId="openai_codex::gpt-6.2-sol"
        onModelChange={onModelChange}
        getModelSelectionKey={(model) => `${model.provider}::${model.id}`}
        disabled
      />,
    );

    expect(document.querySelector('.model-selector-dropdown')).toBeNull();
    expect(document.querySelector('.model-selector.is-disabled')?.getAttribute('title')).toBe(
      'OpenAI Codex GPT 6.2 Sol',
    );
    expect(onModelChange).not.toHaveBeenCalled();
  });
});

describe('ModelSelector generic provider labels', () => {
  afterEach(cleanup);

  it('uses the configured host label instead of an Other group for sparse generic metadata', () => {
    render(
      <ModelSelector
        models={[
          {
            id: 'CaseSensitive/Model',
            name: 'CaseSensitive/Model',
            provider: 'openai_compatible',
            host_provider_label: 'Internal Gateway',
          },
        ]}
        selectedModelId="CaseSensitive/Model"
        onModelChange={vi.fn()}
      />,
    );

    expect(
      screen.getByRole('button', { name: /Internal Gateway CaseSensitive\/Model/i }),
    ).toBeTruthy();
  });
});

describe('ModelSelector multi-host nesting', () => {
  afterEach(() => {
    cleanup();
    rectSpy.mockReset();
  });

  function mockMenuGeometry() {
    setViewport(1200, 800);
    rectSpy.mockImplementation(function (this: HTMLElement) {
      if (this.classList.contains('model-selector-dropdown')) {
        return rect({ left: 20, top: 48, width: 240, height: 160 });
      }
      return rect({ left: 20, top: 20, width: 180, height: 28 });
    });
  }

  it('shows A2Agent model rows in its first submenu and returns the scoped raw ID', async () => {
    mockMenuGeometry();
    const onModelChange = vi.fn();
    const models = [
      {
        id: 'Kimi/K2.5',
        name: 'Kimi K2.5',
        provider: 'openai_compatible',
        host_provider_label: 'A2Agent',
        model_provider_label: 'A2Agent',
        group: 'A2Agent',
        is_latest: true,
      },
      {
        id: 'Kimi/K2.5-Reasoning',
        name: 'Kimi K2.5 Reasoning',
        provider: 'openai_compatible',
        host_provider_label: 'A2Agent',
        model_provider_label: 'A2Agent',
        group: 'A2Agent',
      },
      {
        id: 'mistral-small',
        name: 'Mistral Small',
        provider: 'openrouter',
        host_provider_label: 'OpenRouter',
        model_provider_label: 'Mistral',
        group: 'Mistral',
      },
    ];
    const { container } = render(
      <ModelSelector
        models={models}
        selectedModelId="openai_compatible::Kimi/K2.5"
        onModelChange={onModelChange}
        getModelSelectionKey={(model) => `${model.provider}::${model.id}`}
      />,
    );

    fireEvent.click(container.querySelector('.model-selector-trigger') as HTMLButtonElement);
    fireEvent.mouseEnter(
      within(document.querySelector('.model-selector-dropdown-inner') as HTMLElement).getByRole(
        'button',
        {
          name: 'A2Agent',
        },
      ),
    );

    await waitFor(() => {
      const submenu = document.querySelector('.model-selector-submenu');
      expect(submenu).toBeTruthy();
      const menu = within(submenu as HTMLElement);
      expect(menu.getAllByRole('button')).toHaveLength(2);
      expect(menu.getByText('Kimi K2.5', { exact: true })).toBeTruthy();
      expect(menu.getByRole('button', { name: 'Kimi K2.5 Reasoning' })).toBeTruthy();
    });
    fireEvent.click(screen.getByRole('button', { name: 'Kimi K2.5 Reasoning' }));
    expect(onModelChange).toHaveBeenCalledWith('openai_compatible::Kimi/K2.5-Reasoning');
  });

  it('keeps distinct provider and family children under a host', async () => {
    mockMenuGeometry();
    const { container } = render(
      <ModelSelector
        models={[
          {
            id: 'Kimi/K2.5',
            name: 'Kimi K2.5',
            provider: 'openai_compatible',
            host_provider_label: 'A2Agent',
            model_provider_label: 'Moonshot',
            group: 'Kimi',
          },
          {
            id: 'mistral-small',
            name: 'Mistral Small',
            provider: 'openrouter',
            host_provider_label: 'OpenRouter',
            model_provider_label: 'Mistral',
            group: 'Mistral',
          },
        ]}
        selectedModelId="openai_compatible::Kimi/K2.5"
        onModelChange={vi.fn()}
        getModelSelectionKey={(model) => `${model.provider}::${model.id}`}
      />,
    );

    fireEvent.click(container.querySelector('.model-selector-trigger') as HTMLButtonElement);
    fireEvent.mouseEnter(
      within(document.querySelector('.model-selector-dropdown-inner') as HTMLElement).getByRole(
        'button',
        {
          name: 'A2Agent',
        },
      ),
    );

    await waitFor(() => {
      const submenu = document.querySelector('.model-selector-submenu');
      expect(submenu).toBeTruthy();
      expect(within(submenu as HTMLElement).getByRole('button', { name: 'Moonshot' })).toBeTruthy();
    });
  });
});

describe('ModelSelector accessibility and compact display', () => {
  afterEach(() => {
    cleanup();
    rectSpy.mockReset();
  });

  function mockMenuGeometry() {
    setViewport(1200, 800);
    rectSpy.mockImplementation(function (this: HTMLElement) {
      if (this.classList.contains('model-selector-dropdown')) {
        return rect({ left: 20, top: 48, width: 240, height: 160 });
      }
      return rect({ left: 20, top: 20, width: 180, height: 28 });
    });
  }

  it('exposes ARIA state on the trigger, hides the chevron, and marks the selected row', async () => {
    mockMenuGeometry();
    render(
      <ModelSelector
        models={[
          {
            id: 'gpt-5',
            name: 'GPT-5',
            selector_label: 'OpenAI GPT-5',
            provider: 'openai',
            model_provider_label: 'OpenAI',
            group: 'GPT',
          },
          {
            id: 'gpt-4.1',
            name: 'GPT-4.1',
            selector_label: 'OpenAI GPT-4.1',
            provider: 'openai',
            model_provider_label: 'OpenAI',
            group: 'GPT',
          },
        ]}
        selectedModelId="openai::gpt-4.1"
        onModelChange={vi.fn()}
        getModelSelectionKey={(model) => `${model.provider}::${model.id}`}
      />,
    );

    const trigger = screen.getByRole('button', { name: 'Model: OpenAI GPT-4.1' });
    expect(trigger.getAttribute('aria-haspopup')).toBe('dialog');
    expect(trigger.getAttribute('aria-expanded')).toBe('false');
    expect(trigger.querySelector('.model-selector-arrow')?.getAttribute('aria-hidden')).toBe('true');

    fireEvent.click(trigger);
    expect(trigger.getAttribute('aria-expanded')).toBe('true');
    expect(trigger.getAttribute('aria-controls')).toBe(screen.getByRole('dialog', { name: 'Select model' }).id);
    expect(screen.getByRole('dialog').getAttribute('data-model-selector-popup')).toBe('true');

    fireEvent.change(screen.getByLabelText('Filter models'), { target: { value: '4.1' } });
    const selectedItem = within(
      document.querySelector('.model-selector-dropdown-inner') as HTMLElement,
    ).getByRole('button', { name: /OpenAI GPT-4\.1/i });
    expect(selectedItem.getAttribute('aria-current')).toBe('true');
  });

  it('dismisses on Escape and restores focus even without a search input', async () => {
    mockMenuGeometry();
    render(
      <ModelSelector
        models={[{ id: 'solo', name: 'Solo Model', selector_label: 'Solo Model', provider: 'openai' }]}
        selectedModelId="solo"
        onModelChange={vi.fn()}
      />,
    );

    const trigger = screen.getByRole('button', { name: 'Model: Solo Model' });
    fireEvent.click(trigger);
    await waitFor(() => expect(document.querySelector('.model-selector-dropdown')).toBeTruthy());
    expect(screen.queryByLabelText('Filter models')).toBeNull();

    fireEvent.keyDown(document, { key: 'Escape' });
    expect(document.querySelector('.model-selector-dropdown')).toBeNull();
    expect(document.activeElement).toBe(trigger);
  });

  it('navigates into and out of submenus with arrow keys and returns focus on selection', async () => {
    mockMenuGeometry();
    const onModelChange = vi.fn();
    render(
      <ModelSelector
        models={[
          {
            id: 'gpt-5.2',
            name: 'GPT 5.2',
            display_name: 'GPT 5.2',
            selector_label: 'OpenAI Codex GPT 5.2',
            provider: 'openai_codex',
            host_provider_label: 'OpenAI Codex',
            model_provider_label: 'OpenAI',
            group: 'GPT',
            is_latest: true,
          },
          {
            id: 'gpt-5.1',
            name: 'GPT 5.1',
            display_name: 'GPT 5.1',
            selector_label: 'OpenAI Codex GPT 5.1',
            provider: 'openai_codex',
            host_provider_label: 'OpenAI Codex',
            model_provider_label: 'OpenAI',
            group: 'GPT',
          },
        ]}
        selectedModelId="openai_codex::gpt-5.2"
        onModelChange={onModelChange}
        getModelSelectionKey={(model) => `${model.provider}::${model.id}`}
      />,
    );

    const trigger = screen.getByRole('button', { name: 'Model: OpenAI Codex GPT 5.2' });
    fireEvent.click(trigger);

    const groupButton = within(
      document.querySelector('.model-selector-dropdown-inner') as HTMLElement,
    ).getByRole('button', { name: 'OpenAI' });
    expect(groupButton.getAttribute('aria-haspopup')).toBeNull();
    const disclosure = screen.getByRole('button', { name: 'Show OpenAI models' });
    expect(disclosure.getAttribute('aria-expanded')).toBe('false');

    fireEvent.keyDown(groupButton, { key: 'ArrowRight' });
    await waitFor(() => {
      expect(document.querySelectorAll('.model-selector-submenu').length).toBe(1);
      expect(document.activeElement?.textContent).toContain('GPT');
    });
    expect(disclosure.getAttribute('aria-expanded')).toBe('true');
    expect(disclosure.getAttribute('aria-controls')).toBe(document.querySelector('[data-model-selector-submenu="1"]')?.id);

    const familyButton = document.activeElement as HTMLElement;
    fireEvent.keyDown(familyButton, { key: 'ArrowRight' });
    await waitFor(() => {
      expect(document.querySelectorAll('.model-selector-submenu').length).toBe(2);
      expect(document.activeElement?.textContent).toContain('GPT 5.2');
    });

    fireEvent.keyDown(document.activeElement as HTMLElement, { key: 'ArrowLeft' });
    await waitFor(() => {
      expect(document.querySelectorAll('.model-selector-submenu').length).toBe(1);
      expect(document.activeElement).toBe(familyButton);
    });

    fireEvent.keyDown(familyButton, { key: 'ArrowLeft' });
    await waitFor(() => {
      expect(document.querySelectorAll('.model-selector-submenu').length).toBe(0);
      expect(document.activeElement).toBe(groupButton);
    });

    fireEvent.keyDown(groupButton, { key: 'ArrowRight' });
    await waitFor(() => expect(document.activeElement?.textContent).toContain('GPT'));
    fireEvent.keyDown(document.activeElement as HTMLElement, { key: 'ArrowRight' });
    await waitFor(() => expect(document.activeElement?.textContent).toContain('GPT 5.2'));
    fireEvent.keyDown(document.activeElement as HTMLElement, { key: 'ArrowDown' });
    expect(document.activeElement?.textContent).toContain('GPT 5.1');

    fireEvent.click(document.activeElement as HTMLElement);
    expect(onModelChange).toHaveBeenCalledWith('openai_codex::gpt-5.1');
    expect(document.querySelector('.model-selector-dropdown')).toBeNull();
    expect(document.activeElement).toBe(trigger);
  });

  it('supports selection through disclosure buttons using only the keyboard', async () => {
    mockMenuGeometry();
    const user = userEvent.setup();
    const onModelChange = vi.fn();
    const keyboardModels = ['5.2', '5.1'].map((version, index) => ({
      id: `gpt-${version}`, name: `GPT ${version}`, display_name: `GPT ${version}`,
      selector_label: `OpenAI Codex GPT ${version}`, provider: 'openai_codex',
      host_provider_label: 'OpenAI Codex', model_provider_label: 'OpenAI',
      group: 'GPT', is_latest: index === 0,
    }));
    render(<ModelSelector models={keyboardModels} selectedModelId="openai_codex::gpt-5.2"
      onModelChange={onModelChange} getModelSelectionKey={(model) => `${model.provider}::${model.id}`} />);
    const trigger = screen.getByRole('button', { name: 'Model: OpenAI Codex GPT 5.2' });
    await user.tab();
    expect(document.activeElement).toBe(trigger);
    await user.keyboard('{Enter}');
    expect(document.activeElement).toBe(screen.getByLabelText('Filter models'));
    await user.tab();
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'OpenAI' }));
    await user.tab();
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Show OpenAI models' }));
    await user.keyboard('{Enter}');
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'GPT' }));
    await user.tab();
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Show GPT models' }));
    await user.keyboard('{Enter}');
    expect(document.activeElement?.textContent).toContain('GPT 5.2');
    await user.keyboard('{ArrowDown}');
    expect(document.activeElement?.textContent).toContain('GPT 5.1');
    await user.keyboard('{Enter}');
    expect(onModelChange).toHaveBeenCalledWith('openai_codex::gpt-5.1');
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(document.activeElement).toBe(trigger);
  });

  it('keeps a focused submenu open after pointer leave', async () => {
    mockMenuGeometry();
    const user = userEvent.setup();
    const onModelChange = vi.fn();
    const keyboardModels = ['5.2', '5.1'].map((version, index) => ({
      id: `gpt-${version}`, name: `GPT ${version}`, display_name: `GPT ${version}`,
      selector_label: `OpenAI Codex GPT ${version}`, provider: 'openai_codex',
      host_provider_label: 'OpenAI Codex', model_provider_label: 'OpenAI',
      group: 'GPT', is_latest: index === 0,
    }));
    render(<ModelSelector models={keyboardModels} selectedModelId="openai_codex::gpt-5.2"
      onModelChange={onModelChange} getModelSelectionKey={(model) => `${model.provider}::${model.id}`} />);
    const trigger = screen.getByRole('button', { name: 'Model: OpenAI Codex GPT 5.2' });
    await user.tab();
    await user.keyboard('{Enter}{Tab}');
    const rootRow = screen.getByRole('button', { name: 'OpenAI' }).closest('[data-model-selector-group-row]');
    expect(rootRow).not.toBeNull();
    await user.keyboard('{ArrowRight}');
    const nestedRow = screen.getByRole('button', { name: 'GPT' }).closest('[data-model-selector-group-row]');
    expect(nestedRow).not.toBeNull();
    await user.keyboard('{ArrowRight}');
    const submenu = document.querySelector('[data-model-selector-submenu="2"]') as HTMLElement;
    const leaf = within(submenu).getByRole('button', { name: /GPT 5\.2/ });
    expect(document.activeElement).toBe(leaf);
    vi.useFakeTimers();
    try {
      fireEvent.mouseLeave(document.querySelector('.model-selector-dropdown') as HTMLElement);
      fireEvent.mouseLeave(submenu);
      act(() => vi.advanceTimersByTime(501));
      expect(submenu.isConnected).toBe(true);
      expect(document.activeElement).toBe(leaf);
    } finally {
      vi.useRealTimers();
    }
    await user.keyboard('{ArrowDown}{Enter}');
    expect(onModelChange).toHaveBeenCalledWith('openai_codex::gpt-5.1');
    expect(document.activeElement).toBe(trigger);
  });

  it('closes when focus moves outside without restoring focus', () => {
    mockMenuGeometry();
    render(<><ModelSelector models={models} selectedModelId="openai::gpt-5" onModelChange={vi.fn()} />
      <button>External</button></>);
    fireEvent.click(screen.getByRole('button', { name: /model: openai gpt-5/i }));
    const external = screen.getByRole('button', { name: 'External' });
    act(() => external.focus());
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(document.activeElement).toBe(external);
  });

  it('closes when the route deactivates without restoring focus', () => {
    mockMenuGeometry();
    const onModelChange = vi.fn();
    const { rerender } = render(<ModelSelector models={models} selectedModelId="openai::gpt-5"
      onModelChange={onModelChange} routeActive />);
    const trigger = screen.getByRole('button', { name: /model: openai gpt-5/i });
    fireEvent.click(trigger);
    rerender(<ModelSelector models={models} selectedModelId="openai::gpt-5"
      onModelChange={onModelChange} routeActive={false} />);
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(document.activeElement).not.toBe(trigger);
  });

  it('does not intercept Escape from an unrelated focused control', () => {
    mockMenuGeometry();
    render(<><ModelSelector models={models} selectedModelId="openai::gpt-5" onModelChange={vi.fn()} />
      <button>External</button></>);
    const trigger = screen.getByRole('button', { name: /model: openai gpt-5/i });
    fireEvent.click(trigger);
    const external = screen.getByRole('button', { name: 'External' });
    // Suppress focusin to exercise the Escape listener before focus dismissal.
    external.addEventListener('focusin', (event) => event.stopPropagation(), { once: true });
    external.focus();
    const event = new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true });
    external.dispatchEvent(event);
    expect(event.defaultPrevented).toBe(false);
    expect(document.activeElement).toBe(external);
    expect(document.activeElement).not.toBe(trigger);
  });

  it('supports compactDisplay="model" and unmatchedLabel overrides', () => {
    const { rerender } = render(
      <ModelSelector
        models={[
          {
            id: 'gpt-6.2-sol',
            name: 'GPT 6.2 Sol',
            selector_label: 'OpenAI Codex GPT 6.2 Sol',
            provider: 'openai_codex',
            model_provider_label: 'OpenAI Codex',
          },
        ]}
        selectedModelId="openai_codex::gpt-6.2-sol"
        onModelChange={vi.fn()}
        getModelSelectionKey={(model) => `${model.provider}::${model.id}`}
        compactDisplay="model"
      />,
    );

    expect(document.querySelector('.model-selector-text-responsive')?.textContent).toBe(
      'GPT 6.2 Sol',
    );

    rerender(
      <ModelSelector
        models={[
          {
            id: 'gpt-6.2-sol',
            name: 'GPT 6.2 Sol',
            selector_label: 'OpenAI Codex GPT 6.2 Sol',
            provider: 'openai_codex',
          },
        ]}
        selectedModelId="ollama::old"
        onModelChange={vi.fn()}
        getModelSelectionKey={(model) => `${model.provider}::${model.id}`}
        unmatchedLabel="Unavailable: old"
      />,
    );

    expect(screen.getByRole('button', { name: 'Model: Unavailable: old' })).toBeTruthy();
    expect(document.querySelector('.model-selector-text-responsive')?.textContent).toBe(
      'Unavailable: old',
    );
  });
});
