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

  it.each([400, 560, 700])('keeps a full-width submenu inside a %ipx viewport', (width) => {
    setViewport(width, 600);
    rectSpy.mockImplementation(function (this: HTMLElement) {
      if (this.classList.contains('model-selector-dropdown')) {
        return rect({ left: 8, top: 80, width: width - 16, height: 200 });
      }
      return rect({ left: 8, top: 100, width: width - 16, height: 40 });
    });
    render(
      <ModelSelector
        models={models}
        selectedModelId="openai::gpt-5"
        onModelChange={vi.fn()}
        variant="full"
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: /openai gpt-5/i }));
    fireEvent.click(screen.getByRole('button', { name: /show openai models/i }));

    const submenu = document.querySelector('[data-model-selector-submenu="1"]') as HTMLElement;
    expect(submenu).toBeTruthy();
    const left = parseFloat(submenu.style.left);
    const maxWidth = parseFloat(submenu.style.maxWidth);
    expect(left).toBeGreaterThanOrEqual(8);
    expect(left + maxWidth).toBeLessThanOrEqual(width - 8);
  });

  it('keeps a 1-row submenu aligned with its parent row near the bottom edge', () => {
    setViewport(1000, 800);
    rectSpy.mockImplementation(function (this: HTMLElement) {
      if (this.classList.contains('model-selector-dropdown')) {
        return rect({ left: 700, top: 690, width: 220, height: 70 });
      }
      if (this.hasAttribute('data-model-selector-group-row')) {
        return rect({ left: 700, top: 720, width: 220, height: 34 });
      }
      return rect({ left: 700, top: 760, width: 220, height: 28 });
    });
    render(
      <ModelSelector
        models={[
          {
            id: 'gpt-6.2-sol',
            name: 'GPT 6.2 Sol',
            provider: 'openai_codex',
            model_provider_label: 'OpenAI Codex',
            group: 'GPT',
          },
          {
            id: 'claude-sonnet-4',
            name: 'Claude Sonnet 4',
            provider: 'anthropic',
            model_provider_label: 'Anthropic',
            group: 'Claude Sonnet 4',
          },
        ]}
        selectedModelId="openai_codex::gpt-6.2-sol"
        onModelChange={vi.fn()}
        getModelSelectionKey={(model) => `${model.provider}::${model.id}`}
        placement="top-end"
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: /gpt 6\.2 sol/i }));
    fireEvent.mouseEnter(
      within(document.querySelector('.model-selector-dropdown-inner') as HTMLElement).getByRole(
        'button',
        {
          name: 'OpenAI Codex',
        },
      ),
    );
    fireEvent.click(screen.getByRole('button', { name: /show openai codex models/i }));
    const firstSubmenu = document.querySelector('[data-model-selector-submenu="1"]') as HTMLElement;
    expect(firstSubmenu.style.top).toBe('720px');
    expect(firstSubmenu.style.bottom).toBe('');
  });

  it('opens a tall submenu upward when near the bottom of the viewport', () => {
    setViewport(1000, 800);
    rectSpy.mockImplementation(function (this: HTMLElement) {
      if (this.classList.contains('model-selector-dropdown')) {
        return rect({ left: 700, top: 690, width: 220, height: 70 });
      }
      if (this.hasAttribute('data-model-selector-group-row')) {
        return rect({ left: 700, top: 720, width: 220, height: 34 });
      }
      return rect({ left: 700, top: 760, width: 220, height: 28 });
    });
    const manyModels = [
      ...Array.from({ length: 8 }, (_, index) => ({
        id: `m-${index}`,
        name: `Model ${index}`,
        provider: 'openai_compatible',
        host_provider_label: 'A2Agent',
        model_provider_label: 'A2Agent',
        group: 'A2Agent',
      })),
      {
        id: 'claude-sonnet-4',
        name: 'Claude Sonnet 4',
        provider: 'anthropic',
        model_provider_label: 'Anthropic',
        group: 'Claude Sonnet 4',
      },
    ];
    render(
      <ModelSelector
        models={manyModels}
        selectedModelId="openai_compatible::m-0"
        onModelChange={vi.fn()}
        getModelSelectionKey={(model) => `${model.provider}::${model.id}`}
        placement="top-end"
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: /model 0/i }));
    fireEvent.click(screen.getByRole('button', { name: /show a2agent models/i }));

    const submenu = document.querySelector('[data-model-selector-submenu="1"]') as HTMLElement;
    const inner = submenu.querySelector('.model-selector-submenu-inner') as HTMLElement;
    expect(submenu.style.top).toBe('');
    expect(submenu.style.bottom).toBe('46px');
    expect(inner.style.maxHeight).toBe('350px');
  });

  it('flips a rendered submenu upward when its measured bottom overflows the viewport', () => {
    setViewport(1000, 800);
    rectSpy.mockImplementation(function (this: HTMLElement) {
      if (this.hasAttribute('data-model-selector-submenu')) {
        return rect({ left: 458, top: 720, width: 240, height: 140 });
      }
      if (this.classList.contains('model-selector-dropdown')) {
        return rect({ left: 700, top: 690, width: 220, height: 70 });
      }
      if (this.hasAttribute('data-model-selector-group-row')) {
        return rect({ left: 700, top: 720, width: 220, height: 34 });
      }
      return rect({ left: 700, top: 760, width: 220, height: 28 });
    });
    render(
      <ModelSelector
        models={[
          {
            id: 'gpt-6.2-sol',
            name: 'GPT 6.2 Sol',
            provider: 'openai_codex',
            model_provider_label: 'OpenAI Codex',
            group: 'GPT',
          },
          {
            id: 'claude-sonnet-4',
            name: 'Claude Sonnet 4',
            provider: 'anthropic',
            model_provider_label: 'Anthropic',
            group: 'Claude Sonnet 4',
          },
        ]}
        selectedModelId="openai_codex::gpt-6.2-sol"
        onModelChange={vi.fn()}
        getModelSelectionKey={(model) => `${model.provider}::${model.id}`}
        placement="top-end"
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: /gpt 6\.2 sol/i }));
    fireEvent.click(screen.getByRole('button', { name: /show openai codex models/i }));

    const submenu = document.querySelector('[data-model-selector-submenu="1"]') as HTMLElement;
    expect(submenu.style.top).toBe('');
    expect(submenu.style.bottom).toBe('46px');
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
      <ModelSelector
        models={[]}
        selectedModelId=""
        onModelChange={onModelChange}
        placeholder="No model"
      />,
    );
    wrapper = document.querySelector('.model-selector.is-disabled');
    trigger = document.querySelector('button.model-selector-trigger[disabled]');
    expect(wrapper?.getAttribute('title')).toBe('No model');
    expect(trigger?.textContent).toContain('No model');
    expect(trigger?.getAttribute('title')).toBe('No model');
    expect(trigger?.getAttribute('aria-label')).toBe('Model: No model');

    rerender(
      <ModelSelector
        models={[]}
        selectedModelId="fixture-model"
        onModelChange={onModelChange}
        loading
      />,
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

  it('exposes ARIA state on the trigger, omits the chevron, and marks the selected row', async () => {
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
    expect(trigger.querySelector('.model-selector-arrow')).toBeNull();

    fireEvent.click(trigger);
    expect(trigger.getAttribute('aria-expanded')).toBe('true');
    expect(trigger.getAttribute('aria-controls')).toBe(
      screen.getByRole('dialog', { name: 'Select model' }).id,
    );
    expect(screen.getByRole('dialog').getAttribute('data-model-selector-popup')).toBe('true');

    fireEvent.change(screen.getByLabelText('Filter models'), { target: { value: '4.1' } });
    const selectedItem = within(
      document.querySelector('.model-selector-dropdown-inner') as HTMLElement,
    ).getByRole('button', { name: /OpenAI GPT-4\.1/i });
    expect(selectedItem.getAttribute('aria-current')).toBe('true');
  });

  it('clears single-model search before Escape closes and restores focus', async () => {
    mockMenuGeometry();
    render(
      <ModelSelector
        models={[
          { id: 'solo', name: 'Solo Model', selector_label: 'Solo Model', provider: 'openai' },
        ]}
        selectedModelId="solo"
        onModelChange={vi.fn()}
      />,
    );

    const trigger = screen.getByRole('button', { name: 'Model: Solo Model' });
    fireEvent.click(trigger);
    await waitFor(() => expect(document.querySelector('.model-selector-dropdown')).toBeTruthy());
    const search = screen.getByLabelText('Filter models');
    fireEvent.change(search, { target: { value: 'Solo' } });
    fireEvent.keyDown(search, { key: 'Escape' });
    expect((search as HTMLInputElement).value).toBe('');
    expect(document.querySelector('.model-selector-dropdown')).toBeTruthy();

    fireEvent.keyDown(search, { key: 'Escape' });
    expect(document.querySelector('.model-selector-dropdown')).toBeNull();
    expect(document.activeElement).toBe(trigger);
  });

  it.each([[models], [[]]])(
    'applies form accessibility attributes for active and empty states',
    (availableModels) => {
      render(
        <>
          <span id="model-label">Choose model</span>
          <span id="model-help">Help</span>
          <ModelSelector
            models={availableModels}
            selectedModelId={models[0].id}
            onModelChange={vi.fn()}
            triggerId="model-trigger"
            ariaLabelledBy="model-label"
            describedBy="model-help"
            invalid
          />
        </>,
      );
      const trigger = screen.getByRole('button', { name: /Choose model .*gpt-5/i });
      expect(trigger.id).toBe('model-trigger');
      expect(trigger.getAttribute('aria-label')).toBeNull();
      const value = trigger.querySelector('.model-selector-text') as HTMLElement;
      expect(value.id).toBeTruthy();
      expect(trigger.getAttribute('aria-labelledby')).toBe(`model-label ${value.id}`);
      expect(trigger.getAttribute('aria-describedby')).toBe('model-help');
      expect(trigger.getAttribute('aria-invalid')).toBe('true');
    },
  );

  it('uses an explicit aria label on the trigger', () => {
    render(
      <ModelSelector
        models={models}
        selectedModelId={models[0].id}
        onModelChange={vi.fn()}
        ariaLabel="Custom model"
      />,
    );
    expect(screen.getByRole('button', { name: 'Custom model' })).toBeTruthy();
  });

  it('marks selected groups and sizes the full-width portal to the trigger', () => {
    setViewport(500, 500);
    rectSpy.mockImplementation(function (this: HTMLElement) {
      return this.classList.contains('model-selector-dropdown')
        ? rect({ left: 0, top: 0, width: 180, height: 160 })
        : rect({ left: 20, top: 20, width: 240, height: 28 });
    });
    render(
      <ModelSelector
        models={models}
        selectedModelId={models[0].id}
        onModelChange={vi.fn()}
        variant="full"
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: /openai gpt-5/i }));
    const dropdown = screen.getByRole('dialog');
    expect(dropdown.style.minWidth).toBe('240px');
    expect(
      dropdown
        .querySelector('.model-selector-group.is-selected > button')
        ?.getAttribute('aria-current'),
    ).toBe('true');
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
            host_provider_label: 'OpenAI',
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
            host_provider_label: 'OpenAI',
            model_provider_label: 'OpenAI',
            group: 'GPT',
          },
          {
            id: 'claude-sonnet-4',
            name: 'Claude Sonnet 4',
            provider: 'anthropic',
            host_provider_label: 'Anthropic',
            model_provider_label: 'Anthropic',
            group: 'Claude Sonnet 4',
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
    expect(
      document
        .querySelector('.model-selector-submenu .model-selector-group.is-selected > button')
        ?.getAttribute('aria-current'),
    ).toBe('true');
    expect(disclosure.getAttribute('aria-expanded')).toBe('true');
    expect(disclosure.getAttribute('aria-controls')).toBe(
      document.querySelector('[data-model-selector-submenu="1"]')?.id,
    );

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
    const keyboardModels = [
      ...['5.2', '5.1'].map((version, index) => ({
        id: `gpt-${version}`,
        name: `GPT ${version}`,
        display_name: `GPT ${version}`,
        selector_label: `OpenAI Codex GPT ${version}`,
        provider: 'openai_codex',
        host_provider_label: 'OpenAI',
        model_provider_label: 'OpenAI',
        group: 'GPT',
        is_latest: index === 0,
      })),
      {
        id: 'grok-4',
        name: 'Grok 4',
        display_name: 'Grok 4',
        selector_label: 'xAI Grok 4',
        provider: 'xai',
        host_provider_label: 'xAI',
        model_provider_label: 'xAI',
        group: 'Grok',
        is_latest: false,
      },
    ];
    render(
      <ModelSelector
        models={keyboardModels}
        selectedModelId="openai_codex::gpt-5.2"
        onModelChange={onModelChange}
        getModelSelectionKey={(model) => `${model.provider}::${model.id}`}
      />,
    );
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
    const keyboardModels = [
      ...['5.2', '5.1'].map((version, index) => ({
        id: `gpt-${version}`,
        name: `GPT ${version}`,
        display_name: `GPT ${version}`,
        selector_label: `OpenAI Codex GPT ${version}`,
        provider: 'openai_codex',
        host_provider_label: 'OpenAI',
        model_provider_label: 'OpenAI',
        group: 'GPT',
        is_latest: index === 0,
      })),
      {
        id: 'grok-4',
        name: 'Grok 4',
        display_name: 'Grok 4',
        selector_label: 'xAI Grok 4',
        provider: 'xai',
        host_provider_label: 'xAI',
        model_provider_label: 'xAI',
        group: 'Grok',
        is_latest: false,
      },
    ];
    render(
      <ModelSelector
        models={keyboardModels}
        selectedModelId="openai_codex::gpt-5.2"
        onModelChange={onModelChange}
        getModelSelectionKey={(model) => `${model.provider}::${model.id}`}
      />,
    );
    const trigger = screen.getByRole('button', { name: 'Model: OpenAI Codex GPT 5.2' });
    await user.tab();
    await user.keyboard('{Enter}{Tab}');
    const rootRow = screen
      .getByRole('button', { name: 'OpenAI' })
      .closest('[data-model-selector-group-row]');
    expect(rootRow).not.toBeNull();
    await user.keyboard('{ArrowRight}');
    const nestedRow = screen
      .getByRole('button', { name: 'GPT' })
      .closest('[data-model-selector-group-row]');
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
    render(
      <>
        <ModelSelector models={models} selectedModelId="openai::gpt-5" onModelChange={vi.fn()} />
        <button>External</button>
      </>,
    );
    fireEvent.click(screen.getByRole('button', { name: /model: openai gpt-5/i }));
    const external = screen.getByRole('button', { name: 'External' });
    act(() => external.focus());
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(document.activeElement).toBe(external);
  });

  it('closes when the route deactivates without restoring focus', () => {
    mockMenuGeometry();
    const onModelChange = vi.fn();
    const { rerender } = render(
      <ModelSelector
        models={models}
        selectedModelId="openai::gpt-5"
        onModelChange={onModelChange}
        routeActive
      />,
    );
    const trigger = screen.getByRole('button', { name: /model: openai gpt-5/i });
    fireEvent.click(trigger);
    rerender(
      <ModelSelector
        models={models}
        selectedModelId="openai::gpt-5"
        onModelChange={onModelChange}
        routeActive={false}
      />,
    );
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(document.activeElement).not.toBe(trigger);
  });

  it('does not intercept Escape from an unrelated focused control', () => {
    mockMenuGeometry();
    render(
      <>
        <ModelSelector models={models} selectedModelId="openai::gpt-5" onModelChange={vi.fn()} />
        <button>External</button>
      </>,
    );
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

  it('omits the chevron on the empty-state trigger', () => {
    render(<ModelSelector models={[]} selectedModelId="" onModelChange={vi.fn()} />);

    const trigger = screen.getByRole('button', { name: 'Model: Select model' });
    expect(trigger.querySelector('.model-selector-arrow')).toBeNull();
  });
});

describe('ModelSelector single-provider flattening', () => {
  afterEach(() => {
    cleanup();
    rectSpy.mockReset();
  });

  function mockFlatGeometry() {
    setViewport(1000, 900);
    rectSpy.mockImplementation(function (this: HTMLElement) {
      if (this.classList.contains('model-selector-dropdown')) {
        return rect({ left: 600, top: 200, width: 240, height: 220 });
      }
      return rect({ left: 600, top: 820, width: 240, height: 32 });
    });
  }

  it('renders single-provider models flat without submenus and caps list height at 360px', async () => {
    mockFlatGeometry();
    const onModelChange = vi.fn();
    render(
      <ModelSelector
        models={[
          {
            id: 'gpt-6.2-sol',
            name: 'GPT 6.2 Sol',
            selector_label: 'OpenAI Codex GPT 6.2 Sol',
            provider: 'openai_codex',
            host_provider_label: 'OpenAI Codex',
            model_provider_label: 'OpenAI Codex',
            group: 'GPT',
            is_latest: true,
          },
          {
            id: 'gpt-6-sol',
            name: 'GPT 6 Sol',
            selector_label: 'OpenAI Codex GPT 6 Sol',
            provider: 'openai_codex',
            host_provider_label: 'OpenAI Codex',
            model_provider_label: 'OpenAI Codex',
            group: 'GPT',
          },
          {
            id: 'gpt-6-luna',
            name: 'GPT 6 Luna',
            selector_label: 'OpenAI Codex GPT 6 Luna',
            provider: 'openai_codex',
            host_provider_label: 'OpenAI Codex',
            model_provider_label: 'OpenAI Codex',
            group: 'GPT',
          },
        ]}
        selectedModelId="openai_codex::gpt-6.2-sol"
        onModelChange={onModelChange}
        getModelSelectionKey={(model) => `${model.provider}::${model.id}`}
        placement="top-end"
      />,
    );

    const trigger = screen.getByRole('button', { name: 'Model: OpenAI Codex GPT 6.2 Sol' });
    fireEvent.click(trigger);

    const list = document.querySelector('.model-selector-dropdown-inner') as HTMLElement;
    expect(parseFloat(list.style.maxHeight)).toBeLessThanOrEqual(360);
    expect(document.querySelectorAll('.model-selector-group')).toHaveLength(0);
    expect(document.querySelectorAll('.model-selector-submenu')).toHaveLength(0);
    expect(screen.queryByRole('button', { name: /Show .* models/i })).toBeNull();

    const rows = within(list).getAllByRole('button');
    expect(rows.map((row) => row.textContent?.trim())).toEqual([
      'GPT 6.2 SolLatest',
      'GPT 6 Sol',
      'GPT 6 Luna',
    ]);
    expect(rows[0].getAttribute('aria-current')).toBe('true');

    fireEvent.keyDown(rows[0], { key: 'ArrowDown' });
    expect(document.activeElement).toBe(rows[1]);
    fireEvent.click(rows[1]);
    expect(onModelChange).toHaveBeenCalledWith('openai_codex::gpt-6-sol');
    expect(document.querySelector('.model-selector-dropdown')).toBeNull();
  });

  it('renders single-provider multi-family OpenAI and local Ollama lists flat with family labels preserved', () => {
    mockFlatGeometry();
    const { rerender } = render(
      <ModelSelector
        models={[
          {
            id: 'gpt-5.2',
            name: 'GPT 5.2',
            selector_label: 'OpenAI GPT 5.2',
            provider: 'openai',
            host_provider_label: 'OpenAI',
            model_provider_label: 'OpenAI',
            group: 'GPT',
          },
          {
            id: 'o3',
            name: 'o3',
            selector_label: 'OpenAI o3',
            provider: 'openai',
            host_provider_label: 'OpenAI',
            model_provider_label: 'OpenAI',
            group: 'O-Series',
          },
        ]}
        selectedModelId="openai::gpt-5.2"
        onModelChange={vi.fn()}
        getModelSelectionKey={(model) => `${model.provider}::${model.id}`}
      />,
    );

    fireEvent.click(screen.getByRole('button', { name: 'Model: OpenAI GPT 5.2' }));
    let list = document.querySelector('.model-selector-dropdown-inner') as HTMLElement;
    expect(document.querySelectorAll('.model-selector-group')).toHaveLength(0);
    expect(
      within(list)
        .getAllByRole('button')
        .map((row) => row.textContent?.trim()),
    ).toEqual(['GPT 5.2', 'o3']);

    rerender(
      <ModelSelector
        models={[
          {
            id: 'llama3.2:3b',
            name: 'Llama 3.2 3B',
            selector_label: 'Ollama Llama 3.2 3B',
            provider: 'ollama',
            host_provider_label: 'Ollama',
            model_provider_label: 'Meta',
            group: 'Llama',
          },
          {
            id: 'qwen2.5:7b',
            name: 'Qwen 2.5 7B',
            selector_label: 'Ollama Qwen 2.5 7B',
            provider: 'ollama',
            host_provider_label: 'Ollama',
            model_provider_label: 'Qwen',
            group: 'Qwen',
          },
        ]}
        selectedModelId="ollama::llama3.2:3b"
        onModelChange={vi.fn()}
        getModelSelectionKey={(model) => `${model.provider}::${model.id}`}
      />,
    );

    list = document.querySelector('.model-selector-dropdown-inner') as HTMLElement;
    expect(document.querySelectorAll('.model-selector-group')).toHaveLength(0);
    expect(
      within(list)
        .getAllByRole('button')
        .map((row) => row.textContent?.trim()),
    ).toEqual(['Llama 3.2 3B', 'Qwen 2.5 7B']);
  });

  it('keeps publisher submenus for multi-publisher OpenRouter and flattens when narrowed to one publisher', () => {
    mockFlatGeometry();
    const openRouterAnthropic = {
      id: 'anthropic/claude-sonnet-4.5',
      name: 'Claude Sonnet 4.5',
      selector_label: 'Anthropic Claude Sonnet 4.5',
      provider: 'openrouter',
      host_provider_label: 'OpenRouter',
      model_provider_label: 'Anthropic',
      group: 'Claude',
    };
    const openRouterOpenAi = {
      id: 'openai/gpt-5',
      name: 'GPT-5',
      selector_label: 'OpenAI GPT-5',
      provider: 'openrouter',
      host_provider_label: 'OpenRouter',
      model_provider_label: 'OpenAI',
      group: 'GPT',
    };

    const { rerender } = render(
      <ModelSelector
        models={[openRouterAnthropic, openRouterOpenAi]}
        selectedModelId="openrouter::anthropic/claude-sonnet-4.5"
        onModelChange={vi.fn()}
        getModelSelectionKey={(model) => `${model.provider}::${model.id}`}
      />,
    );

    fireEvent.click(screen.getByRole('button', { name: 'Model: Anthropic Claude Sonnet 4.5' }));
    let list = document.querySelector('.model-selector-dropdown-inner') as HTMLElement;
    expect(within(list).getByRole('button', { name: 'Anthropic' })).toBeTruthy();
    expect(within(list).getByRole('button', { name: 'OpenAI' })).toBeTruthy();
    expect(document.querySelectorAll('.model-selector-group')).toHaveLength(2);

    rerender(
      <ModelSelector
        models={[openRouterAnthropic]}
        selectedModelId="openrouter::anthropic/claude-sonnet-4.5"
        onModelChange={vi.fn()}
        getModelSelectionKey={(model) => `${model.provider}::${model.id}`}
      />,
    );

    list = document.querySelector('.model-selector-dropdown-inner') as HTMLElement;
    expect(document.querySelectorAll('.model-selector-group')).toHaveLength(0);
    expect(
      within(list)
        .getAllByRole('button')
        .map((row) => row.textContent?.trim()),
    ).toEqual(['Claude Sonnet 4.5']);
  });

  it('preserves eponymous provider names inside single-provider flat model labels', () => {
    mockFlatGeometry();
    const { rerender } = render(
      <ModelSelector
        models={[
          {
            id: 'mistral-large-latest',
            name: 'Mistral Large',
            provider: 'mistral',
            host_provider_label: 'Mistral',
            model_provider_label: 'Mistral',
            model_family: 'Mistral',
          },
          {
            id: 'mistral-small-latest',
            name: 'Mistral Small',
            selector_label: 'Mistral Small',
            provider: 'mistral',
            host_provider_label: 'Mistral',
            model_provider_label: 'Mistral',
            model_family: 'Mistral',
          },
        ]}
        selectedModelId="mistral::mistral-large-latest"
        onModelChange={vi.fn()}
        getModelSelectionKey={(model) => `${model.provider}::${model.id}`}
      />,
    );

    fireEvent.click(screen.getByRole('button', { name: 'Model: Mistral Mistral Large' }));
    let list = document.querySelector('.model-selector-dropdown-inner') as HTMLElement;
    expect(
      within(list)
        .getAllByRole('button')
        .map((row) => row.textContent?.trim()),
    ).toEqual(['Mistral Large', 'Mistral Small']);

    rerender(
      <ModelSelector
        models={[
          {
            id: 'deepseek-r1',
            name: 'DeepSeek R1',
            selector_label: 'DeepSeek R1',
            provider: 'deepseek',
            host_provider_label: 'DeepSeek',
            model_provider_label: 'DeepSeek',
            model_family: 'DeepSeek',
          },
        ]}
        selectedModelId="deepseek::deepseek-r1"
        onModelChange={vi.fn()}
        getModelSelectionKey={(model) => `${model.provider}::${model.id}`}
      />,
    );

    list = document.querySelector('.model-selector-dropdown-inner') as HTMLElement;
    expect(
      within(list)
        .getAllByRole('button')
        .map((row) => row.textContent?.trim()),
    ).toEqual(['DeepSeek R1']);
  });
});
