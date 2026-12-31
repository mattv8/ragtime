import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { AvailableModel } from '@/types';
import { ModelFilterModal, type ModelFilterModalProps } from './ModelFilterModal';

const models = [
  { provider: 'openai', id: 'alpha', name: 'Alpha', context_limit: 8192 },
  { provider: 'other', id: 'beta', name: 'Beta' },
] as AvailableModel[];

function props(overrides: Partial<ModelFilterModalProps> = {}): ModelFilterModalProps {
  return {
    isOpen: true,
    title: 'Models',
    onClose: vi.fn(),
    allModels: models,
    modelsLoading: false,
    selectedModels: new Set(['openai::alpha']),
    allowedHelpText: 'Help',
    toggleModel: vi.fn(),
    selectAll: vi.fn(),
    deselectAll: vi.fn(),
    onSaveAllowed: vi.fn(),
    ...overrides,
  };
}
afterEach(cleanup);

describe('ModelFilterModal', () => {
  it('portals an accessible dialog and focuses search, dismissing with Escape', async () => {
    const p = props();
    const view = render(<ModelFilterModal {...p} />);
    const dialog = screen.getByRole('dialog');
    expect(view.container.contains(dialog)).toBe(false);
    expect(document.body.contains(dialog)).toBe(true);
    expect(dialog.getAttribute('aria-modal')).toBe('true');
    expect(document.getElementById(dialog.getAttribute('aria-labelledby')!)?.textContent).toBe(
      'Models',
    );
    await waitFor(() =>
      expect(document.activeElement).toBe(screen.getByLabelText('Filter models')),
    );
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(p.onClose).toHaveBeenCalled();
  });
  it('moves focus from close to search when models finish loading', async () => {
    const p = props({ modelsLoading: true, allModels: [] });
    const view = render(<ModelFilterModal {...p} />);
    await waitFor(() => expect(document.activeElement).toBe(screen.getByLabelText('Close')));
    view.rerender(<ModelFilterModal {...p} modelsLoading={false} allModels={models} />);
    expect(document.activeElement).toBe(screen.getByLabelText('Filter models'));
  });
  it('does not steal focus from outside the dialog when models finish loading', async () => {
    const outside = document.createElement('button');
    document.body.appendChild(outside);
    const p = props({ modelsLoading: true, allModels: [] });
    const view = render(<ModelFilterModal {...p} />);
    await waitFor(() => expect(document.activeElement).toBe(screen.getByLabelText('Close')));
    outside.focus();
    view.rerender(<ModelFilterModal {...p} modelsLoading={false} allModels={models} />);
    expect(document.activeElement).toBe(outside);
    outside.remove();
  });
  it('allows dismissal while saving but disables saving again', () => {
    const p = props({ savingAllowed: true });
    render(<ModelFilterModal {...p} />);
    expect((screen.getByText('Saving...') as HTMLButtonElement).disabled).toBe(true);
    expect(
      screen.getAllByRole('checkbox').every((checkbox) => (checkbox as HTMLInputElement).disabled),
    ).toBe(true);
    expect((screen.getByText('Select all') as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByText('Deselect all') as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByLabelText('Close') as HTMLButtonElement).disabled).toBe(false);
    expect((screen.getByText('Cancel') as HTMLButtonElement).disabled).toBe(false);
    fireEvent.change(screen.getByLabelText('Filter models'), { target: { value: 'alpha' } });
    expect((screen.getByText('Select 1 shown') as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByText('Deselect 1 shown') as HTMLButtonElement).disabled).toBe(true);
    fireEvent.keyDown(document, { key: 'Escape' });
    fireEvent.click(screen.getByLabelText('Close'));
    fireEvent.click(screen.getByText('Cancel'));
    fireEvent.click(screen.getByRole('dialog').parentElement!);
    expect(p.onClose).toHaveBeenCalledTimes(4);
  });
  it('filters bulk operations and displays empty search', () => {
    const p = props();
    render(<ModelFilterModal {...p} />);
    fireEvent.change(screen.getByLabelText('Filter models'), { target: { value: 'alpha' } });
    fireEvent.click(screen.getByText('Select 1 shown'));
    fireEvent.click(screen.getByText('Deselect 1 shown'));
    expect(p.selectAll).toHaveBeenCalledWith([models[0]]);
    expect(p.deselectAll).toHaveBeenCalledWith([models[0]]);
    fireEvent.change(screen.getByLabelText('Filter models'), { target: { value: 'missing' } });
    expect(screen.getByText('No models match “missing”.')).toBeTruthy();
    expect((screen.getByText('Select 0 shown') as HTMLButtonElement).disabled).toBe(true);
  });
  it('shows default, notice, context, validation and errors', () => {
    const p = props({
      selectedModels: new Set(),
      currentDefaultModelId: 'openai::alpha',
      nextDefaultNotice: 'Next default',
      minSelected: 1,
      saveError: 'Failed',
      showContextLimit: true,
    });
    const view = render(<ModelFilterModal {...p} />);
    const row = document.querySelector('[data-model-id="openai::alpha"]') as HTMLElement;
    expect(within(row).getByText('Default')).toBeTruthy();
    expect((within(row).getByRole('checkbox') as HTMLInputElement).disabled).toBe(false);
    expect(within(row).getByText('8K context')).toBeTruthy();
    expect(screen.getByText('Next default')).toBeTruthy();
    expect(screen.getByRole('alert').textContent).toBe('Failed');
    expect((screen.getByText('Save Filter') as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getByText('Select at least one model to show in chat.')).toBeTruthy();
    const dialog = screen.getByRole('dialog');
    const feedback = dialog.querySelector('.model-filter-feedback')!;
    expect(feedback.previousElementSibling?.className).toBe('modal-body');
    expect(feedback.nextElementSibling?.className).toBe('modal-footer');
    expect(feedback.contains(screen.getByText('Next default'))).toBe(true);
    expect(feedback.contains(screen.getByText('Select at least one model to show in chat.'))).toBe(
      true,
    );
    expect(feedback.contains(screen.getByRole('alert'))).toBe(true);
    expect(dialog.querySelector('.modal-body')!.contains(feedback)).toBe(false);
    expect(dialog.querySelectorAll('[data-model-filter-group="default"]').length).toBeGreaterThan(
      0,
    );
    expect(row.textContent).not.toContain('via ');
    view.rerender(<ModelFilterModal {...p} minSelected={0} />);
    expect(screen.getByText('With none selected, every model is allowed.')).toBeTruthy();
  });
  it('keeps the status region mounted when feedback changes', () => {
    const p = props();
    const view = render(<ModelFilterModal {...p} />);
    const status = screen.getByRole('status');
    expect(status.textContent).toBe('');
    view.rerender(<ModelFilterModal {...p} nextDefaultNotice="Next default" />);
    expect(screen.getByRole('status')).toBe(status);
    expect(status.textContent).toContain('Next default');
    view.rerender(<ModelFilterModal {...p} />);
    expect(screen.getByRole('status')).toBe(status);
    expect(status.textContent).toBe('');
  });
});
