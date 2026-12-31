import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { createRef } from 'react';
import { RichChatInput, type RichChatInputHandle } from './RichChatInput';
const renderInput = (props: Partial<React.ComponentProps<typeof RichChatInput>> = {}) => {
  const onSubmit = vi.fn();
  render(
    <RichChatInput
      segments={[]}
      onChange={vi.fn()}
      onSubmit={onSubmit}
      ariaLabel="Message"
      {...props}
    />,
  );
  return { onSubmit, input: screen.getByRole('textbox', { name: 'Message' }) };
};
describe('RichChatInput keyboard submission', () => {
  afterEach(cleanup);
  it('keeps its legacy button-only default when sendMode is absent', () => {
    const { input, onSubmit } = renderInput();
    fireEvent.keyDown(input, { key: 'Enter' });
    expect(onSubmit).not.toHaveBeenCalled();
  });
  it('uses sendMode in preference to the legacy submitOnEnter prop', () => {
    const { input, onSubmit } = renderInput({ submitOnEnter: true, sendMode: 'ctrl-enter' });
    fireEvent.keyDown(input, { key: 'Enter' });
    fireEvent.keyDown(input, { key: 'Enter', ctrlKey: true });
    expect(onSubmit).toHaveBeenCalledTimes(1);
  });
  it('does not submit composition, repeated, Shift, or Alt Enter events', () => {
    const { input, onSubmit } = renderInput({ sendMode: 'enter' });
    fireEvent.keyDown(input, { key: 'Enter', isComposing: true });
    fireEvent.keyDown(input, { key: 'Enter', keyCode: 229 });
    fireEvent.keyDown(input, { key: 'Enter', repeat: true });
    fireEvent.keyDown(input, { key: 'Enter', shiftKey: true });
    fireEvent.keyDown(input, { key: 'Enter', altKey: true });
    expect(onSubmit).not.toHaveBeenCalled();
  });
});

describe('RichChatInput paste handling', () => {
  afterEach(cleanup);

  it('reports plain pasted text after inserting it', () => {
    const onChange = vi.fn();
    const onPasteText = vi.fn();
    const { input } = renderInput({ onChange, onPasteText });
    const range = document.createRange();
    range.selectNodeContents(input);
    range.collapse(false);
    window.getSelection()?.removeAllRanges();
    window.getSelection()?.addRange(range);

    fireEvent.paste(input, {
      clipboardData: { getData: () => 'Pasted plain text' },
    });

    expect(onChange).toHaveBeenLastCalledWith([{ type: 'text', text: 'Pasted plain text' }]);
    expect(onPasteText).toHaveBeenCalledWith('Pasted plain text');
    expect(onChange.mock.invocationCallOrder[0]).toBeLessThan(
      onPasteText.mock.invocationCallOrder[0],
    );
  });
});

describe('RichChatInput focus at end', () => {
  afterEach(cleanup);

  it.each(['hello', ''])('focuses and remembers the end of %j', (text) => {
    const ref = createRef<RichChatInputHandle>();
    const onChange = vi.fn();
    const { input } = renderInput({
      ref,
      onChange,
      segments: text ? [{ type: 'text', text }] : [],
    });
    expect(input.hasAttribute('aria-readonly')).toBe(false);
    ref.current?.focusAtEnd();
    const selection = window.getSelection()!;
    expect(document.activeElement).toBe(input);
    expect(selection.isCollapsed).toBe(true);
    expect(selection.anchorNode).toBe(input);
    expect(selection.anchorOffset).toBe(text ? 1 : 0);
    input.blur();
    selection.removeAllRanges();
    ref.current?.insertReferenceAtCaret({ id: 'ref', path: 'file.ts', source: 'file' });
    expect(onChange).toHaveBeenLastCalledWith([
      ...(text ? [{ type: 'text', text }] : []),
      expect.objectContaining({ type: 'ref' }),
      { type: 'text', text: ' ' },
    ]);
  });

  it('exposes read-only state', () => {
    const { input } = renderInput({ disabled: true });
    expect(input.getAttribute('aria-readonly')).toBe('true');
  });
});
