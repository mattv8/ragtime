import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import {
  AuthorizationCodePanel,
  type AuthorizationCodePanelProps,
  DeviceCodeAuthPanel,
  type DeviceCodeAuthPanelProps,
} from './ProviderSignInPanels';

afterEach(() => {
  cleanup();
});

function deviceProps(overrides: Partial<DeviceCodeAuthPanelProps> = {}): DeviceCodeAuthPanelProps {
  return {
    id: 'test-device-panel',
    title: 'Test Authorization',
    providerName: 'TestProvider',
    deviceCode: 'ABCD-1234',
    verificationUri: 'https://example.test/device',
    openLabel: 'Open Test Authorization',
    onCopySuccess: vi.fn(),
    onCopyError: vi.fn(),
    onOpenAuthorization: vi.fn(),
    onCancel: vi.fn(),
    ...overrides,
  };
}

function codeProps(
  overrides: Partial<AuthorizationCodePanelProps> = {},
): AuthorizationCodePanelProps {
  return {
    id: 'test-code-panel',
    title: 'Test Code Authorization',
    description: 'Paste the code shown after you authorize.',
    reopenLabel: 'Reopen Test Authorization',
    code: '',
    placeholder: 'Paste code',
    busy: false,
    onReopen: vi.fn(),
    onCodeChange: vi.fn(),
    onSubmit: vi.fn(),
    onCancel: vi.fn(),
    ...overrides,
  };
}

describe('DeviceCodeAuthPanel', () => {
  it('renders a stable outer hook, the code and the verification URL', () => {
    const { container } = render(<DeviceCodeAuthPanel {...deviceProps()} />);

    const panel = container.querySelector('#test-device-panel');
    expect(panel?.getAttribute('aria-labelledby')).toBe('test-device-panel-title');
    expect(screen.getByText('ABCD-1234')).toBeTruthy();
    expect(screen.getByText('https://example.test/device')).toBeTruthy();
    expect(screen.getByRole('status').textContent).toContain(
      'After you approve access in TestProvider',
    );
  });

  it('opens the authorization page without requiring a copy first', () => {
    const props = deviceProps();
    render(<DeviceCodeAuthPanel {...props} />);

    fireEvent.click(screen.getByRole('button', { name: 'Open Test Authorization' }));

    expect(props.onOpenAuthorization).toHaveBeenCalledTimes(1);
    expect(props.onCopySuccess).not.toHaveBeenCalled();
  });

  it('copies the device code through its own control and reports success', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
    const props = deviceProps();
    render(<DeviceCodeAuthPanel {...props} />);

    fireEvent.click(screen.getByRole('button', { name: 'Copy device code' }));

    await waitFor(() => expect(props.onCopySuccess).toHaveBeenCalledTimes(1));
    expect(writeText).toHaveBeenCalledWith('ABCD-1234');
    expect(props.onOpenAuthorization).not.toHaveBeenCalled();
  });

  it('keeps the open control usable when copying fails', async () => {
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText: vi.fn().mockRejectedValue(new Error('denied')) },
    });
    const props = deviceProps();
    render(<DeviceCodeAuthPanel {...props} />);

    fireEvent.click(screen.getByRole('button', { name: 'Copy device code' }));
    await waitFor(() => expect(props.onCopyError).toHaveBeenCalledTimes(1));

    fireEvent.click(screen.getByRole('button', { name: 'Open Test Authorization' }));
    expect(props.onOpenAuthorization).toHaveBeenCalledTimes(1);
    expect(props.onCopySuccess).not.toHaveBeenCalled();
  });

  it('calls onCancel from the waiting state', () => {
    const props = deviceProps();
    render(<DeviceCodeAuthPanel {...props} />);

    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));

    expect(props.onCancel).toHaveBeenCalledTimes(1);
  });
});

describe('AuthorizationCodePanel', () => {
  it('renders a labelled code input with the given placeholder', () => {
    const { container } = render(<AuthorizationCodePanel {...codeProps({ code: 'abc' })} />);

    expect(container.querySelector('#test-code-panel')).toBeTruthy();
    const input = screen.getByLabelText('Authorization code') as HTMLInputElement;
    expect(input.value).toBe('abc');
    expect(input.getAttribute('placeholder')).toBe('Paste code');
  });

  it('reopens the browser authorization without submitting', () => {
    const props = codeProps();
    render(<AuthorizationCodePanel {...props} />);

    fireEvent.click(screen.getByRole('button', { name: /Reopen Test Authorization/ }));

    expect(props.onReopen).toHaveBeenCalledTimes(1);
    expect(props.onSubmit).not.toHaveBeenCalled();
  });

  it('reports typed changes through onCodeChange', () => {
    const props = codeProps();
    render(<AuthorizationCodePanel {...props} />);

    fireEvent.change(screen.getByLabelText('Authorization code'), {
      target: { value: 'pasted' },
    });

    expect(props.onCodeChange).toHaveBeenCalledWith('pasted');
  });

  it('keeps submit disabled until a non-blank code is present', () => {
    const { rerender } = render(<AuthorizationCodePanel {...codeProps({ code: '   ' })} />);
    expect(
      (screen.getByRole('button', { name: 'Submit code' }) as HTMLButtonElement).disabled,
    ).toBe(true);

    rerender(<AuthorizationCodePanel {...codeProps({ code: ' code ' })} />);
    expect(
      (screen.getByRole('button', { name: 'Submit code' }) as HTMLButtonElement).disabled,
    ).toBe(false);
  });

  it('submits the trimmed code', () => {
    const props = codeProps({ code: '  code-value  ' });
    render(<AuthorizationCodePanel {...props} />);

    fireEvent.click(screen.getByRole('button', { name: 'Submit code' }));

    expect(props.onSubmit).toHaveBeenCalledWith('code-value');
  });

  it('disables input and submit while busy and still allows cancel', () => {
    const props = codeProps({ code: 'code', busy: true });
    render(<AuthorizationCodePanel {...props} />);

    expect((screen.getByLabelText('Authorization code') as HTMLInputElement).disabled).toBe(true);
    expect(
      (screen.getByRole('button', { name: 'Submit code' }) as HTMLButtonElement).disabled,
    ).toBe(true);
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(props.onCancel).toHaveBeenCalledTimes(1);
  });
});
