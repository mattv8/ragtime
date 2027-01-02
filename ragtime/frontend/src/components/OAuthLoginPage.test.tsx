import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { OAuthLoginPage, type OAuthParams } from './OAuthLoginPage';
import type { AuthStatus } from '@/types';

const apiMock = vi.hoisted(() => ({
  verifyMfaChallenge: vi.fn(),
  getDebugTotpCode: vi.fn(),
  apiFetch: vi.fn(),
  beginResponseSessionEstablishment: vi.fn(),
  isResponseAuthContextCurrent: vi.fn(),
}));

vi.mock('@/api', () => ({
  api: {
    verifyMfaChallenge: apiMock.verifyMfaChallenge,
    getDebugTotpCode: apiMock.getDebugTotpCode,
  },
  apiFetch: apiMock.apiFetch,
  beginResponseSessionEstablishment: apiMock.beginResponseSessionEstablishment,
  isResponseAuthContextCurrent: apiMock.isResponseAuthContextCurrent,
}));

vi.mock('./WebGLGradient', () => ({
  default: () => <div data-testid="webgl-gradient" />,
}));

const oauthParams: OAuthParams = {
  client_id: 'Claude Desktop',
  redirect_uri: 'https://example.com/callback',
  response_type: 'code',
  code_challenge: 'challenge',
  code_challenge_method: 'S256',
  state: 'state-1',
  resource: 'https://ragtime.example/mcp/engineering',
  scope: 'tools.read tools.search',
};
const status: AuthStatus = {
  authenticated: false,
  ldap_configured: false,
  local_admin_enabled: true,
  debug_mode: false,
  api_key_configured: false,
  session_cookie_secure: false,
  allowed_origins_open: false,
  chat_enabled: false,
  userspace_generation_enabled: false,
};

describe('OAuthLoginPage gradient shell', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    apiMock.isResponseAuthContextCurrent.mockReturnValue(true);
    apiMock.beginResponseSessionEstablishment.mockReturnValue({ generation: 1 });
  });

  afterEach(() => {
    cleanup();
    vi.useRealTimers();
  });

  it('prefills and submits debug credentials', async () => {
    const debugStatus = { ...status, debug_username: 'dev', debug_password: 'secret' };
    apiMock.apiFetch.mockResolvedValue({
      ok: true,
      redirected: false,
      json: async () => ({ mfa_required: true, mfa_challenge_token: 'token' }),
    });
    render(<OAuthLoginPage params={oauthParams} authStatus={debugStatus} />);
    expect((screen.getByLabelText('Username') as HTMLInputElement).value).toBe('dev');
    expect((screen.getByLabelText('Password') as HTMLInputElement).value).toBe('secret');
    fireEvent.click(screen.getByRole('button', { name: 'Sign In' }));
    await screen.findByLabelText('Authenticator or recovery code');
    const body = new URLSearchParams(apiMock.apiFetch.mock.calls[0][1].body);
    expect(body.get('username')).toBe('dev');
    expect(body.get('password')).toBe('secret');
  });

  it.each([undefined, null, status])(
    'leaves credentials empty without debug fields: %s',
    (authStatus) => {
      render(<OAuthLoginPage params={oauthParams} authStatus={authStatus} />);
      expect((screen.getByLabelText('Username') as HTMLInputElement).value).toBe('');
      expect((screen.getByLabelText('Password') as HTMLInputElement).value).toBe('');
      expect(apiMock.getDebugTotpCode).not.toHaveBeenCalled();
    },
  );

  it('preserves edits and cleared credentials when status changes', () => {
    const { rerender } = render(<OAuthLoginPage params={oauthParams} authStatus={status} />);
    fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'edited' } });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'x' } });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: '' } });
    rerender(
      <OAuthLoginPage
        params={oauthParams}
        authStatus={{ ...status, debug_username: 'dev', debug_password: 'secret' }}
      />,
    );
    expect((screen.getByLabelText('Username') as HTMLInputElement).value).toBe('edited');
    expect((screen.getByLabelText('Password') as HTMLInputElement).value).toBe('');
  });

  it('does not enable TOTP prefill after a late status update', async () => {
    apiMock.apiFetch.mockResolvedValue({
      ok: true,
      redirected: false,
      json: async () => ({ mfa_required: true, mfa_challenge_token: 'token' }),
    });
    const { rerender } = render(<OAuthLoginPage params={oauthParams} authStatus={null} />);
    fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'user' } });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'password' } });
    vi.useFakeTimers();
    await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Sign In' })));
    const input = screen.getByLabelText('Authenticator or recovery code') as HTMLInputElement;
    fireEvent.change(input, { target: { value: '123456' } });
    fireEvent.change(input, { target: { value: '' } });
    rerender(
      <OAuthLoginPage params={oauthParams} authStatus={{ ...status, debug_totp_code: '111111' }} />,
    );
    await act(async () => vi.advanceTimersByTimeAsync(15_000));
    expect(apiMock.getDebugTotpCode).not.toHaveBeenCalled();
    expect(input.value).toBe('');
  });

  it('does not poll or prefill MFA with production debug fields', async () => {
    apiMock.apiFetch.mockResolvedValue({
      ok: true,
      redirected: false,
      json: async () => ({ mfa_required: true, mfa_challenge_token: 'token' }),
    });
    render(
      <OAuthLoginPage
        params={oauthParams}
        authStatus={{
          ...status,
          debug_username: undefined,
          debug_password: undefined,
          debug_totp_code: null,
        }}
      />,
    );
    fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'user' } });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'password' } });
    fireEvent.click(screen.getByRole('button', { name: 'Sign In' }));
    const input = (await screen.findByLabelText(
      'Authenticator or recovery code',
    )) as HTMLInputElement;
    expect(input.value).toBe('');
    expect(apiMock.getDebugTotpCode).not.toHaveBeenCalled();
  });

  it('preserves manual edits against an in-flight TOTP refresh', async () => {
    let resolveCode!: (value: { code: string }) => void;
    apiMock.getDebugTotpCode.mockReturnValue(
      new Promise((resolve) => {
        resolveCode = resolve;
      }),
    );
    apiMock.apiFetch.mockResolvedValue({
      ok: true,
      redirected: false,
      json: async () => ({ mfa_required: true, mfa_challenge_token: 'token' }),
    });
    render(
      <OAuthLoginPage
        params={oauthParams}
        authStatus={{
          ...status,
          debug_username: 'dev',
          debug_password: 'secret',
          debug_totp_code: '111111',
        }}
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Sign In' }));
    const input = (await screen.findByLabelText(
      'Authenticator or recovery code',
    )) as HTMLInputElement;
    fireEvent.change(input, { target: { value: '123456' } });
    fireEvent.change(input, { target: { value: '' } });
    await act(async () => resolveCode({ code: '222222' }));
    expect(input.value).toBe('');
  });

  it('rotates debug TOTP on verification without clobbering a cleared code', async () => {
    apiMock.getDebugTotpCode
      .mockResolvedValueOnce({ code: '222222' })
      .mockResolvedValue({ code: '333333' });
    apiMock.apiFetch.mockResolvedValue({
      ok: true,
      redirected: false,
      json: async () => ({ mfa_required: true, mfa_challenge_token: 'token' }),
    });
    render(
      <OAuthLoginPage
        params={oauthParams}
        authStatus={{
          ...status,
          debug_username: 'dev',
          debug_password: 'secret',
          debug_totp_code: '111111',
        }}
      />,
    );
    expect(apiMock.getDebugTotpCode).not.toHaveBeenCalled();
    vi.useFakeTimers();
    await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Sign In' })));
    const input = screen.getByLabelText('Authenticator or recovery code') as HTMLInputElement;
    expect(input.value).toBe('222222');
    expect(screen.queryByLabelText('Password')).toBeNull();
    await act(async () => vi.advanceTimersByTimeAsync(15_000));
    expect(input.value).toBe('333333');
    fireEvent.change(input, { target: { value: 'custom' } });
    const callsBeforeEdit = apiMock.getDebugTotpCode.mock.calls.length;
    await act(async () => vi.advanceTimersByTimeAsync(15_000));
    expect(input.value).toBe('custom');
    expect(apiMock.getDebugTotpCode).toHaveBeenCalledTimes(callsBeforeEdit);
    fireEvent.change(input, { target: { value: '' } });
    await act(async () => vi.advanceTimersByTimeAsync(15_000));
    expect(input.value).toBe('');
  });

  it('stops polling when the debug TOTP code is withdrawn during verification', async () => {
    apiMock.getDebugTotpCode.mockResolvedValue({ code: '222222' });
    apiMock.apiFetch.mockResolvedValue({
      ok: true,
      redirected: false,
      json: async () => ({ mfa_required: true, mfa_challenge_token: 'token' }),
    });
    const debugStatus = {
      ...status,
      debug_username: 'dev',
      debug_password: 'secret',
      debug_totp_code: '111111',
    };
    const { rerender } = render(<OAuthLoginPage params={oauthParams} authStatus={debugStatus} />);
    vi.useFakeTimers();
    await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Sign In' })));
    expect(apiMock.getDebugTotpCode).toHaveBeenCalledTimes(1);
    rerender(<OAuthLoginPage params={oauthParams} authStatus={null} />);
    await act(async () => vi.advanceTimersByTimeAsync(15_000));
    expect(apiMock.getDebugTotpCode).toHaveBeenCalledTimes(1);
  });

  it('renders the credential step inside the shared auth gradient surface', () => {
    render(<OAuthLoginPage params={oauthParams} />);

    const surface = document.querySelector('[data-auth-surface="gradient"]');
    expect(surface).toBeTruthy();
    expect(screen.getByTestId('webgl-gradient')).toBeTruthy();
    expect(screen.getByText('Sign in to authorize MCP access')).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Sign In' })).toBeTruthy();
  });

  it('keeps the MFA step inside the shared auth gradient surface', async () => {
    apiMock.apiFetch.mockResolvedValue({
      ok: true,
      redirected: false,
      url: 'http://localhost/authorize',
      json: async () => ({
        mfa_required: true,
        mfa_challenge_token: 'challenge-token',
        mfa_methods: ['totp'],
        mfa_preferred_method: null,
      }),
    } as Response);

    render(<OAuthLoginPage params={oauthParams} />);

    fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'local:admin' } });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Sign In' }));

    await waitFor(() => {
      expect(screen.getByLabelText('Authenticator or recovery code')).toBeTruthy();
    });
    expect(apiMock.getDebugTotpCode).not.toHaveBeenCalled();

    const surface = document.querySelector('[data-auth-surface="gradient"]');
    expect(surface).toBeTruthy();
    expect(screen.getByTestId('webgl-gradient')).toBeTruthy();
  });

  it('forwards resource and scope through password authorization', async () => {
    apiMock.apiFetch.mockResolvedValue({
      ok: true,
      redirected: false,
      json: async () => ({
        mfa_required: true,
        mfa_challenge_token: 'challenge-token',
        mfa_methods: ['totp'],
      }),
    } as Response);

    render(<OAuthLoginPage params={oauthParams} />);
    fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'local:admin' } });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Sign In' }));

    await waitFor(() => expect(apiMock.apiFetch).toHaveBeenCalled());
    const request = apiMock.apiFetch.mock.calls[0]?.[1] as RequestInit;
    const body = new URLSearchParams(request.body as string);
    expect(body.get('resource')).toBe(oauthParams.resource);
    expect(body.get('scope')).toBe(oauthParams.scope);
    expect(apiMock.apiFetch).toHaveBeenCalledWith('/authorize', expect.any(Object), 'challenge');
  });

  it('preserves all OAuth and PKCE fields while waiting for MFA without establishing a session', async () => {
    apiMock.apiFetch.mockResolvedValue({
      ok: true,
      redirected: false,
      json: async () => ({
        mfa_required: true,
        mfa_challenge_token: 'challenge-token',
        mfa_methods: ['totp'],
      }),
    } as Response);

    render(<OAuthLoginPage params={oauthParams} />);
    fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'local:admin' } });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Sign In' }));

    await waitFor(() =>
      expect(screen.getByLabelText('Authenticator or recovery code')).toBeTruthy(),
    );
    const request = apiMock.apiFetch.mock.calls[0]?.[1] as RequestInit;
    const body = new URLSearchParams(request.body as string);
    expect(body.get('client_id')).toBe(oauthParams.client_id);
    expect(body.get('redirect_uri')).toBe(oauthParams.redirect_uri);
    expect(body.get('response_type')).toBe(oauthParams.response_type);
    expect(body.get('code_challenge')).toBe(oauthParams.code_challenge);
    expect(body.get('code_challenge_method')).toBe(oauthParams.code_challenge_method);
    expect(body.get('state')).toBe(oauthParams.state);
    expect(body.get('resource')).toBe(oauthParams.resource);
    expect(body.get('scope')).toBe(oauthParams.scope);
    expect(apiMock.beginResponseSessionEstablishment).not.toHaveBeenCalled();
  });

  it('keeps an invalid MFA factor local and does not issue session authorization', async () => {
    apiMock.apiFetch.mockResolvedValueOnce({
      ok: true,
      redirected: false,
      json: async () => ({
        mfa_required: true,
        mfa_challenge_token: 'challenge-token',
        mfa_methods: ['totp'],
      }),
    } as Response);
    apiMock.verifyMfaChallenge.mockRejectedValue(new Error('Invalid authentication code'));

    render(<OAuthLoginPage params={oauthParams} />);
    fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'local:admin' } });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Sign In' }));
    await screen.findByLabelText('Authenticator or recovery code');
    fireEvent.change(screen.getByLabelText('Authenticator or recovery code'), {
      target: { value: '123456' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Verify' }));

    await screen.findByText('Invalid authentication code');
    expect(apiMock.apiFetch).toHaveBeenCalledTimes(1);
    expect(apiMock.beginResponseSessionEstablishment).not.toHaveBeenCalled();
  });

  it('silently discards obsolete credential results and stale authorization errors', async () => {
    apiMock.apiFetch.mockResolvedValue({
      ok: false,
      redirected: false,
      json: async () => ({ error: 'old authorization error' }),
    } as Response);
    apiMock.isResponseAuthContextCurrent.mockReturnValue(false);

    render(<OAuthLoginPage params={oauthParams} />);
    fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'local:admin' } });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Sign In' }));

    await waitFor(() => expect(apiMock.isResponseAuthContextCurrent).toHaveBeenCalled());
    expect(screen.queryByText('old authorization error')).toBeNull();
    expect(screen.queryByText('OAuth authorization result is no longer current')).toBeNull();
  });

  it('silently discards an obsolete fetch rejection', async () => {
    apiMock.apiFetch.mockRejectedValue(
      new DOMException('OAuth authorization result is no longer current', 'AbortError'),
    );

    render(<OAuthLoginPage params={oauthParams} />);
    fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'local:admin' } });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Sign In' }));

    await waitFor(() => expect(apiMock.apiFetch).toHaveBeenCalled());
    expect(screen.queryByText('OAuth authorization result is no longer current')).toBeNull();
  });

  it('does not redirect or display an error from a stale session authorization after MFA', async () => {
    apiMock.apiFetch
      .mockResolvedValueOnce({
        ok: true,
        redirected: false,
        json: async () => ({
          mfa_required: true,
          mfa_challenge_token: 'challenge-token',
          mfa_methods: ['totp'],
        }),
      } as Response)
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({ redirect_url: 'https://example.com/callback?code=old' }),
      } as Response);
    apiMock.verifyMfaChallenge.mockResolvedValue({ success: true });
    apiMock.isResponseAuthContextCurrent.mockReturnValueOnce(true).mockReturnValueOnce(false);

    render(<OAuthLoginPage params={oauthParams} />);
    fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'local:admin' } });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Sign In' }));
    await screen.findByLabelText('Authenticator or recovery code');
    fireEvent.change(screen.getByLabelText('Authenticator or recovery code'), {
      target: { value: '123456' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Verify' }));

    await waitFor(() => expect(apiMock.apiFetch).toHaveBeenCalledTimes(2));
    expect(apiMock.isResponseAuthContextCurrent).toHaveBeenCalledTimes(2);
    expect(screen.queryByText('OAuth authorization result is no longer current')).toBeNull();
  });

  it('begins cookie establishment before a terminal credential redirect', async () => {
    apiMock.apiFetch.mockResolvedValue({
      ok: true,
      redirected: false,
      json: async () => ({ redirect_url: '#oauth-callback' }),
    } as Response);

    render(<OAuthLoginPage params={oauthParams} />);
    fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'local:admin' } });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Sign In' }));

    await waitFor(() => expect(apiMock.beginResponseSessionEstablishment).toHaveBeenCalledTimes(1));
    expect(apiMock.beginResponseSessionEstablishment).toHaveBeenCalledTimes(1);
  });

  it('preserves a redirected terminal authorization response', async () => {
    apiMock.apiFetch.mockResolvedValue({
      ok: true,
      redirected: true,
      url: '#oauth-redirected',
    } as Response);

    render(<OAuthLoginPage params={oauthParams} />);
    fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'local:admin' } });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Sign In' }));

    await waitFor(() => expect(apiMock.beginResponseSessionEstablishment).toHaveBeenCalledTimes(1));
  });

  it('offers an explicit authorization retry after TOTP verification succeeds but authorization fails', async () => {
    apiMock.apiFetch
      .mockResolvedValueOnce({
        ok: true,
        redirected: false,
        json: async () => ({
          mfa_required: true,
          mfa_challenge_token: 'challenge-token',
          mfa_methods: ['totp'],
        }),
      } as Response)
      .mockRejectedValueOnce(new Error('authorization offline'))
      .mockRejectedValueOnce(new Error('authorization still offline'));
    apiMock.verifyMfaChallenge.mockResolvedValue({ success: true });

    render(<OAuthLoginPage params={oauthParams} />);
    fireEvent.change(screen.getByLabelText('Username'), { target: { value: 'local:admin' } });
    fireEvent.change(screen.getByLabelText('Password'), { target: { value: 'secret' } });
    fireEvent.click(screen.getByRole('button', { name: 'Sign In' }));
    await screen.findByLabelText('Authenticator or recovery code');
    fireEvent.change(screen.getByLabelText('Authenticator or recovery code'), {
      target: { value: '123456' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Verify' }));

    const retry = await screen.findByRole('button', { name: 'Retry authorization' });
    expect(apiMock.verifyMfaChallenge).toHaveBeenCalledTimes(1);
    expect(apiMock.apiFetch).toHaveBeenCalledTimes(2);

    fireEvent.click(retry);
    await waitFor(() => expect(apiMock.apiFetch).toHaveBeenCalledTimes(3));
    expect(apiMock.verifyMfaChallenge).toHaveBeenCalledTimes(1);
  });

  it('announces a server failure, stays on credentials, and permits an MFA retry', async () => {
    apiMock.apiFetch
      .mockResolvedValueOnce({
        ok: false,
        redirected: false,
        json: async () => ({ error: 'sentinel OAuth failure from server' }),
      } as Response)
      .mockResolvedValueOnce({
        ok: true,
        redirected: false,
        json: async () => ({
          mfa_required: true,
          mfa_challenge_token: 'challenge-token',
          mfa_methods: ['totp'],
          mfa_preferred_method: null,
        }),
      } as Response);

    render(<OAuthLoginPage params={oauthParams} />);

    const username = screen.getByLabelText('Username');
    const password = screen.getByLabelText('Password');
    expect(username.getAttribute('aria-describedby')).toBeNull();
    expect(password.getAttribute('aria-describedby')).toBeNull();
    fireEvent.change(username, { target: { value: 'ldap-user' } });
    fireEvent.change(password, { target: { value: 'password' } });
    fireEvent.click(screen.getByRole('button', { name: 'Sign In' }));

    const alert = await screen.findByRole('alert');
    expect(alert.textContent).toContain('sentinel OAuth failure from server');
    expect(username.getAttribute('aria-describedby')).toBe(alert.id);
    expect(password.getAttribute('aria-describedby')).toBe(alert.id);
    expect(screen.queryByLabelText('Authenticator or recovery code')).toBeNull();

    fireEvent.click(screen.getByRole('button', { name: 'Sign In' }));
    await waitFor(() => {
      expect(screen.getByLabelText('Authenticator or recovery code')).toBeTruthy();
    });
  });
});
