import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { api } from '@/api';
import { createDesktopToolsCapabilities } from '@/types/toolCapabilities';
import { ToolWizard } from './ToolWizard';

beforeEach(() => {
  Element.prototype.scrollIntoView = vi.fn();
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

const capabilities = createDesktopToolsCapabilities({ recipient: 'OpenAI' });

function renderWizard() {
  const onOpenIndexer = vi.fn();
  const view = render(
    <ToolWizard
      existingTool={null}
      onClose={vi.fn()}
      onSave={vi.fn()}
      capabilities={capabilities}
      onOpenIndexer={onOpenIndexer}
    />,
  );
  return { ...view, onOpenIndexer };
}

describe('desktop tool wizard', () => {
  it('limits tool types, provides a keyboard-accessible SQL group and opens Indexer', () => {
    const listUsers = vi.spyOn(api, 'listUsers');
    const listGroups = vi.spyOn(api, 'listAuthGroups');
    const { container, onOpenIndexer } = renderWizard();
    expect(screen.queryByText('User Access')).toBeNull();
    expect(listUsers).not.toHaveBeenCalled();
    expect(listGroups).not.toHaveBeenCalled();
    for (const type of ['filesystem_indexer', 'influxdb', 'solidworks', 'solidworks_pdm']) {
      expect(container.querySelector(`[data-tool-type="${type}"]`)).toBeNull();
    }
    const toggle = screen.getByRole('button', { name: /SQL Databases/ });
    fireEvent.click(toggle);
    expect(toggle.getAttribute('aria-expanded')).toBe('true');
    for (const type of capabilities.allowedToolTypes) {
      expect(container.querySelector(`[data-tool-type="${type}"]`)).not.toBeNull();
    }
    expect(container.querySelector('#tool-wizard-indexer-callout')).not.toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Open Indexer' }));
    expect(onOpenIndexer).toHaveBeenCalledOnce();
  });

  it.each([
    ['postgres', 'Schema Indexing'],
    ['ssh_shell', 'Quick Connect'],
    ['odoo_shell', 'Docker Container'],
  ])('shows the direct connection for %s', (type, absent) => {
    const { container } = renderWizard();
    if (type === 'postgres') fireEvent.click(screen.getByRole('button', { name: /SQL Databases/ }));
    fireEvent.click(container.querySelector(`[data-tool-type="${type}"]`)!);
    fireEvent.click(screen.getByRole('button', { name: /Next|Continue/ }));
    expect(screen.queryByText(absent)).toBeNull();
    expect(screen.queryByText('Docker Container')).toBeNull();
    expect(container.querySelector('input')).not.toBeNull();
  });

  it('keeps HTTP API OAuth on Device Code when discovery offers only authorization code', async () => {
    vi.spyOn(api, 'discoverHttpApiOAuth').mockResolvedValue({
      issuer: 'https://issuer.example.test',
      authorization_endpoint: 'https://issuer.example.test/authorize',
      token_endpoint: 'https://issuer.example.test/token',
      grant_types_supported: ['authorization_code'],
      code_challenge_methods_supported: ['S256'],
      scopes_supported: ['openid'],
      token_endpoint_auth_methods_supported: ['none'],
    } as never);
    const { container } = renderWizard();
    fireEvent.click(container.querySelector('[data-tool-type="http_api"]')!);
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.change(screen.getByPlaceholderText('https://api.example.com'), {
      target: { value: 'https://api.example.test' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.change(screen.getByLabelText('Authentication mode'), {
      target: { value: 'oauth2' },
    });
    fireEvent.change(screen.getByLabelText('Issuer URL'), {
      target: { value: 'https://issuer.example.test' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Discover' }));

    await waitFor(() =>
      expect(screen.getByRole('alert').textContent).toContain('Device Code flow'),
    );
    expect(container.querySelector('#oauth-flow')).toBeNull();
    expect(screen.getByLabelText('Grant').textContent).toBe('Device authorization');
    expect(screen.queryByText(/PKCE/)).toBeNull();
    expect((screen.getByRole('button', { name: 'Connect' }) as HTMLButtonElement).disabled).toBe(
      true,
    );
  });

  it('keeps the SQL group pinned open when it is hovered and then clicked', async () => {
    const { container } = renderWizard();
    const toggle = screen.getByRole('button', { name: /SQL Databases/ });
    const group = toggle.parentElement!;
    expect(toggle.hasAttribute('style')).toBe(false);

    fireEvent.mouseEnter(group);
    await waitFor(() => expect(toggle.getAttribute('aria-expanded')).toBe('true'));
    fireEvent.click(toggle);
    fireEvent.mouseLeave(group);
    expect(toggle.getAttribute('aria-expanded')).toBe('true');
    expect(container.querySelector('[data-tool-type="postgres"]')).not.toBeNull();

    fireEvent.click(toggle);
    expect(toggle.getAttribute('aria-expanded')).toBe('false');
  });

  it.each(['mysql', 'odoo_shell', 'ssh_shell'] as const)(
    'hides Docker, schema indexing, and Quick Connect controls for %s in Desktop mode',
    (type) => {
      const { container } = renderWizard();
      if (type === 'mysql') fireEvent.click(screen.getByRole('button', { name: /SQL Databases/ }));
      fireEvent.click(container.querySelector(`[data-tool-type="${type}"]`)!);
      fireEvent.click(screen.getByRole('button', { name: /Next|Continue/ }));
      expect(container.querySelector('input')).not.toBeNull();
      expect(screen.queryByText('Docker Container')).toBeNull();
      expect(screen.queryByText('Schema Indexing')).toBeNull();
      expect(screen.queryByText('Quick Connect')).toBeNull();
    },
  );

  it('shows local privacy on review and saves without an access policy', async () => {
    const updateAccess = vi.spyOn(api, 'updateToolAccessPolicy');
    vi.spyOn(api, 'createToolConfig').mockResolvedValue({ id: 'desktop-tool' } as never);
    const onSave = vi.fn();
    render(
      <ToolWizard
        existingTool={null}
        onClose={vi.fn()}
        onSave={onSave}
        capabilities={capabilities}
        onOpenIndexer={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.change(screen.getByPlaceholderText('server.example.com'), {
      target: { value: 'server.example.com' },
    });
    fireEvent.change(screen.getByPlaceholderText('ubuntu'), { target: { value: 'deploy' } });
    fireEvent.change(screen.getByPlaceholderText('Enter SSH password'), {
      target: { value: 'secret' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    fireEvent.change(screen.getByPlaceholderText('e.g., Production Database, Staging Odoo'), {
      target: { value: 'Deploy Shell' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Continue' }));
    expect(document.querySelector('#tool-wizard-desktop-privacy')?.textContent).toContain('OpenAI');
    fireEvent.click(screen.getByRole('button', { name: 'Create Tool' }));
    await waitFor(() => expect(onSave).toHaveBeenCalledOnce());
    expect(updateAccess).not.toHaveBeenCalled();
  });
});
