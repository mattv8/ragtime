import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { SolidworksApiError, solidworksApi } from '../api/solidworks';
import {
  SolidWorksPdmSandboxSetup,
  type SolidWorksPdmSandboxSetupProps,
} from './SolidWorksPdmSandboxSetup';

vi.mock('../api/solidworks', async (original) => ({
  ...(await original<typeof import('../api/solidworks')>()),
  solidworksApi: { createPdmSandbox: vi.fn() },
}));

const parents = [
  { path: '\\Blocked', canAddFolders: false },
  { path: '\\First', canAddFolders: null },
  { path: '\\Second', canAddFolders: true },
];
const props: SolidWorksPdmSandboxSetupProps = {
  target: { toolId: 'sw', pdmToolId: 'pdm', vaultName: 'Vault' },
  parents,
  allowScripts: false,
  onBusyChange: vi.fn(),
  onCreated: vi.fn(),
};
const create = vi.mocked(solidworksApi.createPdmSandbox);
const open = () => fireEvent.click(screen.getByRole('button', { name: 'Create sandbox folder…' }));

beforeEach(() => vi.clearAllMocks());
afterEach(cleanup);

describe('sandbox setup', () => {
  it('preselects the first eligible parent, disables denied parents and sends the selected path', async () => {
    create.mockResolvedValueOnce({
      folder: '\\Second\\Ragtime Sandbox',
      covered: false,
      approved_folders: [],
      allow_write: true,
      scripts_enabled: false,
    });
    render(<SolidWorksPdmSandboxSetup {...props} idScope="vault" />);
    open();
    const radios = screen.getAllByRole('radio') as HTMLInputElement[];
    expect(radios[0].disabled).toBe(true);
    expect(radios[1].checked).toBe(true);
    expect(screen.getByText('No add-folder right')).toBeTruthy();
    const denied = document.querySelector('label[data-sw-folder="\\\\blocked"]') as HTMLElement;
    expect(Array.from(denied.children, (child) => child.tagName)).toEqual([
      'INPUT',
      'CODE',
      'SPAN',
    ]);
    expect(denied.lastElementChild?.className).toBe('sw-sandbox-parent-why');
    expect(document.querySelector('[data-sw-folder="\\\\blocked"]')).toBeTruthy();
    expect(document.querySelector('[data-sw-sandbox-browser]')).toBeNull();
    fireEvent.click(radios[2]);
    expect(screen.getByText(/Will create/).textContent).toContain('\\Second\\Ragtime Sandbox');
    fireEvent.click(screen.getByRole('button', { name: 'Create folder' }));
    await waitFor(() => expect(props.onCreated).toHaveBeenCalled());
    expect(create).toHaveBeenCalledWith('sw', {
      pdm_tool_id: 'pdm',
      parent: '\\Second',
      name: 'Ragtime Sandbox',
    });
    expect(document.getElementById('solidworks-pdm-sandbox-success-vault')?.textContent).toContain(
      'Created \\Second\\Ragtime Sandbox.',
    );
    expect(
      document.getElementById('solidworks-pdm-sandbox-success-vault')?.getAttribute('role'),
    ).toBe('status');
  });

  it('shows a single parent without radios and focuses the name', () => {
    render(<SolidWorksPdmSandboxSetup {...props} parents={[parents[1]]} />);
    open();
    expect(screen.queryByRole('radio')).toBeNull();
    expect(screen.getByText('Inside').className).toBe('sw-group-label');
    expect(document.activeElement).toBe(screen.getByLabelText('Folder name'));
  });

  it('disables the trigger with a reason when no parent is eligible', () => {
    render(<SolidWorksPdmSandboxSetup {...props} parents={[parents[0]]} />);
    expect(
      (screen.getByRole('button', { name: 'Create sandbox folder…' }) as HTMLButtonElement)
        .disabled,
    ).toBe(true);
    const reason = document.getElementById('solidworks-pdm-sandbox-reason');
    expect(reason?.textContent).toBe(
      "The PDM user can add files and check out in \\Blocked but can't add folders there. Grant the Add folder right in PDM Administration, then check again.",
    );
    expect(reason?.querySelector('code')?.textContent).toBe('\\Blocked');
  });

  it('explains when several parents are ineligible', () => {
    render(
      <SolidWorksPdmSandboxSetup
        {...props}
        parents={[parents[0], { path: '\\Other', canAddFolders: false }]}
      />,
    );
    expect(document.getElementById('solidworks-pdm-sandbox-reason')?.textContent).toBe(
      "The PDM user can add files and check out in the approved folders but can't add folders in any of them. Grant the Add folder right in PDM Administration, then check again.",
    );
  });

  it('reselects an eligible parent after the selected one disappears', () => {
    const { rerender } = render(<SolidWorksPdmSandboxSetup {...props} />);
    open();
    fireEvent.click(screen.getAllByRole('radio')[2]);
    rerender(<SolidWorksPdmSandboxSetup {...props} parents={parents.slice(0, 2)} />);
    expect((screen.getAllByRole('radio')[1] as HTMLInputElement).checked).toBe(true);
    rerender(<SolidWorksPdmSandboxSetup {...props} />);
    expect((screen.getAllByRole('radio')[1] as HTMLInputElement).checked).toBe(true);
  });

  it('closes on Escape and returns focus', () => {
    render(<SolidWorksPdmSandboxSetup {...props} />);
    open();
    fireEvent.keyDown(screen.getByLabelText('Folder name'), { key: 'Escape' });
    expect(document.activeElement).toBe(
      screen.getByRole('button', { name: 'Create sandbox folder…' }),
    );
  });

  it('releases the busy lock on unmount without releasing it again when the request finishes', async () => {
    let resolve!: (value: Awaited<ReturnType<typeof solidworksApi.createPdmSandbox>>) => void;
    create.mockReturnValueOnce(
      new Promise((done) => {
        resolve = done;
      }),
    );
    const onBusyChange = vi.fn();
    const { unmount } = render(
      <SolidWorksPdmSandboxSetup {...props} onBusyChange={onBusyChange} />,
    );
    open();
    fireEvent.click(screen.getByRole('button', { name: 'Create folder' }));
    expect(onBusyChange).toHaveBeenCalledWith(true);
    expect(screen.getByRole('button', { name: 'Create folder' })).toBeTruthy();
    expect(screen.getByText('Checking rights and creating the folder…')).toBeTruthy();
    unmount();
    expect(onBusyChange).toHaveBeenLastCalledWith(false);
    await act(async () => {
      resolve({
        folder: '\\First\\Ragtime Sandbox',
        covered: false,
        approved_folders: [],
        allow_write: true,
        scripts_enabled: false,
      });
    });
    expect(onBusyChange.mock.calls).toEqual([[true], [false]]);
  });

  it('groups the heading and help popover in the shared heading row', () => {
    render(<SolidWorksPdmSandboxSetup {...props} />);
    const head = screen.getByRole('heading', { name: 'Sandbox folder' }).parentElement;
    expect(head?.className).toBe('sw-box-head');
    expect(head?.contains(screen.getByRole('button', { name: 'About the sandbox folder' }))).toBe(
      true,
    );
  });

  it('shows scripts information only when enabled', () => {
    const { rerender } = render(<SolidWorksPdmSandboxSetup {...props} />);
    open();
    expect(screen.queryByText("Scripts aren't limited to this folder.")).toBeNull();
    rerender(<SolidWorksPdmSandboxSetup {...props} allowScripts />);
    expect(screen.getByText("Scripts aren't limited to this folder.")).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'About scripts' }));
    expect(screen.getByRole('button', { name: 'Go to Allow scripts' })).toBeTruthy();
    fireEvent.keyDown(screen.getByRole('button', { name: 'About scripts' }), { key: 'Escape' });
    expect(screen.queryByRole('button', { name: 'Go to Allow scripts' })).toBeNull();
    expect(screen.getByRole('group', { name: 'Create sandbox folder' })).toBeTruthy();
  });

  it('uses the navigation callback for the scripts setting', () => {
    const onGoToAllowScripts = vi.fn();
    render(
      <SolidWorksPdmSandboxSetup {...props} allowScripts onGoToAllowScripts={onGoToAllowScripts} />,
    );
    open();
    fireEvent.click(screen.getByRole('button', { name: 'About scripts' }));
    fireEvent.click(screen.getByRole('button', { name: 'Go to Allow scripts' }));
    expect(onGoToAllowScripts).toHaveBeenCalledOnce();
  });

  it.each([
    ['pdm_link_not_saved', false, /Test Connection/],
    ['pdm_link_not_saved', true, /Review & Save/],
    ['tool_disabled', true, /Review & Save/],
    ['tool_disabled', false, /original error/],
  ])('guides recovery for %s with new tool %s', async (code, isNewSolidWorksTool, guidance) => {
    create.mockRejectedValueOnce(new SolidworksApiError('original error', 409, code));
    render(<SolidWorksPdmSandboxSetup {...props} isNewSolidWorksTool={isNewSolidWorksTool} />);
    open();
    fireEvent.click(screen.getByRole('button', { name: 'Create folder' }));
    await waitFor(() =>
      expect(document.getElementById('solidworks-pdm-sandbox-error')?.textContent).toMatch(
        guidance,
      ),
    );
  });

  it('handles a name conflict and marks a parent ineligible after an add-folder failure', async () => {
    create.mockRejectedValueOnce(new SolidworksApiError('Already exists', 409, 'sandbox_exists'));
    render(<SolidWorksPdmSandboxSetup {...props} />);
    open();
    fireEvent.click(screen.getByRole('button', { name: 'Create folder' }));
    await waitFor(() => expect(screen.getByText('Already exists')).toBeTruthy());
    fireEvent.change(screen.getByLabelText('Folder name'), { target: { value: 'Other' } });
    create.mockRejectedValueOnce(
      new SolidworksApiError('denied', 409, 'pdm_rights_missing', ['add_folders']),
    );
    fireEvent.click(screen.getByRole('button', { name: 'Create folder' }));
    await waitFor(() =>
      expect(document.getElementById('solidworks-pdm-sandbox-error')).toBeTruthy(),
    );
    const error = document.getElementById('solidworks-pdm-sandbox-error');
    expect(error?.textContent).toBe(
      'The PDM user is missing rights in \\First: add folders. Grant them in the PDM Administration tool.',
    );
    expect(error?.querySelector('code')?.textContent).toBe('\\First');
    expect(error?.textContent).not.toContain('Then use Check again.');
    expect((screen.getAllByRole('radio')[1] as HTMLInputElement).disabled).toBe(true);
    expect((screen.getAllByRole('radio')[2] as HTMLInputElement).checked).toBe(true);
    expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull();
  });

  it('focuses the error when the only parent is denied and clears the denial when rights change', async () => {
    create.mockRejectedValueOnce(
      new SolidworksApiError('denied', 409, 'pdm_rights_missing', ['add_folders']),
    );
    const { rerender } = render(<SolidWorksPdmSandboxSetup {...props} parents={[parents[1]]} />);
    open();
    fireEvent.click(screen.getByRole('button', { name: 'Create folder' }));
    await waitFor(() => {
      const error = document.getElementById('solidworks-pdm-sandbox-error');
      expect(document.activeElement).toBe(error);
      expect(error?.getAttribute('tabindex')).toBe('-1');
      expect(error?.textContent).toContain('Then use Check again.');
    });
    expect((screen.getByLabelText('Folder name') as HTMLInputElement).disabled).toBe(true);
    expect(
      (screen.getByRole('button', { name: 'Create folder' }) as HTMLButtonElement).disabled,
    ).toBe(true);
    rerender(<SolidWorksPdmSandboxSetup {...props} parents={[{ ...parents[1] }]} />);
    expect(
      (screen.getByRole('button', { name: 'Create folder' }) as HTMLButtonElement).disabled,
    ).toBe(true);
    rerender(
      <SolidWorksPdmSandboxSetup {...props} parents={[{ ...parents[1], canAddFolders: true }]} />,
    );
    expect(
      (screen.getByRole('button', { name: 'Create folder' }) as HTMLButtonElement).disabled,
    ).toBe(false);
    expect((screen.getByLabelText('Folder name') as HTMLInputElement).disabled).toBe(false);
  });

  it('offers another parent in the failure copy when multiple eligible parents remain', async () => {
    create.mockRejectedValueOnce(
      new SolidworksApiError('denied', 409, 'pdm_rights_missing', ['add_folders']),
    );
    render(
      <SolidWorksPdmSandboxSetup
        {...props}
        parents={[...parents, { path: '\\Third', canAddFolders: true }]}
      />,
    );
    open();
    fireEvent.click(screen.getByRole('button', { name: 'Create folder' }));
    await waitFor(() =>
      expect(document.getElementById('solidworks-pdm-sandbox-error')?.textContent).toContain(
        ', or choose another parent.',
      ),
    );
  });

  it('hides the preview when the name is invalid', () => {
    render(<SolidWorksPdmSandboxSetup {...props} />);
    open();
    expect(screen.getByText(/Will create/)).toBeTruthy();
    fireEvent.change(screen.getByLabelText('Folder name'), { target: { value: 'bad.' } });
    expect(screen.queryByText(/Will create/)).toBeNull();
  });
});
