import { afterEach, describe, expect, it } from 'vitest';
import { cleanup, render } from '@testing-library/react';
import type { SolidworksHostStatus } from '../api/solidworks';
import type { ToolConfig } from '../types/api';
import { IDLE_WRITE_CHECK } from '../utils/solidworksPdmAccess';
import { FOLDER_RIGHTS_LABEL } from '../utils/solidworksPdmRights';
import { SolidWorksPdmReview, type SolidWorksPdmReviewProps } from './SolidWorksPdmReview';

const tool = (id: string, database: string) =>
  ({
    id,
    name: `PDM ${database}`,
    tool_type: 'solidworks_pdm',
    enabled: true,
    connection_config: { database, user: 'sql.reader' },
  }) as ToolConfig;
const status = {
  last_indexed: '2026-11-19T10:00:00Z',
  document_count: 10,
  embedding_count: 10,
  current_job: null,
};
const host = {
  running: true,
  pdm: {
    client_installed: true,
    views: [
      { vault: 'Alpha', root: 'C:\\Alpha', logged_in: true, user: 'windows.user' },
      { vault: 'Beta', root: 'C:\\Beta', logged_in: true, user: 'windows.user' },
    ],
  },
} as SolidworksHostStatus;
const links = [
  { pdm_tool_id: 'a', allow_write: false, approved_folders: [] },
  { pdm_tool_id: 'b', allow_write: true, approved_folders: ['\\Parts'] },
];
const targets = { a: { tool: tool('a', 'Alpha'), status }, b: { tool: tool('b', 'Beta'), status } };
const rights = {
  root: 'ok' as const,
  folders: {},
  user: 'windows.user',
  extraWriteInfo: false,
  rootWriteReady: false,
  addFolders: {},
};
const show = (props: Partial<SolidWorksPdmReviewProps> = {}) =>
  render(<SolidWorksPdmReview hostStatus={host} {...props} />);

describe('SolidWorksPdmReview', () => {
  afterEach(cleanup);

  it('shows settled unknown status without a perpetual checking spinner', () => {
    show({ links: [links[0]], targets: { a: { ...targets.a, status: null } } });
    const vault = document.querySelector('#solidworks-review-pdm-vault-a')!;
    expect(vault.textContent).not.toContain('Checking…');
    expect(vault.textContent).toContain('Not checked');
  });

  it('retains a machine failure when index status is unknown', () => {
    const noClient = { ...host, pdm: { ...host.pdm!, client_installed: false } };
    show({
      hostStatus: noClient,
      links: [links[0]],
      targets: { a: { ...targets.a, status: null } },
    });
    const vault = document.querySelector('#solidworks-review-pdm-vault-a')!;
    expect(vault.textContent).toContain('No PDM client');
    expect(vault.textContent).not.toContain('Checking…');
  });

  it('keeps the indexing indicator for a live job', () => {
    const indexing = { ...status, current_job: { status: 'indexing' } } as unknown as typeof status;
    show({ links: [links[0]], targets: { a: { ...targets.a, status: indexing } } });
    expect(document.querySelector('#solidworks-review-pdm-vault-a')?.textContent).toContain(
      'Indexing…',
    );
  });

  it('shows an empty review', () => {
    show();
    expect(document.querySelector('#solidworks-review-pdm')?.textContent).toBe(
      'PDM vaultsNot linked',
    );
  });

  it('shows a healthy vault with separate SQL and Windows details', () => {
    show({ links: [links[0]], targets, rightsMap: { a: rights } });
    const root = document.querySelector('#solidworks-review-pdm')!;
    expect(root.textContent).toContain('1 vault linked.');
    expect(root.textContent).toContain('Search index');
    expect(root.textContent).toContain('Read-only SQL sql.reader');
    expect(root.textContent).toContain('Agent computer');
    expect(root.textContent).toContain('Vault login');
    expect(root.textContent).toContain('Logged in as windows.user');
    expect(root.textContent).not.toContain('Can read');
    expect(root.textContent).not.toMatch(/[·•|]/);
  });

  it('summarizes one warning and folder rights', () => {
    show({
      links: [links[1]],
      targets,
      rightsMap: { b: { ...rights, folders: { '\\parts': 'missing_write' } } },
    });
    expect(document.body.textContent).toContain(
      "1 vault linked, 1 needs attention. Warnings don't block saving.",
    );
    expect(
      document.querySelector('#solidworks-review-pdm-folders-b li')?.getAttribute('data-sw-rights'),
    ).toBe('missing_write');
    expect(document.body.textContent).toContain(FOLDER_RIGHTS_LABEL.missing_write);
  });

  it('summarizes two vaults with one warning', () => {
    show({
      links,
      targets,
      rightsMap: { a: rights, b: { ...rights, folders: { '\\parts': 'not_found' } } },
    });
    expect(document.body.textContent).toContain('2 vaults linked, 1 needs attention.');
    expect(document.querySelectorAll('[data-sw-review-vault]')).toHaveLength(2);
  });

  it('shows missing, loading and failed tools distinctly', () => {
    const { rerender } = show({ links: [links[0]], resolutions: { a: 'missing' } });
    expect(document.body.textContent).toContain('Tool not found');
    expect(document.querySelectorAll('.sw-message')).toHaveLength(1);
    rerender(
      <SolidWorksPdmReview hostStatus={host} links={[links[0]]} resolutions={{ a: 'failed' }} />,
    );
    expect(document.body.textContent).toContain('could not be loaded');
    rerender(<SolidWorksPdmReview hostStatus={host} links={[links[0]]} />);
    expect(document.body.textContent).toContain('Loading PDM tool');
  });

  it('supports legacy single-link props', () => {
    show({
      link: { pdm_tool_id: 'a', approved_folders: [] },
      allowChanges: true,
      target: targets.a,
      rights,
    });
    expect(document.body.textContent).toContain('no folders are approved');
    expect(document.querySelector('#solidworks-review-pdm-vault-a')).not.toBeNull();
  });

  it('does not show extra write information when changes are off', () => {
    show({ links: [links[0]], targets, rightsMap: { a: { ...rights, extraWriteInfo: true } } });
    expect(document.body.textContent).not.toContain('Can also write');
  });

  it('warns when changes are on and login fails', () => {
    show({
      links: [links[1]],
      targets,
      accessMap: { b: { access: 'login_failed', writeCheck: IDLE_WRITE_CHECK } },
    });
    expect(document.body.textContent).toContain('Not logged in to Beta');
    expect(document.body.textContent).toContain(
      "Changes are on but can't be used until the vault login works.",
    );
    expect(document.querySelector('#solidworks-review-pdm-vault-b')?.textContent).toMatch(
      /SolidWorks PDM step.*Check again/,
    );
  });

  it('shows the verified write check', () => {
    show({
      links: [links[1]],
      targets,
      rightsMap: { b: rights },
      accessMap: {
        b: {
          access: 'ready',
          writeCheck: { ...IDLE_WRITE_CHECK, status: 'verified', rootReady: true },
        },
      },
    });
    expect(document.body.textContent).toContain('Folder rights OK in the vault root');
    const caveat = Array.from(document.querySelectorAll('.sw-muted')).find(
      (element) => element.textContent === 'Workflow-state permissions were not checked.',
    );
    expect(caveat).toBeTruthy();
    expect(document.body.textContent).not.toContain("Changes are on but can't be used");
  });

  it('hides stale write success when read access becomes denied', () => {
    const accessMap = {
      b: {
        access: 'ready' as const,
        writeCheck: { ...IDLE_WRITE_CHECK, status: 'verified' as const, rootReady: true },
      },
    };
    const { rerender } = show({ links: [links[1]], targets, rightsMap: { b: rights }, accessMap });
    const vault = document.querySelector('#solidworks-review-pdm-vault-b')!;
    expect(vault.textContent).toContain('Folder rights OK in the vault root');
    rerender(
      <SolidWorksPdmReview
        hostStatus={host}
        links={[links[1]]}
        targets={targets}
        rightsMap={{ b: { ...rights, root: 'no_read' } }}
        accessMap={accessMap}
      />,
    );
    expect(vault.textContent).toContain('Cannot read vault');
    expect(vault.textContent).not.toContain('Folder rights OK in the vault root');
    expect(vault.textContent).not.toContain('Workflow-state permissions were not checked.');
  });

  it('hides write guidance when read access is denied', () => {
    show({
      links: [links[1]],
      targets,
      rightsMap: { b: { ...rights, root: 'no_read' } },
      accessMap: { b: { access: 'ready', writeCheck: { ...IDLE_WRITE_CHECK, status: 'none' } } },
    });
    const vault = document.querySelector('#solidworks-review-pdm-vault-b')!;
    expect(vault.textContent).not.toContain('No folder with add and check-out rights');
    expect(vault.textContent).not.toContain('Grant Add file and Check out');
  });

  it.each(['none', 'error'] as const)('does not blame login for write status %s', (status) => {
    show({
      links: [links[1]],
      targets,
      rightsMap: { b: rights },
      accessMap: { b: { access: 'ready', writeCheck: { ...IDLE_WRITE_CHECK, status } } },
    });
    expect(document.body.textContent).toContain(
      status === 'none' ? 'No folder with add and check-out rights' : "Couldn't check write access",
    );
    expect(document.body.textContent).not.toContain("Changes are on but can't be used");
    expect(document.body.textContent).not.toContain('Folder rights OK');
    expect(document.body.textContent).not.toContain('Workflow-state permissions were not checked.');
    if (status === 'none') {
      expect(document.body.textContent).toContain('No write rights');
      expect(document.body.textContent).toContain(
        "Changes are on but windows.user can't add or check out in the approved folders. Changes will be refused.",
      );
      expect(document.querySelector('#solidworks-review-pdm-vault-b')?.textContent).toMatch(
        /SolidWorks PDM step.*Check again/,
      );
    } else {
      expect(document.body.textContent).not.toContain('Changes will be refused');
    }
  });

  it('does not blame login for read failure or while checking', () => {
    const { rerender } = show({
      links: [links[1]],
      targets,
      rightsMap: { b: { ...rights, root: 'no_read' } },
      accessMap: { b: { access: 'ready', writeCheck: IDLE_WRITE_CHECK } },
    });
    expect(document.body.textContent).toContain('Cannot read the vault');
    expect(document.querySelector('#solidworks-review-pdm-vault-b')?.textContent).toMatch(
      /SolidWorks PDM step.*Check again/,
    );
    expect(document.body.textContent).not.toContain("Changes are on but can't be used");
    rerender(
      <SolidWorksPdmReview
        hostStatus={host}
        links={[links[1]]}
        targets={targets}
        accessMap={{ b: { access: 'checking', writeCheck: IDLE_WRITE_CHECK } }}
      />,
    );
    expect(document.body.textContent).not.toContain("Changes are on but can't be used");
  });

  it('falls back to machine state when the access map has no entry', () => {
    show({ hostStatus: null, links: [links[1]], targets, accessMap: {} });
    expect(document.body.textContent).toContain('Login not checked');
    expect(document.body.textContent).toContain(
      "Changes are on but can't be used until the vault login works.",
    );
    expect(document.body.textContent).toContain('Vault view root Unknown');
  });

  it('matches the detail naming and missing view root', () => {
    const { rerender } = show({ links: [links[0]], targets });
    expect(document.body.textContent).not.toContain('via PDM Alpha');
    const named = { ...targets.a, tool: { ...targets.a.tool, name: 'Custom tool' } };
    const noViews = { ...host, pdm: { ...host.pdm!, views: [] } } as SolidworksHostStatus;
    rerender(
      <SolidWorksPdmReview hostStatus={noViews} links={[links[0]]} targets={{ a: named }} />,
    );
    expect(document.body.textContent).toContain('via Custom tool');
    expect(document.body.textContent).toContain('Vault view root None');
    expect(document.querySelector('#solidworks-review-pdm-vault-a')?.textContent).toMatch(
      /SolidWorks step.*Check again/,
    );
  });

  it('uses the fallback PDM user for missing write rights', () => {
    show({
      hostStatus: null,
      links: [links[1]],
      targets,
      accessMap: { b: { access: 'ready', writeCheck: { ...IDLE_WRITE_CHECK, status: 'none' } } },
    });
    expect(document.body.textContent).toContain(
      "Changes are on but the PDM user can't add or check out in the approved folders. Changes will be refused.",
    );
  });
});
