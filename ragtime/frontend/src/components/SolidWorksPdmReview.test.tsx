import { afterEach, describe, expect, it } from 'vitest';
import { cleanup, render } from '@testing-library/react';
import type { SolidworksHostStatus } from '../api/solidworks';
import type { ToolConfig } from '../types/api';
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
    expect(root.textContent).toContain('Search index (SQL)');
    expect(root.textContent).toContain('SQL user sql.reader');
    expect(root.textContent).toContain('Vault files (Windows PDM)');
    expect(root.textContent).toContain('Logged in as windows.user');
    expect(root.querySelector('[data-sw-review-row="vault-access"]')?.textContent).toBe('Can read');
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
    expect(document.body.textContent).toContain('Missing rights');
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
    expect(document.body.textContent).toContain('No folders approved');
    expect(document.querySelector('#solidworks-review-pdm-vault-a')).not.toBeNull();
  });

  it('shows extra write information when changes are off', () => {
    show({ links: [links[0]], targets, rightsMap: { a: { ...rights, extraWriteInfo: true } } });
    expect(document.querySelector('[data-sw-review-row="extra-write"]')?.textContent).toBe(
      'Can also write',
    );
  });
});
