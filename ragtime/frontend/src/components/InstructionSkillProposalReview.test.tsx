import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  InstructionSkillProposalReview,
  type InstructionSkillProposalReviewProps,
} from './InstructionSkillProposalReview';
import type { UserSpaceFileDiffViewProps } from './shared/UserSpaceFileDiffView';
import type { InstructionSkill, InstructionSkillProposal } from '@/types';
import { estimateTokens } from '@/utils/contextUsage';
import { renderSkillMarkdown, SKILL_PROPOSAL_DIFF_LINE_LIMIT } from '@/utils/instructionSkills';

const diffView = vi.hoisted(() => vi.fn((_props: UserSpaceFileDiffViewProps) => null));
vi.mock('./shared/UserSpaceFileDiffView', () => ({ UserSpaceFileDiffView: diffView }));

const currentSkill: InstructionSkill = {
  id: 'skill-1',
  owner_kind: 'tool',
  owner_id: 'tool-1',
  name: 'first',
  description: 'First skill',
  content: 'Body',
  mode: 'always',
  enabled: true,
  sort_order: 0,
  uri: 'skill://first',
  created_at: '',
  updated_at: '',
};

const proposal = (overrides: Partial<InstructionSkillProposal> = {}): InstructionSkillProposal => ({
  id: 'proposal-1',
  tool_id: 'tool-1',
  kind: 'new',
  status: 'pending',
  name: 'csv-export',
  description: 'Export CSV',
  content: 'Use the export button.',
  reason: 'The export needs a header row.',
  source: 'chat',
  source_route: null,
  proposed_by_id: 'user-1',
  proposed_by_name: 'Ada',
  target_skill_id: null,
  target_changed: false,
  reviewed_by_name: null,
  reviewed_at: null,
  published_skill_id: null,
  created_at: '2026-12-01T10:00:00Z',
  ...overrides,
});

const revision = (overrides: Partial<InstructionSkillProposal> = {}) =>
  proposal({
    kind: 'revision',
    name: 'first',
    description: 'First skill',
    content: 'Body',
    target_skill_id: 'skill-1',
    ...overrides,
  });

const renderReview = (props: Partial<InstructionSkillProposalReviewProps> = {}) =>
  render(
    <InstructionSkillProposalReview
      proposal={proposal()}
      currentSkill={null}
      toolName="SolidWorks"
      {...props}
    />,
  );

const lastDiffProps = () => diffView.mock.lastCall?.[0];
const bodyLines = (prefix: string, count: number) =>
  Array.from({ length: count }, (_, index) => `${prefix} line ${index}`).join('\n');
const metaValue = (label: string) =>
  screen.getByText(label, { selector: 'dt' }).nextElementSibling?.textContent;
const pillTexts = () =>
  Array.from(document.querySelectorAll('.instruction-proposal-pills .tool-badge')).map(
    (pill) => pill.textContent,
  );
const countsVisual = () =>
  document.querySelector('#instruction-proposal-diff-counts > [aria-hidden="true"]')?.textContent;
const countsSpoken = () =>
  document.querySelector('#instruction-proposal-diff-counts > .instruction-skills-visually-hidden')
    ?.textContent;
const sectionElement = () => document.querySelector<HTMLElement>('#instruction-proposal-review');
const elementById = (id: string) => document.getElementById(id);

afterEach(cleanup);
beforeEach(() => {
  diffView.mockClear();
});

describe('InstructionSkillProposalReview', () => {
  it('shows a new proposal with its pills, metadata and warning in one column', () => {
    renderReview({ proposal: proposal({ source: 'mcp', source_route: 'route-7' }) });

    expect(pillTexts()).toEqual(['Proposed', 'New skill']);
    expect(elementById('instruction-proposal-pills')?.children).toHaveLength(2);
    expect(metaValue('From')).toBe('Ada');
    expect(metaValue('Through')).toBe('MCP, route route-7');
    expect(metaValue('Received')).toBeTruthy();
    expect(elementById('instruction-proposal-reason')?.textContent).toBe(
      'The export needs a header row.',
    );
    expect(elementById('instruction-proposal-reason')?.hasAttribute('aria-labelledby')).toBe(false);
    expect(lastDiffProps()).toMatchObject({ focusableColumns: true });
    expect(elementById('instruction-proposal-publish-warning')?.textContent).toContain(
      'Publishing shows this text to everyone who can use SolidWorks.',
    );
    expect(elementById('instruction-proposal-diff-label')?.textContent).toBe('Proposed skill');
    expect(elementById('instruction-proposal-diff-counts')?.textContent).toBe(
      `≈ ${estimateTokens('Use the export button.')} tokens`,
    );
    expect(elementById('instruction-proposal-stale')).toBeNull();
    expect(elementById('instruction-proposal-target-deleted')).toBeNull();
  });

  it('passes the rendered SKILL.md to the diff view as a single column', () => {
    renderReview();

    const props = lastDiffProps();
    expect(props?.diff.status).toBe('A');
    expect(props?.diff.before_content).toBe('');
    expect(props?.diff.after_content).toBe(
      renderSkillMarkdown({
        name: 'csv-export',
        description: 'Export CSV',
        content: 'Use the export button.',
      }),
    );
    expect(props).toMatchObject({
      compact: true,
      maxLines: 16,
      beforeLabel: 'Current',
      afterLabel: 'Proposed',
      highlightSingleColumnChanges: false,
    });
    expect(elementById('instruction-proposal-diff')?.getAttribute('role')).toBe('group');
  });

  it('shows a revision in two columns with the line counts and an accessible label', () => {
    renderReview({
      proposal: revision({ content: 'Better body\nWith more' }),
      currentSkill,
    });
    const props = lastDiffProps();

    expect(pillTexts()).toEqual(['Proposed', 'Revision of first']);
    expect(elementById('instruction-proposal-diff-label')?.textContent).toBe('Changes');
    expect(countsVisual()).toBe('+2 −1');
    expect(countsSpoken()).toBe('2 lines added, 1 line removed');
    expect(lastDiffProps()).toMatchObject({ focusableColumns: true });
    expect(props?.diff.status).toBe('M');
    expect(props?.diff.before_content).toBe(renderSkillMarkdown(currentSkill));
    expect(props?.diff.after_content).toBe(
      renderSkillMarkdown({
        name: 'first',
        description: 'First skill',
        content: 'Better body\nWith more',
      }),
    );
    expect(props?.beforeLabel).toBe('Current');
    expect(props?.afterLabel).toBe('Proposed');
  });

  it('uses singular wording for one changed line', () => {
    renderReview({ proposal: revision({ content: 'Body!' }), currentSkill });

    expect(countsVisual()).toBe('+1 −1');
    expect(countsSpoken()).toBe('1 line added, 1 line removed');
  });

  it('shows the stale callout when the live target changed after the proposal', () => {
    renderReview({ proposal: revision({ target_changed: true }), currentSkill });

    expect(elementById('instruction-proposal-stale')?.textContent).toContain(
      'first changed after this proposal was made.',
    );
    expect(elementById('instruction-proposal-target-deleted')).toBeNull();
    expect(elementById('instruction-proposal-publish-warning')).not.toBeNull();
  });

  it('renders a revision whose target was deleted like a new proposal', () => {
    renderReview({ proposal: revision({ target_skill_id: null, name: 'first' }) });

    expect(pillTexts()).toEqual(['Proposed', 'Revision of first (deleted)']);
    expect(elementById('instruction-proposal-target-deleted')?.textContent).toBe(
      'first was deleted after this proposal was made. Publishing creates it again as a new skill.',
    );
    expect(elementById('instruction-proposal-stale')).toBeNull();
    expect(elementById('instruction-proposal-diff-label')?.textContent).toBe('Proposed skill');
    expect(lastDiffProps()?.diff.status).toBe('A');
  });

  it('shows both full texts side by side instead of a line diff when the revision is too large', () => {
    const lines = SKILL_PROPOSAL_DIFF_LINE_LIMIT;
    const longCurrent = { ...currentSkill, content: bodyLines('old', lines) };
    renderReview({
      proposal: revision({ content: bodyLines('new', lines) }),
      currentSkill: longCurrent,
    });

    expect(elementById('instruction-proposal-diff-too-large')?.textContent).toBe(
      'Too large to mark changes line by line. Showing both texts in full.',
    );
    expect(elementById('instruction-proposal-diff')).toBeNull();
    expect(elementById('instruction-proposal-diff-label')?.textContent).toBe('Changes');
    expect(countsVisual()).toBeUndefined();

    const fallback = elementById('instruction-proposal-diff-fallback');
    expect(fallback?.querySelectorAll(':scope > .tool-call-userspace-diff-card')).toHaveLength(2);
    const [currentProps, proposedProps] = diffView.mock.calls.map(([props]) => props);
    expect(currentProps).toMatchObject({
      beforeLabel: 'Current',
      afterLabel: 'Current',
      compact: true,
      maxLines: 16,
      highlightSingleColumnChanges: false,
      focusableColumns: true,
    });
    expect(currentProps?.diff).toMatchObject({ status: 'A', before_content: '' });
    expect(currentProps?.diff.after_content).toBe(renderSkillMarkdown(longCurrent));
    expect(proposedProps).toMatchObject({ beforeLabel: 'Proposed', afterLabel: 'Proposed' });
    expect(proposedProps?.diff.after_content).toContain(bodyLines('new', 3));
  });

  it('replaces the diff with a note when the proposal changes nothing', () => {
    renderReview({
      proposal: revision({ description: 'First skill', content: 'Body' }),
      currentSkill,
    });

    expect(elementById('instruction-proposal-no-changes')?.textContent).toBe(
      'Same as the current skill. Publishing changes nothing.',
    );
    expect(countsVisual()).toBe('+0 −0');
    expect(countsSpoken()).toBe('0 lines added, 0 lines removed');
    expect(elementById('instruction-proposal-diff')).toBeNull();
    expect(diffView).not.toHaveBeenCalled();
  });

  it('shows the built-in note only when the proposal replaces a built-in', () => {
    const { unmount } = renderReview();
    expect(elementById('instruction-proposal-builtin-note')).toBeNull();
    unmount();

    renderReview({ replacesBuiltin: true });
    expect(elementById('instruction-proposal-builtin-note')?.textContent).toBe(
      'Replaces the built-in skill of the same name.',
    );
  });

  it('announces a publish refusal in an alert', () => {
    renderReview({ error: 'A skill named `csv-export` already exists on this tool.' });

    expect(screen.getByRole('alert').id).toBe('instruction-proposal-error');
    expect(screen.getByRole('alert').textContent).toBe(
      'A skill named `csv-export` already exists on this tool.',
    );
  });

  it('exposes the busy state on the review section', () => {
    const { unmount } = renderReview();
    expect(sectionElement()?.getAttribute('aria-busy')).toBe('false');
    unmount();

    renderReview({ busy: true });
    expect(sectionElement()?.getAttribute('aria-busy')).toBe('true');
    expect(screen.getByRole('region', { name: 'Proposal: csv-export' })).toBe(sectionElement());
  });
});
