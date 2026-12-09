import { diffLines } from 'diff';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { InstructionSkill, InstructionSkillProposal } from '@/types';
import {
  buildOversizedSkillProposalDiffs,
  buildSkillProposalDiff,
  builtinSkillState,
  describeInstructionSkillCount,
  describeProposalSource,
  isSkillProposalDiffTooLarge,
  proposalHasChanges,
  renderSkillMarkdown,
  SKILL_PROPOSAL_DIFF_LINE_LIMIT,
  type BuiltinInstructionSkill,
} from './instructionSkills';

vi.mock('diff', async (importOriginal) => {
  const actual = await importOriginal<typeof import('diff')>();
  return { ...actual, diffLines: vi.fn(actual.diffLines) };
});

const builtin = (overrides: Partial<BuiltinInstructionSkill> = {}): BuiltinInstructionSkill => ({
  name: 'solidworks-scripts',
  description: 'Edit a copy with a script.',
  mode: 'on_demand',
  applies: true,
  reason: null,
  overridden: false,
  ...overrides,
});

const skill = (overrides: Partial<InstructionSkill> = {}): InstructionSkill => ({
  id: 'skill-1',
  owner_kind: 'tool',
  owner_id: 'tool-1',
  name: 'solidworks-notes',
  description: 'Old description',
  content: 'Old body',
  mode: 'on_demand',
  enabled: true,
  sort_order: 0,
  uri: 'skill://tool/tool-1/solidworks-notes',
  created_at: '2026-12-01T00:00:00Z',
  updated_at: '2026-12-01T00:00:00Z',
  ...overrides,
});

const proposal = (overrides: Partial<InstructionSkillProposal> = {}): InstructionSkillProposal => ({
  id: 'proposal-1',
  tool_id: 'tool-1',
  kind: 'new',
  status: 'pending',
  name: 'solidworks-units',
  description: 'Check units before export',
  content: 'Use millimetres.',
  reason: 'The export failed on inches.',
  source: 'mcp',
  source_route: null,
  proposed_by_id: 'user-1',
  proposed_by_name: 'Ada',
  target_skill_id: null,
  target_changed: false,
  reviewed_by_name: null,
  reviewed_at: null,
  published_skill_id: null,
  created_at: '2026-12-08T09:00:00Z',
  ...overrides,
});

describe('builtinSkillState', () => {
  it('reports active and not-active built-ins', () => {
    expect(builtinSkillState(builtin(), new Set())).toBe('active');
    expect(builtinSkillState(builtin({ applies: false }), new Set())).toBe('inactive');
  });

  it('lets an admin skill with the same name replace the built-in, enabled or not', () => {
    expect(builtinSkillState(builtin(), new Set(['solidworks-scripts']))).toBe('replaced');
    expect(builtinSkillState(builtin({ applies: false }), new Set(['solidworks-scripts']))).toBe(
      'replaced',
    );
  });

  it('falls back to the server flag while the admin list is unknown', () => {
    expect(builtinSkillState(builtin({ overridden: true }), null)).toBe('replaced');
    expect(builtinSkillState(builtin({ overridden: false }), null)).toBe('active');
  });
});

describe('describeInstructionSkillCount', () => {
  it('says built-ins only for an empty SolidWorks tool', () => {
    expect(describeInstructionSkillCount(undefined, 'solidworks')).toBe('Built-in skills only');
    expect(describeInstructionSkillCount({ total: 0, enabled: 0 }, 'solidworks')).toBe(
      'Built-in skills only',
    );
  });

  it('keeps the existing copy for other tools', () => {
    expect(describeInstructionSkillCount({ total: 0, enabled: 0 }, 'ssh_shell')).toBe('None yet');
    expect(describeInstructionSkillCount(undefined)).toBe('None yet');
  });

  it('counts admin skills only', () => {
    expect(describeInstructionSkillCount({ total: 3, enabled: 2 }, 'solidworks')).toBe(
      '3 attached, 2 enabled',
    );
  });

  it('appends pending proposals to skills', () => {
    expect(describeInstructionSkillCount({ total: 2, enabled: 2 }, 'ssh_shell', 2)).toBe(
      '2 attached, 2 enabled, 2 proposed',
    );
  });

  it('shows only the proposal count when a tool has no skills', () => {
    expect(describeInstructionSkillCount({ total: 0, enabled: 0 }, 'ssh_shell', 2)).toBe(
      '2 proposed',
    );
    expect(describeInstructionSkillCount(undefined, undefined, 1)).toBe('1 proposed');
  });

  it('keeps the built-in note before proposals on a SolidWorks tool with no skills', () => {
    expect(describeInstructionSkillCount({ total: 0, enabled: 0 }, 'solidworks', 2)).toBe(
      'Built-in skills only, 2 proposed',
    );
  });

  it('leaves the copy unchanged when nothing is proposed', () => {
    expect(describeInstructionSkillCount({ total: 2, enabled: 2 }, 'ssh_shell', 0)).toBe(
      '2 attached, 2 enabled',
    );
    expect(describeInstructionSkillCount({ total: 0, enabled: 0 }, 'ssh_shell', 0)).toBe(
      'None yet',
    );
  });
});

describe('renderSkillMarkdown', () => {
  it('renders frontmatter and trims the body', () => {
    expect(
      renderSkillMarkdown({
        name: 'solidworks-units',
        description: 'Units',
        content: '\nBody\n\n',
      }),
    ).toBe('---\nname: solidworks-units\ndescription: "Units"\n---\n\nBody\n');
  });

  it('quotes the description like Python json.dumps with ensure_ascii=False', () => {
    expect(
      renderSkillMarkdown({
        name: 'solidworks-units',
        description: 'Say "hi"\nnow — café',
        content: 'Body',
      }),
    ).toBe('---\nname: solidworks-units\ndescription: "Say \\"hi\\"\\nnow — café"\n---\n\nBody\n');
  });
});

describe('buildSkillProposalDiff', () => {
  it('diffs a new proposal against nothing', () => {
    const diff = buildSkillProposalDiff(proposal(), null);

    expect(diff.path).toBe('solidworks-units/SKILL.md');
    expect(diff.before_path).toBe('solidworks-units/SKILL.md');
    expect(diff.after_path).toBe('solidworks-units/SKILL.md');
    expect(diff.status).toBe('A');
    expect(diff.before_content).toBe('');
    expect(diff.after_content).toBe(
      renderSkillMarkdown({
        name: 'solidworks-units',
        description: 'Check units before export',
        content: 'Use millimetres.',
      }),
    );
    expect(diff.additions).toBe(6);
    expect(diff.deletions).toBe(0);
    expect(diff.is_binary).toBe(false);
    expect(diff.is_deleted_in_current).toBe(false);
    expect(diff.is_untracked_in_current).toBe(false);
  });

  it('diffs a revision against the live skill and keeps the live name', () => {
    const diff = buildSkillProposalDiff(
      proposal({
        kind: 'revision',
        name: 'renamed-in-proposal',
        description: 'New description',
        content: 'New body',
      }),
      skill(),
    );

    expect(diff.path).toBe('solidworks-notes/SKILL.md');
    expect(diff.status).toBe('M');
    expect(diff.before_content).toBe(renderSkillMarkdown(skill()));
    expect(diff.after_content).toContain('name: solidworks-notes\n');
    expect(diff.after_content).toContain('description: "New description"\n');
    expect(diff.additions).toBe(2);
    expect(diff.deletions).toBe(2);
  });
});

// The rendered SKILL.md has five lines of frontmatter and a blank line before its body.
const FRONTMATTER_LINES = 5;
const bodyLines = (prefix: string, count: number) =>
  Array.from({ length: count }, (_, index) => `${prefix} line ${index}`).join('\n');

describe('oversized revisions', () => {
  beforeEach(() => {
    vi.mocked(diffLines).mockClear();
  });

  const revisionOf = (content: string) =>
    proposal({ kind: 'revision', name: 'solidworks-notes', content });

  it('exposes the line limit the review pane relies on', () => {
    expect(SKILL_PROPOSAL_DIFF_LINE_LIMIT).toBe(2_000);
  });

  it('skips the line diff when the two texts together exceed the limit', () => {
    const lines = SKILL_PROPOSAL_DIFF_LINE_LIMIT / 2 - FRONTMATTER_LINES + 1;
    const current = skill({ content: bodyLines('old', lines) });
    const next = revisionOf(bodyLines('new', lines));

    expect(isSkillProposalDiffTooLarge(next, current)).toBe(true);
    const diff = buildSkillProposalDiff(next, current);

    expect(diffLines).not.toHaveBeenCalled();
    expect(diff.additions).toBe(0);
    expect(diff.deletions).toBe(0);
    expect(diff.before_content).toBe(renderSkillMarkdown(current));
  });

  it('still runs the line diff at exactly the limit', () => {
    const lines = SKILL_PROPOSAL_DIFF_LINE_LIMIT / 2 - FRONTMATTER_LINES;
    const current = skill({ content: bodyLines('old', lines) });
    const next = proposal({
      kind: 'revision',
      name: 'solidworks-notes',
      description: current.description,
      content: bodyLines('new', lines),
    });

    expect(isSkillProposalDiffTooLarge(next, current)).toBe(false);
    const diff = buildSkillProposalDiff(next, current);

    expect(diffLines).toHaveBeenCalledTimes(1);
    expect(diff.deletions).toBe(lines);
    expect(diff.additions).toBe(lines);
  });

  it('never treats a new proposal or a deleted target as too large', () => {
    const longText = bodyLines('new', SKILL_PROPOSAL_DIFF_LINE_LIMIT * 2);

    expect(isSkillProposalDiffTooLarge(proposal({ content: longText }), null)).toBe(false);
    expect(isSkillProposalDiffTooLarge(revisionOf(longText), null)).toBe(false);
  });

  it('builds the two full texts as single-column diffs with no line counts', () => {
    const lines = SKILL_PROPOSAL_DIFF_LINE_LIMIT;
    const current = skill({ content: bodyLines('old', lines) });
    const next = revisionOf(bodyLines('new', lines));

    const { current: currentDiff, proposed } = buildOversizedSkillProposalDiffs(next, current);

    expect(diffLines).not.toHaveBeenCalled();
    for (const diff of [currentDiff, proposed]) {
      expect(diff.status).toBe('A');
      expect(diff.before_content).toBe('');
      expect(diff.path).toBe('solidworks-notes/SKILL.md');
      expect(diff.additions).toBe(0);
      expect(diff.deletions).toBe(0);
    }
    expect(currentDiff.after_content).toBe(renderSkillMarkdown(current));
    expect(proposed.after_content).toBe(
      renderSkillMarkdown({
        name: 'solidworks-notes',
        description: 'Check units before export',
        content: next.content,
      }),
    );
  });
});

describe('proposalHasChanges', () => {
  it('is true for a new proposal', () => {
    expect(proposalHasChanges(proposal(), null)).toBe(true);
  });

  it('is false when the proposal matches the live skill, ignoring trailing whitespace', () => {
    const current = skill({ description: 'Same', content: 'Same body' });

    expect(
      proposalHasChanges(
        proposal({ kind: 'revision', description: 'Same', content: 'Same body\n' }),
        current,
      ),
    ).toBe(false);
  });

  it('is true when the description or body differs', () => {
    const current = skill({ description: 'Same', content: 'Same body' });

    expect(proposalHasChanges(proposal({ description: 'Other' }), current)).toBe(true);
    expect(proposalHasChanges(proposal({ content: 'Other body' }), current)).toBe(true);
  });
});

describe('describeProposalSource', () => {
  it('names the in-app chat', () => {
    expect(describeProposalSource(proposal({ source: 'chat', source_route: null }))).toBe(
      'In-app chat',
    );
  });

  it('names the default MCP route when there is no route or it is default', () => {
    expect(describeProposalSource(proposal({ source_route: null }))).toBe('MCP, default route');
    expect(describeProposalSource(proposal({ source_route: 'default' }))).toBe(
      'MCP, default route',
    );
  });

  it('names a specific MCP route', () => {
    expect(describeProposalSource(proposal({ source_route: 'route-7' }))).toBe(
      'MCP, route route-7',
    );
  });
});
