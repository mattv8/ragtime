import { diffLines } from 'diff';
import type {
  InstructionSkill,
  InstructionSkillCount,
  InstructionSkillMode,
  InstructionSkillProposal,
  InstructionSkillSummary,
  UserSpaceSnapshotFileDiff,
} from '@/types';

export const EMPTY_INSTRUCTION_SKILL_SUMMARY: InstructionSkillSummary = {
  tools: {},
  routes: {},
  proposals: {},
};
export const DEFAULT_MCP_ROUTE_OWNER_ID = 'default';

/** One row of `GET /indexes/tools/{tool_id}/skills/builtin`; shipped with Ragtime, read-only. */
export interface BuiltinInstructionSkill {
  name: string;
  description: string;
  mode: InstructionSkillMode;
  applies: boolean;
  reason: string | null;
  /** Server view of whether an admin skill with the same name exists (enabled or not). */
  overridden: boolean;
}

export type BuiltinInstructionSkillState = 'active' | 'inactive' | 'replaced';

/**
 * Built-in status as the dialog shows it. A same-name admin skill wins over
 * every other state. `adminSkillNames` is null while the admin list is not
 * known yet, and then the server's `overridden` flag decides.
 */
export function builtinSkillState(
  item: BuiltinInstructionSkill,
  adminSkillNames: ReadonlySet<string> | null,
): BuiltinInstructionSkillState {
  const replaced = adminSkillNames ? adminSkillNames.has(item.name) : item.overridden;
  if (replaced) return 'replaced';
  return item.applies ? 'active' : 'inactive';
}

export function countInstructionSkills(skills: InstructionSkill[]): InstructionSkillCount {
  return {
    total: skills.length,
    enabled: skills.filter((skill) => skill.enabled).length,
  };
}

/**
 * Skills menu description. Built-ins are never counted, so a SolidWorks tool with none says so.
 * Pending proposals are appended only when there are some.
 */
export function describeInstructionSkillCount(
  count: InstructionSkillCount | undefined,
  toolType?: string | null,
  proposed = 0,
): string {
  const attached =
    count && count.total > 0 ? `${count.total} attached, ${count.enabled} enabled` : null;
  const base = attached ?? (toolType === 'solidworks' ? 'Built-in skills only' : null);
  if (proposed === 0) return base ?? 'None yet';
  const proposedText = `${proposed} proposed`;
  return base ? `${base}, ${proposedText}` : proposedText;
}

/**
 * Markdown for a skill, matching `render_skill_markdown` in ragtime/skills/contract.py.
 * JSON string literals are valid YAML scalars, so `JSON.stringify` quotes the description the way Python's `json.dumps` does.
 */
export function renderSkillMarkdown(
  skill: Pick<InstructionSkill, 'name' | 'description' | 'content'>,
): string {
  return `---\nname: ${skill.name}\ndescription: ${JSON.stringify(skill.description)}\n---\n\n${skill.content.trim()}\n`;
}

function renderProposalMarkdown(proposal: InstructionSkillProposal, name: string): string {
  return renderSkillMarkdown({
    name,
    description: proposal.description,
    content: proposal.content,
  });
}

// Same line counting as calculateDiffLineCounts in components/shared/UserSpaceFileDiffView.tsx,
// kept here so this module does not import the CodeMirror-based view.
function countDiffLines(before: string, after: string): { additions: number; deletions: number } {
  let additions = 0;
  let deletions = 0;
  for (const change of diffLines(before, after)) {
    const raw = change.value;
    const lines = raw.endsWith('\n') ? raw.slice(0, -1).split('\n') : raw.split('\n');
    if (change.added) additions += lines.length;
    else if (change.removed) deletions += lines.length;
  }
  return { additions, deletions };
}

/**
 * Combined line count of the two rendered SKILL.md texts above which a revision is shown
 * as two full texts instead of a line-by-line diff. The line diff is quadratic in the worst case.
 */
export const SKILL_PROPOSAL_DIFF_LINE_LIMIT = 2_000;

const NO_LINE_COUNTS = { additions: 0, deletions: 0 };

interface SkillProposalTexts {
  name: string;
  beforeContent: string;
  afterContent: string;
}

function renderProposalTexts(
  proposal: InstructionSkillProposal,
  currentSkill: InstructionSkill | null,
): SkillProposalTexts {
  const name = currentSkill?.name ?? proposal.name;
  return {
    name,
    beforeContent: currentSkill ? renderSkillMarkdown(currentSkill) : '',
    afterContent: renderProposalMarkdown(proposal, name),
  };
}

function countTextLines(text: string): number {
  if (!text) return 0;
  const lines = text.split('\n').length;
  return text.endsWith('\n') ? lines - 1 : lines;
}

/** Only a comparison against a live skill is bounded; a new proposal compares against nothing. */
function exceedsDiffLineLimit({ beforeContent, afterContent }: SkillProposalTexts): boolean {
  if (!beforeContent) return false;
  return (
    countTextLines(beforeContent) + countTextLines(afterContent) > SKILL_PROPOSAL_DIFF_LINE_LIMIT
  );
}

export function isSkillProposalDiffTooLarge(
  proposal: InstructionSkillProposal,
  currentSkill: InstructionSkill | null,
): boolean {
  return exceedsDiffLineLimit(renderProposalTexts(proposal, currentSkill));
}

function createSkillFileDiff(
  name: string,
  beforeContent: string,
  afterContent: string,
  status: UserSpaceSnapshotFileDiff['status'],
  { additions, deletions }: { additions: number; deletions: number },
): UserSpaceSnapshotFileDiff {
  const path = `${name}/SKILL.md`;
  return {
    workspace_id: '',
    snapshot_id: '',
    path,
    status,
    before_path: path,
    after_path: path,
    before_content: beforeContent,
    after_content: afterContent,
    additions,
    deletions,
    is_binary: false,
    is_deleted_in_current: false,
    is_untracked_in_current: false,
  };
}

/**
 * The SKILL.md a proposal would publish, diffed against the live skill it would replace.
 * A new proposal, or a revision whose target is gone, diffs against nothing.
 * Revisions above the line limit get zero counts and no line diff.
 */
export function buildSkillProposalDiff(
  proposal: InstructionSkillProposal,
  currentSkill: InstructionSkill | null,
): UserSpaceSnapshotFileDiff {
  const texts = renderProposalTexts(proposal, currentSkill);
  const counts = exceedsDiffLineLimit(texts)
    ? NO_LINE_COUNTS
    : countDiffLines(texts.beforeContent, texts.afterContent);
  return createSkillFileDiff(
    texts.name,
    texts.beforeContent,
    texts.afterContent,
    currentSkill ? 'M' : 'A',
    counts,
  );
}

/**
 * The two texts of an oversized revision, each as its own single-column diff (no
 * before content, so no line diff runs): the live skill, then the proposed one.
 */
export function buildOversizedSkillProposalDiffs(
  proposal: InstructionSkillProposal,
  currentSkill: InstructionSkill | null,
): { current: UserSpaceSnapshotFileDiff; proposed: UserSpaceSnapshotFileDiff } {
  const { name, beforeContent, afterContent } = renderProposalTexts(proposal, currentSkill);
  return {
    current: createSkillFileDiff(name, '', beforeContent, 'A', NO_LINE_COUNTS),
    proposed: createSkillFileDiff(name, '', afterContent, 'A', NO_LINE_COUNTS),
  };
}

export function describeProposalSource(proposal: InstructionSkillProposal): string {
  if (proposal.source === 'chat') return 'In-app chat';
  if (!proposal.source_route || proposal.source_route === 'default') return 'MCP, default route';
  return `MCP, route ${proposal.source_route}`;
}

/** False only when publishing would leave the live skill's SKILL.md unchanged. */
export function proposalHasChanges(
  proposal: InstructionSkillProposal,
  currentSkill: InstructionSkill | null,
): boolean {
  if (!currentSkill) return true;
  return renderSkillMarkdown(currentSkill) !== renderProposalMarkdown(proposal, currentSkill.name);
}

// Closing the skills dialog returns focus to its opener; when that opener was
// removed (for example a context-menu item), focus falls back to the owner's card.
export function restoreFocusIfLost(fallbackId: string): void {
  window.setTimeout(() => {
    const active = document.activeElement;
    if (!active || active === document.body) {
      document.getElementById(fallbackId)?.focus();
    }
  }, 0);
}
