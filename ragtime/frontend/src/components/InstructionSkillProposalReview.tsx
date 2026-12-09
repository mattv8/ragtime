import { useMemo } from 'react';
import { AlertTriangle } from 'lucide-react';
import { UserSpaceFileDiffView } from './shared/UserSpaceFileDiffView';
import type {
  InstructionSkill,
  InstructionSkillProposal,
  UserSpaceSnapshotFileDiff,
} from '@/types';
import { estimateTokens } from '@/utils/contextUsage';
import { formatChatTimestamp } from '@/utils/format';
import {
  buildOversizedSkillProposalDiffs,
  buildSkillProposalDiff,
  describeProposalSource,
  isSkillProposalDiffTooLarge,
  proposalHasChanges,
} from '@/utils/instructionSkills';

const DIFF_MAX_LINES = 16;
const DIFF_VIEW_OPTIONS = {
  compact: true,
  maxLines: DIFF_MAX_LINES,
  highlightSingleColumnChanges: false,
  focusableColumns: true,
} as const;
const TIMESTAMP_ZONE_PATTERN = /(?:Z|[+-]\d{2}:\d{2})$/i;
const TIMESTAMP_DETAIL_OPTIONS: Intl.DateTimeFormatOptions = {
  dateStyle: 'medium',
  timeStyle: 'short',
};

export interface InstructionSkillProposalReviewProps {
  proposal: InstructionSkillProposal;
  /** The live target of a revision, else null. */
  currentSkill: InstructionSkill | null;
  toolName: string;
  replacesBuiltin?: boolean;
  busy?: boolean;
  error?: string;
}

interface OversizedDiffs {
  current: UserSpaceSnapshotFileDiff;
  proposed: UserSpaceSnapshotFileDiff;
}

function pluralize(count: number, singular: string): string {
  return `${count} ${singular}${count === 1 ? '' : 's'}`;
}

function parseTimestamp(value: string): Date | null {
  const normalized = value.trim();
  const date = new Date(TIMESTAMP_ZONE_PATTERN.test(normalized) ? normalized : `${normalized}Z`);
  return Number.isNaN(date.getTime()) ? null : date;
}

function ReviewCallout({ id, children }: { id: string; children: string }) {
  return (
    <div
      id={id}
      className="tool-access-callout tool-access-callout-warning instruction-proposal-callout"
      role="note"
    >
      <AlertTriangle size={14} aria-hidden="true" />
      <p>{children}</p>
    </div>
  );
}

function FallbackDiffCard({ diff, label }: { diff: UserSpaceSnapshotFileDiff; label: string }) {
  return (
    <div className="tool-call-userspace-diff-card instruction-proposal-diff-card">
      <UserSpaceFileDiffView
        diff={diff}
        beforeLabel={label}
        afterLabel={label}
        {...DIFF_VIEW_OPTIONS}
      />
    </div>
  );
}

function OversizedDiffFallback({ diffs }: { diffs: OversizedDiffs }) {
  return (
    <>
      <p id="instruction-proposal-diff-too-large" className="field-help">
        Too large to mark changes line by line. Showing both texts in full.
      </p>
      <div id="instruction-proposal-diff-fallback">
        <FallbackDiffCard diff={diffs.current} label="Current" />
        <FallbackDiffCard diff={diffs.proposed} label="Proposed" />
      </div>
    </>
  );
}

export function InstructionSkillProposalReview({
  proposal,
  currentSkill,
  toolName,
  replacesBuiltin = false,
  busy = false,
  error,
}: InstructionSkillProposalReviewProps) {
  const skillName = currentSkill?.name ?? proposal.name;
  const isRevision = proposal.kind === 'revision';
  const targetDeleted = isRevision && proposal.target_skill_id === null;
  const comparesToTarget = isRevision && !targetDeleted;
  const hasChanges = proposalHasChanges(proposal, currentSkill);
  const oversized = isSkillProposalDiffTooLarge(proposal, currentSkill);
  const diff = useMemo(
    () => buildSkillProposalDiff(proposal, currentSkill),
    [proposal, currentSkill],
  );
  const oversizedDiffs = useMemo(
    () => (oversized ? buildOversizedSkillProposalDiffs(proposal, currentSkill) : null),
    [oversized, proposal, currentSkill],
  );
  const received = parseTimestamp(proposal.created_at);

  return (
    <section
      id="instruction-proposal-review"
      aria-label={`Proposal: ${skillName}`}
      aria-busy={busy}
    >
      <div id="instruction-proposal-pills" className="instruction-proposal-pills">
        <span className="tool-badge instruction-proposal-badge">Proposed</span>
        {isRevision ? (
          <span className="tool-badge">
            {targetDeleted ? `Revision of ${skillName} (deleted)` : `Revision of ${skillName}`}
          </span>
        ) : (
          <span className="tool-badge">New skill</span>
        )}
      </div>

      <dl id="instruction-proposal-meta">
        <dt>From</dt>
        <dd>{proposal.proposed_by_name}</dd>
        <dt>Through</dt>
        <dd>{describeProposalSource(proposal)}</dd>
        <dt>Received</dt>
        <dd>
          <time
            dateTime={received?.toISOString()}
            title={received?.toLocaleString([], TIMESTAMP_DETAIL_OPTIONS)}
          >
            {formatChatTimestamp(proposal.created_at)}
          </time>
        </dd>
      </dl>

      <div className="instruction-skill-label-row">
        <span id="instruction-proposal-reason-label">Why the agent proposed it</span>
      </div>
      <p id="instruction-proposal-reason">{proposal.reason}</p>

      <ReviewCallout id="instruction-proposal-publish-warning">
        {`Publishing shows this text to everyone who can use ${toolName}. Check that it holds nothing that should not be shared.`}
      </ReviewCallout>

      {comparesToTarget && proposal.target_changed && (
        <ReviewCallout id="instruction-proposal-stale">
          {`${skillName} changed after this proposal was made. The diff compares against the current text, so lines it removes may include those later edits.`}
        </ReviewCallout>
      )}
      {targetDeleted && (
        <ReviewCallout id="instruction-proposal-target-deleted">
          {`${skillName} was deleted after this proposal was made. Publishing creates it again as a new skill.`}
        </ReviewCallout>
      )}

      {replacesBuiltin && (
        <p id="instruction-proposal-builtin-note" className="field-help">
          Replaces the built-in skill of the same name.
        </p>
      )}

      <div className="instruction-skill-label-row">
        <span id="instruction-proposal-diff-label">
          {comparesToTarget ? 'Changes' : 'Proposed skill'}
        </span>
        {comparesToTarget ? (
          !oversized && (
            <span id="instruction-proposal-diff-counts">
              <span aria-hidden="true">{`+${diff.additions} −${diff.deletions}`}</span>
              <span className="instruction-skills-visually-hidden">
                {`${pluralize(diff.additions, 'line')} added, ${pluralize(diff.deletions, 'line')} removed`}
              </span>
            </span>
          )
        ) : (
          <span id="instruction-proposal-diff-counts">
            {`≈ ${pluralize(estimateTokens(proposal.content), 'token')}`}
          </span>
        )}
      </div>
      {!hasChanges && (
        <p id="instruction-proposal-no-changes" className="field-help">
          Same as the current skill. Publishing changes nothing.
        </p>
      )}
      {hasChanges && oversizedDiffs && <OversizedDiffFallback diffs={oversizedDiffs} />}
      {hasChanges && !oversizedDiffs && (
        <div
          id="instruction-proposal-diff"
          className="tool-call-userspace-diff-card instruction-proposal-diff-card"
          role="group"
          aria-labelledby="instruction-proposal-diff-label"
        >
          <UserSpaceFileDiffView
            diff={diff}
            beforeLabel="Current"
            afterLabel="Proposed"
            {...DIFF_VIEW_OPTIONS}
          />
        </div>
      )}

      {error && (
        <div id="instruction-proposal-error" className="error-banner" role="alert">
          {error}
        </div>
      )}
    </section>
  );
}

export default InstructionSkillProposalReview;
